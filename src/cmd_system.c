/* cmd_system.c (round 6e) — a server's system settings, the keys of its config file (capability system-config):
 *
 *   system list [SECTION] [--changed]      every key: its value, where it comes from, when a change applies
 *   system show SECTION.KEY                one key: its help, default, type, limits, choices
 *   system set SECTION.KEY VALUE [...] [--unset SECTION.KEY ...]   written to the server's config file together
 *                                          (admin.remote_system_settings on)
 *   system unset SECTION.KEY...            taken out of the file: the default applies
 *
 * An admin's (the server refuses anyone else, in its words). The values are sent as typed, as the config file would
 * hold them: the server parses them with its config parser. A secret's value never comes. */
#include <stdlib.h>
#include <string.h>

#include "ctx.h"
#include "remote.h"
#include "remote_internal.h"

#define CAP "system-config"
#define USAGE                                                                                                          \
    "usage: system list [SECTION] [--changed] | system show SECTION.KEY | system set SECTION.KEY VALUE "             \
    "[SECTION.KEY VALUE ...] [--unset SECTION.KEY ...] | system unset SECTION.KEY..."

static const char *str_or(const nmzp_val *m, const char *k, const char *def) {
    const char *s = nmzp_get_str(m, k);
    return s ? s : def;
}

static int flag(const nmzp_val *m, const char *k) {
    int b = 0;
    nmzp_get_bool(m, k, &b);
    return b;
}

/* an older server: one sentence (nothing sent) */
static int need_system(nmzci_state *st) {
    nmzp_client *c;
    if (nmzci_fetch_caps(st)) return 1;
    c = nmzci_remote_client(st);
    if (c && c->connected && !nmzp_client_has(c, CAP)) {
        nmzci_eprintf("error: %s runs %s, which is older than system settings: they are changed in its config file "
                      "there\nhint: update the server to see and change them from a client\n",
                      nmzci_remote_where(st), nmzci_server_build(st));
        return 1;
    }
    return 0;
}

static int fail_reply(nmzci_state *st, reply *rp) {
    int rc = nmzci_server_error(st, rp); /* (the server's words, as it wrote them) */
    nmzci_reply_free(rp);
    return rc;
}

/* a value as text (malloc'd): a str as it is (line breaks as \n), an int, a bool as true/false, a list joined with
 * ", ", nil or absent "-" */
static char *value_text(const nmzp_val *v) {
    nmzci_sbuf b;
    size_t i;
    memset(&b, 0, sizeof b);
    if (!v || v->type == NMZP_NIL) return nmzci_strdup("-");
    switch (v->type) {
    case NMZP_BOOL: return nmzci_strdup(v->b ? "true" : "false");
    case NMZP_INT: return nmzci_aprintf("%lld", v->i);
    case NMZP_FLOAT: return nmzci_aprintf("%g", v->f);
    case NMZP_STR:
        for (i = 0; i < v->len; i++) {
            if (v->s[i] == '\n') nmzci_sbuf_put(&b, "\\n", 2);
            else nmzci_sbuf_put(&b, v->s + i, 1);
        }
        if (!b.p) return nmzci_strdup("\"\"");
        return b.p;
    case NMZP_ARRAY:
        for (i = 0; i < v->n; i++) {
            char *one = value_text(v->items[i]);
            if (i) nmzci_sbuf_put(&b, ", ", 2);
            if (one) nmzci_sbuf_put(&b, one, strlen(one));
            free(one);
        }
        if (!b.p) return nmzci_strdup("(none)");
        return b.p;
    default: return nmzci_strdup("?");
    }
}

/* "section.key" of a SETTING (malloc'd) */
static char *full_name(const nmzp_val *s) {
    if (nmzp_get_str(s, "name")) return nmzci_strdup(nmzp_get_str(s, "name"));
    return nmzci_aprintf("%s.%s", str_or(s, "section", "?"), str_or(s, "key", "?"));
}

static const char *source_words(const char *src) {
    if (!strcmp(src, "env")) return "environment";
    if (!strcmp(src, "flag")) return "flag";
    if (!strcmp(src, "file")) return "file";
    return src;
}

/* what the file says, when it is not what runs (a change waits for a restart, or the environment or a flag decides) */
static int differs(const nmzp_val *s) { return flag(s, "restart_pending") || nmzp_get(s, "file_value") != NULL; }

static void print_table(const nmzp_val *set, int changed) {
    size_t i, wk = 3, wv = 5;
    for (i = 0; set && i < set->n; i++) {
        const nmzp_val *s = set->items[i];
        char *k = full_name(s), *v = flag(s, "secret") ? nmzci_strdup("(secret)") : value_text(nmzp_get(s, "value"));
        if (changed && !strcmp(str_or(s, "source", "default"), "default") && !differs(s)) {
            free(k);
            free(v);
            continue;
        }
        if (k && strlen(k) > wk) wk = strlen(k);
        if (v && strlen(v) > wv && strlen(v) <= 40) wv = strlen(v); /* (a longer one only pushes its own line) */
        free(k);
        free(v);
    }
    nmzci_printf("  %-*s  %-*s  %-11s  %s\n", (int)wk, "KEY", (int)wv, "VALUE", "SOURCE", "APPLIES");
    for (i = 0; set && i < set->n; i++) {
        const nmzp_val *s = set->items[i];
        const char *src = str_or(s, "source", "default");
        char *k, *v;
        if (changed && !strcmp(src, "default") && !differs(s)) continue;
        k = full_name(s);
        v = flag(s, "secret") ? nmzci_strdup("(secret)") : value_text(nmzp_get(s, "value"));
        nmzci_printf("  %-*s  %-*s  %-11s  %s", (int)wk, NMZCI_S(k), (int)wv, NMZCI_S(v), source_words(src),
                     !strcmp(str_or(s, "applies", "restart"), "now") ? "now" : "restart");
        if (flag(s, "restart_pending") || nmzp_get(s, "file_value")) {
            char *f = value_text(nmzp_get(s, "file_value"));
            if (flag(s, "restart_pending")) nmzci_printf("  (restart pending: the file says %s)", NMZCI_S(f));
            else nmzci_printf("  (the file says %s)", NMZCI_S(f));
            free(f);
        }
        if (!flag(s, "remote")) nmzci_printf("  (only in the config file)");
        nmzci_printf("\n");
        free(k);
        free(v);
    }
}

static void json_answer(const reply *rp) {
    nmzci_remote_json_val("editable", nmzp_get(rp->v, "editable"));
    nmzci_remote_json_val("file", nmzp_get(rp->v, "file"));
    if (nmzp_get(rp->v, "file_error")) nmzci_remote_json_val("file_error", nmzp_get(rp->v, "file_error"));
}

/* the line saying whether a client may change them */
static void editable_line(const nmzp_val *v) {
    const char *file = nmzp_get_str(v, "file");
    if (!file) nmzci_printf("  It runs without a config file: its settings cannot be changed from a client.\n");
    else if (flag(v, "editable")) nmzci_printf("  Config file %s: an admin may change them from a client.\n", file);
    else
        nmzci_printf("  Config file %s: changes from a client are not allowed (admin.remote_system_settings is off "
                     "there).\n", file);
    if (nmzp_get_str(v, "file_error")) /* (the file as it is now would not load: the server's sentence) */
        nmzci_printf("  The file as it is now would not load: %s\n", nmzp_get_str(v, "file_error"));
}

static int split_key(const char *full, char **section, char **key) {
    const char *dot = full ? strchr(full, '.') : NULL;
    *section = *key = NULL;
    if (!dot || dot == full || !dot[1])
        return nmzci_fail_hint("'%s' is not a system setting's name: SECTION.KEY", full ? full : "",
                               "system list (every key), e.g. system show jobs.queue_size");
    *section = nmzci_strndup(full, (size_t)(dot - full));
    *key = nmzci_strdup(dot + 1);
    if (!*section || !*key) {
        free(*section);
        free(*key);
        return nmzci_fail("out of memory%s", "");
    }
    return 0;
}

static int s_list(nmzci_state *st, const char *section, int changed) {
    req r;
    reply rp;
    const nmzp_val *set;
    nmzci_remote_begin(st, &r, "server.config");
    if (section) nmzp_mw_kstr(&r.w, "section", section);
    if (nmzci_remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    set = nmzp_get(rp.v, "settings");
    nmzci_printf("System settings of %s%s%s%s:\n", nmzci_remote_where(st), section ? ", section " : "",
                 section ? section : "", changed ? " (those not at their default)" : "");
    editable_line(rp.v);
    print_table(set, changed);
    json_answer(&rp);
    if (!changed) nmzci_remote_json_val("settings", set);
    else {
        size_t i;
        nmzci_json_begin_arr("settings");
        for (i = 0; set && i < set->n; i++)
            if (strcmp(str_or(set->items[i], "source", "default"), "default") || differs(set->items[i]))
                nmzci_remote_json_val(NULL, set->items[i]);
        nmzci_json_end_arr();
    }
    nmzci_reply_free(&rp);
    return 0;
}

static int s_show(nmzci_state *st, const char *full) {
    req r;
    reply rp;
    const nmzp_val *set, *s;
    char *section, *key, *t;
    const char *type, *help;
    double lo, hi;
    if (split_key(full, &section, &key)) return 1;
    free(section); /* (checked: SECTION.KEY) */
    free(key);
    nmzci_remote_begin(st, &r, "server.config");
    nmzp_mw_kstr(&r.w, "key", full); /* "SECTION.KEY" */
    if (nmzci_remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    set = nmzp_get(rp.v, "settings");
    if (!set || set->type != NMZP_ARRAY || set->n < 1) {
        nmzci_reply_free(&rp);
        return nmzci_fail_hint("the server has no system setting %s", full, "system list (every key)");
    }
    s = set->items[0];
    t = full_name(s);
    nmzci_printf("%s on %s\n", NMZCI_S(t), nmzci_remote_where(st));
    free(t);
    t = flag(s, "secret") ? nmzci_strdup("(secret: never sent)") : value_text(nmzp_get(s, "value"));
    nmzci_printf("  value     %s (from the %s)\n", NMZCI_S(t), !strcmp(str_or(s, "source", "default"), "default")
                                                                   ? "default"
                                                                   : source_words(str_or(s, "source", "?")));
    free(t);
    if (nmzp_get(s, "file_value")) {
        t = value_text(nmzp_get(s, "file_value"));
        nmzci_printf("  file      %s%s\n", NMZCI_S(t),
                     flag(s, "restart_pending") ? " (the server must be restarted for it)"
                     : !strcmp(str_or(s, "source", ""), "env") ? " (the environment decides)"
                     : !strcmp(str_or(s, "source", ""), "flag") ? " (a flag decides)"
                                                                 : "");
        free(t);
    } else if (flag(s, "restart_pending")) nmzci_printf("  pending   the server must be restarted for the file's value\n");
    t = value_text(nmzp_get(s, "default"));
    nmzci_printf("  default   %s\n", NMZCI_S(t));
    free(t);
    type = str_or(s, "type", "?");
    nmzci_printf("  type      %s", type);
    if (nmzp_get_num(s, "min", &lo) && nmzp_get_num(s, "max", &hi)) nmzci_printf(", %g to %g", lo, hi);
    else if (nmzp_get_num(s, "min", &lo)) nmzci_printf(", %g or more", lo);
    else if (nmzp_get_num(s, "max", &hi)) nmzci_printf(", at most %g", hi);
    nmzci_printf("\n");
    if (nmzp_get(s, "choices")) {
        t = value_text(nmzp_get(s, "choices"));
        nmzci_printf("  choices   %s\n", NMZCI_S(t));
        free(t);
    }
    nmzci_printf("  applies   %s\n", !strcmp(str_or(s, "applies", "restart"), "now") ? "at once" : "at the next restart");
    if (!flag(s, "remote")) nmzci_printf("  changed   only in the server's config file, never from a client\n");
    else nmzci_printf("  changed   %s\n", flag(rp.v, "editable") ? "from a client too (system set)"
                                                               : "in the server's config file (changes from a client "
                                                                 "are not allowed there)");
    if ((help = nmzp_get_str(s, "help")) && *help) {
        const char *p = help;
        nmzci_printf("\n");
        while (*p) { /* each line of the help indented */
            const char *e = strchr(p, '\n');
            size_t n = e ? (size_t)(e - p) : strlen(p);
            nmzci_printf("  %.*s\n", (int)n, p);
            p += n + (e ? 1 : 0);
        }
    }
    json_answer(&rp);
    nmzci_remote_json_val("setting", s);
    nmzci_reply_free(&rp);
    return 0;
}

/* the changes (keys[i] to vals[i]; a NULL value: back to the default), all in one server.config_set: all or none */
static int s_set(nmzci_state *st, int n, char **keys, char **vals) {
    req r;
    reply rp;
    const nmzp_val *set;
    int i, j, restart = 0;
    size_t k;
    for (i = 0; i < n; i++) { /* each name checked here first (the server checks it again, and the value) */
        char *section, *key;
        if (split_key(keys[i], &section, &key)) return 1;
        free(section);
        free(key);
        for (j = 0; j < i; j++)
            if (!strcmp(keys[j], keys[i])) return nmzci_fail("%s is given twice: one value a key", keys[i]);
    }
    nmzci_remote_begin(st, &r, "server.config_set");
    nmzp_mw_key(&r.w, "changes");
    nmzp_mw_map(&r.w);
    for (i = 0; i < n; i++) {
        nmzp_mw_key(&r.w, keys[i]);
        if (!vals[i]) nmzp_mw_nil(&r.w);
        else nmzp_mw_str(&r.w, vals[i]); /* (as typed: the server's config parser reads it) */
    }
    nmzp_mw_end_map(&r.w);
    if (nmzci_remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    set = nmzp_get(rp.v, "settings");
    nmzci_printf("Changed on %s%s%s:\n", nmzci_remote_where(st),
                 nmzp_get_str(rp.v, "file") ? ", written to " : "", NMZCI_S(nmzp_get_str(rp.v, "file")));
    for (k = 0; set && k < set->n; k++) {
        const nmzp_val *s = set->items[k];
        const char *src = str_or(s, "source", "default");
        int pending = flag(s, "restart_pending");
        char *name = full_name(s), *v, *f = NULL;
        v = flag(s, "secret") ? nmzci_strdup("(secret)") : value_text(nmzp_get(s, pending && nmzp_get(s, "file_value")
                                                                                   ? "file_value" : "value"));
        nmzci_printf("  %s = %s", NMZCI_S(name), NMZCI_S(v));
        if (pending) {
            char *run = value_text(nmzp_get(s, "value"));
            nmzci_printf("  (after a restart: it runs with %s until then)", NMZCI_S(run));
            free(run);
            restart = 1;
        } else if (!strcmp(src, "env") || !strcmp(src, "flag")) {
            f = value_text(nmzp_get(s, "file_value"));
            nmzci_printf("  (the file says %s, but the %s decides: it runs with this value)", NMZCI_S(f),
                         !strcmp(src, "env") ? "environment" : "command line's flag");
        } else nmzci_printf("  (in effect now)");
        nmzci_printf("\n");
        free(name);
        free(v);
        free(f);
    }
    if (flag(rp.v, "restart")) restart = 1;
    if (restart) {
        int first = 1;
        nmzci_printf("The server must be restarted for ");
        for (k = 0; set && k < set->n; k++)
            if (flag(set->items[k], "restart_pending")) {
                char *name = full_name(set->items[k]);
                nmzci_printf("%s%s", first ? "" : ", ", NMZCI_S(name));
                first = 0;
                free(name);
            }
        nmzci_printf("%s to take effect.\n", first ? "these changes" : "");
    }
    nmzci_remote_json_val("settings", set);
    nmzci_json_bool("restart", restart);
    if (nmzp_get(rp.v, "file")) nmzci_remote_json_val("file", nmzp_get(rp.v, "file"));
    nmzci_reply_free(&rp);
    return 0;
}

int nmzci_remote_system(nmzci_state *st, int argc, char **argv) {
    const char *sub = argc > 1 ? argv[1] : "list";
    int i, changed = 0;
    if (!strcmp(sub, "list")) {
        const char *section = NULL;
        for (i = 2; i < argc; i++) {
            if (!strcmp(argv[i], "--changed")) changed = 1;
            else if (argv[i][0] == '-' || section) return nmzci_fail(USAGE "%s", "");
            else section = argv[i];
        }
        if (need_system(st)) return 1;
        return s_list(st, section, changed);
    }
    if (!strcmp(sub, "show")) {
        char *section, *key;
        if (argc != 3) return nmzci_fail(USAGE "%s", "");
        if (split_key(argv[2], &section, &key)) return 1; /* (the name first: before the server is asked) */
        free(section);
        free(key);
        if (need_system(st)) return 1;
        return s_show(st, argv[2]);
    }
    if (!strcmp(sub, "set") || !strcmp(sub, "unset")) { /* set: pairs, and --unset KEY (Lab's Apply: one write) */
        int n = 0, unset = !strcmp(sub, "unset"), rc;
        char **keys = calloc((size_t)argc, sizeof *keys), **vals = calloc((size_t)argc, sizeof *vals);
        if (!keys || !vals) {
            free(keys);
            free(vals);
            return nmzci_fail("out of memory%s", "");
        }
        for (i = 2; i < argc; i++) {
            if (unset) keys[n++] = argv[i];
            else if (!strcmp(argv[i], "--unset") && i + 1 < argc) keys[n++] = argv[++i];
            else if (argv[i][0] != '-' && i + 1 < argc) {
                keys[n] = argv[i];
                vals[n++] = argv[++i];
            } else {
                free(keys);
                free(vals);
                return nmzci_fail_hint("system set takes pairs: SECTION.KEY VALUE [SECTION.KEY VALUE ...] [--unset "
                                       "SECTION.KEY ...]%s", "", "system set jobs.queue_size 200 (system unset KEY: "
                                       "back to the default)");
            }
        }
        for (i = 0, rc = 0; i < n && !rc; i++) { /* the names first: before the server is asked */
            char *section, *key;
            rc = split_key(keys[i], &section, &key);
            free(section);
            free(key);
        }
        if (!rc) rc = n ? (need_system(st) ? 1 : s_set(st, n, keys, vals)) : nmzci_fail(USAGE "%s", "");
        free(keys);
        free(vals);
        return rc;
    }
    return nmzci_fail(USAGE "%s", "");
}
