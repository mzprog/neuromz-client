/* cmd_server.c — the commands that only a server has:
 *
 *   user create NAME [--admin] [--password-stdin] | list | show [NAME] | delete NAME | passwd [NAME]
 *   grant USER reader|trainer|owner [--project P]      revoke USER [--project P]
 *   project create NAME [--owner U] | list | show [NAME] | delete NAME [--force] | use NAME|-
 *   quota show | set MB|unlimited|inherit                 [--user U | --project P]
 *   retention show | set datasets|models|client-models POLICY|inherit   [--user U | --project P]
 *   settings show [--system] | set KEY VALUE|inherit     [--user U | --project P]
 *   token create NAME [--scope read|train|admin] [--expires-hours H] [--user U] | list [--user U|--all] | delete NAME
 *   jobs list [--state S] [--batch B] [--all-projects] [--limit N] | show ID | cancel ID | retry ID
 *   datasets list | delete NAME          models list | delete NAME
 *   show server                          show progress-status [--limit N]
 *   system list|show|set|unset (cmd_system.c, round 6e)
 *
 * Every command says which server, user and project it acted on. A
 * password is never sent: `user create` and `user passwd` compute the
 * verifier (salt, PBKDF2, StoredKey, ServerKey) here, and `token create`
 * draws the token here and sends its SHA-256 (PROTOCOL §6.2, §12.7). */
#include <math.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

#include "remote.h"
#include "ctx.h"

#define begin(r, op) nmzci_remote_begin(st, (r), (op))

/* ------------------------------------------------------------ helpers */

/* --project P / --user U / --system / ... : the value after flag, removed from argv; NULL if absent */
static const char *take(int *argc, char **argv, const char *flag, int has_value) {
    int i;
    for (i = 1; i < *argc; i++)
        if (!strcmp(argv[i], flag) && (!has_value || i + 1 < *argc)) {
            const char *v = has_value ? argv[i + 1] : argv[i];
            int k, drop = has_value ? 2 : 1;
            for (k = i; k + drop < *argc; k++) argv[k] = argv[k + drop];
            *argc -= drop;
            return v;
        }
    return NULL;
}

/* models grow [NAME] --add N [--as NEW]: NAME the current model (-m) when left out */
static int grow_args(int *argc, char **argv, const char *current, const char **name, int64_t *add, const char **as) {
    const char *n = take(argc, argv, "--add", 1);
    *as = take(argc, argv, "--as", 1);
    *name = *argc == 3 ? argv[2] : current && *current ? current : NULL;
    if (!n || *argc > 3 || !*name) return nmzci_fail("usage: models grow [NAME] --add N [--as NEW] (NAME: the model, -m)%s", "");
    /* (no fixed bound on how many: the memory the new blocks take is checked where the model is) */
    if (!nmzci_parse_int(n, 1, INT_MAX, add)) return nmzci_fail("--add N: the blocks to add, 1 or more, not '%s'", n);
    return 0;
}

static int fail_reply(nmzci_state *st, reply *rp) {
    int rc = nmzci_server_error(st, rp);
    nmzci_reply_free(rp);
    return rc;
}

static const char *str_or(const nmzp_val *m, const char *k, const char *def) {
    const char *s = nmzp_get_str(m, k);
    return s ? s : def;
}

/* a text of the server's answer by its bytes (round 6c: a zero byte in it, a byte-level model's sample, was the end
 * of it with %s): *n its bytes; NULL when there is none */
static const char *text_of(const nmzp_val *m, const char *k, size_t *n) {
    const nmzp_val *v = nmzp_get(m, k);
    *n = 0;
    if (!v || (v->type != NMZP_STR && v->type != NMZP_BIN) || !v->s) return NULL;
    *n = v->len;
    return v->s;
}

static long long int_or(const nmzp_val *m, const char *k, long long def) {
    long long v;
    return nmzp_get_int(m, k, &v) ? v : def;
}

static void fmt_time(long long t, char *out, size_t n) {
    char iso[32];
    if (!t) {
        snprintf(out, n, "-");
        return;
    }
    nmzp_time_rfc3339(t, iso);
    snprintf(out, n, "%.16s", iso); /* YYYY-MM-DDTHH:MM */
    if (out[10] == 'T') out[10] = ' ';
}

static void fmt_bytes(long long b, char *out, size_t n) {
    if (b < 1024) snprintf(out, n, "%lld B", b);
    else if (b < 1048576) snprintf(out, n, "%.1f KiB", b / 1024.0);
    else if (b < 1073741824LL) snprintf(out, n, "%.1f MiB", b / 1048576.0);
    else snprintf(out, n, "%.2f GiB", b / 1073741824.0);
}

/* the server's PBKDF2 iterations for new passwords */
static long long pw_iterations(nmzci_state *st) {
    req r;
    reply rp;
    long long it = 600000;
    begin(&r, "server.capabilities");
    if (nmzci_remote_call(st, &r, &rp) == 0) it = int_or(nmzp_get(rp.v, "authentication"), "password_iterations", it);
    nmzci_reply_free(&rp);
    if (it < (long long)NMZP_PW_MIN_ITERATIONS) it = NMZP_PW_MIN_ITERATIONS;
    if (it > (long long)NMZP_PW_MAX_ITERATIONS) it = NMZP_PW_MAX_ITERATIONS; /* (the most a client logs in with) */
    return it;
}

/* a new password, whole: twice on a terminal, or one line of stdin (--password-stdin); malloc'd (to wipe and free:
 * nmzci_wipe_free), NULL = none (said) */
static char *new_password(const char *who, int from_stdin) {
    char *again, *out, *prompt;
    if (!from_stdin && !nmzci_stdin_is_tty()) {
        nmzci_eprintf("error: a new password is asked on a terminal, or given with --password-stdin (one line)\n");
        return NULL;
    }
    if (!(prompt = nmzci_aprintf("new password for %s: ", who))) {
        nmzci_eprintf("error: out of memory\n");
        return NULL;
    }
    out = nmzci_read_password(prompt);
    free(prompt);
    if (!out || !out[0]) {
        nmzci_wipe_free(&out);
        nmzci_eprintf("error: no password\n");
        return NULL;
    }
    if (!from_stdin) {
        again = nmzci_read_password("again: ");
        if (!again || strcmp(out, again)) {
            nmzci_wipe_free(&again);
            nmzci_wipe_free(&out);
            nmzci_eprintf("error: the two passwords differ\n");
            return NULL;
        }
        nmzci_wipe_free(&again);
    }
    if (strlen(out) < 8) {
        nmzci_wipe_free(&out);
        nmzci_eprintf("error: a password of at least 8 characters\n");
        return NULL;
    }
    return out;
}

/* the verifier of a password into the request: salt, iterations, stored_key, server_key */
static int put_verifier(nmzci_state *st, nmzp_mw *w, const char *password) {
    unsigned char salt[16];
    nmzp_pw_key k;
    long long it = pw_iterations(st);
    if (nmzp_random(salt, sizeof salt)) return -1;
    nmzp_pw_keys(password, strlen(password), salt, sizeof salt, (uint32_t)it, &k); /* (within NMZP_PW_MAX_ITERATIONS) */
    nmzp_mw_kbin(w, "salt", salt, 16);
    nmzp_mw_kint(w, "iterations", it);
    nmzp_mw_kbin(w, "stored_key", k.stored_key, 32);
    nmzp_mw_kbin(w, "server_key", k.server_key, 32);
    memset(&k, 0, sizeof k);
    return 0;
}

/* ------------------------------------------------------------- users */

static void user_line(const nmzp_val *u) {
    const nmzp_val *p = nmzp_get(u, "projects");
    char when[32];
    size_t i;
    int b = 0;
    fmt_time(int_or(u, "created", 0), when, sizeof when);
    nmzp_get_bool(u, "admin", &b);
    nmzci_printf("  %-20s %-6s %-9s default %-16s ", str_or(u, "name", "?"), b ? "admin" : "", nmzp_get(u, "password") &&
           nmzp_get(u, "password")->b ? "password" : "token-only", str_or(u, "default_project", "-"));
    for (i = 0; p && i < p->n; i++) /* every project (the line was cut at 400 bytes before) */
        nmzci_printf("%s%s (%s)", i ? ", " : "", str_or(p->items[i], "name", "?"), str_or(p->items[i], "role", "?"));
    nmzci_printf("\n");
    (void)when;
}

static int set_setting(nmzci_state *st, const char *user, const char *proj, int sys, const char *key, const char *value);
#define has_cap nmzci_remote_has_cap

static void size_words(long long b, char *out, size_t n) {
    if (b < 1024) snprintf(out, n, "%lld B", b);
    else if (b < 1048576) snprintf(out, n, "%.1f KiB", b / 1024.0);
    else if (b < 1073741824LL) snprintf(out, n, "%.1f MiB", b / 1048576.0);
    else snprintf(out, n, "%.2f GiB", b / 1073741824.0);
}

typedef struct {
    const nmzp_val *v;
    long long size;
} sitem;

static int cmp_sitem(const void *a, const void *b) {
    long long x = ((const sitem *)a)->size, y = ((const sitem *)b)->size;
    return x < y ? 1 : x > y ? -1 : 0;
}

/* show storage [--detail] [--user U]: a user's storage against the quota */
int nmzci_remote_show_storage(nmzci_state *st, int argc, char **argv) {
    req r;
    reply rp;
    const char *user = take(&argc, argv, "--user", 1);
    int detail = take(&argc, argv, "--detail", 0) != NULL || nmzci_full();
    long long used = 0, quota = 0, disk = -1;
    char a[32], b[32];
    static const struct {
        const char *key, *label, *note;
    } kinds[] = {{"models", "models", "every version"},
                 {"datasets", "datasets", ""},
                 {"jobs", "jobs", "their events and outputs"},
                 {"uploads", "unfinished uploads", "deleted 24 hours after their last bytes"},
                 {"imports", "import files", "kept for an import that has not succeeded"}};
    size_t k;
    if (argc > 2) return nmzci_fail("usage: show storage [--detail] [--user U]  (got '%s')", argv[2]);
    if (!has_cap(st, "storage", "show storage")) return 1;
    begin(&r, "storage.usage");
    if (user) nmzp_mw_kstr(&r.w, "user", user);
    if (detail) nmzp_mw_kbool(&r.w, "detail", 1);
    if (nmzci_remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    nmzp_get_int(rp.v, "used", &used);
    nmzp_get_int(rp.v, "quota_mb", &quota);
    nmzp_get_int(rp.v, "disk_free", &disk);
    size_words(used, a, sizeof a);
    if (quota > 0)
        nmzci_printf("Storage of %s on %s: %s of %lld MiB (%.1f%%)", str_or(rp.v, "user", "?"), nmzci_remote_where(st), a, quota,
               100.0 * (double)used / ((double)quota * 1048576.0));
    else
        nmzci_printf("Storage of %s on %s: %s (no quota: the disk is the limit)", str_or(rp.v, "user", "?"), nmzci_remote_where(st), a);
    if (disk >= 0) {
        size_words(disk, b, sizeof b);
        nmzci_printf(", %s free on the server's disk", b);
    }
    nmzci_printf("\n");
    nmzci_json_str("user", str_or(rp.v, "user", "?"));
    nmzci_json_int("quota_mb", quota);
    nmzci_json_int("used", used);
    if (disk >= 0) nmzci_json_int("disk_free", disk);
    for (k = 0; k < sizeof kinds / sizeof *kinds; k++) { /* every kind counts against the quota */
        long long v = 0, cm = 0;
        char note[96];
        nmzp_get_int(rp.v, kinds[k].key, &v);
        nmzci_json_int(kinds[k].key, v);
        snprintf(note, sizeof note, "%s", kinds[k].note);
        if (!strcmp(kinds[k].key, "models") && nmzp_get_int(rp.v, "client_models", &cm)) {
            nmzci_json_int("client_models", cm);
            if (cm > 0) {
                size_words(cm, b, sizeof b);
                snprintf(note, sizeof note, "every version; client models %s", b);
            }
        }
        size_words(v, a, sizeof a);
        nmzci_printf("  %-20s %10s%s%s%s\n", kinds[k].label, a, note[0] ? "   (" : "", note, note[0] ? ")" : "");
    }
    if (!detail) nmzci_printf("  (--detail lists them)\n");
    if (detail) {
        const nmzp_val *it = nmzp_get(rp.v, "items");
        size_t i, n = it ? it->n : 0;
        sitem *v = calloc(n ? n : 1, sizeof *v);
        for (i = 0; v && i < n; i++) {
            v[i].v = it->items[i];
            v[i].size = int_or(it->items[i], "size", 0);
        }
        if (v) qsort(v, n, sizeof *v, cmp_sitem);
        for (i = 0; v && i < n; i++) {
            size_words(v[i].size, a, sizeof a);
            nmzci_printf("  %-8s %-12s %-40s %10s\n", str_or(v[i].v, "kind", "?"), str_or(v[i].v, "project", "?"),
                   str_or(v[i].v, "name", "?"), a);
        }
        free(v);
        nmzci_remote_json_val("items", it);
    }
    nmzci_reply_free(&rp);
    return 0;
}

static int c_user(nmzci_state *st, int argc, char **argv) {
    req r;
    reply rp;
    const char *sub = argc > 1 ? argv[1] : "show";
    if (!strcmp(sub, "list")) { /* every user: page after page, each from the one before's "next" */
        char *next = NULL;
        int page = 0;
        do {
            begin(&r, "users.list");
            nmzp_mw_kint(&r.w, "limit", nmzci_page_size(st)); /* (client.conf's page_size, 1000: it was fixed) */
            if (next) nmzp_mw_kstr(&r.w, "cursor", next);
            if (nmzci_remote_call(st, &r, &rp)) {
                if (page) nmzci_json_end_arr();
                free(next);
                return fail_reply(st, &rp);
            }
            if (!page++) {
                nmzci_printf("Users on %s:\n", nmzci_remote_where(st));
                nmzci_json_begin_arr("users");
            }
            {
                const nmzp_val *it = nmzp_get(rp.v, "items");
                const char *more = nmzp_get_str(rp.v, "next");
                size_t i;
                for (i = 0; it && i < it->n; i++) {
                    user_line(it->items[i]);
                    nmzci_remote_json_val(NULL, it->items[i]);
                }
                nmzci_set_cursor(&next, more && it && it->n ? more : "");
            }
            nmzci_reply_free(&rp);
        } while (next);
        nmzci_json_end_arr();
        return 0;
    }
    if (!strcmp(sub, "show")) {
        begin(&r, "users.describe");
        if (argc > 2) nmzp_mw_kstr(&r.w, "name", argv[2]);
        if (nmzci_remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        nmzci_printf("User on %s:\n", nmzci_remote_where(st));
        user_line(rp.v);
        nmzci_printf("  API tokens: %lld\n", int_or(rp.v, "tokens", 0));
        nmzci_remote_json_val("user", rp.v);
        nmzci_reply_free(&rp);
        return 0;
    }
    if (!strcmp(sub, "create")) {
        int admin = take(&argc, argv, "--admin", 0) != NULL, from_stdin = take(&argc, argv, "--password-stdin", 0) != NULL;
        int no_pw = take(&argc, argv, "--no-password", 0) != NULL;
        char *pw = NULL;
        if (argc < 3) return nmzci_fail("usage: user create NAME [--admin] [--password-stdin | --no-password]%s", "");
        if (nmzci_old_name(st, "the user name", argv[2])) return 1; /* (a server before no-fixed-limits: at most 64) */
        if (!no_pw && !(pw = new_password(argv[2], from_stdin))) return 1;
        begin(&r, "users.create");
        nmzp_mw_kstr(&r.w, "name", argv[2]);
        if (admin) nmzp_mw_kbool(&r.w, "admin", 1);
        if (!no_pw && put_verifier(st, &r.w, pw)) {
            nmzci_wipe_free(&pw);
            nmzp_buf_free(&r.b);
            return nmzci_fail("the random generator failed%s", "");
        }
        nmzci_wipe_free(&pw);
        if (nmzci_remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        nmzci_printf("Created user %s on %s (own project %s%s); the password did not travel, its verifier did.\n", argv[2],
               nmzci_remote_where(st), str_or(rp.v, "default_project", "?"), admin ? ", admin" : "");
        nmzci_reply_free(&rp);
        return 0;
    }
    if (!strcmp(sub, "passwd")) {
        int from_stdin = take(&argc, argv, "--password-stdin", 0) != NULL;
        const char *who = argc > 2 ? argv[2] : NMZCI_S(st->remote.user)[0] ? st->remote.user : NULL;
        char *pw;
        if (!who) return nmzci_fail("usage: user passwd [NAME] [--password-stdin] (a token session names the user)%s", "");
        if (!(pw = new_password(who, from_stdin))) return 1;
        begin(&r, "users.passwd");
        if (argc > 2) nmzp_mw_kstr(&r.w, "name", argv[2]);
        put_verifier(st, &r.w, pw);
        nmzci_wipe_free(&pw);
        if (nmzci_remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        nmzci_printf("Changed the password of %s on %s.\n", who, nmzci_remote_where(st));
        nmzci_reply_free(&rp);
        return 0;
    }
    if (!strcmp(sub, "delete")) {
        if (argc < 3) return nmzci_fail("usage: user delete NAME%s", "");
        begin(&r, "users.delete");
        nmzp_mw_kstr(&r.w, "name", argv[2]);
        if (nmzci_remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        nmzci_printf("Deleted user %s on %s (their projects now belong to you; their tokens are gone).\n", argv[2],
               nmzci_remote_where(st));
        nmzci_reply_free(&rp);
        return 0;
    }
    if (!strcmp(sub, "quota")) { /* an admin sets (or shows) a user's storage quota */
        if (argc < 3 || argc > 4) return nmzci_fail("usage: user quota NAME [MB|unlimited|inherit]%s", "");
        if (argc == 3) {
            char *av[4] = {"show", "storage", "--user", argv[2]};
            return nmzci_remote_show_storage(st, 4, av);
        }
        return set_setting(st, argv[2], NULL, 0, "quota_mb", argv[3]);
    }
    return nmzci_fail("usage: user create|list|show|delete|passwd|quota ... (got '%s')", sub);
}

/* ---------------------------------------------------------- projects */

static void project_line(const nmzp_val *p) {
    const nmzp_val *m = nmzp_get(p, "members");
    char size[32] = "-";
    size_t i;
    int def = 0;
    if (nmzp_get(p, "usage") && !nmzp_is_nil(nmzp_get(p, "usage"))) fmt_bytes(int_or(p, "usage", 0), size, sizeof size);
    nmzp_get_bool(p, "default", &def);
    nmzci_printf("  %s%-20s owner %-14s %-10s ", def ? "*" : " ", str_or(p, "name", "?"), str_or(p, "owner", "-"), size);
    for (i = 0; m && i < m->n; i++) /* every member (the line was cut at 400 bytes before) */
        nmzci_printf("%s%s (%s)", i ? ", " : "", str_or(m->items[i], "user", "?"), str_or(m->items[i], "role", "?"));
    nmzci_printf("\n");
}

/* (round 6a, a server with project-info) a project's description, its storage by kind and when it was last used,
 * under its line; `full`: every part (project show), else one line (project list) */
static void project_detail(const nmzp_val *p, int full) {
    const nmzp_val *u = nmzp_get(p, "usage_detail");
    const char *desc = nmzp_get_str(p, "description");
    long long last = int_or(p, "last_used", 0);
    if (desc && desc[0]) nmzci_printf("      %s\n", desc); /* (the owner's words, as written) */
    if (u && u->type == NMZP_MAP) {
        char a[32], b[32], c[32], d[32];
        long long models = int_or(u, "models", 0) + int_or(u, "client_models", 0);
        long long rest = int_or(u, "jobs", 0) + int_or(u, "uploads", 0) + int_or(u, "imports", 0);
        fmt_bytes(models, a, sizeof a);
        fmt_bytes(int_or(u, "datasets", 0), b, sizeof b);
        fmt_bytes(rest, c, sizeof c);
        if (!full) nmzci_printf("      models %s, datasets %s, the rest %s", a, b, c);
        else {
            fmt_bytes(int_or(u, "client_models", 0), d, sizeof d);
            nmzci_printf("      stored: models %s (of them kept for clients %s), datasets %s, the rest %s", a, d, b, c);
            fmt_bytes(int_or(u, "jobs", 0), a, sizeof a);
            fmt_bytes(int_or(u, "uploads", 0), b, sizeof b);
            fmt_bytes(int_or(u, "imports", 0), d, sizeof d);
            nmzci_printf(" (jobs' files %s, unfinished uploads %s, imports %s)", a, b, d);
        }
    }
    if (nmzp_get(p, "last_used")) {
        char when[32] = "never";
        if (last > 0) fmt_time(last, when, sizeof when);
        nmzci_printf("%slast used %s", u && u->type == NMZP_MAP ? "; " : "      ", when);
    }
    if ((u && u->type == NMZP_MAP) || nmzp_get(p, "last_used")) nmzci_printf("\n");
}

static int c_project(nmzci_state *st, int argc, char **argv) {
    req r;
    reply rp;
    const char *sub = argc > 1 ? argv[1] : "show";
    if (!strcmp(sub, "use")) {
        if (argc < 3) return nmzci_fail("usage: project use NAME (or - for the user's own)%s", "");
        if (!strcmp(argv[2], "-")) {
            if (nmzci_remote_remember_project(st, NULL)) return 1;
            free(st->remote.project);
            st->remote.project = NULL;
            nmzci_printf("Requests use the user's default project on %s from now on (profile %s).\n", nmzci_remote_where(st),
                   NMZCI_S(st->remote.profile)[0] ? st->remote.profile : "-");
            return 0;
        }
        if (!nmzp_name_valid(argv[2])) return nmzci_fail("'%s' is not a valid project name", argv[2]);
        if (nmzci_old_name(st, "the project name", argv[2])) return 1; /* (a server before no-fixed-limits: at most 64) */
        if (nmzci_set_str(&st->remote.project, argv[2])) return nmzci_fail("out of memory%s", "");
        begin(&r, "projects.describe");
        nmzp_mw_kstr(&r.w, "name", argv[2]);
        if (nmzci_remote_call(st, &r, &rp)) {
            free(st->remote.project);
            st->remote.project = NULL;
            return fail_reply(st, &rp);
        }
        nmzci_reply_free(&rp);
        if (nmzci_remote_remember_project(st, argv[2])) return 1;
        st->remote.project_from = "project use";
        nmzci_printf("Using project %s on %s from now on (remembered for profile %s; --project or NEUROMZ_PROJECT override it).\n",
               argv[2], nmzci_remote_where(st), NMZCI_S(st->remote.profile)[0] ? st->remote.profile : "-");
        return 0;
    }
    if (!strcmp(sub, "list")) { /* every page */
        nmzci_pages all;
        size_t i;
        if (nmzci_remote_list(st, "projects.list", NULL, NULL, &all, &rp)) return fail_reply(st, &rp);
        nmzci_printf("Projects you can see on %s (* = your default):\n", nmzci_remote_where(st));
        for (i = 0; i < all.count; i++) {
            project_line(all.items[i]);
            project_detail(all.items[i], 0);
        }
        nmzci_json_begin_arr("projects");
        for (i = 0; i < all.count; i++) nmzci_remote_json_val(NULL, all.items[i]);
        nmzci_json_end_arr();
        nmzci_pages_free(&all);
        return 0;
    }
    if (!strcmp(sub, "show")) {
        begin(&r, "projects.describe");
        nmzp_mw_kstr(&r.w, "name", argc > 2 ? argv[2] : nmzci_remote_project(st)[0] == '(' ? NULL : nmzci_remote_project(st));
        if (nmzci_remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        nmzci_printf("Project on %s:\n", nmzci_remote_where(st));
        project_line(rp.v);
        project_detail(rp.v, 1);
        nmzci_remote_json_val("project", rp.v);
        nmzci_reply_free(&rp);
        return 0;
    }
    if (!strcmp(sub, "set")) { /* (round 6a) a project's description: its owner's or an admin's */
        const char *desc = take(&argc, argv, "--description", 1);
        if (argc != 3 || !desc)
            return nmzci_fail("usage: project set NAME --description TEXT (\"\" clears it)%s", "");
        if (!has_cap(st, "project-info", "project set --description")) return 1;
        begin(&r, "projects.set");
        nmzp_mw_kstr(&r.w, "name", argv[2]);
        nmzp_mw_kstr(&r.w, "description", desc);
        if (nmzci_remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        if (desc[0]) nmzci_printf("Project %s on %s: description set.\n", argv[2], nmzci_remote_where(st));
        else nmzci_printf("Project %s on %s: description cleared.\n", argv[2], nmzci_remote_where(st));
        nmzci_json_str("project", argv[2]);
        nmzci_json_str("description", desc);
        nmzci_reply_free(&rp);
        return 0;
    }
    if (!strcmp(sub, "create")) {
        const char *owner = take(&argc, argv, "--owner", 1), *desc = take(&argc, argv, "--description", 1);
        if (argc < 3) return nmzci_fail("usage: project create NAME [--owner USER] [--description TEXT]%s", "");
        if (nmzci_old_name(st, "the project name", argv[2])) return 1; /* (a server before no-fixed-limits: at most 64) */
        if (desc && desc[0] && !has_cap(st, "project-info", "project create --description")) return 1;
        begin(&r, "projects.create");
        nmzp_mw_kstr(&r.w, "name", argv[2]);
        if (owner) nmzp_mw_kstr(&r.w, "owner", owner);
        if (desc && desc[0]) nmzp_mw_kstr(&r.w, "description", desc);
        if (nmzci_remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        nmzci_printf("Created project %s on %s (owner %s). `project use %s` works in it.\n", argv[2], nmzci_remote_where(st),
               str_or(rp.v, "owner", "?"), argv[2]);
        nmzci_reply_free(&rp);
        return 0;
    }
    if (!strcmp(sub, "delete")) {
        int force = take(&argc, argv, "--force", 0) != NULL;
        if (argc < 3) return nmzci_fail("usage: project delete NAME [--force] (--force: with its models and datasets)%s", "");
        begin(&r, "projects.delete");
        nmzp_mw_kstr(&r.w, "name", argv[2]);
        if (force) nmzp_mw_kbool(&r.w, "force", 1);
        if (nmzci_remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        nmzci_printf("Deleted project %s on %s%s.\n", argv[2], nmzci_remote_where(st), force ? " with its models and datasets" : "");
        nmzci_reply_free(&rp);
        return 0;
    }
    return nmzci_fail("usage: project create|list|show|set|delete|use ... (got '%s')", sub);
}

static int c_grant(nmzci_state *st, int argc, char **argv, int revoke) {
    req r;
    reply rp;
    const char *proj = take(&argc, argv, "--project", 1);
    if (!proj) proj = NMZCI_S(st->remote.project)[0] ? NMZCI_S(st->remote.project) : NULL;
    if (argc < (revoke ? 2 : 3)) return nmzci_fail(revoke ? "usage: revoke USER [--project P]%s" : "usage: grant USER reader|trainer|owner [--project P]%s", "");
    if (!proj) {
        nmzp_client *c = nmzci_remote_client(st);
        if (c && !c->connected) { /* the default project is told in WELCOME */
            begin(&r, "health");
            nmzci_remote_call(st, &r, &rp);
            nmzci_reply_free(&rp);
        }
        proj = c && c->default_project[0] ? c->default_project : "default";
    }
    begin(&r, revoke ? "projects.revoke" : "projects.grant");
    nmzp_mw_kstr(&r.w, "name", proj);
    nmzp_mw_kstr(&r.w, "user", argv[1]);
    if (!revoke) nmzp_mw_kstr(&r.w, "role", argv[2]);
    if (nmzci_remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    if (revoke) nmzci_printf("%s is no longer a member of project %s on %s.\n", argv[1], proj, nmzci_remote_where(st));
    else nmzci_printf("%s is %s of project %s on %s now.\n", argv[1], argv[2], proj, nmzci_remote_where(st));
    nmzci_reply_free(&rp);
    return 0;
}

/* ---------------------------------------------------------- settings */

/* --user U, --project P, --system: the target of settings.show / settings.set */
static void target(req *r, const char *user, const char *proj, int sys) {
    if (user) nmzp_mw_kstr(&r->w, "user", user);
    else if (proj) nmzp_mw_kstr(&r->w, "project", proj);
    else if (sys) nmzp_mw_kbool(&r->w, "system", 1);
}

static void setting_line(const char *k, const nmzp_val *v) {
    char *val; /* (the server's value, whole: it was val[64]) */
    const nmzp_val *x = nmzp_get(v, "value"), *here = nmzp_get(v, "set");
    long long n;
    if (nmzp_str(x)) val = nmzci_strdup(nmzp_str(x));
    else if (nmzp_int(x, &n)) val = nmzci_aprintf("%lld%s", n, n == 0 && (strstr(k, "quota") || strstr(k, "gpu")) ? " (unlimited)" : "");
    else val = nmzci_strdup("?");
    nmzci_printf("  %-24s %-26s from %-22s%s\n", k, val ? val : "?", str_or(v, "source", "?"), nmzp_is_nil(here) ? "" : "  (set here)");
    free(val);
}

static int show_settings(nmzci_state *st, const char *user, const char *proj, int sys, const char *only) {
    req r;
    reply rp;
    const nmzp_val *set;
    size_t i;
    begin(&r, "settings.show");
    target(&r, user, proj ? proj : user || sys ? NULL : NMZCI_S(st->remote.project)[0] ? NMZCI_S(st->remote.project) : NULL, sys);
    if (nmzci_remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    nmzci_printf("Settings of %s %s on %s (each value as strict as the level above allows: system -> user -> project):\n",
           str_or(rp.v, "level", "?"), str_or(rp.v, "target", ""), nmzci_remote_where(st));
    set = nmzp_get(rp.v, "settings");
    for (i = 0; set && i < set->n; i++)
        if (!only || strstr(set->items[i]->key, only)) setting_line(set->items[i]->key, set->items[i]);
    nmzci_remote_json_val("level", nmzp_get(rp.v, "level"));
    nmzci_remote_json_val("target", nmzp_get(rp.v, "target"));
    nmzci_remote_json_val("settings", set);
    if (nmzp_get(rp.v, "usage")) nmzci_remote_json_val("usage", nmzp_get(rp.v, "usage"));
    if (nmzp_get(rp.v, "usage")) {
        char b[32];
        fmt_bytes(int_or(rp.v, "usage", 0), b, sizeof b);
        nmzci_printf("  usage now: %s\n", b);
    }
    nmzci_reply_free(&rp);
    return 0;
}

/* (--system asks for the system level: the server says whether that may be changed) */
static int set_setting(nmzci_state *st, const char *user, const char *proj, int sys, const char *key, const char *value) {
    req r;
    reply rp;
    char *end;
    long long v; /* (a setting in bytes goes past 2^31: a long is 32-bit on Windows) */
    begin(&r, "settings.set");
    target(&r, user, proj ? proj : user || sys ? NULL : NMZCI_S(st->remote.project)[0] ? NMZCI_S(st->remote.project) : NULL, sys);
    nmzp_mw_kstr(&r.w, "key", key);
    if (!strcmp(value, "inherit")) nmzp_mw_knil(&r.w, "value");
    else if (!strcmp(value, "unlimited")) nmzp_mw_kint(&r.w, "value", 0);
    else if ((v = strtoll(value, &end, 10)), *value && !*end) nmzp_mw_kint(&r.w, "value", v);
    else nmzp_mw_kstr(&r.w, "value", value);
    if (nmzci_remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    {
        const nmzp_val *s = nmzp_get(nmzp_get(rp.v, "settings"), key);
        nmzci_printf("Set %s of %s %s on %s:\n", key, str_or(rp.v, "level", "?"), str_or(rp.v, "target", ""), nmzci_remote_where(st));
        if (s) setting_line(key, s);
    }
    nmzci_reply_free(&rp);
    return 0;
}

static int c_settings(nmzci_state *st, int argc, char **argv, const char *word) {
    const char *user = take(&argc, argv, "--user", 1), *proj = take(&argc, argv, "--project", 1);
    int sys = take(&argc, argv, "--system", 0) != NULL;
    const char *sub = argc > 1 ? argv[1] : "show";
    if (!strcmp(word, "quota")) {
        if (!strcmp(sub, "show")) return show_settings(st, user, proj, sys, "quota");
        if (!strcmp(sub, "set") && argc > 2) return set_setting(st, user, proj, sys, "quota_mb", argv[2]);
        return nmzci_fail("usage: quota show | quota set MB|unlimited|inherit [--user U | --project P]%s", "");
    }
    if (!strcmp(word, "retention")) {
        if (!strcmp(sub, "show")) return show_settings(st, user, proj, sys, "retention");
        if (!strcmp(sub, "set") && argc > 3) {
            const char *k = !strcmp(argv[2], "datasets") ? "dataset_retention"
                            : !strcmp(argv[2], "models") ? "model_retention"
                            : !strcmp(argv[2], "client-models") ? "client_model_retention"
                                                                 : NULL;
            if (!k) return nmzci_fail("retention set datasets|models|client-models POLICY, got '%s'", argv[2]);
            return set_setting(st, user, proj, sys, k, argv[3]);
        }
        return nmzci_fail("usage: retention show | retention set datasets|models|client-models POLICY|inherit [--user U | "
                        "--project P]\n  POLICY: keep, or delete_after_training, downloaded, ttl:HOURS (comma-separated)%s", "");
    }
    if (!strcmp(sub, "show")) return show_settings(st, user, proj, sys, NULL);
    if (!strcmp(sub, "set") && argc > 3) return set_setting(st, user, proj, sys, argv[2], argv[3]);
    return nmzci_fail("usage: settings show [--user U | --project P | --system] | settings set KEY VALUE|inherit%s", "");
}

/* ------------------------------------------------------------ tokens */

static int c_token(nmzci_state *st, int argc, char **argv) {
    req r;
    reply rp;
    const char *user = take(&argc, argv, "--user", 1), *scope = take(&argc, argv, "--scope", 1);
    const char *hours = take(&argc, argv, "--expires-hours", 1);
    int all = take(&argc, argv, "--all", 0) != NULL;
    const char *sub = argc > 1 ? argv[1] : "list";
    if (!strcmp(sub, "create")) {
        unsigned char rnd[24], key[32];
        char hex[49], token[60];
        if (argc < 3) return nmzci_fail("usage: token create NAME [--scope read|train|admin] [--expires-hours H] [--user U]%s", "");
        if (nmzp_random(rnd, sizeof rnd)) return nmzci_fail("the random generator failed%s", "");
        nmzp_hex(rnd, sizeof rnd, hex);
        snprintf(token, sizeof token, "nmz_%s", hex); /* drawn here: only its SHA-256 travels */
        nmzp_auth_key(token, strlen(token), key);
        begin(&r, "tokens.create");
        nmzp_mw_kstr(&r.w, "name", argv[2]);
        nmzp_mw_kstr(&r.w, "scope", scope ? scope : "train");
        nmzp_mw_kbin(&r.w, "key", key, 32);
        if (user) nmzp_mw_kstr(&r.w, "user", user);
        if (hours) nmzp_mw_kint(&r.w, "expires_hours", atoll(hours));
        if (nmzci_remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        nmzci_printf("Created API token %s (scope %s) on %s:\n  %s\nIt is shown this once and stored hashed on the server: put it in "
               "a profile (`token = ...`).\n",
               argv[2], scope ? scope : "train", nmzci_remote_where(st), token);
        memset(token, 0, sizeof token);
        nmzci_reply_free(&rp);
        return 0;
    }
    if (!strcmp(sub, "list")) {
        const nmzp_val *it;
        size_t i;
        begin(&r, "tokens.list");
        if (user) nmzp_mw_kstr(&r.w, "user", user);
        if (all) nmzp_mw_kbool(&r.w, "all", 1);
        if (nmzci_remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        nmzci_printf("API tokens on %s:\n", nmzci_remote_where(st));
        it = nmzp_get(rp.v, "items");
        nmzci_remote_json_val("tokens", it);
        for (i = 0; it && i < it->n; i++) {
            char used[32], exp[32];
            fmt_time(int_or(it->items[i], "last_used", 0), used, sizeof used);
            fmt_time(int_or(it->items[i], "expires", 0), exp, sizeof exp);
            nmzci_printf("  %-14s %-16s %-16s key id %s  expires %s  last used %s\n", str_or(it->items[i], "user", "?"),
                   str_or(it->items[i], "name", "?"), str_or(it->items[i], "scope", "?"), str_or(it->items[i], "key_id", "?"),
                   exp, used);
        }
        nmzci_reply_free(&rp);
        return 0;
    }
    if (!strcmp(sub, "delete")) {
        if (argc < 3) return nmzci_fail("usage: token delete NAME [--user U]%s", "");
        begin(&r, "tokens.delete");
        nmzp_mw_kstr(&r.w, "name", argv[2]);
        if (user) nmzp_mw_kstr(&r.w, "user", user);
        if (nmzci_remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        nmzci_printf("Deleted API token %s on %s.\n", argv[2], nmzci_remote_where(st));
        nmzci_reply_free(&rp);
        return 0;
    }
    return nmzci_fail("usage: token create|list|delete ... (got '%s')", sub);
}

/* -------------------------------------------------------------- jobs */

/* a job's progress in a few words: how far a running one is and its time left, what a waiting one waits for
 * ("after jN": the earlier job on its model), how long a finished one took (`jobs show` says the rest) */
static const char *job_progress(const nmzp_val *j, char *out, size_t n) {
    const char *state = str_or(j, "state", "?");
    long long done = int_or(j, "done", 0), total = int_or(j, "total", 0);
    int paused = 0;
    double el = 0, su = 0;
    nmzp_get_num(nmzp_get(j, "progress"), "elapsed_s", &el);
    if (!strcmp(state, "preparing")) {
        nmzp_get_num(j, "setup_s", &su);
        snprintf(out, n, "preparing %s", CLI_DUR(su));
    } else if (!strcmp(state, "running") || !strcmp(state, "cancelling")) {
        if (total > 0 && done > 0)
            snprintf(out, n, "%d%%, %s left", (int)(100 * done / total), CLI_DUR(el * (double)(total - done) / (double)done));
        else snprintf(out, n, "starting");
    } else if (!strcmp(state, "queued") || !strcmp(state, "held")) {
        if (nmzp_bool(nmzp_get(j, "paused"), &paused) && paused) snprintf(out, n, "paused");
        else if (nmzp_get_str(j, "after")) snprintf(out, n, "after %s", nmzp_get_str(j, "after"));
        else snprintf(out, n, "%s", nmzp_get_str(j, "waiting") ? "waiting" : "next");
    } else if (!strcmp(state, "succeeded")) {
        snprintf(out, n, "done in %s", CLI_DUR(el));
    } else {
        snprintf(out, n, total > 0 && done > 0 ? "stopped at %d%%" : "-", (int)(total > 0 ? 100 * done / total : 0));
    }
    return out;
}

/* one line a job: id, type, state, progress, model, dataset, created */
static void job_line(const nmzp_val *j) {
    char when[32], prog[64];
    fmt_time(int_or(j, "created", 0), when, sizeof when);
    nmzci_printf("  %-7s %-10s %-11s %-22s %-18s %-24.24s %s\n", str_or(j, "id", "?"), str_or(j, "type", "train"),
           str_or(j, "state", "?"), job_progress(j, prog, sizeof prog), str_or(j, "model", "?"), str_or(j, "dataset", "?"),
           strlen(when) > 5 ? when + 5 : when); /* MM-DD HH:MM */
}

#define JOB_HEAD "  %-7s %-10s %-11s %-22s %-18s %-24s %s\n", "job", "type", "state", "progress", "model", "dataset", "created"

static int list_jobs(nmzci_state *st, const char *state, const char *batch, const char *tag, int all, long long limit,
                     const char *heading) {
    req r;
    reply rp;
    char *cursor = NULL;
    long long shown = 0;
    int first = 1;
    nmzci_json_begin_arr("jobs");
    do { /* page after page (client.conf's page_size at a time, 1000: it was fixed) */
        const nmzp_val *it;
        size_t i;
        long long page = nmzci_page_size(st), want = limit - shown > page ? page : limit - shown;
        begin(&r, "jobs.list");
        if (state) nmzp_mw_kstr(&r.w, "state", state);
        if (batch) nmzp_mw_kstr(&r.w, "batch", batch);
        if (tag) nmzp_mw_kstr(&r.w, "tag", tag);
        if (all) nmzp_mw_kbool(&r.w, "all_projects", 1);
        nmzp_mw_kint(&r.w, "limit", want);
        if (cursor) nmzp_mw_kstr(&r.w, "cursor", cursor);
        if (nmzci_remote_call(st, &r, &rp)) {
            free(cursor);
            nmzci_json_end_arr(); /* (the step's JSON stays whole: the jobs so far, then the error) */
            return fail_reply(st, &rp);
        }
        if (first) { /* the count is of the jobs the filters let through (each filter whole) */
            nmzci_printf("%s on %s (%lld%s%s%s%s%s%s%s, newest first):\n", heading, nmzci_remote_where(st),
                   int_or(rp.v, "total", 0), state ? " with state " : "", state ? state : "", batch ? " in batch " : "",
                   batch ? batch : "", tag ? " tagged " : "", tag ? tag : "", state || batch || tag ? "" : " in all");
            nmzci_printf(JOB_HEAD);
            first = 0;
        }
        it = nmzp_get(rp.v, "items");
        for (i = 0; it && i < it->n; i++) {
            job_line(it->items[i]);
            nmzci_remote_json_val(NULL, it->items[i]);
        }
        shown += it ? (long long)it->n : 0;
        nmzci_set_cursor(&cursor, str_or(rp.v, "next", ""));
        if (cursor && shown >= limit) nmzci_printf("  ... more: --limit N shows more\n");
        nmzci_reply_free(&rp);
    } while (cursor && shown < limit);
    free(cursor);
    nmzci_json_end_arr();
    return 0;
}

/* a job's newest --sample text on one line (line ends shown as such), at most `max` characters of it */
static void sample_line(const nmzp_val *j, const char *indent, size_t max) {
    const nmzp_val *t = nmzp_get(nmzp_get(j, "sample"), "texts");
    const nmzp_val *last = t && t->type == NMZP_ARRAY && t->n ? nmzp_at(t, t->n - 1) : NULL;
    size_t n = 0, k;
    const char *p = last ? text_of(last, "text", &n) : NULL;
    if (!p) return;
    nmzci_printf("%ssample after epoch %lld: %s", indent, int_or(last, "epoch", 0), str_or(nmzp_get(j, "sample"), "prime", ""));
    for (k = 0; k < n && k < max; k++) {
        if (p[k] == '\n') nmzci_printf("%s", nmzci_char_label('\n', (char[8]){0}, 8));
        else if (p[k] == '\r' || p[k] == '\t') nmzci_putchar(' ');
        else nmzci_putchar(p[k]);
    }
    nmzci_printf("%s\n", k < n ? " ..." : "");
}

/* how a job was resumed after a restart, and its place in a plan */
static void plan_lines(const nmzp_val *j, const char *indent) {
    const nmzp_val *rs = nmzp_get(j, "resumed"), *sg = nmzp_get(j, "stage");
    if (nmzp_get(sg, "k")) nmzci_printf("%sstage %lld of %lld of its plan\n", indent, int_or(sg, "k", 0), int_or(sg, "n", 0));
    if (nmzp_get(rs, "epoch")) {
        long long b = int_or(rs, "batch", 0), t = int_or(rs, "times", 1);
        nmzci_printf("%sresumed after a server restart from its checkpoint: epoch %lld", indent, int_or(rs, "epoch", 0));
        if (b > 0) nmzci_printf(" after batch %lld", b);
        else nmzci_printf(" from its start");
        if (t > 1) nmzci_printf(" (resumed %lld times)", t);
        nmzci_printf("\n");
    }
}

static int job_op(nmzci_state *st, const char *op, const char *id, const char *verb) {
    req r;
    reply rp;
    begin(&r, op);
    nmzp_mw_kstr(&r.w, "id", id);
    if (!strcmp(op, "jobs.status") && nmzci_json_enabled()) { /* --json has every epoch, as "history" */
        nmzp_client *c = nmzci_remote_client(st);
        nmzp_error ce = {0};
        if (c && (c->connected || nmzp_client_connect(c, &ce) == 0) && nmzp_client_has(c, "job-metrics"))
            nmzp_mw_kbool(&r.w, "history", 1);
        nmzp_error_clear(&ce);
    }
    if (nmzci_remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    nmzci_printf("%s %s:\n", verb, id);
    job_line(rp.v);
    nmzci_remote_json_val("job", rp.v);
    { /* the details the list leaves out: what it waits for, its error, its batch and tags */
        const nmzp_val *tv = nmzp_get(rp.v, "tags");
        int paused = 0;
        size_t t;
        if (nmzp_bool(nmzp_get(rp.v, "paused"), &paused) && paused) {
            const char *wt = nmzp_get_str(rp.v, "waiting");
            if (wt && !strncmp(wt, "paused: ", 8)) nmzci_printf("           %s\n", wt); /* the server's: refused for memory, or it failed (2.3.0) */
            else nmzci_printf("           paused: `jobs resume %s` lets it start\n", id);
        }
        else if (nmzp_get_str(rp.v, "waiting")) nmzci_printf("           waiting %s\n", nmzp_get_str(rp.v, "waiting"));
        if (nmzp_get(rp.v, "error") && !nmzp_is_nil(nmzp_get(rp.v, "error")))
            nmzci_printf("           error: %s\n", str_or(nmzp_get(rp.v, "error"), "message",
                                                      str_or(nmzp_get(rp.v, "error"), "name", "?"))); /* (its words) */
        if (nmzp_get_str(rp.v, "batch")) nmzci_printf("           in batch %s\n", nmzp_get_str(rp.v, "batch"));
        for (t = 0; tv && t < tv->n; t++)
            nmzci_printf("%s%s%s", t ? "," : "           tags: ", nmzp_str(tv->items[t]) ? nmzp_str(tv->items[t]) : "",
                   t + 1 == tv->n ? "\n" : "");
    }
    if (!strcmp(op, "jobs.status") && nmzp_get(rp.v, "result") && !nmzp_is_nil(nmzp_get(rp.v, "result"))) {
        const nmzp_val *res = nmzp_get(rp.v, "result");
        double loss = 0, su = 0;
        const char *type = str_or(rp.v, "type", "train");
        nmzp_get_num(res, "loss", &loss);
        if (!strcmp(type, "train")) {
            long long bs = int_or(res, "batch_size", 0), acc = int_or(res, "accumulate", 1);
            nmzci_printf("           result: %lld epoch%s, loss %g", int_or(res, "epochs", 0), CLI_S(int_or(res, "epochs", 0)), loss);
            if (bs > 0 && acc > 1) nmzci_printf(", batch %lld x %lld = %lld an update", bs, acc, bs * acc);
            nmzci_printf("\n");
            { /* (round 6a, val-per-file) each validation dataset's loss at the best epoch, with its name */
                const nmzp_val *vl = nmzp_get(res, "val_losses"), *va = nmzp_get(res, "val_accuracies");
                const nmzp_val *names = nmzp_get(rp.v, "validations");
                size_t q;
                for (q = 0; vl && vl->type == NMZP_ARRAY && q < vl->n; q++) {
                    double l = NAN, a = NAN;
                    const char *nm = names && names->type == NMZP_ARRAY && q < names->n ? nmzp_str(names->items[q]) : NULL;
                    nmzp_num(vl->items[q], &l);
                    if (va && va->type == NMZP_ARRAY && q < va->n) nmzp_num(va->items[q], &a);
                    if (nm) nmzci_printf("           validation %s: loss %.6g", nm, l);
                    else nmzci_printf("           validation file %zu: loss %.6g", q + 1, l);
                    if (!isnan(a)) nmzci_printf(", accuracy %.1f%%", 100.0 * a);
                    nmzci_printf("\n");
                }
            }
        }
        else if (!strcmp(type, "predict"))
            nmzci_printf("           result: %lld row%s (`jobs output %s --out FILE` fetches %s)\n", int_or(res, "rows", 0),
                   CLI_S(int_or(res, "rows", 0)), id, int_or(res, "rows", 0) == 1 ? "it" : "them");
        else { /* a cancel's: the groups it finished, of groups_total */
            long long ng = nmzp_get(res, "groups") ? (long long)nmzp_get(res, "groups")->n : 0;
            long long total = int_or(res, "groups_total", ng);
            nmzci_printf("           result: %lld group%s", ng, CLI_S(ng));
            if (total > ng) nmzci_printf(" of %lld", total);
            nmzci_printf(" (`jobs output %s` ranks them)\n", id);
        }
        if (nmzp_get_num(rp.v, "setup_s", &su)) nmzci_printf("           setup (model and data): %s\n", CLI_DUR(su));
    } else if (!strcmp(op, "jobs.status")) {
        double su = 0;
        if (nmzp_get_num(rp.v, "setup_s", &su))
            nmzci_printf("           setup (model and data): %s%s\n", CLI_DUR(su),
                   !strcmp(str_or(rp.v, "state", ""), "preparing") ? " so far" : "");
    }
    { /* a running importance job: the groups finished so far, each final (all its repeats) */
        const nmzp_val *pv = nmzp_get(rp.v, "partial"), *gv = nmzp_get(pv, "groups");
        size_t g;
        if (gv && gv->type == NMZP_ARRAY) {
            nmzci_printf("           groups finished: %zu of %lld, loss increase [95%% interval] over %lld repeat%s "
                   "(`jobs output %s` ranks them):\n",
                   gv->n, int_or(pv, "groups_total", 0), int_or(pv, "repeats", 0),
                   CLI_S(int_or(pv, "repeats", 0)), id);
            for (g = 0; g < gv->n && g < 40; g++) {
                double d = NAN, c = NAN;
                nmzp_get_num(gv->items[g], "delta", &d);
                nmzp_get_num(gv->items[g], "ci95", &c);
                if (isnan(c)) nmzci_printf("             %-24.24s %.4g\n", str_or(gv->items[g], "name", "?"), d);
                else nmzci_printf("             %-24.24s %.4g [%.4g, %.4g]\n", str_or(gv->items[g], "name", "?"), d, d - c, d + c);
            }
            if (gv->n > 40) nmzci_printf("             ... (%zu more; --json has them all)\n", gv->n - 40);
        }
    }
    if (nmzp_get_str(rp.v, "output_model")) nmzci_printf("           trained model: %s\n", nmzp_get_str(rp.v, "output_model"));
    if (nmzp_get_str(rp.v, "from_model")) /* train --as NAME: a copy of this one */
        nmzci_printf("           copied from: %s\n", nmzp_get_str(rp.v, "from_model"));
    { /* (round 5e) the server's notes, as written: a weights-only version it trains from (its optimizer's state from
       * zero); the parts of a plan's dataset its stage cuts (split-on-demand) */
        const nmzp_val *nv = nmzp_get(rp.v, "notes"), *pv = nmzp_get(rp.v, "parts");
        size_t k;
        char b[32];
        for (k = 0; nv && nv->type == NMZP_ARRAY && k < nv->n; k++)
            if (nmzp_str(nv->items[k])) nmzci_printf("           note: %s\n", nmzp_str(nv->items[k]));
        const char *jst = str_or(rp.v, "state", "");
        int waiting = strcmp(jst, "succeeded") && strcmp(jst, "failed") && strcmp(jst, "cancelled") &&
                      strcmp(jst, "interrupted"); /* (not ended: its part is cut when it starts, or again on a resume) */
        for (k = 0; pv && pv->type == NMZP_ARRAY && k < pv->n; k++) {
            int on = 0;
            nmzp_get_bool(pv->items[k], "on_disk", &on);
            size_words(int_or(pv->items[k], "bytes", 0), b, sizeof b);
            nmzci_printf("           part %s of %s: %s, %s\n", str_or(pv->items[k], "name", "?"), str_or(pv->items[k], "dataset", "?"),
                         b, on ? "cut (on the server's disk while its stage reads it)"
                            : waiting ? "not on disk (cut when its stage starts)"
                                      : "not on disk (deleted when its stage ended)");
        }
    }
    {
        int gone = 0;
        if (nmzp_get_bool(rp.v, "model_gone", &gone) && gone) /* status MODEL no longer lists it */
            nmzci_printf("           model %s: deleted (or replaced) since; not the model of that name now\n",
                   str_or(rp.v, "model", "?"));
    }
    if (nmzp_get_str(nmzp_get(rp.v, "checkpoint"), "model")) /* the checkpoint's name and epoch */
        nmzci_printf("           checkpoint: %s (epoch %lld)\n", nmzp_get_str(nmzp_get(rp.v, "checkpoint"), "model"),
               int_or(nmzp_get(rp.v, "checkpoint"), "epoch", 0));
    plan_lines(rp.v, "           ");
    {
        const nmzp_val *t = nmzp_get(nmzp_get(rp.v, "sample"), "texts");
        size_t k;
        for (k = 0; t && t->type == NMZP_ARRAY && k < t->n; k++) { /* every sample it kept, the newest last */
            size_t n = 0;
            const char *x = text_of(nmzp_at(t, k), "text", &n);
            nmzci_printf("           sample after epoch %lld: %s", int_or(nmzp_at(t, k), "epoch", 0),
                         str_or(nmzp_get(rp.v, "sample"), "prime", ""));
            nmzci_fwrite_out(x ? x : "", 1, n); /* (its bytes: a zero byte too) */
            nmzci_printf("\n");
        }
    }
    nmzci_printf("           attempt %lld, project %s, owner %s\n", int_or(rp.v, "attempt", 1), str_or(rp.v, "project", "?"),
           str_or(rp.v, "owner", "?"));
    nmzci_reply_free(&rp);
    return 0;
}

#define JOBS_USAGE                                                                                                     \
    "usage: jobs list [--state S] [--queue-batch B] [--tag T] [--all-projects] [--limit N] | jobs show ID [--follow] | "  \
    "jobs wait ID|MODEL... | jobs cancel|retry|delete ID... | jobs prune [--older-than AGE] [--model M] [--tag T] [--state S] "  \
    "[--dry-run] | jobs output ID [--out FILE] | jobs queue | jobs pause|resume ID | "                                   \
    "jobs move ID --first|--before ID2"

/* the server can do it, or a clear error (an older server) */
int nmzci_remote_has_cap(nmzci_state *st, const char *cap, const char *what) {
    nmzp_client *c = nmzci_remote_client(st);
    nmzp_error e = {0};
    if (c && !c->connected && nmzp_client_connect(c, &e) != 0) {
        nmzci_eprintf("error: %s: %s\n", nmzci_remote_where(st), nmzp_error_message(&e));
        nmzp_error_clear(&e);
        return 0;
    }
    nmzp_error_clear(&e);
    if (c && !nmzp_client_has(c, cap)) {
        char *lacks = nmzci_server_lacks(st, NULL);
        nmzci_eprintf("error: %s cannot do %s (no capability %s: it runs %s)\nhint: update the server%s%s\n",
                nmzci_remote_where(st), what, cap, nmzci_server_build(st), nmzci_verbose() ? "; it lacks: " : "",
                nmzci_verbose() ? NMZCI_S(lacks) : "");
        free(lacks);
        return 0;
    }
    return 1;
}

/* job id's state on the server ("queued", "cancelling", ...) into buf; 0, or 1 (nothing said) when it cannot be read */
static int job_state(nmzci_state *st, const char *id, char *buf, size_t n) {
    req r;
    reply rp;
    int rc = 1;
    begin(&r, "jobs.status");
    nmzp_mw_kstr(&r.w, "id", id);
    if (!nmzci_remote_call(st, &r, &rp) && nmzp_get_str(rp.v, "state")) {
        snprintf(buf, n, "%s", nmzp_get_str(rp.v, "state"));
        rc = 0;
    }
    nmzci_reply_free(&rp);
    return rc;
}

/* ids (n of them), each by one(st, id) in turn and reported (one the server refuses, with its reason), each in its
 * own --json block; "K of N WHAT VERB" ("job(s)", "batch(es)") when there are several, and --json's VERB: K and
 * TOTAL: N; the number done */
static int each_id(nmzci_state *st, int n, char **ids, int (*one)(nmzci_state *, const char *), const char *what,
                   const char *total, const char *verb) {
    int k, ok = 0;
    for (k = 0; k < n; k++) {
        nmzci_json_begin_obj(ids[k]);
        ok += !one(st, ids[k]);
        nmzci_json_end_obj();
    }
    if (n > 1) nmzci_printf("%d of %d %s %s\n", ok, n, what, verb);
    nmzci_json_int(verb, ok);
    nmzci_json_int(total, n);
    return ok;
}

/* jobs cancel: a job the server will not cancel because it has ended is reported with its state (cancelled already,
 * by an earlier job's cancel on its model, counts as cancelled) */
static int cancel_one(nmzci_state *st, const char *id) {
    req r;
    reply rp;
    char state[24];
    begin(&r, "jobs.cancel");
    nmzp_mw_kstr(&r.w, "id", id);
    if (!nmzci_remote_call(st, &r, &rp)) {
        nmzci_printf("Cancelling job %s:\n", id);
        job_line(rp.v);
        nmzci_remote_json_val("job", rp.v);
        nmzci_reply_free(&rp);
        return 0;
    }
    if (rp.status == 1 && rp.e.code == NMZP_E_CONFLICT && !job_state(st, id, state, sizeof state)) {
        nmzci_printf("Job %s has already %s\n", id, !strcmp(state, "interrupted") ? "been interrupted" : state);
        nmzci_json_str("state", state);
        nmzci_reply_free(&rp);
        return strcmp(state, "cancelled") != 0;
    }
    return fail_reply(st, &rp);
}

/* jobs cancel ID...: each job cancelled and reported in turn; 0 when afterwards none of them is still queued or
 * running (being stopped is "cancelling") and each was found */
static int cancel_jobs(nmzci_state *st, int n, char **ids) {
    int k, left = 0;
    each_id(st, n, ids, cancel_one, "job(s)", "jobs", "cancelled");
    for (k = 0; k < n; k++) {
        char state[24];
        if (job_state(st, ids[k], state, sizeof state)) left++;
        else if (strcmp(state, "cancelled") && strcmp(state, "cancelling") && strcmp(state, "succeeded") &&
                 strcmp(state, "failed") && strcmp(state, "interrupted")) {
            nmzci_eprintf("error: job %s is still %s\n", ids[k], state);
            left++;
        }
    }
    return left ? 1 : 0;
}

static int retry_one(nmzci_state *st, const char *id) { return job_op(st, "jobs.retry", id, "Queued again: job"); }


static int delete_jobs(nmzci_state *st, int n, char **ids, int batches) {
    int k, rc = 0;
    if (!has_cap(st, "jobs-delete", batches ? "batch delete" : "jobs delete")) return 1;
    for (k = 0; k < n; k++) {
        req r;
        reply rp;
        begin(&r, batches ? "batches.delete" : "jobs.delete");
        nmzp_mw_kstr(&r.w, "id", ids[k]);
        if (nmzci_remote_call(st, &r, &rp)) {
            rc = fail_reply(st, &rp);
            continue;
        }
        if (batches) nmzci_printf("Deleted batch %s and its %lld job(s) on %s.\n", ids[k], int_or(rp.v, "jobs", 0), nmzci_remote_where(st));
        else nmzci_printf("Deleted job %s on %s.\n", ids[k], nmzci_remote_where(st));
        nmzci_reply_free(&rp);
    }
    return rc;
}

/* jobs prune: the finished jobs (succeeded, failed, cancelled) now, those the filters let through, and the
 * batches they leave empty; --dry-run lists them only */
static int prune_jobs(nmzci_state *st, const char *older, const char *model, const char *tag, const char *state, int all,
                      int dry) {
    req r;
    reply rp;
    const nmzp_val *d, *b;
    long long age = older ? nmzci_parse_duration(older) : 0, followed = 0;
    size_t k;
    if (age < 0) return nmzci_fail("--older-than takes an age: 90m, 72h, 3d (got '%s')", older);
    if (!has_cap(st, "jobs-prune", "jobs prune")) return 1;
    begin(&r, "jobs.prune");
    if (age > 0) nmzp_mw_kint(&r.w, "older_than", age);
    if (model) nmzp_mw_kstr(&r.w, "model", model);
    if (tag) nmzp_mw_kstr(&r.w, "tag", tag);
    if (state) nmzp_mw_kstr(&r.w, "state", state);
    if (all) nmzp_mw_kbool(&r.w, "all_projects", 1);
    if (dry) nmzp_mw_kbool(&r.w, "dry_run", 1);
    if (nmzci_remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    d = nmzp_get(rp.v, "deleted");
    b = nmzp_get(rp.v, "batches");
    nmzp_get_int(rp.v, "followed", &followed);
    nmzci_printf("%s %zu finished job%s", dry ? "Would delete" : "Deleted", (size_t)(d ? d->n : 0),
           CLI_S(d ? d->n : 0));
    if (b && b->n) nmzci_printf(" and %zu empty batch%s", b->n, b->n == 1 ? "" : "es");
    nmzci_printf(" on %s%s\n", nmzci_remote_where(st), d && d->n ? ":" : ".");
    for (k = 0; d && k < d->n; k++) nmzci_printf("%s%s", k % 12 ? " " : "  ", nmzp_str(d->items[k]) ? nmzp_str(d->items[k]) : "?");
    if (d && d->n) nmzci_printf("\n");
    for (k = 0; b && k < b->n; k++) nmzci_printf("%s%s", k ? " " : "  batches: ", nmzp_str(b->items[k]) ? nmzp_str(b->items[k]) : "?");
    if (b && b->n) nmzci_printf("\n");
    if (followed > 0) nmzci_printf("  kept %lld being followed right now\n", followed);
    nmzci_remote_json_val("pruned", rp.v);
    nmzci_reply_free(&rp);
    return 0;
}

/* the waiting jobs in the order they start (jobs.list queued + held, by "order": nmzci_queue_sort) */
typedef struct queue_args {
    const char *state, *tag;
    int all;
} queue_args;

static void queue_list_args(nmzp_mw *w, void *user) {
    const queue_args *a = user;
    nmzp_mw_kstr(w, "state", a->state);
    if (a->tag) nmzp_mw_kstr(w, "tag", a->tag);
    if (a->all) nmzp_mw_kbool(w, "all_projects", 1);
}

static int jobs_queue(nmzci_state *st, const char *tag, int all) {
    static const char *const states[2] = {"queued", "held"};
    nmzci_pages pg[2];
    reply fail;
    const nmzp_val **q = NULL;
    size_t n = 0, i;
    int s, rc = 0;
    if (!has_cap(st, "job-queue", "jobs queue")) return 1;
    memset(pg, 0, sizeof pg);
    for (s = 0; s < 2; s++) { /* every page of each */
        queue_args a;
        a.state = states[s];
        a.tag = tag;
        a.all = all;
        if (nmzci_remote_list(st, "jobs.list", queue_list_args, &a, &pg[s], &fail)) {
            rc = fail_reply(st, &fail);
            nmzci_pages_free(&pg[0]);
            return rc;
        }
    }
    if (pg[0].count + pg[1].count && !(q = malloc((pg[0].count + pg[1].count) * sizeof *q))) {
        nmzci_pages_free(&pg[0]);
        nmzci_pages_free(&pg[1]);
        return nmzci_fail("out of memory%s", NULL);
    }
    for (s = 0; s < 2; s++)
        for (i = 0; i < pg[s].count; i++) q[n++] = pg[s].items[i];
    nmzci_queue_sort(q, n);
    nmzci_printf("Queue on %s: %zu waiting job%s, in the order they start%s\n", nmzci_remote_where(st), n, n == 1 ? "" : "s",
           n ? " (each when its model's earlier jobs are done and the limits allow)" : "");
    if (n) {
        nmzci_printf("  %-3s", "#");
        nmzci_printf(JOB_HEAD);
    }
    nmzci_json_begin_arr("queue");
    for (i = 0; i < n; i++) {
        nmzci_printf("  %-3zu", i + 1);
        job_line(q[i]);
        nmzci_remote_json_val(NULL, q[i]);
    }
    nmzci_json_end_arr();
    free((void *)q);
    nmzci_pages_free(&pg[0]);
    nmzci_pages_free(&pg[1]);
    return 0;
}

/* jobs move ID --first | --before ID2 */
static int jobs_move(nmzci_state *st, const char *id, const char *before, int first) {
    req r;
    reply rp;
    if (!before == !first) return nmzci_fail("usage: jobs move ID --first | jobs move ID --before ID2%s", NULL);
    if (!has_cap(st, "job-queue", "jobs move")) return 1;
    begin(&r, "jobs.move");
    nmzp_mw_kstr(&r.w, "id", id);
    if (before) nmzp_mw_kstr(&r.w, "before", before);
    else nmzp_mw_kbool(&r.w, "first", 1);
    if (nmzci_remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    nmzci_printf("Moved job %s %s%s; `jobs queue` shows the order\n", id, before ? "before job " : "first in the queue",
           before ? before : "");
    nmzci_remote_json_val("job", rp.v);
    nmzci_reply_free(&rp);
    return 0;
}

static int c_jobs(nmzci_state *st, int argc, char **argv) {
    const char *state = take(&argc, argv, "--state", 1), *batch = take(&argc, argv, "--queue-batch", 1);
    const char *lim = take(&argc, argv, "--limit", 1), *out = take(&argc, argv, "--out", 1), *tag = take(&argc, argv, "--tag", 1);
    int all = take(&argc, argv, "--all-projects", 0) != NULL, follow = take(&argc, argv, "--follow", 0) != NULL;
    const char *before = take(&argc, argv, "--before", 1);
    int first = take(&argc, argv, "--first", 0) != NULL, dry = take(&argc, argv, "--dry-run", 0) != NULL;
    const char *older = take(&argc, argv, "--older-than", 1), *model = take(&argc, argv, "--model", 1);
    const char *sub = argc > 1 ? argv[1] : "list";
    long long limit = lim ? atoll(lim) : 50;
    if (!batch) batch = take(&argc, argv, "--batch", 1); /* the older spelling: a queue's batch here, never a mini-batch */
    if (limit < 1) limit = 1;
    if (!strcmp(sub, "list")) return list_jobs(st, state, batch, tag, all, limit, "Jobs");
    if (!strcmp(sub, "queue")) return jobs_queue(st, tag, all);
    if (!strcmp(sub, "prune")) {
        if (argc > 2) return nmzci_fail("jobs prune takes options only, got '%s'", argv[2]);
        return prune_jobs(st, older, model, tag, state, all, dry);
    }
    if (argc < 3) return nmzci_fail(JOBS_USAGE "%s", "");
    if (!strcmp(sub, "show") && follow) return nmzci_remote_jobs_follow(st, argv[2]); /* the progress, live, to the end */
    if (!strcmp(sub, "show")) return job_op(st, "jobs.status", argv[2], "Job");
    if (!strcmp(sub, "cancel")) return cancel_jobs(st, argc - 2, argv + 2);
    if (!strcmp(sub, "retry")) return each_id(st, argc - 2, argv + 2, retry_one, "job(s)", "jobs", "retried") == argc - 2 ? 0 : 1;
    if (!strcmp(sub, "pause") || !strcmp(sub, "resume")) {
        if (!has_cap(st, "job-queue", !strcmp(sub, "pause") ? "jobs pause" : "jobs resume")) return 1;
        return job_op(st, !strcmp(sub, "pause") ? "jobs.pause" : "jobs.resume", argv[2],
                      !strcmp(sub, "pause") ? "Paused job" : "Resumed job");
    }
    if (!strcmp(sub, "move")) return jobs_move(st, argv[2], before, first);
    if (!strcmp(sub, "wait")) return nmzci_remote_jobs_wait(st, argc - 2, argv + 2, 1);
    if (!strcmp(sub, "delete")) return delete_jobs(st, argc - 2, argv + 2, 0);
    if (!strcmp(sub, "output")) return nmzci_remote_jobs_output(st, argv[2], out ? out : argc > 3 ? argv[3] : "-");
    return nmzci_fail(JOBS_USAGE " (got '%s')", sub);
}

/* ", N held for room in the queue" when a batch has jobs past the queue's limits */
static const char *held_words(const nmzp_val *b, char *buf, size_t n) {
    long long h = int_or(nmzp_get(b, "counts"), "held", 0), p = int_or(b, "paused", 0);
    size_t k;
    buf[0] = '\0';
    if (h > 0) snprintf(buf, n, ", %lld held for room in the queue", h);
    k = strlen(buf);
    if (p > 0 && k < n) /* (round 6a, batch-pause) waiting jobs held back until `batch resume` (or the server's own) */
        snprintf(buf + k, n - k, ", %lld paused", p);
    return buf;
}

/* the newest `limit` batches, page after page (client.conf's page_size at a time): *out to free; *more: there
 * are others; *total: the server's count (-1: it gave none). 0 = ok; else *fail is the answer that failed */
static int read_batches(nmzci_state *st, long long limit, nmzci_pages *out, int *more, long long *total, reply *fail) {
    char *cursor = NULL;
    memset(out, 0, sizeof *out);
    memset(fail, 0, sizeof *fail);
    *more = 0;
    *total = -1;
    do {
        req r;
        reply rp, *grown;
        const nmzp_val *it, **items;
        long long page = nmzci_page_size(st);
        size_t i, want = (size_t)(limit - (long long)out->count > page ? page : limit - (long long)out->count);
        begin(&r, "batches.list");
        nmzp_mw_kint(&r.w, "limit", (long long)want);
        if (cursor) nmzp_mw_kstr(&r.w, "cursor", cursor);
        if (nmzci_remote_call(st, &r, &rp)) {
            nmzci_pages_free(out);
            free(cursor);
            *fail = rp;
            return 1;
        }
        if (*total < 0 && nmzp_get(rp.v, "total")) *total = int_or(rp.v, "total", 0);
        it = nmzp_get(rp.v, "items");
        grown = realloc(out->pages, (out->page_count + 1) * sizeof *grown);
        items = grown && it && it->n ? realloc((void *)out->items, (out->count + it->n) * sizeof *items) : NULL;
        if (grown) out->pages = grown;
        if (!grown || (it && it->n && !items)) {
            nmzci_reply_free(&rp);
            nmzci_pages_free(out);
            free(cursor);
            fail->status = -1;
            nmzp_error_say(&fail->e, "out of memory");
            return 1;
        }
        out->pages[out->page_count++] = rp;
        if (items) out->items = items;
        for (i = 0; it && i < it->n && (long long)out->count < limit; i++) out->items[out->count++] = it->items[i];
        nmzci_set_cursor(&cursor, nmzp_get_str(rp.v, "next") && it && it->n ? nmzp_get_str(rp.v, "next") : "");
    } while (cursor && (long long)out->count < limit);
    *more = cursor != NULL;
    free(cursor);
    return 0;
}

static void batch_line(const nmzp_val *b) {
    long long done = int_or(b, "done", 0), total = int_or(b, "total", 0);
    char when[32], held[96];
    fmt_time(int_or(b, "created", 0), when, sizeof when);
    nmzci_printf("  %-8s %-11s jobs %lld/%lld finished%s, %lld/%lld%s mini-batches  %s  %s%s%s\n", str_or(b, "id", "?"),
           str_or(b, "state", "?"), int_or(b, "jobs_finished", 0), int_or(b, "jobs", 0), held_words(b, held, sizeof held),
           done, total, int_or(b, "total_unknown", 0) ? "+" : "", str_or(b, "owner", "?"), when,
           nmzp_get_str(b, "label") ? "  " : "", str_or(b, "label", ""));
}

/* batch show|cancel B: the batch, then its jobs */
static int batch_show_one(nmzci_state *st, const char *id) {
    req r;
    reply rp;
    begin(&r, "batches.status");
    nmzp_mw_kstr(&r.w, "id", id);
    if (nmzci_remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    nmzci_printf("Batch %s on %s:\n", id, nmzci_remote_where(st));
    batch_line(rp.v);
    nmzci_reply_free(&rp);
    return list_jobs(st, NULL, id, NULL, 0, LLONG_MAX, "Its jobs"); /* (every one: 1000 at most before) */
}

static int batch_cancel_one(nmzci_state *st, const char *id) {
    req r;
    reply rp;
    begin(&r, "batches.cancel");
    nmzp_mw_kstr(&r.w, "id", id);
    if (nmzci_remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    nmzci_printf("Cancelled the queued and running jobs of batch %s on %s:\n", id, nmzci_remote_where(st));
    batch_line(rp.v);
    nmzci_reply_free(&rp);
    return list_jobs(st, NULL, id, NULL, 0, LLONG_MAX, "Its jobs"); /* (every one: 1000 at most before) */
}

/* (round 6a, batch-pause) batch pause|resume B|MODEL: after the running stage of a plan nothing more of it starts,
 * until resumed. MODEL: the plan of that model that has not ended (as `jobs wait MODEL` finds it) */
static int is_batch_id(const char *s) {
    if (s[0] != 'b' || !s[1]) return 0;
    for (s++; *s; s++)
        if (*s < '0' || *s > '9') return 0;
    return 1;
}

static int batch_hold(nmzci_state *st, const char *arg, int pause) {
    req r;
    reply rp;
    char *batch = NULL;
    const char *of = NULL;
    const nmzp_val *ids;
    size_t i, n;
    if (!is_batch_id(arg)) { /* a model: its plan */
        nmzp_val *jobs = NULL;
        if (nmzci_plan_find(st, arg, "", &batch, &jobs, &rp)) {
            free(batch);
            return fail_reply(st, &rp);
        }
        nmzp_val_free(jobs);
        if (!batch || !batch[0]) {
            free(batch);
            return nmzci_fail_hint("model %s has no plan that has not ended", arg,
                                   "`status MODEL` lists its jobs; `batch pause B` takes a batch's id");
        }
        of = arg;
    }
    begin(&r, pause ? "batches.pause" : "batches.resume");
    nmzp_mw_kstr(&r.w, "id", batch ? batch : arg);
    if (nmzci_remote_call(st, &r, &rp)) {
        free(batch);
        return fail_reply(st, &rp);
    }
    ids = nmzp_get(rp.v, pause ? "paused" : "resumed");
    n = ids && ids->type == NMZP_ARRAY ? ids->n : 0;
    nmzci_printf("%s batch %s%s%s%s on %s: %zu waiting job%s%s", pause ? "Paused" : "Resumed", batch ? batch : arg,
                 of ? " (the plan of model " : "", of ? of : "", of ? ")" : "", nmzci_remote_where(st), n,
                 n == 1 ? "" : "s", n ? " (" : "");
    for (i = 0; i < n; i++) nmzci_printf("%s%s", i ? " " : "", nmzp_str(ids->items[i]) ? nmzp_str(ids->items[i]) : "?");
    nmzci_printf("%s\n", n ? ")" : "");
    if (pause)
        nmzci_printf("A stage that is running finishes; then the batch waits until `batch resume %s`.\n",
                     of ? of : batch ? batch : arg);
    nmzci_json_str("batch", batch ? batch : arg);
    if (of) nmzci_json_str("model", of);
    nmzci_remote_json_val(pause ? "paused" : "resumed", ids);
    nmzci_reply_free(&rp);
    free(batch);
    return 0;
}

#define BATCH_USAGE "usage: batch create [LABEL] | batch list [--limit N] | batch show|cancel|delete B... | batch pause|resume B|MODEL..."

/* batch: a queue's batch of jobs (never the mini-batch size, --batch) */
static int c_batch(nmzci_state *st, int argc, char **argv) {
    const char *sub = argc > 1 ? argv[1] : "list", *lim = take(&argc, argv, "--limit", 1);
    const char *njobs = take(&argc, argv, "--jobs", 1); /* the jobs it will have; refused whole when they do not fit */
    req r;
    reply rp;
    if (!has_cap(st, "batches", "batch")) return 1;
    if (!strcmp(sub, "create")) {
        int64_t nj = 0;
        if (njobs) {
            if (!nmzci_parse_int(njobs, 1, INT64_MAX, &nj)) /* (any number: it was 1..100000, the server's old bound) */
                return nmzci_fail("--jobs N: the number of jobs the batch will have, 1 or more, not '%s'", njobs);
            if (!has_cap(st, "hold-limits", "batch create --jobs")) return 1;
            if (nj > 100000) { /* a server without no-fixed-limits: 1..100000 (PROTOCOL §13.5, 1.2) */
                char *what = nmzci_aprintf("--jobs %s", njobs);
                int bad = nmzci_old_limit(st, what ? what : "--jobs", nj, 100000, "a batch of 100000 jobs at most");
                free(what);
                if (bad) return 1;
            }
        }
        begin(&r, "batches.create");
        if (argc > 2) nmzp_mw_kstr(&r.w, "label", argv[2]);
        if (nj) nmzp_mw_kint(&r.w, "jobs", nj);
        if (nmzci_remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        nmzci_printf("Created batch %s on %s%s%s: `--queue-batch %s` puts a job into it\n",
               str_or(nmzp_get(rp.v, "batch"), "id", "?"), nmzci_remote_where(st), argc > 2 ? ", label " : "",
               argc > 2 ? argv[2] : "", str_or(nmzp_get(rp.v, "batch"), "id", "?"));
        nmzci_json_str("batch", str_or(nmzp_get(rp.v, "batch"), "id", "?"));
        nmzci_reply_free(&rp);
        return 0;
    }
    if (!strcmp(sub, "list")) {
        nmzci_pages all;
        size_t i;
        long long limit = lim ? atoll(lim) : 50;
        long long total;
        int more;
        if (read_batches(st, limit > 0 ? limit : 50, &all, &more, &total, &rp)) return fail_reply(st, &rp);
        nmzci_printf("Batches on %s (%lld, newest first):\n", nmzci_remote_where(st),
               total >= 0 ? total : (long long)all.count);
        for (i = 0; i < all.count; i++) batch_line(all.items[i]);
        nmzci_json_begin_arr("batches");
        for (i = 0; i < all.count; i++) nmzci_remote_json_val(NULL, all.items[i]);
        nmzci_json_end_arr();
        if (more) nmzci_printf("  ... more: --limit N shows more\n");
        nmzci_pages_free(&all);
        return 0;
    }
    if (argc < 3) return nmzci_fail(BATCH_USAGE "%s", "");
    if (!strcmp(sub, "delete")) return delete_jobs(st, argc - 2, argv + 2, 1);
    if (!strcmp(sub, "pause") || !strcmp(sub, "resume")) {
        int k, bad = 0;
        if (!has_cap(st, "batch-pause", !strcmp(sub, "pause") ? "batch pause" : "batch resume")) return 1;
        for (k = 2; k < argc; k++) bad |= batch_hold(st, argv[k], !strcmp(sub, "pause"));
        return bad;
    }
    if (!strcmp(sub, "show"))
        return each_id(st, argc - 2, argv + 2, batch_show_one, "batch(es)", "batches", "shown") == argc - 2 ? 0 : 1;
    if (!strcmp(sub, "cancel"))
        return each_id(st, argc - 2, argv + 2, batch_cancel_one, "batch(es)", "batches", "cancelled") == argc - 2 ? 0 : 1;
    return nmzci_fail(BATCH_USAGE " (got '%s')", sub);
}

/* show progress-status: one line per batch and per job */
static int progress_status(nmzci_state *st, int argc, char **argv) {
    reply rp;
    const char *lim = take(&argc, argv, "--limit", 1);
    long long limit = lim ? atoll(lim) : 20;
    long long count;
    nmzci_pages all;
    int more;
    size_t i;
    if (read_batches(st, limit > 0 ? limit : 20, &all, &more, &count, &rp)) return fail_reply(st, &rp);
    nmzci_printf("Progress on %s:\n", nmzci_remote_where(st));
    nmzci_json_begin_arr("batches");
    for (i = 0; i < all.count; i++) nmzci_remote_json_val(NULL, all.items[i]);
    nmzci_json_end_arr();
    for (i = 0; i < all.count; i++) {
        const nmzp_val *b = all.items[i];
        long long done = int_or(b, "done", 0), total = int_or(b, "total", 0);
        char held[96];
        nmzci_printf("  batch %-6s %-11s jobs %lld/%lld finished%s, %lld/%lld%s mini-batches%s%s\n", str_or(b, "id", "?"),
               str_or(b, "state", "?"), int_or(b, "jobs_finished", 0), int_or(b, "jobs", 0),
               held_words(b, held, sizeof held), done, total, int_or(b, "total_unknown", 0) ? "+" : "",
               nmzp_get_str(b, "label") ? "  " : "", str_or(b, "label", ""));
    }
    nmzci_pages_free(&all);
    return list_jobs(st, NULL, NULL, NULL, 0, limit > 0 ? limit : 20, "Jobs");
}

/* ---------------------------------------------- datasets, models, server */

static int c_store(nmzci_state *st, int argc, char **argv, int models) {
    req r;
    reply rp;
    const char *sub = argc > 1 ? argv[1] : "list";
    if (!strcmp(sub, "list")) {
        char *cursor = NULL;
        int first = 1;
        nmzci_json_begin_arr(models ? "models" : "datasets");
        do {
            const nmzp_val *it;
            size_t i;
            begin(&r, models ? "models.list" : "datasets.list");
            nmzp_mw_kint(&r.w, "limit", nmzci_page_size(st)); /* (client.conf's page_size, 1000: it was fixed) */
            if (cursor) nmzp_mw_kstr(&r.w, "cursor", cursor);
            if (nmzci_remote_call(st, &r, &rp)) {
                free(cursor);
                nmzci_json_end_arr(); /* (the step's JSON stays whole) */
                return fail_reply(st, &rp);
            }
            if (first) nmzci_printf("%s in %s on %s (%lld):\n", models ? "Models" : "Datasets", nmzci_remote_project(st), nmzci_remote_where(st),
                              int_or(rp.v, "total", 0));
            if (first && models && int_or(rp.v, "total", 0) > 0) /* (round 6a) the columns' names: Kind, Parameters, Context */
                nmzci_printf("  %-28s %-7s %-5s %-10s %-10s %-10s %-7s %-14s %s\n", "name", "storage", "ver", "size", "kind",
                             "parameters", "context", "owner", "updated");
            first = 0;
            it = nmzp_get(rp.v, "items");
            for (i = 0; it && i < it->n; i++) {
                const nmzp_val *x = it->items[i];
                char size[32], when[32], exp[48] = "";
                nmzci_remote_json_val(NULL, x);
                fmt_bytes(int_or(x, "size", 0), size, sizeof size);
                fmt_time(int_or(x, models ? "updated" : "created", 0), when, sizeof when);
                if (int_or(x, "expires", 0)) {
                    char t[32];
                    fmt_time(int_or(x, "expires", 0), t, sizeof t);
                    snprintf(exp, sizeof exp, "  expires %s", t);
                }
                if (models) { /* the job that made the current version, when one did */
                    char by[40] = "";
                    int wo = 0; /* (round 5e) an older version kept with its weights only (weights-only-versions) */
                    if (nmzp_get_str(x, "job")) snprintf(by, sizeof by, "  made by %.24s", nmzp_get_str(x, "job"));
                    nmzp_get_bool(x, "weights_only", &wo);
                    char params[32] = "-", ctx[24] = "-";
                    if (int_or(x, "params", 0) > 0) nmzci_fmt_count(int_or(x, "params", 0), params, sizeof params);
                    if (int_or(x, "context", 0) > 0) snprintf(ctx, sizeof ctx, "%lld", int_or(x, "context", 0));
                    /* (kind and context: a server with model-summary; a recurrent text model's context: any, "-") */
                    nmzci_printf("  %-28s %-7s v%-4lld %-10s %-10s %-10s %-7s %-14s %s%s%s%s\n", str_or(x, "name", "?"),
                                 str_or(x, "storage", "?"), int_or(x, "version", 0), size, str_or(x, "kind", "-"), params,
                                 ctx, str_or(x, "owner", "?"), when, exp, by, wo ? "  weights only" : "");
                }
                else
                    nmzci_printf("  %-28s %-10s %-10s %-14s %s%s\n", str_or(x, "name", "?"), str_or(x, "format", "?"), size,
                           str_or(x, "owner", "?"), when, exp);
            }
            nmzci_set_cursor(&cursor, str_or(rp.v, "next", ""));
            nmzci_reply_free(&rp);
        } while (cursor);
        nmzci_json_end_arr();
        return 0;
    }
    if (models && !strcmp(sub, "copy")) { /* a model or a saved version as a new, writable model */
        int over = take(&argc, argv, "--overwrite", 0) != NULL;
        if (argc != 4) return nmzci_fail("usage: models copy SRC DST [--overwrite] (SRC may be a version, NAME@LABEL)%s", "");
        if (!has_cap(st, "model-copy", "models copy")) return 1;
        if (nmzci_old_name(st, "the model name", argv[3])) return 1; /* (a server before no-fixed-limits: at most 64) */
        begin(&r, "models.copy");
        nmzp_mw_kstr(&r.w, "name", argv[2]);
        nmzp_mw_kstr(&r.w, "new_name", argv[3]);
        if (over) nmzp_mw_kbool(&r.w, "overwrite", 1);
        nmzp_mw_kstr(&r.w, "save", "server"); /* a named model is the server's (save downloads it) */
        if (nmzci_remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        nmzci_printf("Copied %s to the new model %s on %s\n", argv[2], argv[3], nmzci_remote_where(st));
        nmzci_json_str("model", argv[3]);
        nmzci_json_str("copied_from", argv[2]);
        nmzci_reply_free(&rp);
        return 0;
    }
    if (models && !strcmp(sub, "grow")) { /* Transformer blocks added, the outputs unchanged: a new version, or --as NEW */
        const char *name, *as;
        int64_t add;
        if (grow_args(&argc, argv, NMZCI_S(st->remote.model), &name, &add, &as)) return 1;
        if (!has_cap(st, "model-grow", "models grow")) return 1;
        begin(&r, "models.grow");
        nmzp_mw_kstr(&r.w, "name", name);
        nmzp_mw_kint(&r.w, "add", add);
        if (as) {
            nmzp_mw_kstr(&r.w, "new_name", as);
            nmzp_mw_kstr(&r.w, "save", "server"); /* a named model is the server's (save downloads it) */
        }
        if (nmzci_remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        if (as)
            nmzci_printf("Model %s: %s with %" PRId64 " block%s added, on %s\n", as, name, add, add == 1 ? "" : "s",
                         nmzci_remote_where(st));
        else nmzci_printf("Model %s: %" PRId64 " block%s added, version %lld on %s\n", name, add, add == 1 ? "" : "s",
                    int_or(nmzp_get(rp.v, "model"), "version", 0), nmzci_remote_where(st));
        nmzci_remote_print_summary(rp.v);
        if (!as && !strcmp(NMZCI_S(st->remote.model), name)) st->remote.fetched = 0, st->remote_serial++; /* the session's model is the new version */
        nmzci_json_str("model", as ? as : name);
        nmzci_reply_free(&rp);
        return 0;
    }
    if (models && !strcmp(sub, "rename")) { /* a model with its saved versions; a client model becomes the server's */
        const nmzp_val *rn;
        size_t k, nv = 0, len = strlen(argv[argc > 2 ? 2 : 0]);
        if (argc != 4) return nmzci_fail("usage: models rename OLD NEW%s", "");
        if (!has_cap(st, "model-rename", "models rename")) return 1;
        if (nmzci_old_name(st, "the model name", argv[3])) return 1; /* (a server before no-fixed-limits: at most 64) */
        begin(&r, "models.rename");
        nmzp_mw_kstr(&r.w, "name", argv[2]);
        nmzp_mw_kstr(&r.w, "new_name", argv[3]);
        nmzp_mw_kstr(&r.w, "save", "server"); /* a named model is the server's (save downloads it) */
        if (nmzci_remote_call(st, &r, &rp)) return fail_reply(st, &rp);
        rn = nmzp_get(rp.v, "renamed");
        for (k = 0; rn && k < rn->n; k++) nv += strchr(str_or(rn->items[k], "to", ""), '@') != NULL;
        nmzci_printf("Renamed model %s to %s on %s", argv[2], argv[3], nmzci_remote_where(st));
        if (nv) {
            size_t shown = 0;
            nmzci_printf(", with its %zu saved version%s (", nv, nv == 1 ? "" : "s");
            for (k = 0; rn && k < rn->n; k++)
                if (strchr(str_or(rn->items[k], "to", ""), '@')) nmzci_printf("%s%s", shown++ ? ", " : "", str_or(rn->items[k], "to", "?"));
            nmzci_printf(")");
        }
        nmzci_printf("; stored on the server\n");
        /* the session's model goes with it: OLD as NEW, OLD@LABEL as NEW@LABEL */
        if (!strncmp(NMZCI_S(st->remote.model), argv[2], len) && (!NMZCI_S(st->remote.model)[len] || NMZCI_S(st->remote.model)[len] == '@')) {
            char *now = nmzci_aprintf("%s%s", argv[3], NMZCI_S(st->remote.model) + len); /* (whole) */
            if (now) {
                free(st->remote.model);
                st->remote.model = now;
            }
            st->remote.fetched = 0, st->remote_serial++;
        }
        nmzci_json_str("model", argv[3]);
        nmzci_remote_json_val("renamed", rn);
        nmzci_reply_free(&rp);
        return 0;
    }
    if ((!strcmp(sub, "delete") && argc > 2) || (!models && !strcmp(sub, "truncate")))
        return nmzci_remote_delete(st, argc, argv, models); /* (cmd_delete.c) */
    if (!models && !strcmp(sub, "derive")) { /* a new dataset from an old one and a column file */
        const char *from = take(&argc, argv, "--from", 1), *file = take(&argc, argv, "--columns-file", 1);
        const char *tfile = take(&argc, argv, "--targets-file", 1); /* the same, by the name of what it usually holds */
        char *data;
        size_t n = 0;
        if (!file) file = tfile;
        if (argc != 3 || !from || !file)
            return nmzci_fail("usage: datasets derive NEW --from OLD --columns-file FILE.csv (--targets-file is the same)%s", "");
        if (!has_cap(st, "datasets-derive", "datasets derive")) return 1;
        if (nmzci_old_name(st, "the dataset name", argv[2])) return 1; /* (a server before no-fixed-limits: at most 64) */
        if (!(data = nmzci_read_file(file, &n))) return nmzci_fail("cannot read %s", file);
        begin(&r, "datasets.derive");
        nmzp_mw_kstr(&r.w, "name", argv[2]);
        nmzp_mw_kstr(&r.w, "from", from);
        if (nmzci_upload(st, &r, data, n, &rp)) {
            free(data);
            return fail_reply(st, &rp);
        }
        free(data);
        {
            const nmzp_val *ad = nmzp_get(rp.v, "added"), *rr = nmzp_get(rp.v, "replaced");
            size_t k;
            nmzci_printf("Dataset %s: %s with %lld row(s);", argv[2], from, int_or(rp.v, "rows", 0));
            if (rr && rr->n) {
                nmzci_printf(" replaced");
                for (k = 0; k < rr->n; k++) nmzci_printf("%s %s", k ? "," : "", nmzp_str(rr->items[k]) ? nmzp_str(rr->items[k]) : "?");
                nmzci_printf(ad && ad->n ? ";" : "");
            }
            if (ad && ad->n) {
                nmzci_printf(" added");
                for (k = 0; k < ad->n; k++) nmzci_printf("%s %s", k ? "," : "", nmzp_str(ad->items[k]) ? nmzp_str(ad->items[k]) : "?");
            }
            nmzci_printf(" (%s is unchanged)\n", from);
            nmzci_json_str("dataset", argv[2]);
            nmzci_json_str("from", from);
            nmzci_json_int("rows", int_or(rp.v, "rows", 0));
            nmzci_remote_json_val("added", ad);
            nmzci_remote_json_val("replaced", rr);
        }
        nmzci_reply_free(&rp);
        return 0;
    }
    if (!models && !strcmp(sub, "upload")) { /* data on the server without a job */
        const char *format = take(&argc, argv, "--format", 1);
        const int images = take(&argc, argv, "--images", 0) != NULL; /* a CSV's images go with it */
        char **files = NULL;
        int nf = 0, k, failed = 0; /* (the files that failed: it was the return code, so 2 of 3 failed said "2 of 3") */
        if (format && strcmp(format, "csv") && strcmp(format, "nmzd") && strcmp(format, "text"))
            return nmzci_fail("--format is csv, nmzd or text, not '%s'", format);
        if (images && format && strcmp(format, "csv")) return nmzci_fail("--images goes with CSV files, not --format %s", format);
        if (argc < 3)
            return nmzci_fail("usage: datasets upload FILE... (globs and @LIST too) [--format csv|nmzd|text] [--images]%s", "");
        for (k = 2; k < argc; k++) /* (round 5e: an option it does not take, and its value, were read as files) */
            if (!strncmp(argv[k], "--", 2))
                return nmzci_fail_hint("unknown option '%s' for datasets upload", argv[k],
                                       "datasets upload FILE... [--format csv|nmzd|text] [--images]; a dataset's name "
                                       "comes from its file's");
        if (nmzci_expand_files(argc - 2, argv + 2, &files, &nf)) return 1;
        nmzci_json_begin_arr("datasets");
        for (k = 0; k < nf; k++) {
            const char *name = NULL; /* (whole, kept in the context: it was name[96]) */
            /* the file's object first: the upload writes its figures (upload_bytes, upload_wire_bytes) in it,
             * not loose in the array */
            nmzci_json_begin_obj(NULL);
            nmzci_json_str("file", files[k]);
            if (nmzci_remote_put_data(st, files[k], format, images, &name)) {
                nmzci_json_bool("ok", 0);
                nmzci_json_end_obj();
                failed++;
                continue;
            }
            nmzci_printf("Dataset %s: %s\n", name, files[k]);
            nmzci_json_str("name", name);
            nmzci_json_bool("ok", 1);
            nmzci_json_end_obj();
        }
        nmzci_json_end_arr();
        if (nf > 1 || failed) nmzci_printf("%d of %d file(s) on %s; job commands take the names (train NAME ...)\n", nf - failed,
                                     nf, nmzci_remote_where(st));
        nmzci_free_files(files, nf);
        return failed ? 1 : 0;
    }
    return nmzci_fail(models ? "usage: models list | models copy SRC DST | models rename OLD NEW | models delete [--latest] NAME... [--dry-run] [--yes]%s"
                           : "usage: datasets list | datasets upload FILE... | datasets derive NEW --from OLD --columns-file FILE | "
                             "datasets delete NAME|PREFIX*... | datasets delete -m MODEL... | datasets truncate (each: [--dry-run] [--yes])%s",
                             "");
}

/* an uptime for people: 45 s, 12 min, 3 h 5 min, 2 d 4 h */
/* the limits that bound what this user does: those in force for them, when set */
static int user_limit(const char *k) {
    static const char *const keys[] = {"quota_mb", "max_concurrent_jobs", "max_queued_jobs", "max_epochs",
                                       "gpu_minutes_per_day", "max_keep_alive_minutes", NULL};
    int i;
    for (i = 0; keys[i]; i++)
        if (!strcmp(k, keys[i])) return 1;
    return 0;
}

/* show server for a user: version, status, their role and storage, the limits that bind them; --full, or an
 * admin: everything (show_server_full) */
static int show_server_full(nmzci_state *st);
static int show_server(nmzci_state *st) {
    req r;
    reply rp;
    const nmzp_val *u, *set;
    char up[48], used[32];
    int admin = 0;
    size_t i;
    long long usage = -1;
    if (nmzci_full()) return show_server_full(st);
    begin(&r, "server.info");
    if (NMZCI_S(st->remote.project)[0]) nmzp_mw_kstr(&r.w, "project", NMZCI_S(st->remote.project));
    if (nmzci_remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    u = nmzp_get(rp.v, "user");
    nmzp_get_bool(u, "admin", &admin);
    if (admin) {
        nmzci_reply_free(&rp);
        return show_server_full(st);
    }
    nmzci_printf("%s %s, up %s\n", str_or(rp.v, "name", "?"), str_or(rp.v, "version", "?"),
           nmzci_fmt_duration((double)int_or(rp.v, "uptime_s", 0), up, sizeof up));
    nmzci_printf("You: %s", str_or(u, "name", "?"));
    if (nmzp_get_str(u, "role")) nmzci_printf(", %s in project %s", str_or(u, "role", "?"), str_or(u, "role_project", "?"));
    if (nmzp_get(u, "usage")) {
        usage = int_or(u, "usage", 0);
        fmt_bytes(usage, used, sizeof used);
        nmzci_printf(", %s stored", used);
    }
    nmzci_printf("\n");
    nmzci_json_str("server", str_or(rp.v, "name", "?"));
    nmzci_json_str("version", str_or(rp.v, "version", "?"));
    nmzci_json_int("uptime_s", int_or(rp.v, "uptime_s", 0));
    nmzci_json_str("user", str_or(u, "name", "?"));
    if (nmzp_get_str(u, "role")) nmzci_json_str("role", nmzp_get_str(u, "role"));
    if (nmzp_get_str(u, "role")) nmzci_json_str("role_project", str_or(u, "role_project", "?"));
    if (usage >= 0) nmzci_json_int("usage_bytes", usage);
    nmzci_reply_free(&rp);
    begin(&r, "server.capabilities");
    if (nmzci_remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    set = nmzp_get(nmzp_get(rp.v, "settings"), "values");
    {
        int shown = 0;
        nmzci_json_begin_obj("limits");
        for (i = 0; set && i < set->n; i++) {
            const char *k = set->items[i]->key;
            long long v;
            if (!user_limit(k) || !nmzp_int(nmzp_get(set->items[i], "value"), &v) || v <= 0) continue; /* 0: none */
            nmzci_printf("%s %s %lld", shown++ ? "," : "Limits:", k, v);
            nmzci_json_int(k, v);
        }
        nmzci_json_end_obj();
        if (shown) nmzci_printf("\n");
    }
    nmzci_reply_free(&rp);
    return 0;
}

static int show_server_full(nmzci_state *st) {
    req r;
    reply rp;
    const nmzp_val *lim, *au, *caps, *set;
    size_t i;
    begin(&r, "server.info");
    if (NMZCI_S(st->remote.project)[0]) nmzp_mw_kstr(&r.w, "project", NMZCI_S(st->remote.project));
    if (nmzci_remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    { /* the builds: an older server names none */
        /* (the builds whole: they were b[96] and lb[96]) */
        nmzci_printf("%c%s: %s %s (%s%s), protocol %s, library %s%s%s, up %lld s; authentication %s\n", /* "Server 127.0.0.1:...", once */
               nmzci_remote_where(st)[0] == 's' ? 'S' : nmzci_remote_where(st)[0], nmzci_remote_where(st) + 1,
               str_or(rp.v, "name", "?"), str_or(rp.v, "version", "?"),
               nmzp_get_str(rp.v, "build") ? "build " : "build not reported: older than build ids", str_or(rp.v, "build", ""),
               str_or(rp.v, "protocol", "?"), str_or(rp.v, "library", "?"),
               nmzp_get_str(rp.v, "library_build") ? ", build " : "", str_or(rp.v, "library_build", ""),
               int_or(rp.v, "uptime_s", 0), str_or(rp.v, "mode", "?"));
        nmzci_json_str("server_build", nmzp_get_str(rp.v, "build"));
        nmzci_json_str("server", str_or(rp.v, "name", "?"));
        nmzci_json_str("version", str_or(rp.v, "version", "?"));
        nmzci_json_str("protocol", str_or(rp.v, "protocol", "?"));
        nmzci_json_str("library", str_or(rp.v, "library", "?"));
        nmzci_json_str("library_build", nmzp_get_str(rp.v, "library_build"));
        nmzci_json_int("uptime_s", int_or(rp.v, "uptime_s", 0));
        nmzci_json_str("auth_mode", str_or(rp.v, "mode", "?"));
    }
    {
        const nmzp_val *u = nmzp_get(rp.v, "user");
        nmzci_printf("You: %s (%s%s%s), default project %s%s%s%s%s\n", str_or(u, "name", "?"), str_or(u, "auth", "?"),
               nmzp_get_str(u, "token") ? ", token " : "", str_or(u, "token", ""), str_or(u, "project", "?"),
               nmzp_get_str(u, "role") ? "; " : "", str_or(u, "role", ""), nmzp_get_str(u, "role") ? " in " : "",
               str_or(u, "role_project", ""));
        nmzci_json_str("user", str_or(u, "name", "?"));
        nmzci_json_str("auth", str_or(u, "auth", "?"));
        if (nmzp_get_str(u, "token")) nmzci_json_str("token", nmzp_get_str(u, "token")); /* (its name, not its secret) */
        nmzci_json_str("project", str_or(u, "project", "?"));
        if (nmzp_get_str(u, "role")) nmzci_json_str("role", nmzp_get_str(u, "role"));
        if (nmzp_get_str(u, "role")) nmzci_json_str("role_project", str_or(u, "role_project", ""));
    }
    nmzci_reply_free(&rp);
    begin(&r, "server.capabilities");
    if (nmzci_remote_call(st, &r, &rp)) return fail_reply(st, &rp);
    lim = nmzp_get(rp.v, "limits");
    nmzci_printf("Limits (the server's):\n");
    nmzci_json_begin_obj("limits");
    for (i = 0; lim && i < lim->n; i++) {
        long long v;
        if (nmzp_int(lim->items[i], &v)) nmzci_printf("  %-24s %lld\n", lim->items[i]->key, v);
        if (nmzp_int(lim->items[i], &v)) nmzci_json_int(lim->items[i]->key, v);
    }
    nmzci_json_end_obj();
    { /* the datasets its jobs and requests hold, and the memory available for more */
        const nmzp_val *dm = nmzp_get(rp.v, "datasets");
        if (dm && dm->type == NMZP_MAP) {
            double mb = 0, peak = 0, avail = 0;
            long long held = int_or(dm, "held", 0);
            nmzp_get_num(dm, "mb", &mb);
            nmzp_get_num(dm, "peak_mb", &peak);
            nmzp_get_num(dm, "available_mb", &avail);
            nmzci_printf("Datasets in memory: %.1f MiB in %lld job%s or request%s now (at most %.1f MiB so far); %.1f MiB "
                   "available for more (a model or a dataset is measured against it before it is made)\n",
                   mb, held, CLI_S(held), CLI_S(held), peak, avail);
            nmzci_json_num("datasets_mb", mb);
            nmzci_remote_json_val("datasets", dm);
        }
    }
    { /* the models it keeps loaded for inference (its model cache) */
        const nmzp_val *mc = nmzp_get(rp.v, "model_cache");
        if (mc && mc->type == NMZP_MAP) {
            long long cap = int_or(mc, "limit_mb", 0), n = int_or(mc, "models", 0), idle = int_or(mc, "idle_minutes", 0);
            double mb = 0;
            nmzp_get_num(mc, "mb", &mb);
            if (cap <= 0)
                nmzci_printf("Model cache: off (model_cache_mb = 0: every request reads its model file)\n");
            else {
                char idle_s[64];
                if (idle > 0) snprintf(idle_s, sizeof idle_s, "freed after %lld unused minutes", idle);
                else snprintf(idle_s, sizeof idle_s, "no idle release");
                nmzci_printf("Model cache: %lld model%s held (%lld in use), %.1f MiB of %lld MiB, %s; %lld hit%s, %lld miss%s\n",
                       n, n == 1 ? "" : "s", int_or(mc, "in_use", 0), mb, cap, idle_s, int_or(mc, "hits", 0),
                       int_or(mc, "hits", 0) == 1 ? "" : "s", int_or(mc, "misses", 0),
                       int_or(mc, "misses", 0) == 1 ? "" : "es");
            }
            nmzci_json_int("model_cache_models", n);
            nmzci_json_num("model_cache_mb", mb);
            nmzci_remote_json_val("model_cache", mc);
        }
    }
    au = nmzp_get(rp.v, "authentication");
    if (au) {
        const nmzp_val *m = nmzp_get(au, "methods");
        nmzci_printf("Authentication: mode %s, methods", str_or(au, "mode", "?"));
        for (i = 0; m && i < m->n; i++) nmzci_printf(" %s", nmzp_str(m->items[i]) ? nmzp_str(m->items[i]) : "?");
        nmzci_printf("; PBKDF2 %lld iterations; %lld failures lock a name for %lld s\n", int_or(au, "password_iterations", 0),
               int_or(au, "max_failures", 0), int_or(au, "lockout_s", 0));
        nmzci_remote_json_val("authentication", au);
    }
    set = nmzp_get(nmzp_get(rp.v, "settings"), "values");
    if (set && set->n) {
        nmzci_printf("In force for you in project %s (system -> user -> project):\n", str_or(nmzp_get(rp.v, "settings"), "project", "?"));
        for (i = 0; i < set->n; i++) setting_line(set->items[i]->key, set->items[i]);
        nmzci_remote_json_val("settings", nmzp_get(rp.v, "settings"));
    }
    caps = nmzp_get(rp.v, "capabilities");
    nmzci_remote_json_val("capabilities", caps);
    nmzci_printf("Capabilities:");
    for (i = 0; caps && i < caps->n; i++) nmzci_printf(" %s", nmzp_str(caps->items[i]) ? nmzp_str(caps->items[i]) : "?");
    nmzci_printf("\n");
    nmzci_reply_free(&rp);
    {
        int n = 0;
        char *lacks = nmzci_server_lacks(st, &n);
        if (!lacks) n = 0;
        if (n)
            nmzci_printf("Older than this program (%s %s, build %s): it lacks %d capabilit%s it uses: %s\n",
                   nmzci_program_name(), nmzci_program_version(), nmzci_build_id(), n, n == 1 ? "y" : "ies", lacks);
        if (n) { /* the same names, one by one */
            char *at = lacks, *comma;
            nmzci_json_begin_arr("lacks");
            for (; at && *at; at = comma ? comma + 2 : NULL) {
                if ((comma = strstr(at, ", ")) != NULL) *comma = '\0';
                nmzci_json_str(NULL, at);
            }
            nmzci_json_end_arr();
        }
        free(lacks);
    }
    return 0;
}

/* ------------------------------------------------------------ dispatch */

/* status [MODEL]: the model's jobs on the server, oldest first: each stage's dataset, its state, its progress
 * and, for the one running, the time left at the pace so far */
static int c_status(nmzci_state *st, int argc, char **argv) {
    reply rp;
    nmzci_pages all;
    const char *export = take(&argc, argv, "--export", 1), *format = take(&argc, argv, "--format", 1);
    const char *model = argc > 1 ? argv[1] : NMZCI_S(st->remote.model);
    const nmzp_val **mine;
    long long n = 0, i;
    int stage = 0, vw = 7;
    if (!model || !model[0]) return nmzci_fail("usage: status [MODEL] (the current model by default)%s", NULL);
    if (nmzci_remote_list(st, "jobs.list", NULL, NULL, &all, &rp)) return fail_reply(st, &rp); /* every page */
    mine = all.items; /* (the model's are kept in their place, from the first) */
    for (i = 0; i < (long long)all.count; i++) { /* newest first: kept, then printed oldest first */
        int gone = 0; /* a job of a model of that name deleted (or replaced) since: not this model's */
        nmzp_get_bool(all.items[i], "model_gone", &gone);
        if (!gone && !strcmp(str_or(all.items[i], "model", ""), model)) mine[n++] = all.items[i];
    }
    if (export || format) { /* (round 6a) the stages' metrics as a file (cmd_plan.c) */
        int rc = export ? nmzci_status_export(st, model, mine, n, export, format)
                        : nmzci_fail("--format goes with --export FILE (csv or json)%s", "");
        nmzci_pages_free(&all);
        return rc;
    }
    nmzci_printf("Model %s on %s: %lld job%s\n", model, nmzci_remote_where(st), n, n == 1 ? "" : "s");
    { /* (round 6a) the versions' full names, MODEL@LABEL: the column as wide as the longest */
        long long q;
        vw = 7;
        for (q = 0; q < n; q++) {
            const char *v = nmzp_get_str(mine[q], "version_saved");
            if (v && (int)strlen(v) > vw) vw = (int)strlen(v);
        }
    }
    if (n) nmzci_printf("  %-7s %-7s %-10s %-*s %-24s %-11s %s\n", "stage", "job", "type", vw, "version", "dataset", "state", "progress");
    nmzci_json_str("model", model);
    nmzci_json_begin_arr("stages");
    for (i = n - 1; i >= 0; i--) {
        const nmzp_val *j = mine[i], *sg = nmzp_get(j, "stage");
        const char *state = str_or(j, "state", "?"), *type = str_or(j, "type", "train");
        const char *saved = nmzp_get_str(j, "version_saved");
        long long done = int_or(j, "done", 0), total = int_or(j, "total", 0);
        double el = 0;
        char prog[64], num[24] = "-";
        if (!strcmp(type, "train")) ++stage;
        if (nmzp_get(sg, "k")) snprintf(num, sizeof num, "%lld/%lld", int_or(sg, "k", 0), int_or(sg, "n", 0)); /* of its plan */
        else if (!strcmp(type, "train")) snprintf(num, sizeof num, "%d", stage);
        nmzp_get_num(nmzp_get(j, "progress"), "elapsed_s", &el);
        nmzci_printf("  %-7s %-7s %-10s %-*s %-24.24s %-11s %s\n", num, str_or(j, "id", "?"), type, vw, saved ? saved : "-",
               str_or(j, "dataset", "?"), state, job_progress(j, prog, sizeof prog));
        if (!nmzci_json_enabled()) {
            const nmzp_val *rs = nmzp_get(j, "resumed");
            if (nmzp_get(rs, "epoch")) nmzci_printf("         resumed at epoch %lld\n", int_or(rs, "epoch", 0));
            sample_line(j, "         ", 100);
        }
        nmzci_json_begin_obj(NULL);
        if (nmzp_get_str(j, "version_saved")) nmzci_json_str("version_saved", nmzp_get_str(j, "version_saved"));
        nmzci_json_str("job", str_or(j, "id", "?"));
        nmzci_json_str("type", type);
        nmzci_json_str("dataset", str_or(j, "dataset", "?"));
        nmzci_json_str("state", state);
        nmzci_json_int("done", done);
        nmzci_json_int("total", total);
        nmzci_json_num("elapsed_s", el);
        nmzci_json_end_obj();
    }
    nmzci_json_end_arr();
    nmzci_pages_free(&all);
    return 0;
}

static int is_server_word(int argc, char **argv) {
    static const char *const words[] = {"user", "grant", "revoke", "project", "quota", "retention", "settings",
                                        "token", "jobs", "batch", "datasets", "models", "status", "release", "system", NULL};
    int i;
    if (argc >= 2 && !strcmp(argv[0], "show") && (!strcmp(argv[1], "server") || !strcmp(argv[1], "progress-status"))) return 1;
    for (i = 0; words[i]; i++)
        if (!strcmp(argv[0], words[i])) return 1;
    return 0;
}

int cmd_server_run(nmzci_state *st, int argc, char **argv, int *handled) {
    const char *c = argv[0];
    *handled = is_server_word(argc, argv);
    if (!*handled) return 0;
    if (!strcmp(c, "show")) return !strcmp(argv[1], "server") ? show_server(st) : progress_status(st, argc - 1, argv + 1);
    if (!strcmp(c, "user") || !strcmp(c, "users")) return c_user(st, argc, argv);
    if (!strcmp(c, "grant")) return c_grant(st, argc, argv, 0);
    if (!strcmp(c, "revoke")) return c_grant(st, argc, argv, 1);
    if (!strcmp(c, "project")) return c_project(st, argc, argv);
    if (!strcmp(c, "quota") || !strcmp(c, "retention") || !strcmp(c, "settings")) return c_settings(st, argc, argv, c);
    if (!strcmp(c, "token")) return c_token(st, argc, argv);
    if (!strcmp(c, "jobs")) return c_jobs(st, argc, argv);
    if (!strcmp(c, "batch")) return c_batch(st, argc, argv);
    if (!strcmp(c, "status")) return c_status(st, argc, argv);
    if (!strcmp(c, "system")) return nmzci_remote_system(st, argc, argv);
    if (!strcmp(c, "datasets")) return c_store(st, argc, argv, 0);
    return c_store(st, argc, argv, 1);
}

/* models copy SRC DST, locally: a model file as a new one (its optimizer state too), checked as it is read */
static int local_models_copy(int argc, char **argv) {
    int over = take(&argc, argv, "--overwrite", 0) != NULL;
    long long size, mtime;
    if (argc != 4) return nmzci_fail("usage: models copy SRC.nmz DST.nmz [--overwrite]%s", "");
    if (!over && !nmzci_file_stamp(argv[3], &size, &mtime))
        return nmzci_fail("%s exists (--overwrite replaces it)", argv[3]);
    if (nmz_file_copy(argv[2], argv[3], 0) != NMZ_OK) return nmzci_lib_fail("models copy");
    nmzci_printf("Copied %s to the new model %s\n", argv[2], argv[3]);
    nmzci_json_file(argv[3]);
    return 0;
}

/* models grow [FILE] --add N [--as NEW], locally: the file grown in place, or written as NEW (FILE as it was); the
 * session's model, when it is FILE, is the grown one after */
static int local_models_grow(nmzci_state *st, int argc, char **argv) {
    const char *src, *as;
    int64_t add;
    long long size, mtime;
    int session;
    nmz_net *net = NULL;
    if (grow_args(&argc, argv, st->path, &src, &add, &as)) return 1;
    if (as && !nmzci_file_stamp(as, &size, &mtime)) return nmzci_fail("%s exists", as);
    session = st->net && st->path && !strcmp(src, st->path);
    if (session && st->dirty) return nmzci_fail("the model has changes not saved: `save` first%s", "");
    if (nmz_net_load(&net, src) != NMZ_OK) return nmzci_lib_fail(src);
    if (nmz_net_grow(net, (int)add) != NMZ_OK || nmz_net_save(net, as ? as : src) != NMZ_OK) {
        nmz_net_free(net);
        return nmzci_lib_fail("models grow");
    }
    if (as) nmzci_printf("Model %s: %s with %" PRId64 " block%s added\n", as, src, add, add == 1 ? "" : "s");
    else nmzci_printf("Model %s: %" PRId64 " block%s added\n", src, add, add == 1 ? "" : "s");
    nmzci_print_net_summary(net);
    nmzci_json_file(as ? as : src);
    if (session && !as) nmzci_replace_net(st, net, src);
    else nmz_net_free(net);
    return 0;
}

int cmd_server_local(nmzci_state *st, int argc, char **argv, int *handled) {
    *handled = is_server_word(argc, argv);
    if (!*handled) return 0;
    if (argc > 1 && !strcmp(argv[0], "models") && !strcmp(argv[1], "copy")) return local_models_copy(argc, argv);
    if (argc > 1 && !strcmp(argv[0], "models") && !strcmp(argv[1], "grow")) return local_models_grow(st, argc, argv);
    if (!strcmp(argv[0], "system")) /* (round 6e) */
        return nmzci_fail_hint("system settings are a neuromz-server's (the keys of its config file); this is local "
                               "mode%s", "", "here the preferences are client.conf's (and `preset`); --profile NAME "
                               "for a server");
    nmzci_eprintf("error: `%s%s%s` is a neuromz-server's command; this is local mode\nhint: --profile NAME (a profile with a "
            "host), or --host HOST with --token or --user\n",
            argv[0], argc > 1 ? " " : "", argc > 1 ? argv[1] : "");
    if (argc > 1 && (!strcmp(argv[0], "models") || !strcmp(argv[0], "datasets")) &&
        (!strcmp(argv[1], "delete") || !strcmp(argv[1], "truncate"))) /* (round 5e) */
        nmzci_eprintf("note: here a model is a .nmz file and a dataset a file of yours: this program deletes no file of "
                      "this computer (delete it as any file)\n");
    return 1;
}
