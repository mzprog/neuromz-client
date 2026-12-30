/* remote_config.c — the remote mode's client.conf (remote.c): profiles,
 * hosts, tokens, the server's state file and the password prompt. */
#include "client.h"
#include "ctx.h"

#include <stdarg.h>
#include <stdio.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "neuromz.h"
#include "nmzp.h"
#include "nmzp_json.h"
#include "remote.h"
#include "remote_internal.h"

/* ------------------------------------------------------------ config */

/* the preferences' keys, in the order of NMZCI_CONF_* */
static const char *const k_conf_keys[NMZCI_CONF_N] = {
    "cpu_kernels", "gpu_driver", "cudnn_path", "cuda_module", "compress", "compress_level", "reply_timeout_ms",
    "checkpoint_minutes", "transfer_retries", "hashes_kept", "poll_ms", "detach_wait_s", "history"};

/* client.conf's preference (top level, or the chosen profile's), "" = not set */
const char *nmzci_conf(int key) { return key >= 0 && key < NMZCI_CONF_N && CX->conf[key] ? CX->conf[key] : ""; }
const char *nmzci_conf_key(int key) { return key >= 0 && key < NMZCI_CONF_N ? k_conf_keys[key] : ""; }

/* KEY's preference, or -1: not one */
static int conf_index(const char *key) {
    int k;
    for (k = 0; k < NMZCI_CONF_N; k++)
        if (!strcmp(key, k_conf_keys[k])) return k;
    return -1;
}

/* a preference's text (without memory: as it was, and the check says so when the value is wrong) */
static void conf_set(int key, const char *v) { nmzci_set_str(&CX->conf[key], v); }

char *nmzci_config_path(void) {
    /* UTF-8 (on Windows getenv gives the ANSI code page's bytes: a folder named in Arabic was not found) */
    char *p = nmzci_env_text("NEUROMZ_CLIENT_CONFIG");
    return p ? p : nmzci_client_config_path(); /* the platform's place */
}

static char *trim(char *s) {
    char *e;
    while (*s == ' ' || *s == '\t') s++;
    e = s + strlen(s);
    while (e > s && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r' || e[-1] == '\n')) *--e = '\0';
    return s;
}

/* read the profile `want` ("" = the default one) into r; 0 = ok, 1 = no
 * such profile / no file (local), -1 = an error (printed) */
/* ---------------------------------------------------------- the lines (one reader for all: nmzc_conf_line_next) */

void nmzc_conf_line_free(nmzc_conf_line *l) {
    free(l->whole);
    l->whole = NULL;
}

int nmzc_conf_line_next(nmzc_conf_line *l) {
    const char *from = l->text ? l->text + l->next : "";
    size_t n = 0;
    char *buf = l->line, *s, *eq, *hash;
    l->key = l->value = NULL;
    l->problem = NULL;
    l->value_at = 0;
    l->trimmed = NULL;
    if (!*from) {
        nmzc_conf_line_free(l);
        return NMZC_CONF_END;
    }
    while (from[n] && (!n || from[n - 1] != '\n')) n++; /* the whole line, with its end */
    l->at = l->next;
    l->next += n;
    l->number++;
    if (n >= sizeof l->line) { /* a long one: in memory of its own */
        char *w = n < SIZE_MAX ? realloc(l->whole, n + 1) : NULL;
        if (!w) {
            l->problem = "out of memory";
            return NMZC_CONF_BROKEN;
        }
        l->whole = buf = w;
    }
    memcpy(buf, from, n);
    buf[n] = '\0';
    s = trim(buf);
    if (l->number == 1 && !strncmp(s, "\xEF\xBB\xBF", 3)) s += 3; /* a UTF-8 byte order mark */
    l->trimmed = s;
    if (!*s || *s == '#' || *s == ';') return NMZC_CONF_OTHER;
    if (*s == '[') {
        char *close = strchr(s, ']');
        if (!close || (size_t)(close - s - 1) >= sizeof l->section) {
            l->problem = "a bad [profile] line";
            return NMZC_CONF_BROKEN;
        }
        *close = '\0';
        snprintf(l->section, sizeof l->section, "%s", s + 1);
        l->value = s + 1;
        return NMZC_CONF_SECTION;
    }
    if (!(eq = strchr(s, '='))) {
        l->problem = "expected KEY = VALUE";
        return NMZC_CONF_BROKEN;
    }
    *eq = '\0';
    l->key = trim(s);
    l->value = trim(eq + 1);
    if ((hash = strstr(l->value, " #")) != NULL) *hash = '\0', l->value = trim(l->value);
    l->value_at = l->at + (size_t)(l->value - buf);
    return NMZC_CONF_KEY;
}

/* a file's whole text (malloc'd, NUL-terminated); NULL: it cannot be read */
static char *load_text(FILE *f) {
    char *text = NULL, *more;
    size_t used = 0, cap = 0, k;
    do {
        if (used + 4096 + 1 > cap) {
            if (!(more = realloc(text, cap = (used + 4096 + 1) * 2))) {
                free(text);
                return NULL;
            }
            text = more;
        }
        k = fread(text + used, 1, cap - used - 1, f);
        used += k;
    } while (k);
    text[used] = '\0';
    return text;
}

/* top_only: the keys above every profile only (cpu_kernels, gpu_driver, cudnn_path, compress, compress_level), as with
 * --host and no --profile */
static int read_profile_at(const char *path, const char *want, nmzci_remote *r, int *is_local, int top_only);

static int read_profile(const char *want, nmzci_remote *r, int *is_local, int top_only) {
    char *path = CX->conf_has_text ? nmzci_strdup(CX->conf_text_path ? CX->conf_text_path : "") : nmzci_config_path();
    int rc;
    if (!path) {
        nmzci_eprintf("error: out of memory\n");
        return -1;
    }
    rc = read_profile_at(path, want, r, is_local, top_only);
    free(path);
    return rc;
}

static int read_profile_at(const char *path, const char *want, nmzci_remote *r, int *is_local, int top_only) {
    char def[64] = "", chosen[64], *text;
    FILE *f = NULL;
    int line_no = 0, found = 0, pass, kind;
    nmzc_conf_line l;
    *is_local = 1;
    if (CX->conf_has_text ? !CX->conf_text : !(f = nmzci_fopen(path, "rb"))) {
        if (want && !strcmp(want, "local")) return 1; /* `--profile local` needs no client.conf (2.1.0) */
        if (want && *want) {
            nmzci_eprintf("error: --profile %s: no client configuration at %s\n", want, path);
            return -1;
        }
        return 1;
    }
    { /* tokens and passwords: a client.conf others can read gives them away; said once per run */
        unsigned m;
        if (!CX->conf_has_text && !CX->conf_warned && nmzci_open_to_others(path, &m)) {
            CX->conf_warned = 1;
            nmzci_eprintf("warning: %s can be read by other users of this computer (mode %04o); it may hold tokens "
                    "or passwords: chmod 600 %s\n", path, m, path);
        }
    }
    if (CX->conf_has_text) {
        size_t k = strlen(CX->conf_text);
        if ((text = malloc(k + 1)) != NULL) memcpy(text, CX->conf_text, k + 1);
    } else {
        text = load_text(f);
        fclose(f);
    }
    if (!text) {
        nmzci_eprintf("error: %s cannot be read\n", path);
        return -1;
    }
    /* first the default profile's name, then the profile */
    for (pass = 0; pass < 2; pass++) {
        memset(&l, 0, sizeof l);
        l.text = text;
        if (pass == 1) {
            if (top_only) break;
            if (want && strlen(want) >= sizeof chosen) break; /* (no [profile] has so long a name) */
            snprintf(chosen, sizeof chosen, "%s", want && *want ? want : def);
            if (!chosen[0]) break;
        }
        while ((kind = nmzc_conf_line_next(&l)) != NMZC_CONF_END) {
            const char *section = l.section, *k = l.key, *v = l.value;
            line_no = l.number;
            if (kind == NMZC_CONF_OTHER || kind == NMZC_CONF_SECTION) continue;
            if (kind == NMZC_CONF_BROKEN) {
                nmzci_eprintf("error: %s:%d: %s\n", path, line_no, l.problem);
                goto bad;
            }
            if (pass == 0) {
                int ck = conf_index(k);
                if (!section[0] && !strcmp(k, "default")) {
                    if (strlen(v) >= sizeof def) { /* (a profile's name: as a [profile] line's, under 64 bytes) */
                        nmzci_eprintf("error: %s:%d: default names a profile, under %d bytes\n", path, line_no,
                                      (int)sizeof def);
                        goto bad;
                    }
                    snprintf(def, sizeof def, "%s", v);
                }
                if (!section[0] && ck >= 0) conf_set(ck, v);
                continue;
            }
            if (strcmp(section, chosen)) continue;
            found = 1;
            { /* a preference of this profile's: wins over the top-level one (cuda_module is the top level's only) */
                int ck = conf_index(k);
                if (ck >= 0 && ck != NMZCI_CONF_CUDA_MODULE) {
                    conf_set(ck, v);
                    continue;
                }
            }
            if (!strcmp(k, "mode")) {
                if (strcmp(v, "local") && strcmp(v, "remote")) {
                    nmzci_eprintf("error: %s:%d: mode is local or remote\n", path, line_no);
                    goto bad;
                }
                *is_local = !strcmp(v, "local");
            } else if (!strcmp(k, "host")) {
                if (nmzp_parse_hostport(v, r->host, sizeof r->host, &r->port)) {
                    nmzci_eprintf("error: %s:%d: host is HOST or HOST:PORT, not a URL (the server does not speak HTTP)\n",
                            path, line_no);
                    goto bad;
                }
                *is_local = 0;
            } else if (!strcmp(k, "port")) {
                long long p = atoll(v); /* (64-bit: a long is 32 on Windows) */
                if (p < 1 || p > 65535) {
                    nmzci_eprintf("error: %s:%d: port is 1..65535\n", path, line_no);
                    goto bad;
                }
                r->port = (int)p;
            } else if (!strcmp(k, "token")) {
                if (strlen(v) >= sizeof r->token) { /* (a server's token is "nmz_" and 48 hex digits) */
                    nmzci_eprintf("error: %s:%d: token is longer than any token (%d bytes)\n", path, line_no,
                                  (int)strlen(v));
                    goto bad;
                }
                snprintf(r->token, sizeof r->token, "%s", v);
            } else if (!strcmp(k, "user")) {
                if (!nmzp_name_valid(v)) {
                    nmzci_eprintf("error: %s:%d: user is a name (A-Z a-z 0-9 . _ -)\n", path, line_no);
                    goto bad;
                }
                if (strlen(v) >= sizeof r->user) { /* (the protocol library logs in with at most 64: not cut) */
                    nmzci_eprintf("error: %s:%d: user has %zu characters; a password login takes a user name of at most "
                                  "%zu\n", path, line_no, strlen(v), sizeof r->user - 1);
                    goto bad;
                }
                snprintf(r->user, sizeof r->user, "%s", v);
            } else if (!strcmp(k, "password_env")) {
                if (nmzci_set_str(&r->password_env, v)) goto oom;
            } else if (!strcmp(k, "password_command")) {
                if (nmzci_set_str(&r->password_command, v)) goto oom;
            } else if (!strcmp(k, "project")) {
                if (!nmzp_name_valid(v)) {
                    nmzci_eprintf("error: %s:%d: project is a name (A-Z a-z 0-9 . _ -)\n", path, line_no);
                    goto bad;
                }
                if (nmzci_set_str(&r->project, v)) goto oom;
                snprintf(r->project_from, sizeof r->project_from, "profile");
            } else if (!strcmp(k, "password")) { /* the user's, saved (by NeuroMZ Lab, or by hand) */
                char *pw = nmzci_strdup(v);
                if (!pw) goto oom;
                nmzci_wipe_free(&r->password);
                r->password = pw;
            } else if (!strcmp(k, "save")) {
                if (strcmp(v, "server") && strcmp(v, "client")) {
                    nmzci_eprintf("error: %s:%d: save is server or client\n", path, line_no);
                    goto bad;
                }
                snprintf(r->save, sizeof r->save, "%s", v);
            } else {
                nmzci_eprintf("error: %s:%d: unknown key '%s' (mode, host, port, token, user, password, password_env, "
                        "password_command, project, save)\n",
                        path, line_no, k);
                goto bad;
            }
        }
        nmzc_conf_line_free(&l);
    }
    free(text);
    if (want && *want && !found && strcmp(want, "local")) { /* local: built in, a [local] of its own aside */
        nmzci_eprintf("error: --profile %s: no [%s] in %s\n", want, want, path);
        return -1;
    }
    if (found) snprintf(r->profile, sizeof r->profile, "%s", chosen);
    return found ? 0 : 1;
oom:
    nmzci_eprintf("error: out of memory\n");
bad:
    nmzc_conf_line_free(&l);
    free(text);
    return -1;
}

/* client.state beside client.conf: "PROFILE = PROJECT" lines (project use); malloc'd (NULL: out of memory) */
char *nmzci_state_path(void) {
    char *conf = nmzci_config_path(), *slash, *out;
    if (!conf) return NULL;
    slash = strrchr(conf, '/');
    if (!slash) slash = strrchr(conf, '\\');
    if (slash) {
        slash[1] = '\0';
        out = nmzci_aprintf("%sclient.state", conf);
    } else {
        out = nmzci_strdup("client.state");
    }
    free(conf);
    return out;
}

/* the project `project use` remembered for the profile (malloc'd, whole), or NULL */
static char *state_project(const char *profile) {
    char *path = nmzci_state_path(), *line, *found = NULL;
    FILE *f;
    if (!path) return NULL;
    f = nmzci_fopen(path, "rb");
    free(path);
    if (!f) return NULL;
    while ((line = nmzci_read_line(f)) != NULL) { /* (each line whole) */
        char *eq = strchr(line, '='), *k, *v;
        if (eq) {
            *eq = '\0';
            k = trim(line);
            v = trim(eq + 1);
            if (!strcmp(k, profile[0] ? profile : "-") && nmzp_name_valid(v)) { /* (a name, whole) */
                free(found);
                found = nmzci_strdup(v);
            }
        }
        free(line);
    }
    fclose(f);
    return found;
}

int nmzci_remote_remember_project(nmzci_state *st, const char *project) {
    char *path = nmzci_state_path(), *old = NULL, *text = NULL;
    size_t used = 0;
    FILE *f;
    const char *key = st->remote.profile[0] ? st->remote.profile : "-";
    if (!path) return nmzci_fail("out of memory%s", "");
    if ((f = nmzci_fopen(path, "rb")) != NULL) { /* every other profile's line stays, as it is */
        old = load_text(f);
        fclose(f);
    }
    if (old && (text = malloc(strlen(old) + 1)) != NULL) {
        const char *p = old;
        while (*p) {
            size_t l = strcspn(p, "\n");
            const char *eq = memchr(p, '=', l);
            int other = 1;
            if (p[l] == '\n') l++;
            if (eq) {
                char *k = malloc((size_t)(eq - p) + 1);
                if (k) {
                    memcpy(k, p, (size_t)(eq - p));
                    k[eq - p] = '\0';
                    other = strcmp(trim(k), key) != 0;
                    free(k);
                }
            }
            if (other) {
                memcpy(text + used, p, l);
                used += l;
            }
            p += l;
        }
    }
    free(old);
    if (!(f = nmzci_fopen_private(path, "wb"))) { /* client.state: the user's only */
        free(text);
        nmzci_eprintf("error: cannot write %s\n", path);
        free(path);
        return -1;
    }
    free(path);
    if (used) fwrite(text, 1, used, f);
    if (project && *project) fprintf(f, "%s = %s\n", key, project);
    free(text);
    return fclose(f) ? -1 : 0;
}

static int remote_setup(nmzci_state *st, const char *profile, const char *host, const char *token, const char *user,
                        const char *project, int keep_name) {
    nmzci_remote *r = &st->remote;
    int local = 1, rc;
    nmzci_remote_texts_free(r);
    memset(r, 0, sizeof *r);
    r->port = NMZP_DEFAULT_PORT;
    /* --host without --profile: only the command line's settings, not the default profile's: its
     * token is for its own server, and errors then name no profile that was not used. The keys above every
     * profile (the CPU kernels, the GPU driver, compression) still apply. */
    if ((rc = read_profile(host && !profile ? NULL : profile, r, &local, host && !profile)) < 0) return 1;
    if (user) {
        if (!nmzp_name_valid(user)) {
            nmzci_eprintf("error: --user takes a user name, got '%s'\n", user);
            return 1;
        }
        if (strlen(user) >= sizeof r->user) { /* (the protocol library logs in with at most 64: not cut) */
            nmzci_eprintf("error: --user: '%s' has %zu characters; a password login takes a user name of at most %zu\n",
                          user, strlen(user), sizeof r->user - 1);
            return 1;
        }
        if (strcmp(r->user, user)) nmzci_wipe_free(&r->password); /* (the profile's user's saved one) */
        snprintf(r->user, sizeof r->user, "%s", user);
        r->token[0] = '\0'; /* --user: a password login, whatever the profile's token */
    }
    if (token) {
        r->user[0] = '\0';
        nmzci_wipe_free(&r->password); /* --token: a token login, whatever the profile saved */
    }
    { /* the project: --project, NEUROMZ_PROJECT, `project use`, the profile's */
        const char *envp = nmzci_getenv("NEUROMZ_PROJECT"), *pj = NULL;
        char *remembered = NULL;
        if (project) {
            pj = project;
            snprintf(r->project_from, sizeof r->project_from, "--project");
        } else if (envp && *envp) {
            pj = envp;
            snprintf(r->project_from, sizeof r->project_from, "NEUROMZ_PROJECT");
        } else if ((remembered = state_project(r->profile)) != NULL) {
            pj = remembered;
            snprintf(r->project_from, sizeof r->project_from, "project use");
        }
        if (pj && pj[0] && !nmzp_name_valid(pj)) { /* (checked whole, of any length) */
            nmzci_eprintf("error: the project '%s' (%s) is not a valid name\n", pj, r->project_from);
            free(remembered);
            return 1;
        }
        if (pj && nmzci_set_str(&r->project, pj)) {
            nmzci_eprintf("error: out of memory\n");
            free(remembered);
            return 1;
        }
        free(remembered);
    }
    if (host) {
        if (nmzp_parse_hostport(host, r->host, sizeof r->host, &r->port)) {
            nmzci_eprintf("error: --host takes HOST or HOST:PORT (not a URL), got '%s'\n", host);
            return 1;
        }
        local = 0;
    }
    if (token && strlen(token) >= sizeof r->token) { /* (a server's token is "nmz_" and 48 hex digits) */
        nmzci_eprintf("error: --token is longer than any token (%d bytes)\n", (int)strlen(token));
        return 1;
    }
    if (token) snprintf(r->token, sizeof r->token, "%s", token);
    if (local && user) local = 0; /* --user without a host: the profile's server */
    if (local) {
        char name[sizeof r->profile];
        memcpy(name, r->profile, sizeof name);
        nmzci_remote_texts_free(r);
        memset(r, 0, sizeof *r);
        if (keep_name) memcpy(r->profile, name, sizeof name);
        return 0;
    }
    if (!r->host[0]) {
        nmzci_eprintf("error: the profile %s has no host\n", r->profile);
        return 1;
    }
    r->active = 1;
    if (nmzp_net_init()) {
        nmzci_eprintf("error: the socket library did not start\n");
        return 1;
    }
    return 0;
}

int nmzci_remote_setup(nmzci_state *st, const char *profile, const char *host, const char *token, const char *user,
                       const char *project) {
    return remote_setup(st, profile, host, token, user, project, 0);
}

/* a number setting of client.conf ("" = not set: def), from lo up: 0 = right; else -1, and *why (malloc'd) says
 * why without "error: " */
static int conf_number(int key, int64_t lo, int64_t def, const char *what, int *out, char **why) {
    const char *v = nmzci_conf(key);
    int64_t x = def;
    *why = NULL;
    if (v[0] && !nmzci_parse_int(v, lo, INT_MAX, &x)) {
        *why = nmzci_aprintf("client.conf: %s is %s, not '%s'", nmzci_conf_key(key), what, v);
        return -1;
    }
    *out = (int)x;
    return 0;
}

/* the new number settings: their lowest values, defaults and words (2.0.0's round 5a) */
static const struct {
    int key;
    int64_t lo, def;
    const char *what;
} k_numbers[] = {
    {NMZCI_CONF_CHECKPOINT_MINUTES, 0, CLI_CHECKPOINT_MINUTES, "a whole number of minutes (0: none)"},
    {NMZCI_CONF_TRANSFER_RETRIES, 0, NMZCI_TRANSFER_RETRIES, "a whole number of tries, 0 or more"},
    {NMZCI_CONF_HASHES_KEPT, 0, NMZCI_HASHES_KEPT, "a whole number of files, 0 or more"},
    {NMZCI_CONF_POLL_MS, 1, NMZCI_POLL_MS, "a whole number of milliseconds, 1 or more"},
    {NMZCI_CONF_DETACH_WAIT_S, 0, NMZCI_DETACH_WAIT_S, "a whole number of seconds, 0 or more"},
    {NMZCI_CONF_HISTORY, 0, NMZCI_HISTORY, "a whole number of lines, 0 or more"},
};

/* the context's number settings (ctx.h), or the first wrong one's message (malloc'd; *why NULL and -1: no memory) */
int nmzci_conf_numbers(char **why) {
    int *at[] = {&CX->checkpoint_minutes, &CX->transfer_retries, &CX->hashes_kept,
                 &CX->poll_ms,            &CX->detach_wait_s,    &CX->history};
    size_t i;
    for (i = 0; i < sizeof k_numbers / sizeof *k_numbers; i++)
        if (conf_number(k_numbers[i].key, k_numbers[i].lo, k_numbers[i].def, k_numbers[i].what, at[i], why)) return -1;
    return 0;
}

/* the settings as numbers into p (each checked: conf_problem) */
static void numbers_into(nmzc_profile *p) {
    int *at[] = {&p->checkpoint_minutes, &p->transfer_retries, &p->hashes_kept, &p->poll_ms, &p->detach_wait_s,
                 &p->history};
    size_t i;
    for (i = 0; i < sizeof k_numbers / sizeof *k_numbers; i++) {
        char *why = NULL;
        conf_number(k_numbers[i].key, k_numbers[i].lo, k_numbers[i].def, k_numbers[i].what, at[i], &why);
        free(why);
    }
}

/* the preferences of client.conf, checked as a command checks them when it starts (ctx.c); 0 = right */
static int conf_problem(void) {
    nmz_cpu_kernels k;
    nmz_gpu_driver d;
    int64_t v;
    int x;
    size_t i;
    const char *cz = nmzci_conf_compress(), *lv = nmzci_conf_compress_level(), *to = nmzci_conf_reply_timeout();
    if (nmzci_conf_cpu_kernels()[0] && nmz_cpu_kernels_parse(nmzci_conf_cpu_kernels(), &k) != NMZ_OK)
        return nmzci_eprintf("error: client.conf: %s\n", nmz_last_error()), -1;
    if (nmzci_conf_gpu_driver()[0] && nmz_gpu_driver_parse(nmzci_conf_gpu_driver(), &d) != NMZ_OK)
        return nmzci_eprintf("error: client.conf: %s\n", nmz_last_error()), -1;
    if (cz[0] && strcmp(cz, "no") && strcmp(cz, "yes"))
        return nmzci_eprintf("error: client.conf: compress is yes or no, not '%s'\n", cz), -1;
    if (lv[0] && !nmzci_parse_int(lv, 1, 19, &v))
        return nmzci_eprintf("error: client.conf: compress_level is 1..19, not '%s'\n", lv), -1;
    if (to[0] && !nmzci_parse_int(to, 1, INT_MAX, &v))
        return nmzci_eprintf("error: client.conf: reply_timeout_ms is a whole number of milliseconds, 1 or more, not "
                             "'%s'\n", to), -1;
    for (i = 0; i < sizeof k_numbers / sizeof *k_numbers; i++) {
        char *why = NULL;
        if (conf_number(k_numbers[i].key, k_numbers[i].lo, k_numbers[i].def, k_numbers[i].what, &x, &why)) {
            nmzci_eprintf("error: %s\n", why ? why : "out of memory");
            free(why);
            return -1;
        }
    }
    return 0;
}

int nmzc_profile_read_text(nmzc_ctx *ctx, const char *path, const char *text, const char *name, nmzc_profile *p,
                           char *message, size_t n, int *line) {
    int rc;
    ctx->conf_text_path = path;
    ctx->conf_text = text;
    ctx->conf_has_text = 1;
    rc = nmzc_profile_read(ctx, name, p, message, n, line);
    ctx->conf_has_text = 0;
    return rc;
}

/* a text into a field of nmzc_profile (a struct programs compile against, its sizes fixed): 0 = it fits; else said */
static int field(char *to, size_t n, const char *v, const char *what) {
    size_t k = strlen(NMZCI_S(v));
    if (k >= n) {
        nmzci_eprintf("error: client.conf: %s is %zu bytes long, more than nmzc_profile holds (%zu)\n", what, (size_t)k,
                      (size_t)(n - 1));
        to[0] = '\0';
        return -1;
    }
    memcpy(to, NMZCI_S(v), k + 1);
    return 0;
}

int nmzc_profile_read(nmzc_ctx *ctx, const char *name, nmzc_profile *p, char *message, size_t n, int *line) {
    NMZC_ENTER(ctx);
    nmzci_state *st = calloc(1, sizeof *st);
    char *saved[NMZCI_CONF_N], *path = NULL, *out = NULL, *err = NULL;
    int rc, k;
    memset(p, 0, sizeof *p);
    if (message && n) message[0] = '\0';
    if (line) *line = 0;
    /* (the session's preferences stay) */
    for (k = 0; k < NMZCI_CONF_N; k++) {
        saved[k] = ctx->conf[k];
        ctx->conf[k] = NULL;
    }
    nmzci_capture_begin(1);
    rc = !st ? (nmzci_eprintf("error: out of memory\n"), -1)
             : remote_setup(st, name && *name ? name : NULL, NULL, NULL, NULL, NULL, 1) ? -1 : conf_problem();
    if (st) {
        const nmzci_remote *r = &st->remote;
        int bad = 0;
        snprintf(p->name, sizeof p->name, "%s", r->profile[0] ? r->profile : name ? name : ""); /* (--profile local) */
        p->local = !r->active;
        snprintf(p->host, sizeof p->host, "%s", r->host);
        p->port = r->port;
        snprintf(p->token, sizeof p->token, "%s", r->token);
        snprintf(p->user, sizeof p->user, "%s", r->user);
        { /* (the texts that are whole in the layer, and that nmzc_profile may not hold) */
            bad |= field(p->password, sizeof p->password, r->password, "password");
            bad |= field(p->password_command, sizeof p->password_command, r->password_command, "password_command");
            bad |= field(p->password_env, sizeof p->password_env, r->password_env, "password_env");
            bad |= field(p->cudnn_path, sizeof p->cudnn_path, nmzci_conf_cudnn_path(), "cudnn_path");
            bad |= field(p->cuda_module, sizeof p->cuda_module, nmzci_conf_cuda_module(), "cuda_module");
            bad |= field(p->cpu_kernels, sizeof p->cpu_kernels, nmzci_conf_cpu_kernels(), "cpu_kernels");
            bad |= field(p->gpu_driver, sizeof p->gpu_driver, nmzci_conf_gpu_driver(), "gpu_driver");
            bad |= field(p->compress, sizeof p->compress, nmzci_conf_compress(), "compress");
            bad |= field(p->compress_level, sizeof p->compress_level, nmzci_conf_compress_level(), "compress_level");
            bad |= field(p->reply_timeout_ms, sizeof p->reply_timeout_ms, nmzci_conf_reply_timeout(), "reply_timeout_ms");
            if (bad) rc = -1;
        }
        if (!rc) numbers_into(p); /* the number settings, as numbers */
        if (field(p->project, sizeof p->project, r->project, "the project")) rc = -1; /* (not cut: said) */
        snprintf(p->project_from, sizeof p->project_from, "%s", r->project_from);
        snprintf(p->save, sizeof p->save, "%s", r->save);
        nmzci_remote_free(st);
        memset(st, 0, sizeof *st); /* (a password) */
        free(st);
    }
    for (k = 0; k < NMZCI_CONF_N; k++) {
        free(ctx->conf[k]);
        ctx->conf[k] = saved[k];
    }
    nmzci_capture_end(&out, &err);
    if (rc && message && n) snprintf(message, n, "%s", ctx->failure.message ? ctx->failure.message : "");
    if (rc && line) { /* "PATH:LINE: ..." */
        size_t pl;
        path = CX->conf_has_text ? nmzci_strdup(NMZCI_S(CX->conf_text_path)) : nmzci_config_path();
        pl = strlen(NMZCI_S(path));
        if (path && ctx->failure.message && !strncmp(ctx->failure.message, path, pl) && ctx->failure.message[pl] == ':')
            *line = atoi(ctx->failure.message + pl + 1);
        free(path);
    }
    nmzci_failure_clear(ctx); /* (no command failed) */
    free(out);
    free(err);
    NMZC_LEAVE();
    return rc ? -1 : 0;
}

void nmzci_remote_texts_free(nmzci_remote *r) {
    nmzci_wipe_free(&r->password);
    free(r->password_env);
    free(r->password_command);
    free(r->from_file);
    free(r->keep_alive);
    free(r->queue_batch);
    free(r->tags);
    free(r->server_build);
    free(r->project);
    free(r->model);
    free(r->info_model);
    r->password_env = r->password_command = r->from_file = r->keep_alive = r->queue_batch = r->tags = r->server_build = NULL;
    r->project = r->model = r->info_model = NULL;
    r->n_tags = 0;
}

void nmzci_remote_free(nmzci_state *st) {
    nmzci_remote_texts_free(&st->remote);
    if (st->remote.client) {
        nmzp_client_free((nmzp_client *)st->remote.client);
        free(st->remote.client);
    }
    st->remote.client = NULL;
    nmzp_val_free((nmzp_val *)st->remote.info);
    st->remote.info = NULL;
}

/* "server HOST:PORT (profile P)": the one provenance line of a run */
const char *nmzci_remote_server(const nmzci_state *st) {
    char *b = CX->server_buf;
    const size_t bn = sizeof CX->server_buf;
    if (st->remote.profile[0])
        snprintf(b, bn, "server %s:%d (%s)", st->remote.host, st->remote.port, st->remote.profile);
    else
        snprintf(b, bn, "server %s:%d", st->remote.host, st->remote.port);
    return b;
}

/* " (on server ..., EXTRA)" after a result with --verbose, "" without (the run's => line says it) */
const char *nmzci_remote_on(const nmzci_state *st, const char *extra) {
    char *b;
    if (!nmzci_verbose()) return "";
    b = nmzci_aprintf(" (on %s%s%s)", nmzci_remote_where(st), extra && *extra ? ", " : "", extra ? extra : "");
    if (!b) return "";
    free(CX->on_text); /* (the one before: a caller holds one only until the next) */
    CX->on_text = b;
    return b;
}

/* in messages: "server HOST:PORT"; with --verbose also the profile, the user and the project */
/* the text into CX->where_buf, grown to hold it whole (no memory: what fits) */
static const char *where_set(const char *fmt, ...) CLI_PRINTF(1, 2);
static const char *where_set(const char *fmt, ...) {
    va_list ap;
    int n;
    va_start(ap, fmt);
    n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n < 0) n = 0;
    if ((size_t)n + 1 > CX->where_room) {
        char *b = realloc(CX->where_buf, (size_t)n + 1);
        if (b) {
            CX->where_buf = b;
            CX->where_room = (size_t)n + 1;
        }
    }
    if (!CX->where_buf) return "server";
    va_start(ap, fmt);
    vsnprintf(CX->where_buf, CX->where_room, fmt, ap);
    va_end(ap);
    return CX->where_buf;
}

const char *nmzci_remote_where(const nmzci_state *st) {
    if (!nmzci_verbose()) return where_set("server %s:%d", st->remote.host, st->remote.port);
    const nmzp_client *c = (const nmzp_client *)st->remote.client;
    const char *user = c && c->connected && c->user[0] ? c->user : st->remote.user;
    const char *proj = NMZCI_S(st->remote.project)[0] ? st->remote.project : c && c->connected ? c->default_project : "";
    return where_set("server %s:%d%s%s%s%s%s%s%s", st->remote.host, st->remote.port, st->remote.profile[0] ? " (profile " : "",
                     st->remote.profile, st->remote.profile[0] ? ")" : "", user[0] ? ", user " : "", user,
                     proj[0] ? ", project " : "", proj);
}

const char *nmzci_remote_project(const nmzci_state *st) {
    const nmzp_client *c = (const nmzp_client *)st->remote.client;
    if (NMZCI_S(st->remote.project)[0]) return NMZCI_S(st->remote.project);
    if (c && c->default_project[0]) return c->default_project;
    return "(the user's default)";
}

/* the password from password_command (said when it fails: the message, malloc'd, into *why) or the variable; NULL:
 * none */
static char *password_from(const char *command, const char *var, char **why) {
    *why = NULL;
    if (command && *command) {
        int ok;
        char *pw = nmzci_command_line(command, &ok);
        if (!ok || !pw || !pw[0]) {
            nmzci_wipe_free(&pw);
            *why = nmzci_aprintf("password_command (%s) failed or printed nothing", command);
        }
        return pw;
    }
    return nmzci_env_text(var);
}

int nmzc_profile_password(nmzc_ctx *ctx, nmzc_profile *p, char *message, size_t n) {
    NMZC_ENTER(ctx);
    const char *var = p->password_env[0] ? p->password_env : "NEUROMZ_PASSWORD";
    int rc = 0;
    if (message && n) message[0] = '\0';
    if (!p->password[0]) {
        char *why = NULL, *pw = password_from(p->password_command, var, &why);
        if (why) {
            if (message && n) snprintf(message, n, "%s", why);
            rc = -1;
        } else if (!pw) {
            if (message && n) snprintf(message, n, "no password for %s", p->user);
            rc = 1;
        } else if (strlen(pw) >= sizeof p->password) { /* (not cut: nmzc_profile's room is fixed) */
            if (message && n)
                snprintf(message, n, "the password for %s is %zu bytes long, more than nmzc_profile holds (%zu)", p->user,
                         strlen(pw), sizeof p->password - 1);
            rc = -1;
        } else {
            memcpy(p->password, pw, strlen(pw) + 1);
        }
        free(why);
        nmzci_wipe_free(&pw);
    }
    NMZC_LEAVE();
    return rc;
}

/* the password of a password login: password_command, the variable, or a prompt; 0 = got it */
int nmzci_password_for(nmzci_state *st) {
    nmzci_remote *r = &st->remote;
    const char *var = r->password_env ? r->password_env : "NEUROMZ_PASSWORD";
    char *why = NULL;
    if (*nmzci_given_password()) { /* the one the caller's user typed: before all others */
        char *pw = nmzci_strdup(nmzci_given_password());
        if (!pw) return nmzci_fail("out of memory%s", "");
        nmzci_wipe_free(&r->password);
        r->password = pw;
        return 0;
    }
    if (r->password && r->password[0]) return 0;
    nmzci_wipe_free(&r->password);
    r->password = password_from(r->password_command, var, &why);
    if (why) {
        nmzci_eprintf("error: %s\n", why);
        free(why);
        return -1;
    }
    if (r->password) return 0;
    if (r->password_command && r->password_command[0]) return -1; /* (said) */
    if (nmzci_stdin_is_tty()) {
        char *prompt = nmzci_aprintf("password for %s on %s:%d: ", r->user, r->host, r->port);
        r->password = prompt ? nmzci_read_password(prompt) : NULL;
        free(prompt);
        if (r->password && r->password[0]) return 0;
        nmzci_wipe_free(&r->password);
    }
    nmzci_eprintf("error: no password for %s\nhint: password, password_command or password_env in the profile, the variable %s, "
            "or a terminal to be asked on\n",
            r->user, var);
    return -1;
}
