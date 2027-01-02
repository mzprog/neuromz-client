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
    "checkpoint_minutes", "transfer_retries", "hashes_kept", "poll_ms", "detach_wait_s", "history",
    "page_size", "generate_attempts", "max_payload_values", "max_payload_depth",
    "collections.chunk_tokens", "collections.chunk_overlap", "collections.hnsw_min_items", "collections.hnsw_m",
    "collections.hnsw_ef_construction", "collections.hnsw_ef_search", "collections.hnsw_rebuild_removed",
    "collections.compact_removed", "collections.search_k", "collections.context_k"};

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
    free(l->own_profile);
    l->whole = l->own_profile = NULL;
    l->room = 0;
    l->profile = "";
}

int nmzc_conf_line_next(nmzc_conf_line *l) {
    const char *from = l->text ? l->text + l->next : "";
    size_t n = 0;
    char *buf, *s, *eq, *hash;
    l->key = l->value = NULL;
    l->problem = NULL;
    l->value_at = 0;
    l->trimmed = NULL;
    if (!l->profile) l->profile = ""; /* (above the profiles) */
    if (!*from) {
        nmzc_conf_line_free(l);
        return NMZC_CONF_END;
    }
    while (from[n] && (!n || from[n - 1] != '\n')) n++; /* the whole line, with its end */
    l->at = l->next;
    l->next += n;
    l->number++;
    if (n + 1 > l->room) { /* the line in memory of the reader's own, grown to hold it */
        char *w = n < SIZE_MAX ? realloc(l->whole, n + 1) : NULL;
        if (!w) {
            l->problem = "out of memory";
            return NMZC_CONF_BROKEN;
        }
        l->whole = w;
        l->room = n + 1;
    }
    buf = l->whole;
    memcpy(buf, from, n);
    buf[n] = '\0';
    s = trim(buf);
    if (l->number == 1 && !strncmp(s, "\xEF\xBB\xBF", 3)) s += 3; /* a UTF-8 byte order mark */
    l->trimmed = s;
    if (!*s || *s == '#' || *s == ';') return NMZC_CONF_OTHER;
    if (*s == '[') {
        char *close = strchr(s, ']'), *name;
        if (!close) {
            l->problem = "a bad [profile] line";
            return NMZC_CONF_BROKEN;
        }
        *close = '\0';
        if (!(name = nmzci_strdup(s + 1))) { /* (of any length: it was cut at 63 bytes, a longer one a bad line) */
            l->problem = "out of memory";
            return NMZC_CONF_BROKEN;
        }
        free(l->own_profile);
        l->profile = l->own_profile = name;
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
    char *def = NULL, *chosen = NULL, *text; /* (the default profile's name and the one read: whole, they were [64]) */
    FILE *f = NULL;
    int64_t line_no = 0; /* (64-bit: it was an int) */
    int found = 0, pass, kind;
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
            if (!(chosen = nmzci_strdup(want && *want ? want : NMZCI_S(def)))) goto oom;
            if (!chosen[0]) break;
        }
        while ((kind = nmzc_conf_line_next(&l)) != NMZC_CONF_END) {
            const char *section = l.profile, *k = l.key, *v = l.value;
            line_no = l.number;
            if (kind == NMZC_CONF_OTHER || kind == NMZC_CONF_SECTION) continue;
            if (kind == NMZC_CONF_BROKEN) {
                nmzci_eprintf("error: %s:%lld: %s\n", path, (long long)line_no, l.problem);
                goto bad;
            }
            if (pass == 0) {
                int ck = conf_index(k);
                if (!section[0] && !strcmp(k, "default") && nmzci_set_str(&def, v)) goto oom; /* (whole) */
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
                    nmzci_eprintf("error: %s:%lld: mode is local or remote\n", path, (long long)line_no);
                    goto bad;
                }
                *is_local = !strcmp(v, "local");
            } else if (!strcmp(k, "host")) {
                if (nmzp_parse_hostport(v, r->host, sizeof r->host, &r->port)) {
                    nmzci_eprintf("error: %s:%lld: host is HOST or HOST:PORT, not a URL (the server does not speak HTTP)\n",
                            path, (long long)line_no);
                    goto bad;
                }
                *is_local = 0;
            } else if (!strcmp(k, "port")) {
                long long p = atoll(v); /* (64-bit: a long is 32 on Windows) */
                if (p < 1 || p > 65535) {
                    nmzci_eprintf("error: %s:%lld: port is 1..65535\n", path, (long long)line_no);
                    goto bad;
                }
                r->port = (int)p;
            } else if (!strcmp(k, "token")) {
                if (nmzci_set_str(&r->token, v)) goto oom; /* (whole: it was refused past 511 bytes) */
            } else if (!strcmp(k, "user")) {
                if (!nmzp_name_valid(v)) {
                    nmzci_eprintf("error: %s:%lld: user is a name (A-Z a-z 0-9 . _ -)\n", path, (long long)line_no);
                    goto bad;
                }
                /* (of any length: a server before no-fixed-limits takes at most 64, and the protocol client says so) */
                if (nmzci_set_str(&r->user, v)) goto oom;
            } else if (!strcmp(k, "password_env")) {
                if (nmzci_set_str(&r->password_env, v)) goto oom;
            } else if (!strcmp(k, "password_command")) {
                if (nmzci_set_str(&r->password_command, v)) goto oom;
            } else if (!strcmp(k, "project")) {
                if (!nmzp_name_valid(v)) {
                    nmzci_eprintf("error: %s:%lld: project is a name (A-Z a-z 0-9 . _ -)\n", path, (long long)line_no);
                    goto bad;
                }
                if (nmzci_set_str(&r->project, v)) goto oom;
                r->project_from = "profile";
            } else if (!strcmp(k, "password")) { /* the user's, saved (by NeuroMZ Lab, or by hand) */
                char *pw = nmzci_strdup(v);
                if (!pw) goto oom;
                nmzci_wipe_free(&r->password);
                r->password = pw;
            } else if (!strcmp(k, "save")) {
                if (strcmp(v, "server") && strcmp(v, "client")) {
                    nmzci_eprintf("error: %s:%lld: save is server or client\n", path, (long long)line_no);
                    goto bad;
                }
                r->save = !strcmp(v, "server") ? "server" : "client";
            } else {
                nmzci_eprintf("error: %s:%lld: unknown key '%s' (mode, host, port, token, user, password, password_env, "
                        "password_command, project, save)\n",
                        path, (long long)line_no, k);
                goto bad;
            }
        }
        nmzc_conf_line_free(&l);
    }
    free(text);
    free(def);
    if (want && *want && !found && strcmp(want, "local")) { /* local: built in, a [local] of its own aside */
        free(chosen);
        nmzci_eprintf("error: --profile %s: no [%s] in %s\n", want, want, path);
        return -1;
    }
    if (found && nmzci_set_str(&r->profile, chosen)) {
        free(chosen);
        nmzci_eprintf("error: out of memory\n");
        return -1;
    }
    free(chosen);
    return found ? 0 : 1;
oom:
    nmzci_eprintf("error: out of memory\n");
bad:
    nmzc_conf_line_free(&l);
    free(text);
    free(def);
    free(chosen);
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
    const char *key = NMZCI_S(st->remote.profile)[0] ? st->remote.profile : "-";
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
        /* (of any length since 2.0.0's round 5d: a server before no-fixed-limits takes at most 64 characters, and the
         * protocol client refuses a longer one there before it is sent) */
        if (strcmp(NMZCI_S(r->user), user)) nmzci_wipe_free(&r->password); /* (the profile's user's saved one) */
        if (nmzci_set_str(&r->user, user)) {
            nmzci_eprintf("error: out of memory\n");
            return 1;
        }
        nmzci_wipe_free(&r->token); /* --user: a password login, whatever the profile's token */
    }
    if (token) {
        free(r->user);
        r->user = NULL;
        nmzci_wipe_free(&r->password); /* --token: a token login, whatever the profile saved */
    }
    { /* the project: --project, NEUROMZ_PROJECT, `project use`, the profile's */
        const char *envp = nmzci_getenv("NEUROMZ_PROJECT"), *pj = NULL;
        char *remembered = NULL;
        if (project) {
            pj = project;
            r->project_from = "--project";
        } else if (envp && *envp) {
            pj = envp;
            r->project_from = "NEUROMZ_PROJECT";
        } else if ((remembered = state_project(NMZCI_S(r->profile))) != NULL) {
            pj = remembered;
            r->project_from = "project use";
        }
        if (pj && pj[0] && !nmzp_name_valid(pj)) { /* (checked whole, of any length) */
            nmzci_eprintf("error: the project '%s' (%s) is not a valid name\n", pj, NMZCI_S(r->project_from));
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
    if (token && nmzci_set_str(&r->token, token)) { /* (whole: it was refused past 511 bytes) */
        nmzci_eprintf("error: out of memory\n");
        return 1;
    }
    if (local && user) local = 0; /* --user without a host: the profile's server */
    if (local) {
        char *name = r->profile;
        r->profile = NULL;
        nmzci_remote_texts_free(r);
        memset(r, 0, sizeof *r);
        if (keep_name) r->profile = name;
        else free(name);
        return 0;
    }
    if (!r->host[0]) {
        nmzci_eprintf("error: the profile %s has no host\n", NMZCI_S(r->profile));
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
    st->remote_serial++; /* (another server, or none: a text begun on the one before is not continued) */
    return remote_setup(st, profile, host, token, user, project, 0);
}

/* a number setting of client.conf ("" = not set: def), from lo up: 0 = right; else -1, and *why (malloc'd) says
 * why without "error: " */
static int conf_number(int key, int64_t lo, int64_t hi, int64_t def, const char *what, int64_t *out, char **why) {
    const char *v = nmzci_conf(key);
    int64_t x = def;
    *why = NULL;
    if (v[0] && !nmzci_parse_int(v, lo, hi > 0 ? hi : INT64_MAX, &x)) { /* (any number: up to INT_MAX before round 5d) */
        *why = nmzci_aprintf("client.conf: %s is %s, not '%s'", nmzci_conf_key(key), what, v);
        return -1;
    }
    *out = x;
    return 0;
}

/* the new number settings: their lowest values, defaults and words (2.0.0's round 5a) */
static const struct {
    int key;
    int64_t lo, def;
    const char *what;
    int64_t hi; /* (round 6d) the highest (0: none) */
} k_numbers[] = {
    {NMZCI_CONF_CHECKPOINT_MINUTES, 0, CLI_CHECKPOINT_MINUTES, "a whole number of minutes (0: none)", 0},
    {NMZCI_CONF_TRANSFER_RETRIES, 0, NMZCI_TRANSFER_RETRIES, "a whole number of tries, 0 or more", 0},
    {NMZCI_CONF_HASHES_KEPT, 0, NMZCI_HASHES_KEPT, "a whole number of files, 0 or more", 0},
    {NMZCI_CONF_POLL_MS, 1, NMZCI_POLL_MS, "a whole number of milliseconds, 1 or more", 0},
    {NMZCI_CONF_DETACH_WAIT_S, 0, NMZCI_DETACH_WAIT_S, "a whole number of seconds, 0 or more", 0},
    {NMZCI_CONF_HISTORY, 0, NMZCI_HISTORY, "a whole number of lines, 0 or more", 0},
    {NMZCI_CONF_PAGE_SIZE, 1, NMZCI_PAGE_SIZE, "a whole number of items, 1 or more", 0},
    {NMZCI_CONF_GENERATE_ATTEMPTS, 1, NMZCI_GENERATE_ATTEMPTS, "a whole number of tries an item, 1 or more", 0},
    /* (round 5e) what the program reads of a server's answer: its values and its nesting (the protocol's defaults; more
     * is said to a server with payload-limits, which then may send more; the memory it takes is the only bound) */
    {NMZCI_CONF_MAX_PAYLOAD_VALUES, NMZCI_MAX_PAYLOAD_VALUES, NMZCI_MAX_PAYLOAD_VALUES,
     "a whole number of values, 262144 or more", 0},
    {NMZCI_CONF_MAX_PAYLOAD_DEPTH, NMZCI_MAX_PAYLOAD_DEPTH, NMZCI_MAX_PAYLOAD_DEPTH, "a whole number of levels, 32 or more", 0},
    /* (round 6d) local collections: the server's settings of the same names and defaults */
    {NMZCI_CONF_COLL_CHUNK, 1, NMZCI_COLL_CHUNK, "a whole number of tokens, 1 or more", 0},
    {NMZCI_CONF_COLL_OVERLAP, 0, NMZCI_COLL_OVERLAP, "a whole number of tokens, 0 or more", 0},
    {NMZCI_CONF_COLL_HNSW_MIN, 0, NMZCI_COLL_HNSW_MIN, "a whole number of items, 0 or more (0: always an index)", 0},
    {NMZCI_CONF_COLL_HNSW_M, 2, NMZCI_COLL_HNSW_M, "a whole number of links, 2 or more", 0},
    {NMZCI_CONF_COLL_HNSW_EFC, 1, NMZCI_COLL_HNSW_EFC, "a whole number, 1 or more", 0},
    {NMZCI_CONF_COLL_HNSW_EFS, 1, NMZCI_COLL_HNSW_EFS, "a whole number, 1 or more", 0},
    {NMZCI_CONF_COLL_HNSW_REBUILD, 1, NMZCI_COLL_HNSW_REBUILD, "a whole percentage, 1 to 100", 100},
    {NMZCI_CONF_COLL_COMPACT, 0, NMZCI_COLL_COMPACT, "a whole percentage, 0 to 100 (0: never)", 100},
    {NMZCI_CONF_COLL_SEARCH_K, 1, NMZCI_COLL_SEARCH_K, "a whole number of items, 1 or more", 0},
    {NMZCI_CONF_COLL_CONTEXT_K, 1, NMZCI_COLL_CONTEXT_K, "a whole number of items, 1 or more", 0},
};

int64_t nmzci_coll_setting(int key) {
    int k = key - NMZCI_CONF_COLL_CHUNK;
    return k >= 0 && k < (int)(sizeof CX->coll / sizeof CX->coll[0]) ? CX->coll[k] : 0;
}

/* the context's number settings (ctx.h), or the first wrong one's message (malloc'd; *why NULL and -1: no memory) */
int nmzci_conf_numbers(char **why) {
    int64_t *at[] = {&CX->checkpoint_minutes, &CX->transfer_retries, &CX->hashes_kept,
                     &CX->poll_ms,            &CX->detach_wait_s,    &CX->history,
                     &CX->page_size,          &CX->generate_attempts,  &CX->max_payload_values,
                     &CX->max_payload_depth,  &CX->coll[0], &CX->coll[1], &CX->coll[2], &CX->coll[3], &CX->coll[4],
                     &CX->coll[5], &CX->coll[6], &CX->coll[7], &CX->coll[8], &CX->coll[9]};
    size_t i;
    for (i = 0; i < sizeof k_numbers / sizeof *k_numbers; i++)
        if (conf_number(k_numbers[i].key, k_numbers[i].lo, k_numbers[i].hi, k_numbers[i].def, k_numbers[i].what, at[i], why)) return -1;
    return 0;
}

/* the settings as numbers into p (each checked: conf_problem) */
static void numbers_into(nmzc_profile *p) {
    int64_t *at[] = {&p->checkpoint_minutes, &p->transfer_retries, &p->hashes_kept, &p->poll_ms, &p->detach_wait_s,
                     &p->history, &p->page_size, &p->generate_attempts, &p->max_payload_values, &p->max_payload_depth,
                     &p->coll_chunk_tokens, &p->coll_chunk_overlap, &p->coll_hnsw_min_items, &p->coll_hnsw_m,
                     &p->coll_hnsw_ef_construction, &p->coll_hnsw_ef_search, &p->coll_hnsw_rebuild_removed,
                     &p->coll_compact_removed, &p->coll_search_k, &p->coll_context_k};
    size_t i;
    for (i = 0; i < sizeof k_numbers / sizeof *k_numbers; i++) {
        char *why = NULL;
        conf_number(k_numbers[i].key, k_numbers[i].lo, k_numbers[i].hi, k_numbers[i].def, k_numbers[i].what, at[i], &why);
        free(why);
    }
}

/* the preferences of client.conf, checked as a command checks them when it starts (ctx.c); 0 = right */
static int conf_problem(void) {
    nmz_cpu_kernels k;
    nmz_gpu_driver d;
    int64_t v, x;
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
        if (conf_number(k_numbers[i].key, k_numbers[i].lo, k_numbers[i].hi, k_numbers[i].def, k_numbers[i].what, &x, &why)) {
            nmzci_eprintf("error: %s\n", why ? why : "out of memory");
            free(why);
            return -1;
        }
    }
    return 0;
}

int nmzc_profile_read_text(nmzc_ctx *ctx, const char *path, const char *text, const char *name, nmzc_profile *p,
                           char **message, int64_t *line) {
    int rc;
    NMZC_ENTER(ctx); /* (round 5d: the context's fields set under its lock, as another thread's call may read them) */
    ctx->conf_text_path = path;
    ctx->conf_text = text;
    ctx->conf_has_text = 1;
    rc = nmzc_profile_read(ctx, name, p, message, line);
    ctx->conf_has_text = 0;
    NMZC_LEAVE();
    return rc;
}

void nmzc_profile_free(nmzc_profile *p) {
    char **all[] = {&p->name, &p->host, &p->token, &p->user, &p->password, &p->password_command, &p->password_env,
                    &p->project, &p->cpu_kernels, &p->gpu_driver, &p->cudnn_path, &p->cuda_module, &p->compress,
                    &p->compress_level, &p->reply_timeout_ms};
    size_t i;
    if (!p) return;
    nmzci_wipe_free(&p->token); /* (the secrets wiped) */
    nmzci_wipe_free(&p->password);
    for (i = 0; i < sizeof all / sizeof *all; i++) free(*all[i]);
    memset(p, 0, sizeof *p);
}

/* a text of nmzc_profile, whole (malloc'd; "" for NULL): 0 = ok, -1 = out of memory */
static int field(char **to, const char *v) {
    free(*to);
    *to = nmzci_strdup(NMZCI_S(v));
    return *to ? 0 : -1;
}

int nmzc_profile_read(nmzc_ctx *ctx, const char *name, nmzc_profile *p, char **message, int64_t *line) {
    NMZC_ENTER(ctx);
    nmzci_state *st = calloc(1, sizeof *st);
    char *saved[NMZCI_CONF_N], *path = NULL, *out = NULL, *err = NULL;
    int rc, k;
    memset(p, 0, sizeof *p);
    p->project_from = p->save = "";
    if (message) *message = NULL;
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
        bad |= field(&p->name, NMZCI_S(r->profile)[0] ? r->profile : name ? name : ""); /* (--profile local) */
        p->local = !r->active;
        bad |= field(&p->host, r->host);
        p->port = r->port;
        bad |= field(&p->token, r->token);
        bad |= field(&p->user, r->user);
        bad |= field(&p->password, r->password);
        bad |= field(&p->password_command, r->password_command);
        bad |= field(&p->password_env, r->password_env);
        bad |= field(&p->project, r->project);
        bad |= field(&p->cudnn_path, nmzci_conf_cudnn_path());
        bad |= field(&p->cuda_module, nmzci_conf_cuda_module());
        bad |= field(&p->cpu_kernels, nmzci_conf_cpu_kernels());
        bad |= field(&p->gpu_driver, nmzci_conf_gpu_driver());
        bad |= field(&p->compress, nmzci_conf_compress());
        bad |= field(&p->compress_level, nmzci_conf_compress_level());
        bad |= field(&p->reply_timeout_ms, nmzci_conf_reply_timeout());
        if (bad && !rc) rc = (nmzci_eprintf("error: out of memory\n"), -1);
        if (!rc) numbers_into(p); /* the number settings, as numbers */
        p->project_from = NMZCI_S(r->project_from);
        p->save = NMZCI_S(r->save);
        nmzci_remote_free(st);
        memset(st, 0, sizeof *st); /* (a password) */
        free(st);
    }
    for (k = 0; k < NMZCI_CONF_N; k++) {
        free(ctx->conf[k]);
        ctx->conf[k] = saved[k];
    }
    nmzci_capture_end(&out, &err);
    if (rc && message) *message = nmzci_strdup(ctx->failure.message ? ctx->failure.message : "out of memory");
    if (rc && line) { /* "PATH:LINE: ..." */
        size_t pl;
        path = CX->conf_has_text ? nmzci_strdup(NMZCI_S(CX->conf_text_path)) : nmzci_config_path();
        pl = strlen(NMZCI_S(path));
        if (path && ctx->failure.message && !strncmp(ctx->failure.message, path, pl) && ctx->failure.message[pl] == ':')
            *line = (int64_t)strtoll(ctx->failure.message + pl + 1, NULL, 10);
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
    free(r->profile);
    nmzci_wipe_free(&r->token);
    free(r->user);
    free(r->last_job);
    free(r->gpu_driver);
    r->profile = r->user = r->last_job = r->gpu_driver = NULL;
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
    if (NMZCI_S(st->remote.profile)[0])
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
    const char *user = c && c->connected && c->user[0] ? c->user : NMZCI_S(st->remote.user);
    const char *profile = NMZCI_S(st->remote.profile);
    const char *proj = NMZCI_S(st->remote.project)[0] ? st->remote.project : c && c->connected ? c->default_project : "";
    return where_set("server %s:%d%s%s%s%s%s%s%s", st->remote.host, st->remote.port, profile[0] ? " (profile " : "",
                     profile, profile[0] ? ")" : "", user[0] ? ", user " : "", user,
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

int nmzc_profile_password(nmzc_ctx *ctx, nmzc_profile *p, char **message) {
    NMZC_ENTER(ctx);
    const char *var = NMZCI_S(p->password_env)[0] ? p->password_env : "NEUROMZ_PASSWORD";
    int rc = 0;
    if (message) *message = NULL;
    if (!NMZCI_S(p->password)[0]) {
        char *why = NULL, *pw = password_from(p->password_command, var, &why);
        if (why) {
            if (message) {
                *message = why;
                why = NULL;
            }
            rc = -1;
        } else if (!pw) {
            if (message) *message = nmzci_aprintf("no password for %s", NMZCI_S(p->user));
            rc = 1;
        } else { /* (whole: it was refused past nmzc_profile's 511 bytes) */
            nmzci_wipe_free(&p->password);
            p->password = pw;
            pw = NULL;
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
        char *prompt = nmzci_aprintf("password for %s on %s:%d: ", NMZCI_S(r->user), r->host, r->port);
        r->password = prompt ? nmzci_read_password(prompt) : NULL;
        free(prompt);
        if (r->password && r->password[0]) return 0;
        nmzci_wipe_free(&r->password);
    }
    nmzci_eprintf("error: no password for %s\nhint: password, password_command or password_env in the profile, the variable %s, "
            "or a terminal to be asked on\n",
            NMZCI_S(r->user), var);
    return -1;
}
