/* remote_config.c — the remote mode's client.conf (remote.c): profiles,
 * hosts, tokens, the server's state file and the password prompt. */
#include "client.h"
#include "ctx.h"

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

/* client.conf's cpu_kernels (top level, or the chosen profile's), "" = not set */
const char *nmzci_conf_cpu_kernels(void) { return CX->conf_kernels; }
/* client.conf's gpu_driver and cudnn_path, the same way */
const char *nmzci_conf_gpu_driver(void) { return CX->conf_gpu_driver; }
/* client.conf's compress and compress_level: top level, or the profile's */
const char *nmzci_conf_compress(void) { return CX->conf_compress; }
const char *nmzci_conf_compress_level(void) { return CX->conf_compress_level; }
const char *nmzci_conf_reply_timeout(void) { return CX->conf_reply_timeout; }
const char *nmzci_conf_cudnn_path(void) { return CX->conf_cudnn_path; }
/* client.conf's cuda_module (above every profile): where the CUDA module is when it is not next to the program */
const char *nmzci_conf_cuda_module(void) { return CX->conf_cuda_module; }

static void config_path(char *out, size_t n) {
    /* UTF-8 (on Windows getenv gives the ANSI code page's bytes: a folder named in Arabic was not found) */
    if (nmzci_env_utf8("NEUROMZ_CLIENT_CONFIG", out, n)) nmzci_client_config_path(out, n); /* the platform's place */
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

int nmzc_conf_line_next(nmzc_conf_line *l) {
    const char *from = l->text ? l->text + l->next : "";
    size_t n = 0;
    char *s, *eq, *hash;
    l->key = l->value = NULL;
    l->problem = NULL;
    l->value_at = 0;
    if (!*from) return NMZC_CONF_END;
    while (from[n] && n < sizeof l->line - 1 && (!n || from[n - 1] != '\n')) n++; /* (as fgets cuts a long line) */
    memcpy(l->line, from, n);
    l->line[n] = '\0';
    l->at = l->next;
    l->next += n;
    l->number++;
    s = trim(l->line);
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
    l->value_at = l->at + (size_t)(l->value - l->line);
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
static int read_profile(const char *want, nmzci_remote *r, int *is_local, int top_only) {
    char path[1024], def[64] = "", chosen[64], *text;
    FILE *f = NULL;
    int line_no = 0, found = 0, pass, kind;
    nmzc_conf_line l;
    if (CX->conf_has_text) snprintf(path, sizeof path, "%s", CX->conf_text_path);
    else config_path(path, sizeof path);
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
            snprintf(chosen, sizeof chosen, "%s", want && *want ? want : def);
            if (!chosen[0]) break;
        }
        while ((kind = nmzc_conf_line_next(&l)) != NMZC_CONF_END) {
            const char *section = l.section, *k = l.key, *v = l.value;
            line_no = l.number;
            if (kind == NMZC_CONF_OTHER || kind == NMZC_CONF_SECTION) continue;
            if (kind == NMZC_CONF_BROKEN) {
                nmzci_eprintf("error: %s:%d: %s\n", path, line_no, l.problem);
                free(text);
                return -1;
            }
            if (pass == 0) {
                if (!section[0] && !strcmp(k, "default")) snprintf(def, sizeof def, "%s", v);
                if (!section[0] && !strcmp(k, "cpu_kernels")) snprintf(CX->conf_kernels, sizeof CX->conf_kernels, "%s", v);
                if (!section[0] && !strcmp(k, "gpu_driver")) snprintf(CX->conf_gpu_driver, sizeof CX->conf_gpu_driver, "%s", v);
                if (!section[0] && !strcmp(k, "cudnn_path")) snprintf(CX->conf_cudnn_path, sizeof CX->conf_cudnn_path, "%s", v);
                if (!section[0] && !strcmp(k, "cuda_module")) snprintf(CX->conf_cuda_module, sizeof CX->conf_cuda_module, "%s", v);
                if (!section[0] && !strcmp(k, "compress")) snprintf(CX->conf_compress, sizeof CX->conf_compress, "%s", v);
                if (!section[0] && !strcmp(k, "compress_level")) snprintf(CX->conf_compress_level, sizeof CX->conf_compress_level, "%s", v);
                if (!section[0] && !strcmp(k, "reply_timeout_ms"))
                    snprintf(CX->conf_reply_timeout, sizeof CX->conf_reply_timeout, "%s", v);
                continue;
            }
            if (strcmp(section, chosen)) continue;
            found = 1;
            if (!strcmp(k, "cpu_kernels")) { /* this profile's: wins over the top-level one */
                snprintf(CX->conf_kernels, sizeof CX->conf_kernels, "%s", v);
                continue;
            }
            if (!strcmp(k, "gpu_driver") || !strcmp(k, "cudnn_path")) { /* the same */
                if (k[0] == 'g') snprintf(CX->conf_gpu_driver, sizeof CX->conf_gpu_driver, "%s", v);
                else snprintf(CX->conf_cudnn_path, sizeof CX->conf_cudnn_path, "%s", v);
                continue;
            }
            if (!strcmp(k, "compress") || !strcmp(k, "compress_level")) { /* the same */
                if (!strcmp(k, "compress")) snprintf(CX->conf_compress, sizeof CX->conf_compress, "%s", v);
                else snprintf(CX->conf_compress_level, sizeof CX->conf_compress_level, "%s", v);
                continue;
            }
            if (!strcmp(k, "reply_timeout_ms")) { /* the same */
                snprintf(CX->conf_reply_timeout, sizeof CX->conf_reply_timeout, "%s", v);
                continue;
            }
            if (!strcmp(k, "mode")) {
                if (strcmp(v, "local") && strcmp(v, "remote")) {
                    nmzci_eprintf("error: %s:%d: mode is local or remote\n", path, line_no);
                    free(text);
                    return -1;
                }
                *is_local = !strcmp(v, "local");
            } else if (!strcmp(k, "host")) {
                if (nmzp_parse_hostport(v, r->host, sizeof r->host, &r->port)) {
                    nmzci_eprintf("error: %s:%d: host is HOST or HOST:PORT, not a URL (the server does not speak HTTP)\n",
                            path, line_no);
                    free(text);
                    return -1;
                }
                *is_local = 0;
            } else if (!strcmp(k, "port")) {
                long p = atol(v);
                if (p < 1 || p > 65535) {
                    nmzci_eprintf("error: %s:%d: port is 1..65535\n", path, line_no);
                    free(text);
                    return -1;
                }
                r->port = (int)p;
            } else if (!strcmp(k, "token")) {
                snprintf(r->token, sizeof r->token, "%s", v);
            } else if (!strcmp(k, "user")) {
                if (!nmzp_name_valid(v)) {
                    nmzci_eprintf("error: %s:%d: user is a name (A-Z a-z 0-9 . _ -)\n", path, line_no);
                    free(text);
                    return -1;
                }
                snprintf(r->user, sizeof r->user, "%s", v);
            } else if (!strcmp(k, "password_env")) {
                snprintf(r->password_env, sizeof r->password_env, "%s", v);
            } else if (!strcmp(k, "password_command")) {
                snprintf(r->password_command, sizeof r->password_command, "%s", v);
            } else if (!strcmp(k, "project")) {
                if (!nmzp_name_valid(v)) {
                    nmzci_eprintf("error: %s:%d: project is a name (A-Z a-z 0-9 . _ -)\n", path, line_no);
                    free(text);
                    return -1;
                }
                snprintf(r->project, sizeof r->project, "%s", v);
                snprintf(r->project_from, sizeof r->project_from, "profile");
            } else if (!strcmp(k, "password")) { /* the user's, saved (by NeuroMZ Lab, or by hand) */
                snprintf(r->password, sizeof r->password, "%s", v);
            } else if (!strcmp(k, "save")) {
                if (strcmp(v, "server") && strcmp(v, "client")) {
                    nmzci_eprintf("error: %s:%d: save is server or client\n", path, line_no);
                    free(text);
                    return -1;
                }
                snprintf(r->save, sizeof r->save, "%s", v);
            } else {
                nmzci_eprintf("error: %s:%d: unknown key '%s' (mode, host, port, token, user, password, password_env, "
                        "password_command, project, save)\n",
                        path, line_no, k);
                free(text);
                return -1;
            }
        }
    }
    free(text);
    if (want && *want && !found && strcmp(want, "local")) { /* local: built in, a [local] of its own aside */
        nmzci_eprintf("error: --profile %s: no [%s] in %s\n", want, want, path);
        return -1;
    }
    if (found) snprintf(r->profile, sizeof r->profile, "%s", chosen);
    return found ? 0 : 1;
}

/* client.state beside client.conf: "PROFILE = PROJECT" lines (project use) */
void nmzci_state_path(char *out, size_t n) {
    char conf[1024];
    char *slash;
    config_path(conf, sizeof conf);
    slash = strrchr(conf, '/');
    if (!slash) slash = strrchr(conf, '\\');
    if (slash) {
        slash[1] = '\0';
        snprintf(out, n, "%sclient.state", conf);
    } else {
        snprintf(out, n, "client.state");
    }
}

static int state_project(const char *profile, char *out, size_t n) {
    char path[1100], line[256];
    FILE *f;
    int found = 0;
    nmzci_state_path(path, sizeof path);
    if (!(f = nmzci_fopen(path, "rb"))) return 0;
    while (fgets(line, sizeof line, f)) {
        char *eq = strchr(line, '='), *k, *v;
        if (!eq) continue;
        *eq = '\0';
        k = trim(line);
        v = trim(eq + 1);
        if (!strcmp(k, profile[0] ? profile : "-") && nmzp_name_valid(v)) {
            snprintf(out, n, "%s", v);
            found = 1;
        }
    }
    fclose(f);
    return found;
}

int nmzci_remote_remember_project(nmzci_state *st, const char *project) {
    char path[1100], line[256], *text = NULL;
    size_t used = 0, cap = 0;
    FILE *f;
    const char *key = st->remote.profile[0] ? st->remote.profile : "-";
    nmzci_state_path(path, sizeof path);
    if ((f = nmzci_fopen(path, "rb")) != NULL) { /* every other profile's line stays */
        while (fgets(line, sizeof line, f)) {
            char copy[256], *eq;
            size_t l = strlen(line);
            snprintf(copy, sizeof copy, "%s", line);
            if ((eq = strchr(copy, '=')) != NULL) {
                *eq = '\0';
                if (!strcmp(trim(copy), key)) continue;
            }
            if (used + l + 1 > cap) {
                char *nt = realloc(text, cap = (used + l + 1) * 2);
                if (!nt) break;
                text = nt;
            }
            memcpy(text + used, line, l);
            used += l;
        }
        fclose(f);
    }
    if (!(f = nmzci_fopen_private(path, "wb"))) { /* client.state: the user's only */
        free(text);
        nmzci_eprintf("error: cannot write %s\n", path);
        return -1;
    }
    if (used) fwrite(text, 1, used, f);
    if (project && *project) fprintf(f, "%s = %s\n", key, project);
    free(text);
    return fclose(f) ? -1 : 0;
}

static int remote_setup(nmzci_state *st, const char *profile, const char *host, const char *token, const char *user,
                        const char *project, int keep_name) {
    nmzci_remote *r = &st->remote;
    int local = 1, rc;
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
        if (strcmp(r->user, user)) memset(r->password, 0, sizeof r->password); /* (the profile's user's saved one) */
        snprintf(r->user, sizeof r->user, "%s", user);
        r->token[0] = '\0'; /* --user: a password login, whatever the profile's token */
    }
    if (token) {
        r->user[0] = '\0';
        memset(r->password, 0, sizeof r->password); /* --token: a token login, whatever the profile saved */
    }
    { /* the project: --project, NEUROMZ_PROJECT, `project use`, the profile's */
        const char *envp = nmzci_getenv("NEUROMZ_PROJECT");
        char remembered[65];
        if (project) {
            snprintf(r->project, sizeof r->project, "%s", project);
            snprintf(r->project_from, sizeof r->project_from, "--project");
        } else if (envp && *envp) {
            snprintf(r->project, sizeof r->project, "%s", envp);
            snprintf(r->project_from, sizeof r->project_from, "NEUROMZ_PROJECT");
        } else if (state_project(r->profile, remembered, sizeof remembered)) {
            snprintf(r->project, sizeof r->project, "%s", remembered);
            snprintf(r->project_from, sizeof r->project_from, "project use");
        }
        if (r->project[0] && !nmzp_name_valid(r->project)) {
            nmzci_eprintf("error: the project '%s' (%s) is not a valid name\n", r->project, r->project_from);
            return 1;
        }
    }
    if (host) {
        if (nmzp_parse_hostport(host, r->host, sizeof r->host, &r->port)) {
            nmzci_eprintf("error: --host takes HOST or HOST:PORT (not a URL), got '%s'\n", host);
            return 1;
        }
        local = 0;
    }
    if (token) snprintf(r->token, sizeof r->token, "%s", token);
    if (local && user) local = 0; /* --user without a host: the profile's server */
    if (local) {
        char name[sizeof r->profile];
        memcpy(name, r->profile, sizeof name);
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

/* the preferences of client.conf, checked as a command checks them when it starts (ctx.c); 0 = right */
static int conf_problem(void) {
    nmz_cpu_kernels k;
    nmz_gpu_driver d;
    long v;
    const char *cz = CX->conf_compress, *lv = CX->conf_compress_level, *to = CX->conf_reply_timeout;
    if (CX->conf_kernels[0] && nmz_cpu_kernels_parse(CX->conf_kernels, &k) != NMZ_OK)
        return nmzci_eprintf("error: client.conf: %s\n", nmz_last_error()), -1;
    if (CX->conf_gpu_driver[0] && nmz_gpu_driver_parse(CX->conf_gpu_driver, &d) != NMZ_OK)
        return nmzci_eprintf("error: client.conf: %s\n", nmz_last_error()), -1;
    if (cz[0] && strcmp(cz, "no") && strcmp(cz, "yes"))
        return nmzci_eprintf("error: client.conf: compress is yes or no, not '%s'\n", cz), -1;
    if (lv[0] && !nmzci_parse_int(lv, 1, 19, &v))
        return nmzci_eprintf("error: client.conf: compress_level is 1..19, not '%s'\n", lv), -1;
    if (to[0] && !nmzci_parse_int(to, 1, INT_MAX, &v))
        return nmzci_eprintf("error: client.conf: reply_timeout_ms is a whole number of milliseconds, 1 or more, not "
                             "'%s'\n", to), -1;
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

int nmzc_profile_read(nmzc_ctx *ctx, const char *name, nmzc_profile *p, char *message, size_t n, int *line) {
    NMZC_ENTER(ctx);
    nmzci_state *st = calloc(1, sizeof *st);
    char kernels[sizeof ctx->conf_kernels], driver[sizeof ctx->conf_gpu_driver], cudnn[sizeof ctx->conf_cudnn_path];
    char module[sizeof ctx->conf_cuda_module], cz[sizeof ctx->conf_compress], lv[sizeof ctx->conf_compress_level];
    char to[sizeof ctx->conf_reply_timeout], path[1024], *out = NULL, *err = NULL;
    int rc;
    memset(p, 0, sizeof *p);
    if (message && n) message[0] = '\0';
    if (line) *line = 0;
    /* (the session's preferences stay) */
    memcpy(kernels, ctx->conf_kernels, sizeof kernels);
    memcpy(driver, ctx->conf_gpu_driver, sizeof driver);
    memcpy(cudnn, ctx->conf_cudnn_path, sizeof cudnn);
    memcpy(module, ctx->conf_cuda_module, sizeof module);
    memcpy(cz, ctx->conf_compress, sizeof cz);
    memcpy(lv, ctx->conf_compress_level, sizeof lv);
    memcpy(to, ctx->conf_reply_timeout, sizeof to);
    ctx->conf_kernels[0] = ctx->conf_gpu_driver[0] = ctx->conf_cudnn_path[0] = ctx->conf_cuda_module[0] = '\0';
    ctx->conf_compress[0] = ctx->conf_compress_level[0] = ctx->conf_reply_timeout[0] = '\0';
    nmzci_capture_begin(1);
    rc = !st ? (nmzci_eprintf("error: out of memory\n"), -1)
             : remote_setup(st, name && *name ? name : NULL, NULL, NULL, NULL, NULL, 1) ? -1 : conf_problem();
    if (st) {
        const nmzci_remote *r = &st->remote;
        snprintf(p->name, sizeof p->name, "%s", r->profile[0] ? r->profile : name ? name : ""); /* (--profile local) */
        p->local = !r->active;
        snprintf(p->host, sizeof p->host, "%s", r->host);
        p->port = r->port;
        snprintf(p->token, sizeof p->token, "%s", r->token);
        snprintf(p->user, sizeof p->user, "%s", r->user);
        snprintf(p->password, sizeof p->password, "%s", r->password);
        snprintf(p->password_command, sizeof p->password_command, "%s", r->password_command);
        snprintf(p->password_env, sizeof p->password_env, "%s", r->password_env);
        snprintf(p->project, sizeof p->project, "%s", r->project);
        snprintf(p->project_from, sizeof p->project_from, "%s", r->project_from);
        snprintf(p->save, sizeof p->save, "%s", r->save);
        nmzci_remote_free(st);
        memset(st, 0, sizeof *st); /* (a password) */
        free(st);
    }
    snprintf(p->cpu_kernels, sizeof p->cpu_kernels, "%s", ctx->conf_kernels);
    snprintf(p->gpu_driver, sizeof p->gpu_driver, "%s", ctx->conf_gpu_driver);
    snprintf(p->cudnn_path, sizeof p->cudnn_path, "%s", ctx->conf_cudnn_path);
    snprintf(p->cuda_module, sizeof p->cuda_module, "%s", ctx->conf_cuda_module);
    snprintf(p->compress, sizeof p->compress, "%s", ctx->conf_compress);
    snprintf(p->compress_level, sizeof p->compress_level, "%s", ctx->conf_compress_level);
    snprintf(p->reply_timeout_ms, sizeof p->reply_timeout_ms, "%s", ctx->conf_reply_timeout);
    memcpy(ctx->conf_kernels, kernels, sizeof kernels);
    memcpy(ctx->conf_gpu_driver, driver, sizeof driver);
    memcpy(ctx->conf_cudnn_path, cudnn, sizeof cudnn);
    memcpy(ctx->conf_cuda_module, module, sizeof module);
    memcpy(ctx->conf_compress, cz, sizeof cz);
    memcpy(ctx->conf_compress_level, lv, sizeof lv);
    memcpy(ctx->conf_reply_timeout, to, sizeof to);
    nmzci_capture_end(&out, &err);
    if (rc && message && n) snprintf(message, n, "%s", ctx->failure.message);
    if (rc && line) { /* "PATH:LINE: ..." */
        size_t k;
        if (CX->conf_has_text) snprintf(path, sizeof path, "%s", CX->conf_text_path);
        else config_path(path, sizeof path);
        k = strlen(path);
        if (!strncmp(ctx->failure.message, path, k) && ctx->failure.message[k] == ':')
            *line = atoi(ctx->failure.message + k + 1);
    }
    memset(&ctx->failure, 0, sizeof ctx->failure); /* (no command failed) */
    free(out);
    free(err);
    NMZC_LEAVE();
    return rc ? -1 : 0;
}

void nmzci_remote_free(nmzci_state *st) {
    if (st->remote.client) {
        nmzp_client_close((nmzp_client *)st->remote.client);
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
    char *b = CX->on_buf;
    const size_t bn = sizeof CX->on_buf;
    if (!nmzci_verbose()) return "";
    snprintf(b, bn, " (on %s%s%s)", nmzci_remote_where(st), extra && *extra ? ", " : "", extra ? extra : "");
    return b;
}

/* in messages: "server HOST:PORT"; with --verbose also the profile, the user and the project */
const char *nmzci_remote_where(const nmzci_state *st) {
    char *b = CX->where_buf;
    const size_t bn = sizeof CX->where_buf;
    if (!nmzci_verbose()) {
        snprintf(b, bn, "server %s:%d", st->remote.host, st->remote.port);
        return b;
    }
    const nmzp_client *c = (const nmzp_client *)st->remote.client;
    char who[160] = "", proj[120] = "";
    if (c && c->connected && c->user[0]) snprintf(who, sizeof who, ", user %s", c->user);
    else if (st->remote.user[0]) snprintf(who, sizeof who, ", user %s", st->remote.user);
    if (st->remote.project[0]) snprintf(proj, sizeof proj, ", project %s", st->remote.project);
    else if (c && c->connected && c->default_project[0]) snprintf(proj, sizeof proj, ", project %s", c->default_project);
    if (st->remote.profile[0])
        snprintf(b, bn, "server %s:%d (profile %s)%s%s", st->remote.host, st->remote.port, st->remote.profile, who, proj);
    else
        snprintf(b, bn, "server %s:%d%s%s", st->remote.host, st->remote.port, who, proj);
    return b;
}

const char *nmzci_remote_project(const nmzci_state *st) {
    const nmzp_client *c = (const nmzp_client *)st->remote.client;
    if (st->remote.project[0]) return st->remote.project;
    if (c && c->default_project[0]) return c->default_project;
    return "(the user's default)";
}

int nmzc_profile_password(nmzc_ctx *ctx, nmzc_profile *p, char *message, size_t n) {
    NMZC_ENTER(ctx);
    const char *var = p->password_env[0] ? p->password_env : "NEUROMZ_PASSWORD";
    int rc = 0;
    if (message && n) message[0] = '\0';
    if (p->password[0]) {
    } else if (p->password_command[0]) {
        if (nmzci_command_line(p->password_command, p->password, sizeof p->password) || !p->password[0]) {
            if (message && n) snprintf(message, n, "password_command (%s) failed or printed nothing", p->password_command);
            rc = -1;
        }
    } else if (nmzci_env_utf8(var, p->password, sizeof p->password) || !p->password[0]) {
        p->password[0] = '\0';
        if (message && n) snprintf(message, n, "no password for %s", p->user);
        rc = 1;
    }
    NMZC_LEAVE();
    return rc;
}

/* the password of a password login: password_command, the variable, or a prompt; 0 = got it */
int nmzci_password_for(nmzci_state *st) {
    nmzci_remote *r = &st->remote;
    const char *var = r->password_env[0] ? r->password_env : "NEUROMZ_PASSWORD";
    if (*nmzci_given_password()) { /* the one the caller's user typed: before all others */
        snprintf(r->password, sizeof r->password, "%s", nmzci_given_password());
        return 0;
    }
    if (r->password[0]) return 0;
    if (r->password_command[0]) {
        if (nmzci_command_line(r->password_command, r->password, sizeof r->password) || !r->password[0]) {
            nmzci_eprintf("error: password_command (%s) failed or printed nothing\n", r->password_command);
            return -1;
        }
        return 0;
    }
    if (!nmzci_env_utf8(var, r->password, sizeof r->password)) return 0;
    if (nmzci_stdin_is_tty()) {
        char prompt[400];
        snprintf(prompt, sizeof prompt, "password for %s on %s:%d: ", r->user, r->host, r->port);
        if (!nmzci_read_password(prompt, r->password, sizeof r->password) && r->password[0]) return 0;
    }
    nmzci_eprintf("error: no password for %s\nhint: password, password_command or password_env in the profile, the variable %s, "
            "or a terminal to be asked on\n",
            r->user, var);
    return -1;
}
