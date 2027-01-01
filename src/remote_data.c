/* remote_data.c — the remote mode's requests (remote.c): connecting,
 * calling, uploading and downloading files, and the data a command sends
 * (a local file uploaded once, named by its SHA-256). */
#include "client.h"
#include "ctx.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "nmzp.h"
#include "nmzp_json.h"
#include "remote.h"
#include "remote_internal.h"

/* ---------------------------------------------------------- requests */

nmzp_client *nmzci_remote_client(nmzci_state *st) {
    nmzp_client *c = (nmzp_client *)st->remote.client;
    if (!c) {
        if (st->remote.refused) return NULL; /* (said) */
        st->remote.no_login = 0;
        if (CX->cb.connect && CX->cb.connect(CX->cb.user, st->remote.host, st->remote.port)) {
            nmzci_eprintf("error: %s: the connection is refused by %s\n", nmzci_remote_where(st), nmzci_program_name());
            st->remote.refused = st->remote.no_login = 1; /* (no other message about it) */
            return NULL;
        }
        if (NMZCI_S(st->remote.user)[0] && nmzci_password_for(st)) { /* said why (no password_env, no terminal...) */
            st->remote.no_login = 1;
            return NULL;
        }
        c = calloc(1, sizeof *c);
        if (!c) return NULL;
        nmzp_client_init(c, st->remote.host, st->remote.port, NMZCI_S(st->remote.token));
        /* what it reads of an answer: client.conf's max_payload_values and max_payload_depth (said in HELLO to a server
         * with payload-limits when above the protocol's 262144 and 32) */
        nmzp_client_set_limits(c, (uint64_t)CX->max_payload_values, CX->max_payload_depth);
        if (NMZCI_S(st->remote.user)[0]) nmzp_client_login(c, st->remote.user, NMZCI_S(st->remote.password));
        nmzp_client_program(c, nmzci_program_name(), nmzci_program_version()); /* (whole: they were cut at 64 and 32) */
        c->timeout_ms = st->remote.reply_timeout_ms > 0 ? st->remote.reply_timeout_ms : NMZCI_REPLY_TIMEOUT_MS;
        if (CX->detach_depth) c->interrupt = nmzci_stop_flag(); /* (made while a job is followed: a stop reaches it) */
        st->remote.client = c;
        /* the run's one provenance line, before the first request's result; the shell said it at its start */
        if (!st->remote.quiet && !nmzci_json_enabled() && !st->interactive) nmzci_printf("=> %s\n", nmzci_remote_server(st));
        if (nmzci_timing_on()) { /* connect now, to time it apart (else the first request does) */
            nmzp_error e = {0};
            int r = nmzp_client_connect(c, &e);
            nmzci_timing("connected to %s:%d (TCP, greeting, authentication)%s", c->host, c->port, r ? ": failed" : "");
            nmzp_error_clear(&e);
        }
    }
    return c;
}

/* a request map being written: "op" first, then the project (where it applies) */
nmzp_mw *nmzci_remote_begin(nmzci_state *st, req *r, const char *op) {
    snprintf(r->op, sizeof r->op, "%s", op);
    r->refused = 0;
    r->refused_what = NULL;
    r->refused_v = 0;
    r->old_project = 0;
    nmzp_buf_init(&r->b);
    nmzp_mw_init(&r->w, &r->b);
    nmzp_mw_map(&r->w);
    nmzp_mw_kstr(&r->w, "op", op);
    if (NMZCI_S(st->remote.project)[0] && strncmp(op, "users.", 6) && strncmp(op, "tokens.", 7) && strncmp(op, "projects.", 9) &&
        strncmp(op, "settings.", 9) && strncmp(op, "server.", 7) && strcmp(op, "health")) {
        nmzp_mw_kstr(&r->w, "project", NMZCI_S(st->remote.project));
        r->old_project = strlen(st->remote.project) > NMZCI_OLD_NAME_MAX; /* (nmzci_req_refused) */
    }
    return &r->w;
}

void nmzci_reply_free(reply *rp) {
    nmzp_val_free(rp->v);
    nmzp_error_clear(&rp->e);
    memset(rp, 0, sizeof *rp);
}

void nmzci_pages_free(nmzci_pages *p) {
    size_t i;
    for (i = 0; i < p->page_count; i++) nmzci_reply_free(&p->pages[i]);
    free(p->pages);
    free((void *)p->items);
    memset(p, 0, sizeof *p);
}

int nmzci_remote_list(nmzci_state *st, const char *op, void (*args)(nmzp_mw *w, void *user), void *user,
                      nmzci_pages *out, reply *fail) {
    char *cursor = NULL;
    memset(out, 0, sizeof *out);
    memset(fail, 0, sizeof *fail);
    do {
        req r;
        reply rp, *grown;
        const nmzp_val *it, **more;
        const char *next;
        size_t i;
        nmzci_remote_begin(st, &r, op);
        if (args) args(&r.w, user);
        nmzp_mw_kint(&r.w, "limit", nmzci_page_size(st)); /* (client.conf's page_size, 1000: it was fixed) */
        if (cursor) nmzp_mw_kstr(&r.w, "cursor", cursor);
        if (nmzci_remote_call(st, &r, &rp)) {
            nmzci_pages_free(out);
            free(cursor);
            *fail = rp;
            return 1;
        }
        it = nmzp_get(rp.v, "items");
        grown = realloc(out->pages, (out->page_count + 1) * sizeof *grown);
        more = grown && it && it->n ? realloc((void *)out->items, (out->count + it->n) * sizeof *more) : NULL;
        if (grown) out->pages = grown;
        if (!grown || (it && it->n && !more)) {
            nmzci_reply_free(&rp);
            nmzci_pages_free(out);
            free(cursor);
            fail->status = -1;
            nmzp_error_say(&fail->e, "out of memory");
            return 1;
        }
        out->pages[out->page_count++] = rp;
        if (more) out->items = more;
        for (i = 0; it && i < it->n; i++) out->items[out->count++] = it->items[i];
        next = nmzp_get_str(rp.v, "next");
        nmzci_set_cursor(&cursor, next && it && it->n ? next : "");
    } while (cursor);
    return 0;
}

/* the datasets this run uploaded or found, and the files they came from:
 * a server's message names the dataset, the user's own file is clearer */
static void remember_name(const char *name, const char *path) {
    int k;
    char *nm, *pa;
    for (k = 0; k < CX->n_names; k++)
        if (!strcmp(CX->names[k].name, name)) return;
    if (CX->n_names == CX->cap_names) { /* (without memory: not remembered, the message names the dataset) */
        int cap = !CX->cap_names ? 16 : CX->cap_names <= INT_MAX / 2 ? CX->cap_names * 2 : 0;
        void *more = cap > 0 && (size_t)cap <= SIZE_MAX / sizeof *CX->names
                         ? realloc(CX->names, (size_t)cap * sizeof *CX->names) : NULL;
        if (!more) return;
        CX->names = more;
        CX->cap_names = cap;
    }
    nm = nmzci_strdup(name);
    pa = nmzci_strdup(path);
    if (!nm || !pa) {
        free(nm);
        free(pa);
        return;
    }
    CX->names[CX->n_names].name = nm;
    CX->names[CX->n_names].path = pa;
    CX->n_names++;
}

const char *nmzci_with_files(const char *msg) {
    nmzp_buf b;
    const char *p = msg;
    if (!CX->n_names) return msg;
    nmzp_buf_init(&b);
    while (*p) {
        int k, hit = -1;
        size_t len = 0;
        for (k = 0; k < CX->n_names; k++) {
            size_t l = strlen(CX->names[k].name);
            if (l > len && !strncmp(p, CX->names[k].name, l)) {
                hit = k;
                len = l;
            }
        }
        if (hit >= 0) {
            nmzp_buf_str(&b, CX->names[hit].path);
            p += len;
        } else {
            nmzp_buf_add(&b, p++, 1);
        }
    }
    if (b.oom || !b.data) { /* (the server's words as they are) */
        nmzp_buf_free(&b);
        return msg;
    }
    free(CX->with_files);
    CX->with_files = b.data;
    return CX->with_files;
}

/* an error answer, printed with where it came from; returns 1 */
int nmzci_server_error(nmzci_state *st, const reply *rp) {
    const char *what, *file;
    if (nmzci_transfer_stopped(&what, &file)) { /* the caller stopped a file on its way: not the server's error */
        nmzci_eprintf("error: the %s of %s was stopped\n", what, file);
        if (!strcmp(what, "upload") || nmzp_client_has(nmzci_remote_client(st), "download-resume"))
            nmzci_eprintf("  (the same command goes on from what %s)\n",
                          strcmp(what, "upload") ? "arrived" : "the server received, within 24 hours");
        return 1;
    }
    if (rp->status < 0 && rp->e.code <= 0 && st->remote.no_login) return 1; /* the missing password: said already */
    if (rp->status < 0 && rp->e.code <= 0) { /* no connection: the reason is in the message */
        nmzci_eprintf("error: %s: %s\n", nmzci_remote_where(st), nmzp_error_message(&rp->e));
        if (strstr(nmzp_error_message(&rp->e), "lost"))
            nmzci_eprintf("  (the connection went: what the server did with the request can be asked once it is back%s)\n",
                    nmzp_error_job(&rp->e)[0] ? ", `jobs show ID`" : "");
        return 1;
    }
    nmzci_note_failure(rp->e.code, rp->e.name, nmzp_error_message(&rp->e), nmzp_error_job(&rp->e), rp->e.retry_after_s);
    /* (round 6a) the server's words alone: its error's code (rp->e.name) is for programs, in --json's error object and
     * nmzc_failure_get, not in the text */
    nmzci_eprintf("error: %s: %s\n", nmzci_remote_where(st), nmzci_with_files(nmzp_error_message(&rp->e)));
    if (nmzp_error_job(&rp->e)[0])
        nmzci_eprintf("  (job %s: `jobs show %s` tells what became of it)\n", nmzp_error_job(&rp->e), nmzp_error_job(&rp->e));
    if (rp->e.code == NMZP_E_CONFLICT && strstr(nmzp_error_message(&rp->e), "overwrite"))
        nmzci_eprintf("  (`new ... --overwrite` or `import ... --overwrite` replaces it, or `models delete NAME` removes "
                        "it)\n");
    if (rp->e.code == NMZP_E_UNAUTHORIZED)
        nmzci_eprintf(NMZCI_S(st->remote.user)[0] ? "  (the user name or the password is wrong)\n"
                                           : "  (the token is missing or wrong: `token =` in the profile, or --token)\n");
    if (rp->e.code == NMZP_E_TOO_MANY_FAILURES && rp->e.retry_after_s)
        nmzci_eprintf("  (locked after too many failed logins: try again in %lld s)\n", (long long)rp->e.retry_after_s);
    return 1;
}

int nmzci_req_size(nmzci_state *st, req *r, const char *what, long long v) {
    nmzp_client *c;
    if (r->refused) return 0;
    if (v <= NMZP_NARROW_MAX && v >= -NMZP_NARROW_MAX - 1) return 1; /* (every server reads it) */
    if (!(c = nmzci_remote_client(st))) return 1; /* (no connection: the call says why) */
    if (!c->connected) { /* the server's capabilities come with its greeting */
        nmzp_error e = {0};
        int r2 = nmzp_client_connect(c, &e);
        nmzp_error_clear(&e);
        if (r2) return 1; /* (the call connects again and says why not) */
    }
    if (nmzp_client_size_fits(c, what, v, NULL)) return 1;
    r->refused = 1; /* (nothing kept but the name and the value: a request dropped after it leaks nothing) */
    r->refused_what = what;
    r->refused_v = v;
    return 0;
}

/* the client's connection, connected (to know the server's capabilities), or NULL */
static nmzp_client *connected(nmzci_state *st) {
    nmzp_client *c = nmzci_remote_client(st);
    if (c && !c->connected) {
        nmzp_error e = {0};
        int r2 = nmzp_client_connect(c, &e);
        nmzp_error_clear(&e);
        if (r2) return NULL; /* (the request connects again and says why not) */
    }
    return c;
}

/* e: the refusal of what (past limit) by the server c before no-fixed-limits, as the server would say it */
static void old_refusal(const nmzp_client *c, const char *what, const char *limit, nmzp_error *e) {
    nmzp_error_set(e, NMZP_E_BAD_REQUEST, "bad_request",
                   "%s, more than the server at %s:%d (%s %s) takes (%s): the server does not have the capability "
                   "no-fixed-limits",
                   what, c->host, c->port, c->server[0] ? c->server : "?", c->server_version[0] ? c->server_version : "?",
                   limit);
}

int nmzci_req_refused(nmzci_state *st, req *r, reply *rp) {
    nmzp_client *c = (nmzp_client *)st->remote.client;
    if (!r->refused && r->old_project && (c = connected(st)) != NULL && !nmzp_client_has(c, "no-fixed-limits")) {
        char *what = nmzci_aprintf("the project '%s' has %zu characters", NMZCI_S(st->remote.project),
                                   strlen(NMZCI_S(st->remote.project)));
        memset(rp, 0, sizeof *rp);
        rp->status = 1; /* (the client says it before sending) */
        old_refusal(c, what ? what : "the project", "a name of at most 64 characters", &rp->e);
        free(what);
        nmzp_buf_free(&r->b);
        return 1;
    }
    if (!r->refused) return 0;
    memset(rp, 0, sizeof *rp);
    rp->status = 1; /* the protocol's message, as the server would answer it (the client says it before sending) */
    if (!c || nmzp_client_size_fits(c, r->refused_what, r->refused_v, &rp->e))
        nmzp_error_set(&rp->e, NMZP_E_PAYLOAD_TOO_LARGE, "payload_too_large", "%s of %lld is past 2^31-1 (2147483647)",
                       r->refused_what ? r->refused_what : "a size", r->refused_v); /* (the connection went since) */
    nmzp_buf_free(&r->b);
    return 1;
}

int nmzci_old_limit(nmzci_state *st, const char *what, long long value, long long old, const char *limit) {
    nmzp_client *c;
    reply rp;
    if (value <= old || !st->remote.active) return 0; /* (within it; locally there is none) */
    if (!(c = connected(st))) return 0; /* (no connection: the request says why) */
    if (nmzp_client_has(c, "no-fixed-limits")) return 0;
    memset(&rp, 0, sizeof rp);
    rp.status = 1; /* the refusal as the server would answer it (the client says it before sending) */
    old_refusal(c, what, limit, &rp.e);
    nmzci_server_error(st, &rp);
    nmzci_reply_free(&rp);
    return 1;
}

int64_t nmzci_page_size(nmzci_state *st) {
    nmzp_client *c;
    if (CX->page_size <= NMZCI_OLD_PAGE_MAX || !st->remote.active) return CX->page_size;
    if ((c = connected(st)) != NULL && !nmzp_client_has(c, "no-fixed-limits"))
        return NMZCI_OLD_PAGE_MAX; /* (a 1.2 server's page is 1..1000: more pages of it, not a refusal) */
    return CX->page_size;
}

int nmzci_old_name(nmzci_state *st, const char *what, const char *name) {
    size_t n = name ? strlen(name) : 0;
    char *w;
    int rc;
    if (n <= NMZCI_OLD_NAME_MAX || !st->remote.active) return 0;
    w = nmzci_aprintf("%s '%s' has %zu characters", what, name, n); /* (whole: the name as it was given) */
    rc = nmzci_old_limit(st, w ? w : what, (long long)n, NMZCI_OLD_NAME_MAX, "a name of at most 64 characters");
    free(w);
    return rc;
}

/* send r (consumed) and wait for its answer */
int nmzci_remote_call(nmzci_state *st, req *r, reply *rp) {
    nmzp_client *c;
    if (nmzci_req_refused(st, r, rp)) return rp->status;
    c = nmzci_remote_client(st);
    memset(rp, 0, sizeof *rp);
    nmzp_mw_end_map(&r->w);
    if (!c) {
        nmzp_buf_free(&r->b);
        rp->status = -1;
        nmzp_error_say(&rp->e, "%s", st->remote.no_login ? "" : "out of memory");
        return -1;
    }
    nmzci_timing("%s: request built", r->op);
    rp->status = nmzp_call(c, &r->b, &rp->v, &rp->e);
    nmzp_buf_free(&r->b);
    nmzci_timing("%s: answered (round trip)", r->op);
    return rp->status;
}

int nmzci_upload(nmzci_state *st, req *r, const void *data, size_t n, reply *rp) {
    nmzp_client *c;
    if (nmzci_req_refused(st, r, rp)) return rp->status;
    c = nmzci_remote_client(st);
    memset(rp, 0, sizeof *rp);
    nmzp_mw_kint(&r->w, "size", (long long)n);
    nmzp_mw_end_map(&r->w);
    nmzci_timing("%s: request built", r->op);
    rp->status = c ? nmzp_call_upload_mem(c, &r->b, data, n, &rp->v, &rp->e) : -1;
    nmzp_buf_free(&r->b);
    nmzci_timing("%s: %.1f MiB sent, answered", r->op, (double)n / 1048576.0);
    return rp->status;
}

int64_t nmzci_file_read(void *user, void *buf, size_t max) {
    size_t k = fread(buf, 1, max, (FILE *)user);
    if (k && nmzci_transfer_add((long long)k)) return -1; /* (the caller stops it) */
    return k ? (int64_t)k : (ferror((FILE *)user) ? -1 : 0);
}

int nmzci_upload_file(nmzci_state *st, req *r, FILE *in, long long n, reply *rp) {
    nmzp_client *c;
    if (nmzci_req_refused(st, r, rp)) return rp->status;
    c = nmzci_remote_client(st);
    memset(rp, 0, sizeof *rp);
    nmzp_mw_kint(&r->w, "size", n);
    nmzp_mw_end_map(&r->w);
    nmzci_timing("%s: request built", r->op);
    rp->status = c ? nmzp_call_upload(c, &r->b, (uint64_t)n, nmzci_file_read, in, &rp->v, &rp->e) : -1;
    nmzp_buf_free(&r->b);
    nmzci_timing("%s: %.1f MiB sent, answered", r->op, (double)n / 1048576.0);
    return rp->status;
}

/* the bytes of a file from an offset, in the pieces the protocol asks for: no more than `left` (a file grown
 * since its size was taken is sent as it was); a read error is -1 */
typedef struct piece_rd {
    FILE *f;
    long long left;
} piece_rd;

static int64_t piece_read(void *user, void *buf, size_t max) {
    piece_rd *p = (piece_rd *)user;
    size_t k;
    if ((long long)max > p->left) max = (size_t)p->left;
    if (max == 0) return 0;
    k = fread(buf, 1, max, p->f);
    if (k == 0) return ferror(p->f) ? -1 : 0;
    p->left -= (long long)k;
    if (nmzci_transfer_add((long long)k)) return -1; /* (the caller stops it: it resumes from what arrived) */
    return (int64_t)k;
}

/* a dataset upload's request (§8.1): the file `file` of `total` bytes from `offset` on, read in pieces as it is
 * sent (never whole in memory); resumable from offset when the server can, compressed when it takes zstd and the
 * program may. Its SHA-256 goes with it, so that the server checks what it stored: a file changed since it was
 * hashed is refused, not stored under the old hash's name. */
static int upload_dataset(nmzci_state *st, const char *name, const char *format, const char *labels, int resume,
                          long long offset, const char *sha, const char *file, long long total, int zstd, reply *rp,
                          uint64_t *wire) {
    nmzp_client *c = nmzci_remote_client(st);
    piece_rd in;
    req r;
    memset(rp, 0, sizeof *rp);
    *wire = 0;
    in.left = total - offset;
    if (!(in.f = nmzci_fopen(file, "rb")) || nmzci_fseek64(in.f, offset) != 0) { /* 2: the file, said here */
        if (in.f) fclose(in.f);
        nmzci_fail_file(NULL, file);
        return rp->status = 2;
    }
    begin(&r, "datasets.upload");
    nmzp_mw_kstr(&r.w, "name", name);
    nmzp_mw_kstr(&r.w, "format", format);
    if (labels) nmzp_mw_kstr(&r.w, "labels", labels);
    nmzp_mw_kbool(&r.w, "overwrite", 1);
    if (resume) {
        nmzp_mw_kbool(&r.w, "resume", 1);
        nmzp_mw_kint(&r.w, "offset", offset);
    }
    nmzp_mw_kstr(&r.w, "sha256", sha);
    if (zstd) nmzp_mw_kstr(&r.w, "encoding", "zstd");
    nmzp_mw_kint(&r.w, "size", total);
    nmzp_mw_end_map(&r.w);
    nmzci_timing("%s: request built", r.op);
    nmzci_transfer_begin(NMZC_TRANSFER_SENDING, file, total, offset);
    if (!c) {
        rp->status = -1;
    } else if (zstd) {
        rp->status = nmzp_call_upload_zstd(c, &r.b, (uint64_t)(total - offset), st->remote.compress_level, piece_read, &in,
                                           &rp->v, &rp->e, wire);
    } else {
        rp->status = nmzp_call_upload(c, &r.b, (uint64_t)(total - offset), piece_read, &in, &rp->v, &rp->e);
        *wire = rp->status == 0 ? (uint64_t)(total - offset) : 0;
    }
    nmzci_transfer_end();
    fclose(in.f);
    nmzp_buf_free(&r.b);
    nmzci_timing("%s: %.1f MiB sent%s, answered", r.op, (double)(total - offset) / 1048576.0, zstd ? " (zstd)" : "");
    return rp->status;
}

/* into a buffer, counted when a file is on its way (nmzci_transfer_begin) */
static int counted_write(void *user, const void *p, size_t n) {
    if (nmzp_write_to_buf(user, p, n)) return -1;
    return nmzci_transfer_add((long long)n) ? -1 : 0;
}

/* a download (a model file, a trace) into out; rp->v = its head */
int nmzci_remote_download(nmzci_state *st, req *r, nmzp_buf *out, reply *rp) {
    nmzp_client *c;
    if (nmzci_req_refused(st, r, rp)) return rp->status;
    c = nmzci_remote_client(st);
    memset(rp, 0, sizeof *rp);
    nmzp_mw_end_map(&r->w);
    nmzci_timing("%s: request built", r->op);
    rp->status = c ? nmzp_call_download(c, &r->b, &rp->v, counted_write, out, &rp->e) : -1;
    nmzp_buf_free(&r->b);
    nmzci_timing("%s: %.1f MiB received", r->op, (double)out->len / 1048576.0);
    return rp->status;
}

int nmzci_remote_download_to(nmzci_state *st, req *r, nmzp_write_fn write, void *user, reply *rp) {
    nmzp_client *c;
    if (nmzci_req_refused(st, r, rp)) return rp->status;
    c = nmzci_remote_client(st);
    memset(rp, 0, sizeof *rp);
    nmzp_mw_end_map(&r->w);
    rp->status = c ? nmzp_call_download(c, &r->b, &rp->v, write, user, &rp->e) : -1;
    nmzp_buf_free(&r->b);
    return rp->status;
}

int nmzci_need_model(nmzci_state *st) {
    if (NMZCI_S(st->remote.model)[0]) return 1;
    nmzci_eprintf("error: no model selected on %s\nhint: -m FILE or `load FILE` uploads one, `load NAME` picks one there, "
                    "`new ...` creates one\n",
            nmzci_remote_where(st));
    return 0;
}

void nmzci_random_name(char *out, size_t n, const char *prefix) {
    unsigned char r[3];
    char hex[7];
    nmzp_random(r, sizeof r);
    nmzp_hex(r, sizeof r, hex);
    snprintf(out, n, "%s-%s", prefix, hex);
}

/* a model name from a file name: its base name without .nmz, made valid; whole (since 2.0.0's round 5d: it was cut
 * at 64 characters), cut at 64 only for a server before no-fixed-limits, which takes no longer one. malloc'd; NULL =
 * out of memory */
char *nmzci_name_from_file(nmzci_state *st, const char *file) {
    const char *b = file, *p;
    size_t w = 0, most = SIZE_MAX, n;
    nmzp_client *cl;
    char *out;
    for (p = file; *p; p++)
        if (*p == '/' || *p == '\\') b = p + 1;
    n = strlen(b) + 16; /* (room for the name, or model-XXXXXX) */
    if (!(out = malloc(n))) return NULL;
    if (strlen(b) > NMZCI_OLD_NAME_MAX && st->remote.active && (cl = connected(st)) != NULL &&
        !nmzp_client_has(cl, "no-fixed-limits"))
        most = NMZCI_OLD_NAME_MAX; /* (as before: the name is the client's own, not refused) */
    for (p = b; *p && w < most; p++) {
        char c = *p;
        if (!strcmp(p, ".nmz")) break;
        int keep = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_' ||
                   (c == '.' && w > 0); /* a dot, but not first */
        out[w] = keep ? c : '-';
        w++;
    }
    while (w && out[w - 1] == '.') w--;
    out[w] = '\0';
    if (!nmzp_name_valid(out)) nmzci_random_name(out, n, "model");
    return out;
}

/* ---------------------------------------------------------- datasets */

/* client.hashes beside client.state: "SIZE MTIME SHA256 PATH" lines, so a
 * file the server has already is not read and hashed again on every call
 * (0.3 s for 60 MB) */
static char *hashes_path(void) { /* (malloc'd; NULL = out of memory) */
    char *st = nmzci_state_path(), *out;
    size_t k;
    if (!st) return NULL;
    k = strlen(st);
    if (k >= 12 && !strcmp(st + k - 12, "client.state")) st[k - 12] = '\0';
    out = nmzci_aprintf("%sclient.hashes", st);
    free(st);
    return out;
}

static int hash_lookup(const char *abs, long long size, long long mtime, char hex[65]) {
    char *path = hashes_path(), *line;
    FILE *f = path ? nmzci_fopen(path, "rb") : NULL;
    int found = 0;
    free(path);
    if (!f) return 0;
    while (!found && (line = nmzci_read_line(f)) != NULL) {
        long long s2, m2;
        char h[65];
        int off = 0;
        if (sscanf(line, "%lld %lld %64s %n", &s2, &m2, h, &off) == 3 && off > 0 && s2 == size && m2 == mtime &&
            !strcmp(line + off, abs) && strlen(h) == 64) {
            memcpy(hex, h, 65);
            found = 1;
        }
        free(line);
    }
    fclose(f);
    return found;
}

static void hash_store(const char *abs, long long size, long long mtime, const char *hex) {
    char *path, *tmp, *line;
    FILE *f, *g;
    int kept = 0;
    if (!(path = hashes_path())) return;
    if (!(tmp = nmzci_aprintf("%s.tmp", path)) || !(g = nmzci_fopen_private(tmp, "wb"))) { /* no place to remember it: hashed again next time */
        free(tmp);
        free(path);
        return;
    }
    fprintf(g, "%lld %lld %s %s\n", size, mtime, hex, abs);
    if ((f = nmzci_fopen(path, "rb")) != NULL) { /* the newest hashes_kept (client.conf, 500) other entries */
        while (kept < CX->hashes_kept && (line = nmzci_read_line(f)) != NULL) {
            long long s2, m2;
            char h[65];
            int off = 0;
            if (sscanf(line, "%lld %lld %64s %n", &s2, &m2, h, &off) == 3 && off > 0 && strcmp(line + off, abs)) {
                fprintf(g, "%s\n", line);
                kept++;
            }
            free(line);
        }
        fclose(f);
    }
    if (fclose(g) != 0 || nmzci_replace_file(tmp, path) != 0) nmzci_remove_file(tmp);
    free(tmp);
    free(path);
}

/* upload a local file as a dataset (once: named by its content); the name into out */
int nmzci_need_cap(nmzci_state *st, const char *cap, const char *what);

/* the server refused the compressed stream itself (its window limit, or compressed uploads switched off) */
static int zstd_refused(const reply *rp) {
    return rp->status == 1 && ((!strcmp(rp->e.name, "payload_too_large") && strstr(nmzp_error_message(&rp->e), "window")) ||
                               (!strcmp(rp->e.name, "bad_request") && strstr(nmzp_error_message(&rp->e), "uncompressed")));
}

/* a file's SHA-256 (lowercase hex) through client.hashes: an unchanged file is not read again; 0 = ok */
int nmzci_remote_file_sha256(const char *file, char hex[65]) {
    long long fsize = 0, mtime = 0;
    int stamped = nmzci_file_stamp(file, &fsize, &mtime) == 0;
    char *abs = nmzci_abspath(file), buf[1 << 16];
    unsigned char d[32];
    long long len = 0;
    size_t got;
    nmzp_sha256 sh;
    FILE *f;
    if (stamped && abs && hash_lookup(abs, fsize, mtime, hex)) {
        free(abs);
        nmzci_timing("%s: client.hashes hit (the file is not read)", file);
        return 0;
    }
    if (!(f = nmzci_fopen(file, "rb"))) { /* read in pieces: a model's weights may be gigabytes */
        free(abs);
        return 1;
    }
    nmzp_sha256_init(&sh);
    nmzci_transfer_begin(NMZC_TRANSFER_READING, file, stamped ? fsize : 0, 0);
    while ((got = fread(buf, 1, sizeof buf, f)) > 0) {
        nmzp_sha256_update(&sh, buf, got);
        len += (long long)got;
        nmzci_transfer_add((long long)got); /* (how far it is; reading is not stopped) */
    }
    nmzci_transfer_end();
    fclose(f);
    nmzp_sha256_final(&sh, d);
    nmzp_hex(d, 32, hex);
    nmzci_timing("%s: client.hashes miss, SHA-256 read in pieces (%.1f MiB)", file, (double)len / 1048576.0);
    if (stamped && abs && len == fsize) hash_store(abs, fsize, mtime, hex);
    free(abs);
    return 0;
}

/* file as a dataset, named after `as` (NULL: the file) */
static int put_dataset_in(nmzci_state *st, const char *file, const char *as, const char *format, const char *labels,
                          char **name) {
    char hex[65], base[48], *out = NULL;
    size_t i, w = 0;
    int zstd = 0;
    long long sent_from = 0, len = 0, mtime = 0;
    uint64_t wire = 0;
    double t0 = 0;
    const char *b = as ? as : file;
    req r;
    reply rp;
    /* float64 columns (.nmzd version 2): a server before them cannot read the file; say so before sending it */
    if (format && !strcmp(format, "nmzd") && nmzci_nmzd_version(file) >= 2 &&
        nmzci_need_cap(st, "nmzd-f64", "a .nmzd file with float64 columns (version 2; repack it without --f64-columns)"))
        return 1;
    /* its size, then its SHA-256 read in pieces (client.hashes: an unchanged file is not read for it); the upload
     * reads it again in pieces as it sends: the file is never whole in memory */
    if (nmzci_file_stamp(file, &len, &mtime) != 0 || nmzci_remote_file_sha256(file, hex) != 0) return nmzci_fail_file(NULL, file);
    for (i = 0; b[i]; i++)
        if (b[i] == '/' || b[i] == '\\') b += i + 1, i = (size_t)-1;
    for (i = 0; b[i] && w < 32; i++) {
        char c = b[i];
        base[w++] = (char)((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ? c : '-');
    }
    base[w] = '\0';
    /* (the name's form: at most 32 characters of the file's name and 10 of its SHA-256, as every version has made it:
     * the server finds the same file under the same name) */
    if (!(*name = out = nmzci_aprintf("%s-%.10s", w && base[0] != '-' ? base : "data", hex))) return nmzci_fail("out of memory%s", "");
    begin(&r, "datasets.describe");
    nmzp_mw_kstr(&r.w, "name", out);
    remember_name(out, as ? as : file);
    if (nmzci_remote_call(st, &r, &rp) == 0 && nmzp_get_str(rp.v, "sha256") && !strcmp(nmzp_get_str(rp.v, "sha256"), hex)) {
        nmzci_reply_free(&rp);
        return 0; /* the server has it already */
    }
    if (rp.status < 0) {
        nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp);
        return 1;
    }
    nmzci_reply_free(&rp);
    if (nmzp_client_has(nmzci_remote_client(st), "storage")) { /* the same bytes under another name: that one */
        const nmzp_val *it;
        size_t k;
        int found = 0;
        char *next = NULL;
        do { /* (round 5e: every page, each from the one before's "next"; it read the first page only) */
            begin(&r, "datasets.list");
            nmzp_mw_kstr(&r.w, "sha256", hex);
            nmzp_mw_kint(&r.w, "limit", nmzci_page_size(st)); /* (client.conf's page_size) */
            if (next) nmzp_mw_kstr(&r.w, "cursor", next);
            if (nmzci_remote_call(st, &r, &rp) == 0 && (it = nmzp_get(rp.v, "items")) != NULL) {
                const char *more = nmzp_get_str(rp.v, "next");
                for (k = 0; k < it->n && !found; k++) {
                    const char *nm = nmzp_get_str(it->items[k], "name"), *fm = nmzp_get_str(it->items[k], "format");
                    const char *lb = nmzp_get_str(it->items[k], "labels");
                    if (nm && fm && format && !strcmp(fm, format) && !(labels && *labels) == !(lb && *lb) &&
                        (!labels || !*labels || !strcmp(labels, lb))) {
                        char *had = nmzci_strdup(nm); /* (the server's name, whole: it was cut to the caller's room) */
                        if (had) {
                            free(*name);
                            *name = out = had;
                        }
                        remember_name(out, as ? as : file);
                        found = 1;
                    }
                }
                nmzci_set_cursor(&next, !found && more && it->n ? more : "");
            } else {
                nmzci_set_cursor(&next, ""); /* (an error: an upload as without the check) */
            }
            nmzci_reply_free(&rp);
        } while (next);
        if (found) {
            if (nmzci_verbose()) nmzci_printf("  (%s holds this file already: no upload)\n", out);
            return 0;
        }
    }
    zstd = st->remote.compress && nmzp_client_has(nmzci_remote_client(st), "upload-zstd"); /* compressed uploads */
    t0 = nmzci_now();
    if (nmzp_client_has(nmzci_remote_client(st), "upload-resume")) { /* resumed from the server's bytes */
        static const int wait_s[] = {2, 5, 10};
        const char *what, *stopped_file;
        int attempt;
        for (attempt = 0;; attempt++) {
            long long offset = 0;
            begin(&r, "datasets.upload_offset");
            nmzp_mw_kstr(&r.w, "name", out);
            nmzp_mw_kint(&r.w, "size", len);
            nmzp_mw_kstr(&r.w, "sha256", hex);
            if (nmzci_remote_call(st, &r, &rp) == 0) nmzp_get_int(rp.v, "offset", &offset);
            nmzci_reply_free(&rp);
            if (offset < 0 || offset > len) offset = 0;
            if (offset > 0)
                nmzci_printf("(resuming the upload of %s at %.1f of %.1f MiB: the server kept what it received)\n", file,
                       offset / 1048576.0, (double)len / 1048576.0);
            nmzci_timing("%s: the server holds %lld bytes of it", file, offset);
            upload_dataset(st, out, format, labels, 1, offset, hex, file, len, zstd, &rp, &wire);
            sent_from = offset;
            if (zstd && zstd_refused(&rp)) { /* this server's window limit (or a switch): the same bytes, uncompressed */
                nmzci_eprintf("note: %s did not take the compressed stream (%s): sending %s uncompressed\n",
                        nmzci_remote_where(st), nmzp_error_message(&rp.e), file);
                nmzci_reply_free(&rp);
                zstd = 0;
                continue;
            }
            if (rp.status >= 0 || attempt >= CX->transfer_retries || nmzci_transfer_stopped(&what, &stopped_file))
                break; /* (client.conf's transfer_retries, 3; the caller stopped it: the connection was let go, and the
                        * server keeps what it received) */
            nmzci_eprintf("(the connection to %s was lost during the upload of %s: %s; trying again in %d s, from what the "
                            "server received)\n",
                    nmzci_remote_where(st), file, nmzp_error_message(&rp.e), attempt < 3 ? wait_s[attempt] : 10);
            if (nmzci_wait_ms((attempt < 3 ? wait_s[attempt] : 10) * 1000)) break; /* stopped while it waits: the lost
                                                                                  connection is said (10 s after the third) */
            nmzci_reply_free(&rp);
        }
    } else {
        upload_dataset(st, out, format, labels, 0, 0, hex, file, len, zstd, &rp, &wire);
        if (zstd && zstd_refused(&rp)) {
            nmzci_eprintf("note: %s did not take the compressed stream (%s): sending %s uncompressed\n",
                    nmzci_remote_where(st), nmzp_error_message(&rp.e), file);
            nmzci_reply_free(&rp);
            zstd = 0;
            upload_dataset(st, out, format, labels, 0, 0, hex, file, len, 0, &rp, &wire);
        }
    }
    if (rp.status != 0) {
        int rc = rp.status == 2 ? 1 : nmzci_server_error(st, &rp); /* 2: the file could not be read (said) */
        if (rp.status < 0 && nmzp_client_has(nmzci_remote_client(st), "upload-resume"))
            nmzci_eprintf("  (the server keeps what it received for 24 hours: the same command resumes the upload)\n");
        nmzci_reply_free(&rp);
        return rc;
    }
    if (zstd && nmzci_verbose()) { /* what went over the wire; --verbose */
        double kib = (double)(len - sent_from) / 1024.0;
        nmzci_printf("(uploaded %s, %.1f KiB, to %s as dataset %s: %.1f KiB%s sent zstd-compressed, %.0f%%, %s)\n", file,
               (double)len / 1024.0, nmzci_remote_where(st), out, (double)wire / 1024.0, sent_from ? " of the rest" : "",
               kib > 0 ? 100.0 * ((double)wire / 1024.0) / kib : 0.0, CLI_DUR(nmzci_now() - t0));
    } else if (!zstd) {
        if (nmzci_verbose()) nmzci_printf("(uploaded %s, %.1f KiB, to %s as dataset %s)\n", file, (double)len / 1024.0, nmzci_remote_where(st), out);
    }
    nmzci_json_add_int("upload_bytes", len); /* a step that uploads several files: their sum */
    nmzci_json_add_int("upload_wire_bytes", (long long)(zstd ? wire : (uint64_t)(len - sent_from)));
    nmzci_reply_free(&rp);
    return 0;
}

/* put_dataset_in, the dataset's name kept in the context (*name, whole; NULL when it failed) */
static int put_dataset(nmzci_state *st, const char *file, const char *as, const char *format, const char *labels,
                       const char **name) {
    char *own = NULL;
    int rc = put_dataset_in(st, file, as, format, labels, &own);
    *name = own ? nmzci_keep_name(own) : NULL;
    if (own && !*name && !rc) rc = nmzci_fail("out of memory%s", "");
    free(own);
    return rc;
}

static int ends_with(const char *s, const char *suffix) {
    size_t a = strlen(s), b = strlen(suffix);
    return a >= b && !strcmp(s + a - b, suffix);
}

/* ------------------------------------------------- an image model's CSV */

/* the server's model reads images (models.describe "image") */
static int image_model(nmzci_state *st) {
    reply rp;
    int yes;
    if (nmzci_model_info(st, &rp)) return 0;
    yes = nmzp_get(rp.v, "image") != NULL && !nmzp_is_nil(nmzp_get(rp.v, "image"));
    nmzci_reply_free(&rp);
    return yes;
}

typedef struct image_ref {
    char hex[65];
    const char *path;
    long long size;
} image_ref;

static int ref_cmp(const void *a, const void *b) { return strcmp(((const image_ref *)a)->hex, ((const image_ref *)b)->hex); }

typedef struct mem_rd {
    const char *p;
    size_t left;
} mem_rd;

static int64_t mem_read(void *user, void *buf, size_t max) {
    mem_rd *m = user;
    if (max > m->left) max = m->left;
    memcpy(buf, m->p, max);
    m->p += max;
    m->left -= max;
    return (int64_t)max;
}

#define IMAGES_A_CALL 1000          /* hashes in one images.missing or images.upload */
#define IMAGE_BYTES_A_CALL (32 << 20) /* the files in one images.upload */

/* images.upload of refs[0..k): their files one after another */
static int upload_images(nmzci_state *st, const image_ref *refs, size_t k) {
    long long total = 0;
    nmzp_buf data;
    size_t i;
    req r;
    reply rp;
    mem_rd m;
    nmzp_buf_init(&data);
    begin(&r, "images.upload");
    nmzp_mw_key(&r.w, "hashes");
    nmzp_mw_arr(&r.w);
    for (i = 0; i < k; i++) nmzp_mw_str(&r.w, refs[i].hex);
    nmzp_mw_end_arr(&r.w);
    nmzp_mw_key(&r.w, "sizes");
    nmzp_mw_arr(&r.w);
    for (i = 0; i < k; i++) nmzp_mw_int(&r.w, refs[i].size);
    nmzp_mw_end_arr(&r.w);
    for (i = 0; i < k; i++) total += refs[i].size;
    nmzp_mw_kint(&r.w, "size", total);
    nmzp_mw_end_map(&r.w);
    for (i = 0; i < k; i++) {
        size_t len = 0;
        char *b = nmzci_read_file(refs[i].path, &len);
        if (!b || len == (size_t)-1 || (long long)len != refs[i].size) {
            free(b);
            nmzp_buf_free(&data);
            nmzp_buf_free(&r.b);
            return nmzci_fail("%s changed while it was sent", refs[i].path);
        }
        if (nmzp_buf_add(&data, b, len)) len = (size_t)-1;
        free(b);
    }
    memset(&rp, 0, sizeof rp);
    m.p = data.data;
    m.left = data.len;
    rp.status = nmzci_remote_client(st) ? nmzp_call_upload(nmzci_remote_client(st), &r.b, data.len, mem_read, &m, &rp.v, &rp.e) : -1;
    nmzp_buf_free(&r.b);
    nmzp_buf_free(&data);
    if (rp.status != 0) {
        int rc = nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp);
        return rc;
    }
    nmzci_reply_free(&rp);
    return 0;
}

/* an image model's CSV: the images it names that the server lacks go first, then the CSV, each image named by its
 * SHA-256 (sha256:HEX), as a dataset named after it */
static int put_image_csv(nmzci_state *st, const char *csv, const char **out) {
    char **vals = NULL, **names = NULL, *path = NULL, *tmp = NULL;
    image_ref *refs = NULL, *u = NULL;
    size_t nv = 0, k, nu = 0, sent = 0;
    int rc = 1;
    if (nmzci_need_cap(st, "image-text", "an image model's CSV (its images)")) return 1;
    if (nmz_csv_column(csv, "image", &vals, &nv) != NMZ_OK) return nmzci_lib_fail("the image column");
    if (!(refs = calloc(nv ? nv : 1, sizeof *refs)) || !(u = calloc(nv ? nv : 1, sizeof *u)) ||
        !(names = calloc(nv ? nv : 1, sizeof *names))) {
        nmzci_fail("out of memory%s", "");
        goto done;
    }
    for (k = 0; k < nv; k++) { /* each row's file and its hash (small files: not in client.hashes) */
        size_t len = 0, pn = strlen(csv) + strlen(vals[k]) + 2;
        char *b;
        free(path); /* (the path whole: the CSV's folder and the value fit in this room; it was path[1100]) */
        if (!(path = malloc(pn))) {
            nmzci_fail("out of memory%s", "");
            goto done;
        }
        if (nmz_image_path(csv, vals[k], path, pn) != NMZ_OK) {
            nmzci_eprintf("error: %s, row %zu: %s\n", csv, k + 1, nmz_last_error());
            goto done;
        }
        if (!(refs[k].path = names[k] = nmzci_strdup(path)) || !(b = nmzci_read_file(path, &len))) {
            char *what = nmzci_aprintf("%s, row %zu, image '%s'", csv, k + 1, vals[k]);
            nmzci_fail_file(what ? what : csv, path);
            free(what);
            goto done;
        }
        nmzp_sha256_hex(b, len, refs[k].hex);
        refs[k].size = (long long)len;
        free(b);
        u[k] = refs[k];
    }
    qsort(u, nv, sizeof *u, ref_cmp); /* each image once */
    for (k = 0; k < nv; k++)
        if (!nu || strcmp(u[nu - 1].hex, u[k].hex)) u[nu++] = u[k];
    for (k = 0; k < nu; k += IMAGES_A_CALL) { /* the ones the server lacks, sent in calls of a few MiB */
        size_t i, m = nu - k < IMAGES_A_CALL ? nu - k : IMAGES_A_CALL, nm = 0;
        image_ref *miss = u + k; /* (compacted in place) */
        const nmzp_val *it;
        req r;
        reply rp;
        begin(&r, "images.missing");
        nmzp_mw_key(&r.w, "hashes");
        nmzp_mw_arr(&r.w);
        for (i = 0; i < m; i++) nmzp_mw_str(&r.w, u[k + i].hex);
        nmzp_mw_end_arr(&r.w);
        if (nmzci_remote_call(st, &r, &rp) != 0) {
            nmzci_server_error(st, &rp);
            nmzci_reply_free(&rp);
            goto done;
        }
        it = nmzp_get(rp.v, "missing");
        for (i = 0; i < m; i++) {
            size_t j;
            int lacks = 0;
            for (j = 0; it && j < it->n && !lacks; j++) lacks = nmzp_str(it->items[j]) && !strcmp(nmzp_str(it->items[j]), u[k + i].hex);
            if (lacks) miss[nm++] = u[k + i];
        }
        nmzci_reply_free(&rp);
        for (i = 0; i < nm;) {
            size_t c = 0;
            long long bytes = 0;
            while (i + c < nm && (!c || bytes + miss[i + c].size <= IMAGE_BYTES_A_CALL)) bytes += miss[i + c++].size;
            if (upload_images(st, miss + i, c)) goto done;
            i += c;
            sent += c;
        }
    }
    if (nmzci_verbose() || sent) nmzci_printf("(%zu image(s) of %s sent to %s, %zu there already)\n", sent, csv, nmzci_remote_where(st), nu - sent);
    { /* the CSV naming the images by their hashes */
        char *text = NULL;
        size_t len = 0;
        FILE *f;
        for (k = 0; k < nv; k++) { /* (names: now the values) */
            free(names[k]);
            if (!(names[k] = malloc(72))) {
                nmzci_fail("out of memory%s", "");
                goto done;
            }
            snprintf(names[k], 72, "sha256:%s", refs[k].hex);
        }
        if (nmz_csv_replace_column(csv, "image", (const char *const *)names, &text, &len) != NMZ_OK) {
            nmzci_lib_fail("the CSV");
            goto done;
        }
        tmp = nmzci_temp_path("neuromz-images-", ".csv");
        f = tmp ? nmzci_fopen_private(tmp, "wb") : NULL;
        if (!f || fwrite(text, 1, len, f) != len) {
            if (f) fclose(f);
            free(text);
            nmzci_fail("cannot write a temporary file for the CSV%s", "");
            goto done;
        }
        fclose(f);
        free(text);
        rc = put_dataset(st, tmp, csv, "csv", NULL, out);
    }
done:
    if (tmp) nmzci_remove_file(tmp);
    free(tmp);
    free(path);
    for (k = 0; names && k < nv; k++) free(names[k]);
    free(names);
    free(refs);
    free(u);
    nmz_strings_free(vals, nv);
    return rc;
}

/* name kept in the context (each once): NULL = out of memory */
const char *nmzci_keep_name(const char *name) {
    size_t k;
    char *d;
    for (k = 0; k < CX->n_kept; k++)
        if (!strcmp(CX->kept[k], name)) return CX->kept[k];
    if (CX->n_kept == CX->cap_kept) {
        size_t cap = CX->cap_kept ? CX->cap_kept * 2 : 8;
        char **more = cap <= SIZE_MAX / sizeof *more ? realloc(CX->kept, cap * sizeof *more) : NULL;
        if (!more) return NULL;
        CX->kept = more;
        CX->cap_kept = cap;
    }
    if (!(d = nmzci_strdup(name))) return NULL;
    CX->kept[CX->n_kept++] = d;
    return d;
}

static int remote_data(nmzci_state *st, const char *spec, int want_test, int kind, const char **out);

/* the server's dataset for a local data spec (the same specs as local mode) */
int nmzci_remote_data(nmzci_state *st, const char *spec, int want_test, int kind, const char **out) {
    const char *name = NULL; /* (whole, kept in the context: it was made[160]) */
    *out = NULL;
    if (remote_data(st, spec, want_test, kind, &name)) return 1;
    if (!(*out = nmzci_keep_name(NMZCI_S(name)))) return nmzci_fail("out of memory%s", "");
    return 0;
}

static int remote_data(nmzci_state *st, const char *spec, int want_test, int kind, const char **out) {
    if (!strcmp(spec, "mnist") || !strcmp(spec, "mnist:train") || !strcmp(spec, "mnist:test") || ends_with(spec, "idx3-ubyte")) {
        char *img, *lab;
        const char *labname = NULL; /* (whole: it was labname[96]) */
        int rc;
        if (ends_with(spec, "idx3-ubyte")) {
            char *p;
            img = nmzci_strdup(spec);
            lab = nmzci_strdup(spec);
            if (img && lab && !(p = strstr(lab, "images-idx3-ubyte"))) {
                free(img);
                free(lab);
                return nmzci_fail("cannot guess the labels file for '%s' (expected a name like train-images-idx3-ubyte)", spec);
            }
            if (img && lab) memcpy(p, "labels-idx1-ubyte", 17);
        } else {
            char *dirb = nmzci_env_text("NEUROMZ_DATA"); /* UTF-8, whole */
            const char *dir = dirb ? dirb : "data";
            int test = !strcmp(spec, "mnist:test") || (!strcmp(spec, "mnist") && want_test);
            img = nmzci_aprintf("%s/%s-images-idx3-ubyte", dir, test ? "t10k" : "train");
            lab = nmzci_aprintf("%s/%s-labels-idx1-ubyte", dir, test ? "t10k" : "train");
            free(dirb);
        }
        if (!img || !lab) {
            free(img);
            free(lab);
            return nmzci_fail("out of memory%s", "");
        }
        if (!nmzci_file_exists(img) || !nmzci_file_exists(lab)) {
            nmzci_fail_file("MNIST", nmzci_file_exists(img) ? lab : img);
            nmzci_eprintf("hint: " CLI_DATA_HINT("get_mnist", "data") " (~11 MB)\n");
            free(img);
            free(lab);
            return 1;
        }
        rc = put_dataset(st, lab, NULL, "idx-labels", NULL, &labname) ||
             put_dataset(st, img, NULL, "idx-images", labname, out);
        free(img);
        free(lab);
        return rc;
    }
    if (!nmzci_file_exists(spec)) { /* a dataset already on the server, by its name (`datasets upload`) */
        req r;
        reply rp;
        int ok;
        if (!nmzp_name_valid(spec)) return nmzci_fail("no such file: %s", spec);
        if (nmzci_old_name(st, "the dataset name", spec)) return 1; /* (a server before no-fixed-limits: at most 64) */
        begin(&r, "datasets.describe");
        nmzp_mw_kstr(&r.w, "name", spec);
        ok = nmzci_remote_call(st, &r, &rp) == 0;
        if (rp.status < 0) {
            int rc = nmzci_server_error(st, &rp);
            nmzci_reply_free(&rp);
            return rc;
        }
        nmzci_reply_free(&rp);
        if (!ok) return nmzci_fail("no such file here, and no dataset of that name on the server: %s", spec);
        *out = spec; /* (of any length) */
        return 0;
    }
    if ((kind & DATA_IMAGES) && nmzci_is_csv(spec)) return put_image_csv(st, spec, out);
    /* a text model's CSV is rows of input,output: a csv dataset */
    return put_dataset(st, spec, NULL, (kind & DATA_SEQUENCE) && !nmzci_is_csv(spec) ? "text" : nmzci_is_nmzd(spec) ? "nmzd" : "csv", NULL, out);
}

/* datasets upload: one file as a dataset, no job; format NULL = from the file; with an image model (-m NAME), or
 * images (--images), a CSV goes with the images it names, as an image model's train would send it */
int nmzci_remote_put_data(nmzci_state *st, const char *file, const char *format, int images, const char **out) {
    if (!nmzci_file_exists(file)) return nmzci_fail("no such file: %s", file);
    if ((!format || !strcmp(format, "csv")) && nmzci_is_csv(file) && (images || (NMZCI_S(st->remote.model)[0] && image_model(st))))
        return put_image_csv(st, file, out);
    return put_dataset(st, file, NULL, format ? format : nmzci_is_nmzd(file) ? "nmzd" : "csv", NULL, out);
}

/* the server's description of the current model */
int nmzci_model_info(nmzci_state *st, reply *rp) {
    req r;
    if (st->remote.info && st->remote.info_model && !strcmp(st->remote.info_model, NMZCI_S(st->remote.model))) { /* `-m NAME` described it a moment
                                                                                  * ago, in this call: not asked again */
        memset(rp, 0, sizeof *rp);
        rp->v = (nmzp_val *)st->remote.info;
        st->remote.info = NULL;
        return 0;
    }
    begin(&r, "models.describe");
    nmzp_mw_kstr(&r.w, "name", NMZCI_S(st->remote.model));
    if (nmzci_remote_call(st, &r, rp) == 0) return 0;
    nmzci_server_error(st, rp);
    nmzci_reply_free(rp);
    return 1;
}

int nmzci_is_sequence(const reply *info) {
    int b = 0;
    nmzp_get_bool(info->v, "sequence", &b);
    return b;
}

int nmzci_data_kind(const reply *info) {
    const nmzp_val *im = nmzp_get(info->v, "image");
    return (nmzci_is_sequence(info) ? DATA_SEQUENCE : 0) | (im && !nmzp_is_nil(im) ? DATA_IMAGES : 0);
}

int nmzci_image_output(const reply *info) { return nmzp_get(info->v, "image_output") != NULL; }

int nmzci_is_diffusion(const reply *info) { return nmzp_get(info->v, "diffusion") != NULL; }

int nmzci_cross_entropy(const reply *info) {
    const char *loss = nmzp_get_str(info->v, "loss");
    return loss && strstr(loss, "cross") != NULL;
}

/* the server's model for the program's own views (show, a trace's printing): its structure alone (layers,
 * parameter names and shapes, vocabulary, tokenizer, classes; no values: GPT-2 small in a few MiB instead of
 * 476), kept by version. The values a view prints come from fetch_values; what a view computes, the server
 * computes. Only `save` downloads the model itself. */
static int download_structure(nmzci_state *st, const char *name, nmz_net **out) {
    reply file;
    req r;
    char *tmp;
    FILE *f;
    nmz_net *net = NULL;
    nmzp_buf data;
    *out = NULL;
    if (nmzci_fetch_caps(st) || nmzci_need_cap(st, "model-structure", "a server's model shown here")) return 1;
    nmzp_buf_init(&data);
    begin(&r, "models.download");
    nmzp_mw_kstr(&r.w, "name", name);
    nmzp_mw_kbool(&r.w, "parameters", 0);
    if (nmzci_remote_download(st, &r, &data, &file) != 0) {
        int rc = nmzci_server_error(st, &file);
        nmzci_reply_free(&file);
        nmzp_buf_free(&data);
        return rc;
    }
    nmzci_reply_free(&file);
    tmp = nmzci_temp_path("neuromz-remote-", ".nmz"); /* (the path whole) */
    f = tmp ? nmzci_fopen_private(tmp, "wb") : NULL; /* in the temporary folder: the user's only */
    if (!f || fwrite(data.data, 1, data.len, f) != data.len) {
        if (f) fclose(f);
        free(tmp);
        nmzp_buf_free(&data);
        return nmzci_fail("cannot write a temporary file for the model's structure%s", NULL);
    }
    fclose(f);
    nmzp_buf_free(&data);
    if (nmz_net_load_structure(&net, tmp) != NMZ_OK) { /* shaped, no values held: the views fetch what they print */
        nmzci_remove_file(tmp);
        free(tmp);
        return nmzci_lib_fail("the model's structure");
    }
    nmzci_remove_file(tmp);
    free(tmp);
    *out = net;
    return 0;
}

/* compare in remote mode: another model's structure */
int nmzci_remote_structure(nmzci_state *st, const char *name, nmz_net **out) { return download_structure(st, name, out); }

int nmzci_fetch(nmzci_state *st) {
    reply info;
    long long v = 0;
    nmz_net *net = NULL;
    if (nmzci_model_info(st, &info)) return 1;
    nmzp_get_int(info.v, "version", &v);
    nmzci_reply_free(&info);
    if (st->net && st->remote.fetched == (int64_t)v) return 0;
    if (download_structure(st, NMZCI_S(st->remote.model), &net)) return 1;
    nmzci_gen_session_drop(st);
    nmz_net_free(st->net);
    st->net = net;
    st->net_serial++;
    st->remote.fetched = (int64_t)v;
    return 0;
}

static uint32_t le32(const unsigned char *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

/* a little-endian number of w bytes (4 or 8) */
static uint64_t le_n(const unsigned char *p, size_t w) {
    uint64_t v = 0;
    size_t i;
    for (i = w; i-- > 0;) v = v << 8 | p[i];
    return v;
}

void nmzci_read_n_keep(const unsigned char *b, size_t n, int64_t T, int wide, int64_t **out) {
    size_t w = wide ? 8 : 4, t;
    *out = NULL;
    if (!b || T <= 0 || n / w != (size_t)T || n % w || !(*out = malloc((size_t)T * sizeof **out))) return;
    for (t = 0; t < (size_t)T; t++, b += w) /* (int32: its sign kept) */
        (*out)[t] = wide ? (int64_t)le_n(b, 8) : (int64_t)(int32_t)le32(b);
}

int nmzci_read_parameters(nmz_net *net, const unsigned char *p, size_t n, int wide) {
    const unsigned char *end = p + n;
    size_t w = wide ? 8 : 4;
    while ((size_t)(end - p) >= 8 + 2 * w) { /* layer, parameter, rank and columns kept: a tensor of rank 0 */
        uint32_t li = le32(p), pi = le32(p + 4);
        uint64_t rank = le_n(p + 8, w), d, keep;
        size_t cols, rows, rr, c;
        nmz_tensor *t;
        p += 8 + w;
        if (rank > NMZ_MAX_RANK || (size_t)(end - p) < w * (rank + 1) || li >= (uint32_t)nmz_net_layer_count(net) ||
            pi >= (uint32_t)nmz_layer_param_count(nmz_net_layer(net, (int)li)))
            return 1;
        t = nmz_layer_param_value(nmz_net_layer(net, (int)li), (int)pi);
        if (!t || rank != (uint64_t)t->rank) t = NULL;
        for (d = 0; t && d < rank; d++)
            if (le_n(p + w * d, w) != (uint64_t)t->shape[d]) t = NULL;
        p += w * rank;
        keep = le_n(p, w);
        p += w;
        if (!t) return 1;
        cols = rank ? (size_t)t->shape[rank - 1] : 1;
        rows = cols ? (size_t)t->size / cols : 0;
        if (keep > cols || (size_t)(end - p) / 4 / (keep ? keep : 1) < (keep ? rows : 0)) return 1;
        if (nmz_tensor_reshape((nmz_tensor *)t, t->rank, t->shape) != NMZ_OK) return 2; /* a structure's: allocated now */
        memset(t->data, 0, (size_t)t->size * sizeof(float));
        for (rr = 0; rr < rows; rr++)
            for (c = 0; c < keep; c++, p += 4) {
                uint32_t u = le32(p);
                memcpy(&t->data[rr * cols + c], &u, 4);
            }
    }
    return p != end;
}

/* the values of some parameters into the fetched structure: layers (NULL = every one), max_columns (0 =
 * every column; else the first N of each row: what `show weights` prints). The rest of a tensor is 0. */
int nmzci_fetch_values(nmzci_state *st, const int *layers, int n_layers, int max_columns) {
    req r;
    reply rp;
    nmzp_buf data;
    int i, rc, wide = 0;
    if (!st->net || !nmz_net_is_structure_only(st->net)) return 0; /* the whole model (an older server's) */
    nmzp_buf_init(&data);
    begin(&r, "models.parameters");
    nmzp_mw_kstr(&r.w, "name", NMZCI_S(st->remote.model));
    if (layers) {
        nmzp_mw_key(&r.w, "layers");
        nmzp_mw_arr(&r.w);
        for (i = 0; i < n_layers; i++) nmzp_mw_int(&r.w, layers[i]);
        nmzp_mw_end_arr(&r.w);
    }
    if (max_columns > 0) nmzp_mw_kint(&r.w, "max_columns", max_columns);
    if (nmzci_remote_download(st, &r, &data, &rp) != 0) {
        rc = nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp);
        nmzp_buf_free(&data);
        return rc;
    }
    if (nmzp_get_bool(rp.v, "wide", &wide) != 1) wide = 0; /* (1.3) the 64-bit layout, only when it says so */
    nmzci_reply_free(&rp);
    rc = nmzci_read_parameters(st->net, (const unsigned char *)data.data, data.len, wide != 0);
    nmzp_buf_free(&data);
    if (rc == 2) return nmzci_fail("out of memory%s", NULL);
    if (rc) return nmzci_fail("the server's parameters do not fit the model's structure%s", NULL);
    return 0;
}

/* --json: a value of a server's answer as it is (lists, settings, progress), its keys kept */
/* (into the step also without --json, as every field: a program reads it from NMZC_EVENT_STEP) */
void nmzci_remote_json_val(const char *k, const nmzp_val *v) {
    size_t i;
    if (!v || v->type == NMZP_NIL) {
        nmzci_json_null(k);
        return;
    }
    switch (v->type) {
    case NMZP_BOOL: nmzci_json_bool(k, v->b); break;
    case NMZP_INT: nmzci_json_int(k, v->i); break;
    case NMZP_FLOAT: nmzci_json_num(k, v->f); break;
    case NMZP_STR: nmzci_json_strn(k, v->s, v->len); break; /* (its bytes all: a NUL is \u0000) */
    case NMZP_BIN: nmzci_json_int(k, (long long)v->len); break; /* bytes: their count */
    case NMZP_ARRAY:
        nmzci_json_begin_arr(k);
        for (i = 0; i < v->n; i++) nmzci_remote_json_val(NULL, v->items[i]);
        nmzci_json_end_arr();
        break;
    case NMZP_MAP:
        nmzci_json_begin_obj(k);
        for (i = 0; i < v->n; i++) nmzci_remote_json_val(v->items[i]->key, v->items[i]);
        nmzci_json_end_obj();
        break;
    default: nmzci_json_null(k); break;
    }
}
