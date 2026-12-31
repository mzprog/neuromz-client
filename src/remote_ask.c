/* remote_ask.c — the session's server asked directly, for a program that shows a server's data itself (NeuroMZ Lab,
 * neuromz_client.h's nmzc_ask): on the connection the commands use, made and logged in as for them; and the choices
 * that a command and such a program must make the same way: which jobs are a model's plan (`jobs wait MODEL`), and
 * the order in which waiting jobs start (`jobs queue`). */
#include "client.h"
#include "ctx.h"

#include <stdlib.h>
#include <string.h>

#include "nmzp.h"
#include "remote.h"
#include "remote_internal.h"

/* ---------------------------------------------------------- the plan of a model */

static int ended(const char *state) {
    return state && (!strcmp(state, "succeeded") || !strcmp(state, "failed") || !strcmp(state, "cancelled") ||
                     !strcmp(state, "interrupted"));
}

/* the server's states of a job that has not ended (jobs.list's filter) */
static const char *const k_unended[] = {"queued", "preparing", "running", "held"};

static int is_on(const nmzp_val *j, const char *model) {
    int gone = 0;
    const char *m = nmzp_get_str(j, "model");
    nmzp_get_bool(j, "model_gone", &gone);
    return !gone && m && !strcmp(m, model);
}

static long long created(const nmzp_val *j) {
    long long t = 0;
    nmzp_get_int(j, "created", &t);
    return t;
}

static int has_stage(const nmzp_val *j) { return nmzp_get(nmzp_get(j, "stage"), "k") != NULL; }

static void state_args(nmzp_mw *w, void *user) { nmzp_mw_kstr(w, "state", (const char *)user); }
static void batch_args(nmzp_mw *w, void *user) { nmzp_mw_kstr(w, "batch", (const char *)user); }

/* a list of values that one owns: the items of pages, taken over */
static int take_items(nmzci_pages *p, nmzp_val ***items, size_t *n) {
    size_t i, k;
    nmzp_val **more = realloc(*items, (*n + p->count + 1) * sizeof *more);
    if (!more) return -1;
    *items = more;
    for (i = 0; i < p->page_count; i++) {
        nmzp_val *page = p->pages[i].v, *it = NULL;
        for (k = 0; page && k < page->n; k++)
            if (page->items[k]->key && !strcmp(page->items[k]->key, "items")) it = page->items[k];
        for (k = 0; it && k < it->n; k++) more[(*n)++] = it->items[k];
        if (it) it->n = 0; /* (they are the caller's now) */
    }
    return 0;
}

static void free_items(nmzp_val **items, size_t n) {
    while (n--) nmzp_val_free(items[n]);
    free(items);
}

static int by_stage(const void *pa, const void *pb) {
    const nmzp_val *a = *(const nmzp_val *const *)pa, *b = *(const nmzp_val *const *)pb;
    long long x = 0, y = 0;
    nmzp_get_int(nmzp_get(a, "stage"), "k", &x);
    nmzp_get_int(nmzp_get(b, "stage"), "k", &y);
    return x < y ? -1 : x > y;
}

static int oldest_first(const void *pa, const void *pb) {
    const nmzp_val *a = *(const nmzp_val *const *)pa, *b = *(const nmzp_val *const *)pb;
    const char *x = nmzp_get_str(a, "id"), *y = nmzp_get_str(b, "id");
    long long ta = created(a), tb = created(b);
    if (ta != tb) return ta < tb ? -1 : 1;
    return strcmp(x ? x : "", y ? y : "");
}

/* An array value of these items (taken over), or NULL without memory (then they are freed). */
static nmzp_val *array_of(nmzp_val **items, size_t n) {
    nmzp_val *a = calloc(1, sizeof *a);
    if (!a) {
        free_items(items, n);
        return NULL;
    }
    a->type = NMZP_ARRAY;
    a->items = items;
    a->n = n;
    return a;
}

/* a job reads the dataset: its data or its validation data names it (one file, or each of several) */
static int names_set(const nmzp_val *j, const char *one, const char *many, const char *dataset) {
    const nmzp_val *a = nmzp_get(j, many);
    size_t k;
    if (nmzp_get_str(j, one) && !strcmp(nmzp_get_str(j, one), dataset)) return 1;
    for (k = 0; a && a->type == NMZP_ARRAY && k < a->n; k++)
        if (nmzp_str(a->items[k]) && !strcmp(nmzp_str(a->items[k]), dataset)) return 1;
    return 0;
}

static int uses_dataset(const nmzp_val *j, const char *dataset) {
    return names_set(j, "dataset", "datasets", dataset) || names_set(j, "validation", "validations", dataset);
}

/* the first job that has not ended and that `on` says works on name: its id into *job (malloc'd; NULL: none) */
static int busy(nmzci_state *st, int (*on)(const nmzp_val *j, const char *name), const char *name, char **job,
                reply *fail) {
    size_t i, k;
    *job = NULL;
    for (i = 0; i < sizeof k_unended / sizeof k_unended[0] && !*job; i++) {
        nmzci_pages p;
        if (nmzci_remote_list(st, "jobs.list", state_args, (void *)k_unended[i], &p, fail)) return 1;
        for (k = 0; k < p.page_count && !*job; k++) {
            const nmzp_val *it = nmzp_get(p.pages[k].v, "items");
            size_t q;
            for (q = 0; it && q < it->n && !*job; q++)
                if (on(it->items[q], name) && !ended(nmzp_get_str(it->items[q], "state")) &&
                    nmzp_get_str(it->items[q], "id"))
                    *job = nmzci_strdup(nmzp_get_str(it->items[q], "id"));
        }
        nmzci_pages_free(&p);
    }
    return 0;
}

int nmzci_model_busy(nmzci_state *st, const char *model, char **job, reply *fail) {
    return busy(st, is_on, model, job, fail);
}

int nmzci_dataset_busy(nmzci_state *st, const char *dataset, char **job, reply *fail) {
    return busy(st, uses_dataset, dataset, job, fail);
}

int nmzci_plan_find(nmzci_state *st, const char *model, const char *batch_in, char **batch, nmzp_val **out, reply *fail) {
    nmzp_val **all = NULL, **kept;
    size_t count = 0, i, k = 0;
    const nmzp_val *first = NULL;
    nmzci_pages p;
    *out = NULL;
    *batch = NULL;
    if (nmzci_set_str(batch, batch_in)) { /* (whole, malloc'd: it was the caller's room) */
        memset(fail, 0, sizeof *fail);
        fail->status = -1;
        nmzp_error_say(&fail->e, "out of memory");
        return 1;
    }
    if (!(*batch)[0]) { /* the model's oldest job that has not ended: its plan, or none */
        for (i = 0; i < sizeof k_unended / sizeof k_unended[0]; i++) {
            if (nmzci_remote_list(st, "jobs.list", state_args, (void *)k_unended[i], &p, fail)) {
                free_items(all, count);
                return 1;
            }
            k = take_items(&p, &all, &count);
            nmzci_pages_free(&p);
            if (k) goto no_memory;
        }
        qsort(all, count, sizeof *all, oldest_first);
        for (i = 0; i < count && !first; i++)
            if (is_on(all[i], model) && !ended(nmzp_get_str(all[i], "state"))) first = all[i];
        if (first && has_stage(first) && nmzp_get_str(first, "batch"))
            (void)nmzci_set_str(batch, nmzp_get_str(first, "batch"));
    }
    if (!(*batch)[0] && !first) { /* else its newest plan, ended: the newest job of the model in one */
        char *cursor = NULL;
        do {
            req r;
            reply rp;
            const nmzp_val *it;
            const char *next;
            nmzci_remote_begin(st, &r, "jobs.list");
            nmzp_mw_kint(&r.w, "limit", nmzci_page_size(st)); /* (client.conf's page_size, 1000: it was fixed) */
            if (cursor) nmzp_mw_kstr(&r.w, "cursor", cursor);
            if (nmzci_remote_call(st, &r, &rp)) {
                free_items(all, count);
                free(cursor);
                *fail = rp;
                return 1;
            }
            it = nmzp_get(rp.v, "items");
            for (i = 0; it && i < it->n && !(*batch)[0]; i++)
                if (is_on(it->items[i], model) && has_stage(it->items[i]) && nmzp_get_str(it->items[i], "batch"))
                    (void)nmzci_set_str(batch, nmzp_get_str(it->items[i], "batch"));
            next = nmzp_get_str(rp.v, "next");
            nmzci_set_cursor(&cursor, next && it && it->n && !(*batch)[0] ? next : "");
            nmzci_reply_free(&rp);
        } while (cursor);
    }
    if ((*batch)[0]) { /* the jobs of its batch that are its stages, in their order */
        free_items(all, count);
        all = NULL;
        count = 0;
        if (nmzci_remote_list(st, "jobs.list", batch_args, *batch, &p, fail)) return 1;
        k = take_items(&p, &all, &count);
        nmzci_pages_free(&p);
        if (k) goto no_memory;
    }
    for (i = 0, k = 0; i < count; i++) { /* (a server before the filter lists them all) */
        const char *b = nmzp_get_str(all[i], "batch");
        int keep = is_on(all[i], model) &&
                   ((*batch)[0] ? has_stage(all[i]) && b && !strcmp(b, *batch) : !ended(nmzp_get_str(all[i], "state")));
        if (keep) all[k++] = all[i];
        else nmzp_val_free(all[i]);
    }
    count = k;
    if ((*batch)[0]) qsort(all, count, sizeof *all, by_stage);
    else qsort(all, count, sizeof *all, oldest_first);
    kept = all;
    if (!(*out = array_of(kept, count))) goto no_memory_freed;
    return 0;
no_memory:
    free_items(all, count);
no_memory_freed:
    memset(fail, 0, sizeof *fail);
    fail->status = -1;
    nmzp_error_say(&fail->e, "out of memory");
    return 1;
}

/* ---------------------------------------------------------- the order of the queue */

/* a job's order; none, or one that is not a number (a NaN that arrived), is 0: a NaN compared is neither less nor more
 * than anything, which leaves the sort's order undefined */
static double order_of(const nmzp_val *j) {
    double x = 0;
    if (!nmzp_get_num(j, "order", &x) || x != x) x = 0;
    return x;
}

static int in_turn(const void *pa, const void *pb) {
    double x = order_of(*(const nmzp_val *const *)pa), y = order_of(*(const nmzp_val *const *)pb);
    return x < y ? -1 : x > y;
}

void nmzci_queue_sort(const nmzp_val **jobs, size_t n) {
    if (n) qsort((void *)jobs, n, sizeof *jobs, in_turn);
}

void nmzc_queue_order(const struct nmzp_val **jobs, size_t n) { nmzci_queue_sort(jobs, n); }

/* ---------------------------------------------------------- asked directly */

/* what went wrong, as a command says it (nmzc_failure_get), and not written */
static int failed(nmzci_state *st, reply *rp) {
    nmzci_capture_begin(1);
    nmzci_server_error(st, rp);
    {
        char *out = NULL, *err = NULL;
        nmzci_capture_end(&out, &err);
        free(out);
        free(err);
    }
    return rp->status ? rp->status : -1;
}

/* Before a request: a connection that is not there greets and signs in anew, so what the link says is of this one. */
static void fresh_link(nmzci_state *st) {
    nmzp_client *c = (nmzp_client *)st->remote.client;
    if (c && !c->connected) { /* (a text that is "" already may be the protocol's one empty text, of every client: left
                                 * alone, as another thread may read it) */
        if (c->server[0]) c->server[0] = '\0';
        if (c->server_version[0]) c->server_version[0] = '\0';
        c->auth_used[0] = '\0';
    }
}

static int no_server(void) {
    static const char m[] = "this session works on this computer, without a server";
    nmzci_failure_clear(CX);
    nmzci_failure_message(CX, m, sizeof m - 1);
    return -1;
}

int nmzc_ask(nmzc_ctx *ctx, const void *request, size_t n, struct nmzp_val **answer) {
    NMZC_ENTER(ctx);
    nmzci_state *st = &ctx->st;
    nmzp_client *c;
    nmzp_buf b;
    reply rp;
    int rc;
    *answer = NULL;
    nmzci_failure_clear(ctx);
    if (!st->remote.active) {
        rc = no_server();
        NMZC_LEAVE();
        return rc;
    }
    memset(&rp, 0, sizeof rp);
    fresh_link(st);
    nmzci_capture_begin(1); /* (what connecting says goes into the failure, not out) */
    c = nmzci_remote_client(st);
    {
        char *out = NULL, *err = NULL;
        nmzci_capture_end(&out, &err);
        free(out);
        free(err);
        if (!c) {
            if (!ctx->failure.failed) nmzci_failure_message(ctx, "out of memory", 13);
            NMZC_LEAVE();
            return -1;
        }
    }
    nmzp_buf_init(&b);
    if (nmzp_buf_add(&b, request, n)) {
        rp.status = -1;
        nmzp_error_say(&rp.e, "out of memory");
    } else {
        rp.status = nmzp_call(c, &b, &rp.v, &rp.e);
    }
    nmzp_buf_free(&b);
    rc = rp.status ? failed(st, &rp) : 0;
    if (!rc) *answer = rp.v;
    else nmzp_val_free(rp.v);
    nmzp_error_clear(&rp.e);
    NMZC_LEAVE();
    return rc;
}

int nmzc_ask_download(nmzc_ctx *ctx, const void *request, size_t n, struct nmzp_val **head,
                      int (*write)(void *user, const void *p, size_t n), void *user) {
    NMZC_ENTER(ctx);
    nmzci_state *st = &ctx->st;
    nmzp_client *c;
    nmzp_buf b;
    reply rp;
    int rc;
    *head = NULL;
    nmzci_failure_clear(ctx);
    if (!st->remote.active) {
        rc = no_server();
        NMZC_LEAVE();
        return rc;
    }
    memset(&rp, 0, sizeof rp);
    fresh_link(st);
    nmzci_capture_begin(1);
    c = nmzci_remote_client(st);
    {
        char *out = NULL, *err = NULL;
        nmzci_capture_end(&out, &err);
        free(out);
        free(err);
        if (!c) {
            if (!ctx->failure.failed) nmzci_failure_message(ctx, "out of memory", 13);
            NMZC_LEAVE();
            return -1;
        }
    }
    nmzp_buf_init(&b);
    if (nmzp_buf_add(&b, request, n)) {
        rp.status = -1;
        nmzp_error_say(&rp.e, "out of memory");
    } else {
        rp.status = nmzp_call_download(c, &b, head, write, user, &rp.e); /* (*head is there for write already) */
    }
    nmzp_buf_free(&b);
    rc = rp.status ? failed(st, &rp) : 0;
    nmzp_error_clear(&rp.e);
    NMZC_LEAVE();
    return rc;
}

int nmzc_has(nmzc_ctx *ctx, const char *capability) {
    NMZC_ENTER(ctx);
    nmzci_state *st = &ctx->st;
    nmzp_client *c = NULL;
    int has = -1;
    nmzci_failure_clear(ctx);
    if (st->remote.active) {
        reply rp;
        int lost = 0;
        memset(&rp, 0, sizeof rp);
        fresh_link(st);
        nmzci_capture_begin(1);
        c = nmzci_remote_client(st);
        if (c && !c->connected && nmzp_client_connect(c, &rp.e)) lost = 1;
        {
            char *out = NULL, *err = NULL;
            nmzci_capture_end(&out, &err); /* (what connecting said: the failure) */
            free(out);
            free(err);
        }
        if (lost) { /* why it cannot be reached, as nmzc_ask says it (nmzc_failure_get) */
            rp.status = -1;
            failed(st, &rp);
            c = NULL;
        } else if (!c && !ctx->failure.failed) {
            nmzci_failure_message(ctx, "out of memory", 13);
        }
        nmzp_error_clear(&rp.e);
        if (c) has = nmzp_client_has(c, capability) ? 1 : 0;
    } else {
        no_server();
    }
    NMZC_LEAVE();
    return has;
}

int nmzc_size_fits(nmzc_ctx *ctx, const char *what, long long v) {
    NMZC_ENTER(ctx);
    nmzci_state *st = &ctx->st;
    int rc = 1;
    nmzci_failure_clear(ctx);
    if (v > NMZP_NARROW_MAX || v < -NMZP_NARROW_MAX - 1) { /* (within 32 bits: every server reads it) */
        if (!st->remote.active) {
            rc = no_server();
        } else {
            req r;
            nmzp_client *c;
            memset(&r, 0, sizeof r); /* (no request: the check alone) */
            fresh_link(st);
            nmzci_capture_begin(1);
            nmzci_req_size(st, &r, what, v);
            {
                char *out = NULL, *err = NULL;
                nmzci_capture_end(&out, &err);
                free(out);
                free(err);
            }
            c = (nmzp_client *)st->remote.client;
            if (r.refused) {
                reply rp;
                nmzci_req_refused(st, &r, &rp);
                failed(st, &rp);
                nmzci_reply_free(&rp);
                rc = 0;
            } else if (!c || !c->connected) {
                rc = -1;
            }
        }
    }
    NMZC_LEAVE();
    return rc;
}

void nmzc_disconnect(nmzc_ctx *ctx) {
    NMZC_ENTER(ctx);
    nmzp_client *c = (nmzp_client *)ctx->st.remote.client;
    if (c) {
        nmzp_client_free(c);
        free(c);
    }
    ctx->st.remote.client = NULL;
    ctx->st.remote.no_login = 0;
    nmzci_wipe_free(&ctx->st.remote.password); /* (the one given next is taken) */
    NMZC_LEAVE();
}

int nmzc_plan(nmzc_ctx *ctx, const char *project, const char *model, const char *batch_in, char **batch,
              struct nmzp_val **jobs) {
    NMZC_ENTER(ctx);
    nmzci_state *st = &ctx->st;
    reply fail;
    char *own = st->remote.project, *given = NULL; /* (the session's project, NULL or its own, put back after) */
    int rc;
    nmzci_failure_clear(ctx);
    *jobs = NULL;
    *batch = NULL;
    if (!st->remote.active) {
        rc = no_server();
        NMZC_LEAVE();
        return rc;
    }
    if (project && *project) {
        if (!(given = nmzci_strdup(project))) {
            nmzci_failure_message(ctx, "out of memory", 13);
            NMZC_LEAVE();
            return -1;
        }
        st->remote.project = given;
    }
    fresh_link(st);
    nmzci_capture_begin(1);
    rc = nmzci_plan_find(st, model, batch_in, batch, jobs, &fail);
    if (given) {
        free(given);
        st->remote.project = own;
    }
    {
        char *out = NULL, *err = NULL;
        nmzci_capture_end(&out, &err);
        free(out);
        free(err);
        if (rc) {
            if (!ctx->failure.failed) rc = failed(st, &fail); /* (else connecting said why) */
            nmzci_reply_free(&fail);
            rc = rc ? rc : -1;
        }
    }
    NMZC_LEAVE();
    return rc;
}
