/* cmd_collect.c — (since 2.0.0's round 6d) retrieval: a text's embedding, collections of texts and their vectors,
 * the nearest of them to a text, and generate/chat with them as their context (RAG):
 *
 *   embed TEXT | --file FILE [--pool mean|last] [--out FILE]
 *   collections create NAME | list [FOLDER] | show NAME [--items [--source FILE]] | add NAME TEXT... |
 *               add NAME --file FILE... [--chunk N] [--overlap N] [--detach] | remove NAME ID... |
 *               remove NAME --source FILE | delete NAME... [--dry-run] [--yes]
 *   search NAME "TEXT" [--k N] [--exact]
 *   generate "QUESTION" --context NAME [--k N] ...      chat --context NAME [--k N] ...
 *
 * On a server (capability collections) a collection lives in the current project and the server does the work
 * (models.embed, collections.*): a file added goes up as datasets do (its SHA-256 remembered, resumable) and the
 * server's collect job cuts it into chunks, embeds and adds them, followed as train follows its job (--detach: it
 * returns with the job). Here a collection is a file NAME.nmzc (the library's store, with its HNSW index NAME.nmzc.hnsw
 * once it is large enough), made by the session's model (-m FILE, `load FILE`): the collection records that model's
 * file and fingerprint, so search and add work without -m (the model is read from its file), and another model is
 * refused in a sentence. Local defaults: client.conf's collections.* (the server's settings of the same names).
 *
 * The context's layout (generate, chat): the model's settings context-layout (default "{context}{question}") and
 * context-item (default "{text}\n\n", each item best first with {n} its number, {text}, {source}, {line}, {id},
 * {score}); the items that do not fit the model's window with the question and the answer's room (the length to
 * generate, at most a third of the window, as chat leaves it) are dropped from the farthest, and that is said. */
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "ctx.h"
#include "remote.h"
#include "remote_internal.h"

#define CAP "collections"

static const char *str_or(const nmzp_val *m, const char *k, const char *def) {
    const char *s = nmzp_get_str(m, k);
    return s ? s : def;
}

static long long int_or(const nmzp_val *m, const char *k, long long def) {
    long long v;
    return nmzp_get_int(m, k, &v) ? v : def;
}

static int oom(void) { return nmzci_fail("out of memory%s", ""); }

static const char *fmt_bytes(long long b, char *out, size_t n) {
    if (b < 1024) snprintf(out, n, "%lld B", b);
    else if (b < 1048576) snprintf(out, n, "%.1f KiB", (double)b / 1024.0);
    else if (b < 1073741824LL) snprintf(out, n, "%.1f MiB", (double)b / 1048576.0);
    else snprintf(out, n, "%.2f GiB", (double)b / 1073741824.0);
    return out;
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

/* option OPT's value out of argv (from `from` on): NULL when not there; *bad when it has no value (said) */
static const char *take_value(int *argc, char **argv, int from, const char *opt, int *bad) {
    int i, k;
    for (i = from; i < *argc; i++) {
        const char *v;
        if (strcmp(argv[i], opt)) continue;
        if (i + 1 >= *argc) {
            *bad = 1;
            nmzci_fail("option %s needs a value", opt);
            return NULL;
        }
        v = argv[i + 1];
        for (k = i; k + 2 < *argc; k++) argv[k] = argv[k + 2];
        *argc -= 2;
        return v;
    }
    return NULL;
}

static int take_flag(int *argc, char **argv, int from, const char *flag) {
    int i, k, found = 0;
    for (i = from; i < *argc;) {
        if (strcmp(argv[i], flag)) {
            i++;
            continue;
        }
        for (k = i; k + 1 < *argc; k++) argv[k] = argv[k + 1];
        (*argc)--;
        found = 1;
    }
    return found;
}

int nmzci_is_whole_number(const char *s) {
    if (!s || !*s) return 0;
    for (; *s; s++)
        if (*s < '0' || *s > '9') return 0;
    return 1;
}

static int bad_number_name(const char *name) {
    return nmzci_fail_hint("'%s' is a plain number, which generate --context N reads as a smaller window: a collection "
                           "needs another name", name, "add a letter: docs1, notes-2024");
}

/* a whole number option (lo up) */
static int number_opt(const char *opt, const char *v, int64_t lo, int64_t *out) {
    if (nmzci_parse_int(v, lo, INT64_MAX, out)) return 0;
    {
        char *m = nmzci_aprintf("%s needs a whole number, %lld or more, not '%%s'", opt, (long long)lo);
        int rc = nmzci_fail(m ? m : "a whole number is needed, not '%s'", v);
        free(m);
        return rc;
    }
}

/* ------------------------------------------------------------ hits (a search's, here or on a server) */

void nmzci_hits_free(nmzci_hits *h) {
    int64_t i;
    if (!h) return;
    for (i = 0; i < h->n; i++) {
        free(h->h[i].text);
        free(h->h[i].source);
    }
    free(h->h);
    free(h->method);
    memset(h, 0, sizeof *h);
    h->model_version = -1;
}

static void hits_json(const nmzci_hits *h, const char *key, int64_t n) {
    int64_t i;
    nmzci_json_begin_arr(key);
    for (i = 0; i < n && i < h->n; i++) {
        const nmzci_hit *x = &h->h[i];
        nmzci_json_begin_obj(NULL);
        nmzci_json_int("id", x->id);
        nmzci_json_float("score", (float)x->score);
        nmzci_json_str("source", NMZCI_S(x->source));
        nmzci_json_int("start", x->start);
        nmzci_json_int("end", x->end);
        nmzci_json_int("line", x->line);
        nmzci_json_strn("text", x->text ? x->text : "", x->text ? x->n_text : 0);
        nmzci_json_end_obj();
    }
    nmzci_json_end_arr();
}

/* where an item came from, for people: "notes.txt:40", "(a text)" */
static char *where_of(const nmzci_hit *x) {
    if (!x->source || !x->source[0]) return nmzci_strdup("(a text)");
    return x->line > 0 ? nmzci_aprintf("%s:%" PRId64, x->source, x->line) : nmzci_strdup(x->source);
}

/* a text on one line, at most max bytes of it (whole characters), newlines as ⏎ */
static void put_snippet(const char *t, size_t n, size_t max) {
    size_t i, shown = 0;
    for (i = 0; i < n && shown < max; i++) {
        unsigned char c = (unsigned char)t[i];
        if (c == '\n') nmzci_fputs_out(nmzci_sym("\xe2\x8f\x8e", " "));
        else if (c == '\r' || c == '\t') nmzci_putchar(' ');
        else if (c < 0x20) nmzci_putchar('?');
        else nmzci_putchar(c);
        if ((c & 0xC0) != 0x80) shown++;
    }
    while (i < n && ((unsigned char)t[i] & 0xC0) == 0x80) nmzci_putchar((unsigned char)t[i++]); /* (the character whole) */
    if (i < n) nmzci_fputs_out(nmzci_sym("\xe2\x80\xa6", "..."));
}

/* ------------------------------------------------------------ on a server */

/* the server keeps collections (capability collections), else a sentence that it is older: 1 */
int nmzci_need_collections(nmzci_state *st, const char *what) {
    nmzp_client *c;
    if (nmzci_fetch_caps(st)) return 1;
    c = nmzci_remote_client(st);
    if (c && c->connected && !nmzp_client_has(c, CAP)) {
        nmzci_eprintf("error: %s runs %s, which is older than collections: %s needs a newer server\nhint: update the "
                      "server, or keep the collection here (--profile local: a file NAME.nmzc)\n",
                      nmzci_remote_where(st), nmzci_server_build(st), what);
        return 1;
    }
    return 0;
}

static int r_need(nmzci_state *st, const char *what) { return nmzci_need_collections(st, what); }

static int r_fail(nmzci_state *st, reply *rp) {
    int rc = nmzci_server_error(st, rp); /* (the server's words, as it wrote them) */
    nmzci_reply_free(rp);
    return rc;
}

/* (round 6d) the current model (-m NAME) is another than the collection's: refused, as here (the server embeds with the
 * collection's own model, so without the check `-m OTHER` would be silently not used). No current model: 0 at once */
static int r_own_model(nmzci_state *st, const char *name) {
    req r;
    reply rp;
    const nmzp_val *c;
    const char *m;
    int rc = 0;
    if (!st->remote.model || !st->remote.model[0]) return 0;
    begin(&r, "collections.describe");
    nmzp_mw_kstr(&r.w, "name", name);
    if (nmzci_remote_call(st, &r, &rp)) return r_fail(st, &rp);
    c = nmzp_get(rp.v, "collection") ? nmzp_get(rp.v, "collection") : rp.v;
    m = str_or(c, "model", "");
    if (m[0] && strcmp(m, st->remote.model)) {
        char *msg = nmzci_aprintf("collection '%s': its vectors were made by the model '%s', not by '%s' (the current "
                                  "model)", name, m, st->remote.model);
        rc = msg ? nmzci_fail_hint("%s", msg, "leave -m out (the collection's own model is used), or make a collection of "
                                              "the current model")
                 : oom();
        free(msg);
    }
    nmzci_reply_free(&rp);
    return rc;
}

/* a collection object, as `show` prints it */
static void r_show_coll(nmzci_state *st, const nmzp_val *c) {
    char a[32], b[32], t1[32], t2[32];
    long long mv = int_or(c, "model_version", 0), mo = int_or(c, "model_version_oldest", mv);
    long long items = int_or(c, "items", 0), removed = int_or(c, "removed", 0), dim = int_or(c, "dim", 0);
    const nmzp_val *now = nmzp_get(c, "model_now");
    long long mnow = int_or(c, "model_now", 0);
    nmzci_printf("Collection %s in %s on %s\n", str_or(c, "name", "?"), str_or(c, "project", nmzci_remote_project(st)),
                 nmzci_remote_where(st));
    nmzci_printf("  model      %s", str_or(c, "model", "?"));
    if (mv > 0) {
        if (mo > 0 && mo != mv) nmzci_printf(", versions %lld to %lld made its vectors", mo, mv);
        else nmzci_printf(", version %lld made its vectors", mv);
    }
    if (!now || now->type == NMZP_NIL) nmzci_printf(" (the model is gone: search and add need it)");
    else if (mnow > mv && mv > 0)
        nmzci_printf(" (the model is at version %lld now, with vectors of the same size: search and add work; the "
                     "older items keep their vectors until added again)", mnow);
    nmzci_printf("\n  vectors    %lld values each, length 1 (cosine similarity)\n", dim);
    nmzci_printf("  items      %lld", items);
    if (removed > 0) nmzci_printf(" (%lld removed, their space given back when the file is compacted)", removed);
    nmzci_printf(", from %lld file%s\n", int_or(c, "sources", 0), int_or(c, "sources", 0) == 1 ? "" : "s");
    nmzci_printf("  size       %s", fmt_bytes(int_or(c, "size", 0), a, sizeof a));
    {
        int indexed = 0;
        nmzp_get_bool(c, "indexed", &indexed);
        if (indexed) nmzci_printf(" (its HNSW index %s of it)\n", fmt_bytes(int_or(c, "index_size", 0), b, sizeof b));
        else nmzci_printf(" (searched exactly: no index at this size)\n");
    }
    fmt_time(int_or(c, "created", 0), t1, sizeof t1);
    fmt_time(int_or(c, "changed", 0), t2, sizeof t2);
    nmzci_printf("  owner      %s, created %s, changed %s\n", str_or(c, "owner", "?"), t1, t2);
    if (nmzp_get_str(c, "writing")) nmzci_printf("  being written by job %s\n", nmzp_get_str(c, "writing"));
}

static int r_create(nmzci_state *st, const char *name) {
    req r;
    reply rp;
    if (r_need(st, "collections create")) return 1;
    if (!st->remote.model || !st->remote.model[0])
        return nmzci_fail_hint("collections create needs the model that makes the vectors%s", "",
                               "-m MODEL (a text model of the server's), or `load MODEL` in the shell");
    begin(&r, "collections.create");
    nmzp_mw_kstr(&r.w, "name", name);
    nmzp_mw_kstr(&r.w, "model", st->remote.model);
    if (nmzci_remote_call(st, &r, &rp)) return r_fail(st, &rp);
    {
        const nmzp_val *c = nmzp_get(rp.v, "collection");
        nmzci_printf("Collection %s in %s on %s: made by model %s (%lld values a vector); `collections add %s ...` "
                     "adds texts\n", name, nmzci_remote_project(st), nmzci_remote_where(st), str_or(c, "model", st->remote.model),
                     int_or(c, "dim", 0), name);
        nmzci_remote_json_val("collection", c);
    }
    nmzci_reply_free(&rp);
    return 0;
}

static int r_list(nmzci_state *st) {
    nmzci_pages all;
    reply fail;
    size_t i;
    if (r_need(st, "collections list")) return 1;
    if (nmzci_remote_list(st, "collections.list", NULL, NULL, &all, &fail)) return r_fail(st, &fail);
    nmzci_printf("Collections in %s on %s (%zu):\n", nmzci_remote_project(st), nmzci_remote_where(st), all.count);
    if (all.count)
        nmzci_printf("  %-28s %-24s %10s %10s %-8s %-14s %s\n", "name", "model", "items", "size", "search", "owner", "changed");
    nmzci_json_begin_arr("collections");
    for (i = 0; i < all.count; i++) {
        const nmzp_val *c = all.items[i];
        char sz[32], when[32], model[64];
        int indexed = 0;
        nmzp_get_bool(c, "indexed", &indexed);
        snprintf(model, sizeof model, "%s@%lld", str_or(c, "model", "?"), int_or(c, "model_version", 0));
        fmt_time(int_or(c, "changed", 0), when, sizeof when);
        nmzci_printf("  %-28s %-24s %10lld %10s %-8s %-14s %s\n", str_or(c, "name", "?"), model, int_or(c, "items", 0),
                     fmt_bytes(int_or(c, "size", 0), sz, sizeof sz), indexed ? "hnsw" : "exact", str_or(c, "owner", "?"),
                     when);
        nmzci_remote_json_val(NULL, c);
    }
    nmzci_json_end_arr();
    nmzci_pages_free(&all);
    return 0;
}

/* collections.items / collections.sources: the arguments of each page */
typedef struct items_args {
    const char *name, *source;
} items_args;

static void items_args_put(nmzp_mw *w, void *user) {
    const items_args *a = (const items_args *)user;
    nmzp_mw_kstr(w, "name", a->name);
    if (a->source) nmzp_mw_kstr(w, "source", a->source);
}

static int r_show(nmzci_state *st, const char *name, int items, const char *source) {
    req r;
    reply rp;
    if (r_need(st, "collections show")) return 1;
    begin(&r, "collections.describe");
    nmzp_mw_kstr(&r.w, "name", name);
    if (nmzci_remote_call(st, &r, &rp)) return r_fail(st, &rp);
    r_show_coll(st, rp.v);
    nmzci_remote_json_val("collection", rp.v);
    nmzci_reply_free(&rp);
    { /* the files its items came from */
        nmzci_pages all;
        reply fail;
        items_args a;
        size_t i;
        a.name = name;
        a.source = NULL;
        if (nmzci_remote_list(st, "collections.sources", items_args_put, &a, &all, &fail)) return r_fail(st, &fail);
        if (all.count) nmzci_printf("  files:\n");
        nmzci_json_begin_arr("sources");
        for (i = 0; i < all.count; i++) {
            const nmzp_val *x = all.items[i];
            const char *src = str_or(x, "source", "");
            nmzci_printf("    %-50s %lld item%s\n", src[0] ? src : "(single texts)", int_or(x, "items", 0),
                         int_or(x, "items", 0) == 1 ? "" : "s");
            nmzci_remote_json_val(NULL, x);
        }
        nmzci_json_end_arr();
        nmzci_pages_free(&all);
    }
    if (items) { /* --items: every item (of --source FILE), by id */
        nmzci_pages all;
        reply fail;
        items_args a;
        size_t i;
        a.name = name;
        a.source = source;
        if (nmzci_remote_list(st, "collections.items", items_args_put, &a, &all, &fail)) return r_fail(st, &fail);
        nmzci_printf("  items%s%s (%zu):\n", source ? " of " : "", source ? source : "", all.count);
        nmzci_json_begin_arr("items");
        for (i = 0; i < all.count; i++) {
            const nmzp_val *x = all.items[i], *tx = nmzp_get(x, "text");
            nmzci_hit h;
            char *w;
            memset(&h, 0, sizeof h);
            h.source = (char *)str_or(x, "source", "");
            h.line = int_or(x, "line", 0);
            w = where_of(&h);
            nmzci_printf("    #%-8lld %-28s ", int_or(x, "id", 0), w ? w : "?");
            free(w);
            if (tx && tx->s) put_snippet(tx->s, tx->len, 60);
            nmzci_printf("\n");
            nmzci_remote_json_val(NULL, x);
        }
        nmzci_json_end_arr();
        nmzci_pages_free(&all);
    }
    return 0;
}

static int r_add_texts(nmzci_state *st, const char *name, int n, char **texts) {
    req r;
    reply rp;
    int i;
    const nmzp_val *ids;
    if (r_need(st, "collections add") || r_own_model(st, name)) return 1;
    begin(&r, "collections.add");
    nmzp_mw_kstr(&r.w, "name", name);
    nmzp_mw_key(&r.w, "texts");
    nmzp_mw_arr(&r.w);
    for (i = 0; i < n; i++) {
        size_t len = 0;
        char *t = nmzc_text_unescape(texts[i], &len); /* (as generate reads a typed text) */
        if (!t) {
            nmzp_buf_free(&r.b);
            return oom();
        }
        nmzp_mw_strn(&r.w, t, len);
        nmzc_free(t);
    }
    nmzp_mw_end_arr(&r.w);
    nmzci_device_arg(st, &r.w);
    if (nmzci_remote_call(st, &r, &rp)) return r_fail(st, &rp);
    ids = nmzp_get(rp.v, "ids");
    nmzci_printf("Added %d text%s to collection %s on %s", n, n == 1 ? "" : "s", name, nmzci_remote_where(st));
    if (ids && ids->n) {
        nmzci_printf(": id%s", ids->n == 1 ? "" : "s");
        for (i = 0; i < (int)ids->n; i++) {
            long long v = 0;
            nmzp_int(ids->items[i], &v);
            nmzci_printf("%s %lld", i ? "," : "", v);
        }
    }
    nmzci_printf("\n");
    nmzci_json_str("collection", name);
    nmzci_remote_json_val("ids", ids);
    nmzci_json_int("added", ids ? (long long)ids->n : 0);
    nmzci_reply_free(&rp);
    return 0;
}

/* a file's bytes from an offset, no more than left, counted as they are sent */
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

/* the ranges of ids a collect job made ([[first, last], ...]): the first, the last and their count */
static void id_ranges(const nmzp_val *rg, long long *first, long long *last) {
    size_t i;
    *first = *last = -1;
    for (i = 0; rg && rg->type == NMZP_ARRAY && i < rg->n; i++) {
        const nmzp_val *x = rg->items[i];
        long long a = -1, b = -1;
        if (!x || x->type != NMZP_ARRAY || x->n < 2) continue;
        nmzp_int(x->items[0], &a);
        nmzp_int(x->items[1], &b);
        if (*first < 0 || a < *first) *first = a;
        if (b > *last) *last = b;
    }
}

/* one file to a server's collection: its SHA-256 (client.hashes), then what the server lacks of it (resumable, as
 * datasets upload), then the collect job, followed; *added: its items. 0, 1 (said), 130 (stopped: the job goes on) */
static int r_add_file(nmzci_state *st, const char *name, const char *file, const int64_t *chunk, const int64_t *overlap,
                      long long *added, long long *up, long long *wire) {
    static const int wait_s[] = {2, 5, 10};
    char hex[65], *jid = NULL;
    long long len = 0, mtime = 0;
    int attempt, rc;
    req r;
    reply rp;
    nmzp_val *res = NULL;
    long long sent_from = 0; /* where the last attempt began (what the server held) */
    *added = *up = *wire = 0;
    if (nmzci_file_stamp(file, &len, &mtime) != 0 || nmzci_remote_file_sha256(file, hex) != 0)
        return nmzci_fail_file(NULL, file);
    memset(&rp, 0, sizeof rp);
    for (attempt = 0;; attempt++) {
        long long offset = 0;
        piece_rd in;
        nmzp_client *c;
        const char *what, *stopped_file;
        begin(&r, "collections.upload_offset");
        nmzp_mw_kstr(&r.w, "name", name);
        nmzp_mw_kstr(&r.w, "file", file);
        nmzp_mw_kint(&r.w, "size", len);
        nmzp_mw_kstr(&r.w, "sha256", hex);
        if (nmzci_remote_call(st, &r, &rp) == 0) nmzp_get_int(rp.v, "offset", &offset);
        else if (rp.status == 1) return r_fail(st, &rp); /* (the server's refusal: no such collection, a role) */
        nmzci_reply_free(&rp);
        if (offset < 0 || offset > len) offset = 0;
        sent_from = offset;
        if (offset > 0)
            nmzci_printf("(resuming the upload of %s at %.1f of %.1f MiB: the server kept what it received)\n", file,
                         offset / 1048576.0, (double)len / 1048576.0);
        in.left = len - offset;
        if (!(in.f = nmzci_fopen(file, "rb")) || nmzci_fseek64(in.f, offset) != 0) {
            if (in.f) fclose(in.f);
            return nmzci_fail_file(NULL, file);
        }
        begin(&r, "collections.upload");
        nmzp_mw_kstr(&r.w, "name", name);
        nmzp_mw_kstr(&r.w, "file", file);
        nmzp_mw_kstr(&r.w, "sha256", hex);
        nmzp_mw_kbool(&r.w, "resume", 1);
        nmzp_mw_kint(&r.w, "offset", offset);
        if (chunk) nmzp_mw_kint(&r.w, "chunk", *chunk);
        if (overlap) nmzp_mw_kint(&r.w, "overlap", *overlap);
        nmzci_device_arg(st, &r.w);
        nmzp_mw_kint(&r.w, "size", len);
        nmzp_mw_end_map(&r.w);
        memset(&rp, 0, sizeof rp);
        c = nmzci_remote_client(st);
        nmzci_transfer_begin(NMZC_TRANSFER_SENDING, file, len, offset);
        rp.status = c ? nmzp_call_upload(c, &r.b, (uint64_t)(len - offset), piece_read, &in, &rp.v, &rp.e) : -1;
        nmzci_transfer_end();
        fclose(in.f);
        nmzp_buf_free(&r.b);
        if (rp.status >= 0 || attempt >= CX->transfer_retries || nmzci_transfer_stopped(&what, &stopped_file)) break;
        nmzci_eprintf("(the connection to %s was lost during the upload of %s: %s; trying again in %d s, from what the "
                      "server received)\n", nmzci_remote_where(st), file, nmzp_error_message(&rp.e),
                      attempt < 3 ? wait_s[attempt] : 10);
        if (nmzci_wait_ms((attempt < 3 ? wait_s[attempt] : 10) * 1000)) break;
        nmzci_reply_free(&rp);
    }
    if (rp.status != 0) {
        if (rp.status < 0) nmzci_eprintf("  (the server keeps what it received: the same command resumes the upload)\n");
        return r_fail(st, &rp);
    }
    nmzci_json_int("upload_bytes", len); /* (the file's object; the step has the sum, as train's) */
    nmzci_json_int("upload_wire_bytes", len - sent_from);
    *up = len;
    *wire = len - sent_from;
    {
        const nmzp_val *job = nmzp_get(rp.v, "job");
        if (!(jid = nmzci_strdup(str_or(job, "id", "")))) {
            nmzci_reply_free(&rp);
            return oom();
        }
        nmzci_job_state(jid, str_or(job, "state", "queued"), nmzp_get_str(job, "waiting"));
    }
    nmzci_reply_free(&rp);
    if (!jid[0]) {
        free(jid);
        return nmzci_fail("the server queued no job for the file%s", "");
    }
    nmzci_json_str("job", jid);
    rc = nmzci_remote_job_run(st, jid, "collect", &res);
    if (!rc && !st->remote.detach) {
        long long first, last, chunks = int_or(res, "chunks", 0);
        *added = int_or(res, "added", 0);
        id_ranges(nmzp_get(res, "ids"), &first, &last);
        nmzci_printf("Added %s to collection %s on %s: %lld item%s", file, name, nmzci_remote_where(st), *added,
                     *added == 1 ? "" : "s");
        if (first >= 0) nmzci_printf(" (ids %lld to %lld)", first, last);
        if (chunks && chunks != *added) nmzci_printf(" of %lld chunks", chunks);
        nmzci_printf("%s\n", nmzci_remote_on(st, nmzp_get_str(res, "device")));
        nmzci_json_int("items", *added);
        if (first >= 0) {
            nmzci_json_int("first_id", first);
            nmzci_json_int("last_id", last);
        }
        nmzci_remote_json_val("ids", nmzp_get(res, "ids"));
    }
    nmzp_val_free(res);
    free(jid);
    return rc;
}

static int r_remove(nmzci_state *st, const char *name, const char *source, int n, char **ids) {
    req r;
    reply rp;
    int i;
    long long removed;
    if (r_need(st, "collections remove")) return 1;
    begin(&r, "collections.remove");
    nmzp_mw_kstr(&r.w, "name", name);
    if (source) {
        nmzp_mw_kstr(&r.w, "source", source);
    } else {
        nmzp_mw_key(&r.w, "ids");
        nmzp_mw_arr(&r.w);
        for (i = 0; i < n; i++) nmzp_mw_int(&r.w, atoll(ids[i]));
        nmzp_mw_end_arr(&r.w);
    }
    if (nmzci_remote_call(st, &r, &rp)) return r_fail(st, &rp);
    removed = int_or(rp.v, "removed", 0);
    nmzci_printf("Removed %lld item%s from collection %s on %s", removed, removed == 1 ? "" : "s", name,
                 nmzci_remote_where(st));
    if (source) nmzci_printf(" (those of %s)", source);
    nmzci_printf("\n");
    {
        const nmzp_val *ms = nmzp_get(rp.v, "missing");
        if (ms && ms->type == NMZP_ARRAY && ms->n) {
            size_t k;
            nmzci_printf("  not in it:");
            for (k = 0; k < ms->n; k++) {
                long long v = 0;
                nmzp_int(ms->items[k], &v);
                nmzci_printf("%s %lld", k ? "," : "", v);
            }
            nmzci_printf("\n");
        }
        nmzci_json_str("collection", name);
        nmzci_json_int("removed", removed);
        if (ms) nmzci_remote_json_val("missing", ms);
    }
    nmzci_reply_free(&rp);
    return 0;
}

static int r_search(nmzci_state *st, const char *name, const char *text, size_t n, int64_t k, int exact, int other_ok,
                    nmzci_hits *out) {
    req r;
    reply rp;
    const nmzp_val *hs;
    size_t i;
    if (r_need(st, "search") || (!other_ok && r_own_model(st, name))) return 1;
    begin(&r, "collections.search");
    nmzp_mw_kstr(&r.w, "name", name);
    nmzp_mw_key(&r.w, "text");
    nmzp_mw_strn(&r.w, text, n);
    if (k > 0) nmzp_mw_kint(&r.w, "k", k);
    if (exact) nmzp_mw_kbool(&r.w, "exact", 1);
    nmzci_device_arg(st, &r.w);
    if (nmzci_remote_call(st, &r, &rp)) return r_fail(st, &rp);
    hs = nmzp_get(rp.v, "hits");
    out->method = nmzci_strdup(str_or(rp.v, "method", "exact"));
    out->model_version = int_or(rp.v, "model_version", -1);
    if (!nmzp_get_num(rp.v, "search_ms", &out->search_ms)) out->search_ms = -1;
    out->k = int_or(rp.v, "k", k);
    if (hs && hs->type == NMZP_ARRAY && hs->n && !(out->h = calloc(hs->n, sizeof *out->h))) {
        nmzci_reply_free(&rp);
        return oom();
    }
    for (i = 0; hs && hs->type == NMZP_ARRAY && i < hs->n; i++) {
        const nmzp_val *x = hs->items[i], *tx = nmzp_get(x, "text");
        nmzci_hit *h = &out->h[i];
        double sc = 0;
        h->id = int_or(x, "id", 0);
        nmzp_get_num(x, "score", &sc);
        h->score = sc;
        h->start = int_or(x, "start", 0);
        h->end = int_or(x, "end", 0);
        h->line = int_or(x, "line", 0);
        h->source = nmzci_strdup(str_or(x, "source", ""));
        h->n_text = tx && tx->s ? tx->len : 0;
        h->text = nmzci_strndup(tx && tx->s ? tx->s : "", h->n_text);
        out->n = (int64_t)i + 1;
        if (!h->source || !h->text) {
            nmzci_reply_free(&rp);
            return oom();
        }
    }
    nmzci_reply_free(&rp);
    return out->method ? 0 : oom();
}

static int r_embed(nmzci_state *st, const char *text, size_t n, const char *pool, float **vec, int64_t *dim,
                   int64_t *tokens, char **model, int64_t *version) {
    req r;
    reply rp;
    const void *b;
    size_t len = 0;
    if (!nmzci_need_model(st) || r_need(st, "embed")) return 1;
    begin(&r, "models.embed");
    nmzci_keep_alive_arg(st, &r.w);
    nmzp_mw_kstr(&r.w, "name", NMZCI_S(st->remote.model));
    nmzp_mw_key(&r.w, "text");
    nmzp_mw_strn(&r.w, text, n);
    nmzp_mw_kstr(&r.w, "pool", pool);
    nmzci_device_arg(st, &r.w);
    if (nmzci_remote_call(st, &r, &rp)) return r_fail(st, &rp);
    *dim = int_or(rp.v, "dim", 0);
    *tokens = int_or(rp.v, "tokens", 0);
    *version = int_or(rp.v, "version", 0);
    b = nmzp_bin(nmzp_get(rp.v, "vector"), &len);
    if (!b || *dim <= 0 || len != (size_t)*dim * 4) {
        nmzci_reply_free(&rp);
        return nmzci_fail("the server's answer has no vector%s", "");
    }
    if (!(*vec = malloc(len)) || !(*model = nmzci_strdup(str_or(rp.v, "model", NMZCI_S(st->remote.model))))) {
        free(*vec);
        *vec = NULL;
        nmzci_reply_free(&rp);
        return oom();
    }
    nmzp_f32_read(b, (size_t)*dim, *vec);
    nmzci_reply_free(&rp);
    return 0;
}

/* ------------------------------------------------------------ here: collection files (the library's store) */

#ifdef NMZ_HAVE_COLLECTIONS

static int ends_with(const char *s, const char *suffix) {
    size_t a = strlen(s), b = strlen(suffix);
    return a >= b && !strcmp(s + a - b, suffix);
}

/* NAME's file: NAME.nmzc, or NAME itself when it ends so (malloc'd) */
static char *coll_path(const char *name) {
    return ends_with(name, ".nmzc") ? nmzci_strdup(name) : nmzci_aprintf("%s.nmzc", name);
}

static const char *base_name(const char *p) {
    const char *b = p;
    for (; *p; p++)
        if (*p == '/' || *p == '\\') b = p + 1;
    return b;
}

static nmz_coll_params params(void) {
    nmz_coll_params p = nmz_coll_params_defaults();
    p.hnsw_min_items = nmzci_coll_setting(NMZCI_CONF_COLL_HNSW_MIN);
    p.hnsw_m = nmzci_coll_setting(NMZCI_CONF_COLL_HNSW_M);
    p.hnsw_ef_construction = nmzci_coll_setting(NMZCI_CONF_COLL_HNSW_EFC);
    p.hnsw_ef_search = nmzci_coll_setting(NMZCI_CONF_COLL_HNSW_EFS);
    p.hnsw_rebuild_removed = (int)nmzci_coll_setting(NMZCI_CONF_COLL_HNSW_REBUILD);
    p.compact_removed = (int)nmzci_coll_setting(NMZCI_CONF_COLL_COMPACT);
    return p;
}

/* a model as a collection records it: its file (absolute), its fingerprint and D */
typedef struct lmodel {
    nmz_coll_model m;
    char fp[40];
    char *name;
} lmodel;

static int lmodel_of(const nmz_net *net, const char *path, lmodel *out) {
    memset(out, 0, sizeof *out);
    out->m.dim = nmz_net_embed_dim(net);
    if (out->m.dim <= 0)
        return nmzci_fail("this model makes no embedding (a text model makes one: the last hidden state of each of its "
                          "tokens)%s", "");
    if (nmz_net_embed_fingerprint(net, out->fp, sizeof out->fp) != NMZ_OK) return nmzci_lib_fail("the model's fingerprint");
    if (!(out->name = path ? nmzci_abspath(path) : nmzci_strdup(""))) return oom();
    out->m.name = out->name;
    out->m.fingerprint = out->fp;
    out->m.version = 0;
    return 0;
}

static void lmodel_free(lmodel *m) {
    free(m->name);
    m->name = NULL;
}

/* NAME (or a path, PATH.nmzc) has no collection file: said so as reads right for each */
static int no_coll(const char *name, const char *path) {
    int is_path = strchr(name, '/') || strchr(name, '\\');
    char *m = is_path ? nmzci_aprintf("there is no collection at %s (no such file)", path)
                      : nmzci_aprintf("there is no collection named '%s' in this folder (no file %s)", name, path);
    int rc = m ? nmzci_fail_hint("%s", m, "collections create NAME makes one (with -m MODEL); collections list shows "
                                          "a folder's")
               : oom();
    free(m);
    return rc;
}

static int coll_open(const char *name, int writable, nmz_coll **c, char **path) {
    nmz_coll_params p = params();
    *c = NULL;
    if (!(*path = coll_path(name))) return oom();
    if (!nmzci_file_exists(*path)) {
        int rc = no_coll(name, *path);
        free(*path);
        *path = NULL;
        return rc;
    }
    if (nmz_coll_open(*path, &p, writable, c) != NMZ_OK) {
        int rc = nmzci_fail("%s", nmz_last_error());
        free(*path);
        *path = NULL;
        *c = NULL;
        return rc;
    }
    return 0;
}

/* the model that makes c's vectors: the session's when it is that model (else refused in the library's sentence,
 * unless other_ok: generate's model may be another, and then the recorded one is read), else the model file the
 * collection records (beside the collection when it has moved). *net: the one to use; *owned: to free */
static int coll_model(nmzci_state *st, nmz_coll *c, const char *cpath, int other_ok, nmz_net **net, nmz_net **owned,
                      lmodel *lm) {
    nmz_coll_model rec;
    *net = *owned = NULL;
    memset(lm, 0, sizeof *lm);
    if (nmz_coll_model_of(c, &rec) != NMZ_OK) return nmzci_lib_fail(cpath);
    if (st->net && !nmz_net_is_structure_only(st->net)) {
        if (lmodel_of(st->net, st->path, lm)) {
            if (!other_ok) return 1;
        } else if (nmz_coll_check_model(c, &lm->m) == NMZ_OK) {
            *net = st->net;
            return 0;
        } else if (!other_ok) {
            lmodel_free(lm);
            return nmzci_fail("%s", nmz_last_error());
        }
        lmodel_free(lm);
    }
    { /* the recorded file: where it was, else beside the collection */
        const char *want = rec.name ? rec.name : "";
        char *beside = NULL;
        nmz_net *n = NULL;
        if (!want[0]) return nmzci_fail_hint("collection %s does not name its model's file", cpath, "-m MODEL");
        if (!nmzci_file_exists(want)) {
            size_t dl = (size_t)(base_name(cpath) - cpath);
            beside = nmzci_aprintf("%.*s%s", (int)dl, cpath, base_name(want));
            if (!beside) return oom();
            if (!nmzci_file_exists(beside)) {
                free(beside);
                return nmzci_fail_hint("the model that made collection %s is not there: %s", cpath, want);
            }
        }
        { /* the one read last time, when its file has not changed (chat's turns, a shell's searches) */
            const char *file = beside ? beside : want;
            long long size = 0, mtime = 0;
            nmzci_file_stamp(file, &size, &mtime);
            if (st->coll_net && st->coll_net_path && !strcmp(st->coll_net_path, file) && st->coll_net_mtime == mtime &&
                st->coll_net_size == size) {
                n = st->coll_net;
            } else {
                nmz_net_free(st->coll_net);
                st->coll_net = NULL;
                free(st->coll_net_path);
                st->coll_net_path = NULL;
                if (nmz_net_load(&n, file) != NMZ_OK) {
                    free(beside);
                    return nmzci_lib_fail(want);
                }
                st->coll_net = n;
                st->coll_net_path = nmzci_strdup(file);
                st->coll_net_mtime = mtime;
                st->coll_net_size = size;
            }
        }
        if (lmodel_of(n, beside ? beside : want, lm) || nmz_coll_check_model(c, &lm->m) != NMZ_OK) {
            int rc = lm->name ? nmzci_fail("%s", nmz_last_error()) : 1;
            lmodel_free(lm);
            free(beside);
            return rc;
        }
        if (beside) { /* the record is checked with the name it has (the file moved with its collection) */
            free(lm->name);
            lm->name = nmzci_strdup(want);
            lm->m.name = lm->name ? lm->name : "";
        }
        free(beside);
        *net = n; /* (kept in st: not the caller's to free) */
    }
    return 0;
}

static void l_json_coll(const char *key, const char *path, nmz_coll *c) {
    nmz_coll_info in;
    nmz_coll_model m;
    memset(&in, 0, sizeof in);
    memset(&m, 0, sizeof m);
    nmz_coll_info_get(c, &in);
    nmz_coll_model_of(c, &m);
    nmzci_json_begin_obj(key);
    {
        const char *b = base_name(path);
        size_t n = strlen(b) - (ends_with(b, ".nmzc") ? 5 : 0);
        nmzci_json_strn("name", b, n);
    }
    nmzci_json_file(path);
    nmzci_json_str("model", NMZCI_S(m.name));
    nmzci_json_str("fingerprint", NMZCI_S(m.fingerprint));
    nmzci_json_int("dim", in.dim);
    nmzci_json_int("items", in.items);
    nmzci_json_int("removed", in.removed);
    nmzci_json_int("size", in.bytes + in.index_bytes);
    nmzci_json_bool("indexed", in.indexed);
    nmzci_json_int("index_size", in.index_bytes);
    nmzci_json_int("sources", in.sources);
    nmzci_json_int("next_id", in.next_id);
    nmzci_json_int("created", in.created);
    nmzci_json_int("changed", in.changed);
    nmzci_json_end_obj();
}

static int l_create(nmzci_state *st, const char *name) {
    nmz_coll *c = NULL;
    nmz_coll_params p = params();
    lmodel lm;
    char *path;
    if (!nmzci_need_net(st)) return 1;
    if (!st->path)
        return nmzci_fail_hint("the model has no file yet%s", "",
                               "`save FILE` first: a collection records the model file that makes its vectors");
    if (lmodel_of(st->net, st->path, &lm)) return 1;
    if (!(path = coll_path(name))) {
        lmodel_free(&lm);
        return oom();
    }
    if (nmzci_file_exists(path)) {
        int rc = nmzci_fail_hint("collection %s exists", path, "`collections delete NAME` first, or another name");
        free(path);
        lmodel_free(&lm);
        return rc;
    }
    if (nmz_coll_create(path, &lm.m, &p, &c) != NMZ_OK) {
        int rc = nmzci_fail("%s", nmz_last_error());
        free(path);
        lmodel_free(&lm);
        return rc;
    }
    nmzci_printf("Collection %s: made by model %s (%" PRId64 " values a vector); `collections add %s ...` adds texts\n",
                 path, st->path, lm.m.dim, name);
    l_json_coll("collection", path, c);
    nmz_coll_close(c);
    free(path);
    lmodel_free(&lm);
    return 0;
}


static int l_list(const char *folder) {
    char *pat = nmzci_aprintf("%s%s*.nmzc", folder ? folder : "", folder && folder[0] && !ends_with(folder, "/") ? "/" : "");
    char **files = NULL;
    int n = 0, i;
    if (!pat) return oom();
    if (nmzci_glob(pat, &files, &n)) {
        free(pat);
        return nmzci_fail("cannot read the folder %s", folder ? folder : ".");
    }
    free(pat);
    nmzci_printf("Collections in %s (%d):\n", folder ? folder : "this folder", n);
    if (n) nmzci_printf("  %-32s %-28s %10s %10s %-8s %s\n", "file", "model", "items", "size", "search", "changed");
    nmzci_json_begin_arr("collections");
    for (i = 0; i < n; i++) {
        nmz_coll *c = NULL;
        nmz_coll_params p = params();
        nmz_coll_info in;
        nmz_coll_model m;
        char sz[32], when[32];
        if (nmz_coll_open(files[i], &p, 0, &c) != NMZ_OK) {
            nmzci_printf("  %-32s (cannot be read: %s)\n", files[i], nmz_last_error());
            continue;
        }
        memset(&in, 0, sizeof in);
        memset(&m, 0, sizeof m);
        nmz_coll_info_get(c, &in);
        nmz_coll_model_of(c, &m);
        fmt_time(in.changed, when, sizeof when);
        nmzci_printf("  %-32s %-28s %10" PRId64 " %10s %-8s %s\n", files[i], base_name(NMZCI_S(m.name)), in.items,
                     fmt_bytes(in.bytes + in.index_bytes, sz, sizeof sz), in.indexed ? "hnsw" : "exact", when);
        l_json_coll(NULL, files[i], c);
        nmz_coll_close(c);
    }
    nmzci_json_end_arr();
    nmzci_free_files(files, n);
    return 0;
}

typedef struct src_list {
    int shown;
} src_list;

static int l_source(void *user, const char *source, int64_t items) {
    src_list *s = (src_list *)user;
    if (!s->shown++) nmzci_printf("  files:\n");
    nmzci_printf("    %-50s %" PRId64 " item%s\n", source && source[0] ? source : "(single texts)", items, items == 1 ? "" : "s");
    nmzci_json_begin_obj(NULL);
    nmzci_json_str("source", NMZCI_S(source));
    nmzci_json_int("items", items);
    nmzci_json_end_obj();
    return 0;
}

static int l_show(const char *name, int items, const char *source) {
    nmz_coll *c;
    nmz_coll_info in;
    nmz_coll_model m;
    char *path, a[32], b[32], t1[32], t2[32];
    src_list sl;
    if (coll_open(name, 0, &c, &path)) return 1;
    memset(&in, 0, sizeof in);
    memset(&m, 0, sizeof m);
    nmz_coll_info_get(c, &in);
    nmz_coll_model_of(c, &m);
    nmzci_printf("Collection %s\n", path);
    nmzci_printf("  model      %s (fingerprint %s)\n", NMZCI_S(m.name), NMZCI_S(m.fingerprint));
    nmzci_printf("  vectors    %" PRId64 " values each, length 1 (cosine similarity)\n", in.dim);
    nmzci_printf("  items      %" PRId64, in.items);
    if (in.removed > 0) nmzci_printf(" (%" PRId64 " removed, their space given back when the file is compacted)", in.removed);
    nmzci_printf(", from %" PRId64 " file%s\n", in.sources, in.sources == 1 ? "" : "s");
    nmzci_printf("  size       %s", fmt_bytes(in.bytes + in.index_bytes, a, sizeof a));
    if (in.indexed && in.index_bytes > 0) nmzci_printf(" (its HNSW index %s of it)\n", fmt_bytes(in.index_bytes, b, sizeof b));
    else if (in.indexed) nmzci_printf(" (it keeps an HNSW index: written by the next add or remove)\n");
    else nmzci_printf(" (searched exactly: an index from %" PRId64 " items on, client.conf's collections.hnsw_min_items)\n",
                      nmzci_coll_setting(NMZCI_CONF_COLL_HNSW_MIN));
    fmt_time(in.created, t1, sizeof t1);
    fmt_time(in.changed, t2, sizeof t2);
    nmzci_printf("  created %s, changed %s\n", t1, t2);
    if (in.repaired > 0)
        nmzci_printf("note: the file's end held %" PRId64 " bytes of a write that did not finish: they were left out\n",
                     in.repaired);
    l_json_coll("collection", path, c);
    sl.shown = 0;
    nmzci_json_begin_arr("sources");
    if (nmz_coll_sources(c, l_source, &sl) != NMZ_OK) {
        nmzci_json_end_arr();
        nmz_coll_close(c);
        free(path);
        return nmzci_lib_fail("collections show");
    }
    nmzci_json_end_arr();
    if (items) {
        int64_t id = -1, n = 0;
        nmzci_printf("  items%s%s:\n", source ? " of " : "", source ? source : "");
        nmzci_json_begin_arr("items");
        while (nmz_coll_next(c, id, &id) == NMZ_OK) {
            nmz_coll_item it;
            nmzci_hit h;
            char *w;
            memset(&it, 0, sizeof it);
            if (nmz_coll_get(c, id, &it, NULL) != NMZ_OK) break;
            if (source && strcmp(NMZCI_S(it.source), source)) {
                free(it.text);
                continue;
            }
            memset(&h, 0, sizeof h);
            h.source = (char *)NMZCI_S(it.source);
            h.line = it.line;
            w = where_of(&h);
            nmzci_printf("    #%-8" PRId64 " %-28s ", id, w ? w : "?");
            free(w);
            put_snippet(it.text ? it.text : "", it.len, 60);
            nmzci_printf("\n");
            nmzci_json_begin_obj(NULL);
            nmzci_json_int("id", id);
            nmzci_json_str("source", NMZCI_S(it.source));
            nmzci_json_int("start", it.start);
            nmzci_json_int("end", it.end);
            nmzci_json_int("line", it.line);
            nmzci_json_strn("text", it.text ? it.text : "", it.len);
            nmzci_json_end_obj();
            free(it.text);
            n++;
        }
        nmzci_json_end_arr();
        if (!n) nmzci_printf("    (none)\n");
    }
    nmz_coll_close(c);
    free(path);
    return 0;
}

/* the items added, for the summary */
typedef struct added {
    int64_t first, last, n;
} added;

static void added_put(added *a, int64_t first, int64_t n) {
    if (n <= 0) return;
    if (a->first < 0) a->first = first;
    a->last = first + n - 1;
    a->n += n;
}

static int l_add_texts(nmzci_state *st, const char *name, int n, char **texts) {
    nmz_coll *c;
    nmz_net *net, *owned;
    lmodel lm;
    char *path;
    nmz_coll_new *items = NULL;
    float *vecs = NULL;
    char **own = NULL;
    int64_t first = -1, d;
    int i, rc = 1;
    if (coll_open(name, 1, &c, &path)) return 1;
    if (coll_model(st, c, path, 0, &net, &owned, &lm)) goto out;
    if (nmzci_device_apply(st)) goto out;
    d = lm.m.dim;
    items = calloc((size_t)n, sizeof *items);
    own = calloc((size_t)n, sizeof *own);
    vecs = malloc((size_t)n * (size_t)d * sizeof *vecs);
    if (!items || !own || !vecs) {
        oom();
        goto out;
    }
    for (i = 0; i < n; i++) {
        size_t len = 0;
        if (!(own[i] = nmzc_text_unescape(texts[i], &len))) {
            oom();
            goto out;
        }
        if (nmz_net_embed_text(net, own[i], len, NMZ_EMBED_MEAN, vecs + (size_t)i * (size_t)d, NULL) != NMZ_OK) {
            nmzci_fail("%s", nmz_last_error());
            goto out;
        }
        items[i].text = own[i];
        items[i].len = len;
        items[i].source = "";
        items[i].vec = vecs + (size_t)i * (size_t)d;
    }
    if (nmz_coll_add(c, &lm.m, items, n, &first) != NMZ_OK) {
        nmzci_fail("%s", nmz_last_error());
        goto out;
    }
    nmzci_printf("Added %d text%s to collection %s: id%s", n, n == 1 ? "" : "s", path, n == 1 ? "" : "s");
    for (i = 0; i < n; i++) nmzci_printf("%s %" PRId64, i ? "," : "", first + i);
    nmzci_printf("\n");
    nmzci_json_str("collection", name);
    nmzci_json_begin_arr("ids");
    for (i = 0; i < n; i++) nmzci_json_int(NULL, first + i);
    nmzci_json_end_arr();
    nmzci_json_int("added", n);
    rc = 0;
out:
    for (i = 0; own && i < n; i++) nmzc_free(own[i]);
    free(own);
    free(items);
    free(vecs);
    lmodel_free(&lm);
    nmz_net_free(owned);
    if (c && nmz_coll_flush(c) != NMZ_OK && !rc) rc = nmzci_lib_fail(path);
    nmz_coll_close(c);
    free(path);
    return rc;
}

/* A file into a collection here, read a piece at a time (a file larger than memory too): each piece's chunks
 * (nmz_net_chunk_next; a chunk that runs past the piece waits for more of the file), each embedded, and the piece's
 * items added as one record; the progress line says the chunks and the part of the file done. Ctrl-C stops after the
 * chunk running: the items added stay (`collections remove NAME --source FILE` takes them out). */
#define PIECE (4 << 20) /* the bytes read at a time (grown when one chunk needs more) */
typedef struct piece {
    nmz_coll *c;
    const lmodel *lm;
    const char *file;
    char *buf;
    size_t cap, len;
    long long base;        /* the file's offset of buf[0] */
    nmz_coll_new *items;   /* their texts: offs into buf, set when they are added */
    size_t *offs;
    float *vecs;
    size_t n, room;
    added *ad;
} piece;

static int piece_flush(piece *p) {
    size_t i;
    int64_t first = -1;
    if (!p->n) return 0;
    for (i = 0; i < p->n; i++) {
        p->items[i].text = p->buf + p->offs[i];
        p->items[i].vec = p->vecs + i * (size_t)p->lm->m.dim;
    }
    if (nmz_coll_add(p->c, &p->lm->m, p->items, (int64_t)p->n, &first) != NMZ_OK) return nmzci_fail("%s", nmz_last_error());
    added_put(p->ad, first, (int64_t)p->n);
    p->n = 0;
    return 0;
}

static int piece_grow(piece *p) {
    size_t nc = p->room ? p->room * 2 : 256, d = (size_t)p->lm->m.dim;
    nmz_coll_new *gi = realloc(p->items, nc * sizeof *gi);
    size_t *go = gi ? realloc(p->offs, nc * sizeof *go) : NULL;
    float *gv = go ? realloc(p->vecs, nc * d * sizeof *gv) : NULL;
    if (gi) p->items = gi;
    if (go) p->offs = go;
    if (!gi || !go || !gv) return oom();
    p->vecs = gv;
    p->room = nc;
    return 0;
}

/* more of the file into buf: what was read before `at` goes (its items added first); 1 = it failed (said) */
static int piece_more(piece *p, FILE *f, size_t *at, size_t *lp, int64_t *line_no, int grow, int *eof) {
    size_t i, k;
    if (piece_flush(p)) return 1;
    for (i = *lp; i < *at; i++) *line_no += p->buf[i] == '\n';
    memmove(p->buf, p->buf + *at, p->len - *at);
    p->base += (long long)*at;
    p->len -= *at;
    *at = *lp = 0;
    if (grow || p->len == p->cap) {
        char *g = p->cap <= SIZE_MAX / 2 ? realloc(p->buf, p->cap * 2) : NULL;
        if (!g) return oom();
        p->buf = g;
        p->cap *= 2;
    }
    k = fread(p->buf + p->len, 1, p->cap - p->len, f);
    p->len += k;
    if (k == 0) {
        if (ferror(f)) return nmzci_fail_file("cannot read", p->file);
        *eof = 1;
    }
    return 0;
}

static int l_add_file(nmz_coll *c, nmz_net *net, const lmodel *lm, const char *file, int64_t chunk, int64_t overlap,
                      added *ad) {
    FILE *f = nmzci_fopen(file, "rb");
    long long size = nmzci_file_size(file);
    size_t at = 0, lp = 0; /* lp: where line_no is counted to, in buf */
    int eof = 0, rc = 1;
    int64_t line_no = 1, chunks = 0, d = lm->m.dim;
    nmzci_prog line;
    piece p;
    if (!f) return nmzci_fail_file(NULL, file);
    memset(&p, 0, sizeof p);
    p.c = c;
    p.lm = lm;
    p.file = file;
    p.ad = ad;
    p.cap = PIECE;
    if (!(p.buf = malloc(p.cap))) {
        fclose(f);
        return oom();
    }
    nmzci_prog_init(&line, 0, 1, 0, 0, 0);
    nmzci_prog_part(&line, "chunking", 0);
    for (;;) {
        nmz_chunk ch;
        if (!eof && p.len - at < p.cap / 2 && piece_more(&p, f, &at, &lp, &line_no, 0, &eof)) goto out;
        if (at >= p.len && eof) break;
        memset(&ch, 0, sizeof ch);
        if (nmz_net_chunk_next(net, p.buf, p.len, at, chunk, overlap, eof, &ch) != NMZ_OK) {
            nmzci_fail("%s", nmz_last_error());
            goto out;
        }
        if (ch.more) { /* a chunk longer than what is here: a larger piece */
            if (eof) {
                nmzci_fail("the chunking of %s asked for more of it past its end", file);
                goto out;
            }
            if (piece_more(&p, f, &at, &lp, &line_no, 1, &eof)) goto out;
            continue;
        }
        { /* the chunk: its line, its vector, an item */
            size_t i;
            for (i = lp; i < ch.start; i++) line_no += p.buf[i] == '\n';
            lp = ch.start;
            if (ch.end > ch.start) {
                nmz_coll_new *it;
                if (p.n == p.room && piece_grow(&p)) goto out;
                it = &p.items[p.n];
                if (nmz_net_embed_text(net, p.buf + ch.start, ch.end - ch.start, NMZ_EMBED_MEAN,
                                       p.vecs + p.n * (size_t)d, NULL) != NMZ_OK) {
                    nmzci_fail("%s", nmz_last_error());
                    goto out;
                }
                memset(it, 0, sizeof *it);
                p.offs[p.n] = ch.start;
                it->len = ch.end - ch.start;
                it->source = file;
                it->start = p.base + (long long)ch.start;
                it->end = p.base + (long long)ch.end;
                it->line = line_no;
                p.n++;
                chunks++;
            }
        }
        at = ch.next > at ? ch.next : p.len; /* (it always moves on) */
        {
            char what[64];
            snprintf(what, sizeof what, "embedding %" PRId64 " chunk%s", chunks, chunks == 1 ? "" : "s");
            nmzci_prog_part(&line, what, size > 0 ? (double)(p.base + (long long)at) / (double)size : 0);
        }
        if (nmzci_stopped()) break;
    }
    if (piece_flush(&p)) goto out;
    rc = 0;
out:
    nmzci_prog_end(&line);
    fclose(f);
    free(p.buf);
    free(p.items);
    free(p.offs);
    free(p.vecs);
    return rc;
}
#undef PIECE

static int l_add_files(nmzci_state *st, const char *name, int n, char **specs, const int64_t *chunk_opt,
                       const int64_t *overlap_opt) {
    nmz_coll *c;
    nmz_net *net, *owned;
    lmodel lm;
    char *path, **files = NULL;
    int nf = 0, k, rc = 0, failed = 0;
    int64_t chunk = chunk_opt ? *chunk_opt : nmzci_coll_setting(NMZCI_CONF_COLL_CHUNK);
    int64_t overlap = overlap_opt ? *overlap_opt : nmzci_coll_setting(NMZCI_CONF_COLL_OVERLAP);
    int64_t total = 0;
    long long bytes = 0; /* the files' bytes: the step's "bytes" */
    double t0 = nmzci_now();
    if (overlap >= chunk)
        return nmzci_fail_hint("the overlap (%s tokens) must be less than the chunk's length", overlap_opt ? "--overlap" : "collections.chunk_overlap",
                               "--overlap N with N below --chunk");
    if (nmzci_expand_files(n, specs, &files, &nf)) return 1;
    if (coll_open(name, 1, &c, &path)) {
        nmzci_free_files(files, nf);
        return 1;
    }
    if (coll_model(st, c, path, 0, &net, &owned, &lm) || nmzci_device_apply(st)) {
        nmz_coll_close(c);
        free(path);
        nmzci_free_files(files, nf);
        return 1;
    }
    nmzci_catch_ctrl_c(1); /* Ctrl-C stops after the chunk running: what was added stays */
    nmzci_json_str("collection", name);
    nmzci_json_begin_arr("files");
    for (k = 0; k < nf && !nmzci_stopped(); k++) {
        added ad;
        int r;
        ad.first = ad.last = -1;
        ad.n = 0;
        r = l_add_file(c, net, &lm, files[k], chunk, overlap, &ad);
        nmzci_json_begin_obj(NULL);
        nmzci_json_str("file", files[k]);
        nmzci_json_bool("ok", !r);
        nmzci_json_int("items", ad.n);
        { /* the file's bytes read (here what a server's add counts as upload_bytes); the step has their sum */
            long long fb = nmzci_file_size(files[k]);
            nmzci_json_int("bytes", fb > 0 ? fb : 0);
            bytes += fb > 0 ? fb : 0;
        }
        if (ad.first >= 0) {
            nmzci_json_int("first_id", ad.first);
            nmzci_json_int("last_id", ad.last);
        }
        nmzci_json_end_obj();
        total += ad.n;
        if (r) {
            failed++;
            if (ad.n) nmzci_eprintf("  (%" PRId64 " item%s of %s were added before that: `collections remove %s --source %s` "
                                    "takes them out)\n", ad.n, ad.n == 1 ? "" : "s", files[k], name, files[k]);
            continue;
        }
        nmzci_printf("Added %s to collection %s: %" PRId64 " item%s", files[k], path, ad.n, ad.n == 1 ? "" : "s");
        if (ad.first >= 0) nmzci_printf(" (ids %" PRId64 " to %" PRId64 ")", ad.first, ad.last);
        nmzci_printf("%s\n", nmzci_stopped() ? ", then stopped" : "");
    }
    nmzci_json_end_arr();
    if (nmzci_stopped()) {
        nmzci_printf("(stopped: the items added so far stay; `collections remove %s --source FILE` takes a file's out)\n",
                     name);
        nmzci_json_bool("interrupted", 1);
    }
    nmzci_catch_ctrl_c(0);
    nmzci_json_int("added", total);
    nmzci_json_int("bytes", bytes);
    if (nf > 1) nmzci_printf("%d of %d file(s), %" PRId64 " item%s in %s\n", nf - failed, nf, total, total == 1 ? "" : "s",
                             CLI_DUR(nmzci_now() - t0));
    if (nmz_coll_flush(c) != NMZ_OK) rc = nmzci_lib_fail(path);
    lmodel_free(&lm);
    nmz_net_free(owned);
    nmz_coll_close(c);
    free(path);
    nmzci_free_files(files, nf);
    return rc || failed ? 1 : 0;
}

static int l_remove(const char *name, const char *source, int n, char **ids) {
    nmz_coll *c;
    char *path;
    int64_t removed = 0, *v = NULL;
    int i, rc = 0;
    if (coll_open(name, 1, &c, &path)) return 1;
    if (source) {
        if (nmz_coll_remove_source(c, source, &removed) != NMZ_OK) rc = nmzci_fail("%s", nmz_last_error());
    } else {
        if (!(v = malloc((size_t)n * sizeof *v))) rc = oom();
        for (i = 0; !rc && i < n; i++) v[i] = atoll(ids[i]);
        if (!rc && nmz_coll_remove(c, v, n, &removed) != NMZ_OK) rc = nmzci_fail("%s", nmz_last_error());
    }
    free(v);
    if (!rc && nmz_coll_flush(c) != NMZ_OK) rc = nmzci_lib_fail(path);
    if (!rc) {
        nmzci_printf("Removed %" PRId64 " item%s from collection %s", removed, removed == 1 ? "" : "s", path);
        if (source) nmzci_printf(" (those of %s)", source);
        nmzci_printf("\n");
        if (!source && removed < n) nmzci_printf("  (%" PRId64 " of the ids given %s not in it)\n", (int64_t)n - removed,
                                                 (int64_t)n - removed == 1 ? "is" : "are");
        nmzci_json_str("collection", name);
        nmzci_json_int("removed", removed);
    }
    nmz_coll_close(c);
    free(path);
    return rc;
}

/* collections delete here: the files (NAME.nmzc and its index) listed with what they free, asked, removed */
static int l_delete(int n, char **names, int dry, int yes) {
    int i, rc = 0, count = 0;
    long long freed = 0;
    char a[32];
    char **paths = calloc((size_t)n, sizeof *paths), **index = calloc((size_t)n, sizeof *index);
    if (!paths || !index) {
        free(paths);
        free(index);
        return oom();
    }
    nmzci_json_bool("dry_run", dry);
    nmzci_json_begin_arr("items");
    for (i = 0; i < n; i++) {
        long long s1, s2;
        int64_t items = 0;
        nmz_coll *c = NULL;
        nmz_coll_params p = params();
        if (!(paths[i] = coll_path(names[i])) || !(index[i] = nmzci_aprintf("%s.hnsw", paths[i]))) {
            rc = oom();
            break;
        }
        if (!nmzci_file_exists(paths[i])) {
            rc = no_coll(names[i], paths[i]);
            break;
        }
        if (nmz_coll_open(paths[i], &p, 0, &c) == NMZ_OK) { /* its items, for the list */
            nmz_coll_info in;
            memset(&in, 0, sizeof in);
            nmz_coll_info_get(c, &in);
            items = in.items;
            nmz_coll_close(c);
        }
        s1 = nmzci_file_size(paths[i]);
        s2 = nmzci_file_size(index[i]);
        if (s2 < 0) s2 = 0;
        if (!count++) nmzci_printf("%s here:\n", dry ? "Would delete" : "To delete");
        nmzci_printf("  collection  %-37s %10s   (%" PRId64 " item%s%s)\n", paths[i], fmt_bytes(s1 + s2, a, sizeof a), items,
                     items == 1 ? "" : "s", s2 ? ", with its index" : "");
        freed += s1 + s2;
        nmzci_json_begin_obj(NULL);
        nmzci_json_str("name", names[i]);
        nmzci_json_file(paths[i]);
        nmzci_json_int("size", s1 + s2);
        nmzci_json_int("freed", s1 + s2);
        nmzci_json_int("items", items);
        nmzci_json_end_obj();
    }
    nmzci_json_end_arr();
    nmzci_json_int("freed", freed);
    if (!rc && count) nmzci_printf("  frees %s\n", fmt_bytes(freed, a, sizeof a));
    if (!rc && !dry && count && !nmzci_delete_ask((size_t)count, "collections delete", yes)) {
        nmzci_json_begin_arr("deleted");
        for (i = 0; i < n; i++) {
            if (nmzci_remove_file(paths[i]) != 0) {
                rc = nmzci_fail("cannot delete %s", paths[i]);
                break;
            }
            if (nmzci_file_exists(index[i])) nmzci_remove_file(index[i]);
            nmzci_printf("Deleted collection %s.\n", paths[i]);
            nmzci_json_str(NULL, names[i]);
        }
        nmzci_json_end_arr();
        if (!rc) nmzci_printf("Freed %s.\n", fmt_bytes(freed, a, sizeof a));
    } else if (!rc && !dry && count) {
        rc = 1; /* (not asked yes: said) */
    }
    for (i = 0; i < n; i++) {
        free(paths[i]);
        free(index[i]);
    }
    free(paths);
    free(index);
    return rc;
}

/* a search here: the query's vector by the collection's model, the k nearest, their texts */
/* the stamps of a collection's two files (a missing one: 0 0) */
static void coll_stamps(const char *path, long long s[4]) {
    char *ix = nmzci_aprintf("%s.hnsw", path);
    memset(s, 0, 4 * sizeof *s);
    if (nmzci_file_stamp(path, &s[0], &s[1]) != 0) s[0] = s[1] = -1;
    if (ix && nmzci_file_stamp(ix, &s[2], &s[3]) != 0) s[2] = s[3] = 0;
    free(ix);
}

/* NAME open read-only, kept in the session for the next search (its index loaded once); *path: the state's */
static int coll_ro_get(nmzci_state *st, const char *name, nmz_coll **c, const char **path) {
    char *p = coll_path(name);
    long long now[4];
    if (!p) return oom();
    coll_stamps(p, now);
    if (st->coll_ro && st->coll_ro_path && !strcmp(st->coll_ro_path, p) && !memcmp(now, st->coll_ro_stamp, sizeof now)) {
        free(p);
        *c = st->coll_ro;
        *path = st->coll_ro_path;
        return 0;
    }
    free(p);
    nmzci_coll_uncache(st);
    {
        char *op;
        if (coll_open(name, 0, c, &op)) return 1;
        st->coll_ro = *c;
        st->coll_ro_path = op;
        coll_stamps(op, st->coll_ro_stamp);
        *path = op;
    }
    return 0;
}

static int l_search(nmzci_state *st, const char *name, const char *text, size_t n, int64_t k, int exact, int other_ok,
                    nmzci_hits *out) {
    nmz_coll *c = NULL;
    nmz_net *net, *owned;
    lmodel lm;
    const char *path = NULL;
    float *vec = NULL;
    nmz_coll_hit *hits = NULL;
    int64_t got = 0, i;
    const char *method = "exact";
    int rc = 1;
    if (coll_ro_get(st, name, &c, &path)) return 1;
    if (coll_model(st, c, path, other_ok, &net, &owned, &lm)) goto out;
    if (nmzci_device_apply(st)) goto out;
    if (!(vec = malloc((size_t)lm.m.dim * sizeof *vec)) || !(hits = calloc((size_t)k, sizeof *hits))) {
        oom();
        goto out;
    }
    if (nmz_net_embed_text(net, text, n, NMZ_EMBED_MEAN, vec, NULL) != NMZ_OK) {
        nmzci_fail("%s", nmz_last_error());
        goto out;
    }
    out->search_ms = nmzci_now();
    if (nmz_coll_search(c, vec, k, exact, hits, &got, &method) != NMZ_OK) {
        nmzci_fail("%s", nmz_last_error());
        goto out;
    }
    out->search_ms = (nmzci_now() - out->search_ms) * 1000;
    if (!(out->method = nmzci_strdup(method)) || (got && !(out->h = calloc((size_t)got, sizeof *out->h)))) {
        oom();
        goto out;
    }
    out->k = k;
    for (i = 0; i < got; i++) {
        nmz_coll_item it;
        nmzci_hit *h = &out->h[i];
        memset(&it, 0, sizeof it);
        if (nmz_coll_get(c, hits[i].id, &it, NULL) != NMZ_OK) {
            nmzci_fail("%s", nmz_last_error());
            goto out;
        }
        h->id = hits[i].id;
        h->score = hits[i].score;
        h->start = hits[i].start;
        h->end = hits[i].end;
        h->line = hits[i].line;
        h->text = it.text;
        h->n_text = it.len;
        h->source = nmzci_strdup(NMZCI_S(it.source));
        out->n = i + 1;
        if (!h->source) {
            oom();
            goto out;
        }
    }
    rc = 0;
out:
    free(vec);
    free(hits);
    lmodel_free(&lm);
    nmz_net_free(owned);
    if (rc) nmzci_coll_uncache(st); /* (kept open for the next search when it went well) */
    return rc;
}

#endif /* NMZ_HAVE_COLLECTIONS */

void nmzci_coll_uncache(nmzci_state *st) {
#ifdef NMZ_HAVE_COLLECTIONS
    nmz_coll_close((nmz_coll *)st->coll_ro);
#endif
    st->coll_ro = NULL;
    free(st->coll_ro_path);
    st->coll_ro_path = NULL;
}

/* ------------------------------------------------------------ the commands */

#ifndef NMZ_HAVE_COLLECTIONS
static int no_local(const char *what) {
    return nmzci_fail_hint("%s here needs a NeuroMZ library with collections (2.3.0's round 6d)", what,
                           "build with the library of this version, or use a server (--profile NAME)");
}
#endif

int nmzci_coll_query(nmzci_state *st, const char *name, const char *text, size_t n, int64_t k, int exact, int other_ok,
                     nmzci_hits *out) {
    memset(out, 0, sizeof *out);
    out->model_version = -1;
    out->search_ms = -1;
    if (st->remote.active) return r_search(st, name, text, n, k, exact, other_ok, out);
#ifdef NMZ_HAVE_COLLECTIONS
    return l_search(st, name, text, n, k, exact, other_ok, out);
#else
    (void)other_ok;
    return no_local("search");
#endif
}

#define EMBED_USAGE "usage: embed TEXT | embed --file FILE [--pool mean|last] [--out FILE]"

int nmzci_cmd_embed(nmzci_state *st, int argc, char **argv) {
    const char *pool = "mean", *out = NULL, *text = NULL, *file = NULL;
    char *owned = NULL, *model = NULL;
    size_t n = 0;
    float *vec = NULL;
    int64_t dim = 0, tokens = 0, version = 0, j;
    int i, rc = 1, bad = 0;
    pool = take_value(&argc, argv, 1, "--pool", &bad);
    out = take_value(&argc, argv, 1, "--out", &bad);
    file = take_value(&argc, argv, 1, "--file", &bad);
    if (bad) return 1;
    if (!pool) pool = "mean";
    if (strcmp(pool, "mean") && strcmp(pool, "last")) return nmzci_fail("--pool is mean or last, not '%s'", pool);
    for (i = 1; i < argc; i++) {
        if (argv[i][0] == '-' && argv[i][1] == '-') return nmzci_fail_hint("unknown option '%s' for embed", argv[i], EMBED_USAGE);
        if (text) return nmzci_fail("embed takes one text (quote it: embed \"%s ...\")", text);
        text = argv[i];
    }
    if (!text == !file) return nmzci_fail(EMBED_USAGE "%s", "");
    if (file) {
        if (!(owned = nmzci_read_file(file, &n))) return nmzci_fail_file("--file", file);
    } else if (!(owned = nmzc_text_unescape(text, &n))) {
        return oom();
    }
    if (st->remote.active) {
        if (r_embed(st, owned, n, pool, &vec, &dim, &tokens, &model, &version)) goto done;
    } else {
#ifdef NMZ_HAVE_COLLECTIONS
        nmz_embed_pool p;
        if (!nmzci_need_net(st)) goto done;
        if (nmz_embed_pool_parse(pool, &p) != NMZ_OK) {
            nmzci_fail("%s", nmz_last_error());
            goto done;
        }
        if ((dim = nmz_net_embed_dim(st->net)) <= 0) {
            nmzci_fail("this model makes no embedding (a text model makes one: the last hidden state of each of its "
                       "tokens)%s", "");
            goto done;
        }
        if (nmzci_device_apply(st)) goto done;
        if (!(vec = malloc((size_t)dim * sizeof *vec))) {
            oom();
            goto done;
        }
        if (nmz_net_embed_text(st->net, owned, n, p, vec, &tokens) != NMZ_OK) {
            nmzci_fail("%s", nmz_last_error());
            goto done;
        }
        if (!(model = nmzci_strdup(st->path ? st->path : "(the session's model)"))) {
            oom();
            goto done;
        }
#else
        no_local("embed");
        goto done;
#endif
    }
    if (out) {
        FILE *f = nmzci_fopen(out, "wb");
        for (j = 0; f && j < dim; j++) fprintf(f, "%s%.9g", j ? "," : "", (double)vec[j]);
        if (!f || fputc('\n', f) == EOF || fclose(f) != 0) {
            nmzci_fail("cannot write %s", out);
            goto done;
        }
        nmzci_printf("Embedding of %" PRId64 " token%s (%s, %" PRId64 " values, length 1) -> %s\n", tokens,
                     tokens == 1 ? "" : "s", pool, dim, out);
        nmzci_json_file(out);
    } else if (!nmzci_json_enabled()) {
        nmzci_printf("Embedding of %" PRId64 " token%s by %s%s%s (%s of the last hidden states, %" PRId64 " values, length 1):\n",
                     tokens, tokens == 1 ? "" : "s", model, st->remote.active ? " on " : "",
                     st->remote.active ? nmzci_remote_where(st) : "", pool, dim);
        for (j = 0; j < dim; j++) nmzci_printf("%s%.6g", j ? "," : "", (double)vec[j]);
        nmzci_printf("\n");
    }
    nmzci_json_str("model", model);
    if (st->remote.active && version > 0) nmzci_json_int("model_version", version);
    nmzci_json_int("dim", dim);
    nmzci_json_str("pool", pool);
    nmzci_json_int("tokens", tokens);
    nmzci_json_floats("vector", vec, dim);
    rc = 0;
done:
    free(owned);
    free(vec);
    free(model);
    return rc;
}

#define COLLECTIONS_USAGE                                                                                             \
    "usage: collections create NAME | collections list | collections show NAME [--items [--source FILE]] | "          \
    "collections add NAME TEXT... | collections add NAME --file FILE... [--chunk N] [--overlap N] [--detach] | "    \
    "collections remove NAME ID... | collections remove NAME --source FILE | collections delete NAME... [--dry-run] " \
    "[--yes]"

int nmzci_cmd_collections(nmzci_state *st, int argc, char **argv) {
    const char *sub = argc > 1 ? argv[1] : "list";
    int remote = st->remote.active, i, bad = 0;
    nmzci_coll_uncache(st); /* (the searched one kept open: a write or a delete here must find it closed) */
    if (!strcmp(sub, "list")) {
        if (argc > 3 || (remote && argc > 2)) return nmzci_fail(remote ? "usage: collections list%s" : "usage: collections list [FOLDER]%s", "");
        if (remote) return r_list(st);
#ifdef NMZ_HAVE_COLLECTIONS
        return l_list(argc > 2 ? argv[2] : NULL);
#else
        return no_local("collections list");
#endif
    }
    if (argc < 3) return nmzci_fail(COLLECTIONS_USAGE "%s", "");
    if (!strcmp(sub, "create")) {
        if (argc != 3) return nmzci_fail("usage: collections create NAME (with -m MODEL: the model that makes its vectors)%s", "");
        if (nmzci_is_whole_number(argv[2])) return bad_number_name(argv[2]);
        if (remote) return r_create(st, argv[2]);
#ifdef NMZ_HAVE_COLLECTIONS
        return l_create(st, argv[2]);
#else
        return no_local("collections create");
#endif
    }
    if (!strcmp(sub, "show")) {
        int items = take_flag(&argc, argv, 3, "--items");
        const char *source = take_value(&argc, argv, 3, "--source", &bad);
        if (bad) return 1;
        if (argc != 3) return nmzci_fail("usage: collections show NAME [--items [--source FILE]]%s", "");
        if (source) items = 1;
        if (remote) return r_show(st, argv[2], items, source);
#ifdef NMZ_HAVE_COLLECTIONS
        return l_show(argv[2], items, source);
#else
        return no_local("collections show");
#endif
    }
    if (!strcmp(sub, "add")) {
        const char *cv = take_value(&argc, argv, 3, "--chunk", &bad), *ov = take_value(&argc, argv, 3, "--overlap", &bad);
        int64_t chunk = 0, overlap = 0;
        char **files;
        int nf = 0, rc = 0;
        if (bad || (cv && number_opt("--chunk", cv, 1, &chunk)) || (ov && number_opt("--overlap", ov, 0, &overlap))) return 1;
        if (!(files = calloc((size_t)argc + 1, sizeof *files))) return oom();
        for (i = 3; i < argc;) { /* --file FILE (repeatable; a glob or @LIST each) */
            if (!strcmp(argv[i], "--file")) {
                int k;
                if (i + 1 >= argc) {
                    free(files);
                    return nmzci_fail("option --file needs a value%s", "");
                }
                files[nf++] = argv[i + 1];
                for (k = i; k + 2 < argc; k++) argv[k] = argv[k + 2];
                argc -= 2;
                continue;
            }
            if (argv[i][0] == '-' && argv[i][1] == '-') {
                int r = nmzci_fail_hint("unknown option '%s' for collections add", argv[i], COLLECTIONS_USAGE);
                free(files);
                return r;
            }
            i++;
        }
        if ((nf && argc > 3) || (!nf && argc == 3)) {
            free(files);
            return nmzci_fail("usage: collections add NAME TEXT... | collections add NAME --file FILE... [--chunk N] [--overlap N] "
                              "(texts or files, not both)%s", "");
        }
        if (!nf && (cv || ov)) {
            free(files);
            return nmzci_fail("--chunk and --overlap are for files (--file FILE): a text is one item%s", "");
        }
        if (remote && nf) {
            char **ex = NULL;
            int ne = 0, k, failed = 0;
            long long total = 0, sum_up = 0, sum_wire = 0;
            if (r_need(st, "collections add --file")) {
                free(files);
                return 1;
            }
            if (nmzci_expand_files(nf, files, &ex, &ne)) {
                free(files);
                return 1;
            }
            if (st->remote.detach && ne > 1) {
                free(files);
                nmzci_free_files(ex, ne);
                return nmzci_fail("--detach takes one file at a time (each is a job of its own)%s", "");
            }
            if (r_need(st, "collections add") || r_own_model(st, argv[2])) {
                free(files);
                nmzci_free_files(ex, ne);
                return 1;
            }
            nmzci_json_str("collection", argv[2]);
            nmzci_json_begin_arr("files");
            for (k = 0; k < ne; k++) {
                long long got = 0, up = 0, wire = 0;
                int r;
                nmzci_json_begin_obj(NULL);
                nmzci_json_str("file", ex[k]);
                r = r_add_file(st, argv[2], ex[k], cv ? &chunk : NULL, ov ? &overlap : NULL, &got, &up, &wire);
                sum_up += up;
                sum_wire += wire;
                nmzci_json_bool("ok", !r);
                nmzci_json_end_obj();
                if (r == 130) {
                    rc = 130;
                    break;
                }
                failed += r != 0;
                total += got;
            }
            nmzci_json_end_arr();
            nmzci_json_add_int("upload_bytes", sum_up); /* (round 6d) the step's, as train's: the files' sum */
            nmzci_json_add_int("upload_wire_bytes", sum_wire);
            if (!st->remote.detach) nmzci_json_int("added", total);
            if (ne > 1) nmzci_printf("%d of %d file(s), %lld item%s, in collection %s on %s\n", ne - failed, ne, total,
                                     total == 1 ? "" : "s", argv[2], nmzci_remote_where(st));
            nmzci_free_files(ex, ne);
            free(files);
            return rc ? rc : failed ? 1 : 0;
        }
        if (remote && st->remote.detach) rc = nmzci_fail("--detach is for files (--file FILE): texts are added at once%s", "");
        else if (remote) rc = r_add_texts(st, argv[2], argc - 3, argv + 3);
#ifdef NMZ_HAVE_COLLECTIONS
        else if (nf) rc = l_add_files(st, argv[2], nf, files, cv ? &chunk : NULL, ov ? &overlap : NULL);
        else rc = l_add_texts(st, argv[2], argc - 3, argv + 3);
#else
        else rc = no_local("collections add");
#endif
        free(files);
        return rc;
    }
    if (!strcmp(sub, "remove")) {
        const char *source = take_value(&argc, argv, 3, "--source", &bad);
        if (bad) return 1;
        if ((source && argc != 3) || (!source && argc < 4))
            return nmzci_fail("usage: collections remove NAME ID... | collections remove NAME --source FILE%s", "");
        for (i = 3; i < argc; i++)
            if (!nmzci_is_whole_number(argv[i]))
                return nmzci_fail_hint("'%s' is not an item's id", argv[i], "ids are whole numbers (collections show NAME --items lists them)");
        if (remote) return r_remove(st, argv[2], source, argc - 3, argv + 3);
#ifdef NMZ_HAVE_COLLECTIONS
        return l_remove(argv[2], source, argc - 3, argv + 3);
#else
        return no_local("collections remove");
#endif
    }
    if (!strcmp(sub, "delete")) {
        int dry = take_flag(&argc, argv, 2, "--dry-run"), yes = take_flag(&argc, argv, 2, "--yes");
        for (i = 2; i < argc; i++)
            if (argv[i][0] == '-') return nmzci_fail("unknown option '%s' for collections delete", argv[i]);
        if (argc < 3) return nmzci_fail("usage: collections delete NAME... [--dry-run] [--yes]%s", "");
        if (remote) return r_need(st, "collections delete") ? 1 : nmzci_collections_delete(st, argc - 2, argv + 2, dry, yes);
#ifdef NMZ_HAVE_COLLECTIONS
        return l_delete(argc - 2, argv + 2, dry, yes);
#else
        (void)dry, (void)yes;
        return no_local("collections delete");
#endif
    }
    return nmzci_fail(COLLECTIONS_USAGE "%s", "");
}

int nmzci_cmd_search(nmzci_state *st, int argc, char **argv) {
    const char *kv, *name = NULL, *text = NULL;
    int64_t k = nmzci_coll_setting(NMZCI_CONF_COLL_SEARCH_K), i;
    int exact, bad = 0, rc;
    char *q;
    size_t n = 0;
    nmzci_hits h;
    exact = take_flag(&argc, argv, 1, "--exact");
    kv = take_value(&argc, argv, 1, "--k", &bad);
    if (bad || (kv && number_opt("--k", kv, 1, &k))) return 1;
    for (i = 1; i < argc; i++) {
        if (argv[i][0] == '-' && argv[i][1] == '-')
            return nmzci_fail_hint("unknown option '%s' for search", argv[i], "search NAME \"TEXT\" [--k N] [--exact]");
        if (!name) name = argv[i];
        else if (!text) text = argv[i];
        else return nmzci_fail("search takes a collection and one text (quote it: search %s \"...\")", name);
    }
    if (!text) return nmzci_fail("usage: search NAME \"TEXT\" [--k N] [--exact]%s", "");
    if (!(q = nmzc_text_unescape(text, &n))) return oom();
    rc = nmzci_coll_query(st, name, q, n, (kv || !st->remote.active) ? k : 0, exact, 0, &h);
    nmzc_free(q);
    if (rc) {
        nmzci_hits_free(&h);
        return rc;
    }
    nmzci_printf("The %" PRId64 " nearest of %s to the text (%s search%s%s):\n", h.n, name, h.method,
                 st->remote.active ? " on " : "", st->remote.active ? nmzci_remote_where(st) : "");
    for (i = 0; i < h.n; i++) {
        char *w = where_of(&h.h[i]);
        nmzci_printf("  %2" PRId64 ". %.4f  #%-7" PRId64 " %-28s ", i + 1, h.h[i].score, h.h[i].id, w ? w : "?");
        free(w);
        put_snippet(h.h[i].text ? h.h[i].text : "", h.h[i].n_text, nmzci_full() ? (size_t)-1 : 70);
        nmzci_printf("\n");
    }
    if (!h.n) nmzci_printf("  (the collection has no items)\n");
    nmzci_json_str("collection", name);
    nmzci_json_str("search", h.method);
    nmzci_json_int("k", h.k > 0 ? h.k : k);
    if (h.model_version >= 0) nmzci_json_int("model_version", h.model_version);
    if (h.search_ms >= 0) nmzci_json_num("search_ms", h.search_ms);
    hits_json(&h, "hits", h.n);
    nmzci_hits_free(&h);
    return 0;
}

/* ------------------------------------------------------------ the context of generate and chat (RAG) */

#define DEFAULT_ITEM "{text}\n\n"
#define DEFAULT_LAYOUT "{context}{question}"

void nmzci_rag_free(nmzci_rag *r) {
    if (!r) return;
    nmzci_hits_free(&r->hits);
    free(r->prompt);
    r->prompt = NULL;
    r->n_prompt = 0;
    r->used = 0;
}

int nmzci_rag_take(int *argc, char **argv, nmzci_rag *r) {
    int i, k;
    memset(r, 0, sizeof *r);
    r->hits.model_version = -1;
    for (i = 1; i < *argc; i++) {
        int is_k = !strcmp(argv[i], "--k"), is_w = !strcmp(argv[i], "--window"); /* (--window N: the numeric
                                                                                     * --context's synonym, round 6d) */
        if (!strcmp(argv[i], "--prompt-only")) {
            r->prompt_only = 1;
            for (k = i; k + 1 < *argc; k++) argv[k] = argv[k + 1];
            (*argc)--;
            i--;
            continue;
        }
        if (is_w && (i + 1 >= *argc || !nmzci_is_whole_number(argv[i + 1])))
            return nmzci_fail("--window needs a whole number of units, not '%s'", i + 1 < *argc ? argv[i + 1] : "");
        if (!is_k && !is_w && strcmp(argv[i], "--context")) continue;
        if (i + 1 >= *argc) return nmzci_fail("option %s needs a value", argv[i]);
        if (!is_k && nmzci_is_whole_number(argv[i + 1])) { /* --context N: a smaller window, as before */
            if (r->window) return nmzci_fail("give the smaller window once (--window N or --context N)%s", "");
            if (!nmzci_parse_int(argv[i + 1], 1, INT64_MAX, &r->window))
                return nmzci_fail(is_w ? "--window needs a positive whole number of units, not '%s'"
                                       : "--context needs a positive whole number of units, not '%s'", argv[i + 1]);
            r->window_opt = is_w ? "--window" : "--context"; /* (left in argv: generate reads it too) */
            i++;
            continue;
        }
        if (is_k && !nmzci_parse_int(argv[i + 1], 1, INT64_MAX, &r->k))
            return nmzci_fail("--k needs a whole number of items, 1 or more, not '%s'", argv[i + 1]);
        if (!is_k) {
            if (r->collection) return nmzci_fail("--context takes one collection%s", "");
            r->collection = argv[i + 1];
        }
        for (k = i; k + 2 < *argc; k++) argv[k] = argv[k + 2];
        *argc -= 2;
        i--;
    }
    if (r->k && !r->collection)
        return nmzci_fail_hint("--k is the number of items of --context COLLECTION%s", "",
                               "generate \"QUESTION\" --context NAME --k N");
    if (r->prompt_only && !r->collection)
        return nmzci_fail_hint("--prompt-only prints the prompt --context COLLECTION makes%s", "",
                               "generate \"QUESTION\" --context NAME --prompt-only");
    return 0;
}

int nmzci_rag_prompt_only(const nmzci_rag *r) {
    if (!nmzci_json_enabled()) {
        nmzci_put_text(r->prompt, r->n_prompt);
        nmzci_printf("\n");
    }
    nmzci_rag_json(r);
    nmzci_json_strn("prompt", r->prompt, r->n_prompt);
    return 0;
}

/* the model's context settings (unset: the defaults; k: client.conf's collections.context_k) */
static void rag_settings(const nmz_net *net, const char **item, const char **layout, int64_t *k) {
    *item = DEFAULT_ITEM;
    *layout = DEFAULT_LAYOUT;
    *k = nmzci_coll_setting(NMZCI_CONF_COLL_CONTEXT_K);
#ifdef NMZ_HAVE_COLLECTIONS
    if (net && nmz_net_context_item(net)) *item = nmz_net_context_item(net);
    if (net && nmz_net_context_layout(net)) *layout = nmz_net_context_layout(net);
    if (net && nmz_net_context_k(net) > 0) *k = nmz_net_context_k(net);
#else
    (void)net;
#endif
}

/* tmpl with its {name}s replaced (fn: a name's text, or 0: it stays as it is) appended to b */
typedef int (*rag_var_fn)(void *user, const char *name, size_t n, const char **v, size_t *vn);

static void expand(nmzci_sbuf *b, const char *tmpl, rag_var_fn fn, void *user) {
    const char *p = tmpl;
    while (*p) {
        const char *open = strchr(p, '{'), *close = open ? strchr(open + 1, '}') : NULL;
        const char *v;
        size_t vn;
        if (!open || !close) {
            nmzci_sbuf_put(b, p, strlen(p));
            return;
        }
        nmzci_sbuf_put(b, p, (size_t)(open - p));
        if (fn(user, open + 1, (size_t)(close - open - 1), &v, &vn)) {
            nmzci_sbuf_put(b, v, vn);
            p = close + 1;
        } else {
            nmzci_sbuf_put(b, open, 1); /* (not a name of the layout's: as it is) */
            p = open + 1;
        }
    }
}

typedef struct item_vars {
    const nmzci_hit *h;
    int64_t n;
    char num[32], score[32], id[32], line[32];
} item_vars;

static int item_var(void *user, const char *name, size_t n, const char **v, size_t *vn) {
    item_vars *x = (item_vars *)user;
#define IS(w) (n == sizeof w - 1 && !memcmp(name, w, n))
    if (IS("text")) { /* the item's text without its trailing line ends: "{text}\n\n" gives one blank line */
        *v = x->h->text ? x->h->text : "", *vn = x->h->text ? x->h->n_text : 0;
        while (*vn && ((*v)[*vn - 1] == '\n' || (*v)[*vn - 1] == '\r')) (*vn)--;
    }
    else if (IS("source")) *v = NMZCI_S(x->h->source), *vn = strlen(*v);
    else if (IS("n")) snprintf(x->num, sizeof x->num, "%" PRId64, x->n), *v = x->num, *vn = strlen(x->num);
    else if (IS("score")) snprintf(x->score, sizeof x->score, "%.3f", x->h->score), *v = x->score, *vn = strlen(x->score);
    else if (IS("id")) snprintf(x->id, sizeof x->id, "%" PRId64, x->h->id), *v = x->id, *vn = strlen(x->id);
    else if (IS("line")) snprintf(x->line, sizeof x->line, "%" PRId64, x->h->line), *v = x->line, *vn = strlen(x->line);
    else return 0;
    return 1;
}

typedef struct layout_vars {
    const char *context, *question;
    size_t n_context, n_question;
} layout_vars;

static int layout_var(void *user, const char *name, size_t n, const char **v, size_t *vn) {
    layout_vars *x = (layout_vars *)user;
    if (IS("context")) *v = x->context, *vn = x->n_context;
    else if (IS("question")) *v = x->question, *vn = x->n_question;
    else return 0;
    return 1;
#undef IS
}

/* the prompt of the first `used` hits and the question (malloc'd into r; 1 = out of memory) */
static int rag_compose(nmzci_rag *r, const char *item, const char *layout, const char *q, size_t nq, int64_t used) {
    nmzci_sbuf ctx, out;
    layout_vars lv;
    int64_t i;
    memset(&ctx, 0, sizeof ctx);
    memset(&out, 0, sizeof out);
    for (i = 0; i < used; i++) {
        item_vars iv;
        iv.h = &r->hits.h[i];
        iv.n = i + 1;
        expand(&ctx, item, item_var, &iv);
    }
    lv.context = ctx.p ? ctx.p : "";
    lv.n_context = ctx.n;
    lv.question = q;
    lv.n_question = nq;
    expand(&out, layout, layout_var, &lv);
    nmzci_sbuf_free(&ctx);
    free(r->prompt);
    r->prompt = out.p ? out.p : nmzci_strdup("");
    r->n_prompt = out.p ? out.n : 0;
    r->used = used;
    return r->prompt == NULL;
}

int nmzci_rag_build(nmzci_state *st, nmzci_rag *r, const nmz_net *net, const char *q, size_t nq, int64_t length,
                    int64_t fixed, int say) {
    const char *item, *layout;
    int64_t k, window = net ? nmz_net_context_length(net) : 0, used, room, i;
    if (r->window > 0 && (window <= 0 || r->window < window)) window = r->window; /* (--context N: the window used) */
    rag_settings(net, &item, &layout, &k);
    if (r->k > 0) k = r->k;
    nmzci_hits_free(&r->hits);
    if (nmzci_coll_query(st, r->collection, q, nq, k, 0, 1, &r->hits)) return 1;
    room = length < window / 3 ? length : window / 3; /* (the answer's room, as chat leaves it) */
    for (used = r->hits.n;; used--) { /* the farthest dropped first, until the rest fits */
        size_t units;
        if (rag_compose(r, item, layout, q, nq, used)) return oom();
        if (window <= 0 || used == 0) break;
        units = nmzci_count_units(net, r->prompt, r->n_prompt);
        if (units == (size_t)-1 || (int64_t)units + fixed + room <= window) break;
    }
    if (say && !nmzci_json_enabled()) {
        nmzci_printf("Context: %" PRId64 " item%s of collection %s (%s search)%s\n", used, used == 1 ? "" : "s",
                     r->collection, NMZCI_S(r->hits.method), used ? ":" : "");
        for (i = 0; i < used; i++) {
            char *w = where_of(&r->hits.h[i]);
            nmzci_printf("  %" PRId64 ". #%-7" PRId64 " %.4f  %s\n", i + 1, r->hits.h[i].id, r->hits.h[i].score, w ? w : "?");
            free(w);
        }
        if (used < r->hits.n) {
            nmzci_printf("  (dropped, the farthest first: they do not fit the window with the question and the "
                         "answer's room:");
            for (i = used; i < r->hits.n; i++) nmzci_printf(" #%" PRId64, r->hits.h[i].id);
            nmzci_printf(")\n");
        }
        nmzci_flush(NMZC_OUT);
    }
    return 0;
}

void nmzci_rag_json(const nmzci_rag *r) {
    int64_t i;
    nmzci_json_begin_obj("context");
    nmzci_json_str("collection", r->collection);
    nmzci_json_str("search", NMZCI_S(r->hits.method));
    hits_json(&r->hits, "items", r->used);
    nmzci_json_begin_arr("dropped");
    for (i = r->used; i < r->hits.n; i++) nmzci_json_int(NULL, r->hits.h[i].id);
    nmzci_json_end_arr();
    nmzci_json_end_obj();
}
