/* cmd_explore.c — a walk through a model's network (since 2.0.0's round 6c):
 *
 *   show stages                                      every stage: its number, name, neurons, what it reads, its lines
 *   show weights --stage S [--units A-B] [--inputs C-D | --tokens C-D]
 *                                                    a stage's weights and biases for a range of its neurons
 *   show values --text T [--pos P] --stage S [--units A-B]
 *                                                    the Input, Z and A of a stage's neurons at one token of a text
 *   (each with --file FILE.nmz: a model file read slice by slice, without loading it)
 *
 * and the same for a program (neuromz_client.h's nmzc_explore_*: NeuroMZ Lab's network explorer).
 *
 * Where the numbers come from: the session's model here (the library's nmz_net_stage*, on the model in memory); a
 * model file through the library's file reader (nmz_model_file_*: only the slice's bytes are read; a values pass loads
 * the whole net once); a server's model by models.stages, models.stage_weights and models.stage_values (capability
 * explore): the server sends only the slice asked for, never the model. The stages are read when the walk begins and
 * never change; a walk begun on a model that changed since (loaded again, trained, a new version on the server, its
 * file written again) is stale: every later call is refused, saying so (as nmzc_steps_*).
 *
 * The CLI numbers stages and neurons from 1 (as --layer and --unit do), token ids and positions from 0 (as tokenize
 * and trace's --pos); the calls of neuromz_client.h number everything from 0. */
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>

#include "ctx.h"
#include "neuromz_layer.h" /* a model of numbers' input shape */
#include "remote.h"
#include "remote_internal.h"

#define CAP_EXPLORE "explore" /* models.stages, models.stage_weights, models.stage_values (protocol 1.3, round 6c) */

enum { EX_NET = 1, EX_FILE, EX_REMOTE };

struct nmzc_explore {
    nmzc_ctx *ctx;
    int kind;             /* EX_* */
    nmzci_lock *flag;     /* (stale, read from any thread) */
    int stale;
    nmzc_stage *stages;   /* their names and activations: the object's own copies */
    int n_stages;
    int text;             /* the model reads text (a values pass takes one) */
    int64_t context;      /* here: the positions a pass reads (0: any) */
    /* EX_NET: the session's model as it was when the walk began */
    const nmz_net *net;
    uint64_t serial, changes;
    /* EX_FILE */
    nmz_model_file *file;
    nmz_net *loaded; /* the whole net, for values (loaded at the first) */
    int64_t keep;    /* (nmzc_explore_keep) the loaded net is kept after a pass while its weights take at most this, -1 always */
    char *path;
    long long size, mtime;
    /* EX_REMOTE */
    char *model, *revision;
    uint64_t rserial;
    /* the last values pass */
    char **labels;
    size_t n_labels;
    int64_t pos;
};

static const char *const k_links[] = {"none", "dense", "one_to_one", "kernel", "table"};

static int stale(nmzc_explore *e) {
    nmzci_lock_take(e->flag);
    e->stale = 1;
    nmzci_lock_give(e->flag);
    return nmzci_fail("the model changed since its network was opened (loaded again, trained, a new version, or its "
                      "file written again): open it again%s", "");
}

static int oom(void) { return nmzci_fail("out of memory%s", ""); }

static void labels_free(nmzc_explore *e) {
    size_t k;
    for (k = 0; k < e->n_labels; k++) free(e->labels[k]);
    free(e->labels);
    e->labels = NULL;
    e->n_labels = 0;
}

static void ex_free(nmzc_explore *e) {
    int s;
    if (!e) return;
    for (s = 0; s < e->n_stages; s++) {
        free((void *)e->stages[s].name);
        free((void *)e->stages[s].activation);
    }
    free(e->stages);
    labels_free(e);
    if (e->file) nmz_model_file_close(e->file);
    nmz_net_free(e->loaded);
    free(e->path);
    free(e->model);
    free(e->revision);
    if (e->flag) nmzci_lock_free(e->flag);
    free(e);
}

static nmzc_explore *ex_new(int kind) {
    nmzc_explore *e = calloc(1, sizeof *e);
    if (!e) return NULL;
    e->ctx = CX;
    e->kind = kind;
    e->pos = -1;
    e->keep = -1;
    if (!(e->flag = nmzci_lock_new())) {
        free(e);
        return NULL;
    }
    return e;
}

/* the stages of a net (here, a file's structure) copied into e */
static int stages_of(nmzc_explore *e, const nmz_net *net) {
    int n = nmz_net_stage_count(net), s;
    if (n <= 0) return nmzci_fail("this model has no layers yet: there is no network to walk through%s", "");
    if (!(e->stages = calloc((size_t)n, sizeof *e->stages))) return oom();
    for (s = 0; s < n; s++) {
        nmz_stage x;
        nmzc_stage *d = &e->stages[s];
        memset(&x, 0, sizeof x);
        if (nmz_net_stage(net, s, &x) != NMZ_OK) return nmzci_fail("%s", nmz_last_error());
        d->name = nmzci_strdup(x.name ? x.name : "");
        d->layer = x.layer;
        d->source = x.source;
        d->units = x.units;
        d->inputs = x.inputs;
        d->links = (int)x.links;
        d->kernel = x.kernel;
        d->has_bias = x.has_bias;
        d->has_values = x.has_values;
        d->activation = x.act_name ? nmzci_strdup(x.act_name) : NULL;
        e->n_stages = s + 1;
        if (!d->name || (x.act_name && !d->activation)) return oom();
    }
    e->text = nmz_net_is_sequence(net) && (nmz_net_vocab(net) || nmz_net_tokenizer(net));
    e->context = nmz_net_context_length(net);
    return 0;
}

/* ------------------------------------------------------------ a server's model */

/* the server walks its models' networks (capability explore), else a sentence that it is older */
static int need_explore(nmzci_state *st, const char *what) {
    nmzp_client *c;
    if (nmzci_fetch_caps(st)) return 1;
    c = nmzci_remote_client(st);
    if (c && c->connected && !nmzp_client_has(c, CAP_EXPLORE)) {
        nmzci_eprintf("error: %s runs %s, which is older than the network explorer: %s needs a newer server\nhint: update "
                      "the server, or walk a model file here (--profile local, or show ... --file FILE.nmz)\n",
                      nmzci_remote_where(st), nmzci_server_build(st), what);
        return 1;
    }
    return 0;
}

/* the model's stored revision in an answer ("": it gives none); a change since the walk began is stale */
static int check_revision(nmzc_explore *e, const nmzp_val *answer) {
    const nmzp_val *rv = nmzp_get(answer, "revision");
    char num[32], *now = NULL;
    if (rv && rv->type == NMZP_STR) now = nmzci_strdup(rv->s);
    else if (rv && rv->type == NMZP_INT) snprintf(num, sizeof num, "%lld", rv->i), now = nmzci_strdup(num);
    if (!now) return 0;
    if (e->revision && strcmp(now, e->revision)) {
        free(now);
        return stale(e);
    }
    if (!e->revision) e->revision = now;
    else free(now);
    return 0;
}

static int links_of(const char *s) {
    int k;
    for (k = 0; s && k < 5; k++)
        if (!strcmp(s, k_links[k])) return k;
    return NMZC_LINKS_NONE;
}

static int open_remote(nmzci_state *st, nmzc_explore *e, const char *what) {
    req r;
    reply rp;
    const nmzp_val *all;
    size_t k;
    if (!nmzci_need_model(st) || need_explore(st, what)) return 1;
    e->rserial = st->remote_serial;
    if (!(e->model = nmzci_strdup(NMZCI_S(st->remote.model)))) return oom();
    begin(&r, "models.stages");
    nmzp_mw_kstr(&r.w, "name", e->model);
    if (nmzci_remote_call(st, &r, &rp)) { /* (it closes the request's map) */
        nmzci_server_error(st, &rp); /* (the server's own words) */
        nmzci_reply_free(&rp);
        return 1;
    }
    check_revision(e, rp.v);
    all = nmzp_get(rp.v, "stages");
    if (!all || all->type != NMZP_ARRAY) {
        nmzci_reply_free(&rp);
        return nmzci_fail("the server's answer has no stages%s", "");
    }
    if (!all->n) {
        nmzci_reply_free(&rp);
        return nmzci_fail("this model has no layers yet: there is no network to walk through%s", "");
    }
    if (!(e->stages = calloc(all->n, sizeof *e->stages))) {
        nmzci_reply_free(&rp);
        return oom();
    }
    for (k = 0; k < all->n; k++) {
        const nmzp_val *x = all->items[k];
        nmzc_stage *d = &e->stages[k];
        long long v = 0;
        int b = 0;
        const char *act = nmzp_get_str(x, "activation");
        d->name = nmzci_strdup(nmzp_get_str(x, "name") ? nmzp_get_str(x, "name") : "");
        d->layer = nmzp_get_int(x, "layer", &v) ? (int)v : 0;
        d->source = nmzp_get_int(x, "source", &v) ? (int)v : -1;
        d->units = nmzp_get_int(x, "units", &v) ? v : 0;
        d->inputs = nmzp_get_int(x, "inputs", &v) ? v : 0;
        d->links = links_of(nmzp_get_str(x, "links"));
        d->kernel = nmzp_get_int(x, "kernel", &v) ? v : 0;
        d->has_bias = nmzp_get_bool(x, "bias", &b) && b;
        d->has_values = nmzp_get_bool(x, "values", &b) && b;
        d->activation = act ? nmzci_strdup(act) : NULL;
        e->n_stages = (int)k + 1;
        if (!d->name || (act && !d->activation)) {
            nmzci_reply_free(&rp);
            return oom();
        }
    }
    e->text = 1; /* (the server says when it is not: its own sentence) */
    nmzci_reply_free(&rp);
    return 0;
}

static int f32s(const nmzp_val *v, int64_t n, float *out, const char *what) {
    size_t len = 0;
    const void *b = nmzp_bin(v, &len);
    if (!out) return 0;
    if (!b || len != (size_t)n * 4)
        return nmzci_fail("the server's answer has not the %s asked for", what);
    if (n) nmzp_f32_read(b, (size_t)n, out);
    return 0;
}

static int weights_remote(nmzci_state *st, nmzc_explore *e, int s, int64_t from, int64_t count, int64_t in_from,
                          int64_t in_count, float *w, float *bias) {
    req r;
    reply rp;
    const nmzc_stage *g = &e->stages[s];
    int64_t kern = g->links == NMZC_LINKS_ONE_TO_ONE ? 1 : g->kernel, nw;
    int rc;
    if (!st->remote.active || st->remote_serial != e->rserial) return stale(e);
    if (!w && g->links != NMZC_LINKS_ONE_TO_ONE) in_from = in_count = 0; /* (the biases alone: no weights sent) */
    if (g->links == NMZC_LINKS_NONE) in_from = in_count = 0;
    nw = g->links == NMZC_LINKS_ONE_TO_ONE ? count : count * in_count * kern;
    begin(&r, "models.stage_weights");
    nmzp_mw_kstr(&r.w, "name", e->model);
    nmzp_mw_kint(&r.w, "stage", s);
    nmzci_req_size(st, &r, "the first neuron", from);
    nmzci_req_size(st, &r, "the neurons", count);
    nmzci_req_size(st, &r, "the first input", in_from);
    nmzci_req_size(st, &r, "the inputs", in_count);
    nmzp_mw_kint(&r.w, "from", from);
    nmzp_mw_kint(&r.w, "count", count);
    nmzp_mw_kint(&r.w, "in_from", in_from);
    nmzp_mw_kint(&r.w, "in_count", in_count);
    nmzp_mw_kbool(&r.w, "bias", bias != NULL);
    if (nmzci_remote_call(st, &r, &rp)) { /* (it closes the request's map) */
        nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp);
        return 1;
    }
    if (check_revision(e, rp.v)) {
        nmzci_reply_free(&rp);
        return 1;
    }
    rc = (w && g->links != NMZC_LINKS_NONE && f32s(nmzp_get(rp.v, "weights"), nw, w, "weights")) ||
         (bias && (g->has_bias || nmzp_get(rp.v, "bias")) && f32s(nmzp_get(rp.v, "bias"), count, bias, "biases"));
    if (!rc && bias && !g->has_bias && !nmzp_get(rp.v, "bias")) memset(bias, 0, (size_t)count * sizeof *bias);
    nmzci_reply_free(&rp);
    return rc;
}

/* what a values pass reads: a text (n bytes), or a sample's numbers (x, nx of them) */
typedef struct ex_input {
    const char *text;
    size_t n;
    const float *x;
    int64_t nx;
} ex_input;

/* (round 6d) the position a pass of a model of numbers reads at stage s for pos, as the library resolves it: a
 * vector has one position (every pos gives it), a sequence [T, F] T, a map [C, H, W] H·W (pos -1: the last). The
 * stage's layer's output tells; -1 when the net cannot (no such stage or layer) */
static int64_t numbers_pos(const nmz_net *net, int s, int64_t pos) {
    nmz_stage g;
    const nmz_layer *l;
    int64_t P = 1;
    if (!net || nmz_net_stage(net, s, &g) != NMZ_OK || !(l = nmz_net_layer((nmz_net *)net, g.layer))) return -1;
    if (l->out_rank == 2) P = l->out_shape[0];
    else if (l->out_rank >= 3) P = l->out_shape[l->out_rank - 2] * l->out_shape[l->out_rank - 1];
    if (P <= 1) return 0;
    return pos < 0 ? P - 1 : pos;
}

static int values_remote(nmzci_state *st, nmzc_explore *e, const ex_input *in, int64_t pos, nmzc_stage_ask *asks,
                         int n_asks) {
    req r;
    reply rp;
    const nmzp_val *vals, *lb;
    long long p = -1;
    int q;
    size_t k;
    if (!st->remote.active || st->remote_serial != e->rserial) return stale(e);
    begin(&r, "models.stage_values");
    nmzci_keep_alive_arg(st, &r.w);
    nmzp_mw_kstr(&r.w, "name", e->model);
    if (in->x) { /* a model of numbers: its sample, as float32 */
        unsigned char *le = malloc(in->nx ? (size_t)in->nx * 4 : 1);
        if (!le) {
            nmzp_buf_free(&r.b);
            return oom();
        }
        if (in->nx) nmzp_f32_write(in->x, (size_t)in->nx, le);
        nmzci_req_size(st, &r, "the inputs", in->nx);
        nmzp_mw_kbin(&r.w, "inputs", le, (size_t)in->nx * 4);
        free(le);
    } else {
        if (nmzp_utf8_valid(in->text, in->n)) {
            nmzp_mw_key(&r.w, "text");
            nmzp_mw_strn(&r.w, in->text, in->n);
        } else {
            nmzp_mw_kbin(&r.w, "text", in->text, in->n); /* (bytes that are no UTF-8: a byte-level model reads them) */
        }
        nmzp_mw_kbool(&r.w, "special", 1); /* (a special token's text is that token, as here: NMZ_TOKENIZE_SPECIAL) */
    }
    nmzci_req_size(st, &r, "--pos", pos < 0 ? 0 : pos);
    nmzp_mw_kint(&r.w, "pos", pos);
    nmzp_mw_key(&r.w, "asks");
    nmzp_mw_arr(&r.w);
    for (q = 0; q < n_asks; q++) {
        nmzp_mw_map(&r.w);
        nmzp_mw_kint(&r.w, "stage", asks[q].stage);
        nmzci_req_size(st, &r, "the first neuron", asks[q].from);
        nmzci_req_size(st, &r, "the neurons", asks[q].count);
        nmzp_mw_kint(&r.w, "from", asks[q].from);
        nmzp_mw_kint(&r.w, "count", asks[q].count);
        nmzp_mw_end_map(&r.w);
    }
    nmzp_mw_end_arr(&r.w);
    nmzci_device_arg(st, &r.w);
    if (nmzci_remote_call(st, &r, &rp)) { /* (it closes the request's map) */
        nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp);
        return 1;
    }
    if (check_revision(e, rp.v)) {
        nmzci_reply_free(&rp);
        return 1;
    }
    vals = nmzp_get(rp.v, "values");
    lb = nmzp_get(rp.v, "labels");
    if (!vals || vals->type != NMZP_ARRAY || (int64_t)vals->n != n_asks || (!in->x && (!lb || lb->type != NMZP_ARRAY))) {
        nmzci_reply_free(&rp);
        return nmzci_fail("the server's answer has not the values asked for%s", "");
    }
    for (q = 0; q < n_asks; q++) {
        const nmzp_val *x = vals->items[q];
        if (f32s(nmzp_get(x, "input"), asks[q].count, asks[q].input, "values") ||
            f32s(nmzp_get(x, "z"), asks[q].count, asks[q].z, "values") ||
            f32s(nmzp_get(x, "a"), asks[q].count, asks[q].a, "values")) {
            nmzci_reply_free(&rp);
            return 1;
        }
    }
    labels_free(e);
    if (lb && lb->type == NMZP_ARRAY && lb->n && !(e->labels = calloc(lb->n, sizeof *e->labels))) {
        nmzci_reply_free(&rp);
        return oom();
    }
    for (k = 0; lb && lb->type == NMZP_ARRAY && k < lb->n; k++) {
        const nmzp_val *x = lb->items[k];
        e->labels[k] = nmzci_strdup(x && x->type == NMZP_STR && x->s ? x->s : "?");
        e->n_labels = k + 1;
        if (!e->labels[k]) {
            nmzci_reply_free(&rp);
            return oom();
        }
    }
    e->pos = nmzp_get_int(rp.v, "pos", &p) ? p : pos < 0 && !in->x ? (int64_t)e->n_labels - 1 : pos;
    nmzci_reply_free(&rp);
    if (in->x && n_asks > 0 && e->pos < 0) { /* (round 6d) a server before it echoed pos -1 as -1: resolved here from
                                               * the model's structure, as the library resolves it */
        int64_t rq = -1;
        if (!nmzci_fetch(st)) rq = numbers_pos(st->net, asks[0].stage, pos);
        if (rq >= 0) e->pos = rq;
    }
    return 0;
}

/* ------------------------------------------------------------ here: the session's model, a file */

static int file_changed(const nmzc_explore *e) {
    long long size = 0, mtime = 0;
    return nmzci_file_stamp(e->path, &size, &mtime) != 0 || size != e->size || mtime != e->mtime;
}

/* the net in memory, the walk fresh: NULL (said) when it is stale */
static nmz_net *here_net(nmzci_state *st, nmzc_explore *e, int for_values) {
    if (e->kind == EX_NET) {
        if (st->remote.active || !st->net || st->net != e->net || st->net_serial != e->serial ||
            st->net_changes != e->changes)
            return stale(e), NULL;
        return st->net;
    }
    if (file_changed(e)) return stale(e), NULL;
    if (!for_values) return nmz_model_file_net(e->file);
    if (!e->loaded && nmz_net_load(&e->loaded, e->path) != NMZ_OK) { /* (the memory check's sentence, say) */
        e->loaded = NULL;
        nmzci_fail("the values of a pass need the whole model in memory: %s", nmz_last_error());
        return NULL;
    }
    return e->loaded;
}

static int open_net(nmzci_state *st, nmzc_explore *e) {
    if (!nmzci_need_net(st)) return 1;
    e->net = st->net;
    e->serial = st->net_serial;
    e->changes = st->net_changes;
    return stages_of(e, st->net);
}

static int open_file(nmzc_explore *e, const char *path) {
    if (!nmzci_file_exists(path)) return nmzci_fail_file("the model file", path);
    if (!(e->path = nmzci_strdup(path))) return oom();
    if (nmzci_file_stamp(path, &e->size, &e->mtime) != 0) return nmzci_fail_file("the model file", path);
    if (nmz_model_file_open(path, &e->file) != NMZ_OK) {
        e->file = NULL;
        return nmzci_fail("%s", nmz_last_error());
    }
    return stages_of(e, nmz_model_file_net(e->file));
}

/* a sample of a model of numbers as the net reads it: [1, its first layer's input shape] */
static int sample_of(const nmz_net *net, const float *x, int64_t nx, nmz_tensor *t) {
    int64_t shape[NMZ_MAX_RANK];
    int i;
    nmz_layer *l0 = nmz_net_layer((nmz_net *)net, 0);
    char num[48];
    if (!l0 || nx != nmz_net_input_size(net)) {
        snprintf(num, sizeof num, "%" PRId64, nmz_net_input_size(net));
        return nmzci_fail("the model reads %s numbers a sample: give as many", num);
    }
    shape[0] = 1;
    for (i = 0; i < l0->in_rank && i + 1 < NMZ_MAX_RANK; i++) shape[i + 1] = l0->in_shape[i];
    if (nmz_tensor_init(t, i + 1, shape) != NMZ_OK) return nmzci_fail("%s", nmz_last_error());
    memcpy(t->data, x, (size_t)nx * sizeof *x);
    return 0;
}

static int values_here(nmzci_state *st, nmzc_explore *e, const ex_input *in, int64_t pos, nmzc_stage_ask *asks,
                       int n_asks) {
    nmz_net *net = here_net(st, e, 1);
    nmz_unit_span *sp = NULL;
    nmz_stage_ask *la;
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    int64_t cnt = 0, k, resolved = -1;
    int *ids = NULL, ascii = nmzci_print_is_ascii(), q;
    nmz_status rc;
    if (!net) return 1;
    if (!e->text && !in->x)
        return nmzci_fail("this model does not read text: its values are read with a sample's numbers (show values X1 "
                          "... Xn --stage S)%s", "");
    if (e->text && in->x) return nmzci_fail("a text model's values are read with a text (--text T)%s", "");
    if (nmzci_device_apply(st)) return 1;
    if (e->kind == EX_NET) nmzci_gen_session_drop(st); /* (the generation's cache is the net's state) */
    if (in->x) {
        if (sample_of(net, in->x, in->nx, &x)) return 1;
    } else {
        if (in->n && nmz_net_tokenize(net, in->text, in->n, NMZ_TOKENIZE_SPECIAL, &sp, &cnt) != NMZ_OK)
            return nmzci_fail("%s", nmz_last_error()); /* (a character the model does not know: the library's words) */
        if (cnt == 0) { /* an empty text begins after the model's end of a text, as a server's and generate begin */
            int id = nmz_net_end_unit(net);
            free(sp);
            sp = NULL;
            if (id < 0)
                return nmzci_fail("the text gives the model nothing to read, and it has no end of a text to begin from: "
                                  "give a text%s", "");
            if (!(ids = malloc(sizeof *ids))) return oom();
            ids[0] = id;
            cnt = 1;
        } else if ((ids = malloc((size_t)cnt * sizeof *ids)) != NULL) {
            for (k = 0; k < cnt; k++) ids[k] = sp[k].id;
        }
        free(sp);
        if (!ids) return oom();
    }
    la = calloc((size_t)(n_asks ? n_asks : 1), sizeof *la);
    if (!la) {
        free(ids);
        nmz_tensor_free(&x);
        return oom();
    }
    for (q = 0; q < n_asks; q++) {
        la[q].stage = asks[q].stage;
        la[q].from = asks[q].from;
        la[q].count = asks[q].count;
        la[q].input = asks[q].input;
        la[q].z = asks[q].z;
        la[q].a = asks[q].a;
    }
#ifdef NMZ_HAVE_COLLECTIONS /* (round 6d's library: the position each ask was read at) */
    {
        int64_t *at = calloc((size_t)n_asks + 1, sizeof *at);
        rc = at ? nmz_net_stage_values_at(net, in->x ? NULL : ids, cnt, in->x ? &x : NULL, pos, la, n_asks, at)
                : nmz_net_stage_values(net, in->x ? NULL : ids, cnt, in->x ? &x : NULL, pos, la, n_asks);
        resolved = at && n_asks > 0 ? at[0] : -1; /* (no memory for it: the position given, as before) */
        free(at);
    }
#else
    rc = nmz_net_stage_values(net, in->x ? NULL : ids, cnt, in->x ? &x : NULL, pos, la, n_asks);
    resolved = in->x && n_asks > 0 ? numbers_pos(net, asks[0].stage, pos) : -1;
#endif
    free(la);
    nmz_tensor_free(&x);
    if (rc != NMZ_OK) {
        free(ids);
        return nmzci_fail("%s", nmz_last_error()); /* (a position outside the text, the memory check: its sentence) */
    }
    labels_free(e);
    if (in->x) { /* (round 6d: it was 0 for pos -1 at any stage, and pos itself on a vector's one position) */
        e->pos = resolved >= 0 ? resolved : pos < 0 ? 0 : pos;
        return 0;
    }
    if (!(e->labels = calloc((size_t)cnt, sizeof *e->labels))) {
        free(ids);
        return oom();
    }
    for (k = 0; k < cnt; k++) {
        size_t ln = nmz_net_unit_label_size(net, ids[k], ascii);
        char *l = malloc(ln ? ln : 1);
        if (!l) {
            free(ids);
            return oom();
        }
        nmz_net_unit_label(net, ids[k], ascii, l, ln ? ln : 1);
        e->labels[k] = l;
        e->n_labels = (size_t)k + 1;
    }
    e->pos = pos < 0 ? cnt - 1 : pos;
    free(ids);
    return 0;
}

/* ------------------------------------------------------------ the calls, checked */

static int ex_open(nmzci_state *st, const char *file, const char *what, nmzc_explore **out) {
    nmzc_explore *e = ex_new(file ? EX_FILE : st->remote.active ? EX_REMOTE : EX_NET);
    int rc;
    *out = NULL;
    if (!e) return oom();
    rc = e->kind == EX_FILE ? open_file(e, file) : e->kind == EX_REMOTE ? open_remote(st, e, what) : open_net(st, e);
    if (rc) {
        ex_free(e);
        return 1;
    }
    *out = e;
    return 0;
}

static int check_stage(const nmzc_explore *e, int s) {
    char num[24];
    if (s >= 0 && s < e->n_stages) return 0;
    snprintf(num, sizeof num, "%d", s);
    return nmzci_fail("there is no stage %s in this network", num);
}

static int ex_weights(nmzci_state *st, nmzc_explore *e, int s, int64_t from, int64_t count, int64_t in_from,
                      int64_t in_count, float *w, float *bias) {
    nmz_status rc;
    if (e->stale) return stale(e);
    if (check_stage(e, s)) return 1;
    if (e->kind == EX_REMOTE) return weights_remote(st, e, s, from, count, in_from, in_count, w, bias);
    {
        nmz_net *net = e->kind == EX_NET ? here_net(st, e, 0) : NULL;
        if (e->kind == EX_NET && !net) return 1;
        if (e->kind == EX_FILE && file_changed(e)) return stale(e);
        if (e->stages[s].links == NMZC_LINKS_NONE) w = NULL;
        rc = e->kind == EX_NET ? nmz_net_stage_weights(net, s, from, count, in_from, in_count, w, bias)
                               : nmz_model_file_stage_weights(e->file, s, from, count, in_from, in_count, w, bias);
    }
    return rc == NMZ_OK ? 0 : nmzci_fail("%s", nmz_last_error());
}

static int ex_values(nmzci_state *st, nmzc_explore *e, const ex_input *in, int64_t pos, nmzc_stage_ask *asks,
                     int n_asks) {
    int q;
    if (e->stale) return stale(e);
    if (pos < -1) return nmzci_fail("a position is 0 or more (-1: the last)%s", "");
    for (q = 0; q < n_asks; q++) {
        if (check_stage(e, asks[q].stage)) return 1;
        if (!e->stages[asks[q].stage].has_values)
            return nmzci_fail("stage '%s' has no values of its own to read (see `show stages`)",
                              e->stages[asks[q].stage].name);
    }
    return e->kind == EX_REMOTE ? values_remote(st, e, in, pos, asks, n_asks) : values_here(st, e, in, pos, asks, n_asks);
}

/* ------------------------------------------------------------ show stages, show weights --stage, show values */

static int64_t min64(int64_t a, int64_t b) { return a < b ? a : b; }

static int width_of(const char *s) { /* (characters of a UTF-8 text) */
    int w = 0;
    for (; *s; s++) w += ((unsigned char)*s & 0xC0) != 0x80;
    return w;
}

static void pad(const char *s, int w) {
    int k = width_of(s);
    nmzci_printf("%s", s);
    for (; k < w; k++) nmzci_putchar(' ');
}

/* a stage named on the command line: its number from 1, or its name (as `show stages` writes it; the dot · may be
 * written . and the case is not minded); -1 said when there is none */
static int stage_arg(const nmzc_explore *e, const char *v) {
    int64_t n;
    int s;
    if (nmzci_parse_int(v, 1, e->n_stages, &n)) return (int)n - 1;
    for (s = 0; s < e->n_stages; s++)
        if (!strcmp(e->stages[s].name, v)) return s;
    for (s = 0; s < e->n_stages; s++) { /* the same name typed more loosely */
        const char *a = e->stages[s].name, *b = v;
        while (*a && *b) {
            int ca, cb;
            if (!strncmp(a, "\xc2\xb7", 2)) ca = '.', a += 2;
            else ca = (unsigned char)*a++;
            cb = (unsigned char)*b++;
            if (ca >= 'A' && ca <= 'Z') ca += 32;
            if (cb >= 'A' && cb <= 'Z') cb += 32;
            if (ca != cb) break;
        }
        if (!*a && !*b) return s;
    }
    if (v[0] >= '0' && v[0] <= '9') {
        char *m = nmzci_aprintf("--stage %s: this network has stages 1 to %d (see `show stages`)", v, e->n_stages);
        nmzci_fail("%s", m ? m : "--stage: no such stage");
        free(m);
    } else {
        nmzci_fail_hint("--stage '%s': this network has no stage of that name", v,
                        "`show stages` lists them; give a stage's number or its name in quotes");
    }
    return -1;
}

/* a range A-B (or N) of `of` numbered from `base`, inclusive: [*from, *from+*count) from 0; 1 = said */
static int range_arg(const char *opt, const char *v, int64_t of, int base, int64_t *from, int64_t *count) {
    const char *dash = strchr(v, '-');
    int64_t a = 0, b = 0;
    char *first = NULL;
    int ok;
    if (dash && dash != v) {
        first = malloc((size_t)(dash - v) + 1);
        if (!first) return oom();
        memcpy(first, v, (size_t)(dash - v));
        first[dash - v] = '\0';
        ok = nmzci_parse_int(first, base, INT64_MAX, &a) && nmzci_parse_int(dash + 1, base, INT64_MAX, &b) && a <= b;
        free(first);
    } else {
        ok = nmzci_parse_int(v, base, INT64_MAX, &a);
        b = a;
    }
    if (!ok || b - base >= of) {
        char *m = nmzci_aprintf("%s %s: give a range A-B (or one number) of %" PRId64 " to %" PRId64, opt, v,
                                (int64_t)base, of - 1 + base);
        nmzci_fail("%s", m ? m : opt);
        free(m);
        return 1;
    }
    *from = a - base;
    *count = b - a + 1;
    return 0;
}

static const char *links_text(int links) {
    switch (links) {
    case NMZC_LINKS_DENSE: return "dense";
    case NMZC_LINKS_ONE_TO_ONE: return "one-to-one";
    case NMZC_LINKS_KERNEL: return "kernel";
    case NMZC_LINKS_TABLE: return "table";
    default: return "none";
    }
}

static void json_stage(const nmzc_explore *e, int s) {
    const nmzc_stage *g = &e->stages[s];
    nmzci_json_int("stage", s + 1);
    nmzci_json_str("name", g->name);
    nmzci_json_int("layer", g->layer);
    nmzci_json_int("source", g->source + 1); /* (0: the net's input) */
    nmzci_json_int("units", g->units);
    nmzci_json_int("inputs", g->inputs);
    nmzci_json_str("links", k_links[g->links >= 0 && g->links < 5 ? g->links : 0]); /* (the protocol's words) */
    nmzci_json_int("kernel", g->kernel);
    nmzci_json_bool("bias", g->has_bias);
    nmzci_json_bool("values", g->has_values);
    if (g->activation) nmzci_json_str("activation", g->activation);
    else nmzci_json_null("activation");
}

/* "stage 6 of 14: block 1 · attention q" and what its lines are */
static void stage_heading(const nmzc_explore *e, int s) {
    const nmzc_stage *g = &e->stages[s];
    char src[64];
    const char *srcname = g->source >= 0 && g->source < e->n_stages ? e->stages[g->source].name : NULL;
    if (srcname) snprintf(src, sizeof src, "stage %d", g->source + 1);
    nmzci_printf("Stage %d of %d: %s\n", s + 1, e->n_stages, g->name);
    nmzci_printf("  %" PRId64 " neuron%s", g->units, g->units == 1 ? "" : "s");
    switch (g->links) {
    case NMZC_LINKS_DENSE:
        nmzci_printf(", each reading all %" PRId64 " of %s%s%s%s", g->inputs, srcname ? src : "the net's inputs",
                     srcname ? " (" : "", srcname ? srcname : "", srcname ? ")" : "");
        break;
    case NMZC_LINKS_ONE_TO_ONE:
        nmzci_printf(", each reading its own neuron of %s%s%s%s through one weight", srcname ? src : "the net's inputs",
                     srcname ? " (" : "", srcname ? srcname : "", srcname ? ")" : "");
        break;
    case NMZC_LINKS_KERNEL:
        nmzci_printf(" (filters), each reading all %" PRId64 " channels of %s%s%s%s through a kernel of %" PRId64
                     " numbers", g->inputs, srcname ? src : "the net's input", srcname ? " (" : "", srcname ? srcname : "",
                     srcname ? ")" : "", g->kernel);
        break;
    case NMZC_LINKS_TABLE:
        nmzci_printf(", a row of a table for each of the %" PRId64 " tokens of the vocabulary", g->inputs);
        break;
    default:
        nmzci_printf(" reading %s%s%s%s, with no weights of their own", srcname ? src : "the net's input",
                     srcname ? " (" : "", srcname ? srcname : "", srcname ? ")" : "");
    }
    nmzci_printf("%s", g->has_bias ? "; with biases" : "");
    if (g->activation) nmzci_printf("; A = %s(Z)", g->activation);
    nmzci_printf("\n");
}

static int show_stages(nmzc_explore *e) {
    int s, wn = 5;
    for (s = 0; s < e->n_stages; s++)
        if (width_of(e->stages[s].name) > wn) wn = width_of(e->stages[s].name);
    nmzci_printf("The network in %d stage%s%s (`show weights --stage S` prints a stage's weights, `show values ... "
                 "--stage S` its neurons' values):\n", e->n_stages, e->n_stages == 1 ? "" : "s",
                 e->text ? ", a neuron for each position of the text" : "");
    nmzci_printf("  %5s  ", "#");
    pad("stage", wn);
    nmzci_printf("  %10s  %-6s  %10s  %-10s  %-4s  %-6s  %s\n", "neurons", "reads", "inputs", "lines", "bias", "values",
                 "A");
    nmzci_json_begin_arr("stages");
    for (s = 0; s < e->n_stages; s++) {
        const nmzc_stage *g = &e->stages[s];
        char rd[24];
        if (g->source >= 0) snprintf(rd, sizeof rd, "%d", g->source + 1);
        else snprintf(rd, sizeof rd, "input");
        nmzci_printf("  %5d  ", s + 1);
        pad(g->name, wn);
        nmzci_printf("  %10" PRId64 "  %-6s  %10" PRId64 "  %-10s  %-4s  %-6s  %s\n", g->units, rd, g->inputs,
                     links_text(g->links), g->has_bias ? "yes" : "no", g->has_values ? "yes" : "no",
                     g->activation ? g->activation : "-");
        nmzci_json_begin_obj(NULL);
        json_stage(e, s);
        nmzci_json_end_obj();
    }
    nmzci_json_end_arr();
    return 0;
}

static void json_range(const char *k, int64_t from, int64_t count, int base) {
    nmzci_json_begin_arr(k);
    nmzci_json_int(NULL, from + base);
    nmzci_json_int(NULL, from + count - 1 + base);
    nmzci_json_end_arr();
}

static void cell(float v) { nmzci_printf(" %12.6g", (double)v); }

static int show_weights(nmzci_state *st, nmzc_explore *e, int s, const char *units, const char *inputs,
                        const char *tokens) {
    const nmzc_stage *g = &e->stages[s];
    int full = nmzci_full(), table = g->links == NMZC_LINKS_TABLE, one = g->links == NMZC_LINKS_ONE_TO_ONE;
    int none = g->links == NMZC_LINKS_NONE;
    int64_t from = 0, count = min64(g->units, full ? g->units : 12), in_from = 0, in_count = 0, kern, j, i, k;
    float *w = NULL, *bias = NULL;
    size_t nw;
    if (table && inputs)
        return nmzci_fail_hint("--inputs: stage '%s' reads the vocabulary", g->name,
                               "give --tokens A-B: the tokens' ids, from 0, as `tokenize` shows them");
    if (!table && tokens)
        return nmzci_fail_hint("--tokens: stage '%s' does not read the vocabulary", g->name,
                               "--inputs C-D: the neurons it reads, from 1");
    if ((one || none) && (inputs || tokens))
        return nmzci_fail("--inputs: each neuron of stage '%s' reads only its own input: give --units alone", g->name);
    if (units && range_arg("--units", units, g->units, 1, &from, &count)) return 1;
    if (one) in_from = from, in_count = count;
    else if (!none) {
        in_count = min64(g->inputs, full ? g->inputs : 12);
        if (inputs && range_arg("--inputs", inputs, g->inputs, 1, &in_from, &in_count)) return 1;
        if (tokens && range_arg("--tokens", tokens, g->inputs, 0, &in_from, &in_count)) return 1;
    }
    kern = one ? 1 : g->kernel > 0 ? g->kernel : 1;
    nw = none ? 0 : one ? (size_t)count : (size_t)count * (size_t)in_count * (size_t)kern;
    if ((nw && !(w = malloc(nw * sizeof *w))) || !(bias = malloc((size_t)(count ? count : 1) * sizeof *bias))) {
        free(w);
        return oom();
    }
    if (ex_weights(st, e, s, from, count, in_from, in_count, w, bias)) {
        free(w);
        free(bias);
        return 1;
    }
    stage_heading(e, s);
    nmzci_json_int("stage", s + 1);
    nmzci_json_str("name", g->name);
    nmzci_json_str("links", k_links[g->links >= 0 && g->links < 5 ? g->links : 0]);
    nmzci_json_int("kernel", none ? 0 : kern);
    json_range("units", from, count, 1);
    if (table) json_range("tokens", in_from, in_count, 0);
    else if (!none && !one) json_range("inputs", in_from, in_count, 1);
    if (g->has_bias) nmzci_json_floats("bias", bias, count);
    if (!none) {
        nmzci_json_begin_arr("weights");
        for (j = 0; j < count; j++) {
            if (one) nmzci_json_float(NULL, w[j]);
            else nmzci_json_floats(NULL, w + (size_t)j * (size_t)in_count * (size_t)kern, in_count * kern);
        }
        nmzci_json_end_arr();
    }
    nmzci_printf("  neurons %" PRId64 "-%" PRId64 " of %" PRId64, from + 1, from + count, g->units);
    if (table) nmzci_printf(", tokens %" PRId64 "-%" PRId64 " of the %" PRId64 " (ids)", in_from, in_from + in_count - 1,
                            g->inputs);
    else if (!none && !one) nmzci_printf(", inputs %" PRId64 "-%" PRId64 " of %" PRId64, in_from + 1, in_from + in_count,
                                         g->inputs);
    if (!full && ((!units && count < g->units) || (!one && !none && !inputs && !tokens && in_count < g->inputs)))
        nmzci_printf(" (--units A-B%s, --full: all)", table ? ", --tokens A-B" : one || none ? "" : ", --inputs C-D");
    nmzci_printf("\n");
    if (none) {
        if (g->has_bias) {
            nmzci_printf("  %8s %12s\n", "neuron", "bias");
            for (j = 0; j < count; j++) {
                nmzci_printf("  %8" PRId64, from + j + 1);
                cell(bias[j]);
                nmzci_printf("\n");
            }
        } else {
            nmzci_printf("  (no weights: it reads %s as it is)\n", g->source >= 0 ? "its source" : "the net's input");
        }
    } else if (one) {
        nmzci_printf("  %8s %12s %12s\n", "neuron", "weight", g->has_bias ? "bias" : "");
        for (j = 0; j < count; j++) {
            nmzci_printf("  %8" PRId64, from + j + 1);
            cell(w[j]);
            if (g->has_bias) cell(bias[j]);
            nmzci_printf("\n");
        }
    } else if (g->links == NMZC_LINKS_KERNEL) { /* a filter a block: its bias, then a kernel a line */
        for (j = 0; j < count; j++) {
            nmzci_printf("  neuron %" PRId64, from + j + 1);
            if (g->has_bias) nmzci_printf("  bias %.6g", (double)bias[j]);
            nmzci_printf("\n");
            for (i = 0; i < in_count; i++) {
                nmzci_printf("    in %-6" PRId64, in_from + i + 1);
                for (k = 0; k < kern; k++) cell(w[((size_t)j * (size_t)in_count + (size_t)i) * (size_t)kern + (size_t)k]);
                nmzci_printf("\n");
            }
        }
    } else { /* a neuron a row, an input (a token) a column */
        nmzci_printf("  %8s", "neuron");
        if (g->has_bias) nmzci_printf(" %12s", "bias");
        for (i = 0; i < in_count; i++) {
            char h[32];
            snprintf(h, sizeof h, "%s %" PRId64, table ? "id" : "in", table ? in_from + i : in_from + i + 1);
            nmzci_printf(" %12s", h);
        }
        nmzci_printf("\n");
        for (j = 0; j < count; j++) {
            nmzci_printf("  %8" PRId64, from + j + 1);
            if (g->has_bias) cell(bias[j]);
            for (i = 0; i < in_count; i++) cell(w[(size_t)j * (size_t)in_count + (size_t)i]);
            nmzci_printf("\n");
        }
    }
    free(w);
    free(bias);
    return 0;
}

/* --ascii: a name's · as ., a label's ⏎ and ␣ as \n and ' ' (as the library writes its own labels then), in place (each
 * is no longer than what it replaces) */
static void ascii_in_place(char *t) {
    char *o = t;
    while (*t) {
        if (!strncmp(t, "\xc2\xb7", 2)) *o++ = '.', t += 2; /* · */
        else if (!strncmp(t, "\xe2\x8f\x8e", 3)) *o++ = '\\', *o++ = 'n', t += 3; /* ⏎ */
        else if (!strncmp(t, "\xe2\x90\xa3", 3)) *o++ = '\'', *o++ = ' ', *o++ = '\'', t += 3; /* ␣ */
        else *o++ = *t++;
    }
    *o = '\0';
}

static int show_values(nmzci_state *st, nmzc_explore *e, int s, const char *units, const ex_input *in, int64_t pos) {
    const nmzc_stage *g = &e->stages[s];
    const char *text = in->text;
    nmzc_stage_ask ask;
    int64_t from = 0, count = min64(g->units, nmzci_full() ? g->units : 12), j;
    size_t k;
    if (units && range_arg("--units", units, g->units, 1, &from, &count)) return 1;
    memset(&ask, 0, sizeof ask);
    ask.stage = s;
    ask.from = from;
    ask.count = count;
    ask.input = malloc((size_t)(count ? count : 1) * sizeof(float));
    ask.z = malloc((size_t)(count ? count : 1) * sizeof(float));
    ask.a = malloc((size_t)(count ? count : 1) * sizeof(float));
    if (!ask.input || !ask.z || !ask.a) {
        free(ask.input), free(ask.z), free(ask.a);
        return oom();
    }
    if (ex_values(st, e, in, pos, &ask, 1)) {
        free(ask.input), free(ask.z), free(ask.a);
        return 1;
    }
    if (nmzci_print_is_ascii()) /* (a server's labels: ⏎ and ␣ as --ascii writes them here) */
        for (k = 0; k < e->n_labels; k++) ascii_in_place(e->labels[k]);
    if (in->x) {
        nmzci_printf("The sample's %" PRId64 " number%s", in->nx, in->nx == 1 ? "" : "s");
        if (pos >= 0) nmzci_printf(", at the stage's position %" PRId64 " (from 0)", e->pos);
        nmzci_printf("\n");
    } else {
        nmzci_printf("The text in %zu token%s:", e->n_labels, e->n_labels == 1 ? "" : "s");
        for (k = 0; k < e->n_labels; k++) nmzci_printf(" %s", e->labels[k]);
        nmzci_printf("\n  at position %" PRId64 " (from 0): %s\n", e->pos,
                     e->pos >= 0 && (size_t)e->pos < e->n_labels ? e->labels[e->pos] : "?");
    }
    stage_heading(e, s);
    nmzci_printf("  neurons %" PRId64 "-%" PRId64 " of %" PRId64 "%s\n", from + 1, from + count, g->units,
                 !units && !nmzci_full() && count < g->units ? " (--units A-B, --full: all)" : "");
    nmzci_printf("  %8s %12s %12s %12s\n", "neuron", "input", "z", "a");
    for (j = 0; j < count; j++) {
        nmzci_printf("  %8" PRId64, from + j + 1);
        cell(ask.input[j]);
        cell(ask.z[j]);
        cell(ask.a[j]);
        nmzci_printf("\n");
    }
    if (in->x) {
        nmzci_json_floats("inputs", in->x, in->nx);
    } else {
        nmzci_json_strn("text", text, in->n);
        nmzci_json_begin_arr("tokens");
        for (k = 0; k < e->n_labels; k++) nmzci_json_str(NULL, e->labels[k]);
        nmzci_json_end_arr();
    }
    nmzci_json_int("pos", e->pos);
    nmzci_json_int("stage", s + 1);
    nmzci_json_str("name", g->name);
    if (g->activation) nmzci_json_str("activation", g->activation);
    else nmzci_json_null("activation");
    json_range("units", from, count, 1);
    nmzci_json_floats("input", ask.input, count);
    nmzci_json_floats("z", ask.z, count);
    nmzci_json_floats("a", ask.a, count);
    free(ask.input), free(ask.z), free(ask.a);
    return 0;
}

int nmzci_is_explore_view(int argc, char **argv) {
    int i;
    if (argc < 2) return 0;
    if (!strcmp(argv[1], "stages") || !strcmp(argv[1], "values")) return 1;
    if (strcmp(argv[1], "weights")) return 0;
    for (i = 2; i < argc; i++)
        if (!strcmp(argv[i], "--stage")) return 1;
    return 0;
}

static int explore_view(nmzci_state *st, const char *view, const char *stage, const char *units, const char *inputs,
                        const char *tokens, const char *text, const char *posv, const char *file, const float *xs,
                        int64_t nx);

/* show stages | show weights --stage S ... | show values --text T ... (nmzci_is_explore_view): here or on a server */
int nmzci_show_explore(nmzci_state *st, int argc, char **argv) {
    const char *view = argv[1], *stage = NULL, *units = NULL, *inputs = NULL, *tokens = NULL, *text = NULL, *file = NULL;
    const char *posv = NULL;
    int64_t nx = 0;
    int i, rc;
    float *xs = NULL;
    for (i = 2; i < argc; i++) {
        const char *a = argv[i], **dst = NULL;
        double d;
        if (!strcmp(view, "values") && (a[0] != '-' || a[1] != '-') && nmzci_parse_double(a, &d)) { /* X1 ... Xn */
            float *g = realloc(xs, (size_t)(nx + 1) * sizeof *g);
            if (!g) {
                free(xs);
                return oom();
            }
            xs = g;
            xs[nx++] = (float)d;
            continue;
        }
        if (!strcmp(a, "--stage")) dst = &stage;
        else if (!strcmp(a, "--units")) dst = &units;
        else if (!strcmp(a, "--inputs")) dst = &inputs;
        else if (!strcmp(a, "--tokens")) dst = &tokens;
        else if (!strcmp(a, "--text")) dst = &text;
        else if (!strcmp(a, "--pos")) dst = &posv;
        else if (!strcmp(a, "--file")) dst = &file;
        else {
            free(xs);
            return nmzci_fail_hint("'%s' is not an option of this view of show", a, "`help show stages` lists them");
        }
        if (!(*dst = nmzci_opt_value(argc, argv, &i))) {
            free(xs);
            return 1;
        }
    }
    rc = explore_view(st, view, stage, units, inputs, tokens, text, posv, file, xs, nx);
    free(xs);
    return rc;
}

static int explore_view(nmzci_state *st, const char *view, const char *stage, const char *units, const char *inputs,
                        const char *tokens, const char *text, const char *posv, const char *file, const float *xs,
                        int64_t nx) {
    int64_t pos = -1;
    int s, rc;
    char what[40];
    nmzc_explore *e = NULL;
    ex_input in;
    if (!strcmp(view, "stages") && (stage || units || inputs || tokens || text || posv))
        return nmzci_fail("show stages takes --file FILE alone%s", "");
    if (!strcmp(view, "weights") && (text || posv))
        return nmzci_fail("--text and --pos are for `show values` (show weights --stage S reads no text)%s", "");
    if (!strcmp(view, "values")) {
        if (inputs || tokens) return nmzci_fail("--inputs and --tokens are for `show weights --stage S`%s", "");
        if (text && nx) return nmzci_fail("give the text (--text T) or the sample's numbers (X1 ... Xn), not both%s", "");
        if (!text && !nx) return nmzci_fail_hint("show values needs the text to run through the model%s", "",
                                          "show values --text \"Alice was\" --stage 3 [--pos P] [--units A-B] (a model "
                                          "of numbers: show values X1 ... Xn --stage S)");
        if (!stage) return nmzci_fail_hint("show values needs the stage to read: --stage S%s", "",
                                           "`show stages` lists them (a number or a name)");
        if (posv && !nmzci_parse_int(posv, -1, INT64_MAX, &pos))
            return nmzci_fail("--pos needs a token's position, from 0 (-1: the last), got '%s'", posv);
    }
    snprintf(what, sizeof what, "show %s", view);
    if (ex_open(st, file, what, &e)) return 1;
    if (nmzci_print_is_ascii()) /* (this view's own copy of the names) */
        for (s = 0; s < e->n_stages; s++) ascii_in_place((char *)e->stages[s].name);
    if (!strcmp(view, "stages")) rc = show_stages(e);
    else if ((s = stage_arg(e, stage)) < 0) rc = 1;
    else if (!strcmp(view, "weights")) rc = show_weights(st, e, s, units, inputs, tokens);
    else {
        memset(&in, 0, sizeof in);
        in.text = text ? text : "";
        in.n = text ? strlen(text) : 0; /* (a typed text: its escapes read already, as every --text's) */
        in.x = nx ? xs : NULL;
        in.nx = nx;
        rc = show_values(st, e, s, units, &in, pos);
    }
    ex_free(e);
    return rc;
}

/* ------------------------------------------------------------ for a program (neuromz_client.h) */

static void quiet_begin(void) { nmzci_capture_begin(1); }

static void quiet_end(void) {
    char *o = NULL, *e = NULL;
    nmzci_capture_end(&o, &e);
    free(o);
    free(e);
}

static int api_open(nmzc_ctx *ctx, const char *path, nmzc_explore **out) {
    int rc;
    if (out) *out = NULL;
    if (!ctx || !out) return 1;
    {
        NMZC_ENTER(ctx);
        quiet_begin();
        rc = ex_open(&ctx->st, path, "the network explorer", out);
        quiet_end();
        NMZC_LEAVE();
    }
    return rc ? 1 : 0;
}

int nmzc_explore_open(nmzc_ctx *ctx, nmzc_explore **out) { return api_open(ctx, NULL, out); }

int nmzc_explore_open_file(nmzc_ctx *ctx, const char *path, nmzc_explore **out) {
    if (!path) {
        if (out) *out = NULL;
        return 1;
    }
    return api_open(ctx, path, out);
}

int nmzc_explore_stage_count(const nmzc_explore *e) { return e ? e->n_stages : 0; }

int nmzc_explore_stage(const nmzc_explore *e, int s, nmzc_stage *out) {
    if (!out) return 1;
    if (!e || s < 0 || s >= e->n_stages) {
        memset(out, 0, sizeof *out);
        return 1;
    }
    *out = e->stages[s];
    return 0;
}

int nmzc_explore_weights(nmzc_explore *e, int s, int64_t from, int64_t count, int64_t in_from, int64_t in_count, float *w,
                         float *bias) {
    int rc;
    if (!e) return 1;
    {
        NMZC_ENTER(e->ctx);
        quiet_begin();
        rc = ex_weights(&e->ctx->st, e, s, from, count, in_from, in_count, w, bias);
        quiet_end();
        NMZC_LEAVE();
    }
    return rc ? 1 : 0;
}

/* (nmzc_explore_keep) a model file's net loaded for a pass goes when its weights take more than the walk may keep */
static void keep_or_free(nmzc_explore *e) {
    if (e->kind == EX_FILE && e->loaded && e->keep >= 0 && (int64_t)nmz_net_param_bytes(e->loaded) > e->keep) {
        nmz_net_free(e->loaded);
        e->loaded = NULL;
    }
}

void nmzc_explore_keep(nmzc_explore *e, int64_t max_bytes) {
    if (!e) return;
    {
        NMZC_ENTER(e->ctx);
        e->keep = max_bytes < 0 ? -1 : max_bytes;
        keep_or_free(e);
        NMZC_LEAVE();
    }
}

int nmzc_explore_values(nmzc_explore *e, const char *text, size_t n, int64_t pos, nmzc_stage_ask *asks, int n_asks) {
    int rc;
    if (!e || (n_asks && !asks) || n_asks < 0) return 1;
    {
        NMZC_ENTER(e->ctx);
        quiet_begin();
        ex_input in;
        memset(&in, 0, sizeof in);
        in.text = text ? text : "";
        in.n = text ? n : 0;
        rc = ex_values(&e->ctx->st, e, &in, pos, asks, n_asks);
        keep_or_free(e);
        quiet_end();
        NMZC_LEAVE();
    }
    return rc ? 1 : 0;
}

int nmzc_explore_values_inputs(nmzc_explore *e, const float *x, int64_t n, int64_t pos, nmzc_stage_ask *asks,
                               int n_asks) {
    int rc;
    if (!e || !x || n < 0 || (n_asks && !asks) || n_asks < 0) return 1;
    {
        NMZC_ENTER(e->ctx);
        quiet_begin();
        {
            ex_input in;
            memset(&in, 0, sizeof in);
            in.x = x;
            in.nx = n;
            rc = ex_values(&e->ctx->st, e, &in, pos, asks, n_asks);
            keep_or_free(e);
        }
        quiet_end();
        NMZC_LEAVE();
    }
    return rc ? 1 : 0;
}

const char *const *nmzc_explore_labels(const nmzc_explore *e, size_t *n) {
    if (n) *n = e ? e->n_labels : 0;
    return e ? (const char *const *)e->labels : NULL;
}

int64_t nmzc_explore_pos(const nmzc_explore *e) { return e ? e->pos : -1; }

int nmzc_explore_is_stale(const nmzc_explore *e) {
    int s;
    if (!e) return 0;
    nmzci_lock_take(e->flag);
    s = e->stale;
    nmzci_lock_give(e->flag);
    return s ? 1 : 0;
}

void nmzc_explore_close(nmzc_explore *e) { ex_free(e); }
