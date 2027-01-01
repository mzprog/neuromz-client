/* cmd_vocab.c — a text model's units, here and on a server (since 2.0.0's round 6a):
 *
 *   tokenize TEXT...                    how the model's tokenizer cuts the text: each unit, its id, the count
 *   predict TEXT [--top N]              a text model's N most likely next units (10 by default)
 *   show vocab --full                   every token of a BPE model one a line, with what the review needs
 *   vocab remove TOKEN... [--dry-run] [--yes]
 *                                       tokens out of a BPE vocabulary built by `new --bpe`, before training: the
 *                                       tokens built on them go too, and the places are filled from the same text
 *
 * Here they use the library (nmz_net_tokenize, nmz_net_vocab_remove_check, nmz_net_vocab_remove); on a server its
 * operations (capabilities tokenize, vocab-review, count-options), each refused naming the capability a server
 * lacks. A removal asks y/n as a delete does (round 5e): refused at once when it cannot happen, --dry-run lists what
 * goes, --yes does not ask, and with no one to ask (no terminal, --json) nothing is removed without --yes. */
#include <inttypes.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "ctx.h"
#include "remote.h"
#include "remote_internal.h"

#define CAP_TOKENIZE "tokenize"
#define CAP_REVIEW "vocab-review"
#define CAP_COUNTS "count-options"
#define TOP_DEFAULT 10 /* predict TEXT's most likely next units: the server's own number before count-options */

/* ---------------------------------------------- texts */

/* the words from argv[from] on as one text, joined by spaces (malloc'd; NULL: out of memory, said) */
static char *joined_words(int argc, char **argv, int from) {
    size_t n = 1;
    int i;
    char *s;
    for (i = from; i < argc; i++) n += strlen(argv[i]) + 1;
    if (!(s = malloc(n))) {
        nmzci_fail("out of memory%s", "");
        return NULL;
    }
    s[0] = '\0';
    for (i = from; i < argc; i++) {
        if (i > from) strcat(s, " ");
        strcat(s, argv[i]);
    }
    nmzci_unescape(s); /* (round 6c) \n a line break and \\ a backslash, as generate TEXT and --text read it */
    return s;
}

static void put(char **o, size_t *n, size_t *cap, const char *s, size_t k) {
    if (!*o) return;
    if (*n + k + 1 > *cap) {
        size_t c = *cap * 2 + k + 16;
        char *g = realloc(*o, c);
        if (!g) {
            free(*o);
            *o = NULL;
            return;
        }
        *o = g;
        *cap = c;
    }
    memcpy(*o + *n, s, k);
    *n += k;
    (*o)[*n] = '\0';
}

/* the bytes of a unit as the views show one (nmz_net_unit_label's way, for a server's bytes): a space ␣, a line
 * break ⏎, a tab \t, another control byte or a byte that is no whole character \xNN. Malloc'd (NULL: no memory) */
static char *label_bytes(const unsigned char *b, size_t len) {
    size_t cap = len * 4 + 8, n = 0, i = 0;
    char *o = malloc(cap), hx[8];
    int ascii = nmzci_print_is_ascii();
    if (!o) return NULL;
    o[0] = '\0';
    while (i < len && o) {
        unsigned char c = b[i];
        size_t k = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 0, j;
        int whole = k > 0 && i + k <= len;
        for (j = 1; whole && j < k; j++) whole = (b[i + j] & 0xC0) == 0x80;
        if (c == ' ') put(&o, &n, &cap, ascii ? "_" : "␣", ascii ? 1 : strlen("␣"));
        else if (c == '\n') put(&o, &n, &cap, ascii ? "\\n" : "⏎", ascii ? 2 : strlen("⏎"));
        else if (c == '\t') put(&o, &n, &cap, "\\t", 2);
        else if (c < 0x20 || c == 0x7F || !whole || (ascii && c >= 0x80)) {
            snprintf(hx, sizeof hx, "\\x%02X", c);
            put(&o, &n, &cap, hx, 4);
            i++;
            continue;
        } else {
            put(&o, &n, &cap, (const char *)b + i, k);
            i += k;
            continue;
        }
        i++;
    }
    return o;
}

char *nmzci_label_bytes(const unsigned char *b, size_t len) { return label_bytes(b, len); }

/* a unit of a local model as the views show it, whole (malloc'd; NULL: no memory) */
static char *label_id(const nmz_net *net, int id) {
    size_t ln = nmz_net_unit_label_size(net, id, nmzci_print_is_ascii());
    char *s = malloc(ln ? ln : 1);
    if (s) nmz_net_unit_label(net, id, nmzci_print_is_ascii(), s, ln ? ln : 1);
    return s;
}

static void hex_json(const char *k, const unsigned char *b, size_t len) {
    char *hex = malloc(2 * len + 1);
    size_t i;
    if (!hex) return;
    for (i = 0; i < len; i++) snprintf(hex + 2 * i, 3, "%02x", b[i]);
    hex[2 * len] = '\0';
    nmzci_json_str(k, hex);
    free(hex);
}

void nmzci_json_hex(const char *k, const unsigned char *b, size_t len) { hex_json(k, b, len); }

/* the display width of a UTF-8 label (characters) */
static int width_of(const char *s) {
    int w = 0;
    for (; *s; s++) w += ((unsigned char)*s & 0xC0) != 0x80;
    return w;
}

/* ---------------------------------------------- tokenize */

typedef struct unit_row {
    int id;
    char *label;
    const unsigned char *bytes; /* (the text's or the answer's) */
    size_t len;
} unit_row;

/* the units as text and --json: count, unknown, tokens [{id, text, bytes}] */
static void print_units(const char *model, const char *kind, const unit_row *u, int64_t n, int64_t unknown,
                        const char *where) {
    int64_t k;
    nmzci_printf("%s: %" PRId64 " %s%s%s\n", model, n, n == 1 ? kind : !strcmp(kind, "token") ? "tokens" : "characters",
                 where[0] && where[0] != ' ' ? " " : "", where);
    if (unknown) nmzci_printf("  (%" PRId64 " not in its vocabulary: id -1)\n", unknown);
    nmzci_json_int("count", n);
    nmzci_json_int("unknown", unknown);
    nmzci_json_str("units", !strcmp(kind, "token") ? "tokens" : "characters");
    nmzci_json_begin_arr("tokens");
    for (k = 0; k < n; k++) {
        nmzci_printf("  %6" PRId64 "  %7d  %s\n", k + 1, u[k].id, u[k].label ? u[k].label : "?");
        nmzci_json_begin_obj(NULL);
        nmzci_json_int("id", u[k].id);
        nmzci_json_str("text", u[k].label ? u[k].label : "");
        hex_json("bytes", u[k].bytes, u[k].len);
        nmzci_json_end_obj();
    }
    nmzci_json_end_arr();
    if (n > 1) { /* the text as cut, on one line: | between the units */
        nmzci_printf("  ");
        for (k = 0; k < n; k++) nmzci_printf("%s%s", k ? "|" : "", u[k].label ? u[k].label : "?");
        nmzci_printf("\n");
    }
}

static void rows_free(unit_row *u, int64_t n) {
    int64_t k;
    for (k = 0; u && k < n; k++) free(u[k].label);
    free(u);
}

static int tokenize_local(nmzci_state *st, const char *text) {
    nmz_unit_span *sp = NULL;
    int64_t n = 0, k, unknown = 0;
    unit_row *u;
    const char *kind = nmz_net_tokenizer(st->net) ? "token" : "character";
    if (!nmzci_need_net(st)) return 1;
    if (!nmz_net_vocab(st->net) && !nmz_net_tokenizer(st->net))
        return nmzci_fail("tokenize is for a text model: this one reads numbers%s", "");
    if (nmz_net_tokenize(st->net, text, strlen(text), NMZ_TOKENIZE_SPECIAL | NMZ_TOKENIZE_UNKNOWN, &sp, &n) != NMZ_OK)
        return nmzci_lib_fail("tokenize");
    if (!(u = calloc((size_t)(n ? n : 1), sizeof *u))) {
        free(sp);
        return nmzci_fail("out of memory%s", "");
    }
    for (k = 0; k < n; k++) {
        u[k].id = sp[k].id;
        u[k].bytes = (const unsigned char *)text + sp[k].at;
        u[k].len = (size_t)sp[k].len;
        u[k].label = sp[k].id >= 0 ? label_id(st->net, sp[k].id) : label_bytes(u[k].bytes, u[k].len);
        unknown += sp[k].id < 0;
    }
    print_units(st->path ? st->path : "the model", kind, u, n, unknown, "");
    rows_free(u, n);
    free(sp);
    return 0;
}

static int tokenize_remote(nmzci_state *st, const char *text) {
    req r;
    reply rp;
    const nmzp_val *toks, *labels;
    const unsigned char *ib;
    size_t in = 0, k, n;
    long long unknown = 0;
    int32_t *ids = NULL;
    unit_row *u = NULL;
    const char *tk;
    int rc = 1;
    if (!nmzci_need_model(st) || nmzci_need_cap(st, CAP_TOKENIZE, "tokenize")) return 1;
    begin(&r, "models.tokenize");
    nmzp_mw_kstr(&r.w, "name", NMZCI_S(st->remote.model));
    nmzp_mw_kstr(&r.w, "text", text);
    nmzp_mw_kbool(&r.w, "special", 1); /* special tokens' texts as those tokens, as the model reads its data */
    if (nmzci_remote_call(st, &r, &rp)) {
        rc = nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp);
        return rc;
    }
    ib = nmzp_bin(nmzp_get(rp.v, "ids"), &in);
    toks = nmzp_get(rp.v, "tokens");
    labels = nmzp_get(rp.v, "labels");
    n = ib ? in / 4 : 0;
    nmzp_get_int(rp.v, "unknown", &unknown);
    tk = nmzp_get_str(rp.v, "tokenizer");
    if ((n && !(ids = malloc(n * sizeof *ids))) || !(u = calloc(n ? n : 1, sizeof *u))) {
        nmzci_fail("out of memory%s", "");
        goto out;
    }
    if (n) nmzp_i32_read(ib, n, ids);
    for (k = 0; k < n; k++) {
        size_t len = 0;
        const unsigned char *b = toks && toks->type == NMZP_ARRAY && k < toks->n ? nmzp_bin(toks->items[k], &len) : NULL;
        if (!b && toks && k < toks->n && nmzp_str(toks->items[k])) { /* (a text, where the bytes are whole UTF-8) */
            b = (const unsigned char *)nmzp_str(toks->items[k]);
            len = strlen((const char *)b);
        }
        u[k].id = ids[k];
        u[k].bytes = b ? b : (const unsigned char *)"";
        u[k].len = b ? len : 0;
        if (labels && labels->type == NMZP_ARRAY && k < labels->n && nmzp_str(labels->items[k]) && ids[k] >= 0)
            u[k].label = nmzci_strdup(nmzp_str(labels->items[k])); /* (as the server's views show it) */
        else
            u[k].label = label_bytes(u[k].bytes, u[k].len);
    }
    print_units(NMZCI_S(st->remote.model), tk && !strcmp(tk, "characters") ? "character" : "token", u, (int64_t)n,
                unknown, nmzci_remote_on(st, NULL));
    nmzci_json_str("model", NMZCI_S(st->remote.model));
    rc = 0;
out:
    rows_free(u, (int64_t)n);
    free(ids);
    nmzci_reply_free(&rp);
    return rc;
}

#define TOKENIZE_USAGE "usage: tokenize TEXT (the words of the line, joined by spaces; quote a text with spaces of its own)"

int nmzci_cmd_tokenize(nmzci_state *st, int argc, char **argv) {
    char *text;
    int rc, i;
    for (i = 1; i < argc; i++)
        if (!strncmp(argv[i], "--", 2) && argv[i][2])
            return nmzci_fail_hint("unknown option '%s' for tokenize", argv[i], TOKENIZE_USAGE);
    if (argc < 2) return nmzci_fail(TOKENIZE_USAGE "%s", "");
    if (!(text = joined_words(argc, argv, 1))) return 1;
    rc = st->remote.active ? tokenize_remote(st, text) : tokenize_local(st, text);
    free(text);
    return rc;
}

/* ---------------------------------------------- predict TEXT --top N */

typedef struct next_unit {
    int id;
    double p;
    char *label;
} next_unit;

static void print_next(const char *text, const next_unit *nx, int n, int64_t asked, int tokens, const char *note) {
    int k;
    nmzci_printf("The %d most likely next %s after \"%s\":\n", n,
                 tokens ? (n == 1 ? "token" : "tokens") : (n == 1 ? "character" : "characters"), text);
    nmzci_json_str("text", text);
    nmzci_json_int("top", asked); /* (as asked: any number, round 6b; it was cut at INT32_MAX) */
    nmzci_json_begin_arr("next");
    for (k = 0; k < n; k++) {
        nmzci_printf("  %4d  %s%*s %6.2f%%\n", k + 1, nx[k].label ? nx[k].label : "?",
                     nx[k].label && width_of(nx[k].label) < 16 ? 16 - width_of(nx[k].label) : 0, "", 100.0 * nx[k].p);
        nmzci_json_begin_obj(NULL);
        if (nx[k].id >= 0) nmzci_json_int("id", nx[k].id);
        nmzci_json_str("text", nx[k].label ? nx[k].label : "");
        nmzci_json_num("p", nx[k].p);
        nmzci_json_end_obj();
    }
    nmzci_json_end_arr();
    nmzci_flush(NMZC_OUT); /* (the list before the note on a terminal) */
    if (note) nmzci_eprintf("note: %s\n", note); /* (a message: --json has it in the step's notes, round 6b) */
}

static int by_p(const void *a, const void *b) { /* the most likely first; a NaN last; equal: the lower id */
    const next_unit *x = a, *y = b;
    int xn = x->p != x->p, yn = y->p != y->p;
    if (xn != yn) return xn - yn;
    if (!xn && x->p != y->p) return x->p > y->p ? -1 : 1;
    return x->id - y->id;
}

/* --top N out of argv (1 or more; default 10); 0 = ok */
static int take_top(int *argc, char **argv, int64_t *top) {
    int i, k;
    *top = TOP_DEFAULT;
    for (i = 1; i < *argc; i++) {
        if (strcmp(argv[i], "--top")) continue;
        if (i + 1 >= *argc || !nmzci_parse_int(argv[i + 1], 1, INT64_MAX, top))
            return nmzci_fail("--top takes any whole number of units, 1 or more, got '%s'", i + 1 < *argc ? argv[i + 1] : "");
        for (k = i; k + 2 < *argc; k++) argv[k] = argv[k + 2];
        *argc -= 2;
        i--;
    }
    return 0;
}

int nmzci_predict_text(nmzci_state *st, int argc, char **argv) {
    int64_t top, n_ids = 0, V, ctxlen, from, k, m = 0;
    int *ids = NULL, rc = 1, i;
    uint32_t bad = 0;
    char *text;
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    const nmz_tensor *y;
    int64_t shape[2];
    next_unit *nx = NULL;
    if (take_top(&argc, argv, &top)) return 1;
    for (i = 1; i < argc; i++)
        if (!strncmp(argv[i], "--", 2) && argv[i][2])
            return nmzci_fail_hint("unknown option '%s' for predict TEXT", argv[i], "predict TEXT [--top N]");
    if (argc < 2) return nmzci_fail("usage: predict TEXT [--top N] (a text model's most likely next units)%s", "");
    if (!(text = joined_words(argc, argv, 1))) return 1;
    if (nmzci_device_apply(st)) goto out;
    if (nmz_net_encode(st->net, text, strlen(text), &ids, &n_ids, &bad) != NMZ_OK) {
        nmzci_lib_fail("predict");
        goto out;
    }
    if (n_ids < 1) {
        nmzci_fail("predict TEXT needs a text the model can read: '%s' gives no unit", text);
        goto out;
    }
    ctxlen = nmz_net_context_length(st->net);
    from = ctxlen > 0 && n_ids > ctxlen ? n_ids - ctxlen : 0; /* (the last positions the model reads at once) */
    shape[0] = 1;
    shape[1] = n_ids - from;
    if (nmz_tensor_init(&x, 2, shape) != NMZ_OK) {
        nmzci_fail("out of memory%s", "");
        goto out;
    }
    for (k = from; k < n_ids; k++) x.data[k - from] = (float)ids[k];
    if (nmz_net_forward(st->net, &x, &y) != NMZ_OK) {
        nmzci_lib_fail("predict");
        goto out;
    }
    V = nmz_net_output_size(st->net);
    m = top < V ? top : V;
    if (!(nx = calloc((size_t)(m ? m : 1), sizeof *nx))) {
        nmzci_fail("out of memory%s", "");
        goto out;
    }
    { /* the m largest of the last position's probabilities (equal ones: the lower id first), sorted */
        const float *p = y->data + (size_t)(n_ids - from - 1) * (size_t)V;
        next_unit *all = malloc((size_t)(V ? V : 1) * sizeof *all);
        if (!all) {
            nmzci_fail("out of memory%s", "");
            goto out;
        }
        for (k = 0; k < V; k++) {
            all[k].id = (int)k;
            all[k].p = (double)p[k];
            all[k].label = NULL;
        }
        qsort(all, (size_t)V, sizeof *all, by_p);
        for (k = 0; k < m; k++) {
            nx[k] = all[k];
            nx[k].label = label_id(st->net, nx[k].id);
        }
        free(all);
    }
    print_next(text, nx, (int)m, top, nmz_net_tokenizer(st->net) != NULL, NULL);
    rc = 0;
out:
    for (k = 0; nx && k < m; k++) free(nx[k].label);
    free(nx);
    nmz_tensor_free(&x);
    free(ids);
    free(text);
    return rc;
}

int nmzci_r_predict_text(nmzci_state *st, int argc, char **argv) {
    int64_t top;
    int i, counts, n = 0, rc = 1, tokens = 0;
    char *text, *note = NULL;
    req r;
    reply rp;
    const nmzp_val *next;
    next_unit *nx = NULL;
    if (take_top(&argc, argv, &top)) return 1;
    for (i = 1; i < argc; i++)
        if (!strncmp(argv[i], "--", 2) && argv[i][2])
            return nmzci_fail_hint("unknown option '%s' for predict TEXT", argv[i], "predict TEXT [--top N]");
    if (argc < 2) return nmzci_fail("usage: predict TEXT [--top N] (a text model's most likely next units)%s", "");
    if (nmzci_fetch_caps(st)) return 1;
    counts = nmzp_client_has(nmzci_remote_client(st), CAP_COUNTS);
    if (!counts && top > TOP_DEFAULT) /* an older server gives its ten: said, the ten shown */
        note = nmzci_aprintf("%s runs %s, which gives the %d most likely only (no capability %s)", nmzci_remote_where(st),
                             nmzci_server_build(st), TOP_DEFAULT, CAP_COUNTS);
    if (!(text = joined_words(argc, argv, 1))) {
        free(note);
        return 1;
    }
    begin(&r, "models.predict");
    nmzci_keep_alive_arg(st, &r.w);
    nmzp_mw_kstr(&r.w, "name", NMZCI_S(st->remote.model));
    nmzp_mw_kstr(&r.w, "text", text);
    if (counts) {
        nmzci_req_size(st, &r, "--top", top);
        nmzp_mw_kint(&r.w, "top", top);
    }
    nmzci_device_arg(st, &r.w);
    if (nmzci_remote_call(st, &r, &rp)) {
        rc = nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp);
        free(text);
        free(note);
        return rc;
    }
    next = nmzp_get(rp.v, "next");
    if (next && next->type == NMZP_ARRAY && (nx = calloc(next->n ? next->n : 1, sizeof *nx)) != NULL) {
        size_t k;
        for (k = 0; k < next->n && (int64_t)n < top; k++) {
            const nmzp_val *u = next->items[k];
            const char *t = nmzp_get_str(u, "char") ? nmzp_get_str(u, "char") : nmzp_get_str(u, "token");
            long long id = -1;
            double p = NAN;
            nmzp_get_int(u, "id", &id);
            nmzp_get_num(u, "p", &p);
            if (nmzp_get_str(u, "token")) tokens = 1;
            nx[n].id = (int)id;
            nx[n].p = p;
            nx[n].label = t ? label_bytes((const unsigned char *)t, strlen(t)) : NULL;
            if (t && nmzp_get_str(u, "token")) { /* (a token as the server's views showed it already) */
                free(nx[n].label);
                nx[n].label = nmzci_strdup(t);
            }
            n++;
        }
        print_next(text, nx, n, top, tokens, note);
        rc = 0;
    } else
        rc = nmzci_fail("the server's answer has no next units%s", "");
    for (i = 0; nx && i < n; i++) free(nx[i].label);
    free(nx);
    nmzci_reply_free(&rp);
    free(text);
    free(note);
    return rc;
}

/* ---------------------------------------------- show vocab --full */

static const char *digits_word(int d, char *b, size_t n) {
    if (d == NMZ_BPE_DIGITS_GROUPED) snprintf(b, n, "grouped");
    else if (d == NMZ_BPE_DIGITS_RUNS) snprintf(b, n, "runs");
    else snprintf(b, n, "%d", d);
    return b;
}

/* the review's lines of a local BPE model: how its tokenizer was built and whether tokens can be removed */
static void review_lines(nmzci_state *st, const nmz_net *net, const nmz_bpe *bp) {
    nmz_bpe_recipe rc;
    char d[16];
    if (st->remote.active) { /* (a server without vocab-review: its model's structure, read here) */
        nmzci_printf("  `vocab remove` is not possible: %s runs %s, which cannot change a vocabulary (no capability "
                     "%s)\n", nmzci_remote_where(st), nmzci_server_build(st), CAP_REVIEW);
        nmzci_json_bool("editable", 0);
        nmzci_json_str("why_not", "the server cannot change a vocabulary");
        return;
    }
    if (nmz_bpe_get_recipe(bp, &rc)) {
        nmzci_printf("  built from %s (%llu bytes), %d tokens asked; rules: digits %s, max-repeat %d, symbols %s\n",
                     rc.data ? rc.data : "?", (unsigned long long)rc.data_bytes, rc.size,
                     digits_word(rc.rules.digits, d, sizeof d), rc.rules.max_repeat,
                     rc.rules.symbols_apart ? "apart from letters" : "with letters");
        if (rc.n_required) nmzci_printf("  %d required token%s\n", rc.n_required, rc.n_required == 1 ? "" : "s");
        if (rc.n_removed) { /* (by name: they stay out when the merges are learned again) */
            int i;
            nmzci_printf("  %d token%s removed so far:", rc.n_removed, rc.n_removed == 1 ? "" : "s");
            for (i = 0; i < rc.n_removed; i++) {
                size_t len = 0;
                const unsigned char *t = nmz_bpe_removed_token(bp, i, &len);
                char *l = t ? label_bytes(t, len) : NULL;
                nmzci_printf(" %s", l ? l : "?");
                free(l);
            }
            nmzci_printf("\n");
        }
        nmzci_json_begin_obj("recipe");
        nmzci_json_str("data", rc.data ? rc.data : "");
        nmzci_json_str("sha256", rc.sha256);
        nmzci_json_int("data_bytes", (long long)rc.data_bytes);
        nmzci_json_int("target", rc.size);
        nmzci_json_str("digits", d);
        nmzci_json_int("max_repeat", rc.rules.max_repeat);
        nmzci_json_bool("symbols_apart", rc.rules.symbols_apart);
        nmzci_json_int("required", rc.n_required);
        nmzci_json_int("removed", rc.n_removed);
        if (rc.n_removed) {
            int i;
            nmzci_json_begin_arr("removed_tokens");
            for (i = 0; i < rc.n_removed; i++) {
                size_t len = 0;
                const unsigned char *t = nmz_bpe_removed_token(bp, i, &len);
                char *l = t ? label_bytes(t, len) : NULL;
                nmzci_json_begin_obj(NULL);
                nmzci_json_str("text", l ? l : "");
                if (t) hex_json("bytes", t, len);
                nmzci_json_end_obj();
                free(l);
            }
            nmzci_json_end_arr();
        }
        nmzci_json_end_obj();
    }
    if (nmz_net_trained(net)) {
        nmzci_printf("  `vocab remove` is not possible: the model has been trained (%" PRId64
                     " step%s), so its tokenizer can no longer change\n", nmz_net_step(net), nmz_net_step(net) == 1 ? "" : "s");
        nmzci_json_bool("editable", 0);
        nmzci_json_str("why_not", "the model has been trained");
    } else if (!nmz_bpe_get_recipe(bp, &rc)) {
        nmzci_printf("  `vocab remove` is not possible: this tokenizer keeps no record of the text it was learned from\n");
        nmzci_json_bool("editable", 0);
        nmzci_json_str("why_not", "the tokenizer keeps no record of the text it was learned from");
    } else {
        nmzci_printf("  `vocab remove TOKEN...` takes tokens out (and those built on them) before the model trains\n");
        nmzci_json_bool("editable", 1);
    }
}

int nmzci_show_vocab_full(nmzci_state *st) {
    const nmz_bpe *bp = nmz_net_tokenizer(st->net);
    int n = nmz_bpe_size(bp), ns = nmz_bpe_special_count(bp), k;
    nmzci_printf("Vocabulary: %d tokens (byte-level BPE: %d merges, %d special token%s); one a line: its id, its text "
                 "(%s = a space, \\xNN a byte that is no whole character), what it is\n",
                 n, nmz_bpe_merge_count(bp), ns, ns == 1 ? "" : "s", nmzci_sym("␣", "_"));
    review_lines(st, st->net, bp);
    nmzci_json_int("size", n);
    nmzci_json_begin_arr("tokens");
    for (k = 0; k < n; k++) {
        size_t len = 0;
        const unsigned char *b = nmz_bpe_token(bp, k, &len);
        char *l = label_id(st->net, k), what[80];
        int special = nmz_bpe_is_special(bp, k), required = nmz_bpe_is_required(bp, k), left = -1, right = -1;
        int merged = nmz_bpe_token_parts(bp, k, &left, &right);
        snprintf(what, sizeof what, "%s%s", required ? "required" : special ? "special" : k < 256 ? "byte" : "",
                 merged && (special || required) ? " " : ""); /* (a required token may be kept whole: a special) */
        if (merged) snprintf(what + strlen(what), sizeof what - strlen(what), "= %d + %d", left, right);
        nmzci_printf("  %7d  %s%*s%s\n", k, l ? l : "?", l && width_of(l) < 24 ? 24 - width_of(l) : 1, "", what);
        nmzci_json_begin_obj(NULL);
        nmzci_json_int("id", k);
        nmzci_json_str("text", l ? l : "");
        hex_json("bytes", b, len);
        if (special) nmzci_json_bool("special", 1);
        if (required) nmzci_json_bool("required", 1);
        if (merged) {
            nmzci_json_begin_arr("merge");
            nmzci_json_int(NULL, left);
            nmzci_json_int(NULL, right);
            nmzci_json_end_arr();
        }
        nmzci_json_end_obj();
        free(l);
    }
    nmzci_json_end_arr();
    return 0;
}

/* on a server with vocab-review: models.vocab, page after page */
int nmzci_r_show_vocab_full(nmzci_state *st, int *handled) {
    char *cursor = NULL;
    int first = 1;
    *handled = 1;
    if (!nmzci_need_model(st)) return 1;
    if (nmzci_fetch_caps(st)) return 1;
    if (!nmzp_client_has(nmzci_remote_client(st), CAP_REVIEW)) {
        *handled = 0; /* an older server: the model's structure, as `show vocab` reads it */
        return 0;
    }
    do {
        req r;
        reply rp;
        const nmzp_val *it;
        size_t i;
        begin(&r, "models.vocab");
        nmzp_mw_kstr(&r.w, "name", NMZCI_S(st->remote.model));
        nmzp_mw_kint(&r.w, "limit", nmzci_page_size(st));
        if (cursor) nmzp_mw_kstr(&r.w, "cursor", cursor);
        if (nmzci_remote_call(st, &r, &rp)) {
            int rc = nmzci_server_error(st, &rp);
            nmzci_reply_free(&rp);
            free(cursor);
            if (!first) nmzci_json_end_arr();
            return rc;
        }
        if (first) {
            long long size = 0, target = 0;
            int ed = 0;
            const char *tk = nmzp_get_str(rp.v, "tokenizer");
            const nmzp_val *src = nmzp_get(rp.v, "source");
            nmzp_get_int(rp.v, "size", &size);
            nmzp_get_int(rp.v, "target", &target);
            nmzp_get_bool(rp.v, "editable", &ed);
            if (tk && strcmp(tk, "bpe")) {
                nmzci_reply_free(&rp);
                free(cursor);
                *handled = 0; /* a character model: the program's own view of its vocabulary */
                return 0;
            }
            nmzci_printf("Vocabulary of %s: %lld tokens%s (byte-level BPE); one a line: its id, its text (%s = a space, "
                         "\\xNN a byte that is no whole character), what it is\n",
                         NMZCI_S(st->remote.model), size, nmzci_remote_on(st, NULL), nmzci_sym("␣", "_"));
            if (nmzp_get_str(src, "dataset")) {
                const nmzp_val *ru = nmzp_get(rp.v, "rules");
                long long mr = 0, nreq = 0, rem = 0, dg = 0;
                int sa = 1;
                char dw[24];
                const char *ds = nmzp_get_str(ru, "digits");
                if (!ds && nmzp_get_int(ru, "digits", &dg)) snprintf(dw, sizeof dw, "%lld", dg);
                else snprintf(dw, sizeof dw, "%s", ds ? ds : "?");
                nmzp_get_int(ru, "max_repeat", &mr);
                nmzp_get_bool(ru, "symbols_apart", &sa);
                if (!nmzp_get_int(rp.v, "required", &nreq)) nmzp_get_int(src, "required", &nreq);
                if (!nmzp_get_int(rp.v, "removed", &rem)) nmzp_get_int(src, "removed", &rem);
                nmzci_printf("  built from dataset %s, %lld tokens asked; rules: digits %s, max-repeat %lld, symbols %s\n",
                             nmzp_get_str(src, "dataset"), target, dw, mr, sa ? "apart from letters" : "with letters");
                if (nreq) nmzci_printf("  %lld required token%s\n", nreq, nreq == 1 ? "" : "s");
                if (rem) { /* (by name when the server lists them) */
                    const nmzp_val *rt = nmzp_get(rp.v, "removed_tokens");
                    size_t q;
                    nmzci_printf("  %lld token%s removed so far%s", rem, rem == 1 ? "" : "s",
                                 rt && rt->type == NMZP_ARRAY && rt->n ? ":" : "");
                    nmzci_json_begin_arr("removed_tokens");
                    for (q = 0; rt && rt->type == NMZP_ARRAY && q < rt->n; q++) {
                        size_t tl = 0;
                        const unsigned char *tb = nmzp_bin(rt->items[q], &tl);
                        char *l = tb ? label_bytes(tb, tl) : NULL;
                        nmzci_printf(" %s", l ? l : "?");
                        nmzci_json_begin_obj(NULL);
                        nmzci_json_str("text", l ? l : "");
                        if (tb) hex_json("bytes", tb, tl);
                        nmzci_json_end_obj();
                        free(l);
                    }
                    nmzci_json_end_arr();
                    nmzci_printf("\n");
                }
            }
            if (ed)
                nmzci_printf("  `vocab remove TOKEN...` takes tokens out (and those built on them) before the model "
                             "trains\n");
            else if (nmzp_get_str(rp.v, "why_not")) /* the server's words */
                nmzci_printf("  `vocab remove` is not possible: %s\n", nmzp_get_str(rp.v, "why_not"));
            nmzci_json_int("size", size);
            nmzci_json_int("target", target);
            nmzci_json_bool("editable", ed);
            if (nmzp_get_str(rp.v, "why_not")) nmzci_json_str("why_not", nmzp_get_str(rp.v, "why_not"));
            if (src && src->type == NMZP_MAP) nmzci_remote_json_val("source", src);
            if (nmzp_get(rp.v, "rules")) nmzci_remote_json_val("rules", nmzp_get(rp.v, "rules"));
            nmzci_json_begin_arr("tokens");
            first = 0;
        }
        it = nmzp_get(rp.v, "items");
        for (i = 0; it && it->type == NMZP_ARRAY && i < it->n; i++) {
            const nmzp_val *x = it->items[i], *mg = nmzp_get(x, "merge");
            long long id = 0, a = -1, b = -1;
            int special = 0, required = 0;
            size_t len = 0;
            const unsigned char *by = nmzp_bin(nmzp_get(x, "bytes"), &len);
            char *l = nmzp_get_str(x, "label") ? nmzci_strdup(nmzp_get_str(x, "label"))
                      : by                     ? label_bytes(by, len)
                                               : nmzci_strdup(NMZCI_S(nmzp_get_str(x, "text")));
            char what[64] = "";
            nmzp_get_int(x, "id", &id);
            nmzp_get_bool(x, "special", &special);
            nmzp_get_bool(x, "required", &required);
            if (mg && mg->type == NMZP_ARRAY && mg->n == 2) {
                nmzp_int(mg->items[0], &a);
                nmzp_int(mg->items[1], &b);
                snprintf(what, sizeof what, "%s= %lld + %lld", required ? "required " : special ? "special " : "", a, b);
            } else
                snprintf(what, sizeof what, "%s", required ? "required" : special ? "special" : id < 256 ? "byte" : "");
            nmzci_printf("  %7lld  %s%*s%s\n", id, l ? l : "?", l && width_of(l) < 24 ? 24 - width_of(l) : 1, "", what);
            nmzci_json_begin_obj(NULL);
            nmzci_json_int("id", id);
            nmzci_json_str("text", l ? l : "");
            if (by) hex_json("bytes", by, len);
            if (special) nmzci_json_bool("special", 1);
            if (required) nmzci_json_bool("required", 1);
            if (a >= 0) {
                nmzci_json_begin_arr("merge");
                nmzci_json_int(NULL, a);
                nmzci_json_int(NULL, b);
                nmzci_json_end_arr();
            }
            nmzci_json_end_obj();
            free(l);
        }
        nmzci_set_cursor(&cursor, nmzp_get_str(rp.v, "next") && it && it->n ? nmzp_get_str(rp.v, "next") : "");
        nmzci_reply_free(&rp);
    } while (cursor);
    nmzci_json_end_arr();
    return 0;
}

/* ---------------------------------------------- vocab remove */

/* the y/n after the list (a delete's way, round 5e): 0 = go on; 1 = not (said) */
static int ask_remove(size_t n, int yes) {
    char *q;
    int a;
    if (yes) return 0;
    if (!(q = n == 1 ? nmzci_aprintf("Remove it? [y/N] ") : nmzci_aprintf("Remove these %zu? [y/N] ", n)))
        return nmzci_fail("out of memory%s", "");
    a = nmzci_confirm(q);
    free(q);
    if (a > 0) return 0;
    if (a == 0) return nmzci_fail("nothing removed (the answer was not yes)%s", "");
    return nmzci_fail_hint(nmzci_json_enabled() ? "%s asks before it removes tokens, and with --json it cannot ask: "
                                                  "nothing removed"
                                                : "%s asks before it removes tokens, and there is no terminal to ask "
                                                  "on: nothing removed",
                           "vocab remove", "--yes removes without asking; --dry-run lists what it would remove");
}

/* --flag out of argv: 1 = it was there */
static int take_flag(int *argc, char **argv, const char *flag) {
    int i, k, found = 0;
    for (i = 1; i < *argc;) {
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

static void list_ids(const nmz_net *net, const char *head, const int *ids, int n, const char *json_key) {
    int k;
    nmzci_printf("%s", head);
    nmzci_json_begin_arr(json_key);
    for (k = 0; k < n; k++) {
        char *l = label_id(net, ids[k]);
        nmzci_printf("  %7d  %s\n", ids[k], l ? l : "?");
        nmzci_json_begin_obj(NULL);
        nmzci_json_int("id", ids[k]);
        nmzci_json_str("text", l ? l : "");
        nmzci_json_end_obj();
        free(l);
    }
    nmzci_json_end_arr();
}

/* a vocabulary's tokens as byte strings, sorted (to see what a removal changed beyond what it named) */
typedef struct tok_bytes {
    const unsigned char *b;
    size_t len;
    int id;
} tok_bytes;

static int tok_cmp(const void *x, const void *y) {
    const tok_bytes *a = x, *b = y;
    size_t n = a->len < b->len ? a->len : b->len;
    int c = n ? memcmp(a->b, b->b, n) : 0;
    return c ? c : a->len < b->len ? -1 : a->len > b->len;
}

/* the sorted copy of a tokenizer's tokens (their bytes copied: the tokenizer changes); NULL: no memory */
static tok_bytes *tok_snapshot(const nmz_bpe *bp, int *n) {
    int k;
    tok_bytes *t;
    *n = nmz_bpe_size(bp);
    if (!(t = calloc((size_t)(*n > 0 ? *n : 1), sizeof *t))) return NULL;
    for (k = 0; k < *n; k++) {
        size_t len = 0;
        const unsigned char *b = nmz_bpe_token(bp, k, &len);
        unsigned char *c = malloc(len ? len : 1);
        if (!c) {
            while (k--) free((void *)t[k].b);
            free(t);
            return NULL;
        }
        if (len) memcpy(c, b, len);
        t[k].b = c;
        t[k].len = len;
        t[k].id = k;
    }
    qsort(t, (size_t)*n, sizeof *t, tok_cmp);
    return t;
}

static void tok_free(tok_bytes *t, int n) {
    int k;
    for (k = 0; t && k < n; k++) free((void *)t[k].b);
    free(t);
}

/* the tokens of `before` that are in neither `after` nor the removed ones: gone when the merges were learned again
 * (a token whose pairs the removed ones counted) — said, so that the list is all of what changed */
static void also_gone(const tok_bytes *before, int nb, const tok_bytes *after, int na, const tok_bytes *going,
                      int ng) {
    int i, j = 0, g = 0, n = 0;
    for (i = 0; i < nb; i++) {
        int c = 1, cg = 1;
        while (j < na && (c = tok_cmp(&after[j], &before[i])) < 0) j++;
        while (g < ng && (cg = tok_cmp(&going[g], &before[i])) < 0) g++;
        if ((j < na && c == 0) || (g < ng && cg == 0)) continue;
        if (!n++) {
            nmzci_printf("Also no longer in the vocabulary (the merges were learned again without the removed tokens):\n");
            nmzci_json_begin_arr("also_gone");
        }
        {
            char *l = label_bytes(before[i].b, before[i].len);
            nmzci_printf("           %s\n", l ? l : "?");
            nmzci_json_begin_obj(NULL);
            nmzci_json_str("text", l ? l : "");
            hex_json("bytes", before[i].b, before[i].len);
            nmzci_json_end_obj();
            free(l);
        }
    }
    if (n) nmzci_json_end_arr();
}

static int remove_local(nmzci_state *st, int n, char **tokens, int dry, int yes) {
    int *ids, *going = NULL, *added = NULL, n_going = 0, n_added = 0, k, rc = 1, nb = 0, na = 0;
    tok_bytes *before = NULL, *after = NULL, *gone = NULL;
    char *head = NULL;
    nmz_model_env env;
    if (!nmzci_need_net(st)) return 1;
    if (!nmz_net_tokenizer(st->net))
        return nmzci_fail(nmz_net_vocab(st->net) ? "the model reads characters, not tokens: it has no tokenizer to remove "
                                                   "tokens from%s"
                                                 : "vocab remove is for a model that reads BPE tokens%s", "");
    if (nmz_net_trained(st->net)) { /* (first: whatever the tokens named, the reason) */
        char steps[48];
        snprintf(steps, sizeof steps, "%" PRId64 " step%s", nmz_net_step(st->net), nmz_net_step(st->net) == 1 ? "" : "s");
        return nmzci_fail_hint("the model has been trained (%s), so its tokenizer can no longer change: nothing removed",
                               steps, "the trained weights belong to these tokens; a new model (`new ... --bpe N`) has "
                                      "a new vocabulary");
    }
    if (!(ids = calloc((size_t)n, sizeof *ids))) return nmzci_fail("out of memory%s", "");
    for (k = 0; k < n; k++)
        if ((ids[k] = nmz_net_unit_find(st->net, tokens[k])) < 0) {
            free(ids);
            return nmzci_fail_hint("the vocabulary has no token '%s'", tokens[k],
                                   "`show vocab --full` lists the tokens as they are written here (␣ is a space)");
        }
    memset(&env, 0, sizeof env);
    /* the check first: everything a removal needs, so that the question is asked only when it can happen */
    if (nmz_net_vocab_remove_check(st->net, ids, n, &env, &going, &n_going) != NMZ_OK) {
        nmzci_fail("%s", nmz_last_error()); /* (the library's sentence, as written: it says what cannot go) */
        goto out;
    }
    head = nmzci_aprintf("%s from the vocabulary of %s: %d token%s (the ones named and those built on them)\n",
                         dry ? "Would remove" : "To remove", st->path ? st->path : "the model", n_going,
                         n_going == 1 ? "" : "s");
    nmzci_json_bool("dry_run", dry);
    list_ids(st->net, head ? head : "", going, n_going, "remove");
    nmzci_json_int("count", n_going);
    if (dry) {
        nmzci_printf("(the places are filled again from the same text, with the next best merges)\n");
        rc = 0;
        goto out;
    }
    if (ask_remove((size_t)n_going, yes)) goto out;
    if (!(before = tok_snapshot(nmz_net_tokenizer(st->net), &nb))) {
        nmzci_fail("out of memory%s", "");
        goto out;
    }
    if ((gone = calloc((size_t)(n_going ? n_going : 1), sizeof *gone)) != NULL) /* (the removed ones' bytes, sorted) */
        for (k = 0; k < n_going; k++) {
            const tok_bytes key0 = {0, 0, going[k]};
            int q;
            gone[k] = key0;
            for (q = 0; q < nb; q++)
                if (before[q].id == going[k]) gone[k] = before[q];
        }
    if (gone) qsort(gone, (size_t)n_going, sizeof *gone, tok_cmp);
    if (nmz_net_vocab_remove(st->net, ids, n, &env, &added, &n_added) != NMZ_OK) {
        nmzci_fail("%s", nmz_last_error()); /* (the library's sentence, as written: it says what cannot go) */
        goto out;
    }
    NMZCI_CHANGED(st);
    st->net_serial++; /* (another vocabulary: a text begun with generate --top is not continued) */
    free(head);
    head = nmzci_aprintf("Removed %d token%s; %d new one%s fill%s their places:\n", n_going, n_going == 1 ? "" : "s",
                         n_added, n_added == 1 ? "" : "s", n_added == 1 ? "s" : "");
    list_ids(st->net, head ? head : "", added, n_added, "added");
    if ((after = tok_snapshot(nmz_net_tokenizer(st->net), &na)) != NULL && gone)
        also_gone(before, nb, after, na, gone, n_going);
    nmzci_json_int("size", nmz_bpe_size(nmz_net_tokenizer(st->net)));
    if (st->oneshot && !st->interactive)
        nmzci_printf("The vocabulary has %d tokens again.%s\n", nmz_bpe_size(nmz_net_tokenizer(st->net)),
                     st->output ? "" : " (not saved: -o FILE writes the model)");
    else
        nmzci_printf("The vocabulary has %d tokens again. The model in the session is changed, not saved: `save` "
                     "writes it.\n", nmz_bpe_size(nmz_net_tokenizer(st->net)));
    rc = 0;
out:
    free(gone); /* (its bytes are before's) */
    tok_free(before, nb);
    tok_free(after, na);
    free(head);
    free(going);
    free(added);
    free(ids);
    return rc;
}

/* a server's list of tokens ({id, bytes, text?, with?}) as lines; their count */
static size_t remote_list(const nmzp_val *a, const char *json_key) {
    size_t i, count = 0;
    int marks = 0; /* (a server that marks the named ones "asked": the others are built on them) */
    for (i = 0; a && a->type == NMZP_ARRAY && i < a->n; i++) marks |= nmzp_get(a->items[i], "asked") != NULL;
    nmzci_json_begin_arr(json_key);
    for (i = 0; a && a->type == NMZP_ARRAY && i < a->n; i++) {
        const nmzp_val *x = a->items[i], *w = nmzp_get(x, "with");
        size_t len = 0, j;
        long long id = 0;
        const unsigned char *b = nmzp_bin(nmzp_get(x, "bytes"), &len);
        char *l = nmzp_get_str(x, "label") ? nmzci_strdup(nmzp_get_str(x, "label"))
                  : b                      ? label_bytes(b, len)
                                           : nmzci_strdup(NMZCI_S(nmzp_get_str(x, "text")));
        int asked = 0;
        nmzp_get_int(x, "id", &id);
        nmzp_get_bool(x, "asked", &asked);
        nmzci_printf("  %7lld  %s%s\n", id, l ? l : "?",
                     strcmp(json_key, "added") && nmzp_get(x, "asked") == NULL && !nmzp_get(x, "with") && marks
                         ? "   (built on a named one)"
                         : "");
        nmzci_json_begin_obj(NULL);
        nmzci_json_int("id", id);
        nmzci_json_str("text", l ? l : "");
        if (b) hex_json("bytes", b, len);
        if (marks) nmzci_json_bool("asked", asked);
        count++;
        free(l);
        if (w && w->type == NMZP_ARRAY && w->n) {
            nmzci_json_begin_arr("with");
            for (j = 0; j < w->n; j++) {
                long long wid = 0;
                size_t wl = 0;
                const unsigned char *wb = nmzp_bin(nmzp_get(w->items[j], "bytes"), &wl);
                char *t = wb ? label_bytes(wb, wl) : nmzci_strdup(NMZCI_S(nmzp_get_str(w->items[j], "text")));
                nmzp_get_int(w->items[j], "id", &wid);
                nmzci_printf("  %7lld  %s   (built on it)\n", wid, t ? t : "?");
                nmzci_json_begin_obj(NULL);
                nmzci_json_int("id", wid);
                nmzci_json_str("text", t ? t : "");
                nmzci_json_end_obj();
                free(t);
            }
            nmzci_json_end_arr();
        }
        nmzci_json_end_obj();
    }
    nmzci_json_end_arr();
    return count;
}

static int remove_call(nmzci_state *st, int n, char **tokens, int dry, long long version, reply *rp) {
    req r;
    int k;
    begin(&r, "models.vocab_remove");
    nmzp_mw_kstr(&r.w, "name", NMZCI_S(st->remote.model));
    nmzp_mw_key(&r.w, "tokens");
    nmzp_mw_arr(&r.w);
    for (k = 0; k < n; k++) nmzp_mw_str(&r.w, tokens[k]);
    nmzp_mw_end_arr(&r.w);
    if (dry) nmzp_mw_kbool(&r.w, "dry_run", 1);
    if (version > 0) nmzp_mw_kint(&r.w, "version", version); /* what the dry run saw: the answer was about it */
    if (nmzci_remote_call(st, &r, rp)) {
        int rc = nmzci_server_error(st, rp);
        nmzci_reply_free(rp);
        return rc ? rc : 1;
    }
    return 0;
}

static int remove_remote(nmzci_state *st, int n, char **tokens, int dry, int yes) {
    reply rp;
    long long count = 0, version = 0, size = 0, target = 0;
    if (!nmzci_need_model(st) || nmzci_need_cap(st, CAP_REVIEW, "vocab remove")) return 1;
    /* the server's dry run first (also with --yes): it refuses at once what cannot be removed, and says why */
    if (remove_call(st, n, tokens, 1, 0, &rp)) return 1;
    nmzp_get_int(rp.v, "count", &count);
    nmzp_get_int(rp.v, "version", &version);
    nmzci_printf("%s from the vocabulary of %s%s: %lld token%s (the ones named and those built on them)\n",
                 dry ? "Would remove" : "To remove", NMZCI_S(st->remote.model), nmzci_remote_on(st, NULL), count,
                 count == 1 ? "" : "s");
    nmzci_json_bool("dry_run", dry);
    remote_list(nmzp_get(rp.v, "remove"), "remove");
    nmzci_json_int("count", count);
    nmzci_reply_free(&rp);
    if (dry) {
        nmzci_printf("(the places are filled again from the same data, with the next best merges)\n");
        return 0;
    }
    if (ask_remove((size_t)count, yes)) return 1;
    if (remove_call(st, n, tokens, 0, version, &rp)) return 1;
    nmzp_get_int(rp.v, "size", &size);
    nmzp_get_int(rp.v, "target", &target);
    {
        const nmzp_val *rm = nmzp_get(rp.v, "removed"), *ad = nmzp_get(rp.v, "added");
        size_t na = ad && ad->type == NMZP_ARRAY ? ad->n : 0;
        nmzci_printf("Removed from the vocabulary of %s:\n", NMZCI_S(st->remote.model));
        remote_list(rm, "removed");
        nmzci_printf("%zu new token%s fill%s their places:\n", na, na == 1 ? "" : "s", na == 1 ? "s" : "");
        remote_list(ad, "added");
    }
    nmzci_printf("The vocabulary has %lld tokens (%lld asked); the model is a new version on the server.\n", size, target);
    if (nmzp_get_str(rp.v, "note")) nmzci_printf("note: %s\n", nmzp_get_str(rp.v, "note")); /* (the server's words) */
    nmzci_json_int("size", size);
    nmzci_json_int("target", target);
    st->remote.fetched = 0, st->remote_serial++; /* (the structure the views read: changed) */
    nmzci_reply_free(&rp);
    return 0;
}

#define VOCAB_USAGE "usage: vocab remove TOKEN... [--dry-run] [--yes]"

int nmzci_cmd_vocab(nmzci_state *st, int argc, char **argv) {
    int dry = take_flag(&argc, argv, "--dry-run"), yes = take_flag(&argc, argv, "--yes"), i;
    if (argc < 2 || strcmp(argv[1], "remove")) return nmzci_fail(VOCAB_USAGE "%s", "");
    for (i = 2; i < argc; i++)
        if (!strncmp(argv[i], "--", 2) && argv[i][2])
            return nmzci_fail_hint("unknown option '%s' for vocab remove", argv[i],
                                   "vocab remove TOKEN... [--dry-run] [--yes]; a token that begins with -- is written "
                                   "as `show vocab --full` shows it");
    if (argc < 3) return nmzci_fail(VOCAB_USAGE "%s", "");
    return st->remote.active ? remove_remote(st, argc - 2, argv + 2, dry, yes)
                             : remove_local(st, argc - 2, argv + 2, dry, yes);
}
