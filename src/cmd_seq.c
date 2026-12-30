/* cmd_seq.c — commands for recurrent text models:
 *
 *   show gates  run a text through the model and summarise what the gates
 *               do: mean of every gate, the share of values near 0 / near 1,
 *               the mean forget (LSTM) or update (GRU) gate per unit, how
 *               many units stay mostly open, and the memory "half-life"
 *               of the most open ones.
 *   compare     the centrepiece of the gated layers: for 2+ trained models and the
 *               same text, how much of the LAST character's (token's) loss gradient
 *               survives k steps back — side by side, per step, along h
 *               and (for an LSTM) along the cell state c; for a Transformer
 *               at the input of its first block (attention's direct path).
 *   show attention   heatmap of one head and what every head attends to,
 *               over any text
 *   show params      parameters per layer and per component */
#include "client.h"
#include "ctx.h"
#include "nmzp.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "neuromz_layer.h"

int nmzci_net_has_attention(const nmz_net *net) { return nmzci_seq_attention_layer(net, 1) >= 0; }

int nmzci_seq_attention_layer(const nmz_net *net, int n) {
    int i;
    for (i = 0; net && i < nmz_net_layer_count(net); i++)
        if (nmz_layer_has_attention(nmz_net_layer((nmz_net *)net, i)) && --n == 0) return i;
    return -1;
}

int nmzci_seq_recurrent_layer(const nmz_net *net, int n) {
    int i;
    for (i = 0; i < nmz_net_layer_count(net); i++)
        if (nmz_layer_is_recurrent(nmz_net_layer((nmz_net *)net, i)) && --n == 0) return i;
    return -1;
}

/* text → ids in the model's units: its vocabulary and normalisation, or its tokenizer (the library's, as a
 * server's); NULL on error (message printed). `what` names the source in messages. */
static int *encode(const nmz_net *net, const char *text, size_t len, int64_t *n, const char *what) {
    int *ids = NULL;
    uint32_t bad = 0;
    if (nmz_net_encode(net, text, len, &ids, n, &bad) != NMZ_OK) {
        char lbl[24];
        if (bad)
            nmzci_eprintf("error: '%s' (U+%04X) is not in the vocabulary of %s (`show vocab` lists it)\n",
                    nmzci_char_label(bad, lbl, sizeof lbl), (unsigned)bad, what);
        else
            nmzci_lib_fail("text");
        return NULL;
    }
    return ids;
}

/* the whole file (for --data) */
static char *read_all(const char *path, size_t *len) {
    FILE *f = nmzci_fopen(path, "rb");
    char *buf = NULL;
    size_t cap = 0, n = 0;
    if (!f) {
        nmzci_fail_file(NULL, path);
        return NULL;
    }
    for (;;) {
        size_t got;
        if (n + 65536 + 1 > cap) {
            char *p = realloc(buf, cap = (n + 65536 + 1) * 2);
            if (!p) {
                free(buf);
                fclose(f);
                nmzci_fail("out of memory%s", NULL);
                return NULL;
            }
            buf = p;
        }
        got = fread(buf + n, 1, 65536, f);
        n += got;
        if (got < 65536) break;
    }
    fclose(f);
    buf[n] = '\0';
    *len = n;
    return buf;
}

/* --text TEXT, or --data FILE [--from K] [--chars N] (characters, not bytes) */
typedef struct text_src {
    const char *text, *data;
    int64_t from, chars;
    char *owned; /* file contents */
    const char *s;
    size_t len;
} text_src;

static int text_src_option(int argc, char **argv, int *i, text_src *ts) {
    const char *a = argv[*i], *v;
    if (strcmp(a, "--text") && strcmp(a, "--data") && strcmp(a, "--from") && strcmp(a, "--chars")) return 0;
    if (!(v = nmzci_opt_value(argc, argv, i))) return -1;
    if (!strcmp(a, "--text")) ts->text = v;
    else if (!strcmp(a, "--data")) ts->data = v;
    else if (!strcmp(a, "--from")) {
        if (!nmzci_parse_int(v, 0, INT64_MAX, &ts->from))
            return nmzci_fail("--from needs a character offset >= 0, got '%s'", v), -1;
    } else if (!nmzci_parse_int(v, 2, INT64_MAX, &ts->chars)) {
        return nmzci_fail("--chars needs a number >= 2, got '%s'", v), -1;
    }
    return 1;
}

/* resolve to UTF-8 bytes: the text, or chars [from, from+chars) of the file.
 * Without --text and --data, a model that remembers its training data
 * (its data file's path) uses a short excerpt of it: at most `auto_chars`. */
static int text_src_load(text_src *ts, int64_t default_chars, const nmz_net *net, int64_t auto_chars) {
    size_t i, start = 0, end;
    int64_t c = 0;
    if (ts->text) {
        ts->s = ts->text;
        ts->len = strlen(ts->text);
        return 0;
    }
    if (!ts->data && net && nmz_net_data_path(net)) {
        ts->data = nmz_net_data_path(net);
        if (!nmzci_file_exists(ts->data))
            return nmzci_fail("this model was trained on %s, which no longer exists; give --text \"...\" or --data FILE",
                            ts->data);
        if (!ts->chars) ts->chars = auto_chars < default_chars ? auto_chars : default_chars;
        nmzci_printf("(no --text or --data: using %" PRId64 " characters of the training data, %s)\n", ts->chars, ts->data);
    }
    if (!ts->data) return nmzci_fail("give a text: --text \"...\" or --data FILE [--from K] [--chars N]%s", NULL);
    if (!(ts->owned = read_all(ts->data, &ts->len))) return 1;
    if (!ts->chars) ts->chars = default_chars;
    /* character offsets → byte offsets (UTF-8 lead bytes start characters) */
    for (i = 0; i < ts->len; i++)
        if (((unsigned char)ts->owned[i] & 0xC0) != 0x80 && c++ == ts->from) break;
    start = i;
    c = 0;
    for (end = start; end < ts->len; end++)
        if (((unsigned char)ts->owned[end] & 0xC0) != 0x80 && c++ == ts->chars) break;
    if (start >= ts->len) return nmzci_fail("--from is beyond the end of %s", ts->data);
    ts->s = ts->owned + start;
    ts->len = end - start;
    return 0;
}

/* ---------------------------------------------------------- show gates */


/* a server's model is examined there: the server computes the numbers (structure here, values there) */
static int on_server(const nmzci_state *st) { return st->remote.active && nmz_net_is_structure_only(st->net); }

/* the text of ts as a string of its own (a server takes it as one) */
static char *text_copy(const text_src *ts) {
    char *t = malloc(ts->len + 1);
    if (!t) {
        nmzci_fail("out of memory%s", NULL);
        return NULL;
    }
    memcpy(t, ts->s, ts->len);
    t[ts->len] = '\0';
    return t;
}

int nmzci_show_gates(nmzci_state *st, int argc, char **argv) {
    text_src ts;
    nmz_gate_stats gs;
    int *ids = NULL, i, rc = 1, gated = 0, remote;
    int64_t n = 0;
    const char *dataset = ""; /* (the context's, whole) */
    char *t = NULL;
    const char *source;
    double t0;
    memset(&ts, 0, sizeof ts);
    memset(&gs, 0, sizeof gs);
    if (!nmzci_need_net(st)) return 1;
    remote = on_server(st);
    if (!nmz_net_unit_count(st->net) || !nmz_net_is_sequence(st->net))
        return nmzci_fail("show gates needs a text model with LSTM or GRU layers%s", NULL);
    for (i = 1; i < argc; i++) {
        int r = text_src_option(argc, argv, &i, &ts);
        if (r < 0) return 1;
        if (r == 0 && strcmp(argv[i], "gates") != 0)
            return nmzci_fail("show gates: unexpected '%s' (use --text TEXT or --data FILE [--from K] [--chars N])", argv[i]);
    }
    for (i = 0; i < nmz_net_layer_count(st->net); i++) {
        const char *ty = nmz_layer_type(nmz_net_layer(st->net, i));
        gated += !strcmp(ty, "lstm") || !strcmp(ty, "gru");
    }
    if (!gated) return nmzci_fail("this model has no gated layer (lstm or gru); a vanilla rnn has no gates%s", NULL);
    t0 = nmzci_now();
    if (remote && !ts.text && !ts.data) { /* the training data is on the server */
        if (nmzci_remote_gate_stats(st, NULL, ts.from, ts.chars, &gs, &n, &dataset)) goto out;
        nmzci_printf("(no --text or --data: using %" PRId64 " %s of the training data, dataset %s on %s)\n", n,
               nmz_net_unit_name(st->net, 1), dataset,
               nmzci_remote_where(st));
    } else {
        if (text_src_load(&ts, 20000, remote ? NULL : st->net, 2000)) goto out;
        if (remote) {
            if (!(t = text_copy(&ts)) || nmzci_remote_gate_stats(st, t, 0, 0, &gs, &n, &dataset)) goto out;
        } else {
            if (!(ids = encode(st->net, ts.s, ts.len, &n, "the model"))) goto out;
            if (n < 1) {
                nmzci_fail("the text is empty%s", NULL);
                goto out;
            }
            if (nmz_net_gate_stats(st->net, ids, n, &gs) != NMZ_OK) {
                nmzci_lib_fail("show gates");
                goto out;
            }
        }
    }
    source = ts.data ? ts.data : dataset[0] ? dataset : NULL;
    nmzci_printf("Gate activity over %" PRId64 " %s%s%s (evaluation mode, state carried through the text, %s)\n", n,
           nmz_net_unit_name(st->net, 1), source ? " of " : "", source ? source : "", CLI_DUR(nmzci_now() - t0));
    nmzci_printf("A gate value is a fraction: 0 = closed (blocks), 1 = open (passes everything).\n");
    {
        nmz_explain_opts eo = nmzci_explain_opts();
        if (nmz_explain_gates(&gs, st->net, &eo, nmzci_print_line, NULL) != NMZ_OK) {
            nmzci_lib_fail("show gates");
            goto out;
        }
    }
    nmzci_json_begin_arr("gated_layers");
    for (i = 0; i < gs.n; i++) {
        nmzci_json_begin_obj(NULL);
        nmzci_json_int("layer", gs.layers[i].layer);
        nmzci_json_str("type", gs.layers[i].lstm ? "lstm" : "gru");
        nmzci_json_int("units", gs.layers[i].units);
        nmzci_json_end_obj();
    }
    nmzci_json_end_arr();
    rc = 0;
out:
    nmz_gate_stats_free(&gs);
    free(ids);
    free(t);
    free(ts.owned);
    return rc;
}

/* ------------------------------------------------------------- compare */

typedef struct cmp_model {
    const char *path;
    nmz_net *net;
    nmz_survival sv;
    double loss;
    char desc[96];   /* (made from a layer type and two numbers: they fit) */
    char letter[16]; /* A..Z, then AA, AB, ... as a spreadsheet's columns (an int's number of models: 7 letters) */
} cmp_model;

/* model i's letters: A..Z, AA..AZ, BA, ... (it was one letter, A..F: compare took at most 6 models) */
static void model_letters(int64_t i, char *out, size_t n) {
    char rev[16];
    size_t k = 0, j;
    int64_t v = i + 1;
    while (v > 0 && k < sizeof rev) {
        v--;
        rev[k++] = (char)('A' + v % 26);
        v /= 26;
    }
    for (j = 0; j < k && j + 1 < n; j++) out[j] = rev[k - 1 - j];
    out[j < n ? j : n - 1] = '\0';
}

/* a comparison's numbers for one model: here (the library's nmz_net_survival), or computed by the server */
static int survival_of(cmp_model *m, const int *ids, int64_t T, int layer_n) {
    if (nmz_net_survival(m->net, ids, T, layer_n, &m->sv, &m->loss) == NMZ_OK) return 0;
    return nmzci_lib_fail(m->path);
}

/* one number per step, a bin of float64 (PROTOCOL §12.6), or nil */
static int doubles_of(const nmzp_val *a, int64_t T, double **out) {
    size_t n = 0;
    const unsigned char *b = nmzp_bin(a, &n);
    *out = NULL;
    if (!a || nmzp_is_nil(a)) return 0;
    if (!b || n != (size_t)T * 8 || !(*out = malloc((size_t)T * sizeof **out))) return 1;
    nmzp_f64_read(b, (size_t)T, *out);
    return 0;
}

static int survival_remote(nmzci_state *st, cmp_model *m, const int *ids, int64_t T, int layer_n) {
    nmzp_val *v = NULL;
    const unsigned char *nk;
    size_t nn = 0;
    long long x = 0;
    int bad, wide = 0;
    if (nmzci_remote_survival(st, m->path, ids, T + 1, layer_n, &v)) return 1;
    nmzp_get_int(v, "steps", &x);
    m->sv.T = x;
    nmzp_get_int(v, "layer", &x);
    m->sv.layer = (int)x;
    nmzp_get_int(v, "units", &x);
    m->sv.units = x;
    nmzp_get_num(v, "loss", &m->loss);
    snprintf(m->sv.kind, sizeof m->sv.kind, "%s", nmzp_get_str(v, "kind") ? nmzp_get_str(v, "kind") : "");
    bad = m->sv.T != T || doubles_of(nmzp_get(v, "h"), T, &m->sv.h) || doubles_of(nmzp_get(v, "c"), T, &m->sv.c) ||
          doubles_of(nmzp_get(v, "gate_prod"), T, &m->sv.gate_prod) || doubles_of(nmzp_get(v, "x"), T, &m->sv.x) ||
          !m->sv.h;
    nk = nmzp_bin(nmzp_get(v, "n_keep"), &nn); /* a bin of int32, or nil; of int64 with "wide": true (1.3) */
    if (nmzp_get_bool(v, "wide", &wide) != 1) wide = 0;
    if (!bad) nmzci_read_n_keep(nk, nn, T, wide != 0, &m->sv.n_keep);
    nmzp_val_free(v);
    if (bad) return nmzci_fail("the server's numbers for %s cannot be read", m->path);
    return 0;
}

/* print s left-aligned in w display columns (UTF-8 aware) */
static void put_pad(const char *s, int w, int right) {
    int n = 0, q;
    for (q = 0; s[q]; q++) n += ((unsigned char)s[q] & 0xC0) != 0x80;
    if (right) nmzci_printf("%*s%s", n < w ? w - n : 0, "", s);
    else nmzci_printf("%s%*s", s, n < w ? w - n : 0, "");
}

/* unit `id` of the model in a cell of w columns: its label (`show vocab`'s, a token's text), cut with an ellipsis
 * when longer */
static void put_unit_cell(const nmz_net *net, int id, int w) {
    char lbl[160];
    int n = 0, q, cut;
    nmz_net_unit_label(net, id, nmzci_print_is_ascii(), lbl, sizeof lbl);
    for (q = 0; lbl[q]; q++) n += ((unsigned char)lbl[q] & 0xC0) != 0x80;
    if (n <= w) {
        put_pad(lbl, w, 0);
        return;
    }
    for (q = 0, cut = 0; lbl[q]; q++) /* the first w - 1 characters, then the ellipsis */
        if (((unsigned char)lbl[q] & 0xC0) != 0x80 && ++cut == w) break;
    lbl[q] = '\0';
    nmzci_printf("%s%s", lbl, nmzci_sym("…", "~"));
}

static const char *base_name(const char *p) {
    const char *b = strrchr(p, '/');
    return b ? b + 1 : p;
}

/* one series = one path of one model */
typedef struct series {
    const cmp_model *m;
    const double *v; /* norms (or the product of gates) per step */
    char label[32]; /* (a model's letters, a space and a path's name: "lstm c", "prod z") */
    int is_prod;
} series;

static double rel(const series *s, int64_t t, int64_t T) {
    if (s->is_prod) return s->v[t];
    return s->v[T - 1] > 0 ? s->v[t] / s->v[T - 1] : 0;
}

/* sparkline over steps back 0 … T−1 on a log axis 1 … lo */
static void spark(const series *s, int64_t T, double lo) {
    static const char *const blocks[8] = {"▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"};
    static const char ascii[] = " .:-=+*#";
    int64_t k;
    for (k = 0; k < T; k++) {
        double r = rel(s, T - 1 - k, T), f = r > 0 ? 1.0 - log10(r) / log10(lo) : 0;
        int b = (int)(f * 8);
        if (f <= 0 || r <= 0) {
            nmzci_fputs_out(" ");
            continue;
        }
        if (b > 7) b = 7;
        if (b < 0) b = 0;
        if (nmzci_print_is_ascii())
            nmzci_putchar(ascii[b]);
        else
            nmzci_fputs_out(blocks[b]);
    }
}

static int64_t steps_until(const series *s, int64_t T, double frac) {
    int64_t k;
    for (k = 1; k < T; k++)
        if (rel(s, T - 1 - k, T) < frac) return k;
    return -1;
}

int cmd_compare(nmzci_state *st, int argc, char **argv) {
    cmp_model *ms = NULL; /* (as many as named: it was ms[6], and more than 6 refused) */
    series *se = NULL;    /* (3 a model at most: h, c, the gates' product) */
    text_src ts;
    int nm = 0, i, rc = 1, *ids0 = NULL, full = nmzci_full(), cw; /* (nm: at most argc's) */
    int64_t k, T = 0, n0 = 0, ns = 0; /* (ns: up to 3 a model) */
    int64_t layer_n = 1;
    double lo = 1e-6;
    int remote = st->remote.active; /* the models are a server's: their names */
    memset(&ts, 0, sizeof ts);
    if (!(ms = calloc((size_t)(argc > 1 ? argc : 1), sizeof *ms)) ||
        !(se = calloc((size_t)(argc > 1 ? argc : 1) * 3, sizeof *se))) {
        nmzci_fail("out of memory for the models%s", NULL);
        goto out;
    }
    for (i = 1; i < argc; i++) {
        int r = text_src_option(argc, argv, &i, &ts);
        if (r < 0) goto out;
        if (r) continue;
        if (!strcmp(argv[i], "--layer")) {
            const char *v = nmzci_opt_value(argc, argv, &i);
            if (!v || !nmzci_parse_int(v, 1, INT_MAX, &layer_n)) {
                if (v) nmzci_fail("--layer needs a positive integer, got '%s'", v);
                goto out;
            }
        } else if (nmzci_is_option(argv[i])) {
            nmzci_fail("unknown option '%s' for compare (see `help compare`)", argv[i]);
            goto out;
        } else {
            ms[nm].path = argv[i];
            model_letters(nm, ms[nm].letter, sizeof ms[nm].letter);
            nm++;
        }
    }
    if (nm < 1) {
        nmzci_fail("usage: compare MODEL.nmz [MODEL.nmz ...] --text \"...\" | --data FILE [--from K] [--chars N]%s", NULL);
        goto out;
    }
    if (text_src_load(&ts, 65, NULL, 0)) goto out;
    for (i = 0; i < nm; i++) {
        int *ids, li;
        int64_t n;
        if (remote ? nmzci_remote_structure(st, ms[i].path, &ms[i].net) != 0
                   : nmz_net_load(&ms[i].net, ms[i].path) != NMZ_OK) {
            if (!remote) nmzci_lib_fail(ms[i].path);
            goto out;
        }
        if (!nmz_net_unit_count(ms[i].net) || !nmz_net_is_sequence(ms[i].net)) {
            nmzci_eprintf("error: %s is not a text model\n", ms[i].path);
            goto out;
        }
        if (!(ids = encode(ms[i].net, ts.s, ts.len, &n, ms[i].path))) goto out;
        if (n < 3) {
            free(ids);
            nmzci_fail("the text needs at least 3 %s", nmz_net_unit_name(ms[i].net, 1));
            goto out;
        }
        if (i == 0) {
            n0 = n;
            ids0 = ids; /* kept for printing (model A's units) */
        } else if (n != n0 || strcmp(nmz_net_unit_name(ms[0].net, 0), nmz_net_unit_name(ms[i].net, 0)) != 0) {
            nmzci_eprintf("error: %s reads the text as %" PRId64 " %s, %s as %" PRId64 " %s: compare models with the same text "
                            "settings\n", ms[0].path, n0, nmz_net_unit_name(ms[0].net, 1), ms[i].path, n,
                    nmz_net_unit_name(ms[i].net, 1));
            free(ids);
            goto out;
        }
        T = n - 1;
        k = remote ? survival_remote(st, &ms[i], ids, T, (int)layer_n) : survival_of(&ms[i], ids, T, (int)layer_n);
        if (i) free(ids);
        if (k) goto out;
        li = ms[i].sv.layer;
        if (!strcmp(ms[i].sv.kind, "gpt")) {
            int nb = 0;
            while (nmzci_seq_attention_layer(ms[i].net, nb + 1) >= 0) nb++;
            snprintf(ms[i].desc, sizeof ms[i].desc, "transformer, %d block%s, %" PRId64 " parameters", nb, nb == 1 ? "" : "s",
                     nmz_net_param_count(ms[i].net));
        } else {
            nmz_layer *l = nmz_net_layer(ms[i].net, li);
            int stacked = nmzci_seq_recurrent_layer(ms[i].net, 2) >= 0;
            snprintf(ms[i].desc, sizeof ms[i].desc, "%s %" PRId64 "%s, %" PRId64 " parameters", nmz_layer_type(l),
                     nmz_layer_output_size(l), stacked ? " (stacked)" : "", nmz_net_param_count(ms[i].net));
        }
    }
    /* the series: h of every model; c and Π f of an LSTM; Π z of a GRU */
    for (i = 0; i < nm; i++) {
        series *s = &se[ns++];
        s->m = &ms[i];
        s->v = ms[i].sv.h;
        if (!strcmp(ms[i].sv.kind, "gpt"))
            snprintf(s->label, sizeof s->label, "%s gpt x", ms[i].letter);
        else
            snprintf(s->label, sizeof s->label, "%s %s h", ms[i].letter, ms[i].sv.kind);
        if (ms[i].sv.c) {
            s = &se[ns++];
            s->m = &ms[i];
            s->v = ms[i].sv.c;
            snprintf(s->label, sizeof s->label, "%s lstm c", ms[i].letter);
        }
        if (ms[i].sv.gate_prod) {
            s = &se[ns++];
            s->m = &ms[i];
            s->v = ms[i].sv.gate_prod;
            s->is_prod = 1;
            snprintf(s->label, sizeof s->label, "%s %s", ms[i].letter,
                     ms[i].sv.c ? nmzci_sym("Π f", "prod f") : nmzci_sym("Π z", "prod z"));
        }
    }
    nmzci_printf("GRADIENT SURVIVAL   how much of the LAST %s's loss gradient reaches each earlier step\n\n",
           nmz_net_unit_name(ms[0].net, 0));
    nmzci_printf("text (%" PRId64 " steps; the models predict the last %s from all before it):\n  ", T, nmz_net_unit_name(ms[0].net, 0));
    nmzci_fwrite_out(ts.s, 1, ts.len);
    for (k = 0, i = 0; i < nm; i++) k += !strcmp(ms[i].sv.kind, "gpt");
    if (k == nm)
        nmzci_printf("\n\nmodels (the input of the first block of each):\n");
    else if (k)
        nmzci_printf("\n\nmodels (recurrent layer %" PRId64 " of each; a Transformer at the input of its first block):\n",
                     layer_n);
    else
        nmzci_printf("\n\nmodels (recurrent layer %" PRId64 " of each):\n", layer_n);
    nmzci_json_begin_arr("models");
    for (i = 0; i < nm; i++) {
        nmzci_printf("  %s  %-20s %-36s loss of the last prediction %.3f\n", ms[i].letter, base_name(ms[i].path), ms[i].desc,
               ms[i].loss);
        nmzci_json_begin_obj(NULL);
        nmzci_json_str("file", ms[i].path);
        nmzci_json_str("kind", ms[i].sv.kind);
        nmzci_json_num("last_loss", ms[i].loss);
        if (ms[i].sv.h && T > 1) nmzci_json_num("h_left", ms[i].sv.h[0] / (ms[i].sv.h[T - 1] > 0 ? ms[i].sv.h[T - 1] : 1));
        nmzci_json_end_obj();
    }
    nmzci_json_end_arr();
    nmzci_printf("\n|dL/dh| (and |dL/dc|) k steps back, relative to the last step: 1 = all of it, 0.01 = 1%%.\n");
    for (i = 0; nmzci_explain() && i < nm; i++) /* the legends: --explain */
        if (!strcmp(ms[i].sv.kind, "gpt")) {
            nmzci_printf("gpt x: for a Transformer, |dL/dx_t| at the input of its first block (embedding + position\n"
                   "vector): there is no chain of steps, attention reaches every earlier position directly.\n");
            break;
        }
    if (nmzci_explain())
        nmzci_printf("%s f / %s z: the mean product of the forget / update gates over those k steps - what the\n"
               "cell-state (LSTM) or direct (GRU) path alone would pass back.\n",
               nmzci_sym("Π", "prod"), nmzci_sym("Π", "prod"));
    nmzci_printf("\n");
    cw = nmz_net_vocab(ms[0].net) ? 5 : 10; /* a character's column, a token's text */
    nmzci_printf("  %4s  %-*s", "back", cw, cw == 5 ? "char" : "token");
    for (k = 0; k < ns; k++) {
        nmzci_putchar(' ');
        put_pad(se[k].label, 10, 1);
    }
    nmzci_printf("\n");
    for (k = 0; k < T; k++) {
        int64_t t = T - 1 - k, j;
        if (!full && k > 12 && k != T - 1 && k % (T > 100 ? 16 : 8) != 0) continue;
        nmzci_printf("  %4" PRId64 "  ", k);
        put_unit_cell(ms[0].net, ids0[t], cw);
        for (j = 0; j < ns; j++) {
            double r = rel(&se[j], t, T);
            char b[24];
            if (r >= 0.01 || r == 0)
                snprintf(b, sizeof b, "%.3f", r);
            else
                snprintf(b, sizeof b, "%.1e", r);
            nmzci_printf(" %10s", b);
        }
        nmzci_printf("\n");
    }
    if (!full && T > 14) nmzci_printf("  (every %dth step after 12; --full prints all)\n", T > 100 ? 16 : 8);
    nmzci_printf("\nthe same on a log scale, one column per step back (0 at the left; '%s' = 1, empty = below %.0e):\n",
           nmzci_sym("█", "#"), lo);
    for (k = 0; k < ns; k++) {
        nmzci_printf("  ");
        put_pad(se[k].label, 10, 0);
        nmzci_putchar(' ');
        spark(&se[k], T, lo);
        nmzci_printf("\n");
    }
    {
        int64_t k0 = T - 1 > 32 ? 16 : (T - 1) / 2;
        nmzci_printf("\nsummary\n");
        nmzci_printf("  %-10s %12s %13s %13s %13s %13s\n", "", "x per step", "x/step k>=", "left at", "left at",
               "< 1% after");
        nmzci_printf("  %-10s %12s %13" PRId64 " %13s %13s %13s\n", "", "(all)", k0, "k=10", "k=end", "");
        for (k = 0; k < ns; k++) {
            double left, per = nmz_survival_rate(se[k].v, T, &left), far, a = rel(&se[k], T - 1 - k0, T);
            int64_t u = steps_until(&se[k], T, 0.01);
            char b1[24], b2[24], b3[24], b4[40], b5[24]; /* (b4: a 64-bit count of steps) */
            if (se[k].is_prod) {
                per = T > 1 && se[k].v[0] > 0 ? pow(se[k].v[0], 1.0 / (double)(T - 1)) : NAN;
                left = se[k].v[0];
            }
            far = a > 0 && rel(&se[k], 0, T) > 0 && T - 1 > k0 ? pow(rel(&se[k], 0, T) / a, 1.0 / (double)(T - 1 - k0)) : NAN;
            snprintf(b1, sizeof b1, "x%.3f", per);
            snprintf(b5, sizeof b5, "x%.3f", far);
            snprintf(b2, sizeof b2, "%.2g", T > 10 ? rel(&se[k], T - 1 - 10, T) : NAN);
            snprintf(b3, sizeof b3, "%.2g", left);
            if (u < 0)
                snprintf(b4, sizeof b4, "never (>%" PRId64 ")", T - 1);
            else
                snprintf(b4, sizeof b4, "%" PRId64 " steps", u);
            nmzci_printf("  ");
            put_pad(se[k].label, 10, 0);
            nmzci_printf(" %12s %13s %13s %13s %13s\n", b1, b5, b2, b3, b4);
        }
        for (i = 0; i < nm; i++)
            if (ms[i].sv.n_keep)
                nmzci_printf("  %s: %" PRId64 " of %" PRId64 " %ss keep at least half along the %s path over all %" PRId64
                             " steps (%s >= 0.5)\n",
                       ms[i].letter, ms[i].sv.n_keep[0], ms[i].sv.units, ms[i].sv.c ? "cell" : "unit",
                       ms[i].sv.c ? "cell-state" : "direct", T - 1,
                       ms[i].sv.c ? nmzci_sym("Π f", "prod f") : nmzci_sym("Π z", "prod z"));
    }
    if (nmzci_explain())
    nmzci_printf("\n  (\"x per step\": the geometric mean of the per-step factor, over all steps and from the\n"
           "  k in the header on; \"left at k\": the relative size k steps back. A vanilla RNN multiplies the\n"
           "  gradient by W_hh%s and tanh' at every step, so it shrinks geometrically; an LSTM's cell state only\n"
           "  multiplies it by f, and a GRU's direct path by z: units whose gate stays near 1 carry it far back.)\n",
           nmzci_sym("ᵀ", "^T"));
    for (i = 0; nmzci_explain() && i < nm; i++)
        if (!strcmp(ms[i].sv.kind, "gpt")) {
            nmzci_printf("  (A Transformer has no per-step factor: the last position's query reaches position t in one\n"
                   "  attention step, so what arrives at t is set by how strongly the layers attend there, not by\n"
                   "  the distance. The \"x per step\" columns are only a summary of that profile.)\n");
            break;
        }
    rc = 0;
out:
    for (i = 0; ms && i < nm; i++) {
        nmz_survival_free(&ms[i].sv);
        nmz_net_free(ms[i].net);
    }
    free(ms);
    free(se);
    free(ids0);
    free(ts.owned);
    return rc;
}

/* ------------------------------------------------------- show attention */

int nmzci_show_attention(nmzci_state *st, int argc, char **argv) {
    text_src ts;
    nmz_attn_stats as;
    nmz_tensor w = NMZ_TENSOR_EMPTY;
    int i, *ids = NULL, *first = NULL, rc = 1, layer, remote;
    int64_t n = 0, W;
    int64_t layer_n = 1, head_n = 1;
    const char *dataset = ""; /* (the context's, whole) */
    char *t = NULL;
    const char *source;
    double t0 = nmzci_now();
    memset(&ts, 0, sizeof ts);
    memset(&as, 0, sizeof as);
    if (!nmzci_need_net(st)) return 1;
    remote = on_server(st);
    if (!nmz_net_unit_count(st->net) || !nmzci_net_has_attention(st->net))
        return nmzci_fail("show attention needs a Transformer text model (e.g. new --preset char-gpt)%s", NULL);
    for (i = 2; i < argc; i++) {
        int r = text_src_option(argc, argv, &i, &ts);
        if (r < 0) return 1;
        if (r) continue;
        if (!strcmp(argv[i], "--layer") || !strcmp(argv[i], "--head")) {
            const char *val = nmzci_opt_value(argc, argv, &i);
            int64_t *dst = !strcmp(argv[i - 1], "--layer") ? &layer_n : &head_n;
            if (!val || !nmzci_parse_int(val, 1, INT_MAX, dst)) /* (a layer's, a head's number: ints) */
                return val ? nmzci_fail("--layer/--head need a positive integer (1-based), got '%s'", val) : 1;
        } else {
            return nmzci_fail("show attention takes --text T | --data FILE [--from K] [--chars N], --layer N, --head H, "
                            "--full; got '%s'", argv[i]);
        }
    }
    layer = nmzci_seq_attention_layer(st->net, (int)layer_n);
    if (layer < 0) return nmzci_fail("--layer: the model has fewer attention layers (blocks)%s", NULL);
    if (remote && !ts.text && !ts.data) { /* the training data is on the server */
        if (nmzci_remote_attention_stats(st, NULL, ts.from, ts.chars, (int)layer_n, (int)head_n, &as, &first, &n, &dataset))
            goto out;
        nmzci_printf("(no --text or --data: using %" PRId64 " %s of the training data, dataset %s on %s)\n", n,
               nmz_net_unit_name(st->net, 1), dataset,
               nmzci_remote_where(st));
    } else {
        if (text_src_load(&ts, 4000, remote ? NULL : st->net, 2000)) goto out;
        if (remote) {
            if (!(t = text_copy(&ts)) ||
                nmzci_remote_attention_stats(st, t, 0, 0, (int)layer_n, (int)head_n, &as, &first, &n, &dataset))
                goto out;
        } else {
            if (!(ids = encode(st->net, ts.s, ts.len, &n, "the model"))) goto out;
            if (n < 3) {
                nmzci_fail("the text needs at least 3 %s", nmz_net_unit_name(st->net, 1));
                goto out;
            }
            if (nmz_net_attention_stats(st->net, ids, n, layer, (int)head_n - 1, &as) != NMZ_OK) {
                nmzci_lib_fail("show attention");
                goto out;
            }
            first = ids; /* the first window starts the text */
            ids = NULL;
        }
    }
    if (head_n > as.heads) {
        nmzci_eprintf("error: --head %" PRId64 ": layer %" PRId64 " has %d heads\n", head_n, layer_n, as.heads);
        goto out;
    }
    W = as.window;
    source = ts.data ? ts.data : dataset[0] ? dataset : NULL;
    nmzci_printf("Attention over %" PRId64 " %s%s%s (%" PRId64 " window%s of up to %" PRId64 " positions, evaluation mode, %s)\n",
           n,
           nmz_net_unit_name(st->net, 1), source ? " of " : "", source ? source : "", (n + W - 1) / W, (n + W - 1) / W == 1 ? "" : "s", W,
           CLI_DUR(nmzci_now() - t0));
    nmzci_json_int(nmz_net_unit_name(st->net, 1), n); /* "characters" or "tokens" */
    nmzci_json_int("window", W);
    nmzci_json_int("layer", layer_n);
    nmzci_json_int("head", head_n);
    {
        nmz_explain_opts eo = nmzci_explain_opts();
        if (nmz_explain_attention(&as, first, (int)layer_n, (int)head_n, st->net, &eo, nmzci_print_line, NULL) != NMZ_OK) {
            nmzci_lib_fail("show attention");
            goto out;
        }
    }
    rc = 0;
out:
    nmz_attn_stats_free(&as);
    nmz_tensor_free(&w);
    free(ids);
    free(first);
    free(t);
    free(ts.owned);
    return rc;
}

/* ---------------------------------------------------------- show params */

static const char *component(const nmz_layer *l, const char *pname) {
    const char *t = nmz_layer_type(l);
    if (!strcmp(t, "embedding")) return "embedding";
    if (!strcmp(t, "posenc")) return "positions";
    if (!strcmp(t, "layernorm") || !strncmp(pname, "ln", 2)) return "layernorm";
    if (!strcmp(t, "attention") || !strncmp(pname, "attn.", 5)) return "attention";
    if (!strcmp(t, "ffn") || !strncmp(pname, "ffn.", 4)) return "feed-forward";
    if (!strcmp(t, "dense") || !strcmp(t, "tied_output")) return "output";
    if (nmz_layer_is_recurrent(l)) return "recurrent";
    if (!strcmp(t, "conv2d")) return "convolution";
    return "other";
}

int nmzci_show_params(nmzci_state *st) {
    static const char *const comps[] = {"embedding", "positions", "attention", "feed-forward", "layernorm", "output",
                                        "recurrent", "convolution", "other"};
    int64_t total = nmz_net_param_count(st->net), sums[9] = {0};
    const nmz_train_opts *o = nmz_net_train_config(st->net);
    int i, j, c, tied = -1;
    nmzci_printf("Parameters of %s: %" PRId64 " in total\n\n", st->path ? st->path : "the network", total);
    nmzci_printf("  %-5s %-12s %-12s %-14s %10s %7s  %s\n", "layer", "type", "name", "shape", "count", "share",
           "AdamW decay");
    nmzci_json_int("params", (long long)total);
    nmzci_json_begin_arr("parameters");
    for (i = 0; i < nmz_net_layer_count(st->net); i++) {
        nmz_layer *l = nmz_net_layer(st->net, i);
        if (!strcmp(nmz_layer_type(l), "tied_output")) tied = i;
        for (j = 0; j < nmz_layer_param_count(l); j++) {
            const nmz_tensor *t = nmz_layer_param_value(l, j);
            const char *name = nmz_layer_param_name(l, j), *comp = component(l, name);
            char shape[NMZ_MAX_RANK * 21 + 1]; /* (each dimension an int64's 20 characters and its x: it was shape[48],
                                                 * so a shape of large 64-bit dimensions was cut) */
            int d, w = 0;
            for (d = 0; d < t->rank; d++)
                w += snprintf(shape + w, sizeof shape - (size_t)w, d ? "x%" PRId64 : "%" PRId64, t->shape[d]);
            for (c = 0; c < 9; c++)
                if (!strcmp(comps[c], comp)) sums[c] += t->size;
            nmzci_printf("  %-5d %-12s %-12s %-14s %10" PRId64 " %6.1f%%  %s\n", i, nmz_layer_type(l), name, shape, t->size,
                   100.0 * (double)t->size / (double)(total ? total : 1),
                   nmz_layer_param_decays(l, j, o->decay_all) ? "yes" : "no");
            nmzci_json_begin_obj(NULL);
            nmzci_json_int("layer", i);
            nmzci_json_str("type", nmz_layer_type(l));
            nmzci_json_str("name", name);
            nmzci_json_str("shape", shape);
            nmzci_json_int("count", (long long)t->size);
            nmzci_json_str("component", comp);
            nmzci_json_bool("decay", nmz_layer_param_decays(l, j, o->decay_all));
            nmzci_json_end_obj();
        }
    }
    nmzci_json_end_arr();
    nmzci_printf("\n  by component:\n");
    for (c = 0; c < 9; c++)
        if (sums[c]) {
            int bar = (int)(40.0 * (double)sums[c] / (double)(total ? total : 1) + 0.5), b;
            nmzci_printf("  %-13s %10" PRId64 " %6.1f%%  ", comps[c], sums[c], 100.0 * (double)sums[c] / (double)(total ? total : 1));
            for (b = 0; b < bar; b++) nmzci_fputs_out(nmzci_sym("█", "#"));
            nmzci_printf("\n");
        }
    if (tied >= 0 && nmzci_explain())
        nmzci_printf("\n  The output (layer %d) reuses the embedding matrix: its %" PRId64 " x %" PRId64
               " weights are counted once, under\n"
               "  embedding; without tying the output would add another %" PRId64 ".\n",
               tied, nmz_layer_param_value(nmz_net_layer(st->net, 0), 0)->shape[0],
               nmz_layer_param_value(nmz_net_layer(st->net, 0), 0)->shape[1],
               nmz_layer_param_value(nmz_net_layer(st->net, 0), 0)->size);
    if (nmz_net_context_length(st->net) > 0)
        nmzci_printf("  Context window: %" PRId64 " positions. \"AdamW decay\" = whether weight decay applies (%s).\n",
               nmz_net_context_length(st->net), o->decay_all ? "--decay-all: every parameter" : "weight matrices only");
    return 0;
}
