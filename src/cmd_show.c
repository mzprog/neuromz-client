/* cmd_show.c — `show` and `pack` (commands.c has the other commands). */
#include "client.h"
#include "ctx.h"
#include "remote.h"

#include <limits.h>
#include <math.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>

#include "neuromz_layer.h" /* layer shapes for `show` */
#include "commands.h"

/* ------------------------------------------------------------------ show */

static void show_filters(nmzci_state *st) {
    int li, found = 0;
    for (li = 0; li < nmz_net_layer_count(st->net); li++) {
        nmz_layer *l = nmz_net_layer(st->net, li);
        const nmz_tensor *W;
        int64_t F, C, kh, kw, f, c, y;
        int per_row = 8, wd;
        if (strcmp(nmz_layer_type(l), "conv2d")) continue;
        if (!found) nmzci_json_begin_arr("conv_layers");
        found = 1;
        W = nmz_layer_param_value(l, 0);
        F = W->shape[0];
        C = W->shape[1];
        kh = W->shape[2];
        kw = W->shape[3];
        nmzci_json_begin_obj(NULL);
        nmzci_json_int("layer", li);
        nmzci_json_int("filters", F);
        nmzci_json_int("channels", C);
        nmzci_json_int("kernel_h", kh);
        nmzci_json_int("kernel_w", kw);
        nmzci_json_floats("weights", W->data, W->size);
        nmzci_json_end_obj();
        nmzci_printf("[layer %d] conv2d: %" PRId64 " filters of %" PRId64 "x%" PRId64 " over %" PRId64 " channel(s)   (each "
               "filter scaled to its own min..max: ' ' lowest, '@' highest)\n", li, F, kh, kw, C);
        wd = kw < INT_MAX / 2 - 3 ? (int)(kw * 2 + 3) : INT_MAX; /* (a printf width is an int) */
        for (c = 0; c < 1; c++) {
            int64_t f0;
            if (C > 1)
                nmzci_printf("  input channel 1 of %" PRId64 " (each filter has one %" PRId64 "x%" PRId64 " kernel per input "
                             "channel)\n", C, kh, kw);
            for (f0 = 0; f0 < F; f0 += per_row) {
                int64_t f1 = f0 + per_row < F ? f0 + per_row : F;
                nmzci_printf("  ");
                for (f = f0; f < f1; f++) nmzci_printf(" f%-*" PRId64, wd, f + 1);
                nmzci_printf("\n");
                for (y = 0; y < kh; y++) {
                    nmzci_printf("  ");
                    for (f = f0; f < f1; f++) {
                        const float *k = W->data + ((size_t)f * (size_t)C + (size_t)c) * (size_t)kh * (size_t)kw;
                        double lo = k[0], hi = k[0];
                        int64_t i, x;
                        for (i = 1; i < kh * kw; i++) {
                            if (k[i] < lo) lo = k[i];
                            if (k[i] > hi) hi = k[i];
                        }
                        nmzci_putchar('|');
                        for (x = 0; x < kw; x++) {
                            char ch = nmz_explain_heat(k[y * kw + x], lo, hi);
                            nmzci_putchar(ch);
                            nmzci_putchar(ch);
                        }
                        nmzci_printf("|  ");
                    }
                    nmzci_printf("\n");
                }
            }
        }
        for (f = 0; f < F && f < 4; f++) {
            const float *k = W->data + (size_t)f * (size_t)C * (size_t)kh * (size_t)kw;
            nmzci_printf("  filter %" PRId64 ", channel 1, row by row:", f + 1);
            for (y = 0; y < kh * kw; y++) nmzci_printf("%s%6.3f%s", y % kw ? " " : "  [", (double)k[y], y % kw == kw - 1 ? "]" : "");
            nmzci_printf("\n");
        }
        if (F > 4) nmzci_printf("  (use `show weights` for every value)\n");
    }
    if (found) nmzci_json_end_arr();
    if (!found) nmzci_printf("This network has no conv2d layers (`show weights` prints dense weights).\n");
}

/* the model's input normalization applied to a sample's values (0: none fitted, out untouched) */
static int normalized(const nmz_net *net, const float *x, int64_t n, float *out) {
    int fitted = 0;
    int64_t groups = 0, i;
    const float *off = NULL, *sc = NULL;
    if (!net || nmz_net_normalization(net, &fitted, &groups, &off, &sc) == NMZ_NORM_NONE || !fitted || groups < 1 || !off ||
        !sc)
        return 0;
    for (i = 0; i < n; i++) { /* a group per feature (the last dimension) or per input value */
        int64_t g = groups == n ? i : i % groups;
        out[i] = (x[i] - off[g]) * sc[g];
    }
    return 1;
}

/* a window's values, a row a time step, a column a feature */
static void print_window(const char *title, const char *key, const float *x, int64_t T, int64_t F, const nmz_dataset *ds) {
    int64_t t, f, nf = F < 12 ? F : 12;
    nmzci_printf("  %s:\n  %5s", title, "row");
    for (f = 0; f < nf; f++)
        nmzci_printf(" %12.12s", ds->input_names && f < ds->n_input_names && ds->input_names[f] ? ds->input_names[f] : "");
    nmzci_printf(F > nf ? " ...\n" : "\n");
    for (t = 0; t < T; t++) {
        if (t == 20 && T > 40) { /* the first and the last rows */
            nmzci_printf("  %5s (%" PRId64 " more rows; --json has them all)\n", "...", T - 40);
            t = T - 20;
        }
        nmzci_printf("  %5" PRId64, t + 1);
        for (f = 0; f < nf; f++) nmzci_printf(" %12.6g", (double)x[(size_t)t * (size_t)F + (size_t)f]);
        nmzci_printf(F > nf ? " ...\n" : "\n");
    }
    nmzci_json_floats(key, x, T * F);
}

/* show sample N --data FILE [data options]: the sample as the net sees it; with window options the window raw
 * (the file's rows), scaled (the window's scaling) and normalized (the model's input normalization) */
static int show_sample(nmzci_state *st, int64_t idx, const char *spec, const nmzci_data_opts *dop) {
    nmz_dataset *ds = NULL, *raw_ds = NULL;
    const float *x;
    float *xrow = NULL, *raw = NULL, *nx = NULL;
    int64_t i;
    int rc = 0, has_norm = 0;
    nmzci_data_opts d = *dop;
    d.inputs_only = nmzci_data_used(&d); /* the sample's inputs: the target columns may be missing */
    d.want_names = nmzci_data_used(&d);
    if (nmzci_data_check(&d)) return 1;
    if (nmzci_data_used(&d) ? nmzci_load_data_ex(st, spec, 1, &d, &ds) : nmzci_load_data(st, spec, 1, idx, d.header, 0, &ds))
        return 1;
    if (idx < 1 || idx > ds->n_samples) {
        nmzci_eprintf("error: sample %" PRId64 " is out of range (1..%" PRId64 ")\n", idx, ds->n_samples);
        nmz_dataset_free(ds);
        return 1;
    }
    if (d.windowed && (d.win.scale != NMZ_WSCALE_NONE || d.win.scale_only)) { /* the same window, not scaled */
        nmzci_data_opts r = d;
        r.win.scale = NMZ_WSCALE_NONE;
        r.win.scale_only = r.win.scale_columns = r.win.scale_ref = r.win.target_modes = NULL;
        r.win.has_range = r.win.scale_targets = 0;
        if (nmzci_load_data_ex(st, spec, 1, &r, &raw_ds)) {
            nmz_dataset_free(ds);
            return 1;
        }
    }
    xrow = malloc((size_t)ds->n_inputs * sizeof *xrow + 1);
    nx = malloc((size_t)ds->n_inputs * sizeof *nx + 1);
    raw = raw_ds ? malloc((size_t)ds->n_inputs * sizeof *raw + 1) : NULL;
    if (!xrow || !nx || (raw_ds && !raw) || nmz_dataset_inputs(ds, NULL, idx - 1, 1, xrow) != NMZ_OK ||
        (raw && nmz_dataset_inputs(raw_ds, NULL, idx - 1, 1, raw) != NMZ_OK)) {
        free(xrow);
        free(nx);
        free(raw);
        nmz_dataset_free(ds);
        nmz_dataset_free(raw_ds);
        return fail("out of memory%s", NULL);
    }
    nmz_dataset_free(raw_ds);
    x = xrow; /* (cut now from lazy windows) */
    has_norm = ds->sample_rank != 3 && normalized(st->net, x, ds->n_inputs, nx);
    nmzci_printf("Sample %" PRId64 " of %s", idx, spec);
    if (ds->n_classes)
        nmzci_printf(", label %s\n",
                     ds->class_names[nmzci_argmax(ds->y + (size_t)(idx - 1) * (size_t)ds->n_outputs, ds->n_outputs)]);
    else
        nmzci_printf("\n");
    if (ds->sample_rank == 3) {
        nmzci_printf("  +");
        for (i = 0; i < ds->sample_shape[2] * 2; i++) nmzci_putchar('-');
        nmzci_printf("+\n");
        {
            /* raw pixel values are 0..255: use a fixed scale so faint strokes stay faint */
            int64_t y, xx, w = ds->sample_shape[2];
            for (y = 0; y < ds->sample_shape[1]; y++) {
                nmzci_printf("  |");
                for (xx = 0; xx < w; xx++) {
                    char ch = nmz_explain_heat(x[y * w + xx], 0.0, 255.0);
                    nmzci_putchar(ch);
                    nmzci_putchar(ch);
                }
                nmzci_printf("|\n");
            }
        }
        nmzci_printf("  +");
        for (i = 0; i < ds->sample_shape[2] * 2; i++) nmzci_putchar('-');
        nmzci_printf("+\n");
    } else if (ds->sample_rank == 2) { /* a window: [T, F] */
        int64_t T = ds->sample_shape[0], F = ds->sample_shape[1];
        if (raw) print_window("raw (the file's rows)", "raw", raw, T, F, ds);
        print_window(raw ? "scaled (the window's scaling)" : "inputs", "scaled", x, T, F, ds);
        if (has_norm) print_window("normalized (the model's input normalization: what the first layer reads)",
                                   "normalized", nx, T, F, ds);
    } else {
        nmzci_printf("  inputs:");
        for (i = 0; i < ds->n_inputs && i < 32; i++) nmzci_printf(" %g", (double)x[i]);
        nmzci_printf(ds->n_inputs > 32 ? " ...\n" : "\n");
        if (has_norm) {
            nmzci_printf("  normalized:");
            for (i = 0; i < ds->n_inputs && i < 32; i++) nmzci_printf(" %g", (double)nx[i]);
            nmzci_printf(ds->n_inputs > 32 ? " ...\n" : "\n");
            nmzci_json_floats("normalized", nx, ds->n_inputs);
        }
    }
    if (st->net && !has_norm && ds->sample_rank != 3) {
        int fitted = 0;
        if (nmz_net_normalization(st->net, &fitted, NULL, NULL, NULL) == NMZ_NORM_NONE)
            nmzci_printf("  (the model normalizes nothing: its first layer reads these values)\n");
    }
    if (st->net) {
        int64_t n = nmz_net_output_size(st->net), k, best;
        int ncls = nmz_net_class_count(st->net);
        float *y = malloc(sizeof(float) * (size_t)n);
        /* a server's model is its structure here: the server predicts */
        int remote = nmz_net_is_structure_only(st->net) && st->remote.active,
            ok = y && (remote ? nmzci_remote_predict_one(st, x, ds->n_inputs, y, n) == 0 : nmz_net_predict(st->net, x, y) == NMZ_OK),
            classes = nmz_net_loss_kind(st->net) == NMZ_LOSS_CROSS_ENTROPY;
        if (!classes && ds->y) { /* the library's rule for accuracy: targets that are all 0 or 1 are classes too */
            size_t t, nt = (size_t)ds->n_samples * (size_t)ds->n_outputs;
            classes = 1;
            for (t = 0; t < nt && classes; t++) classes = ds->y[t] == 0.0f || ds->y[t] == 1.0f;
        }
        nmzci_json_int("sample", idx);
        nmzci_json_floats("inputs", x, ds->n_inputs);
        if (ok) nmzci_json_floats("outputs", y, n);
        if (ds->y && ds->n_outputs == n) nmzci_json_floats("targets", ds->y + (size_t)(idx - 1) * (size_t)n, n);
        if (ok && !classes) {
            /* regression (and squared error in general): the values, beside the sample's targets */
            nmzci_printf("  outputs:");
            for (k = 0; k < n && k < 32; k++) nmzci_printf(" %g", (double)y[k]);
            nmzci_printf(n > 32 ? " ...\n" : "\n");
            if (ds->y && ds->n_outputs == n) {
                const float *t = ds->y + (size_t)(idx - 1) * (size_t)n;
                nmzci_printf("  targets:");
                for (k = 0; k < n && k < 32; k++) nmzci_printf(" %g", (double)t[k]);
                nmzci_printf(n > 32 ? " ...\n" : "\n");
            }
        } else if (ok) { /* class probabilities */
            best = nmzci_argmax(y, n);
            nmzci_printf("  prediction: %s (%.1f%%)\n", ncls == n ? nmz_net_class_name(st->net, (int)best) : "", 100.0 * y[best]);
            for (k = 0; k < n && n <= 20; k++) {
                int bar = (int)(y[k] * 40 + 0.5), b;
                nmzci_printf("  %6s %6.2f%% ", ncls == n ? nmz_net_class_name(st->net, (int)k) : "", 100.0 * y[k]); /* (< ncls) */
                for (b = 0; b < bar; b++) nmzci_putchar('#');
                nmzci_printf("%s\n", k == best ? "  <" : "");
            }
        } else { /* no prediction: a server's error was printed with its reply */
            if (!y) fail("out of memory%s", NULL);
            else if (!remote) lib_fail("predict");
            rc = 1;
        }
        free(y);
    }
    free(xrow);
    free(nx);
    free(raw);
    nmz_dataset_free(ds);
    return rc;
}

static void print_shape(const nmz_layer *l) {
    int i;
    for (i = 0; i < l->in_rank; i++) {
        if (l->in_shape[i] == NMZ_ANY_LENGTH) nmzci_printf(i ? "xT" : "T");
        else nmzci_printf(i ? "x%" PRId64 : "%" PRId64, l->in_shape[i]);
    }
}

/* show importance --data FILE [--groups SPEC] [--repeats N] [--seed N] [--limit N] */
typedef struct rank_item {
    int g;
    double v;
} rank_item;

static int by_delta(const void *a, const void *b) {
    double x = ((const rank_item *)a)->v, y = ((const rank_item *)b)->v;
    return (x < y) - (x > y);
}

/* what a group's loss increase says, each verdict with a reason that holds: with an
 * interval (2+ repeats) it is above 0, reaches 0, or lies below 0; with one repeat there is no
 * interval, only the one increase (exactly none, or its sign) */
enum { V_RAISES, V_NO_EFFECT, V_BELOW, V_UNCHANGED, V_ONE_UP, V_ONE_DOWN, V_NAN, N_VERDICTS };
static const struct {
    const char *json, *label, *footer;
} k_verdict[N_VERDICTS] = {
    {"raises_loss", "", NULL},
    {"no_effect", "no measurable effect", "no measurable effect (the interval reaches 0)"},
    {"below_zero", "below zero", "below zero (shuffling it lowered the loss: the whole interval is under 0)"},
    {"unchanged", "no effect", "no effect (one repeat: shuffling did not change the loss)"},
    {"raised_once", "", NULL},
    {"lowered_once", "lowered the loss", "lowered the loss in its one repeat (no interval: --repeats 2 or more gives one)"},
    {"not_a_number", "not a number", "not measured (the loss was not a number)"},
};

static int importance_verdict(const nmz_importance *imp, int g) {
    double d = imp->delta[g], ci = imp->ci[g];
    if (isnan(d)) return V_NAN;
    if (!isnan(ci)) return d - ci > 0.0 ? V_RAISES : d + ci < 0.0 ? V_BELOW : V_NO_EFFECT;
    if (fabs(d) <= 1e-12 * (1.0 + fabs(imp->base_loss))) return V_UNCHANGED;
    return d > 0.0 ? V_ONE_UP : V_ONE_DOWN;
}

/* print and --json an importance result (local and remote alike) */
void nmzci_print_importance(const nmz_importance *imp, const char *data) {
    rank_item *it = malloc((size_t)imp->n_groups * sizeof *it + 1);
    int k, shown = 0, v, count[N_VERDICTS] = {0};
    if (!it) return;
    for (k = 0; k < imp->n_groups; k++) {
        it[k].g = k;
        it[k].v = isnan(imp->delta[k]) ? -HUGE_VAL : imp->delta[k];
    }
    qsort(it, (size_t)imp->n_groups, sizeof *it, by_delta);
    nmzci_printf("Input importance on %s: %" PRId64 " samples, %d group(s), %d permutation(s) each; loss with nothing permuted "
           "%.6g\n", data, imp->samples, imp->n_groups, imp->repeats, imp->base_loss);
    nmzci_printf("  %4s  %-24s %6s  %-26s %-12s\n", "rank", "group", "inputs", "loss increase (95% interval)", "weight RMS");
    nmzci_json_int("samples", imp->samples);
    nmzci_json_int("repeats", imp->repeats);
    nmzci_json_num("base_loss", imp->base_loss);
    nmzci_json_num("scale_ratio", imp->scale_ratio);
    nmzci_json_begin_arr("groups");
    for (k = 0; k < imp->n_groups; k++) {
        int g = it[k].g, verdict = importance_verdict(imp, g);
        char ci[48], w[24];
        if (isnan(imp->ci[g])) snprintf(ci, sizeof ci, "%.4g", imp->delta[g]);
        else snprintf(ci, sizeof ci, "%.4g [%.4g, %.4g]", imp->delta[g], imp->delta[g] - imp->ci[g], imp->delta[g] + imp->ci[g]);
        if (isnan(imp->weight[g])) snprintf(w, sizeof w, "-");
        else snprintf(w, sizeof w, "%.4g", imp->weight[g]);
        count[verdict]++;
        if (shown < 40 || k == imp->n_groups - 1) {
            nmzci_printf("  %4d  %-24.24s %6" PRId64 "  %-26s %-12s%s%s\n", k + 1, imp->names[g], imp->size[g], ci, w,
                   k_verdict[verdict].label[0] ? "  " : "", k_verdict[verdict].label);
            shown++;
        } else if (shown == 40) {
            nmzci_printf("  ... (%d more; --json has them all)\n", imp->n_groups - 41);
            shown++;
        }
        nmzci_json_begin_obj(NULL);
        nmzci_json_int("rank", k + 1);
        nmzci_json_str("name", imp->names[g]);
        nmzci_json_int("inputs", imp->size[g]);
        nmzci_json_num("delta", imp->delta[g]);
        nmzci_json_num("ci95", imp->ci[g]);
        nmzci_json_num("weight_rms", imp->weight[g]);
        nmzci_json_str("verdict", k_verdict[verdict].json);
        nmzci_json_bool("no_effect", verdict == V_NO_EFFECT || verdict == V_UNCHANGED);
        if (imp->repeat_delta) { /* each repeat's increase, beside its seed */
            int r;
            nmzci_json_begin_arr("repeats");
            for (r = 0; r < imp->repeats; r++)
                nmzci_json_num(NULL, imp->repeat_delta[(size_t)g * (size_t)imp->repeats + (size_t)r]);
            nmzci_json_end_arr();
        }
        if (imp->target_delta && imp->n_targets > 0) { /* each target's own term (they add up to delta) */
            int64_t t;
            nmzci_json_begin_arr("targets");
            for (t = 0; t < imp->n_targets; t++)
                nmzci_json_num(NULL, imp->target_delta[(size_t)g * (size_t)imp->n_targets + (size_t)t]);
            nmzci_json_end_arr();
            if (imp->target_ci) { /* each target's 95% half-width */
                nmzci_json_begin_arr("targets_ci95");
                for (t = 0; t < imp->n_targets; t++)
                    nmzci_json_num(NULL, imp->target_ci[(size_t)g * (size_t)imp->n_targets + (size_t)t]);
                nmzci_json_end_arr();
            }
        }
        nmzci_json_end_obj();
    }
    nmzci_json_end_arr();
    if (imp->seeds) {
        int r;
        nmzci_printf("  seeds of the repeats (one row order each, the same for every group):");
        nmzci_json_begin_arr("seeds");
        for (r = 0; r < imp->repeats; r++) {
            nmzci_printf(" %llu", (unsigned long long)imp->seeds[r]);
            nmzci_json_int(NULL, (long long)imp->seeds[r]);
        }
        nmzci_json_end_arr();
        nmzci_printf("\n");
    }
    if (imp->target_delta && imp->target_base && imp->n_targets > 0) {
        int64_t t, nt = imp->n_targets < 8 ? imp->n_targets : 8;
        int rows = 0;
        nmzci_json_begin_arr("target_base");
        for (t = 0; t < imp->n_targets; t++) nmzci_json_num(NULL, imp->target_base[t]);
        nmzci_json_end_arr();
        if (imp->n_targets > 1) {
            nmzci_printf("  loss increase per target (each target's own term of the loss; a row adds up to the group's "
                   "increase)%s:\n  %-24s", imp->n_targets > 8 ? ", the first 8 (--json has them all)" : "", "group");
            for (t = 0; t < nt; t++) nmzci_printf(" %11s%" PRId64, "target", t);
            nmzci_printf("\n  %-24s", "(nothing permuted)");
            for (t = 0; t < nt; t++) nmzci_printf(" %12.4g", imp->target_base[t]);
            nmzci_printf("\n");
            for (k = 0; k < imp->n_groups && rows < 40; k++, rows++) {
                int g = it[k].g;
                nmzci_printf("  %-24.24s", imp->names[g]);
                for (t = 0; t < nt; t++)
                    nmzci_printf(" %12.4g", imp->target_delta[(size_t)g * (size_t)imp->n_targets + (size_t)t]);
                nmzci_printf("\n");
                if (imp->target_ci && !isnan(imp->target_ci[(size_t)g * (size_t)imp->n_targets])) { /* each one's 95% */
                    nmzci_printf("  %-24s", "  +/- (95%)");
                    for (t = 0; t < nt; t++)
                        nmzci_printf(" %12.2g", imp->target_ci[(size_t)g * (size_t)imp->n_targets + (size_t)t]);
                    nmzci_printf("\n");
                }
            }
        }
    }
    for (v = 0; v < N_VERDICTS; v++) { /* each verdict's groups, with its reason */
        int first = 1;
        if (!count[v] || !k_verdict[v].footer) continue;
        nmzci_printf("  %s in %d group(s):", k_verdict[v].footer, count[v]);
        for (k = 0; k < imp->n_groups; k++) {
            int g = it[k].g;
            if (importance_verdict(imp, g) != v) continue;
            nmzci_printf("%s %s", first ? "" : ",", imp->names[g]);
            first = 0;
        }
        nmzci_printf("\n");
    }
    if (!isnan(imp->scale_ratio) && imp->scale_ratio > 10.0)
        nmzci_printf("  warning: the inputs' scales differ %.0f times: rank by the loss increase, not the weights\n",
               imp->scale_ratio);
    if (nmzci_explain())
        nmzci_printf("  (loss increase: the loss when the group's columns are shuffled between the samples, minus the loss "
               "with nothing shuffled; the weights are the first layer's, root mean square over the group's inputs)\n");
    free(it);
}

/* the time a run takes, said after its first pass; Ctrl-C stops it between passes */
typedef struct {
    double t0;
    int64_t samples;
    int groups, repeats, said;
    nmzci_prog line; /* the progress: "pass 3 of 81", the part done, the time left */
} imp_watch;

/* a stop keeps the groups finished (NMZC_STOP_REPEATS: asked again, it does no more) */
static void imp_signal(int on) { nmzci_stoppable(NMZC_STOP_REPEATS, on, NULL); }

static int imp_pass(int done, int total, void *user) {
    imp_watch *w = user;
    char what[48];
    if (done == 1 && !w->said) { /* (a message: before the line) */
        double one = nmzci_now() - w->t0, all = one * total;
        w->said = 1;
        if (all >= 2.0)
            nmzci_eprintf("importance: about %s (%d passes over %" PRId64 " samples: %d group(s) x %d repeat(s) and the "
                            "base); Ctrl-C keeps the groups finished by then\n",
                    CLI_DUR(all), total, w->samples, w->groups, w->repeats);
    }
    snprintf(what, sizeof what, "pass %d of %d", done, total);
    nmzci_prog_part(&w->line, what, total > 0 ? (double)done / total : 0);
    return nmzci_stopped();
}

static int show_importance(nmzci_state *st, int argc, char **argv) {
    const char *data = NULL, *groups = NULL;
    nmz_status s;
    nmz_importance_opts io = nmz_importance_defaults();
    nmz_importance *imp = NULL;
    nmz_importance_set *set = NULL;
    nmz_dataset *ds = NULL;
    int i, rc = 1;
    char *gbuf = NULL;
    int64_t n;
    nmzci_data_opts d;
    nmzci_data_defaults(&d);
    if (!need_net(st)) return 1;
    for (i = 2; i < argc; i++) {
        int r;
        const char *v;
        if (!strcmp(argv[i], "--data")) {
            if (!(data = nmzci_opt_value(argc, argv, &i))) return 1;
        } else if (!strcmp(argv[i], "--groups")) {
            if (!(groups = nmzci_opt_value(argc, argv, &i))) return 1;
        } else if (!strcmp(argv[i], "--repeats") || !strcmp(argv[i], "--seed")) {
            const char *opt = argv[i];
            if (!(v = nmzci_opt_value(argc, argv, &i))) return 1;
            if (!nmzci_parse_int(v, !strcmp(opt, "--seed") ? 0 : 1, 2147483647L, &n)) /* (--repeats: any, it was 1..1000) */
                return fail(!strcmp(opt, "--seed") ? "--seed needs a whole number >= 0, got '%s'"
                                                  : "--repeats needs a positive whole number, got '%s'",
                            v);
            if (!strcmp(opt, "--seed")) io.seed = (uint64_t)n;
            else io.repeats = (int)n;
        } else if (!strcmp(argv[i], "--limit")) {
            if (!nmzci_parse_limit(argc, argv, &i, &io.limit)) return 1;
        } else if (!strcmp(argv[i], "--sample")) { /* rows at random */
            if (!(v = nmzci_opt_value(argc, argv, &i))) return 1;
            if (!nmzci_parse_int(v, 2, INT64_MAX, &n)) return fail("--sample needs 2 or more rows, got '%s'", v);
            io.sample = n;
        } else if (nmzci_parse_header_opt(argv[i], &d.header)) {
            continue;
        } else if ((r = nmzci_data_option(argc, argv, &i, &d)) != 0) {
            if (r < 0) return 1;
        } else {
            return fail("unknown argument '%s' for show importance", argv[i]);
        }
    }
    d.want_names = 1;
    if (!data)
        return fail("usage: show importance --data FILE [--groups inputs|features|ages[:N]|NAME=COLS;...] [--repeats N] [--sample N] "
                    "[--seed N] [--limit N]%s", NULL);
    if (groups && nmzci_groups_arg(groups, &gbuf)) return 1;
    if (nmzci_load_data_ex(st, data, 1, &d, &ds)) goto out;
    /* groups may overlap, each permuted on its own pass; a seed per repeat */
    if (nmz_importance_set_parse(ds, gbuf ? gbuf : groups, &set) != NMZ_OK) {
        lib_fail("show importance");
        goto out;
    }
    { /* an estimate after the first pass; Ctrl-C keeps the groups finished so far */
        imp_watch w;
        memset(&w, 0, sizeof w);
        w.t0 = nmzci_now();
        w.samples = io.sample > 0 ? io.sample : io.limit > 0 && io.limit < ds->n_samples ? io.limit : ds->n_samples;
        w.groups = set->n_groups;
        w.repeats = io.repeats;
        nmzci_prog_init(&w.line, 0, 1, 0, 0, 0);
        io.on_pass = imp_pass;
        io.user = &w;
        imp_signal(1);
        s = nmz_net_importance_set(st->net, ds, set, &io, &imp); /* the handler stays until the ranking is out */
        nmzci_prog_end(&w.line);
        if (s != NMZ_OK) {
            lib_fail("show importance");
            goto out;
        }
    }
    if (imp->stopped)
        nmzci_printf("%s after %d of %d group(s), each with all its repeats: the ranking of those\n", nmzci_stopped_by(),
               imp->n_groups, set->n_groups);
    nmzci_print_importance(imp, data);
    nmzci_flush(NMZC_OUT);
    rc = 0;
out:
    imp_signal(0);
    nmz_importance_free(imp);
    nmz_importance_set_free(set);
    nmz_dataset_free(ds);
    free(gbuf);
    return rc;
}

/* pack FILE [--out OUT.nmzd] [--header|--no-header] [--f64-columns SPEC|auto|digits]: a CSV as .nmzd */
int cmd_pack(nmzci_state *st, int argc, char **argv) {
    const char *in = NULL, *out = NULL, *f64 = NULL;
    char *def = NULL; /* (the default name, whole: it was def[1100]) */
    int i, header = -1, n64 = 0;
    int64_t c;
    nmz_table *t = NULL;
    nmz_table_opts to = nmz_table_defaults();
    double t0 = nmzci_now();
    long long a = 0, b = 0;
    (void)st;
    for (i = 1; i < argc; i++) {
        if (nmzci_parse_header_opt(argv[i], &header)) continue;
        if (!strcmp(argv[i], "--out")) { /* not -o: the program's -o saves the model afterwards */
            if (!(out = nmzci_opt_value(argc, argv, &i))) return 1;
        } else if (!strcmp(argv[i], "--f64-columns")) { /* these columns as float64 (.nmzd version 2) */
            if (!(f64 = nmzci_opt_value(argc, argv, &i))) return 1;
        } else if (!strcmp(argv[i], "--delimiter")) {
            const char *v = nmzci_opt_value(argc, argv, &i);
            if (!v) return 1;
            if (strlen(v) != 1 && strcmp(v, "\\t")) return fail("--delimiter is one character (or \\t), got '%s'", v);
            to.delimiter = !strcmp(v, "\\t") ? '\t' : v[0];
        } else if (nmzci_is_option(argv[i]) || in) {
            return fail("usage: %s", "pack FILE.csv [--out FILE.nmzd] [--header|--no-header] [--delimiter C] [--f64-columns SPEC|auto|digits]");
        } else {
            in = argv[i];
        }
    }
    if (!in) return fail("usage: %s", "pack FILE.csv [--out FILE.nmzd] [--header|--no-header] [--delimiter C] [--f64-columns SPEC|auto|digits]");
    if (!out) {
        const char *dot = strrchr(in, '.'), *slash = strrchr(in, '/');
        size_t n = dot && (!slash || dot > slash) ? (size_t)(dot - in) : strlen(in);
        if (!(def = nmzci_aprintf("%.*s.nmzd", (int)(n < INT_MAX ? n : INT_MAX), in))) return fail("out of memory%s", "");
        out = def;
    }
    if (nmz_table_load(&t, in, &to) != NMZ_OK) {
        free(def);
        return lib_fail("cannot read data");
    }
    if (nmz_table_save_nmzd_f64(t, header, f64, out) != NMZ_OK) {
        nmz_table_free(t);
        free(def);
        return lib_fail("pack");
    }
    if (f64 && (!strcmp(f64, "auto") || !strcmp(f64, "digits")) && nmzci_verbose()) { /* why, column by column */
        int shown = 0, digits = !strcmp(f64, "digits");
        nmzci_printf("  --f64-columns %s: float64 for a column %s\n", f64,
               digits ? "with more than 7 significant digits (float32 keeps about 7)"
                      : "with a value float32 cannot hold exactly (the same numbers as the CSV; `digits`: by digits)");
        for (c = 0; c < nmz_table_cols(t) && shown < 24; c++) {
            int dg = nmz_table_col_digits(t, c);
            if (!nmz_table_col_f64(t, c)) continue; /* exact in float32: float32 either way */
            nmzci_printf("    %-16s up to %d significant digits, not exact in float32: %s\n",
                   nmz_table_col_name(t, c) ? nmz_table_col_name(t, c) : "?", dg, !digits || dg > 7 ? "float64" : "float32");
            shown++;
        }
    }
    nmz_table_free(t);
    if ((a = nmzci_file_size(in)) < 0) a = 0; /* (whole past 2 GiB: ftell's long is 32-bit on Windows) */
    if ((b = nmzci_file_size(out)) < 0) b = 0;
    if (nmz_table_load(&t, out, NULL) != NMZ_OK) {
        free(def);
        return lib_fail("reading the packed file back");
    }
    for (c = 0; c < nmz_table_cols(t); c++) n64 += nmz_table_col_f64(t, c);
    if (!nmzci_verbose()) { /* one line; the columns and sizes with --verbose */
        nmzci_wrote_file("pack", out);
        goto json;
    }
    nmzci_printf("Packed %s into %s: %" PRId64 " rows x %" PRId64 " columns, %lld -> %lld bytes (%.0f%%), %s\n", in, out, nmz_table_rows(t),
           nmz_table_cols(t), a, b, a > 0 ? 100.0 * (double)b / (double)a : 0.0, CLI_DUR(nmzci_now() - t0));
    nmzci_printf("  columns:");
    for (c = 0; c < nmz_table_cols(t) && c < 12; c++)
        nmzci_printf(" %s%s%s", nmz_table_col_name(t, c), nmz_table_col_classes(t, c) ? " (labels)" : "",
               c + 1 < nmz_table_cols(t) ? "," : "");
    if (nmz_table_cols(t) > 12) nmzci_printf(" ... %s", nmz_table_col_name(t, nmz_table_cols(t) - 1));
    nmzci_printf("\n");
    if (n64) { /* the float64 columns */
        int shown = 0;
        nmzci_printf("  float64 columns (%d; .nmzd version 2, which older NeuroMZ builds refuse):", n64);
        for (c = 0; c < nmz_table_cols(t) && shown < 12; c++)
            if (nmz_table_col_f64(t, c)) nmzci_printf("%s %s", shown++ ? "," : "", nmz_table_col_name(t, c));
        if (n64 > 12) nmzci_printf(" ...");
        nmzci_printf("\n");
    } else if (f64 && !strcmp(f64, "auto")) {
        nmzci_printf("  float64 columns: none (every value is exact in float32): a version-1 file\n");
    }
    nmzci_json_file(out);
json:
    nmzci_json_str("in", in);
    nmzci_json_int("rows", nmz_table_rows(t));
    nmzci_json_int("cols", nmz_table_cols(t));
    nmzci_json_int("bytes_in", a);
    nmzci_json_begin_arr("columns");
    for (c = 0; c < nmz_table_cols(t); c++) nmzci_json_str(NULL, nmz_table_col_name(t, c));
    nmzci_json_end_arr();
    nmzci_json_begin_arr("f64_columns");
    for (c = 0; c < nmz_table_cols(t); c++)
        if (nmz_table_col_f64(t, c)) nmzci_json_str(NULL, nmz_table_col_name(t, c));
    nmzci_json_end_arr();
    nmzci_json_int("version", n64 ? 2 : 1);
    nmz_table_free(t);
    free(def);
    return 0;
}

/* show weights --csv FILE: every parameter, one line each:
 * layer,tensor,shape,index,value; index is 0-based, row after row (a
 * dense W[i][j] is i * columns + j), the value with 9 significant digits,
 * which reads back as the same float32 */
static int write_weights_csv(nmzci_state *st, const char *path) {
    FILE *f = nmzci_fopen(path, "w");
    int i, j, d;
    long long total = 0;
    size_t k;
    if (!f) return fail("cannot write '%s'", path);
    fprintf(f, "layer,tensor,shape,index,value\n");
    for (i = 0; i < nmz_net_layer_count(st->net); i++) {
        nmz_layer *l = nmz_net_layer(st->net, i);
        for (j = 0; j < nmz_layer_param_count(l); j++) {
            const nmz_tensor *v = nmz_layer_param_value(l, j);
            char shape[96] = "";
            size_t n = 1;
            for (d = 0; d < v->rank; d++) {
                snprintf(shape + strlen(shape), sizeof shape - strlen(shape), "%s%" PRId64, d ? "x" : "", v->shape[d]);
                n *= (size_t)v->shape[d];
            }
            for (k = 0; k < n; k++)
                fprintf(f, "%d,%s,%s,%zu,%.9g\n", i, nmz_layer_param_name(l, j), shape, k, (double)v->data[k]);
            total += (long long)n;
        }
    }
    if (fclose(f) != 0) return fail("cannot write '%s'", path);
    if (nmzci_verbose()) nmzci_printf("Wrote %lld parameters to %s (layer,tensor,shape,index,value; %%.9g)\n", total, path);
    nmzci_json_int("parameters", total);
    return 0;
}

/* `show vocab` of a model that reads BPE tokens: the tokenizer, its special tokens, then its tokens by id (the
 * first 512 without --full) */
static int show_tokens(nmzci_state *st) {
    const nmz_bpe *bp = nmz_net_tokenizer(st->net);
    int n = nmz_bpe_size(bp), ns = nmz_bpe_special_count(bp), shown = nmzci_full() ? n : n < 512 ? n : 512, k, col = 0;
    char lbl[160];
    nmzci_printf("Vocabulary: %d tokens (byte-level BPE: %d merges, %d special token%s); a token shows its text, %s = a space,"
           " \\xNN a byte that is no whole character\n",
           n, nmz_bpe_merge_count(bp), ns, ns == 1 ? "" : "s", nmzci_sym("␣", "_"));
    nmzci_json_int("size", n);
    nmzci_json_begin_arr("tokens");
    for (k = 0; nmzci_json_enabled() && k < n; k++) {
        size_t len = 0, i;
        const unsigned char *b = nmz_bpe_token(bp, k, &len);
        char *hex = malloc(2 * len + 1);
        if (!hex) return fail("out of memory%s", NULL);
        for (i = 0; i < len; i++) snprintf(hex + 2 * i, 3, "%02x", b[i]);
        hex[2 * len] = '\0';
        nmzci_json_begin_obj(NULL);
        nmzci_json_int("id", k);
        nmzci_json_str("bytes", hex); /* exact, also for a token that is no whole character */
        nmzci_json_end_obj();
        free(hex);
    }
    nmzci_json_end_arr();
    if (ns) {
        nmzci_printf("  special:");
        for (k = 0; k < ns; k++) { /* each label whole (nmz_net_unit_label_size: it was cut to 159 bytes) */
            int id = nmz_bpe_special_id(bp, k);
            size_t ln = nmz_net_unit_label_size(st->net, id, nmzci_print_is_ascii());
            char *whole = malloc(ln ? ln : 1);
            if (whole) nmz_net_unit_label(st->net, id, nmzci_print_is_ascii(), whole, ln ? ln : 1);
            nmzci_printf(" %d %s", id, whole ? whole : nmz_net_unit_label(st->net, id, nmzci_print_is_ascii(), lbl, sizeof lbl));
            free(whole);
        }
        nmzci_printf("\n");
    }
    for (k = 0; k < shown; k++) { /* four to a line, each in 18 columns */
        int w = 0, c;
        nmz_net_unit_label(st->net, k, nmzci_print_is_ascii(), lbl, sizeof lbl);
        for (c = 0; lbl[c]; c++) w += ((unsigned char)lbl[c] & 0xC0) != 0x80;
        if (w > 12) { /* a long token: its first 11 characters and an ellipsis */
            int q, cut = 0;
            for (q = 0; lbl[q]; q++)
                if (((unsigned char)lbl[q] & 0xC0) != 0x80 && ++cut == 12) break;
            snprintf(lbl + q, sizeof lbl - (size_t)q, "%s", nmzci_sym("…", "~"));
            w = 12;
        }
        nmzci_printf("  %6d %s%*s", k, lbl, 12 - w, "");
        if (++col == 4 || k == shown - 1) {
            nmzci_printf("\n");
            col = 0;
        }
    }
    if (shown < n) nmzci_printf("  %s %d more tokens (--full lists all)\n", nmzci_sym("…", "..."), n - shown);
    return 0;
}

int cmd_show(nmzci_state *st, int argc, char **argv) {
    int i, j, weights = 0, filters = 0, n_cls, fitted = 0, header = -1, full = nmzci_full();
    int64_t groups = 0;
    nmz_explain_opts eo = nmzci_explain_opts();
    int64_t sample = 0;
    const char *data = "mnist:test", *csv = NULL;
    nmzci_data_opts dop;
    char *desc;
    nmz_norm norm;
    if (nmzci_is_explore_view(argc, argv)) return nmzci_show_explore(st, argc, argv); /* (round 6c) the network's stages */
    if (argc > 1 && !strcmp(argv[1], "storage")) /* show storage */
        return fail("`show storage` is a server's: what you keep there against your quota (--profile SERVER)%s", "");
    if (argc > 1 && !strcmp(argv[1], "device")) {
        if (argc > 2) return fail("show device takes no options, got '%s'", argv[2]);
        return nmzci_show_device(st);
    }
    if (argc > 1 && (!strcmp(argv[1], "gates") || !strcmp(argv[1], "attention") || !strcmp(argv[1], "sample")) &&
        nmzci_device_apply(st))
        return 1;
    if (argc > 1 && !strcmp(argv[1], "importance")) return nmzci_device_apply(st) ? 1 : show_importance(st, argc, argv);
    if (argc > 1 && !strcmp(argv[1], "gates")) return nmzci_show_gates(st, argc, argv);
    if (argc > 1 && !strcmp(argv[1], "attention")) return nmzci_show_attention(st, argc, argv);
    if (argc > 1 && !strcmp(argv[1], "params")) {
        if (argc > 2) return fail("show params takes no options, got '%s'", argv[2]);
        return need_net(st) ? nmzci_show_params(st) : 1;
    }
    nmzci_data_defaults(&dop);
    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "weights") || !strcmp(argv[i], "--weights"))
            weights = 1;
        else if (!strcmp(argv[i], "--out")) { /* --out FILE.csv: every parameter */
            if (!(csv = nmzci_opt_value(argc, argv, &i))) return 1;
        } else if (!strcmp(argv[i], "filters"))
            filters = 1;
        else if (!strcmp(argv[i], "vocab"))
            filters = 2;
        else if (!strcmp(argv[i], "sample")) {
            if (i + 1 >= argc || !nmzci_parse_int(argv[i + 1], 1, INT64_MAX, &sample))
                return fail("usage: show sample N [--data mnist:test|FILE]%s", NULL);
            i++;
        } else if (!strcmp(argv[i], "--data")) {
            if (!(data = nmzci_opt_value(argc, argv, &i))) return 1;
        } else if (nmzci_parse_header_opt(argv[i], &header)) {
        } else if ((j = nmzci_data_option(argc, argv, &i, &dop)) != 0) { /* show sample: columns, windows */
            if (j < 0) return 1;
        } else
            return fail("show takes `weights`, `filters`, `vocab`, `params`, `device`, `gates [--text T | --data FILE]`, "
                        "`attention [--text T | --data FILE]` or `sample N [--data SPEC]`, got '%s'", argv[i]);
    }
    dop.header = header;
    if (sample) return show_sample(st, sample, data, &dop);
    if (nmzci_data_used(&dop)) return fail("--inputs, --targets and the window options are for `show sample N --data FILE`%s", "");
    if (csv && !weights) return fail("--out is for `show weights`%s", NULL);
    if (!need_net(st)) return 1;
    if (csv) {
        const char *dot = strrchr(csv, '.');
        if (!dot || nmzci_strcasecmp(dot, ".csv")) return fail_hint("show weights --out writes CSV: '%s' is not a .csv file", csv, "show weights --out weights.csv");
        if (write_weights_csv(st, csv)) return 1;
        nmzci_wrote_file("weights", csv);
        return 0;
    }
    if (filters == 2) {
        const nmz_vocab *v = nmz_net_vocab(st->net);
        uint64_t total = 0, mx = 1;
        int k;
        if (!v && nmz_net_tokenizer(st->net)) return full ? nmzci_show_vocab_full(st) : show_tokens(st); /* (--full: one a line, the review's, round 6a) */
        if (!v) return fail("this model has no vocabulary (it is not a text model)%s", NULL);
        for (k = 0; k < v->size; k++) {
            total += v->counts[k];
            if (v->counts[k] > mx) mx = v->counts[k];
        }
        nmzci_printf("Vocabulary: %d characters (Unicode code points), %llu occurrences in the training text%s\n", v->size,
               (unsigned long long)total, v->items ? "; ⏎ = end of an item" : "");
        if (v->normalize)
            nmzci_printf("Text normalization: %s%s%s (applied to every text the model reads)\n",
                   v->normalize & NMZ_TEXT_STRIP_DIACRITICS ? "tashkeel and tatweel removed" : "",
                   v->normalize == NMZ_TEXT_NORMALIZE_ALL ? ", " : "",
                   v->normalize & NMZ_TEXT_UNIFY_ALEF ? "alef forms written as bare alef" : "");
        nmzci_printf("  %4s  %-6s  %-8s %10s  %6s\n", "id", "char", "code", "count", "share");
        nmzci_json_int("size", v->size);
        nmzci_json_begin_arr("characters");
        for (k = 0; k < v->size; k++) {
            nmzci_json_begin_obj(NULL);
            nmzci_json_int("codepoint", (long long)v->codepoints[k]);
            nmzci_json_int("count", (long long)v->counts[k]);
            nmzci_json_end_obj();
        }
        nmzci_json_end_arr();
        for (k = 0; k < v->size; k++) {
            char lbl[32];
            int bar = (int)(30.0 * (double)v->counts[k] / (double)mx + 0.5), b;
            nmzci_char_label(v->codepoints[k], lbl, sizeof lbl);
            nmzci_printf("  %4d  %s", k, lbl);
            {
                int w = 0, c;
                for (c = 0; lbl[c]; c++) w += ((unsigned char)lbl[c] & 0xC0) != 0x80; /* characters, not bytes */
                for (; w < 6; w++) nmzci_putchar(' ');
            }
            nmzci_printf("  U+%04X   %10llu  %5.1f%%  ", (unsigned)v->codepoints[k],
                   (unsigned long long)v->counts[k], total ? 100.0 * (double)v->counts[k] / (double)total : 0.0);
            for (b = 0; b < bar; b++) nmzci_putchar('#');
            nmzci_putchar('\n');
        }
        return 0;
    }
    if (filters) {
        show_filters(st);
        return 0;
    }
    if (st->remote.active && NMZCI_S(st->remote.model)[0]) /* a model on a server: its name there and its versions */
        nmzci_remote_show_heading(st);
    else
        nmzci_printf("Network %s%s\n", st->path ? st->path : "(not saved yet)", st->dirty && st->path ? "  [unsaved changes]" : "");
    if (nmz_net_layer_count(st->net) > 0) {
        nmzci_printf("  input        ");
        if (nmz_net_is_sequence(st->net)) {
            const nmz_vocab *v = nmz_net_vocab(st->net);
            nmz_diffusion df;
            int diffusion = nmz_net_diffusion(st->net, &df);
            int64_t c = 0, h = 0, w = 0;
            nmz_net_image_output(st->net, &c, &h, &w);
            if (diffusion) nmzci_printf("a text, an image %" PRId64 "x%" PRId64 "x%" PRId64 " with noise and its timestep: CSV rows of text,image\n", c, h, w);
            else nmzci_printf("text: T %s ids per sequence (any T)%s\n", nmz_net_unit_count(st->net) ? nmz_net_unit_name(st->net, 0) : "character",
                   v && v->items ? ", one item per line" : "");
            if (v) nmzci_printf("  vocabulary   %d characters (`show vocab` lists them)%s\n", v->size,
                          v->normalize ? ", Arabic text normalization on" : "");
            if (nmz_net_tokenizer(st->net)) {
                const nmz_bpe *bp = nmz_net_tokenizer(st->net);
                int dg = nmz_bpe_digits(bp); /* the tokenizer's digit rule: said only when it is not the default */
                char rule[48] = "";
                if (dg == 1) snprintf(rule, sizeof rule, ", digits one by one");
                else if (dg == NMZ_BPE_DIGITS_RUNS) snprintf(rule, sizeof rule, ", each run of digits on its own");
                else if (dg != NMZ_BPE_DIGITS_GROUPED) snprintf(rule, sizeof rule, ", digits in groups of up to %d", dg);
                nmzci_printf("  tokenizer    byte-level BPE, %d tokens (%d merges)%s\n", nmz_bpe_size(bp), nmz_bpe_merge_count(bp), rule);
            }
            { /* the line `new text` writes, and the generation settings stored with the model */
                char *line = nmzci_net_text_line(st->net); /* (whole: 1,002 blocks too; it was line[512]) */
                if (line && line[0]) nmzci_printf("  layers       %s\n", line);
                free(line);
                if (diffusion) {
                    nmz_diffuse_opts g = nmz_diffuse_defaults();
                    nmzci_printf("  diffusion    %d timesteps, cosine schedule, predicts the noise; text dropped in %g%% of training rows\n",
                           df.timesteps, 100.0 * df.text_drop);
                    nmzci_printf("  generate     \"TEXT\" --out FILE.png: DDIM, %d steps, guidance %g (--steps, --guidance)\n",
                           g.steps, g.guidance);
                    nmzci_json_int("timesteps", df.timesteps);
                    goto shown;
                }
                nmzci_printf("  generate     ");
                nmzci_print_gen_settings(nmz_net_gen_length(st->net), nmz_net_gen_temperature(st->net),
                                       nmz_net_gen_end(st->net));
                nmzci_json_gen(nmz_net_gen_length(st->net), nmz_net_gen_temperature(st->net), nmz_net_gen_end(st->net));
                nmzci_printf("  chat         ");
                nmzci_print_chat_format(st->net);
#ifdef NMZ_HAVE_COLLECTIONS
                if (!(v && v->items)) { /* (round 6e) generate/chat --collection's layout (a server's model: its file's) */
                    nmzci_printf("  context      ");
                    nmzci_print_context_settings(nmz_net_context_layout(st->net), nmz_net_context_item(st->net),
                                                 nmz_net_context_k(st->net));
                }
#endif
            }
        shown:;
        } else {
            print_shape(nmz_net_layer(st->net, 0));
            nmzci_printf(" (%" PRId64 " value(s) per sample)\n", nmz_net_input_size(st->net));
        }
    }
    norm = nmz_net_normalization(st->net, &fitted, &groups, NULL, NULL);
    if (norm != NMZ_NORM_NONE)
        nmzci_printf("  normalize    %s, %s\n", nmz_norm_name(norm),
               fitted ? (groups == 1 ? "fitted (1 group)" : "fitted") : "not fitted yet (fitted at the first train)");
    nmzci_json_int("inputs", nmz_net_input_size(st->net));
    nmzci_json_int("outputs", nmz_net_output_size(st->net));
    nmzci_json_begin_arr("layers");
    for (i = 0; i < nmz_net_layer_count(st->net); i++) {
        nmz_layer *l = nmz_net_layer(st->net, i);
        size_t count = 0;
        for (j = 0; j < nmz_layer_param_count(l); j++) count += (size_t)nmz_layer_param_value(l, j)->size;
        desc = nmzci_layer_text(l); /* (whole: it was desc[160]) */
        if (count)
            nmzci_printf("  [layer %d]  %-58s %zu params\n", i, desc ? desc : "?", count);
        else
            nmzci_printf("  [layer %d]  %s\n", i, desc ? desc : "?");
        nmzci_json_begin_obj(NULL);
        nmzci_json_str("type", nmz_layer_type(l));
        nmzci_json_str("description", desc ? desc : "?");
        nmzci_json_int("params", (long long)count);
        nmzci_json_end_obj();
        free(desc);
    }
    nmzci_json_end_arr();
    nmzci_json_str("loss", nmz_loss_name(nmz_net_loss_kind(st->net)));
    nmzci_json_int("params", (long long)nmz_net_param_count(st->net));
    nmzci_json_int("steps", nmz_net_step(st->net));
    if (norm != NMZ_NORM_NONE) nmzci_json_str("normalization", nmz_norm_name(norm));
    nmzci_printf("  parameters   %" PRId64 "\n", nmz_net_param_count(st->net));
    nmzci_printf("  steps        %" PRId64 " backward pass(es) so far\n", nmz_net_step(st->net));
    {
        int64_t t = 0;
        int k = nmz_net_optimizer_state(st->net, &t);
        if (k == NMZ_OPT_ADAM)
            nmzci_printf("  optimizer    Adam state stored (t = %" PRId64 "): training continues where it stopped\n", t);
        else if (k == NMZ_OPT_SGD)
            nmzci_printf("  optimizer    SGD velocity stored: training continues where it stopped\n");
    }
    nmzci_printf("  training     "); /* the settings `train` starts from: optimizer, lr, ..., loss */
    nmzci_print_train_settings(st->net, nmzci_full());
    n_cls = nmz_net_class_count(st->net);
    if (n_cls) {
        nmzci_printf("  classes     ");
        for (i = 0; i < n_cls; i++) nmzci_printf(" %d=%s", i + 1, nmz_net_class_name(st->net, i));
        nmzci_printf("\n");
    }
    if (n_cls) {
        nmzci_json_begin_arr("classes");
        for (i = 0; i < n_cls; i++) nmzci_json_str(NULL, nmz_net_class_name(st->net, i));
        nmzci_json_end_arr();
    }
    if (weights) {
        nmzci_json_begin_arr("weights"); /* each tensor: its shape and values (--full: all; else each row's first 12) */
        for (i = 0; i < nmz_net_layer_count(st->net); i++) {
            nmz_layer *l = nmz_net_layer(st->net, i);
            for (j = 0; j < nmz_layer_param_count(l); j++) {
                char name[64];
                const nmz_tensor *v = nmz_layer_param_value(l, j);
                if (nmzci_json_enabled()) {
                    int d;
                    int64_t cols = v->rank ? v->shape[v->rank - 1] : 1, keep = full || cols <= 12 ? cols : 12;
                    size_t e;
                    nmzci_json_begin_obj(NULL);
                    nmzci_json_int("layer", i);
                    nmzci_json_str("tensor", nmz_layer_param_name(l, j));
                    nmzci_json_begin_arr("shape");
                    for (d = 0; d < v->rank; d++) nmzci_json_int(NULL, v->shape[d]);
                    nmzci_json_end_arr();
                    nmzci_json_begin_arr("values");
                    for (e = 0; e < (size_t)v->size; e++)
                        if ((int64_t)(e % (size_t)(cols > 0 ? cols : 1)) < keep) nmzci_json_float(NULL, v->data[e]);
                    nmzci_json_end_arr();
                    if (keep < cols) nmzci_json_int("columns_kept", keep);
                    nmzci_json_end_obj();
                }
                snprintf(name, sizeof name, "[layer %d] %s", i, nmz_layer_param_name(l, j));
                if (v->rank <= 2)
                    nmz_explain_matrix(name, v, 0, full ? 0 : 12, &eo, nmzci_print_line, NULL);
                else {
                    /* conv kernels [F,C,KH,KW]: one KH x KW matrix per filter and channel */
                    nmz_tensor view = *v;
                    view.rank = 2;
                    view.shape[0] = v->shape[0] * v->shape[1] * v->shape[2];
                    view.shape[1] = v->shape[3];
                    nmzci_printf("  %s  (%" PRId64 " filters x %" PRId64 " channels, rows grouped by filter/channel, %" PRId64
                                 " rows each)\n", name,
                           v->shape[0], v->shape[1], v->shape[2]);
                    nmz_explain_matrix(NULL, &view, 0, full ? 0 : 12, &eo, nmzci_print_line, NULL);
                }
            }
        }
        nmzci_json_end_arr();
    }
    return 0;
}
