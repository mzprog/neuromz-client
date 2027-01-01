/* util.c — helpers shared by the CLI commands: errors, number parsing,
 * training options, and dataset resolution (CSV, IDX, "mnist"). */
#include "client.h"
#include "ctx.h"
#include "neuromz_layer.h" /* an image model's input shape */
#include "nmzp.h" /* nmzp_random: a temporary file's name */

#include <errno.h>
#include <limits.h>
#include <float.h>
#include <math.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

int nmzci_fail(const char *fmt, const char *arg) {
    nmzci_fputs_err("error: ");
    nmzci_eprintf(fmt, arg ? arg : "");
    nmzci_fputc_err('\n');
    return 1;
}

/* an error and what to do instead, on two lines ("error: ...", "hint: ..."; --json: error.message, error.hint) */
int nmzci_fail_hint(const char *fmt, const char *arg, const char *hint) {
    nmzci_fail(fmt, arg);
    if (hint) nmzci_eprintf("hint: %s\n", hint);
    return 1;
}

int nmzci_lib_fail(const char *what) {
    nmzci_eprintf("error: %s: %s\n", what, nmz_last_error());
    return 1;
}

int nmzci_need_net(nmzci_state *st) {
    if (st->net) return 1;
    nmzci_eprintf("error: no model loaded\nhint: `load FILE`, or `new 2 4 1` to create one\n");
    return 0;
}

int nmzci_parse_int(const char *s, int64_t lo, int64_t hi, int64_t *out) {
    char *end;
    long long v; /* (64-bit everywhere: a long is 32-bit on Windows) */
    if (!s || !*s) return 0;
    errno = 0;
    v = strtoll(s, &end, 10);
    if (*end || errno || v < lo || v > hi) return 0;
    *out = (int64_t)v;
    return 1;
}

int nmzci_parse_u64(const char *s, uint64_t *out) {
    char *end;
    unsigned long long v;
    if (!s || !*s || *s == '-') return 0;
    errno = 0;
    v = strtoull(s, &end, 10);
    if (*end || errno) return 0;
    *out = (uint64_t)v;
    return 1;
}

int nmzci_parse_double(const char *s, double *out) {
    char *end;
    double v;
    if (!s || !*s) return 0;
    errno = 0;
    v = strtod(s, &end);
    if (*end || errno == ERANGE || !isfinite(v)) return 0;
    *out = v;
    return 1;
}

int nmzci_is_option(const char *s) { return s[0] == '-' && s[1] == '-'; }

const char *nmzci_opt_value(int argc, char **argv, int *i) {
    if (*i + 1 >= argc) {
        nmzci_fail("option %s needs a value", argv[*i]);
        return NULL;
    }
    return argv[++*i];
}

char *nmzci_strdup(const char *s) {
    size_t n = strlen(s) + 1;
    char *d = malloc(n);
    if (d) memcpy(d, s, n);
    return d;
}

char *nmzci_strndup(const char *s, size_t n) {
    char *d = n < SIZE_MAX ? malloc(n + 1) : NULL;
    if (d) {
        memcpy(d, s, n);
        d[n] = '\0';
    }
    return d;
}

char *nmzci_vaprintf(const char *fmt, va_list ap) {
    va_list again;
    char *p;
    int n;
    va_copy(again, ap);
    n = vsnprintf(NULL, 0, fmt, ap);
    if (n < 0 || !(p = malloc((size_t)n + 1))) {
        va_end(again);
        return NULL;
    }
    vsnprintf(p, (size_t)n + 1, fmt, again);
    va_end(again);
    return p;
}

char *nmzci_aprintf(const char *fmt, ...) {
    va_list ap;
    char *p;
    va_start(ap, fmt);
    p = nmzci_vaprintf(fmt, ap);
    va_end(ap);
    return p;
}

void nmzci_wipe_free(char **p) {
    if (*p) {
        volatile char *c = *p;
        while (*c) *c++ = 0;
        free(*p);
    }
    *p = NULL;
}

int nmzci_set_str(char **to, const char *s) {
    char *d = nmzci_strdup(s ? s : "");
    if (!d) return -1;
    free(*to);
    *to = d;
    return 0;
}

char *nmzci_layer_text(const nmz_layer *l) {
    char small[256], *out;
    int n = nmz_layer_describe(l, small, sizeof small); /* (the length it needs, like snprintf) */
    if (n < (int)sizeof small) return nmzci_strdup(n >= 0 ? small : "?");
    if (!(out = malloc((size_t)n + 1))) return NULL;
    nmz_layer_describe(l, out, (size_t)n + 1);
    return out;
}

char *nmzci_net_text_line(const nmz_net *net) {
    char small[256], *out;
    int n = nmz_net_text_line(net, small, sizeof small); /* (the length, like snprintf; 0: not a text model) */
    if (n < (int)sizeof small) return nmzci_strdup(n > 0 ? small : "");
    if (!(out = malloc((size_t)n + 1))) return NULL;
    nmz_net_text_line(net, out, (size_t)n + 1);
    return out;
}

char *nmzci_temp_path(const char *prefix, const char *ext) {
    char *t = nmzci_env_text("TEMP"), *out; /* UTF-8, whole (on Windows getenv gives the ANSI code page's bytes) */
    unsigned char rb[4];
    char hex[9];
    if (!t) t = nmzci_env_text("TMPDIR");
    nmzp_random(rb, sizeof rb);
    nmzp_hex(rb, sizeof rb, hex);
    out = nmzci_aprintf("%s/%s%s%s", t ? t : ".", prefix, hex, ext);
    free(t);
    return out;
}

int nmzci_set_cursor(char **cursor, const char *next) {
    free(*cursor);
    *cursor = NULL;
    if (!next || !next[0]) return 0;
    if (!(*cursor = nmzci_strdup(next))) {
        nmzci_eprintf("error: out of memory (the list stops here)\n");
        return -1;
    }
    return 0;
}

void nmzci_set_path(nmzci_state *st, const char *path) {
    char *p = path ? nmzci_strdup(path) : NULL;
    free(st->path);
    st->path = p;
}

void nmzci_replace_net(nmzci_state *st, nmz_net *net, const char *path) {
    if (st->net && st->dirty && st->interactive)
        nmzci_printf("(the previous network had unsaved changes; it was discarded)\n");
    nmzci_gen_session_drop(st);
    nmz_net_free(st->net);
    st->net = net;
    st->net_serial++;
    nmzci_set_path(st, path);
    st->dirty = path == NULL;
}

/* the configuration a run follows (the library's wording): its end rate and warm-up worked out for its
 * per_epoch batches, as training will, then where a share of the run came from */
/* nmz_train_describe's text, whole (malloc'd; NULL = no memory): a schedule of any number of steps (the library's
 * 2.3.0), in the length the library gives */
char *nmzci_train_text(const nmz_train_opts *o) {
    size_t n = nmz_train_describe(o, NULL, 0);
    char *v = n < SIZE_MAX ? malloc(n + 1) : NULL;
    if (v) nmz_train_describe(o, v, n + 1);
    return v;
}

void nmzci_print_train_config(const nmz_train_opts *o, int64_t per_epoch) {
    char *line; /* (whole: it was line[600]) */
    nmz_train_opts run = *o;
    int64_t updates = per_epoch * o->max_epochs;
    int warm = o->schedule == NMZ_SCHED_WARMUP_COSINE && o->warmup_fraction > 0.0f,
        end = (o->schedule == NMZ_SCHED_COSINE || o->schedule == NMZ_SCHED_WARMUP_COSINE) && o->min_lr_fraction > 0.0f;
    nmz_train_resolve(&run, updates);
    line = nmzci_train_text(&run);
    nmzci_printf("%s\n", line ? line : "(out of memory)");
    free(line);
    if (warm)
        nmzci_printf("  (warm-up: %g%% of the run's %" PRId64 " updates, %" PRId64 " batches per epoch x %d epochs, at least 10)\n",
               100.0 * o->warmup_fraction, updates, per_epoch, o->max_epochs);
    if (end) nmzci_printf("  (end rate: %g%% of the run's rate %g)\n", 100.0 * o->min_lr_fraction, (double)o->learning_rate);
}

/* returns 1 if consumed, 0 if not a training option, -1 on a bad value
 * (the parser is the library's, shared with neuromz-server) */
int nmzci_train_option(int argc, char **argv, int *i, nmz_train_opts *o, unsigned *mask) {
    int r = nmz_train_option(argc, argv, i, o, mask);
    if (r < 0) nmzci_eprintf("error: %s\n", nmz_last_error());
    return r;
}

/* ------------------------------------------------------------------ data */

static int ends_with(const char *s, const char *suffix) {
    size_t a = strlen(s), b = strlen(suffix);
    return a >= b && !strcmp(s + a - b, suffix);
}

static int file_exists(const char *p) {
    FILE *f = nmzci_fopen(p, "rb");
    if (f) fclose(f);
    return f != NULL;
}

static int check_fit(nmzci_state *st, const char *spec, int inputs_only, int learn, nmz_dataset **out);
static int load_diffusion(nmzci_state *st, const char *spec, const nmzci_data_opts *d, nmz_dataset **out);
static int load_data(nmzci_state *st, const char *spec, int want_test, int64_t limit, int header, int64_t seq_len,
                     int learn, nmz_dataset **out);

int nmzci_is_csv(const char *path) {
    size_t n = strlen(path);
    return n > 4 && (!strcmp(path + n - 4, ".csv") || !strcmp(path + n - 4, ".CSV"));
}

/* a text model's data: a CSV of input,output rows (the columns named by in_col and out_col, default
 * "input" and "output"), a one-item-per-line text (a sequence per line) or running text (windows of
 * seq_len); rows and items are limited to the model's context window */
static int load_text(nmzci_state *st, const char *spec, int64_t limit, int64_t seq_len, const char *in_col,
                     const char *out_col, int resize, nmz_dataset **out) {
    nmz_text_opts to = nmz_text_defaults();
    const nmz_vocab *v = nmz_net_vocab(st->net);
    int csv = nmzci_is_csv(spec);
    to.bpe = nmz_net_tokenizer(st->net);
    if (!v && !to.bpe) return nmzci_fail("this sequence model has no vocabulary or tokenizer%s", NULL);
    if ((in_col || out_col) && !csv)
        return nmzci_fail("--inputs and --targets name the columns of a CSV file of rows; '%s' is a text", spec);
    to.vocab = v;
    to.items = v ? v->items : 0;
    to.seq_len = seq_len > 0 ? seq_len : nmz_net_train_config(st->net)->seq_len > 0 ? nmz_net_train_config(st->net)->seq_len : 64;
    to.max_len = nmz_net_context_length(st->net) > 0 ? nmz_net_context_length(st->net) : 0;
    to.input_column = in_col;
    to.output_column = out_col;
    if (nmz_net_image_input(st->net, &to.image[0], &to.image[1], &to.image[2], &to.image_steps) && !csv)
        return nmzci_fail("an image model reads a CSV of image,text rows; '%s' is not a .csv", spec);
    if (resize && !to.image[0]) return nmzci_fail("--resize is for an image model's images%s", "");
    to.image_resize = resize;
    if ((csv ? nmz_dataset_load_text_csv(out, spec, &to) : nmz_dataset_load_text(out, spec, &to)) != NMZ_OK)
        return nmzci_lib_fail("cannot read text");
    if ((*out)->invalid_utf8)
        nmzci_eprintf("warning: %s: %zu invalid UTF-8 byte(s) were read as U+FFFD\n", spec, (*out)->invalid_utf8);
    if (limit > 0) nmz_dataset_truncate(*out, limit);
    return 0;
}

/* "mnist", "mnist:train", "mnist:test", "cifar10", "cifar10:train",
 * "cifar10:test", an IDX image file (labels found by name), or a CSV file. */
int nmzci_load_data(nmzci_state *st, const char *spec, int want_test, int64_t limit, int header, int64_t seq_len,
                  nmz_dataset **out) {
    return load_data(st, spec, want_test, limit, header, seq_len, 0, out);
}

/* learn: training data, whose class labels a new model takes as its classes */
static int load_data(nmzci_state *st, const char *spec, int want_test, int64_t limit, int header, int64_t seq_len,
                     int learn, nmz_dataset **out) {
    nmz_status s;
    *out = NULL;
    if (st->net && nmz_net_diffusion(st->net, NULL)) { /* text,image rows */
        nmzci_data_opts d;
        nmzci_data_defaults(&d);
        d.limit = limit;
        return load_diffusion(st, spec, &d, out);
    }
    if (st->net && nmz_net_is_sequence(st->net)) { /* text: the model's vocabulary (or tokenizer) and item mode */
        nmz_text_opts to = nmz_text_defaults();
        const nmz_vocab *v = nmz_net_vocab(st->net);
        if (nmzci_is_csv(spec) || nmz_net_image_input(st->net, NULL, NULL, NULL, NULL))
            return load_text(st, spec, limit, seq_len, NULL, NULL, 0, out);
        to.bpe = nmz_net_tokenizer(st->net);
        if (!v && !to.bpe) return nmzci_fail("this sequence model has no vocabulary or tokenizer%s", NULL);
        to.vocab = v;
        to.items = v ? v->items : 0;
        to.seq_len = seq_len > 0 ? seq_len : nmz_net_train_config(st->net)->seq_len > 0 ? nmz_net_train_config(st->net)->seq_len : 64;
        to.max_len = nmz_net_context_length(st->net) > 0 ? nmz_net_context_length(st->net) : 0;
        if (nmz_dataset_load_text(out, spec, &to) != NMZ_OK) return nmzci_lib_fail("cannot read text");
        if ((*out)->invalid_utf8)
            nmzci_eprintf("warning: %s: %zu invalid UTF-8 byte(s) were read as U+FFFD\n", spec, (*out)->invalid_utf8);
        if (limit > 0) nmz_dataset_truncate(*out, limit);
        return 0;
    }
    if (!strcmp(spec, "mnist") || !strcmp(spec, "mnist:train") || !strcmp(spec, "mnist:test")) {
        char *dirb = nmzci_env_text("NEUROMZ_DATA"); /* UTF-8, whole */
        const char *dir = dirb ? dirb : "data";
        int test = !strcmp(spec, "mnist:test") || (!strcmp(spec, "mnist") && want_test);
        char *img = nmzci_aprintf("%s/%s-images-idx3-ubyte", dir, test ? "t10k" : "train");
        char *lab = nmzci_aprintf("%s/%s-labels-idx1-ubyte", dir, test ? "t10k" : "train");
        if (!img || !lab || !file_exists(img) || !file_exists(lab)) {
            char *abs = nmzci_abspath(dir);
            nmzci_eprintf("error: MNIST not found in %s/\nhint: " CLI_DATA_HINT("get_mnist", "data") " (~11 MB)\n",
                    abs ? abs : dir);
            free(abs);
            free(img);
            free(lab);
            free(dirb);
            return 1;
        }
        s = nmz_dataset_load_idx(out, img, lab, limit);
        free(img);
        free(lab);
        free(dirb);
    } else if (!strcmp(spec, "cifar10") || !strcmp(spec, "cifar10:train") || !strcmp(spec, "cifar10:test")) {
        char *dirb = nmzci_env_text("NEUROMZ_DATA"); /* UTF-8, whole */
        const char *dir = dirb ? dirb : "data";
        int test = !strcmp(spec, "cifar10:test") || (!strcmp(spec, "cifar10") && want_test), i, n = test ? 1 : 5, bad = 0;
        char *paths[5] = {NULL, NULL, NULL, NULL, NULL};
        const char *pp[5];
        for (i = 0; i < n && !bad; i++) {
            if (test) paths[i] = nmzci_aprintf("%s/cifar-10-batches-bin/test_batch.bin", dir);
            else paths[i] = nmzci_aprintf("%s/cifar-10-batches-bin/data_batch_%d.bin", dir, i + 1);
            pp[i] = paths[i];
            if (!paths[i] || !file_exists(paths[i])) {
                char *abs = nmzci_abspath(dir);
                nmzci_eprintf("error: CIFAR-10 not found in %s/cifar-10-batches-bin/\nhint: " CLI_DATA_HINT("get_cifar10", "data-cifar10") " (~163 MB)\n", abs ? abs : dir);
                free(abs);
                bad = 1;
            }
        }
        if (!bad) s = nmz_dataset_load_cifar10(out, pp, n, limit);
        for (i = 0; i < 5; i++) free(paths[i]);
        free(dirb);
        if (bad) return 1;
    } else if (ends_with(spec, "idx3-ubyte")) {
        char *lab = nmzci_strdup(spec), *p;
        if (!lab) return nmzci_fail("out of memory%s", NULL);
        p = strstr(lab, "images-idx3-ubyte");
        if (!p) {
            free(lab);
            return nmzci_fail("cannot guess the labels file for '%s' (expected a name like train-images-idx3-ubyte)", spec);
        }
        memcpy(p, "labels-idx1-ubyte", 17);
        s = nmz_dataset_load_idx(out, spec, lab, limit);
        free(lab);
    } else {
        nmz_csv_opts co = nmz_csv_defaults();
        co.n_inputs = st->net ? nmz_net_input_size(st->net) : 0;
        co.header = header;
        if (nmzci_is_nmzd(spec)) { /* a .nmzd here too (show sample without a model): its table, the CSV's rule */
            nmz_table *t = NULL;
            nmz_select sel = nmz_select_defaults();
            sel.n_inputs = co.n_inputs;
            sel.header = header;
            s = nmz_table_load(&t, spec, NULL);
            if (s == NMZ_OK) s = nmz_table_dataset(t, &sel, out);
            nmz_table_free(t);
        } else {
            s = nmz_dataset_load_csv(out, spec, &co);
        }
        if (s == NMZ_OK && limit > 0) nmz_dataset_truncate(*out, limit);
    }
    if (s != NMZ_OK) return nmzci_lib_fail("cannot read data");
    return check_fit(st, spec, 0, learn, out);
}

/* the data fits the network: its class labels matched by name to the model's classes (learn: training data, a
 * new model takes them), its inputs, and the targets its loss reads */
static int check_fit(nmzci_state *st, const char *spec, int inputs_only, int learn, nmz_dataset **out) {
    /* (a prediction that ignores the other columns has no labels to match) */
    if (st->net && !inputs_only && nmz_dataset_match_classes(*out, st->net, learn) != NMZ_OK) {
        nmzci_eprintf("error: %s: %s\n", spec, nmz_last_error());
        nmz_dataset_free(*out);
        *out = NULL;
        return 1;
    }
    if (st->net && ((*out)->n_inputs != nmz_net_input_size(st->net) ||
                    (!inputs_only && (*out)->n_outputs != nmz_net_target_size(st->net)))) {
        if (nmz_net_target_size(st->net) != nmz_net_output_size(st->net))
            nmzci_eprintf("error: %s has %" PRId64 " input(s) and %" PRId64 " target value(s) per sample, but the network "
                            "has %" PRId64 " input(s) and its loss (%" PRId64 " outputs) reads %" PRId64 " target(s)\n",
                    spec, (*out)->n_inputs, (*out)->n_outputs, nmz_net_input_size(st->net), nmz_net_output_size(st->net),
                    nmz_net_target_size(st->net));
        else
            nmzci_eprintf("error: %s has %" PRId64 " input(s) and %" PRId64 " target value(s) per sample%s, but the network "
                            "has %" PRId64 " input(s) and %" PRId64 " output(s)\n",
                    spec, (*out)->n_inputs, (*out)->n_outputs, (*out)->n_classes ? " (one-hot classes)" : "",
                    nmz_net_input_size(st->net), nmz_net_output_size(st->net));
        nmz_dataset_free(*out);
        *out = NULL;
        return 1;
    }
    return 0;
}

/* the first words of a training summary, the same locally and remotely
 *: "Early stop" only when patience ended the run before the epoch
 * limit; a run that reaches the limit says so, with the epoch it kept.
 * target: the loss target (NaN: not known, 0: none). */
/* best > 0 (a validation set): the epoch whose weights the model has, the best validation loss's */
void nmzci_print_train_head(int cancelled, int converged, int early, int64_t epochs, int64_t best, double loss,
                            double target) {
    char kept[96] = "";
    if (best > 0) snprintf(kept, sizeof kept, ": kept the weights of epoch %" PRId64 " (best validation loss)", best);
    if (cancelled)
        nmzci_printf("Cancelled after %" PRId64 " epoch(s)%s, loss %.6g, ", epochs, kept, loss);
    else if (converged)
        nmzci_printf("Converged after %" PRId64 " epoch(s)%s, loss %.6g <= target %g, ", epochs, kept, loss, target);
    else if (early)
        nmzci_printf("Early stop after %" PRId64 " epoch(s) (no better validation loss since epoch %" PRId64 ")%s, loss %.6g, ", epochs, best,
               kept, loss);
    else if (best > 0)
        nmzci_printf("Finished %" PRId64 " epoch(s) (the epoch limit)%s, loss %.6g, ", epochs, kept, loss);
    else if (target > 0)
        nmzci_printf("Stopped at the epoch limit (%" PRId64 "): loss %.6g > target %g, ", epochs, loss, target);
    else
        nmzci_printf("Finished %" PRId64 " epoch(s): loss %.6g, ", epochs, loss);
}

/* a local run's checkpoint file: beside the model's (dir/m.nmz: dir/m.checkpoint.nmz), else here */
char *nmzci_checkpoint_path(const char *model) {
    size_t len = model ? strlen(model) : 0;
    if (!len) return nmzci_strdup("neuromz-checkpoint.nmz");
    if (len > 4 && !strcmp(model + len - 4, ".nmz")) {
        char *out = nmzci_aprintf("%s.checkpoint.nmz", model);
        if (out) memmove(out + len - 4, out + len, strlen(out + len) + 1); /* (NAME.nmz: NAME.checkpoint.nmz) */
        return out;
    }
    return nmzci_aprintf("%s.checkpoint.nmz", model);
}

int nmzci_checkpoint_arg(const char *v, int64_t *epochs, int64_t *minutes) {
    char *end;
    long long n = strtoll(v, &end, 10); /* (64-bit: a long is 32 on Windows) */
    *epochs = *minutes = -1;
    if (end != v && n >= 0 && n < LLONG_MAX) { /* (any number: a server takes 0..100000, PROTOCOL §12.4) */
        if (!*end) *epochs = n;
        else if (!strcmp(end, "m") || !strcmp(end, "min")) *minutes = n;
        else if (!strcmp(end, "h") && n <= LLONG_MAX / 60) *minutes = n * 60;
    }
    if (*epochs >= 0 || *minutes >= 0) return 0;
    return nmzci_fail("--checkpoint-every takes epochs (N, 0 = none) or a time (30m, 2h; 0m = none), not '%s'", v);
}

/* --groups SPEC or @FILE (one NAME=COLUMNS per line; blank lines and
 * lines starting with # skipped): *out = the groups joined by ';' for a
 * file, NULL for a spec given as it is. 0 = ok */
int nmzci_groups_arg(const char *spec, char **out) {
    char *text, *p, *res;
    size_t n = 0, len = 0;
    *out = NULL;
    if (spec[0] != '@') return 0;
    text = nmzci_read_file(spec + 1, &len); /* (whole, NUL-terminated: not by ftell's long, 32-bit on Windows) */
    res = text ? malloc(len + 2) : NULL;
    if (!text || !res) {
        free(text);
        free(res);
        return nmzci_fail_file("--groups @FILE", spec + 1);
    }
    for (p = text; *p;) {
        char *e = strchr(p, '\n'), *a = p, *b;
        if (e) *e = '\0';
        b = a + strlen(a);
        while (*a == ' ' || *a == '\t') a++;
        while (b > a && (b[-1] == ' ' || b[-1] == '\t' || b[-1] == '\r')) b--;
        if (b > a && *a != '#') {
            if (n) res[n++] = ';';
            memcpy(res + n, a, (size_t)(b - a));
            n += (size_t)(b - a);
        }
        p = e ? e + 1 : b + strlen(b);
    }
    res[n] = '\0';
    free(text);
    if (!n) {
        free(res);
        return nmzci_fail("--groups @FILE: '%s' has no groups (NAME=COLUMNS, one per line)", spec + 1);
    }
    *out = res;
    return 0;
}

/* predict --rows FILE|-: rows of numbers, one sample per line (commas or
 * spaces between them; blank lines skipped), each of n_in values */
int nmzci_read_rows(const char *path, int64_t n_in, float **out, int64_t *n_rows) {
    int from_input = !strcmp(path, "-"); /* "-": the user's input, through the caller (nmzc_callbacks.read_line) */
    FILE *f = from_input ? NULL : nmzci_fopen(path, "r");
    char *line;
    float *x = NULL;
    int64_t n = 0, cap = 0, lineno = 0;
    *out = NULL;
    *n_rows = 0;
    if (!f && !from_input) return nmzci_fail_file(NULL, path);
    while ((line = f ? nmzci_read_line(f) : nmzci_input_line()) != NULL) {
        char *p = line, *end;
        int64_t k = 0;
        lineno++;
        while (*p == ' ' || *p == '\t' || *p == '\r') p++;
        if (!*p) {
            free(line);
            continue;
        }
        if (n == cap) {
            size_t rows = (size_t)(cap ? cap * 2 : 256);
            size_t per = (size_t)(n_in > 0 ? n_in : 1);
            float *nx = rows <= SIZE_MAX / sizeof *nx / per ? realloc(x, rows * per * sizeof *nx) : NULL;
            if (nx) cap = (int64_t)rows;
            if (!nx) {
                free(line);
                free(x);
                if (f) fclose(f);
                return nmzci_fail("out of memory for the rows of %s", path);
            }
            x = nx;
        }
        while (*p) {
            double v = strtod(p, &end);
            if (end == p || k == n_in) {
                nmzci_eprintf("error: %s:%" PRId64 ": expected %" PRId64 " number%s on a line (the model's inputs)%s\n", path,
                              lineno, n_in, CLI_S(n_in),
                        end == p ? ", found something else" : ", found more");
                free(line);
                free(x);
                if (f) fclose(f);
                return 1;
            }
            x[(size_t)n * (size_t)n_in + (size_t)k++] = (float)v;
            p = end;
            while (*p == ' ' || *p == '\t' || *p == ',' || *p == ';' || *p == '\r') p++;
        }
        free(line);
        if (k != n_in) {
            nmzci_eprintf("error: %s:%" PRId64 ": %" PRId64 " number%s, the model takes %" PRId64 "\n", path, lineno, k,
                          CLI_S(k), n_in);
            free(x);
            if (f) fclose(f);
            return 1;
        }
        n++;
    }
    if (f) fclose(f);
    *out = x;
    *n_rows = n;
    return 0;
}

/* ------------------------------------------- columns, windows, binary data */

void nmzci_data_defaults(nmzci_data_opts *d) {
    memset(d, 0, sizeof *d);
    d->header = -1;
    d->win = nmz_window_defaults();
}

int nmzci_data_used(const nmzci_data_opts *d) { return d->inputs || d->targets || d->windowed; }

int nmzci_data_check(const nmzci_data_opts *d) {
    if (d->window_option && !d->windowed) return nmzci_fail("%s needs --window N", d->window_option);
    return 0;
}

/* 1 consumed, 0 not a data option, -1 a bad value */
int nmzci_data_option(int argc, char **argv, int *i, nmzci_data_opts *d) {
    static const char *const window_options[] = {"--scale-columns", "--scale-ref", "--series", "--scale-only", "--window-rows",
                                                 "--val-window-rows", "--stride", "--horizon", "--window-scale",
                                                 "--scale-targets", NULL};
    const char *a = argv[*i], *v;
    int64_t n;
    int k;
    for (k = 0; window_options[k] && !d->window_option; k++)
        if (!strcmp(a, window_options[k])) d->window_option = window_options[k];
    if (!strcmp(a, "--inputs") || !strcmp(a, "--targets") || !strcmp(a, "--scale-columns") || !strcmp(a, "--scale-ref") ||
        !strcmp(a, "--series") || !strcmp(a, "--scale-only") || !strcmp(a, "--window-rows") || !strcmp(a, "--val-window-rows")) {
        if (!(v = nmzci_opt_value(argc, argv, i))) return -1;
        if (!strcmp(a, "--inputs")) d->inputs = v;
        else if (!strcmp(a, "--targets")) d->targets = v;
        else if (!strcmp(a, "--scale-columns")) d->win.scale_columns = v;
        else if (!strcmp(a, "--scale-ref")) d->win.scale_ref = v;
        else if (!strcmp(a, "--scale-only")) d->win.scale_only = v; /* divided by the window's scale, no shift */
        else if (!strcmp(a, "--window-rows")) d->win.rows = v;      /* the rows that end a window */
        else if (!strcmp(a, "--val-window-rows")) d->val_rows = v;  /* those of the validation file */
        else d->win.series = v;
        return 1;
    }
    if (!strcmp(a, "--resize")) {
        d->resize = 1;
        return 1;
    }
    if (!strcmp(a, "--noise")) {
        if (!(v = nmzci_opt_value(argc, argv, i))) return -1;
        if (!nmzci_parse_double(v, &d->noise) || !(d->noise > 0) || d->noise > FLT_MAX) { /* (any: it was at most 255) */
            nmzci_fail("--noise needs the noise's sigma on the 0..255 scale, e.g. 25, got '%s'", v);
            return -1;
        }
        return 1;
    }
    if (!strcmp(a, "--window") || !strcmp(a, "--stride") || !strcmp(a, "--horizon")) {
        if (!(v = nmzci_opt_value(argc, argv, i))) return -1;
        if (!nmzci_parse_int(v, !strcmp(a, "--horizon") ? 0 : 1, INT64_MAX, &n)) {
            nmzci_fail("%s needs a whole number", a);
            return -1;
        }
        if (!strcmp(a, "--window")) {
            d->win.window = n;
            d->windowed = 1;
        } else if (!strcmp(a, "--stride")) {
            d->win.stride = n;
        } else {
            d->win.horizon = n;
        }
        return 1;
    }
    if (!strcmp(a, "--window-scale")) {
        char *kind; /* (whole: a cut one could have read as another) */
        const char *colon;
        nmz_status ks;
        if (!(v = nmzci_opt_value(argc, argv, i))) return -1;
        colon = strchr(v, ':');
        if (!(kind = nmzci_aprintf("%.*s", colon ? (int)(colon - v) : (int)strlen(v), v))) {
            nmzci_fail("out of memory%s", "");
            return -1;
        }
        ks = nmz_wscale_parse(kind, &d->win.scale);
        free(kind);
        if (ks != NMZ_OK) {
            nmzci_eprintf("error: %s\n", nmz_last_error());
            return -1;
        }
        if (colon) { /* minmax:LO,HI, an output range */
            char *end;
            double lo = strtod(colon + 1, &end), hi;
            if (d->win.scale != NMZ_WSCALE_MINMAX || end == colon + 1 || *end != ',' ||
                (hi = strtod(end + 1, &end), *end != '\0') || !(hi > lo)) {
                nmzci_fail("--window-scale minmax:LO,HI takes an output range with LO < HI (e.g. minmax:-1,1), not '%s'", v);
                return -1;
            }
            d->win.has_range = 1;
            d->win.range_lo = lo;
            d->win.range_hi = hi;
        }
        return 1;
    }
    if (!strcmp(a, "--scale-targets")) {
        if (!(v = nmzci_opt_value(argc, argv, i))) return -1;
        if (!strcmp(v, "none")) d->win.scale_targets = 0;
        else if (!strcmp(v, "same")) d->win.scale_targets = 1;
        else if (!strcmp(v, "diff")) d->win.scale_targets = 2;
        else if (strchr(v, ',')) d->win.target_modes = v; /* one per target: the library checks them */
        else {
            nmzci_fail("--scale-targets is none, same (like the inputs) or diff (the scale only), or one of them per target "
                     "(M,M,...), not '%s'", v);
            return -1;
        }
        return 1;
    }
    return 0;
}

/* a whole file, NUL-terminated (*n: its bytes); NULL if it cannot be read */
char *nmzci_read_file(const char *path, size_t *n) {
    FILE *f = nmzci_fopen(path, "rb");
    char *buf = NULL;
    size_t len = 0, cap = 0;
    if (!f) return NULL;
    for (;;) {
        size_t k;
        if (len + 65536 + 1 > cap) {
            char *nb;
            cap = cap ? cap * 2 : 1 << 16;
            if (!(nb = realloc(buf, cap))) {
                free(buf);
                fclose(f);
                return NULL;
            }
            buf = nb;
        }
        k = fread(buf + len, 1, 65536, f);
        len += k;
        if (k < 65536) break;
    }
    fclose(f);
    buf[len] = '\0';
    *n = len;
    return buf;
}

int nmzci_is_nmzd(const char *path) { return nmzci_nmzd_version(path) > 0; }

/* a .nmzd file's version (1, or 2 with float64 columns), 0 if not one */
int nmzci_nmzd_version(const char *path) {
    static const unsigned char magic[8] = {0x89, 'N', 'M', 'Z', 'D', '\r', '\n', 0x1a};
    unsigned char b[12];
    FILE *f = nmzci_fopen(path, "rb");
    size_t n;
    if (!f) return 0;
    n = fread(b, 1, sizeof b, f);
    fclose(f);
    if (n < 8 || memcmp(b, magic, 8)) return 0;
    if (n < 12) return 1;
    return (int)((unsigned)b[8] | (unsigned)b[9] << 8 | (unsigned)b[10] << 16 | (unsigned)b[11] << 24);
}

int nmzci_image_output_input(nmz_net *net, int64_t *c, int64_t *h, int64_t *w) {
    const nmz_layer *l0 = net && nmz_net_layer_count(net) ? nmz_net_layer(net, 0) : NULL;
    if (!nmz_net_image_output(net, NULL, NULL, NULL) || !l0 || l0->in_rank != 3) return 0;
    *c = l0->in_shape[0];
    *h = l0->in_shape[1];
    *w = l0->in_shape[2];
    return 1;
}

/* an image-output model's data: a CSV with an image column (the images the inputs and the targets), with
 * --noise the inputs noisy */
static int load_images(nmzci_state *st, const char *spec, const nmzci_data_opts *d, nmz_dataset **out) {
    nmz_text_opts to = nmz_text_defaults();
    int64_t c, h, w;
    if (!nmzci_is_csv(spec)) return nmzci_fail("an image-output model reads a CSV with an image column; '%s' is not a .csv", spec);
    if (d->targets) return nmzci_fail("--targets: an image-output model's targets are its images%s", "");
    if (d->noise > 0 && !(nmzci_image_output_input(st->net, &to.image[0], &to.image[1], &to.image[2]) &&
                          nmz_net_image_output(st->net, &c, &h, &w) && c == to.image[0] && h == to.image[1] &&
                          w == to.image[2]))
        return nmzci_fail("--noise needs a model whose output image has its input's shape%s", "");
    nmzci_image_output_input(st->net, &to.image[0], &to.image[1], &to.image[2]);
    to.image_resize = d->resize;
    to.input_column = d->inputs;
    if (nmz_dataset_load_images(out, spec, &to) != NMZ_OK) return nmzci_lib_fail("cannot read data");
    if (d->limit > 0) nmz_dataset_truncate(*out, d->limit);
    if (d->noise > 0 && nmz_dataset_set_noise(*out, d->noise, d->noise_seed) != NMZ_OK) return nmzci_lib_fail("--noise");
    return 0;
}

/* a diffusion model's data: a CSV with a text and an image column; each read of a row draws its timestep and noise
 * from d->noise_seed (the command's --seed) */
static int load_diffusion(nmzci_state *st, const char *spec, const nmzci_data_opts *d, nmz_dataset **out) {
    nmz_text_opts to = nmz_text_defaults();
    if (!nmzci_is_csv(spec)) return nmzci_fail("a diffusion model reads a CSV of text,image rows; '%s' is not a .csv", spec);
    if (d->noise > 0) return nmzci_fail("--noise: a diffusion model draws its own noise (--seed N picks it)%s", "");
    if (nmzci_data_used(d)) return nmzci_fail("--inputs, --targets and --window: a diffusion model reads a CSV's text and image columns%s", "");
    to.image_resize = d->resize;
    if (nmz_dataset_load_diffusion(out, spec, st->net, &to, d->noise_seed) != NMZ_OK) return nmzci_lib_fail("cannot read data");
    if ((*out)->invalid_utf8)
        nmzci_eprintf("warning: %s: %zu invalid UTF-8 byte(s) were read as U+FFFD\n", spec, (*out)->invalid_utf8);
    if (d->limit > 0) nmz_dataset_truncate(*out, d->limit);
    return 0;
}

int nmzci_load_data_ex(nmzci_state *st, const char *spec, int want_test, const nmzci_data_opts *d, nmz_dataset **out) {
    nmz_table *t = NULL;
    nmz_select sel = nmz_select_defaults();
    nmz_table_opts to = nmz_table_defaults();
    nmz_status s;
    int special = st->net && nmz_net_is_sequence(st->net);
    *out = NULL;
    if (nmzci_data_check(d)) return 1;
    if (!strcmp(spec, "mnist") || !strncmp(spec, "mnist:", 6) || !strcmp(spec, "cifar10") || !strncmp(spec, "cifar10:", 8) ||
        ends_with(spec, "idx3-ubyte"))
        special = 1;
    if (st->net && nmz_net_diffusion(st->net, NULL)) return load_diffusion(st, spec, d, out);
    if (st->net && nmz_net_image_output(st->net, NULL, NULL, NULL)) return load_images(st, spec, d, out);
    if (d->noise > 0) return nmzci_fail("--noise is for an image-output model (C:out)%s", "");
    if (st->net && nmz_net_is_sequence(st->net) && nmzci_is_csv(spec)) { /* rows of a text model */
        if (d->windowed) return nmzci_fail("--window is for series of numbers, not the rows of a text model%s", NULL);
        return load_text(st, spec, d->limit, d->seq_len, d->inputs, d->targets, d->resize, out);
    }
    if (d->resize) return nmzci_fail("--resize is for an image model's images%s", "");
    if (special || (!nmzci_data_used(d) && !d->inputs_only && !d->want_names && !nmzci_is_nmzd(spec))) { /* as before */
        if (special && nmzci_data_used(d))
            return nmzci_fail("--inputs, --targets and --window are for CSV and .nmzd files, not '%s'", spec);
        return load_data(st, spec, want_test, d->limit, d->header, d->seq_len, d->learn_classes, out);
    }
    if (d->windowed && !d->targets && !d->inputs)
        return nmzci_fail("--window needs the columns: --inputs (the features of each row) and --targets%s", NULL);
    if (nmz_table_load(&t, spec, &to) != NMZ_OK) return nmzci_lib_fail("cannot read data");
    sel.inputs = d->inputs;
    sel.targets = d->targets;
    sel.header = d->header;
    sel.name = spec;
    sel.inputs_only = d->inputs_only;
    if (!d->inputs && !d->targets) sel.n_inputs = st->net ? nmz_net_input_size(st->net) : 0;
    if (d->windowed) { /* one copy of the series, each batch's windows cut when needed */
        nmz_window_opts w = d->win;
        w.lazy = 1;
        s = nmz_table_windows(t, &sel, &w, out);
    }
    else s = nmz_table_dataset(t, &sel, out);
    nmz_table_free(t);
    if (s != NMZ_OK) return nmzci_lib_fail("cannot read data");
    if (d->limit > 0) nmz_dataset_truncate(*out, d->limit);
    /* predict without --targets reads the inputs; the other columns are not targets to check */
    return check_fit(st, spec, d->inputs_only && ((*out)->n_outputs == 0 || !d->targets), d->learn_classes, out);
}

/* the files of DATA arguments: FILE, a glob pattern, or @LIST (a file of
 * paths, one per line; blank lines and # comments skipped) */
static int add_file(char ***v, int *n, int *cap, const char *s) {
    if (*n == *cap) {
        char **q = realloc(*v, (size_t)(*cap = *cap ? *cap * 2 : 16) * sizeof *q);
        if (!q) return nmzci_fail("out of memory%s", NULL);
        *v = q;
    }
    if (!((*v)[*n] = nmzci_strdup(s))) return nmzci_fail("out of memory%s", NULL);
    (*n)++;
    return 0;
}

static int add_spec(char ***v, int *n, int *cap, const char *a, int depth) {
    char *home = nmzci_home_path(a); /* ~/x.csv, @~/list.txt (a list's lines too) */
    if (home) {
        int r = add_spec(v, n, cap, home, depth);
        free(home);
        return r;
    }
    if (a[0] == '@' && a[1]) {
        FILE *f = nmzci_fopen(a + 1, "rb");
        char *line;
        if (!f) return nmzci_fail_file("the list", a + 1);
        if (depth > 0) {
            fclose(f);
            return nmzci_fail("a list file cannot name another list (%s)", a);
        }
        while ((line = nmzci_read_line(f)) != NULL) {
            char *p = line, *e;
            int r = 0;
            while (*p == ' ' || *p == '\t') p++;
            e = p + strlen(p);
            while (e > p && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r')) *--e = '\0';
            if (*p && *p != '#') r = add_spec(v, n, cap, p, depth + 1);
            free(line);
            if (r) {
                fclose(f);
                return 1;
            }
        }
        fclose(f);
        return 0;
    }
    if (nmzci_is_dir(a)) { /* a folder: its files, in the order of their names (not the files in its folders) */
        size_t len = strlen(a);
        char *pat = malloc(len + 3), **m = NULL;
        int k, nm = 0, r = 0;
        if (!pat) return nmzci_fail("out of memory%s", NULL);
        snprintf(pat, len + 3, "%s%s*", a, len && (a[len - 1] == '/' || a[len - 1] == '\\') ? "" : "/");
        r = nmzci_glob(pat, &m, &nm) ? nmzci_fail("cannot list the folder '%s'", a) : 0;
        free(pat);
        if (!r && nm == 0) r = nmzci_fail("the folder %s has no files", a);
        for (k = 0; k < nm; k++) {
            if (!r) r = add_file(v, n, cap, m[k]);
            free(m[k]);
        }
        free(m);
        return r;
    }
    if (nmzci_has_wildcard(a) && !nmzci_file_exists(a)) {
        char **m = NULL;
        int k, nm = 0, r = 0;
        if (nmzci_glob(a, &m, &nm)) return nmzci_fail("cannot expand '%s'", a);
        if (nm == 0) {
            char *abs = nmzci_abspath(a);
            r = nmzci_fail("no file matches %s", abs ? abs : a);
            free(abs);
        }
        for (k = 0; k < nm; k++) {
            if (!r) r = add_file(v, n, cap, m[k]);
            free(m[k]);
        }
        free(m);
        return r;
    }
    return add_file(v, n, cap, a);
}

int nmzci_expand_files(int n_specs, char **specs, char ***out, int *n_out) {
    char **v = NULL;
    int n = 0, cap = 0, i;
    for (i = 0; i < n_specs; i++)
        if (add_spec(&v, &n, &cap, specs[i], 0)) {
            nmzci_free_files(v, n);
            return 1;
        }
    if (n == 0) {
        free(v);
        return nmzci_fail("no data files%s", NULL);
    }
    *out = v;
    *n_out = n;
    return 0;
}

void nmzci_free_files(char **v, int n) {
    int i;
    for (i = 0; v && i < n; i++) free(v[i]);
    free(v);
}

const char *nmzci_char_label(uint32_t cp, char *buf, size_t n) {
    if (cp == '\n')
        snprintf(buf, n, "%s", nmzci_print_is_ascii() ? "\\n" : "⏎");
    else if (cp == ' ')
        snprintf(buf, n, "%s", nmzci_print_is_ascii() ? "' '" : "␣");
    else if (cp == '\t')
        snprintf(buf, n, "\\t");
    else if (cp < 0x20 || cp == 0x7f)
        snprintf(buf, n, "U+%04X", (unsigned)cp);
    else if (cp >= 0x80 && nmzci_print_is_ascii())
        snprintf(buf, n, "U+%04X", (unsigned)cp);
    else {
        char u[5];
        nmz_utf8_encode(cp, u);
        snprintf(buf, n, "%s", u);
    }
    return buf;
}

/* one output value for people: 6 significant digits, the same locally and
 * remotely (the server sends float32s; files and --json keep all 9) */
const char *nmzci_fmt_output(float v) {
    char *b = CX->fmt_out[CX->fmt_out_k++ & 3]; /* four at once in one printf */
    snprintf(b, sizeof CX->fmt_out[0], "%.6g", (double)v);
    return b;
}

/* ------------------------------------------------------------ timing */


void nmzci_timing_init(void) {
    char *v = nmzci_env_text("NEUROMZ_TIMING"); /* (whole) */
    CX->timing = v && strcmp(v, "0");
    free(v);
    if (CX->timing) CX->t_start = CX->t_last = nmzci_now();
}

int nmzci_timing_on(void) { return CX->timing > 0; }

void nmzci_timing(const char *fmt, ...) {
    char *what, *line; /* (whole: they were what[300] and line[400]) */
    va_list ap;
    double now;
    if (CX->timing <= 0) return;
    now = nmzci_now();
    va_start(ap, fmt);
    what = nmzci_vaprintf(fmt, ap);
    va_end(ap);
    line = nmzci_aprintf("timing: %.4f s (+%.4f) %s\n", now - CX->t_start, now - CX->t_last, what ? what : "?");
    if (nmzci_json_enabled() && !nmzci_json_lines())
        nmzci_json_timing(now - CX->t_start, now - CX->t_last, what ? what : "?"); /* into the object */
    if (line) nmzci_trace_line(line); /* past --json's capture, as before */
    free(what);
    free(line);
    CX->t_last = now;
}

/* a job's state as a phrase: "is queued", "is held", "is preparing", "is running", "has succeeded", "has failed",
 * "was cancelled", "was interrupted" (not "is succeeded") */
const char *nmzci_job_state_phrase(const char *state) {
    char *out;
    if (!strcmp(state, "succeeded") || !strcmp(state, "failed")) out = nmzci_aprintf("has %s", state);
    else if (!strcmp(state, "cancelled") || !strcmp(state, "interrupted")) out = nmzci_aprintf("was %s", state);
    else out = nmzci_aprintf("is %s", state); /* (the server's state, whole) */
    if (!out) return state;
    free(CX->phrase);
    CX->phrase = out;
    return out;
}

/* every row's outputs, in the library's chunks (256 rows: the same numbers as one call); on a GPU the inputs stay
 * there (a lazy dataset's windows are cut there). 0 = ok */
int nmzci_predict_dataset(nmz_net *net, const nmz_dataset *ds, float *y) {
    return nmz_net_predict_dataset(net, ds, y, NULL, NULL, NULL) == NMZ_OK ? 0 : -1;
}

/* a size for people: 812 B, 6 KB, 4.2 MB (1024-based, like the file managers' KiB) */
const char *nmzci_fmt_size(long long n, char *buf, size_t len) {
    if (n < 1024) snprintf(buf, len, "%lld B", n);
    else if (n < 1024LL * 1024) snprintf(buf, len, n < 10 * 1024 ? "%.1f KB" : "%.0f KB", n / 1024.0);
    else if (n < 1024LL * 1024 * 1024) snprintf(buf, len, n < 10LL * 1024 * 1024 ? "%.1f MB" : "%.0f MB", n / 1048576.0);
    else snprintf(buf, len, "%.1f GB", n / 1073741824.0);
    return buf;
}

/* --json: the file a command wrote, "file" (absolute) and "bytes" */
void nmzci_json_file(const char *path) {
    long long size = -1, mtime = 0;
    char *abs = nmzci_abspath(path);
    if (nmzci_file_stamp(path, &size, &mtime)) size = -1;
    nmzci_json_str("file", abs ? abs : path);
    if (size >= 0) nmzci_json_int("bytes", size);
    free(abs);
}

/* a command wrote its result to a file (--out): one line for the terminal, `trace -> t.json (6 KB)` */
void nmzci_wrote_file(const char *what, const char *path) {
    long long size = -1, mtime = 0;
    char sz[32];
    if (nmzci_file_stamp(path, &size, &mtime)) size = -1;
    if (size >= 0) nmzci_printf("%s -> %s (%s)\n", what, path, nmzci_fmt_size(size, sz, sizeof sz));
    else nmzci_printf("%s -> %s\n", what, path);
    nmzci_json_file(path);
}

/* ASCII letters compared without case (file extensions); <0, 0, >0 */
int nmzci_strcasecmp(const char *a, const char *b) {
    for (;; a++, b++) {
        int ca = (unsigned char)*a, cb = (unsigned char)*b;
        if (ca >= 'A' && ca <= 'Z') ca += 32;
        if (cb >= 'A' && cb <= 'Z') cb += 32;
        if (ca != cb || !ca) return ca - cb;
    }
}

/* `test 1 1`: numbers where test takes a data file: the message says what test takes and that one sample is
 * `predict 1 1`; 1 = refused */
int nmzci_test_numbers(int argc, char **argv) {
    nmzp_buf hint; /* (every number: it was hint[400]) */
    int i, n = 0, rc;
    double d;
    nmzp_buf_init(&hint);
    nmzp_buf_printf(&hint, "one sample is `predict");
    for (i = 1; i < argc && !nmzci_is_option(argv[i]); i++) {
        if (!nmzci_parse_double(argv[i], &d) || (n == 0 && nmzci_file_exists(argv[i]))) {
            nmzp_buf_free(&hint);
            return 0;
        }
        nmzp_buf_printf(&hint, " %s", argv[i]);
        n++;
    }
    if (n == 0) {
        nmzp_buf_free(&hint);
        return 0;
    }
    nmzp_buf_printf(&hint, "`");
    rc = nmzci_fail_hint("test takes a data file (CSV, .nmzd, mnist), not numbers%s", NULL,
                         hint.oom || !hint.data ? "one sample is `predict ...`" : hint.data);
    nmzp_buf_free(&hint);
    return rc;
}

/* a count for people: 812, 27.6K, 124.4M, 1.5B */
const char *nmzci_fmt_count(long long n, char *buf, size_t len) {
    if (n < 10000) snprintf(buf, len, "%lld", n);
    else if (n < 1000000) snprintf(buf, len, "%.1fK", n / 1e3);
    else if (n < 1000000000) snprintf(buf, len, "%.1fM", n / 1e6);
    else snprintf(buf, len, "%.2fB", n / 1e9);
    return buf;
}

/* a file that could not be opened or read: "WHAT: no file /abs/path" when it is not there, else "WHAT: cannot
 * read /abs/path"; WHAT may be NULL. Returns 1. */
int nmzci_fail_file(const char *what, const char *path) {
    char *abs = nmzci_abspath(path);
    int there = nmzci_file_exists(path);
    nmzci_eprintf("error: %s%s%s %s\n", what ? what : "", what ? ": " : "", there ? "cannot read" : "no file",
            abs ? abs : path);
    free(abs);
    return 1;
}

/* ------------------------------------------------------- escapes */

/* \n is a newline, \\ a backslash; any other backslash stays as it is. In place: never longer. */
void nmzci_unescape(char *s) {
    char *w = s;
    if (!s) return;
    while (*s) {
        if (s[0] == '\\' && s[1] == 'n') {
            *w++ = '\n';
            s += 2;
        } else if (s[0] == '\\' && s[1] == '\\') {
            *w++ = '\\';
            s += 2;
        } else {
            *w++ = *s++;
        }
    }
    *w = '\0';
}

/* (round 6c) the same reading for a program's typed text: a copy, its length */
char *nmzc_text_unescape(const char *typed, size_t *n) {
    size_t len = typed ? strlen(typed) : 0;
    char *t = malloc(len + 1);
    if (n) *n = 0;
    if (!t) return NULL;
    memcpy(t, typed ? typed : "", len + 1);
    nmzci_unescape(t);
    if (n) *n = strlen(t); /* (a typed text has no zero byte, and no escape makes one) */
    return t;
}

void nmzc_free(void *p) { free(p); }

/* the values of the options that take text, before any command reads them: --text (trace, step,
 * gradcheck, show gates and attention, compare), --stop, --say, --end, --chat-user, --chat-agent (generate's text:
 * nmzci_generate_text) */
void nmzci_unescape_text_options(int argc, char **argv) {
    static const char *const k[] = {"--text", "--stop", "--say", "--end", "--chat-user", "--chat-agent", NULL};
    int i, j;
    for (i = 1; i < argc; i++)
        for (j = 0; k[j]; j++) {
            size_t n = strlen(k[j]);
            if (!strncmp(argv[i], k[j], n) && argv[i][n] == '=') {
                nmzci_unescape(argv[i] + n + 1);
            } else if (!strcmp(argv[i], k[j]) && i + 1 < argc) {
                nmzci_unescape(argv[++i]);
            } else {
                continue;
            }
            break;
        }
}


void nmzci_text_escape(int on) { CX->escape_out = on; }

/* generated text on stdout; with --escape on one line: a newline as \n, a backslash as \\, so that it
 * pastes into the next --prime */
void nmzci_put_text(const char *p, size_t n) {
    size_t i;
    if (!CX->escape_out) {
        nmzci_fwrite_out(p, 1, n);
        return;
    }
    for (i = 0; i < n; i++) {
        if (p[i] == '\n') nmzci_fputs_out("\\n");
        else if (p[i] == '\\') nmzci_fputs_out("\\\\");
        else nmzci_putchar(p[i]);
    }
}
