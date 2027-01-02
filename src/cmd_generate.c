/* cmd_generate.c — `generate`, and the generation session kept between
 * calls. */
#include "client.h"
#include "ctx.h"
#include "remote.h"

#include <limits.h>
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "neuromz_layer.h" /* layer shapes for `show` */
#include "commands.h"

/* -------------------------------------------------------------- generate */

/* does `item` (its n bytes) occur as a whole line of the file? (small files only; round 6c: compared by their bytes,
 * a zero byte too: strcmp ended both at the first) */
static int line_in_file(const char *path, const char *item, size_t n_item) {
    FILE *f = nmzci_fopen(path, "rb");
    char *line;
    size_t n = 0;
    int found = 0;
    if (!f) return 0;
    while (!found && (line = nmzci_read_line_n(f, &n)) != NULL) {
        while (n && (line[n - 1] == ' ' || line[n - 1] == '\t')) line[--n] = '\0';
        found = (n == n_item && !memcmp(line, item, n)) ||
                (n >= 3 && !memcmp(line, "\xef\xbb\xbf", 3) && n - 3 == n_item && !memcmp(line + 3, item, n_item));
        free(line);
    }
    fclose(f);
    return found;
}

/* one training item as the model sees it: trailing blanks and a UTF-8 BOM
 * removed, the model's text normalisation applied (malloc'd, or NULL) */
static char *item_key(const char *line, size_t n, unsigned normalize, int first, size_t *n_key) {
    size_t m = 0, i;
    uint32_t *cps = NULL;
    char *out;
    if (first && n >= 3 && !memcmp(line, "\xef\xbb\xbf", 3)) line += 3, n -= 3;
    while (n && (line[n - 1] == ' ' || line[n - 1] == '\t' || line[n - 1] == '\r')) n--;
    *n_key = 0;
    if (!normalize) {
        if (!(out = malloc(n + 1))) return NULL;
        memcpy(out, line, n);
        out[n] = '\0';
        *n_key = n;
        return out;
    }
    if (nmz_utf8_decode(line, n, &cps, &m, NULL) != NMZ_OK) return NULL;
    m = nmz_text_normalize(cps, m, normalize);
    if ((out = malloc(4 * m + 1)) != NULL) {
        size_t k = 0;
        for (i = 0; i < m; i++) {
            char b[5];
            int len = nmz_utf8_encode(cps[i], b);
            memcpy(out + k, b, (size_t)len);
            k += (size_t)len;
        }
        out[k] = '\0';
        *n_key = k;
    }
    free(cps);
    return out;
}

/* After training on a text file, the model remembers where it came from and,
 * for line-per-item data, which items it saw (as hashes), so `generate
 * --new-only` and `show gates` work without --data. */
void nmzci_remember_data_source(nmzci_state *st, const char *spec) {
    const nmz_vocab *v = nmz_net_vocab(st->net);
    char *path, **items = NULL, *line;
    size_t *lens = NULL, nl = 0, nk = 0; /* (round 6c) each item's bytes: a zero byte in one is part of it */
    int n = 0, cap = 0, ok = 1;
    FILE *f;
    if (!v || !nmz_net_is_sequence(st->net) || !nmzci_file_exists(spec)) return;
    path = nmzci_abspath(spec);
    if (v->items && (f = nmzci_fopen(spec, "rb")) != NULL) {
        while (ok && (line = nmzci_read_line_n(f, &nl)) != NULL) {
            char *key = item_key(line, nl, v->normalize, n == 0 && cap == 0, &nk);
            free(line);
            if (!key) {
                ok = 0;
            } else if (!nk) {
                free(key);
            } else {
                if (n == cap) {
                    int c2 = cap ? 2 * cap : 256;
                    char **g = realloc(items, (size_t)c2 * sizeof *g);
                    size_t *gl = g ? realloc(lens, (size_t)c2 * sizeof *gl) : NULL;
                    if (g) items = g;
                    if (gl) lens = gl;
                    if (!g || !gl) {
                        free(key);
                        ok = 0;
                        break;
                    }
                    cap = c2;
                }
                lens[n] = nk;
                items[n++] = key;
            }
        }
        fclose(f);
    }
    if (!ok || nmz_net_set_data_source_n(st->net, path, (const char *const *)items, lens, ok ? n : 0) != NMZ_OK)
        nmzci_printf("  (note: could not record the training data in the model)\n");
    while (n > 0) free(items[--n]);
    free(items);
    free(lens);
    free(path);
}

/* is prime + out (its b bytes) one of the training items? (round 6c: by their bytes, a zero byte of a byte-level
 * model's item too; strlen ended it there) */
static int item_known(const nmz_net *net, const char *data, const char *prime, const char *out, size_t b) {
    size_t a = prime ? strlen(prime) : 0;
    char *full = malloc(a + b + 1);
    int known;
    if (!full) return 0;
    memcpy(full, prime ? prime : "", a);
    memcpy(full + a, out, b);
    full[a + b] = '\0';
    known = data ? line_in_file(data, full, a + b) : nmz_net_knows_item_n(net, full, a + b) > 0;
    free(full);
    return known;
}

/* --stop TEXT (its escapes, \n and \\, are read with every text option's) */
static char *stop_text(const char *val) {
    size_t n = strlen(val);
    char *stop = malloc(n + 1);
    if (stop) memcpy(stop, val, n + 1);
    return stop;
}

/* streaming: each piece of the text as it becomes final; the prime before the first (so a prime the model
 * refuses is not printed before the error) */
static int print_piece(void *user, const char *p, size_t n) {
    const char **prime = (const char **)user;
    if (prime && *prime) {
        nmzci_put_text(*prime, strlen(*prime));
        *prime = NULL;
    }
    nmzci_put_text(p, n);
    nmzci_flush(NMZC_OUT);
    return 0;
}

/* the generation stops at its next step after Ctrl-C (nmzci_catch_ctrl_c) */
static int gen_stop(void *user) {
    (void)user;
    return nmzci_stopped();
}

void nmzci_gen_window_note(int64_t window) {
    nmzci_json_int("window", window);
    if (!nmzci_json_enabled())
        nmzci_eprintf("note: the text goes past the model's context window (%" PRId64 " positions): from there on the model "
                "sees only the newest %" PRId64 ", so it may lose the thread\n",
                window, window / 2 > 0 ? window / 2 : 1);
    nmzci_flush(NMZC_ERR);
}

void nmzci_gen_stopped(void) {
    nmzci_json_bool("interrupted", 1);
    if (!nmzci_json_enabled()) nmzci_printf("%s\n", nmzci_stopped_by());
}

/* ------------------------------------------------------------ --out, --run */

int nmzci_gen_dest_option(nmzci_gen_dest *d, const char *opt, const char *val) {
    if (!strcmp(opt, "--out")) d->out = val;
    else if (!strcmp(opt, "--run")) d->run = val;
    else return 0;
    return 1;
}

int nmzci_gen_dest_check(const nmzci_gen_dest *d, int64_t count) {
    if (d->out && !*d->out) return nmzci_fail("--out needs a file name%s", "");
    if (d->run && !*d->run) return nmzci_fail("--run needs a command%s", "");
    if (d->out && count > 1 && !strstr(d->out, "{n}"))
        return nmzci_fail("--count above 1 writes a file per result: put {n} (the result's number, 1..N) in --out, "
                        "e.g. --out %s", "out-{n}.txt");
    if (d->run && strstr(d->run, "{out}") && !d->out)
        return nmzci_fail("{out} in --run is the file --out writes: give --out FILE%s", "");
    return 0;
}

/* pattern with {n} and {out} filled in (malloc'd; NULL without memory) */
static char *fill(const char *pattern, int64_t n, const char *file) {
    char num[24]; /* (an int64's 20 digits and its sign) */
    size_t cap = strlen(pattern) + 1, len = 0;
    const char *p;
    char *s;
    snprintf(num, sizeof num, "%" PRId64, n);
    for (p = pattern; (p = strchr(p, '{')) != NULL; p++) /* room for every replacement */
        cap += strlen(num) + (file ? strlen(file) : 0);
    if (!(s = malloc(cap))) return NULL;
    for (p = pattern; *p;) {
        const char *with = !strncmp(p, "{n}", 3) ? num : file && !strncmp(p, "{out}", 5) ? file : NULL;
        if (with) {
            size_t w = strlen(with);
            memcpy(s + len, with, w);
            len += w;
            p += with == num ? 3 : 5;
        } else {
            s[len++] = *p++;
        }
    }
    s[len] = '\0';
    return s;
}

int nmzci_gen_dest_put(nmzci_gen_dest *d, int n, const char *prime, const char *text) {
    return nmzci_gen_dest_putn(d, n, prime, text, text ? strlen(text) : 0);
}

/* the same, the text's n_text bytes (a NUL byte among them too, round 6b) */
int nmzci_gen_dest_putn(nmzci_gen_dest *d, int n, const char *prime, const char *text, size_t n_text) {
    char *file = NULL, **files;
    int *codes, rc = 0, code = -1;
    if (!d->out && !d->run) return 0;
    files = realloc(d->files, (size_t)(d->results + 1) * sizeof *files);
    if (files) d->files = files;
    codes = realloc(d->codes, (size_t)(d->results + 1) * sizeof *codes);
    if (codes) d->codes = codes;
    if (!files || !codes) return nmzci_fail("out of memory%s", "");
    if (d->out) { /* the text as generated: the prime and what follows (--continuation: what follows) */
        size_t a = prime ? strlen(prime) : 0, b = text ? n_text : 0;
        FILE *f = NULL;
        if (!(file = fill(d->out, n, NULL))) return nmzci_fail("out of memory%s", "");
        if (nmzci_make_parents(file) || !(f = nmzci_fopen(file, "wb")) || fwrite(prime ? prime : "", 1, a, f) != a ||
            fwrite(text ? text : "", 1, b, f) != b) {
            if (f) fclose(f);
            rc = nmzci_fail("--out: cannot write %s", file);
        } else if (fclose(f)) {
            rc = nmzci_fail("--out: cannot write %s", file);
        } else {
            nmzci_printf("Wrote %s (%zu bytes)\n", file, a + b);
        }
    }
    if (!rc && d->run) { /* here, through the system's shell, whatever --out said */
        char *cmd = fill(d->run, n, file);
        if (!cmd) {
            rc = nmzci_fail("out of memory%s", "");
        } else {
            if (nmzci_verbose()) nmzci_printf("Running: %s\n", cmd);
            code = nmzci_shell_run(cmd, nmzci_json_enabled());
            if (code) {
                d->failed++;
                if (code < 0) nmzci_eprintf("error: --run for result %d: the system's shell could not run: %s\n", n, cmd);
                else nmzci_eprintf("error: --run for result %d exited with code %d: %s\n", n, code, cmd);
            }
            free(cmd);
        }
    }
    d->files[d->results] = file;
    d->codes[d->results++] = code;
    nmzci_flush(NMZC_OUT);
    return rc;
}

int nmzci_gen_dest_end(nmzci_gen_dest *d) {
    int k, bad = d->failed;
    if (d->results) {
        nmzci_json_begin_arr("outputs");
        for (k = 0; k < d->results; k++) {
            nmzci_json_begin_obj(NULL);
            nmzci_json_int("n", k + 1);
            if (d->files[k]) nmzci_json_str("file", d->files[k]);
            if (d->run) nmzci_json_int("run_exit", d->codes[k]);
            nmzci_json_end_obj();
            free(d->files[k]);
        }
        nmzci_json_end_arr();
    }
    if (d->failed) nmzci_eprintf("error: --run failed for %d of %d result(s)\n", d->failed, d->results);
    free(d->files);
    free(d->codes);
    d->files = NULL;
    d->codes = NULL;
    return bad ? 1 : 0;
}

void nmzci_gen_session_drop(nmzci_state *st) {
    nmz_gen_session_free(st->gen);
    st->gen = NULL;
}

/* the text to continue: the first argument, or --file FILE; the escapes \n and \\ of the argument are read
 * as in every text option. Returns 0, or 1 with the error printed; *owned is the file's text (free it). */
int nmzci_generate_text(int argc, char **argv, const char **text, char **owned) {
    int i, files = 0;
    *text = NULL;
    *owned = NULL;
    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--file")) {
            size_t len = 0;
            if (i + 1 >= argc) return nmzci_fail("option --file needs a value%s", "");
            if (files++ || *text) return nmzci_fail("give the text once: generate \"TEXT\" or generate --file FILE%s", "");
            if (!(*owned = nmzci_read_file(argv[++i], &len))) return nmzci_fail_file("--file", argv[i]);
            *text = *owned;
            continue;
        }
        if (a[0] == '-' && a[1] == '-') { /* an option: its value is the next argument unless it is a flag */
            static const char *const flags[] = {"--new-only", "--no-cache", "--continuation", "--escape", "--resize", NULL};
            int k, flag = 0;
            for (k = 0; flags[k]; k++) flag |= !strcmp(a, flags[k]);
            if (!flag && !strchr(a, '=')) i++;
            continue;
        }
        if (*text) {
            free(*owned);
            *owned = NULL;
            return nmzci_fail("generate takes one text to continue (quote it: generate \"%s ...\")", *text);
        }
        nmzci_unescape(argv[i]);
        *text = argv[i];
    }
    return 0;
}

uint64_t nmzci_gen_seed(void) { return 1 + nmz_random_seed() % 999999999u; }

int nmzci_gen_image_args(int argc, char **argv, const char **in, const char **out, int *resize) {
    const char *val;
    uint64_t seed;
    int i;
    *in = *out = NULL;
    *resize = 0;
    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--resize")) {
            *resize = 1;
            continue;
        }
        if (strcmp(a, "--image") && strcmp(a, "--out") && strcmp(a, "--seed"))
            return fail("'%s': an image-output model's generate takes --image FILE --out FILE.png [--resize]", a);
        if (!(val = nmzci_opt_value(argc, argv, &i))) return 1;
        if (!strcmp(a, "--image")) *in = val;
        else if (!strcmp(a, "--out")) *out = val;
        else if (!nmzci_parse_u64(val, &seed)) return fail("--seed needs a non-negative integer, got '%s'", val);
    }
    if (!*in || !*out || !**out) return fail("an image-output model's generate needs --image FILE and --out FILE.png%s", "");
    return 0;
}

int nmzci_gen_diffuse_args(int argc, char **argv, const char **text, const char **out, nmz_diffuse_opts *o, int64_t *count) {
    char *owned = NULL;
    const char *val;
    double g;
    int64_t n;
    int i;
    *out = NULL;
    *count = 1;
    *o = nmz_diffuse_defaults();
    o->seed = nmzci_gen_seed();
    for (i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--file")) return nmzci_fail("a diffusion model's generate takes its text as \"TEXT\"%s", "");
    if (nmzci_generate_text(argc, argv, text, &owned)) return 1;
    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (a[0] != '-' || a[1] != '-') continue; /* the text */
        if (strcmp(a, "--out") && strcmp(a, "--steps") && strcmp(a, "--guidance") && strcmp(a, "--seed") && strcmp(a, "--count"))
            return nmzci_fail("'%s': a diffusion model's generate takes \"TEXT\" --out FILE.png [--steps N] [--guidance G] "
                            "[--seed N] [--count N]", a);
        if (!(val = nmzci_opt_value(argc, argv, &i))) return 1;
        if (!strcmp(a, "--out")) *out = val;
        else if (!strcmp(a, "--steps")) {
            if (!nmzci_parse_int(val, 1, INT_MAX, &n)) /* (DDIM's steps: an int, at most the model's timesteps) */
                return nmzci_fail("--steps needs a positive integer, got '%s'", val);
            o->steps = (int)n;
        } else if (!strcmp(a, "--guidance")) { /* (any finite value, as the library takes: it was at most 100) */
            if (!nmzci_parse_double(val, &g) || !(g >= 0) || !isfinite(g))
                return nmzci_fail("--guidance is a number, 0 or more (1: none), got '%s'", val);
            o->guidance = g;
        } else if (!strcmp(a, "--seed") && !nmzci_parse_u64(val, &o->seed)) return nmzci_fail("--seed needs a non-negative integer, got '%s'", val);
        else if (!strcmp(a, "--count") && !nmzci_parse_int(val, 1, INT64_MAX, count)) /* (any: it was 1..1024) */
            return nmzci_fail("--count needs a whole number of images, 1 or more, got '%s'", val);
    }
    if (!*out || !**out) return nmzci_fail("a diffusion model's generate writes a PNG: generate \"TEXT\" --out FILE.png%s", "");
    if (*count > 1 && !strstr(*out, "{n}"))
        return nmzci_fail("--count above 1 writes a file per image: put {n} (the image's number, 1..N) in --out, e.g. --out %s",
                        "img-{n}.png");
    if (!*text) *text = "";
    return 0;
}

int nmzci_gen_write_images(const float *px, const unsigned char *const *png, const size_t *len, int64_t count, int64_t c,
                         int64_t h, int64_t w, const char *out, const nmz_diffuse_opts *o, const char *where) {
    int64_t k;
    nmzci_json_int("seed", (long long)o->seed);
    nmzci_json_begin_arr("files");
    for (k = 0; k < count; k++) {
        char *file = fill(out, k + 1, NULL); /* (any count: it was 1..1024) */
        FILE *f = NULL;
        int bad;
        if (!file) return nmzci_fail("out of memory%s", "");
        if (px)
            bad = nmzci_make_parents(file) ||
                  nmz_image_save(file, px + (size_t)k * (size_t)c * (size_t)h * (size_t)w, c, h, w) != NMZ_OK;
        else bad = nmzci_make_parents(file) || !(f = nmzci_fopen(file, "wb")) || fwrite(png[k], 1, len[k], f) != len[k];
        if (f && fclose(f)) bad = 1;
        if (bad) {
            nmzci_fail("--out: cannot write %s", file);
            free(file);
            return 1;
        }
        nmzci_printf("Wrote %s (%" PRId64 "x%" PRId64 "x%" PRId64 ", seed %llu, %d steps, guidance %g)%s\n", file, c, h, w,
               (unsigned long long)o->seed,
               o->steps, o->guidance, where);
        nmzci_json_str(NULL, file);
        free(file);
    }
    nmzci_json_end_arr();
    return 0;
}

/* a diffusion model's generate: "TEXT" to --out FILE.png by DDIM (--steps, --guidance, --seed, --count) */
static int generate_diffusion(nmzci_state *st, int argc, char **argv) {
    nmz_diffuse_opts o;
    const char *text, *out;
    int64_t count, c, h, w;
    int rc = 1;
    float *y = NULL;
    size_t per;
    if (nmzci_gen_diffuse_args(argc, argv, &text, &out, &o, &count)) return 1;
    nmz_net_image_output(st->net, &c, &h, &w);
    per = (size_t)c * (size_t)h * (size_t)w; /* (the model's image: its values are in memory already) */
    if (!(y = per <= SIZE_MAX / sizeof *y / (size_t)count ? malloc((size_t)count * per * sizeof *y) : NULL))
        return fail("out of memory%s", "");
    if (nmz_net_diffuse(st->net, text, count, &o, y) != NMZ_OK) lib_fail("generate");
    else rc = nmzci_gen_write_images(y, NULL, NULL, count, c, h, w, out, &o, "");
    free(y);
    return rc;
}

/* an image-output model's generate: --image FILE in, --out FILE.png the image it gives (--seed: nothing to draw) */
static int generate_image(nmzci_state *st, int argc, char **argv) {
    const char *in, *out;
    int64_t c, h, w, oc, oh, ow;
    int resize, rc = 1;
    float *x = NULL, *y = NULL;
    if (nmzci_gen_image_args(argc, argv, &in, &out, &resize)) return 1;
    nmzci_image_output_input(st->net, &c, &h, &w);
    nmz_net_image_output(st->net, &oc, &oh, &ow);
    if (!(x = malloc((size_t)c * (size_t)h * (size_t)w * sizeof *x)) ||
        !(y = malloc((size_t)oc * (size_t)oh * (size_t)ow * sizeof *y))) {
        fail("out of memory%s", "");
        goto out;
    }
    if (nmz_image_load(in, c, h, w, resize, x) != NMZ_OK) {
        lib_fail("--image");
        goto out;
    }
    if (nmz_net_predict(st->net, x, y) != NMZ_OK) {
        lib_fail("generate");
        goto out;
    }
    if (nmzci_make_parents(out) || nmz_image_save(out, y, oc, oh, ow) != NMZ_OK) {
        fail("--out: cannot write %s", out);
        goto out;
    }
    nmzci_printf("Wrote %s (%" PRId64 "x%" PRId64 "x%" PRId64 ")\n", out, oc, oh, ow);
    nmzci_json_file(out);
    rc = 0;
out:
    free(x);
    free(y);
    return rc;
}

int cmd_generate(nmzci_state *st, int argc, char **argv) {
    nmz_gen_opts g;
    const nmz_vocab *v;
    const nmz_bpe *tk;
    const char *data = NULL;
    int64_t count = 0, n, most;
    int i, new_only = 0, made = 0, continuation = 0, rc = 0;
    long long attempts = 0; /* (up to client.conf's generate_attempts, 50, a wanted item: --count is any int) */
    double d;
    uint64_t seed = nmzci_gen_seed(); /* --seed N: the same text again */
    char **seen = NULL, **stops = NULL, *prime_buf = NULL; /* (stops: any number since the library's 2.3.0) */
    size_t *seen_n = NULL;                                 /* (the items' bytes, round 6b) */
    float *image = NULL; /* --image FILE: a join model's (--resize: of another size, fitted) */
    const char *image_file = NULL;
    int resize = 0;
    const char *prime_pending = NULL; /* printed with the first generated piece */
    int n_stops = 0;
    nmzci_gen_dest dest;
    nmzci_rag rag;      /* --context COLLECTION (round 6d): the question's nearest items before it */
    const char *shown = NULL; /* the text printed before what is generated: the prime, or the question (--context) */
    memset(&dest, 0, sizeof dest);
    if (nmzci_rag_take(&argc, argv, &rag)) return 1;
    if (rag.collection && nmzci_has_top(argc, argv))
        return fail("--context COLLECTION is for a drawn text, not --top (you pick each unit there)%s", "");
    if (nmzci_has_top(argc, argv)) return nmzci_generate_top(st, argc, argv); /* (round 6b) unit by unit, chosen */
    if (!need_net(st)) return 1;
    if (rag.collection && (nmz_net_diffusion(st->net, NULL) || nmz_net_image_output(st->net, NULL, NULL, NULL)))
        return fail("--context COLLECTION is for a text model's text: this model makes images%s", "");
    if (nmz_net_diffusion(st->net, NULL)) return generate_diffusion(st, argc, argv);
    if (nmz_net_image_output(st->net, NULL, NULL, NULL)) return generate_image(st, argc, argv);
    v = nmz_net_vocab(st->net);
    tk = nmz_net_tokenizer(st->net);
    if ((!v && !tk) || !nmz_net_is_sequence(st->net))
        return fail("generate needs a text model (see `new --preset names-lstm`)%s", NULL);
    if (nmz_net_generate_check(st->net) != NMZ_OK) return fail("%s", nmz_last_error());
    g = nmz_net_gen_opts(st->net); /* the model's length, temperature and end */
    if (nmzci_generate_text(argc, argv, &g.prime, &prime_buf)) return 1;
    for (i = 1; i < argc; i++) {
        const char *a = argv[i], *val;
        if (a[0] != '-' || a[1] != '-') continue; /* the text (nmzci_generate_text) */
        if (!strcmp(a, "--file")) {
            i++;
            continue;
        }
        if (!strcmp(a, "--new-only")) {
            new_only = 1;
            continue;
        }
        if (!strcmp(a, "--no-cache")) {
            g.no_cache = 1;
            continue;
        }
        if (!strcmp(a, "--resize")) {
            resize = 1;
            continue;
        }
        if (!strcmp(a, "--continuation")) { /* the generated text only, not the prime */
            continuation = 1;
            continue;
        }
        if (!strcmp(a, "--escape")) { /* one line: newlines as \n */
            nmzci_text_escape(1);
            continue;
        }
        if (!(val = nmzci_opt_value(argc, argv, &i))) {
            rc = 1;
            goto out;
        }
        if (nmzci_gen_dest_option(&dest, a, val)) { /* --out FILE, --run CMD: each result's */
        } else if (!strcmp(a, "--end")) { /* this run's end text instead of the model's */
            g.stop = *val ? val : NULL;
        } else if (!strcmp(a, "--top-p")) {
            if (!nmzci_parse_double(val, &d) || d < 0 || d > 1) {
                rc = fail("--top-p must be in 0..1 (0 or 1: off), got '%s'", val);
                goto out;
            }
            g.top_p = (float)d;
        } else if (!strcmp(a, "--repetition-penalty")) {
            if (!nmzci_parse_double(val, &d) || !(d >= 1) || d > FLT_MAX) { /* (a float's, as the library: it was 1..100) */
                rc = fail("--repetition-penalty must be 1 or more (1: off), got '%s'", val);
                goto out;
            }
            g.repetition_penalty = (float)d;
        }
        else if (!strcmp(a, "--length")) {
            if (!nmzci_parse_int(val, 1, INT64_MAX, &n)) {
                rc = fail("--length needs a positive integer, got '%s'", val);
                goto out;
            }
            g.length = n;
        } else if (!strcmp(a, "--temperature")) {
            if (!nmzci_parse_double(val, &d) || d <= 0) {
                rc = fail("--temperature must be > 0, got '%s'", val);
                goto out;
            }
            g.temperature = (float)d;
        } else if (!strcmp(a, "--top-k")) {
            if (!nmzci_parse_int(val, 0, INT_MAX, &n)) {
                rc = fail("--top-k needs an integer >= 0, got '%s'", val);
                goto out;
            }
            g.top_k = (int)n;
        } else if (!strcmp(a, "--seed")) {
            if (!nmzci_parse_u64(val, &seed)) {
                rc = fail("--seed needs a non-negative integer, got '%s'", val);
                goto out;
            }
        } else if (!strcmp(a, "--count")) {
            if (!nmzci_parse_int(val, 1, INT_MAX, &count)) { /* (the library's nmz_net_generate_batch takes an int) */
                rc = fail("--count needs a positive integer, got '%s'", val);
                goto out;
            }
        } else if (!strcmp(a, "--data")) {
            data = val;
        } else if (!strcmp(a, "--image")) { /* the text written about it */
            image_file = val;
        } else if (!strcmp(a, "--stop")) { /* repeatable: the output ends before the first of them (\\n escapes) */
            char **grown = realloc(stops, ((size_t)n_stops + 1) * sizeof *grown); /* (n_stops < argc) */
            if (!grown) {
                rc = fail("out of memory%s", "");
                goto out;
            }
            stops = grown;
            if (!(stops[n_stops] = stop_text(val))) {
                rc = fail("out of memory%s", "");
                goto out;
            }
            n_stops++;
        } else if (!strcmp(a, "--context") || !strcmp(a, "--window")) { /* (--window: its synonym, round 6d) */
            if (!nmzci_parse_int(val, 1, INT64_MAX, &n)) {
                rc = fail(!strcmp(a, "--window") ? "--window needs a positive integer, got '%s'"
                                                 : "--context needs a positive integer, got '%s'", val);
                goto out;
            }
            g.context = n;
        } else {
            rc = fail("unknown option '%s' for generate (see `help generate`)", a);
            goto out;
        }
    }
    if (image_file || resize) {
        int64_t c, h, w;
        if (!image_file) {
            rc = fail("--resize is for the image of --image FILE%s", "");
            goto out;
        }
        if (!nmz_net_image_input(st->net, &c, &h, &w, NULL)) {
            rc = fail("--image: this model reads no image (new join( image ... + text ... ) makes one)%s", "");
            goto out;
        }
        if (!(image = malloc((size_t)c * (size_t)h * (size_t)w * sizeof *image))) {
            rc = fail("out of memory%s", "");
            goto out;
        }
        if (nmz_image_load(image_file, c, h, w, resize, image) != NMZ_OK) {
            rc = lib_fail("--image");
            goto out;
        }
        g.image = image;
    }
    g.stops = (const char *const *)stops;
    g.n_stops = n_stops;
    if (nmzci_gen_dest_check(&dest, count)) {
        rc = 1;
        goto out;
    }
    if (g.length <= 0 && !rag.prompt_only) { /* no default length */
        rc = fail("no output length: set length N, or generate ... --length N%s", "");
        goto out;
    }
    if (g.prime && !*g.prime) g.prime = NULL;
    /* which items count as "known": --data FILE, else the items stored with
     * the model, else the file it was trained on */
    if (!data && nmz_net_knows_item(st->net, "") < 0 && nmz_net_data_path(st->net) &&
        nmzci_file_exists(nmz_net_data_path(st->net)))
        data = nmz_net_data_path(st->net);
    if (new_only && tk) {
        rc = fail("--new-only is for character models that list items (names)%s", NULL);
        goto out;
    }
    if (new_only && !data && nmz_net_knows_item(st->net, "") < 0) {
        rc = fail("--new-only: this model does not record its training items (written by an older NeuroMZ, or "
                  "not trained on a file); give --data FILE%s", NULL);
        goto out;
    }
    shown = g.prime;
    if (rag.collection) { /* the question's nearest items, in the model's layout, before it (`help rag`) */
        if (v && v->items) {
            rc = fail("--context COLLECTION is for a running text: this model writes items (names)%s", "");
            goto out;
        }
        if (!g.prime) {
            rc = nmzci_fail_hint("--context COLLECTION needs a question%s", "", "generate \"QUESTION\" --context NAME");
            goto out;
        }
        if (nmzci_rag_build(st, &rag, st->net, g.prime, strlen(g.prime), g.length > 0 ? g.length : 0, 0, 1)) {
            rc = 1;
            goto out;
        }
        if (rag.prompt_only) {
            rc = nmzci_rag_prompt_only(&rag);
            goto out;
        }
        g.prime = rag.prompt;
        nmzci_rag_json(&rag);
        nmzci_json_strn("prompt", rag.prompt, rag.n_prompt); /* what the model read */
    }
    if (nmz_gen_window(st->net, &g)) nmzci_gen_window_note(nmz_gen_window(st->net, &g)); /* said before the text */
    g.on_step = gen_stop;
    if (nmzci_verbose() && !nmzci_json_enabled()) nmzci_printf("(seed %llu)\n", (unsigned long long)seed); /* --seed N repeats it */
    nmzci_json_int("seed", (long long)seed);
    nmzci_catch_ctrl_c(1); /* Ctrl-C stops the generation, not the program */
    if ((!v || !v->items) && count <= 1) { /* one running text: streamed as it comes, the model's cache kept */
        char *out = NULL;
        size_t n_body = 0; /* (its bytes: a NUL byte among them is no end, round 6b) */
        nmz_status s;
        g.seed = seed;
        if (!nmzci_json_enabled() && !dest.out) { /* streamed to the screen (--out: to the file, at the end) */
            g.on_text = print_piece;
            g.user = &prime_pending;
            prime_pending = continuation ? NULL : shown;
        }
        if (!st->gen && nmz_gen_session_new(st->net, &st->gen) != NMZ_OK) {
            rc = lib_fail("generate");
            goto out;
        }
        s = nmz_gen_session_generate_n(st->gen, &g, &out, NULL, &n_body);
        if (s != NMZ_OK) {
            if (!nmzci_json_enabled() && !prime_pending) nmzci_printf("\n"); /* after a text already printed */
            rc = lib_fail("generate");
            goto out;
        }
        { /* the step's text (also when it was written as it came: a program reads the step) */
            size_t pl = continuation || !shown ? 0 : strlen(shown);
            char *text = malloc(pl + n_body + 1);
            if (text) {
                memcpy(text, shown ? shown : "", pl);
                memcpy(text + pl, out, n_body);
                text[pl + n_body] = '\0';
            }
            /* the prime and what follows (--continuation: what follows) */
            if (text) nmzci_json_strn("text", text, pl + n_body);
            else nmzci_json_strn("text", out, n_body);
            free(text);
        }
        if (!nmzci_json_enabled() && !dest.out) {
            if (prime_pending) nmzci_put_text(prime_pending, strlen(prime_pending)); /* nothing was generated */
            nmzci_printf("\n");
        }
        rc = nmzci_gen_dest_putn(&dest, 1, continuation ? NULL : shown, out, n_body);
        nmzci_json_int("cached_tokens", nmz_gen_session_reused(st->gen));
        nmzci_timing("generate: %" PRId64 " positions of the prime from the session's cache", nmz_gen_session_reused(st->gen));
        free(out);
        goto out;
    }
    if (!v || !v->items) { /* running texts: one passage per seed, all generated at once */
        char **outs;
        size_t *nb; /* each text's bytes (a NUL byte among them is no end, round 6b) */
        g.seed = seed;
        outs = calloc((size_t)count, sizeof *outs);
        nb = calloc((size_t)count, sizeof *nb);
        if (!outs || !nb) {
            free(outs);
            free(nb);
            rc = fail("out of memory%s", NULL);
            goto out;
        }
        if (nmz_net_generate_batch_n(st->net, &g, (int)count, outs, NULL, nb) != NMZ_OK) {
            free(outs);
            free(nb);
            rc = lib_fail("generate");
            goto out;
        }
        nmzci_json_begin_arr("texts");
        for (i = 0; i < count; i++) {
            if (!dest.out) { /* on the screen (--out: in its files) */
                nmzci_printf("--- seed %llu\n", (unsigned long long)(seed + (uint64_t)i));
                if (!continuation && shown) nmzci_put_text(shown, strlen(shown));
                nmzci_put_text(outs[i], nb[i]);
                nmzci_printf("\n");
            }
            if (!rc) rc = nmzci_gen_dest_putn(&dest, i + 1, continuation ? NULL : shown, outs[i], nb[i]);
            nmzci_json_begin_obj(NULL);
            nmzci_json_int("seed", (long long)(seed + (uint64_t)i));
            nmzci_json_strn("text", outs[i], nb[i]);
            nmzci_json_end_obj();
            free(outs[i]);
        }
        nmzci_json_end_arr();
        free(outs);
        free(nb);
        goto out;
    }
    /* items (names): stop at the end-of-item token, keep distinct ones. Rows
     * are generated in batches (one forward pass per step for the batch) and
     * judged in seed order, so the result is the same as one item at a time
     * with seeds seed, seed+1, ... */
    if (!count) count = 10;
    g.stop_at_end = 1;
    seen = calloc((size_t)count, sizeof *seen);
    seen_n = calloc((size_t)count, sizeof *seen_n);
    if (!seen || !seen_n) {
        free(seen);
        free(seen_n);
        rc = fail("out of memory%s", NULL);
        goto out;
    }
    most = count > INT64_MAX / CX->generate_attempts ? INT64_MAX : count * CX->generate_attempts; /* (it was 50, fixed) */
    while (made < count && attempts < most && !nmzci_stopped()) {
        int need = (int)count - made, rows = need, k, r; /* repeated rounds replace duplicates */
        char **outs;
        size_t *nb; /* each item's bytes (round 6b) */
        if (rows > 1024) rows = 1024; /* (a pass of the library at a time: 1024 rows, as many passes as it takes) */
        if (rows > most - attempts) rows = (int)(most - attempts);
        outs = calloc((size_t)rows, sizeof *outs);
        nb = calloc((size_t)rows, sizeof *nb);
        g.seed = seed + (uint64_t)attempts;
        if (!outs || !nb || nmz_net_generate_batch_n(st->net, &g, rows, outs, NULL, nb) != NMZ_OK) {
            for (k = 0; k < made; k++) free(seen[k]);
            free(seen);
            free(seen_n);
            rc = outs && nb ? lib_fail("generate") : fail("out of memory%s", NULL);
            free(outs);
            free(nb);
            goto out;
        }
        if (nmzci_stopped()) { /* stopped: this round's items are cut short */
            for (r = 0; r < rows; r++) free(outs[r]);
            free(outs);
            free(nb);
            break;
        }
        for (r = 0; r < rows; r++) {
            char *out = outs[r];
            size_t len;
            int dup = 0, known;
            outs[r] = NULL;
            if (made >= count) { /* enough: the rest of the batch is not used */
                free(out);
                continue;
            }
            attempts++;
            len = nb[r];
            if (len && out[len - 1] == '\n') out[--len] = '\0';
            for (k = 0; k < made && !dup; k++) dup = seen_n[k] == len && !memcmp(seen[k], out, len);
            known = !len ? 0 : item_known(st->net, data, g.prime, out, len);
            if (!len || dup || (new_only && known)) {
                free(out);
                continue;
            }
            seen_n[made] = len;
            seen[made++] = out;
            if (!dest.out) {
                nmzci_printf("  %2d. %s", made, g.prime ? g.prime : "");
                nmzci_put_text(out, len);
                nmzci_printf("%s\n", known ? "   (in the training data)" : "");
            }
            if (nmzci_gen_dest_putn(&dest, made, continuation ? NULL : g.prime, out, len)) {
                rc = 1;
                count = made; /* no more: the file could not be written */
            }
            if (made == 1) nmzci_json_begin_arr("items");
            nmzci_json_begin_obj(NULL);
            nmzci_json_strn("text", out, len);
            nmzci_json_bool("known", known);
            nmzci_json_end_obj();
        }
        free(outs);
        free(nb);
    }
    if (made > 0) nmzci_json_end_arr();
    if (made < count && !nmzci_stopped()) nmzci_printf("(only %d distinct item(s) after %lld attempts)\n", made, attempts);
    for (i = 0; i < made; i++) free(seen[i]);
    free(seen);
    free(seen_n);
out:
    if (nmzci_stopped()) nmzci_gen_stopped();
    nmzci_catch_ctrl_c(0);
    if (nmzci_gen_dest_end(&dest)) rc = 1;
    for (i = 0; i < n_stops; i++) free(stops[i]);
    free(stops);
    free(prime_buf);
    free(image);
    nmzci_rag_free(&rag);
    return rc;
}
