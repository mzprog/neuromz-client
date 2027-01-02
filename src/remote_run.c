/* remote_run.c — `test`, `predict` and `generate` on a server (remote.c). */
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

/* ------------------------------------------------ test, predict, generate */

int nmzci_r_test(nmzci_state *st, int argc, char **argv) {
    const char *spec = NULL, *out_path = NULL;
    int64_t limit = 0, batch = 0, cmax = 0; /* cmax: --confusion-max (0: the server's own, 100) */
    int i, header = -1, kind, img_out;
    const char *ds = NULL;
    req r;
    reply info, rp;
    nmzci_data_opts d;
    nmzci_data_defaults(&d);
    if (!nmzci_need_model(st) || nmzci_model_info(st, &info)) return 1;
    kind = nmzci_data_kind(&info);
    d.diffusion = nmzci_is_diffusion(&info);
    img_out = nmzci_image_output(&info) && !d.diffusion; /* (a denoiser: its noise given) */
    nmzci_reply_free(&info);
    for (i = 1; i < argc; i++) {
        int dr = nmzci_is_option(argv[i]) ? nmzci_data_option(argc, argv, &i, &d) : 0;
        if (dr < 0) return 1;
        if (dr) continue;
        if (!strcmp(argv[i], "--limit") && i + 1 < argc) limit = atoll(argv[++i]); /* (64-bit: a long is 32 on Windows) */
        else if (!strcmp(argv[i], "--seed")) { /* --noise's draws */
            const char *v = nmzci_opt_value(argc, argv, &i);
            if (!v || !nmzci_parse_u64(v, &d.noise_seed)) return v ? nmzci_fail("--seed needs a whole number >= 0, got '%s'", v) : 1;
        }
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_path = argv[++i];
        else if (!strcmp(argv[i], "--batch")) {
            const char *v = nmzci_opt_value(argc, argv, &i);
            if (!v || !nmzci_parse_int(v, 1, INT64_MAX, &batch)) /* (any; a server before no-fixed-limits: below) */
                return v ? nmzci_fail("--batch needs a positive number of rows (sequences) a pass, got '%s'", v) : 1;
        } else if (!strcmp(argv[i], "--confusion-max")) { /* (round 6a) the most outputs a confusion matrix is made for */
            const char *v = nmzci_opt_value(argc, argv, &i);
            if (!v || !nmzci_parse_int(v, 2, INT64_MAX, &cmax))
                return v ? nmzci_fail("--confusion-max takes a number of outputs, 2 or more, got '%s'", v) : 1;
        } else if (!strcmp(argv[i], "--header") || !strcmp(argv[i], "--no-header")) header = !strcmp(argv[i], "--header");
        else if (nmzci_is_option(argv[i])) return nmzci_fail("unknown option '%s' for test", argv[i]);
        else spec = argv[i];
    }
    d.header = header;
    if (!spec) return nmzci_fail("usage: test DATA [--limit N] [--batch N] [--out FILE.csv]%s", NULL);
    if (d.diffusion && out_path)
        return nmzci_fail("--out: test of a diffusion model gives its mse; generate \"TEXT\" --out FILE.png writes an image%s", "");
    if (img_out && out_path)
        return nmzci_fail("--out: test of an image-output model gives its metrics; generate --image writes an image%s", "");
    if (img_out && !(d.noise > 0))
        return nmzci_fail("test of an image-output model needs --noise N, the noise it removes (sigma on 0..255)%s", "");
    if (d.noise > 0 && d.diffusion) return nmzci_fail("--noise: a diffusion model draws its own noise (--seed N picks it)%s", "");
    if (d.noise > 0 && !img_out) return nmzci_fail("--noise is for an image-output model (C:out)%s", "");
    if (batch > 0 && ((nmzci_remote_client(st) && nmzci_fetch_caps(st)) || nmzci_need_cap(st, "test-batch", "test --batch"))) return 1;
    if (cmax > 0 && nmzci_need_cap(st, "count-options", "test --confusion-max")) return 1;
    if (batch > 1000000) { /* (a server before no-fixed-limits: 1 to 1000000 rows a pass) */
        char *what = nmzci_aprintf("--batch %" PRId64, batch);
        int bad = nmzci_old_limit(st, what ? what : "--batch", batch, 1000000, "a test pass of at most 1000000 rows");
        free(what);
        if (bad) return 1;
    }
    if (nmzci_selection_caps(st, &d) || nmzci_remote_data(st, spec, 1, kind, &ds)) return 1;
    if (out_path || st->remote.detach) { /* the rows as a predict job (with the targets), then the aggregate from its result */
        follow s;
        nmzp_val *res = NULL;
        double loss = NAN, acc = NAN;
        long long rows = 0;
        int rc = nmzci_predict_job(st, ds, &d, 1, limit, out_path ? out_path : "-", &s);
        if (rc || s.detached) {
            nmzci_follow_free(&s);
            return rc;
        }
        if (s.result.len) res = nmzp_decode(s.result.data, s.result.len, NULL, 0);
        nmzp_get_int(res, "rows", &rows);
        nmzp_get_num(res, "loss", &loss);
        nmzp_get_num(res, "accuracy", &acc);
        nmzci_printf("Tested on %s: %lld sample%s%s\n  loss %.6g   ", spec, rows, CLI_S(rows), nmzci_remote_on(st, "a predict job"), loss);
        nmzci_print_acc(acc);
        nmzci_printf("\n");
        if (out_path && strcmp(out_path, "-")) nmzci_wrote_file("test", out_path); /* the rows: one line */
        nmzci_json_int("samples", rows);
        nmzci_json_num("loss", loss);
        nmzci_json_num("accuracy", acc);
        nmzp_val_free(res);
        nmzci_follow_free(&s);
        return 0;
    }
    begin(&r, "models.test");
    nmzci_put_selection(st, &r, &d);
    nmzci_keep_alive_arg(st, &r.w);
    nmzp_mw_kstr(&r.w, "name", NMZCI_S(st->remote.model));
    nmzp_mw_kstr(&r.w, "dataset", ds);
    nmzci_req_size(st, &r, "--limit", limit);
    if (limit > 0) nmzp_mw_kint(&r.w, "limit", limit);
    if (batch > 0) nmzp_mw_kint(&r.w, "batch", batch);
    if (cmax > 0) {
        nmzci_req_size(st, &r, "--confusion-max", cmax);
        nmzp_mw_kint(&r.w, "confusion_max", cmax);
    }
    if (header >= 0) nmzp_mw_kbool(&r.w, "header", header);
    nmzci_device_arg(st, &r.w);
    if (nmzci_remote_call(st, &r, &rp) != 0) {
        int rc = nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp);
        return rc;
    }
    {
        long long n = 0;
        double loss = NAN, acc = NAN, ppl = NAN;
        const nmzp_val *cm = nmzp_get(rp.v, "confusion"), *cls = nmzp_get(rp.v, "classes");
        const char *dev = nmzp_get_str(rp.v, "device");
        nmzp_get_int(rp.v, "samples", &n);
        nmzp_get_num(rp.v, "loss", &loss);
        nmzp_get_num(rp.v, "accuracy", &acc);
        if (d.diffusion) { /* the mse of the predicted noise */
            nmzci_printf("Tested on %s: %lld image%s%s\n  mse %.6g (the predicted noise, seed %llu)\n", spec, n, CLI_S(n),
                   nmzci_remote_on(st, dev ? dev : NULL), loss, (unsigned long long)d.noise_seed);
            nmzci_json_int("samples", n);
            nmzci_json_num("loss", loss);
            nmzci_reply_free(&rp);
            return 0;
        }
        if (img_out) { /* L1 and PSNR, the noisy inputs' PSNR */
            double psnr = NAN, in_psnr = NAN;
            nmzp_get_num(rp.v, "psnr", &psnr);
            nmzp_get_num(rp.v, "input_psnr", &in_psnr);
            nmzci_printf("Tested on %s: %lld image%s, noise %g%s\n  L1 %.6g   PSNR %.2f dB (the noisy input: %.2f dB)\n", spec, n,
                   CLI_S(n), d.noise, nmzci_remote_on(st, dev ? dev : NULL), loss, psnr, in_psnr);
            nmzci_json_int("samples", n);
            nmzci_json_num("loss", loss);
            nmzci_json_num("psnr", psnr);
            nmzci_json_num("input_psnr", in_psnr);
            nmzci_reply_free(&rp);
            return 0;
        }
        {
            char *dv = nmzci_aprintf("device %s", dev ? dev : "?"); /* (whole: it was dv[80]) */
            nmzci_printf("Tested on %s: %lld sample%s%s\n  loss %.6g   ", spec, n, CLI_S(n), nmzci_remote_on(st, dv ? dv : "device ?"),
                         loss);
            free(dv);
        }
        nmzci_json_int("samples", n);
        nmzci_json_num("loss", loss);
        nmzci_json_num("accuracy", acc);
        if (nmzp_get_num(rp.v, "perplexity", &ppl)) {
            nmzci_printf("perplexity %.3f (per character)   ", ppl);
            nmzci_json_num("perplexity", ppl);
        }
        nmzci_print_acc(acc);
        nmzci_printf("\n");
        { /* several bce outputs: each one's accuracy */
            const nmzp_val *oa = nmzp_get(rp.v, "output_accuracy");
            double *a = oa && oa->type == NMZP_ARRAY && oa->n && oa->n <= SIZE_MAX / sizeof *a ? malloc(oa->n * sizeof *a) : NULL;
            size_t q;
            for (q = 0; a && q < oa->n; q++) /* (every output: 64 before) */
                if (!nmzp_num(oa->items[q], &a[q])) a[q] = NAN;
            if (a) nmzci_print_output_accuracy(spec, "output_accuracy", a, (int64_t)q);
            free(a);
        }
        if (cm && cm->type == NMZP_ARRAY && cm->n > 1 && isfinite(acc)) { /* an older server sends one for regression too */
            size_t ri, c, k = cm->n;
            int named = cls && cls->type == NMZP_ARRAY && cls->n == k;
            nmzci_printf("  confusion matrix (rows = true class, columns = predicted)\n  %14s", "");
            for (c = 0; c < k; c++) nmzci_printf(" %*.10s", k > 8 ? 6 : 10, named ? nmzp_str(cls->items[c]) : "");
            nmzci_printf("\n");
            for (ri = 0; ri < k; ri++) {
                char lbl[32];
                snprintf(lbl, sizeof lbl, "%zu", ri + 1);
                nmzci_printf("  %14.14s", named ? nmzp_str(cls->items[ri]) : lbl);
                for (c = 0; c < k; c++) {
                    long long v = 0;
                    nmzp_int(nmzp_at(nmzp_at(cm, ri), c), &v);
                    nmzci_printf(" %*lld", k > 8 ? 6 : 10, v);
                }
                nmzci_printf("\n");
            }
            nmzci_json_begin_arr("confusion"); /* as a test here gives it */
            for (ri = 0; ri < k; ri++) {
                nmzci_json_begin_arr(NULL);
                for (c = 0; c < k; c++) {
                    long long v = 0;
                    nmzp_int(nmzp_at(nmzp_at(cm, ri), c), &v);
                    nmzci_json_int(NULL, v);
                }
                nmzci_json_end_arr();
            }
            nmzci_json_end_arr();
            if (named) {
                nmzci_json_begin_arr("classes");
                for (c = 0; c < k; c++) nmzci_json_str(NULL, nmzp_str(cls->items[c]));
                nmzci_json_end_arr();
            }
        }
    }
    nmzci_reply_free(&rp);
    return 0;
}

/* predict --rows FILE|-: the rows in requests that fit the server's
 * max_frame, and their answers in its max_frame_out (PROTOCOL §12.5); a row
 * larger than a frame, or its answer, alone, as a stream (§8.3) */
static int r_predict_rows(nmzci_state *st, const char *path, int ce) {
    nmzp_client *c = nmzci_remote_client(st);
    reply info;
    float *x = NULL, *y = NULL;
    long long n_in = 0, n_out = 0;
    int64_t n = 0, at, per;
    int rc = 1, requests = 0, k;
    const char **cls = NULL;
    int n_cls = 0;
    if (nmzci_model_info(st, &info)) return 1;
    { /* the input size: the product of input_shape */
        const nmzp_val *sh = nmzp_get(info.v, "input_shape");
        size_t q;
        long long d;
        n_in = sh && sh->type == NMZP_ARRAY && sh->n ? 1 : 0;
        for (q = 0; sh && q < sh->n; q++) n_in *= nmzp_int(sh->items[q], &d) ? d : 0;
    }
    nmzp_get_int(info.v, "outputs", &n_out);
    nmzci_reply_free(&info);
    if (n_in < 1 || n_out < 1) return nmzci_fail("the server did not say the model's input and output sizes%s", NULL);
    if (nmzci_read_rows(path, n_in, &x, &n)) return 1;
    if (!c || (!c->connected && nmzci_fetch_caps(st))) goto out;
    { /* a request: 4 bytes a value and some room for the map; an answer likewise */
        long long room_in = (long long)c->max_frame - 4096, room_out = (long long)c->max_frame_out - 4096 - 16LL * n_out;
        long long by_in = room_in / (4 * n_in), by_out = room_out / (4 * n_out + 12);
        long long p = by_in < by_out ? by_in : by_out;
        if (p > 100000 && !nmzp_client_has(c, "no-fixed-limits")) p = 100000; /* (a server before it: its limit per
                                                                                * request; a newer one has none) */
        if (p < 1 && c->max_message > 0) p = 1; /* a row larger than a frame: one a request, as a stream */
        if (p < 1) {
            nmzci_fail("one row of the model's inputs or outputs does not fit a frame, and the server takes no larger "
                     "request (large-messages): use predict --data FILE (a job)%s", NULL);
            goto out;
        }
        per = p;
    }
    nmzci_json_begin_arr("rows");
    for (at = 0; at < n; at += per) {
        req r;
        reply rp;
        int64_t b = n - at < per ? n - at : per, i;
        size_t on = 0;
        const unsigned char *ob;
        begin(&r, "models.predict");
        nmzci_keep_alive_arg(st, &r.w);
        nmzp_mw_kstr(&r.w, "name", NMZCI_S(st->remote.model));
        nmzp_mw_key(&r.w, "inputs");
        nmzp_mw_f32(&r.w, x + (size_t)at * (size_t)n_in, (size_t)b * (size_t)n_in);
        nmzci_device_arg(st, &r.w);
        if (nmzci_remote_call(st, &r, &rp) != 0) {
            rc = nmzci_server_error(st, &rp);
            nmzci_reply_free(&rp);
            nmzci_json_end_arr();
            goto out;
        }
        requests++;
        ob = nmzp_bin(nmzp_get(rp.v, "outputs"), &on);
        if (!cls) {
            const nmzp_val *cv = nmzp_get(rp.v, "classes");
            if (cv && cv->type == NMZP_ARRAY && (long long)cv->n == n_out && cv->n <= (size_t)INT_MAX && /* (classes: ints) */
                (cls = calloc(cv->n, sizeof *cls)) != NULL) {
                n_cls = (int)cv->n;
                for (k = 0; k < n_cls; k++) cls[k] = nmzci_strdup(nmzp_str(cv->items[k]) ? nmzp_str(cv->items[k]) : "?");
            }
        }
        if (!ob || on < (size_t)b * (size_t)n_out * 4 || !(y = realloc(y, (size_t)b * (size_t)n_out * sizeof *y))) {
            nmzci_reply_free(&rp);
            nmzci_json_end_arr();
            nmzci_fail("the server's answer has fewer outputs than rows%s", NULL);
            goto out;
        }
        nmzp_f32_read(ob, (size_t)b * (size_t)n_out, y);
        for (i = 0; i < b; i++) {
            nmzci_print_outputs(y + (size_t)i * (size_t)n_out, n_out, n_cls, cls, ce);
            if (n_out > 1 && ce) nmzci_printf("\n");
            nmzci_json_floats(NULL, y + (size_t)i * (size_t)n_out, n_out);
        }
        nmzci_reply_free(&rp);
    }
    nmzci_json_end_arr();
    nmzci_timing("predict --rows: %" PRId64 " rows in %d request(s) of at most %" PRId64, n, requests, per);
    if (nmzci_verbose() && !st->remote.shown_where)
        nmzci_printf("(computed on %s: %" PRId64 " rows in %d request(s))\n", nmzci_remote_where(st), n, requests);
    st->remote.shown_where = 1;
    rc = 0;
out:
    if (cls)
        for (k = 0; k < n_cls; k++) free((char *)cls[k]);
    free(cls);
    free(x);
    free(y);
    return rc;
}

int nmzci_r_predict(nmzci_state *st, int argc, char **argv) {
    req r;
    reply info, rp;
    const char *data = NULL;
    int64_t sample = 0;
    int i, seq, ce;
    if (!nmzci_need_model(st) || nmzci_model_info(st, &info)) return 1;
    seq = nmzci_is_sequence(&info);
    ce = nmzci_cross_entropy(&info);
    nmzci_reply_free(&info);
    if (seq) return nmzci_r_predict_text(st, argc, argv); /* (round 6a) a text model's most likely next units */
    if (argc == 3 && !strcmp(argv[1], "--rows")) return r_predict_rows(st, argv[2], ce);
    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--sample") && i + 1 < argc) sample = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--data") && i + 1 < argc) data = argv[++i];
    }
    if (sample <= 0) {
        int batch = 0;
        for (i = 1; i < argc; i++) batch |= !strcmp(argv[i], "--data") || !strcmp(argv[i], "--out");
        if (batch) { /* every row of a file: a predict job, the rows downloaded */
            const char *out_path = NULL;
            int64_t limit = 0;
            const char *ds;
            follow s;
            double t0 = nmzci_now();
            nmzci_data_opts d;
            int rc;
            nmzci_data_defaults(&d);
            for (i = 1; i < argc; i++) {
                int dr = nmzci_is_option(argv[i]) ? nmzci_data_option(argc, argv, &i, &d) : 0;
                if (dr < 0) return 1;
                if (dr) continue;
                if (!strcmp(argv[i], "--data") && i + 1 < argc) i++;
                else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_path = argv[++i];
                else if (!strcmp(argv[i], "--limit") && i + 1 < argc) limit = atoll(argv[++i]);
                else if (!strcmp(argv[i], "--header") || !strcmp(argv[i], "--no-header")) d.header = !strcmp(argv[i], "--header");
                else return nmzci_fail("unknown argument '%s' for predict --data", argv[i]);
            }
            if (!data) return nmzci_fail("usage: predict --data FILE [--out FILE.csv] [--limit N]%s", NULL);
            if (nmzci_selection_caps(st, &d) || nmzci_remote_data(st, data, 1, 0, &ds)) return 1;
            rc = nmzci_predict_job(st, ds, &d, 0, limit, out_path ? out_path : "-", &s);
            if (!rc && !s.detached) {
                nmzp_val *res = s.result.len ? nmzp_decode(s.result.data, s.result.len, NULL, 0) : NULL;
                long long rows = 0;
                double dt = nmzci_now() - t0;
                nmzp_get_int(res, "rows", &rows);
                if (out_path && nmzci_verbose()) {
                    nmzci_printf("Predicted %lld row%s of %s into %s (%s, %.0f rows/s)%s\n", rows, CLI_S(rows), data, out_path, CLI_DUR(dt),
                           dt > 0 ? (double)rows / dt : 0.0, nmzci_remote_on(st, NULL));
                    nmzci_json_file(out_path);
                } else if (out_path) {
                    nmzci_wrote_file("predict", out_path); /* one line */
                }
                nmzci_json_int("rows", rows);
                nmzp_val_free(res);
            }
            nmzci_follow_free(&s);
            return rc;
        }
    }
    begin(&r, "models.predict");
    nmzci_keep_alive_arg(st, &r.w);
    nmzp_mw_kstr(&r.w, "name", NMZCI_S(st->remote.model));
    if (sample > 0) {
        const char *ds;
        if (nmzci_remote_data(st, data ? data : "mnist:test", 1, 0, &ds)) {
            nmzp_buf_free(&r.b);
            return 1;
        }
        nmzp_mw_kstr(&r.w, "dataset", ds);
        nmzci_req_size(st, &r, "--sample", sample - 1);
        nmzp_mw_kint(&r.w, "sample", sample - 1); /* the program counts from 1, the protocol from 0 */
    } else {
        nmzp_mw_key(&r.w, "inputs");
        nmzp_mw_arr(&r.w);
        for (i = 1; i < argc; i++) {
            double d;
            if (!nmzci_parse_double(argv[i], &d)) {
                nmzp_buf_free(&r.b);
                return nmzci_fail("predict X1 ... Xn: '%s' is not a number (or --sample N [--data SPEC])", argv[i]);
            }
            nmzp_mw_float(&r.w, d);
        }
        nmzp_mw_end_arr(&r.w);
    }
    nmzci_device_arg(st, &r.w);
    if (nmzci_remote_call(st, &r, &rp) != 0) {
        int rc = nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp);
        return rc;
    }
    { /* outputs and targets: float32 (PROTOCOL §4.4) */
        size_t on = 0, tn = 0, k, n, best = 0;
        const unsigned char *ob = nmzp_bin(nmzp_get(rp.v, "outputs"), &on), *tb = nmzp_bin(nmzp_get(rp.v, "targets"), &tn);
        const nmzp_val *cls = nmzp_get(rp.v, "classes");
        long long width = 0;
        float *y = NULL, *t = NULL;
        int named;
        nmzp_int(nmzp_at(nmzp_get(rp.v, "shape"), 1), &width);
        n = width > 0 && ob && on >= (size_t)width * 4 ? (size_t)width : 0; /* the first sample */
        if (n && (y = malloc(n * sizeof *y)) != NULL) nmzp_f32_read(ob, n, y);
        if (n && tb && tn >= n * 4 && (t = malloc(n * sizeof *t)) != NULL) nmzp_f32_read(tb, n, t);
        if (!y) n = 0;
        named = cls && cls->type == NMZP_ARRAY && cls->n == n;
        nmzci_printf("output:");
        for (k = 0; k < n; k++) {
            if (y[k] > y[best]) best = k;
            if (named) nmzci_printf("  %s %.4f", nmzp_str(cls->items[k]), y[k]);
            else nmzci_printf("  %s", nmzci_fmt_output(y[k])); /* as locally */
        }
        nmzci_printf("\n");
        if (y) nmzci_json_floats("outputs", y, (int64_t)n);
        if (n > 1 && ce) {
            if (named) nmzci_printf("predicted class: %s (%.1f%%)", nmzp_str(cls->items[best]), 100.0 * y[best]);
            else nmzci_printf("predicted class: %zu (%.1f%%)", best + 1, 100.0 * y[best]);
            if (t && named) {
                size_t tc = 0;
                for (k = 1; k < n; k++)
                    if (t[k] > t[tc]) tc = k;
                nmzci_printf("   true class: %s", nmzp_str(cls->items[tc]));
            }
            nmzci_printf("\n");
        }
        if (nmzci_verbose() && !st->remote.shown_where) /* once a session, with --verbose */
            nmzci_printf("(computed on %s)\n", nmzci_remote_where(st));
        st->remote.shown_where = 1;
        free(y);
        free(t);
    }
    nmzci_reply_free(&rp);
    return 0;
}

/* a streamed generation's text: printed as it comes; first the head's note (its "window") and the prime (so a prime
 * the model refuses is not printed before the error). Ctrl-C: nothing more (the client sends ABORT) */
typedef struct {
    nmzp_val **head; /* the RESPONSE's map: set before the first piece */
    const char *prime;
    nmzci_sbuf text; /* what was printed (the step's text) */
} r_stream;

static void r_stream_begin(r_stream *s) {
    long long window = 0;
    if (nmzp_get_int(*s->head, "window", &window) && window > 0) nmzci_gen_window_note(window);
    if (s->prime) {
        nmzci_put_text(s->prime, strlen(s->prime));
        nmzci_sbuf_put(&s->text, s->prime, strlen(s->prime));
    }
    s->prime = NULL;
}

static int r_piece(void *user, const void *p, size_t n) {
    r_stream *s = (r_stream *)user;
    if (nmzci_stopped()) return 1;
    if (s->head) r_stream_begin(s);
    s->head = NULL;
    nmzci_sbuf_put(&s->text, (const char *)p, n);
    nmzci_put_text((const char *)p, n);
    nmzci_flush(NMZC_OUT);
    return 0;
}

/* where the server's net came from (its model cache): "" from an older server */
static void model_source(const nmzp_val *v, char *out, size_t n) {
    const char *mc = nmzp_get_str(v, "model_cache");
    double s = 0;
    out[0] = '\0';
    if (!mc) return;
    nmzp_get_num(v, "load_s", &s);
    if (!strcmp(mc, "hit")) snprintf(out, n, "; the model was in the server's memory");
    else snprintf(out, n, "; the model was read from its file in %s", CLI_DUR(s));
    nmzci_timing("model: %s (%.3f s)", !strcmp(mc, "hit") ? "from the server's model cache" : "read from its file", s);
}

/* an image-output model's: the image's bytes there, the PNG it gives back into --out */
static int r_generate_image(nmzci_state *st, int argc, char **argv, const reply *info) {
    const char *in, *out;
    const unsigned char *png;
    const nmzp_val *sh = nmzp_get(info->v, "image_output");
    long long c = 0, h = 0, w = 0;
    size_t len = 0, n = 0;
    char *img;
    int resize, rc;
    req r;
    reply rp;
    FILE *f;
    if (nmzci_gen_image_args(argc, argv, &in, &out, &resize) || nmzci_need_cap(st, "image-output", "generate of an image")) return 1;
    if (!(img = nmzci_read_file(in, &len))) return nmzci_fail_file("--image", in);
    begin(&r, "models.generate");
    nmzp_mw_kstr(&r.w, "name", NMZCI_S(st->remote.model));
    nmzp_mw_kbin(&r.w, "image", img, len);
    free(img);
    if (resize) nmzp_mw_kbool(&r.w, "resize", 1);
    nmzci_device_arg(st, &r.w);
    if (nmzci_remote_call(st, &r, &rp) != 0) {
        rc = nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp);
        return rc;
    }
    nmzp_int(nmzp_at(sh, 0), &c);
    nmzp_int(nmzp_at(sh, 1), &h);
    nmzp_int(nmzp_at(sh, 2), &w);
    if (!(png = nmzp_bin(nmzp_get(rp.v, "image"), &n))) {
        rc = nmzci_fail("the server sent no image%s", "");
    } else if (nmzci_make_parents(out) || !(f = nmzci_fopen(out, "wb"))) {
        rc = nmzci_fail("--out: cannot write %s", out);
    } else if (fwrite(png, 1, n, f) != n) {
        fclose(f);
        rc = nmzci_fail("--out: cannot write %s", out);
    } else if (fclose(f)) {
        rc = nmzci_fail("--out: cannot write %s", out);
    } else {
        nmzci_printf("Wrote %s (%lldx%lldx%lld)%s\n", out, c, h, w, nmzci_remote_on(st, NULL));
        nmzci_json_file(out);
        rc = 0;
    }
    nmzci_reply_free(&rp);
    return rc;
}

/* a diffusion model's: "TEXT" there, the images it gives back into --out's files */
static int r_generate_diffusion(nmzci_state *st, int argc, char **argv, const reply *info) {
    const nmzp_val *sh = nmzp_get(info->v, "image_output"), *imgs;
    const char *text, *out;
    nmz_diffuse_opts o;
    int64_t count;
    long long c = 0, h = 0, w = 0;
    int rc;
    req r;
    reply rp;
    if (nmzci_gen_diffuse_args(argc, argv, &text, &out, &o, &count) || nmzci_need_cap(st, "diffusion", "generate of a diffusion model"))
        return 1;
    if (count > 1024) { /* a server without no-fixed-limits: count 1..1024 (PROTOCOL 1.2) */
        char *what = nmzci_aprintf("--count %" PRId64, count);
        int bad = nmzci_old_limit(st, what ? what : "--count", count, 1024, "1024 images at most");
        free(what);
        if (bad) return 1;
    }
    begin(&r, "models.generate");
    nmzp_mw_kstr(&r.w, "name", NMZCI_S(st->remote.model));
    if (*text) nmzp_mw_kstr(&r.w, "prime", text);
    nmzp_mw_kint(&r.w, "steps", o.steps);
    nmzp_mw_kfloat(&r.w, "guidance", o.guidance);
    nmzp_mw_kint(&r.w, "seed", (long long)o.seed);
    nmzp_mw_kint(&r.w, "count", count);
    nmzci_device_arg(st, &r.w);
    if (nmzci_remote_call(st, &r, &rp) != 0) {
        rc = nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp);
        return rc;
    }
    nmzp_int(nmzp_at(sh, 0), &c);
    nmzp_int(nmzp_at(sh, 1), &h);
    nmzp_int(nmzp_at(sh, 2), &w);
    imgs = nmzp_get(rp.v, "images");
    if (!imgs || imgs->type != NMZP_ARRAY || (int64_t)imgs->n != count) {
        rc = nmzci_fail("the server sent no images%s", "");
    } else {
        const unsigned char **png = calloc(imgs->n + 1, sizeof *png); /* (every image: they were 1024 at most) */
        size_t *len = calloc(imgs->n + 1, sizeof *len), k;
        rc = !png || !len ? nmzci_fail("out of memory%s", "") : 0;
        for (k = 0; k < imgs->n && !rc; k++)
            if (!(png[k] = nmzp_bin(imgs->items[k], &len[k]))) rc = nmzci_fail("the server sent no images%s", "");
        if (!rc)
            rc = nmzci_gen_write_images(NULL, png, len, count, c, h, w, out, &o,
                                        nmzci_remote_on(st, nmzp_get_str(rp.v, "device")));
        free((void *)png);
        free(len);
    }
    nmzci_reply_free(&rp);
    return rc;
}

int nmzci_r_generate(nmzci_state *st, int argc, char **argv) {
    static const struct {
        const char *flag, *key;
        int kind; /* 0 string, 1 number (int), 2 flag, 3 number (float) */
    } map[] = {{"--end", "end", 0},  {"--length", "length", 1},   {"--temperature", "temperature", 3},
               {"--top-k", "top_k", 1},  {"--seed", "seed", 1},       {"--count", "count", 1},
               {"--context", "context", 1}, {"--window", "context", 1}, {"--new-only", "new_only", 2}, {"--no-cache", "no_cache", 2},
               {"--top-p", "top_p", 3}, {"--repetition-penalty", "repetition_penalty", 3}, {"--resize", "resize", 2},
               {NULL, NULL, 0}};
    req r;
    reply rp;
    int i, k, continuation = 0, n_stops = 0, count = 0, newer = 0, stream, image = 0, resize = 0;
    uint64_t seed = nmzci_gen_seed(); /* the passages: one per seed, seed + 1, ...; --seed N: the same text again */
    int seed_given = 0;
    char **stops = NULL, *prime_buf = NULL, how[96] = ""; /* (--stop: any number of them, round 6b) */
    size_t cap_stops = 0;
    const char *prime = NULL, *question = NULL; /* question: --context's, printed before the answer */
    nmzci_gen_dest dest; /* --out and --run: this machine's, never sent */
    nmzci_rag rag;       /* --context COLLECTION (round 6d): the server's search, the layout made here */
    memset(&dest, 0, sizeof dest);
    if (nmzci_rag_take(&argc, argv, &rag)) return 1;
    if (rag.collection && nmzci_has_top(argc, argv))
        return nmzci_fail("--context COLLECTION is for a drawn text, not --top (you pick each unit there)%s", "");
    if (nmzci_has_top(argc, argv)) return nmzci_generate_top(st, argc, argv); /* (round 6b) unit by unit, chosen */
    if (!nmzci_need_model(st) || nmzci_need_cap(st, "generate-settings", "generate")) return 1; /* the model's length */
    if (rag.collection && nmzci_need_collections(st, "generate --context")) return 1;
    {
        reply info;
        int img_out, rc = 0;
        if (nmzci_model_info(st, &info)) return 1;
        if (rag.collection && nmzci_image_output(&info)) {
            nmzci_reply_free(&info);
            return nmzci_fail("--context COLLECTION is for a text model's text: this model makes images%s", "");
        }
        if ((img_out = nmzci_image_output(&info)))
            rc = nmzci_is_diffusion(&info) ? r_generate_diffusion(st, argc, argv, &info) /* "TEXT" to images */
                                     : r_generate_image(st, argc, argv, &info); /* an image to a file */
        nmzci_reply_free(&info);
        if (img_out) return rc;
    }
    if (nmzci_generate_text(argc, argv, &prime, &prime_buf)) return 1; /* the first argument, or --file */
    if (rag.collection) { /* the layout needs the model's settings, tokenizer and window: its structure */
        nmz_gen_opts go;
        const nmz_vocab *voc;
        int64_t length;
        if (!prime || !*prime) {
            free(prime_buf);
            return nmzci_fail_hint("--context COLLECTION needs a question%s", "", "generate \"QUESTION\" --context NAME");
        }
        if (nmzci_fetch(st)) {
            free(prime_buf);
            return 1;
        }
        voc = nmz_net_vocab(st->net);
        if (voc && voc->items) {
            free(prime_buf);
            return nmzci_fail("--context COLLECTION is for a running text: this model writes items (names)%s", "");
        }
        go = nmz_net_gen_opts(st->net);
        length = go.length;
        for (i = 1; i + 1 < argc; i++)
            if (!strcmp(argv[i], "--length")) nmzci_parse_int(argv[i + 1], 1, INT64_MAX, &length);
        if (nmzci_rag_build(st, &rag, st->net, prime, strlen(prime), length > 0 ? length : 0, 0, 1) ||
            (rag.prompt_only && !nmzci_rag_prompt_only(&rag))) { /* --prompt-only: nothing generated */
            int rc = rag.prompt_only && rag.prompt ? 0 : 1;
            free(prime_buf);
            nmzci_rag_free(&rag);
            return rc;
        }
        question = prime;
        prime = rag.prompt;
        nmzci_rag_json(&rag);
        nmzci_json_strn("prompt", rag.prompt, rag.n_prompt); /* what the model read */
    }
    for (i = 1; i < argc; i++) { /* first: what the request needs from the server */
        if (!strcmp(argv[i], "--top-p") || !strcmp(argv[i], "--repetition-penalty") || !strcmp(argv[i], "--stop"))
            newer = 1;
        if (!strcmp(argv[i], "--count") && i + 1 < argc) count = atoi(argv[i + 1]);
        if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed_given = nmzci_parse_u64(argv[i + 1], &seed);
        image |= !strcmp(argv[i], "--image");
        resize |= !strcmp(argv[i], "--resize");
        if (i + 1 < argc && nmzci_gen_dest_option(&dest, argv[i], argv[i + 1])) i++;
    }
    if (nmzci_gen_dest_check(&dest, count) || (resize && !image && nmzci_fail("--resize is for the image of --image FILE%s", "")) ||
        (newer && nmzci_need_cap(st, "generate-2", "top-p, several stops or the repetition penalty (generate)"))) {
        free(prime_buf);
        return 1;
    }
    /* streamed to the screen as it comes; --out: whole, into its file */
    stream = nmzp_client_has(nmzci_remote_client(st), "generate-stream") && count <= 1 && !nmzci_json_enabled() && !dest.out;
again:
    begin(&r, stream ? "models.generate_stream" : "models.generate");
    nmzp_mw_kstr(&r.w, "name", NMZCI_S(st->remote.model));
    if (prime) nmzp_mw_kstr(&r.w, "prime", prime);
    n_stops = 0;
    for (i = 1; i < argc; i++) {
        if (argv[i][0] != '-' || argv[i][1] != '-') continue; /* the text (above) */
        if (!strcmp(argv[i], "--file")) {
            i++;
            continue;
        }
        for (k = 0; map[k].flag && strcmp(map[k].flag, argv[i]); k++) {
        }
        if (!strcmp(argv[i], "--data") && i + 1 < argc) {
            const char *ds;
            if (nmzci_remote_data(st, argv[++i], 0, 1, &ds)) {
                nmzp_buf_free(&r.b);
                goto fail;
            }
            nmzp_mw_kstr(&r.w, "dataset", ds);
            continue;
        }
        if (!strcmp(argv[i], "--continuation")) {
            continuation = 1;
            continue;
        }
        if (!strcmp(argv[i], "--image") && i + 1 < argc) { /* the file's bytes: the server reads it */
            size_t len = 0;
            char *img = NULL;
            if (nmzci_need_cap(st, "image-text", "generate --image") || !(img = nmzci_read_file(argv[++i], &len))) {
                nmzp_buf_free(&r.b);
                if (!strcmp(argv[i - 1], "--image")) nmzci_fail_file("--image", argv[i]); /* (else: said) */
                goto fail;
            }
            nmzp_mw_kbin(&r.w, "image", img, len);
            free(img);
            continue;
        }
        if ((!strcmp(argv[i], "--out") || !strcmp(argv[i], "--run")) && i + 1 < argc) { /* taken above */
            i++;
            continue;
        }
        if (!strcmp(argv[i], "--escape")) { /* printed here */
            nmzci_text_escape(1);
            continue;
        }
        if (!strcmp(argv[i], "--stop") && i + 1 < argc) { /* repeatable; its escapes are read with every text
                                                            * option's */
            size_t len = strlen(argv[i + 1]);
            char *t = malloc(len + 1);
            if (t && (size_t)n_stops == cap_stops) {
                size_t nc = cap_stops ? 2 * cap_stops : 4;
                char **g = nc <= SIZE_MAX / sizeof *g ? realloc(stops, nc * sizeof *g) : NULL;
                if (g) {
                    stops = g;
                    cap_stops = nc;
                }
            }
            if (!t || (size_t)n_stops == cap_stops) {
                free(t);
                nmzp_buf_free(&r.b);
                nmzci_fail("out of memory%s", "");
                goto fail;
            }
            memcpy(t, argv[i + 1], len + 1);
            stops[n_stops++] = t;
            i++;
            continue;
        }
        if (!map[k].flag) {
            nmzp_buf_free(&r.b);
            nmzci_fail("unknown option '%s' for generate (see `help generate`)", argv[i]);
            goto fail;
        }
        if (map[k].kind == 2) {
            nmzp_mw_kbool(&r.w, map[k].key, 1);
            continue;
        }
        if (i + 1 >= argc) {
            nmzp_buf_free(&r.b);
            nmzci_fail("option %s needs a value", argv[i]);
            goto fail;
        }
        i++;
        if (map[k].kind == 0) {
            nmzp_mw_kstr(&r.w, map[k].key, argv[i]);
        } else {
            double d;
            if (!nmzci_parse_double(argv[i], &d)) {
                nmzp_buf_free(&r.b);
                nmzci_fail("'%s' is not a number", argv[i]);
                goto fail;
            }
            if (map[k].kind == 1 && (!strcmp(map[k].key, "length") || !strcmp(map[k].key, "context")))
                nmzci_req_size(st, &r, map[k].flag, d >= 9.2e18 ? INT64_MAX : d <= -9.2e18 ? INT64_MIN : (long long)d);
            if (map[k].kind == 1 && d == (double)(long long)d) nmzp_mw_kint(&r.w, map[k].key, (long long)d);
            else nmzp_mw_kfloat(&r.w, map[k].key, d);
        }
    }
    if (!seed_given) nmzp_mw_kint(&r.w, "seed", (long long)seed); /* (the server's own default is fixed) */
    nmzci_json_int("seed", (long long)seed);
    if (n_stops) {
        nmzp_mw_key(&r.w, "stop");
        nmzp_mw_arr(&r.w);
        for (k = 0; k < n_stops; k++) nmzp_mw_str(&r.w, stops[k]);
        nmzp_mw_end_arr(&r.w);
    }
    nmzci_device_arg(st, &r.w);
    nmzci_catch_ctrl_c(1); /* Ctrl-C stops the generation (the client sends ABORT), not the program */
    if (nmzci_remote_client(st)) nmzci_remote_client(st)->interrupt = nmzci_stop_flag();
    if (stream) { /* the text as the server produces it, as a download's DATA frames */
        nmzp_client *c = nmzci_remote_client(st);
        nmzp_val *head = NULL;
        nmzp_error e = {0};
        r_stream rs;
        int rc2;
        nmzp_mw_end_map(&r.w);
        memset(&rs, 0, sizeof rs);
        rs.head = &head;
        rs.prime = continuation ? NULL : question ? question : prime;
        memset(&rp, 0, sizeof rp);
        memset(&e, 0, sizeof e); /* no client: e is what rp.e reports below (as remote_call) */
        if (nmzci_req_refused(st, &r, &rp)) { /* a size the server cannot read: not sent */
            k = nmzci_server_error(st, &rp);
            nmzci_reply_free(&rp);
            goto done_rc;
        }
        if (!c) nmzp_error_say(&e, "%s", st->remote.no_login ? "" : "out of memory");
        rc2 = c ? nmzp_call_download(c, &r.b, &head, r_piece, &rs, &e) : -1;
        nmzp_buf_free(&r.b);
        if (rc2 == 0 && rs.head) r_stream_begin(&rs); /* nothing generated: the note and the prime still */
        model_source(head, how, sizeof how);
        nmzp_val_free(head);
        if (rc2 == 1 && strstr(nmzp_error_message(&e), "not a model of items")) { /* an items model: the answer whole */
            nmzp_error_clear(&e);
            stream = 0;
            free(rs.text.p);
            for (k = 0; k < n_stops; k++) free(stops[k]);
            goto again;
        }
        if (!rs.head || rc2 == 0) nmzci_printf("\n"); /* after the text */
        if (rc2 == 0 || nmzci_stopped()) /* the step's, as without the stream (stopped: what came until then) */
            nmzci_json_strn("text", rs.text.p ? rs.text.p : "", rs.text.p ? rs.text.n : 0); /* (a NUL: \u0000) */
        free(rs.text.p);
        if (rc2 != 0 && nmzci_stopped()) { /* stopped: said below */
            nmzp_error_clear(&e);
            k = 0;
            goto done_rc;
        }
        if (rc2 != 0) {
            rp.status = rc2;
            rp.e = e;
            k = nmzci_server_error(st, &rp);
            nmzci_reply_free(&rp); /* (rp.e: e's text) */
            goto done_rc;
        }
        nmzp_error_clear(&e);
        if (nmzci_verbose()) nmzci_printf("(generated on %s%s, seed %llu)\n", nmzci_remote_where(st), how, (unsigned long long)seed);
        k = nmzci_gen_dest_put(&dest, 1, NULL, NULL); /* --run (no --out: the text was the screen's) */
        goto done_rc;
    }
    if (nmzci_remote_call(st, &r, &rp) != 0) {
        int rc = nmzci_stopped() ? 0 : nmzci_server_error(st, &rp); /* Ctrl-C: stopped, said below */
        nmzci_reply_free(&rp);
        k = rc;
        goto done_rc;
    }
    {
        const char *kind = nmzp_get_str(rp.v, "kind");
        long long window = 0;
        size_t n;
        if (nmzp_get_int(rp.v, "window", &window) && window > 0) nmzci_gen_window_note(window);
        if (kind && !strcmp(kind, "items")) {
            const nmzp_val *it = nmzp_get(rp.v, "items");
            for (n = 0; it && n < it->n; n++) {
                int known = 0;
                const nmzp_val *tv = nmzp_get(it->items[n], "text");
                const char *t = tv && tv->s ? tv->s : "";
                size_t tl = tv && tv->s ? tv->len : 0, pl; /* (its bytes: a 0x00 of an item is no end, round 6d) */
                nmzp_get_bool(it->items[n], "known", &known);
                if (!dest.out) {
                    nmzci_printf("  %2zu. ", n + 1);
                    nmzci_put_text(t, tl);
                    nmzci_printf("%s\n", known ? "   (in the training data)" : "");
                }
                pl = continuation && prime && tl >= strlen(prime) && !memcmp(t, prime, strlen(prime)) ? strlen(prime) : 0;
                /* the item as the server gives it, the prime first (--continuation: what follows it) */
                if (nmzci_gen_dest_putn(&dest, (int)n + 1, NULL, t + pl, tl - pl)) break;
            }
            nmzci_remote_json_val("items", it); /* as locally: {text, known} */
        } else {
            const nmzp_val *tx = nmzp_get(rp.v, "texts");
            /* (--context: the layout is skipped, and the question put before what follows unless --continuation) */
            size_t skip = (continuation || question) && prime ? strlen(prime) : 0;
            const char *before = question && !continuation ? question : NULL;
            for (n = 0; tx && n < tx->n; n++) {
                const char *t = nmzp_str(tx->items[n]) ? nmzp_str(tx->items[n]) : "";
                size_t tl = nmzp_str(tx->items[n]) ? tx->items[n]->len : 0; /* (its bytes: a NUL byte is no end) */
                if (tl >= skip) t += skip, tl -= skip; /* --continuation: what follows the prime */
                if (!dest.out) { /* on the screen (--out: in its files) */
                    if (tx->n > 1) nmzci_printf("--- seed %llu\n", (unsigned long long)(seed + n)); /* as locally */
                    if (before) nmzci_put_text(before, strlen(before));
                    nmzci_put_text(t, tl);
                    nmzci_printf("\n");
                }
                if (tx->n == 1 && before) { /* as locally: the question and what follows */
                    nmzci_sbuf j;
                    memset(&j, 0, sizeof j);
                    nmzci_sbuf_put(&j, before, strlen(before));
                    nmzci_sbuf_put(&j, t, tl);
                    nmzci_json_strn("text", j.p ? j.p : "", j.p ? j.n : 0);
                    nmzci_sbuf_free(&j);
                } else if (tx->n == 1) {
                    nmzci_json_strn("text", t, tl); /* as locally */
                }
                if (nmzci_gen_dest_putn(&dest, (int)n + 1, before, t, tl)) break;
            }
            if (tx && tx->n > 1) {
                nmzci_json_begin_arr("texts");
                for (n = 0; n < tx->n; n++) {
                    const char *t = nmzp_str(tx->items[n]) ? nmzp_str(tx->items[n]) : "";
                    size_t tl = nmzp_str(tx->items[n]) ? tx->items[n]->len : 0;
                    nmzci_json_begin_obj(NULL);
                    nmzci_json_int("seed", (long long)(seed + n));
                    nmzci_json_strn("text", tl >= skip ? t + skip : t, tl >= skip ? tl - skip : tl);
                    nmzci_json_end_obj();
                }
                nmzci_json_end_arr();
            }
        }
        model_source(rp.v, how, sizeof how);
        if (nmzci_verbose()) nmzci_printf("(generated on %s%s, seed %llu)\n", nmzci_remote_where(st), how, (unsigned long long)seed);
    }
    nmzci_reply_free(&rp);
    k = 0;
done_rc:
    if (nmzci_stopped()) nmzci_gen_stopped();
    nmzci_catch_ctrl_c(0);
    if (st->remote.client) ((nmzp_client *)st->remote.client)->interrupt = NULL;
    if (nmzci_gen_dest_end(&dest)) k = 1;
    for (i = 0; i < n_stops; i++) free(stops[i]);
    free(stops);
    free(prime_buf);
    nmzci_rag_free(&rag);
    return k;
fail:
    nmzci_catch_ctrl_c(0);
    if (st->remote.client) ((nmzp_client *)st->remote.client)->interrupt = NULL;
    nmzci_gen_dest_end(&dest);
    for (i = 0; i < n_stops; i++) free(stops[i]);
    free(stops);
    free(prime_buf);
    nmzci_rag_free(&rag);
    return 1;
}

/* one sample's outputs, computed on the server: `show sample N` of a server's model, whose structure alone is
 * here. 0 = ok (y holds n_out values) */
int nmzci_remote_predict_one(nmzci_state *st, const float *x, int64_t n_in, float *y, int64_t n_out) {
    req r;
    reply rp;
    size_t on = 0;
    const unsigned char *ob;
    begin(&r, "models.predict");
    nmzci_keep_alive_arg(st, &r.w);
    nmzp_mw_kstr(&r.w, "name", NMZCI_S(st->remote.model));
    nmzp_mw_key(&r.w, "inputs");
    nmzp_mw_f32(&r.w, x, (size_t)n_in);
    nmzci_device_arg(st, &r.w);
    if (nmzci_remote_call(st, &r, &rp) != 0) {
        nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp);
        return 1;
    }
    ob = nmzp_bin(nmzp_get(rp.v, "outputs"), &on);
    if (!ob || on < (size_t)n_out * 4) {
        nmzci_reply_free(&rp);
        return nmzci_fail("the server's answer has fewer outputs than the model%s", NULL);
    }
    nmzp_f32_read(ob, (size_t)n_out, y);
    nmzci_reply_free(&rp);
    return 0;
}

/* show gates, show attention of a server's model: the server computes the library's statistics over the text
 * (text NULL: chars from character `from` of the model's training data, the dataset its job trained on, 0 = the
 * server's default) and answers the numbers; they fill the library's structs, so the views print as they do
 * for a model here. *n: the characters; dataset: the training data's name ("" for a text) */
static int inspect_call(nmzci_state *st, const char *op, const char *text, int64_t from, int64_t chars, int layer_n,
                        int head_n, reply *rp, int64_t *n, const char **dataset) {
    req r;
    long long c = 0;
    if (nmzci_need_cap(st, "model-inspect", op[7] == 'g' ? "show gates" : "show attention")) return 1;
    begin(&r, op);
    nmzci_keep_alive_arg(st, &r.w);
    nmzp_mw_kstr(&r.w, "name", NMZCI_S(st->remote.model));
    if (text) {
        nmzp_mw_kstr(&r.w, "text", text);
    } else {
        nmzci_req_size(st, &r, "--from", from);
        nmzci_req_size(st, &r, "--chars", chars);
        if (from) nmzp_mw_kint(&r.w, "from", from);
        if (chars) nmzp_mw_kint(&r.w, "chars", chars);
    }
    if (layer_n) nmzp_mw_kint(&r.w, "layer", layer_n);
    if (head_n) nmzp_mw_kint(&r.w, "head", head_n);
    nmzci_device_arg(st, &r.w);
    if (nmzci_remote_call(st, &r, rp) != 0) {
        int rc = nmzci_server_error(st, rp);
        nmzci_reply_free(rp);
        return rc ? rc : 1;
    }
    if (!nmzp_get_int(rp->v, "characters", &c)) nmzp_get_int(rp->v, "tokens", &c); /* the text's length in its units */
    *n = c;
    if (!(*dataset = nmzci_keep_name(nmzp_get_str(rp->v, "dataset") ? nmzp_get_str(rp->v, "dataset") : ""))) {
        *dataset = "";
        nmzci_reply_free(rp);
        return nmzci_fail("out of memory%s", "");
    }
    return 0;
}

/* a list of numbers of the answer into a new array of n (1 = it is not that) */
static int doubles(const nmzp_val *a, size_t n, double **out) {
    size_t i;
    *out = NULL;
    if (!a || a->type != NMZP_ARRAY || a->n != n || !(*out = calloc(n ? n : 1, sizeof **out))) return 1;
    for (i = 0; i < n; i++) nmzp_num(a->items[i], &(*out)[i]);
    return 0;
}

int nmzci_remote_gate_stats(nmzci_state *st, const char *text, int64_t from, int64_t chars, nmz_gate_stats *out, int64_t *n,
                      const char **dataset) {
    reply rp;
    const nmzp_val *ls;
    size_t i;
    int k, b, bad = 0;
    memset(out, 0, sizeof *out);
    if (inspect_call(st, "models.gates", text, from, chars, 0, 0, &rp, n, dataset)) return 1;
    ls = nmzp_get(rp.v, "layers");
    if (!ls || ls->type != NMZP_ARRAY || !(out->layers = calloc(ls->n ? ls->n : 1, sizeof *out->layers))) bad = 1;
    for (i = 0; !bad && i < ls->n; i++) {
        nmz_gate_layer *a = &out->layers[out->n++];
        const nmzp_val *l = ls->items[i], *h = nmzp_get(l, "hist");
        long long v = 0;
        int lstm = 0;
        nmzp_get_int(l, "layer", &v);
        a->layer = (int)v;
        nmzp_get_bool(l, "lstm", &lstm);
        a->lstm = lstm;
        nmzp_get_int(l, "units", &v);
        a->units = v;
        nmzp_get_int(l, "steps", &v);
        a->steps = v;
        bad = a->units < 1 || doubles(nmzp_get(l, "sums"), (size_t)4 * (size_t)a->units, &a->unit_sum) || !h ||
              h->type != NMZP_ARRAY || h->n != 4;
        for (k = 0; !bad && k < 4; k++)
            for (b = 0; b < 4; b++) {
                long long x = 0;
                nmzp_int(nmzp_at(h->items[k], (size_t)b), &x);
                a->hist[k][b] = x;
            }
    }
    nmzci_reply_free(&rp);
    if (bad) {
        nmz_gate_stats_free(out);
        return nmzci_fail("the server's gate statistics cannot be read%s", NULL);
    }
    return 0;
}

int nmzci_remote_attention_stats(nmzci_state *st, const char *text, int64_t from, int64_t chars, int layer_n, int head_n,
                           nmz_attn_stats *out, int **ids, int64_t *n, const char **dataset) {
    reply rp;
    const nmzp_val *ls, *iv;
    const unsigned char *wb;
    size_t i, wn = 0;
    long long v = 0;
    int bad = 0;
    memset(out, 0, sizeof *out);
    *ids = NULL;
    if (inspect_call(st, "models.attention", text, from, chars, layer_n, head_n, &rp, n, dataset)) return 1;
    nmzp_get_int(rp.v, "window", &v);
    out->window = v;
    nmzp_get_int(rp.v, "heads", &v);
    out->heads = (int)v;
    iv = nmzp_get(rp.v, "ids");
    ls = nmzp_get(rp.v, "layers");
    out->T = iv && iv->type == NMZP_ARRAY ? (int64_t)iv->n : 0;
    if (!out->T || !ls || ls->type != NMZP_ARRAY || !(*ids = calloc((size_t)out->T, sizeof **ids)) ||
        !(out->layers = calloc(ls->n ? ls->n : 1, sizeof *out->layers)))
        bad = 1;
    for (i = 0; !bad && i < (size_t)out->T; i++) {
        long long x = 0;
        nmzp_int(iv->items[i], &x);
        (*ids)[i] = (int)x;
    }
    if (!bad && (wb = nmzp_bin(nmzp_get(rp.v, "weights"), &wn)) != NULL) {
        size_t tt = (size_t)out->T * (size_t)out->T;
        if (wn != tt * 4 || !(out->weights = malloc(tt * sizeof *out->weights))) bad = 1;
        else nmzp_f32_read(wb, tt, out->weights);
    }
    for (i = 0; !bad && i < ls->n; i++) {
        nmz_attn_layer *a = &out->layers[out->n++];
        const nmzp_val *l = ls->items[i];
        size_t hp;
        nmzp_get_int(l, "layer", &v);
        a->layer = (int)v;
        nmzp_get_int(l, "heads", &v);
        a->heads = (int)v;
        nmzp_get_int(l, "queries", &v);
        a->queries = v;
        hp = (size_t)(a->heads > 0 ? a->heads : 0) * NMZ_ATTN_PATTERNS;
        bad = a->heads < 1 || doubles(nmzp_get(l, "mass"), hp, &a->mass) || doubles(nmzp_get(l, "base"), hp, &a->base) ||
              doubles(nmzp_get(l, "entropy"), (size_t)a->heads, &a->entropy) ||
              doubles(nmzp_get(l, "top"), (size_t)a->heads, &a->top);
    }
    nmzci_reply_free(&rp);
    if (bad) {
        nmz_attn_stats_free(out);
        free(*ids);
        *ids = NULL;
        return nmzci_fail("the server's attention statistics cannot be read%s", NULL);
    }
    return 0;
}
