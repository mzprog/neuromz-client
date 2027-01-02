/* remote.c — the program's remote mode: the same
 * commands against a neuromz-server over the NeuroMZ protocol.
 *
 *   client.conf (Linux ~/.config/neuromz/client.conf, Windows
 *   %APPDATA%\NeuroMZ\client.conf, or $NEUROMZ_CLIENT_CONFIG):
 *
 *     default = gpu            # the profile used without --profile
 *     [local]
 *     mode = local
 *     [gpu]
 *     host = 192.168.1.20      # host[:port] (not a URL)
 *     port = 6769
 *     token = nmz_...
 *     save = server            # or client
 *     [work]
 *     host = 192.168.1.20
 *     user = alice             # a password login instead of a token
 *     password_command = pass show neuromz/alice   # or password_env = VAR, or a prompt
 *     project = forecasts      # the project requests act in (default: the user's own)
 *
 * The password comes from the profile's `password` (saved there, by NeuroMZ
 * Lab or by hand), password_command (the first line it prints), the variable
 * password_env names (NEUROMZ_PASSWORD by default) or a prompt on the
 * terminal; --user and --token on the command line come first. `project
 * use NAME` remembers a project per profile in client.state beside
 * client.conf; --project and NEUROMZ_PROJECT come first.
 *
 * The current model is a model on the server: `new` creates it there (the
 * server explains it, with the library's words), `load FILE` uploads a
 * file, `save FILE` downloads it. `train`, `test`, `predict`, `generate` and
 * `trace` compute on the server; a local data file is uploaded once (named
 * by its SHA-256, so the same file is never sent twice). `show` downloads
 * the model and shows it with the program's own views. Every command says
 * which server it used. The NeuroMZ protocol (PROTOCOL.md): one connection, the token
 * proved in the handshake and never sent, files in chunks with their
 * SHA-256, the training progress pushed by the server; no TLS yet (an SSH
 * tunnel or a VPN beyond a trusted network). */
#include "client.h"
#include "ctx.h"

#include <limits.h>
#include <math.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>

#include "nmzp.h"
#include "nmzp_json.h"
#include "remote.h"
#include "remote_internal.h"

/* ------------------------------------------------------------ commands */

static void gpu_driver_arg(nmzci_state *st, nmzp_mw *w) {
    if (NMZCI_S(st->remote.gpu_driver)[0]) { /* --gpu-driver / gpu_driver: a server with gpu-driver takes it */
        nmzp_client *c = nmzci_remote_client(st);
        if (c && nmzp_client_has(c, "gpu-driver")) nmzp_mw_kstr(w, "gpu_driver", st->remote.gpu_driver);
        else if (!CX->gpu_driver_noted++)
            nmzci_eprintf("note: %s runs %s, which has no gpu_driver choice (no capability gpu-driver): it computes "
                            "with its own\n",
                    nmzci_remote_where(st), nmzci_server_build(st));
    }
}

void nmzci_device_arg(nmzci_state *st, nmzp_mw *w) {
    if (nmzci_server_device(st)) nmzp_mw_kstr(w, "device", nmzci_server_device(st));
    gpu_driver_arg(st, w);
}

/* a model's summary from a server's answer (models.create, models.grow), as `new` prints it locally */
void nmzci_remote_print_summary(const nmzp_val *v) {
    const nmzp_val *m = nmzp_get(v, "model"), *ly = nmzp_get(m, "layers");
    long long params = 0;
    size_t k;
    nmzp_get_int(m, "params", &params);
    if (nmzp_get_str(v, "line")) { /* a text model: its one line, as locally */
        nmzci_print_text_line(nmzp_get_str(v, "line"), params);
        nmzci_json_int("params", params);
        nmzci_json_str("loss", nmzp_get_str(m, "loss"));
    } else if (ly && ly->type == NMZP_ARRAY) { /* the same two lines as locally */
        const char **descs = calloc(ly->n + 1, sizeof *descs), **types = calloc(ly->n + 1, sizeof *types);
        for (k = 0; descs && types && k < ly->n; k++) {
            descs[k] = nmzp_get_str(ly->items[k], "description");
            types[k] = nmzp_get_str(ly->items[k], "type");
        }
        if (descs && types)
            nmzci_print_new_summary(descs, types, (int)ly->n, params, nmzp_get_str(m, "loss"),
                                  nmzp_get_str(nmzp_get(m, "config"), "summary"));
        free(descs);
        free(types);
    }
}

static int r_new(nmzci_state *st, int argc, char **argv) {
    req r;
    reply rp;
    const char *ds = NULL;
    char *own = NULL;  /* (a name the client makes: whole, malloc'd; it was own[80], cut at 64 characters) */
    const char *name = ""; /* --name's whole, or own */
    int i, rc = 1, overwrite = 0, named = 0;
    for (i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--diffusion") && nmzci_need_cap(st, "diffusion", "new --diffusion")) return 1;
    begin(&r, "models.create");
    nmzp_mw_key(&r.w, "args");
    nmzp_mw_arr(&r.w);
    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--name") && i + 1 < argc) { /* (whole, of any length) */
            name = argv[++i];
            named = 1;
        } else if (!strcmp(a, "--overwrite")) { /* a rerun replaces the model of that name */
            overwrite = 1;
        } else if (!strcmp(a, "--vocab") && i + 1 < argc && strcmp(argv[i + 1], "ascii")) { /* the file goes to the server */
            if (nmzci_remote_data(st, argv[++i], 0, 1, &ds)) goto out;
            nmzp_mw_str(&r.w, "--vocab");
            nmzp_mw_str(&r.w, ds);
        } else if (!strcmp(a, "--required") && i + 1 < argc) { /* (round 6a) a file of this computer: read here, its
                                                                 * tokens sent one by one (a server's --required NAME
                                                                 * would name one of its datasets) */
            char **toks = NULL;
            int nt = 0, k;
            if (nmz_bpe_required_read(argv[++i], &toks, &nt) != NMZ_OK) {
                nmzci_fail("--required: %s", nmz_last_error()); /* (the library's sentence names the file) */
                goto out;
            }
            if (nt && nmzci_need_cap(st, "vocab-review", "new --required FILE")) {
                nmz_bpe_required_free(toks, nt);
                goto out;
            }
            for (k = 0; k < nt; k++) {
                nmzp_mw_str(&r.w, "--require");
                nmzp_mw_str(&r.w, toks[k]);
            }
            nmz_bpe_required_free(toks, nt);
        } else if (!strcmp(a, "--device") || !strncmp(a, "--device=", 9)) {
            const char *v = a[8] == '=' ? a + 9 : nmzci_opt_value(argc, argv, &i);
            if (!v || nmzci_device_set(st, v, 1)) goto out;
        } else {
            if (!strcmp(a, "--require") && nmzci_need_cap(st, "vocab-review", "new --require")) goto out;
            nmzp_mw_str(&r.w, a);
        }
    }
    nmzp_mw_end_arr(&r.w);
    if (!name[0]) {
        if (!(own = st->output ? nmzci_name_from_file(st, st->output) : malloc(32))) {
            nmzci_fail("out of memory%s", "");
            goto out;
        }
        if (!st->output) nmzci_random_name(own, 32, "model");
        name = own;
    }
    if (!nmzp_name_valid(name)) {
        nmzci_fail("'%s' is not a valid model name (letters, digits, . _ -)", name);
        goto out;
    }
    if (nmzci_old_name(st, "the model name", name)) goto out; /* (a server before no-fixed-limits: at most 64) */
    nmzp_mw_kstr(&r.w, "name", name);
    if (overwrite) nmzp_mw_kbool(&r.w, "overwrite", 1);
    if (named) nmzp_mw_kstr(&r.w, "save", "server"); /* a model with a name is the server's from the start */
    else if (st->remote.save) nmzp_mw_kstr(&r.w, "save", st->remote.save);
    if (nmzci_remote_call(st, &r, &rp) == 0) {
        const nmzp_val *ex = nmzp_get(rp.v, "explanation"), *m = nmzp_get(rp.v, "model");
        size_t k;
        for (k = 0; nmzci_explain() && ex && k < ex->n; k++) /* the reasons: --explain */
            nmzci_printf("%s\n", nmzp_str(ex->items[k]) ? nmzp_str(ex->items[k]) : "");
        (void)nmzci_set_str(&st->remote.model, name);
        free(st->remote.from_file);
        st->remote.from_file = NULL;
        st->remote.fetched = 0, st->remote_serial++;
        nmzci_remote_print_summary(rp.v);
        if (nmzp_get_str(m, "storage") && !strcmp(nmzp_get_str(m, "storage"), "client"))
            nmzci_printf("(model %s is kept for this client: `save FILE` keeps it)\n", name);
        else if (nmzci_verbose())
            nmzci_printf("(built on %s as model %s, kept in the server's model store)\n", nmzci_remote_where(st), name);
        nmzci_json_str("name", name);
        rc = 0;
    } else {
        rc = nmzci_server_error(st, &rp);
    }
    nmzci_reply_free(&rp);
    free(own);
    return rc;
out:
    nmzp_buf_free(&r.b);
    free(own);
    return rc;
}

/* the reply of a models.describe kept for the command that follows `-m NAME` (one describe less) */
static void keep_info(nmzci_state *st, reply *rp) {
    nmzp_val_free((nmzp_val *)st->remote.info);
    st->remote.info = NULL;
    if (st->oneshot && !st->interactive) {
        st->remote.info = rp->v;
        (void)nmzci_set_str(&st->remote.info_model, st->remote.model); /* (no memory: NULL, not asked again) */
        rp->v = NULL;
    }
}

/* load FILE uploads it as the model named after it; a server that holds that exact content under that name
 * already (its upload_sha256, capability model-dedupe) keeps it: no upload, no new version */
static int load_file_as(nmzci_state *st, const char *file, const char *name, char *hex);
static int r_load_file(nmzci_state *st, const char *file) {
    char *name, hex[65];
    int rc;
    if (!(name = nmzci_name_from_file(st, file))) return nmzci_fail("out of memory%s", ""); /* (whole: it was name[80]) */
    rc = load_file_as(st, file, name, hex);
    free(name);
    return rc;
}

static int load_file_as(nmzci_state *st, const char *file, const char *name, char *hex) {
    req r;
    reply rp;
    long long version = 0;
    nmzp_client *c;
    if (nmzci_remote_file_sha256(file, hex)) return nmzci_fail_file(NULL, file);
    if (nmzci_fetch_caps(st)) return 1;
    c = nmzci_remote_client(st);
    if (c && nmzp_client_has(c, "model-dedupe")) {
        begin(&r, "models.describe");
        nmzp_mw_kstr(&r.w, "name", name);
        if (nmzci_remote_call(st, &r, &rp) == 0) {
            const char *had = nmzp_get_str(rp.v, "upload_sha256");
            if (had && !strcmp(had, hex)) { /* the same file: use it as it is */
                nmzp_get_int(rp.v, "version", &version);
                (void)nmzci_set_str(&st->remote.model, name);
                nmzci_set_str(&st->remote.from_file, file); /* (without memory: --json's model names no file) */
                st->remote.fetched = 0, st->remote_serial++;
                if (nmzci_verbose())
                    nmzci_printf("Using model %s on %s: the same file as %s (version %lld, not uploaded again).\n", name,
                           nmzci_remote_where(st), file, version);
                else if (!st->oneshot)
                    nmzci_printf("Loaded %s as model %s (on the server already, version %lld)\n", file, name, version);
                nmzci_json_str("file", file);
                nmzci_json_str("name", name);
                nmzci_json_int("version", version);
                nmzci_json_bool("uploaded", 0);
                keep_info(st, &rp);
                nmzci_reply_free(&rp);
                return 0;
            }
        }
        nmzci_reply_free(&rp);
    }
    { /* the file as it is read: the program never holds it whole */
        const long long n = nmzci_file_size(file);
        FILE *in = n >= 0 ? nmzci_fopen(file, "rb") : NULL;
        if (!in) return nmzci_fail_file(NULL, file);
        begin(&r, "models.upload");
        nmzp_mw_kstr(&r.w, "name", name);
        nmzp_mw_kstr(&r.w, "save", st->remote.save ? st->remote.save : "server");
        nmzp_mw_kbool(&r.w, "overwrite", 1);
        nmzci_transfer_begin(NMZC_TRANSFER_SENDING, file, n, 0);
        nmzci_upload_file(st, &r, in, n, &rp);
        nmzci_transfer_end();
        fclose(in);
    }
    if (rp.status != 0) {
        int rc = nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp);
        return rc;
    }
    nmzp_get_int(nmzp_get(rp.v, "model"), "version", &version);
    nmzci_reply_free(&rp);
    (void)nmzci_set_str(&st->remote.model, name);
    nmzci_set_str(&st->remote.from_file, file); /* (without memory: --json's model names no file) */
    st->remote.fetched = 0, st->remote_serial++;
    if (nmzci_verbose()) nmzci_printf("Uploaded %s to %s as model %s (version %lld).\n", file, nmzci_remote_where(st), name, version);
    else if (!st->oneshot) nmzci_printf("Loaded %s as model %s (uploaded, version %lld)\n", file, name, version);
    nmzci_json_str("file", file);
    nmzci_json_str("name", name);
    nmzci_json_int("version", version);
    nmzci_json_bool("uploaded", 1);
    return 0;
}

/* NAME, or NAME@LABEL: a saved version (of any length; a server before no-fixed-limits: at most 64 in all) */
static int remote_model_name_valid(const char *s) {
    const char *at = strchr(s, '@');
    char *base;
    int ok;
    if (!at) return nmzp_name_valid(s);
    if (at == s || strchr(at + 1, '@') || !nmzp_name_valid(at + 1)) return 0;
    if (!(base = nmzci_aprintf("%.*s", (int)(at - s), s))) return 0;
    ok = nmzp_name_valid(base);
    free(base);
    return ok;
}

static int r_load(nmzci_state *st, int argc, char **argv) {
    req r;
    reply rp;
    long long p = 0, v = 0;
    if (argc != 2) return nmzci_fail("usage: load FILE (uploads it) | load NAME (a model on the server)%s", NULL);
    if (nmzci_file_exists(argv[1])) return r_load_file(st, argv[1]);
    if (!remote_model_name_valid(argv[1])) {
        char *abs = nmzci_abspath(argv[1]);
        nmzci_fail_hint("no file %s", abs ? abs : argv[1], "a model on the server is named by letters, digits, . _ -");
        free(abs);
        return 1;
    }
    if (nmzci_old_name(st, "the model name", argv[1])) return 1;
    begin(&r, "models.describe");
    nmzp_mw_kstr(&r.w, "name", argv[1]);
    if (nmzci_remote_call(st, &r, &rp) != 0) {
        int rc = nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp);
        return rc;
    }
    (void)nmzci_set_str(&st->remote.model, argv[1]);
    free(st->remote.from_file);
    st->remote.from_file = NULL;
    st->remote.fetched = 0, st->remote_serial++;
    nmzp_get_int(rp.v, "params", &p);
    nmzp_get_int(rp.v, "version", &v);
    if (nmzci_verbose()) nmzci_printf("Using model %s on %s (%lld parameters, version %lld).\n", argv[1], nmzci_remote_where(st), p, v);
    else if (!st->oneshot) nmzci_printf("Loaded model %s (%lld parameters, version %lld)\n", argv[1], p, v);
    nmzci_json_str("name", argv[1]);
    nmzci_json_int("version", v);
    nmzci_json_int("params", p);
    keep_info(st, &rp);
    nmzci_reply_free(&rp);
    return 0;
}

/* save: the model downloaded into FILE.part as its pieces arrive (the program's memory does not grow with the
 * model), then checked whole (the SHA-256 the server gave) and named FILE. A download that broke off goes on from
 * what FILE.part holds, now (up to three times) or in a later save of the same model; a part of another version
 * is found by the hash, and the model is downloaded again from its start. */
typedef struct part_sink {
    FILE *f;
    long long n;
    const reply *rp; /* its head, there before the first piece: the size of all of it */
} part_sink;

static int part_write(void *user, const void *p, size_t n) {
    part_sink *s = user;
    long long size = 0;
    if (fwrite(p, 1, n, s->f) != n) return -1;
    s->n += (long long)n;
    if (s->rp && nmzp_get_int(s->rp->v, "size", &size)) nmzci_transfer_size(size);
    return nmzci_transfer_add((long long)n) ? -1 : 0; /* (the caller stops it: the part stays, to go on from) */
}

/* the SHA-256 of a file as it is now, read whole (not through the hash cache: a part is rewritten within a
 * second, with the same size); 0 = read */
static int part_sha256(const char *path, char hex[65]) {
    unsigned char buf[1 << 16], d[32];
    nmzp_sha256 sh;
    size_t got;
    int bad;
    FILE *f = nmzci_fopen(path, "rb");
    if (!f) return -1;
    nmzp_sha256_init(&sh);
    while ((got = fread(buf, 1, sizeof buf, f)) > 0) nmzp_sha256_update(&sh, buf, got);
    bad = ferror(f);
    fclose(f);
    nmzp_sha256_final(&sh, d);
    nmzp_hex(d, 32, hex);
    return bad ? -1 : 0;
}

static int save_to(nmzci_state *st, const char *file, const char *part, int slim);

static int r_save(nmzci_state *st, int argc, char **argv) {
    char *file, *part;
    int i, slim = 0, rc;
    const char *path = NULL;
    if (!nmzci_need_model(st)) return 1;
    for (i = 1; i < argc; i++) { /* save [FILE] [--no-optimizer], in any order */
        if (!strcmp(argv[i], "--no-optimizer")) slim = 1;
        else if (!path && !nmzci_is_option(argv[i])) path = argv[i];
        else return nmzci_fail("usage: save [FILE] [--no-optimizer] (downloads the model from the server)%s", NULL);
    }
    file = path ? nmzci_strdup(path) : nmzci_aprintf("%s.nmz", NMZCI_S(st->remote.model)); /* (the path whole) */
    part = file ? nmzci_aprintf("%s.part", file) : NULL;
    rc = part ? save_to(st, file, part, slim) : nmzci_fail("out of memory%s", "");
    free(file);
    free(part);
    return rc;
}

static int save_to(nmzci_state *st, const char *file, const char *part, int slim) {
    char sha[65] = "", got[65];
    req r;
    reply rp;
    part_sink sink;
    int i, attempt, restarted = 0, resume;
    long long size = 0;
    if (nmzci_fetch_caps(st)) return 1;
    resume = nmzp_client_has(nmzci_remote_client(st), "download-resume");
    memset(&rp, 0, sizeof rp);
    for (attempt = 0;; attempt++) {
        long long have = resume ? nmzci_file_size(part) : -1;
        sink.n = have > 0 ? have : 0;
        if (!(sink.f = nmzci_fopen(part, sink.n ? "ab" : "wb"))) return nmzci_fail("cannot write %s", part);
        begin(&r, "models.download");
        nmzp_mw_kstr(&r.w, "name", NMZCI_S(st->remote.model));
        if (slim) nmzp_mw_kbool(&r.w, "optimizer", 0); /* the server leaves the optimizer state out */
        if (sink.n) nmzp_mw_kint(&r.w, "offset", sink.n); /* the rest of what a download began */
        if (sink.n) nmzci_printf("(resuming the download of %s at %.1f MiB)\n", NMZCI_S(st->remote.model), sink.n / 1048576.0);
        nmzci_reply_free(&rp);
        sink.rp = &rp;
        nmzci_transfer_begin(NMZC_TRANSFER_RECEIVING, file, 0, sink.n);
        i = nmzci_remote_download_to(st, &r, part_write, &sink, &rp);
        nmzci_transfer_end();
        if (fclose(sink.f)) i = -1;
        if (rp.v && nmzp_get_str(rp.v, "sha256")) snprintf(sha, sizeof sha, "%s", nmzp_get_str(rp.v, "sha256"));
        if (rp.v) nmzp_get_int(rp.v, "size", &size);
        if (i == 0) {
            if (!part_sha256(part, got) && !strcmp(got, sha) && nmzci_file_size(part) == size) break; /* whole */
            if (restarted) { /* the second time from the start: not a part of another version */
                nmzci_reply_free(&rp);
                return nmzci_fail("the downloaded model is not the one the server described (its SHA-256 differs): "
                                "`save` again%s", NULL);
            }
            nmzci_remove_file(part); /* a part of another version: from the start */
            nmzci_printf("(%s held part of another version of the model: downloading it from the start)\n", part);
            restarted = 1;
            continue;
        }
        if (rp.status == 1 && sink.n && !strcmp(rp.e.name, "bad_request") && strstr(nmzp_error_message(&rp.e), "offset")) {
            nmzci_remove_file(part); /* a part longer than this version's file: from the start */
            nmzci_printf("(%s held part of another version of the model: downloading it from the start)\n", part);
            if (!restarted++) continue;
        }
        if (rp.status >= 0 || !resume || attempt >= CX->transfer_retries) { /* the server's answer, or no more tries
                                                                              (client.conf's transfer_retries): the part stays */
            int rc = nmzci_server_error(st, &rp);
            nmzci_reply_free(&rp);
            return rc;
        }
        nmzci_eprintf("(the download of %s broke off at %.1f MiB: %s; asking for the rest)\n", NMZCI_S(st->remote.model),
                sink.n / 1048576.0, nmzp_error_message(&rp.e));
        if (nmzci_wait_ms(attempt < INT_MAX / 2000 - 1 ? 2000 * (attempt + 1) : INT_MAX)) { /* stopped while it waits: the
                                                                                         lost connection is said, the part stays */
            int rc = nmzci_server_error(st, &rp);
            nmzci_reply_free(&rp);
            return rc;
        }
    }
    nmzci_reply_free(&rp);
    if (nmzci_replace_file(part, file)) return nmzci_fail("cannot write %s", file);
    {
        char sz[32];
        nmzci_printf("Saved model %s to %s (%s%s)\n", NMZCI_S(st->remote.model), file, nmzci_fmt_size(size, sz, sizeof sz),
               slim ? ", without the optimizer state" : "");
        nmzci_json_str("name", NMZCI_S(st->remote.model));
        nmzci_json_file(file);
        nmzci_json_bool("optimizer", !slim);
    }
    return 0;
}

/* -------------------------------------------------------------- train */

static double num_or_nan(const nmzp_val *j, const char *k) {
    double d;
    return nmzp_get_num(j, k, &d) ? d : NAN;
}

/* a running training job's progress on the line: EPOCH (the one running), what it is at (a server with job-phases
 * says: training, evaluating, validating, saving; an older one, the mini-batches) */
static void prog_train(nmzci_prog *p, int64_t epoch, const nmzp_val *m) {
    const char *phase = nmzp_get_str(m, "phase");
    long long b = 0, bs = 0, d = 0, t = 0;
    nmzp_get_int(m, "batch", &b);
    nmzp_get_int(m, "batches", &bs);
    if (phase && strcmp(phase, "training")) {
        nmzp_get_int(m, "phase_done", &d);
        nmzp_get_int(m, "phase_total", &t);
        nmzci_prog_phase(p, epoch, phase, d, t);
    } else {
        nmzci_prog_batch(p, epoch, b, bs);
    }
}

static void tell_job_state(const char *jid, const nmzp_val *v);

const char *nmzci_follow_err(const follow *s) { return s->err_msg ? s->err_msg : ""; }

void nmzci_follow_free(follow *s) {
    nmzp_buf_free(&s->result);
    free(s->err_msg);
    s->err_msg = NULL;
    nmzci_out_metrics_free(&s->kept);
    free(s->out);
    free(s->model);
    free(s->dataset);
    s->out = s->model = s->dataset = NULL;
    free(s->ev_auc);
    s->ev_auc = s->ev_acc = NULL;
    s->ev_cap = 0;
    free(s->ev_vl);
    s->ev_vl = s->ev_va = NULL;
    s->ev_vcap = 0;
    nmzci_out_metrics_free(&s->vparts);
}

static int on_event(void *user, const char *event, long long seq, const nmzp_val *j) {
    follow *s = (follow *)user;
    (void)seq;
    if (nmzci_timing_on()) {
        const char *state = nmzp_get_str(j, "state");
        long long ep = 0;
        nmzp_get_int(j, "epoch", &ep);
        nmzci_timing("event %s%s%s (epoch %lld)", event, state ? " " : "", state ? state : "", ep);
    }
    if (!strcmp(event, "end")) {
        const nmzp_val *res = nmzp_get(j, "result"), *err = nmzp_get(j, "error");
        tell_job_state(s->job, j);
        snprintf(s->state, sizeof s->state, "%s", nmzp_get_str(j, "state") ? nmzp_get_str(j, "state") : "?");
        (void)nmzci_set_str(&s->out, nmzp_get_str(j, "output_model")); /* (whole; without memory: none) */
        snprintf(s->err_name, sizeof s->err_name, "%s", nmzp_get_str(err, "name") ? nmzp_get_str(err, "name") : "");
        if (nmzci_set_str(&s->err_msg, nmzp_get_str(err, "message"))) { /* (without memory: none) */
            free(s->err_msg);
            s->err_msg = NULL;
        }
        snprintf(s->type, sizeof s->type, "%s", nmzp_get_str(j, "type") ? nmzp_get_str(j, "type") : "train");
        (void)nmzci_set_str(&s->model, nmzp_get_str(j, "model") ? nmzp_get_str(j, "model") : "?");
        (void)nmzci_set_str(&s->dataset, nmzp_get_str(j, "dataset") ? nmzp_get_str(j, "dataset") : "?");
        if (!s->max_epochs) {
            long long me = 0;
            if (nmzp_get_int(nmzp_get(j, "progress"), "epochs", &me)) s->max_epochs = (int)me;
        }
        if (!nmzp_get_num(nmzp_get(j, "progress"), "elapsed_s", &s->secs)) s->secs = -1; /* (also long finished) */
        nmzp_get_int(res, "epochs", &s->epochs);
        nmzp_get_int(res, "best_epoch", &s->best);
        s->loss = num_or_nan(res, "loss");
        s->acc = num_or_nan(res, "accuracy");
        s->vloss = num_or_nan(res, "val_loss");
        s->vacc = num_or_nan(res, "val_accuracy");
        s->psnr = num_or_nan(res, "psnr");
        s->vpsnr = num_or_nan(res, "val_psnr");
        nmzp_get_bool(res, "converged", &s->converged);
        s->has_early = nmzp_get_bool(res, "early_stopped", &s->early); /* an older server does not say */
        nmzp_get_bool(res, "measured_in_training", &s->in_training); /* (2.3.0) */
        nmzp_get_int(res, "norm_fit_rows", &s->norm_fit_rows);
        nmzp_get_int(res, "train_samples", &s->n_train);
        nmzp_get_int(res, "val_samples", &s->n_val);
        nmzp_get_bool(res, "val_random", &s->val_random);
        s->target = num_or_nan(res, "target_loss");
        nmzp_get_int(res, "batch_size", &s->batch);
        nmzp_get_int(res, "accumulate", &s->accumulate);
        if (!nmzp_get_num(j, "gpu_memory_peak_mb", &s->peak)) s->peak = 0;
        if (res && res->type == NMZP_MAP) {
            nmzp_mw w;
            nmzp_buf_free(&s->result);
            nmzp_buf_init(&s->result);
            nmzp_mw_init(&w, &s->result);
            nmzp_mw_val(&w, res);
            nmzp_mw_done(&w);
        }
        s->ended = 1;
        return 0;
    }
    if (!strcmp(event, "state")) {
        const char *state = nmzp_get_str(j, "state"), *cfg = nmzp_get_str(j, "config");
        tell_job_state(s->job, j);
        if (state && !strcmp(state, "preparing") && !s->quiet && nmzci_verbose()) {
            nmzci_printf("  preparing: reading the model and the data\n");
        } else if (state && !strcmp(state, "running") && !s->quiet) {
            long long e = 0;
            double su = 0;
            char setup[48] = "";
            if (nmzp_get_num(j, "setup_s", &su)) snprintf(setup, sizeof setup, " (after %s of setup)", CLI_DUR(su));
            if (nmzci_verbose())
                nmzci_printf("  running on device %s%s%s%s\n", nmzp_get_str(j, "device") ? nmzp_get_str(j, "device") : "?", setup,
                       cfg ? ": " : "", cfg ? cfg : "");
            if (nmzp_get_int(nmzp_get(j, "progress"), "epochs", &e)) s->max_epochs = s->line.max_epochs = (int)e;
            s->ran = 1;
        } else if (state && !strcmp(state, "queued") && s->ran && !s->quiet) {
            nmzci_prog_end(&s->line);
            nmzci_printf("  waiting again: out of GPU memory beside other jobs; it runs again when the GPU is free\n");
        } else if (state && !strcmp(state, "held") && !s->held) { /* a batch's job past the queue's limits */
            s->held = 1;
            if (!s->quiet) nmzci_printf("  held %s\n", nmzp_get_str(j, "waiting") ? nmzp_get_str(j, "waiting") : "for room in the queue");
        } else if (state && !strcmp(state, "queued") && s->held && !s->ran && !s->quiet) {
            nmzci_printf("  queued: it has its place in the queue now\n");
            s->held = 0;
        }
    } else if (!strcmp(event, "batch") && !s->quiet) { /* live, a few a second: the epoch running, and its phase */
        long long ep = 0;
        nmzp_get_int(j, "epoch", &ep);
        s->line.loss = num_or_nan(j, "loss");
        prog_train(&s->line, (int64_t)ep, j);
    } else if (!strcmp(event, "epoch") && !s->quiet) {
        nmz_epoch_info info;
        long long v;
        int b = 0;
        memset(&info, 0, sizeof info);
        info.epoch = nmzp_get_int(j, "epoch", &v) ? (int)v : 0;
        info.loss = num_or_nan(j, "loss");
        info.accuracy = num_or_nan(j, "accuracy");
        info.val_loss = num_or_nan(j, "val_loss");
        info.val_accuracy = num_or_nan(j, "val_accuracy");
        info.psnr = num_or_nan(j, "psnr");
        info.val_psnr = num_or_nan(j, "val_psnr");
        info.learning_rate = (float)num_or_nan(j, "learning_rate");
        info.clipped_batches = nmzp_get_int(j, "clipped_batches", &v) ? v : 0;
        if (nmzp_get_bool(j, "improved", &b)) info.improved = b;
        if (nmzp_get_bool(j, "measured_in_training", &b)) info.measured_in_training = b;
        s->has_val = s->line.has_val = !isnan(info.val_loss);
        { /* each output's AUC and accuracy on the validation split */
            const nmzp_val *au = nmzp_get(j, "val_auc"), *ac = nmzp_get(j, "val_output_accuracy");
            size_t q;
            if (au && au->n && au->n > s->ev_cap) { /* (every output: they were 64 before) */
                double *g = au->n <= (size_t)INT_MAX && au->n <= SIZE_MAX / 2 / sizeof *g
                                ? realloc(s->ev_auc, 2 * au->n * sizeof *g) : NULL;
                if (g) {
                    s->ev_auc = g;
                    s->ev_acc = g + au->n;
                    s->ev_cap = au->n;
                }
            }
            if (au && au->n && au->n <= s->ev_cap) {
                info.n_val_auc = (int64_t)au->n;
                for (q = 0; q < (size_t)info.n_val_auc; q++) {
                    double av = NAN, cv = NAN;
                    s->ev_auc[q] = nmzp_num(au->items[q], &av) ? av : NAN;
                    s->ev_acc[q] = ac && q < ac->n && nmzp_num(ac->items[q], &cv) ? cv : NAN;
                }
                info.val_auc = s->ev_auc;
                info.val_output_accuracy = ac ? s->ev_acc : NULL;
            }
        }
        { /* (round 6a, val-per-file) each validation file's loss and accuracy */
            const nmzp_val *vl = nmzp_get(j, "val_losses"), *va = nmzp_get(j, "val_accuracies");
            size_t q;
            if (vl && vl->type == NMZP_ARRAY && vl->n && vl->n > s->ev_vcap) {
                double *g = vl->n <= (size_t)INT_MAX && vl->n <= SIZE_MAX / 2 / sizeof *g
                                ? realloc(s->ev_vl, 2 * vl->n * sizeof *g) : NULL;
                if (g) {
                    s->ev_vl = g;
                    s->ev_va = g + vl->n;
                    s->ev_vcap = vl->n;
                }
            }
            if (vl && vl->type == NMZP_ARRAY && vl->n && vl->n <= s->ev_vcap) {
                info.n_val_parts = (int)vl->n;
                for (q = 0; q < vl->n; q++) {
                    double a = NAN, c = NAN;
                    s->ev_vl[q] = nmzp_num(vl->items[q], &a) ? a : NAN;
                    s->ev_va[q] = va && va->type == NMZP_ARRAY && q < va->n && nmzp_num(va->items[q], &c) ? c : NAN;
                }
                info.val_part_loss = s->ev_vl;
                info.val_part_accuracy = s->ev_va;
            }
        }
        nmzci_keep_output_metrics(&info, &s->kept);
        nmzci_keep_val_parts(&info, &s->vparts);
        nmzci_json_epoch(&info);
        nmzci_prog_epoch(&s->line, &info);
    }
    if (!strcmp(event, "note") && nmzp_get_str(j, "note")) { /* (round 5e) the server's note, as written: training */
        nmzci_prog_end(&s->line);                              /* from a weights-only version, say */
        nmzci_eprintf("note: %s\n", nmzp_get_str(j, "note"));
    }
    if (!strcmp(event, "sample") && s->sample && !nmzci_json_enabled()) { /* --sample */
        const nmzp_val *tx = nmzp_get(j, "text");
        long long ep = 0;
        if (tx && (tx->type == NMZP_STR || tx->type == NMZP_BIN)) { /* its bytes, a zero byte too (round 6c) */
            nmzp_get_int(j, "epoch", &ep);
            nmzci_printf("  sample after epoch %lld: %s", ep, s->sample);
            nmzci_fwrite_out(tx->s ? tx->s : "", 1, tx->s ? tx->len : 0);
            nmzci_printf("\n");
            nmzci_flush(NMZC_OUT);
        }
    }
    if (!strcmp(event, "epoch")) { /* the server's collapse warnings, each once, as local training says them */
        const nmzp_val *wa = nmzp_get(j, "warnings");
        size_t q;
        for (q = 0; wa && q < wa->n; q++) {
            const nmzp_val *x = wa->items[q];
            const char *code = nmzp_get_str(x, "code");
            int bit = !code ? 0 : !strcmp(code, "dead_units") ? 1 : !strcmp(code, "constant_output") ? 2
                                                                  : !strcmp(code, "large_preactivation") ? 4 : 0;
            double v = 0;
            if (!bit || (s->warned & bit)) continue;
            s->warned |= bit;
            nmzp_get_num(x, "value", &v);
            nmzci_prog_end(&s->line);
            {
                long long a = 0, b = 0, layer = 0, ep = 0;
                nmzp_get_int(x, "units", &a);
                nmzp_get_int(x, "relu_units", &b);
                nmzp_get_int(x, "layer", &layer);
                nmzp_get_int(x, "epoch", &ep);
                nmzci_warn_collapse(bit, a, b, (int)layer, v, (int)ep); /* (a layer's index, an epoch: ints) */
            }
        }
    }
    nmzci_flush(NMZC_OUT);
    return 0;
}

/* training options without a value (the rest take one) */
static int takes_value(const char *opt) {
    static const char *const bare[] = {"--shuffle", "--no-shuffle", "--carry", "--no-carry", "--decay-all", NULL};
    int k;
    for (k = 0; bare[k]; k++)
        if (!strcmp(bare[k], opt)) return 0;
    return 1;
}

/* connected, so the WELCOME's capabilities are known; 0 = ok */
int nmzci_fetch_caps(nmzci_state *st) {
    nmzp_client *c = nmzci_remote_client(st);
    nmzp_error e = {0};
    if (!c) return 1;
    if (c->connected) return 0;
    if (nmzp_client_connect(c, &e) != 0) {
        nmzci_eprintf("error: %s: %s\n", nmzci_remote_where(st), nmzp_error_message(&e));
        nmzp_error_clear(&e);
        return 1;
    }
    nmzp_error_clear(&e);
    return 0;
}

/* the capabilities this program uses (PROTOCOL §16.1), the ones a server's configuration decides
 * (trace, server-paths, the users mode's) left out: what an older server lacks */
static const char *const k_known_caps[] = {
    "events",         "generate",         "f32",          "paging",          "heartbeat",         "settings",
    "retention",      "persistent-jobs",  "batches",      "datasets-nmzd",   "data-columns",      "data-windows",
    "train-datasets", "predict-jobs",     "importance-jobs", "gpu-release",  "jobs-delete",       "job-preparing",
    "upload-resume",  "importance-outputs", "data-windows-2", "train-curriculum", "model-queue",   "build-id",
    "gpu-driver",     "nmzd-f64",       "upload-zstd",    "generate-2",      "generate-stream",   "model-cache",
    "train-updates",  "job-phases",     "checkpoint-minutes", "train-plans", "train-accumulate", "train-resume",
    "train-sample",   "test-batch",       "model-copy",     "jobs-prune",      "importance-groups", "output-accuracy",
    "class-match",    "diffusion",        "datasets-delete-many", "delete-preview", /* (round 5e) */
    "split-messages", "tokenize",         "vocab-review",   "model-summary",   "batch-pause",       "project-info",
    "val-per-file",   "count-options",    /* (round 6a) */
    "predict-ids",    /* (round 6b) */
    "explore",        /* (round 6c) */
    "collections",    /* (round 6d) */
    "system-config",  /* (round 6e) */
    NULL};

char *nmzci_server_lacks(nmzci_state *st, int *count) {
    nmzp_client *c = nmzci_remote_client(st);
    nmzp_buf b;
    int k, n = 0;
    nmzp_buf_init(&b);
    if (c && c->connected)
        for (k = 0; k_known_caps[k]; k++)
            if (!nmzp_client_has(c, k_known_caps[k])) /* (every one: the list was cut at 600 bytes before) */
                nmzp_buf_printf(&b, "%s%s", n++ ? ", " : "", k_known_caps[k]);
    if (count) *count = n;
    if (b.oom) {
        nmzp_buf_free(&b);
        return NULL;
    }
    return b.data ? b.data : nmzci_strdup("");
}

/* the server's program and build, asked once (server.capabilities "build"); a server older
 * than build ids is named by its version alone */
const char *nmzci_server_build(nmzci_state *st) {
    nmzci_remote *rm = &st->remote;
    nmzp_client *c = nmzci_remote_client(st);
    if (!rm->server_build && c && c->connected) {
        req r;
        reply rp;
        const char *b = NULL;
        begin(&r, "server.capabilities");
        if (nmzci_remote_call(st, &r, &rp) == 0) b = nmzp_get_str(rp.v, "build");
        rm->server_build = nmzci_aprintf("%s %s, %s%s", c->server[0] ? c->server : "neuromz-server", c->server_version,
                                         b ? "build " : "build not reported (older than build ids)", b ? b : ""); /* (whole) */
        nmzci_reply_free(&rp);
    }
    return rm->server_build && rm->server_build[0] ? rm->server_build : "an unknown server";
}

/* the server can do it (a capability, PROTOCOL §16), or a clear error naming its build and what it lacks */
int nmzci_need_cap(nmzci_state *st, const char *cap, const char *what) {
    nmzp_client *c = nmzci_remote_client(st);
    if (c && c->connected && !nmzp_client_has(c, cap)) {
        char *lacks = nmzci_server_lacks(st, NULL);
        nmzci_eprintf("error: %s cannot do %s (no capability %s: it runs %s)\nhint: update the server, or use "
                        "--profile local%s%s\n",
                nmzci_remote_where(st), what, cap, nmzci_server_build(st), nmzci_verbose() ? "; it lacks: " : "",
                nmzci_verbose() ? NMZCI_S(lacks) : "");
        free(lacks);
        return 1;
    }
    return 0;
}

/* 1 when the server lacks CAP (nothing printed): a feature that is left out on an older server */
static int need_cap_quiet(nmzci_state *st, const char *cap) {
    nmzp_client *c = nmzci_remote_client(st);
    if (c && nmzci_fetch_caps(st)) return 1;
    return c && c->connected && !nmzp_client_has(c, cap);
}

void nmzci_remote_show_heading(nmzci_state *st) {
    const char *name = NMZCI_S(st->remote.model), *at = strchr(name, '@');
    size_t base = at ? (size_t)(at - name) : strlen(name);
    char *cursor = NULL;
    int n = 0, more = 0, self_wo = 0;
    if (at)
        nmzci_printf("Model %s (a saved version of %.*s, read-only) on %s in project %s, version %" PRId64 "\n", name, (int)base, name,
               nmzci_remote_where(st), nmzci_remote_project(st), st->remote.fetched);
    else
        nmzci_printf("Model %s on %s in project %s, version %" PRId64 "\n", name, nmzci_remote_where(st), nmzci_remote_project(st),
               st->remote.fetched);
    if (need_cap_quiet(st, "model-versions")) return; /* a server without saved versions */
    do { /* the saved versions: the models named NAME@LABEL */
        req r;
        reply rp;
        const nmzp_val *it;
        size_t i;
        begin(&r, "models.list");
        nmzp_mw_kint(&r.w, "limit", nmzci_page_size(st)); /* (client.conf's page_size, 1000: it was fixed) */
        if (cursor) nmzp_mw_kstr(&r.w, "cursor", cursor);
        if (nmzci_remote_call(st, &r, &rp)) {
            nmzci_reply_free(&rp);
            free(cursor);
            return; /* the model is shown without them */
        }
        it = nmzp_get(rp.v, "items");
        for (i = 0; it && i < it->n; i++) {
            const char *v = nmzp_get_str(it->items[i], "name");
            long long ver = 0;
            int wo = 0; /* (round 5e) kept with its weights only (weights-only-versions) */
            if (!v || strncmp(v, name, base) || v[base] != '@') continue;
            nmzp_get_int(it->items[i], "version", &ver);
            nmzp_get_bool(it->items[i], "weights_only", &wo);
            if (wo && !strcmp(v, name)) self_wo = 1;
            if (n < 12) nmzci_printf("%s%s (v%lld%s)", n ? ", " : "  saved versions  ", v, ver, wo ? ", weights only" : "");
            else more++;
            n++;
        }
        nmzci_set_cursor(&cursor, nmzp_get_str(rp.v, "next") ? nmzp_get_str(rp.v, "next") : "");
        nmzci_reply_free(&rp);
    } while (cursor);
    if (more) nmzci_printf(" and %d more (`models` lists them)", more);
    if (n) nmzci_printf("\n");
    else nmzci_printf("  saved versions  none (`train ... --as LABEL` saves one as %.*s@LABEL)\n", (int)base, name);
    if (self_wo) /* (round 5e) this version is kept without its optimizer's state */
        nmzci_printf("  optimizer       not kept: an older version keeps its weights only (generate, test, copy use it as "
                     "before; training from it starts the optimizer's state from zero)\n");
}

/* the columns and windows of a request (PROTOCOL §12.3) */
void nmzci_put_selection(nmzci_state *st, req *r, const nmzci_data_opts *d) {
    static const char *const st_names[] = {"none", "same", "diff"};
    nmzp_mw *w = &r->w;
    if (d->inputs) nmzp_mw_kstr(w, "inputs", d->inputs);
    if (d->targets) nmzp_mw_kstr(w, "targets", d->targets);
    if (d->resize) nmzp_mw_kbool(w, "resize", 1);
    if (d->noise > 0) nmzp_mw_kfloat(w, "noise", d->noise); /* an image-output model's noisy inputs */
    if (d->noise > 0 || d->diffusion) nmzp_mw_kint(w, "noise_seed", (long long)d->noise_seed); /* their draws, a diffusion model's */
    if (!d->windowed) return;
    nmzci_req_size(st, r, "--window", d->win.window); /* (an older server cannot read one past 2^31-1) */
    nmzci_req_size(st, r, "--stride", d->win.stride);
    nmzci_req_size(st, r, "--horizon", d->win.horizon);
    nmzp_mw_key(w, "window");
    nmzp_mw_map(w);
    nmzp_mw_kint(w, "size", d->win.window);
    nmzp_mw_kint(w, "stride", d->win.stride);
    nmzp_mw_kint(w, "horizon", d->win.horizon);
    nmzp_mw_kstr(w, "scale", nmz_wscale_name(d->win.scale));
    if (d->win.scale_columns) nmzp_mw_kstr(w, "scale_columns", d->win.scale_columns);
    if (d->win.scale_ref) nmzp_mw_kstr(w, "scale_ref", d->win.scale_ref);
    if (d->win.target_modes) nmzp_mw_kstr(w, "scale_targets", d->win.target_modes); /* M,M,... */
    else nmzp_mw_kstr(w, "scale_targets", st_names[d->win.scale_targets >= 0 && d->win.scale_targets <= 2 ? d->win.scale_targets : 0]);
    if (d->win.series) nmzp_mw_kstr(w, "series", d->win.series);
    if (d->win.has_range) {
        nmzp_mw_key(w, "scale_range");
        nmzp_mw_arr(w);
        nmzp_mw_float(w, d->win.range_lo);
        nmzp_mw_float(w, d->win.range_hi);
        nmzp_mw_end_arr(w);
    }
    if (d->win.scale_only) nmzp_mw_kstr(w, "scale_only", d->win.scale_only);
    if (d->win.rows) nmzp_mw_kstr(w, "rows", d->win.rows);
    if (d->val_rows) nmzp_mw_kstr(w, "val_rows", d->val_rows); /* the validation dataset's */
    nmzp_mw_end_map(w);
}

int nmzci_selection_caps(nmzci_state *st, const nmzci_data_opts *d) {
    if (nmzci_data_check(d)) return 1;
    if ((d->inputs || d->targets) && nmzci_need_cap(st, "data-columns", "--inputs/--targets")) return 1;
    if (d->windowed && nmzci_need_cap(st, "data-windows", "--window")) return 1;
    if (d->windowed && (d->win.has_range || d->win.scale_only || d->win.target_modes || d->win.rows) &&
        nmzci_need_cap(st, "data-windows-2", "--window-scale minmax:LO,HI, --scale-only, a --scale-targets mode per target or --window-rows"))
        return 1;
    if (d->val_rows && nmzci_need_cap(st, "val-window-rows", "--val-window-rows"))
        return 1;
    if (d->resize && nmzci_need_cap(st, "image-text", "--resize"))
        return 1;
    if (d->noise > 0 && nmzci_need_cap(st, "image-output", "--noise"))
        return 1;
    if (d->diffusion && nmzci_need_cap(st, "diffusion", "a diffusion model's data"))
        return 1;
    return 0;
}

void nmzci_keep_alive_arg(nmzci_state *st, nmzp_mw *w) {
    if (st->remote.keep_alive) nmzp_mw_kstr(w, "keep_alive", st->remote.keep_alive);
}

/* --queue-batch B: the job joins batch B */
static void job_extras(nmzci_state *st, nmzp_mw *w) {
    if (st->remote.queue_batch) nmzp_mw_kstr(w, "batch", st->remote.queue_batch);
    if (st->remote.tags) { /* --tag T: each whole, any number (an older server's limits: job_options) */
        const char *p = st->remote.tags;
        nmzp_mw_key(w, "tags");
        nmzp_mw_arr(w);
        while (*p) {
            const char *c = strchr(p, ',');
            size_t len = c ? (size_t)(c - p) : strlen(p);
            nmzp_mw_strn(w, p, len);
            p += len + (c ? 1 : 0);
        }
        nmzp_mw_end_arr(w);
    }
}


/* follow a job to its end on this connection (its progress lines unless quiet) */
/* A stop while the program follows a job (NMZC_STOP_DETACH): the job goes on on the server; the message says how
 * to follow it again. A terminal's program shows it and ends at once; through nmzc_request_stop the command
 * writes it and returns 130 */
static void detach_begin(nmzci_state *st, const char *jid) {
    char *m = nmzci_aprintf("\n(detached: job %s goes on on %s; `jobs wait %s` follows it again, `jobs show %s` tells "
                            "where it is)\n", jid, nmzci_remote_where(st), jid, jid); /* (whole: it was 300 bytes) */
    if (m) { /* (no memory: the one before, of another job) */
        free(CX->detach_msg);
        CX->detach_msg = m;
    }
    /* (within a wait that goes on, the inner part's: a stop asked for meanwhile stays asked) */
    if (CX->detach_depth++ == 0) nmzci_stoppable(NMZC_STOP_DETACH, 1, CX->detach_msg);
    else nmzci_stoppable_inner(NMZC_STOP_DETACH, 1, CX->detach_msg);
    if (st->remote.client) ((nmzp_client *)st->remote.client)->interrupt = nmzci_stop_flag();
}

static void detach_end(nmzci_state *st) {
    if (CX->detach_depth > 1) { /* (the wait around it goes on) */
        CX->detach_depth--;
        nmzci_stoppable_inner(NMZC_STOP_DETACH, 0, NULL);
        return;
    }
    CX->detach_depth = 0;
    nmzci_stoppable(NMZC_STOP_DETACH, 0, NULL);
    if (st->remote.client) ((nmzp_client *)st->remote.client)->interrupt = NULL;
}

/* stopped while it followed the job: the message, 1 (the command returns 130) */
static int detached_by_stop(void) {
    if (!nmzci_stopped()) return 0;
    if (CX->detach_msg) nmzci_fputs_err(CX->detach_msg);
    CX->stop_flag = 0;
    return 1;
}

/* a job's jobs.status: 0 with the reply, or 1 (the reply freed; the error is the caller's to report, or not) */
static int job_status(nmzci_state *st, const char *jid, reply *rp) {
    req r;
    begin(&r, "jobs.status");
    nmzp_mw_kstr(&r.w, "id", jid);
    if (nmzci_remote_call(st, &r, rp) == 0) return 0;
    nmzci_reply_free(rp);
    return 1;
}

static int job_ended(const char *state) {
    return !strcmp(state, "succeeded") || !strcmp(state, "failed") || !strcmp(state, "cancelled") ||
           !strcmp(state, "interrupted");
}

/* a job's state, from its status or an event of it, to the program (NMZC_EVENT_JOB) */
static void tell_job_state(const char *jid, const nmzp_val *v) {
    char *after = NULL;
    const char *waiting = nmzp_get_str(v, "waiting");
    if (!waiting && nmzp_get_str(v, "after")) after = nmzci_aprintf("after %s", nmzp_get_str(v, "after")); /* (whole) */
    nmzci_job_state(jid, nmzp_get_str(v, "state"), waiting ? waiting : after);
    free(after);
}

/* the progress line from a job's status, for every job type: while it waits, its state and why; while it
 * prepares, the time so far; a train's epoch, how far into it, its loss and validation loss; a predict's rows
 * and an importance's passes; and the job's time (the server's, so it is right however late the program came) */
static void draw_status(nmzci_prog *p, const nmzp_val *v) {
    const char *state = nmzp_get_str(v, "state"), *waiting = nmzp_get_str(v, "waiting");
    const char *type = nmzp_get_str(v, "type"), *unit = nmzp_get_str(v, "unit");
    const nmzp_val *pr = nmzp_get(v, "progress");
    char *text, *said;
    double el = 0;
    long long done = 0, total = 0;
    if (!state) return;
    if (!strcmp(state, "queued") || !strcmp(state, "held")) { /* (the server's words, whole) */
        if (nmzp_get_str(v, "after")) said = nmzci_aprintf("%s, after %s", state, nmzp_get_str(v, "after"));
        else said = nmzci_aprintf("%s%s%s", state, waiting ? ": " : "", waiting ? waiting : "");
        nmzci_prog_text(p, said ? said : state, 0);
        free(said);
        return;
    }
    if (!strcmp(state, "preparing") || !pr || pr->type != NMZP_MAP) {
        if (nmzp_get_num(v, "setup_s", &el)) p->t0 = nmzci_now() - el;
        nmzci_prog_text(p, "preparing: reading the model and the data", 1);
        return;
    }
    if (nmzp_get_num(pr, "elapsed_s", &el)) p->t0 = nmzci_now() - el;
    if (!type || !strcmp(type, "train")) {
        long long ep = 0, eps = 0, b = 0, bs = 0;
        nmzp_get_int(pr, "epoch", &ep);
        nmzp_get_int(pr, "epochs", &eps);
        nmzp_get_int(pr, "batch", &b);
        nmzp_get_int(pr, "batches", &bs);
        p->max_epochs = (int)eps;
        p->loss = num_or_nan(pr, "loss");
        p->val = num_or_nan(pr, "val_loss");
        /* "epoch" is the epochs done: the one running is the next (the line keeps it within the run, and never
         * moves back when the status catches an epoch's end before its phase) */
        if (nmzp_get_str(pr, "phase")) prog_train(p, (int64_t)ep + 1, pr);
        else if ((b > 0 && b < bs) || ep == 0) nmzci_prog_batch(p, (int64_t)ep + 1, b, bs); /* within the next */
        else nmzci_prog_phase(p, (int64_t)ep, "", 0, 0); /* at the end of one (an older server does not say more) */
        return;
    }
    nmzp_get_int(v, "done", &done);
    nmzp_get_int(v, "total", &total);
    if (total > 0) text = nmzci_aprintf("%s %lld/%lld %3d%%", unit ? unit : "done", done, total, (int)(100 * done / total));
    else text = nmzci_aprintf("%s %lld", unit ? unit : "done", done); /* (the server's unit, whole) */
    nmzci_prog_text(p, text ? text : "", 1);
    free(text);
}

/* jobs wait: on a terminal, the job's progress line from its status every second until it ends (then erased);
 * the end itself is follow_job's to read and report, as is an error of the status */
static int watch_job(nmzci_state *st, const char *jid) {
    nmzci_prog line;
    int stopped = 0;
    nmzci_prog_init(&line, 0, 1, 0, 0, 0);
    if (!line.tty) return 0;
    detach_begin(st, jid);
    for (;;) {
        reply rp;
        const char *state;
        int ended;
        if ((stopped = nmzci_stopped()) != 0 || job_status(st, jid, &rp)) break;
        state = nmzp_get_str(rp.v, "state");
        ended = !state || job_ended(state);
        tell_job_state(jid, rp.v);
        if (!ended) draw_status(&line, rp.v);
        nmzci_reply_free(&rp);
        if (ended) break;
        nmzci_sleep_ms(CX->poll_ms); /* client.conf's poll_ms (1000) */
    }
    detach_end(st);
    nmzci_prog_end(&line);
    (void)stopped;
    return detached_by_stop() ? 130 : 0; /* (also a stop that came during the last status) */
}

/* --detach: the program waits until the server has started the job or it failed (not for its work): while it
 * prepares (reads the model and the data), and a few seconds while it is queued with nothing ahead of it (about
 * to start). A job that waits for something the server names (a model's job ahead, a pause, the GPU, a limit),
 * or is held, is reported with the reason at once. A failure is printed at once with its reason, and the
 * command fails. */
#define STATE (state ? state : "queued")
static int print_detached(nmzci_state *st, const char *jid, const char *what, int has_output) {
    reply rp, last; /* last: the job's status when it was left (--json: the job object, as `jobs show` writes it) */
    int have_last = 0;
    char *state = NULL, *why = NULL, *err = NULL; /* (the server's words, whole; state NULL: "queued") */
    double t0 = nmzci_now();
    nmzci_prog line;
    nmzci_set_str(&st->remote.last_job, jid); /* for train --stages (without memory: none, and the stages say so) */
    nmzci_prog_init(&line, 0, 1, 0, 0, 0);
    detach_begin(st, jid);
    for (;;) {
        const char *s, *waiting;
        if (nmzci_stopped() || job_status(st, jid, &rp)) break; /* the job was accepted; what it does now `jobs show` tells */
        s = nmzp_get_str(rp.v, "state");
        waiting = nmzp_get_str(rp.v, "waiting");
        tell_job_state(jid, rp.v);
        free(state);
        state = s ? nmzci_strdup(s) : NULL;
        free(why);
        why = NULL;
        if (nmzp_get_str(rp.v, "after")) why = nmzci_aprintf(" (after %s)", nmzp_get_str(rp.v, "after"));
        else if (waiting) why = nmzci_aprintf(" (%s)", waiting);
        if (job_ended(STATE)) {
            const nmzp_val *e = nmzp_get(rp.v, "error");
            const char *msg = nmzp_get_str(e, "message"), *name = nmzp_get_str(e, "name");
            free(err);
            err = nmzci_strdup(msg ? msg : name ? name : "");
        }
        if (!(!strcmp(STATE, "preparing") || (!strcmp(STATE, "queued") && !waiting && nmzci_now() - t0 < CX->detach_wait_s))) {
            /* (client.conf's detach_wait_s, 5: how long a job queued with nothing ahead is waited for) */
            last = rp;
            have_last = 1;
            break;
        }
        draw_status(&line, rp.v);
        nmzci_reply_free(&rp);
        nmzci_sleep_ms(250);
    }
    detach_end(st);
    nmzci_prog_end(&line);
    if (st->remote.stage_unsaid) { /* (one stage of several: the run says them all, once) */
        if (have_last) nmzci_reply_free(&last);
    } else if (have_last) {
        nmzci_remote_json_val("job", last.v);
        nmzci_reply_free(&last);
    } else { /* (its status was not read: what is known of it) */
        nmzci_json_begin_obj("job");
        nmzci_json_str("id", jid);
        nmzci_json_str("state", STATE);
        nmzci_json_end_obj();
    }
    if (!st->remote.stage_unsaid) {
        nmzci_json_str("state", STATE);
        nmzci_json_bool("detached", 1);
        if (st->remote.queue_batch) nmzci_json_str("batch", st->remote.queue_batch);
    }
    if (job_ended(STATE) && strcmp(STATE, "succeeded")) {
        const char *e = err ? err : "";
        if (!st->remote.stage_unsaid) nmzci_json_str("error", e);
        nmzci_eprintf("error: job %s (%s) %s on %s%s%s\n", jid, what, STATE, nmzci_remote_where(st), e[0] ? ": " : "",
                e[0] ? nmzci_with_files(e) : "");
        free(state);
        free(why);
        free(err);
        return 1;
    }
    nmzci_printf("Job %s (%s) %s on %s%s%s%s; detached: `jobs wait %s` follows it to the end%s\n", jid, what,
           nmzci_job_state_phrase(STATE), nmzci_remote_where(st), st->remote.queue_batch ? ", in batch " : "",
           NMZCI_S(st->remote.queue_batch), why ? why : "", jid, has_output ? ", `jobs output ID --out FILE` then fetches its rows" : "");
    free(state);
    free(why);
    free(err);
    return 0;
}
#undef STATE

static int follow_job(nmzci_state *st, const char *jid, follow *s) {
    req r;
    nmzp_error e = {0};
    int st2;
    begin(&r, "jobs.subscribe");
    nmzp_mw_kstr(&r.w, "id", jid);
    nmzp_mw_end_map(&r.w);
    nmzci_timing("%s: subscribed", r.op);
    if (!s->line.t0) nmzci_prog_init(&s->line, s->max_epochs, s->every, s->has_val, s->ce, s->quiet);
    s->job = jid;
    detach_begin(st, jid); /* (before its first request: a Ctrl-C while it connects detaches too) */
    if (nmzci_job_state_wanted(jid)) { /* its state now: a subscription tells only what changes */
        reply now;
        if (!job_status(st, jid, &now)) tell_job_state(jid, now.v);
        nmzci_reply_free(&now);
    }
    /* (a stop that came meanwhile, its connecting too: the connection saw it once, so it is not subscribed) */
    st2 = nmzci_stopped() ? 0 : nmzp_call_events(nmzci_remote_client(st), &r.b, NULL, on_event, s, &e);
    detach_end(st);
    nmzp_buf_free(&r.b);
    nmzci_prog_end(&s->line);
    if (detached_by_stop()) {
        nmzp_error_clear(&e);
        return 130;
    }
    if (st2 != 0) {
        nmzci_eprintf("error: %s: the progress of job %s broke off: %s\nhint: the job goes on on the server; `jobs show %s` tells "
                "what became of it\n",
                nmzci_remote_where(st), jid, nmzp_error_message(&e), jid);
        nmzp_error_clear(&e);
        return 1;
    }
    nmzp_error_clear(&e);
    if (!s->ended) return nmzci_fail("the server ended the progress before the job finished%s", NULL);
    if (!strcmp(s->state, "cancelled") && !strcmp(s->type, "importance") && s->result.len) {
        nmzci_eprintf("note: job %s was cancelled on %s; it keeps the groups it finished\n", jid, nmzci_remote_where(st));
        return 0; /* its partial ranking is printed as a result */
    }
    if (strcmp(s->state, "succeeded")) {
        const char *m = nmzci_follow_err(s);
        nmzci_eprintf("error: job %s %s on %s%s%s\n", jid, s->state, nmzci_remote_where(st), m[0] ? ": " : "",
                m[0] ? nmzci_with_files(m) : ""); /* a cancel has no message */
        return 1;
    }
    return 0;
}

/* jobs.predict: every row's predictions as a job, the rows downloaded into path ("-" = stdout) */
static int predict_job_rest(nmzci_state *st, const char *jid, int with_targets, const char *path, follow *s);

int nmzci_predict_job(nmzci_state *st, const char *ds, const nmzci_data_opts *d, int with_targets, int64_t limit,
                       const char *path, follow *s) {
    req r;
    reply rp;
    char *jid; /* (the server's id, whole: it was jid[32]) */
    int done;
    memset(s, 0, sizeof *s); /* (the caller frees it, whatever happens) */
    if (nmzci_need_cap(st, "predict-jobs", with_targets ? "test --out" : "predict --data")) return 1;
    begin(&r, "jobs.predict");
    nmzp_mw_kstr(&r.w, "model", NMZCI_S(st->remote.model));
    nmzp_mw_kstr(&r.w, "dataset", ds);
    if (with_targets) nmzp_mw_kbool(&r.w, "with_targets", 1);
    if (limit > 0) {
        nmzci_req_size(st, &r, "--limit", limit);
        nmzp_mw_kint(&r.w, "limit", limit);
    }
    if (d->header >= 0) nmzp_mw_kbool(&r.w, "header", d->header);
    nmzci_put_selection(st, &r, d);
    nmzci_device_arg(st, &r.w);
    nmzci_keep_alive_arg(st, &r.w);
    job_extras(st, &r.w);
    if (nmzci_remote_call(st, &r, &rp) != 0) {
        int rc = nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp);
        return rc;
    }
    jid = nmzci_strdup(nmzp_get_str(rp.v, "id") ? nmzp_get_str(rp.v, "id") : "");
    if (jid) tell_job_state(jid, rp.v); /* (the first: a subscription tells only what changes) */
    nmzci_reply_free(&rp);
    if (!jid) return nmzci_fail("out of memory%s", "");
    done = predict_job_rest(st, jid, with_targets, path, s);
    s->job = NULL; /* (it was jid's) */
    free(jid);
    return done;
}

static int predict_job_rest(nmzci_state *st, const char *jid, int with_targets, const char *path, follow *s) {
    req r;
    reply rp;
    nmzp_buf data;
    FILE *f;
    s->quiet = 1;
    s->loss = s->acc = s->vloss = NAN;
    if (st->remote.detach) {
        s->detached = 1;
        return print_detached(st, jid, with_targets ? "test" : "predict", 1);
    }
    if (follow_job(st, jid, s)) return 1;
    nmzp_buf_init(&data);
    begin(&r, "jobs.output");
    nmzp_mw_kstr(&r.w, "id", jid);
    if (nmzci_remote_download(st, &r, &data, &rp) != 0) {
        int rc = nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp);
        nmzp_buf_free(&data);
        return rc;
    }
    nmzci_reply_free(&rp);
    if (!strcmp(path, "-")) { /* the output */
        nmzci_fwrite_out(data.data, 1, data.len);
        nmzci_flush(NMZC_OUT);
        nmzp_buf_free(&data);
        return 0;
    }
    f = nmzci_fopen(path, "wb");
    if (!f || fwrite(data.data, 1, data.len, f) != data.len) {
        if (f) fclose(f);
        nmzp_buf_free(&data);
        return nmzci_fail("cannot write %s", path);
    }
    if (fclose(f) != 0) {
        nmzp_buf_free(&data);
        return nmzci_fail("cannot write %s", path);
    }
    nmzp_buf_free(&data);
    return 0;
}

/* a --stages plan, when it is submitted: how many stages, the epochs of each, the validation (no question asked) */
static void stages_summary(nmzci_state *st, int n, char **files, const char *epochs, long long def_epochs, int n_vals,
                           const char *const *vals, const char *as) {
    char ep[120];
    if (nmzci_json_enabled()) return;
    if (epochs) ep[0] = '\0'; /* (--epochs' text, whole, below) */
    else if (def_epochs > 0)
        snprintf(ep, sizeof ep, "%lld epoch%s each (the model's setting; --epochs N sets it)", def_epochs,
                 def_epochs == 1 ? "" : "s");
    else snprintf(ep, sizeof ep, "the model's epochs each (--epochs N sets them)");
    nmzci_printf("Plan: %d stages on model %s%s%s%s, %s%s%s, each from the one before (%s ... %s)\n", n, as ? as : NMZCI_S(st->remote.model),
           as ? " (a copy of " : "", as ? NMZCI_S(st->remote.model) : "", as ? ")" : "", epochs ? epochs : ep,
           epochs ? (strcmp(epochs, "1") ? " epochs" : " epoch") : "", epochs ? " each" : "", files[0], files[n - 1]);
    if (n_vals == 1) nmzci_printf("  validation: %s, the same for every stage\n", vals[0]);
    else if (n_vals > 1) nmzci_printf("  validation: %d files (%s ...), the same for every stage\n", n_vals, vals[0]);
}

/* a server's plan (train-plans), as it made it: the stages, how the data was cut, the one schedule */
static void plan_summary(nmzci_state *st, const nmzp_val *pv, const char *epochs, long long def_epochs, int n_vals,
                         const char *const *vals) {
    const nmzp_val *items = nmzp_get(pv, "items"), *dss = nmzp_get(pv, "datasets");
    long long n = 0, mb = 0, rows = 0;
    const char *first = NULL, *last = NULL, *batch = nmzp_get_str(pv, "batch");
    char ep[120], sz[32];
    size_t k;
    if (nmzci_json_enabled()) return;
    nmzp_get_int(pv, "stages", &n);
    nmzp_get_int(pv, "split_mb", &mb);
    nmzp_get_int(pv, "split_rows", &rows);
    if (items && items->n) {
        first = nmzp_get_str(nmzp_at(items, 0), "label");
        last = nmzp_get_str(nmzp_at(items, items->n - 1), "label");
    }
    if (epochs) ep[0] = '\0'; /* (--epochs' text, whole, below) */
    else if (def_epochs > 0) snprintf(ep, sizeof ep, "%lld epoch%s each", def_epochs, def_epochs == 1 ? "" : "s");
    else snprintf(ep, sizeof ep, "the model's epochs each");
    nmzci_printf("Plan: %lld stages on model %s (versions %s ... %s), %s%s%s, each from the one before; one learning-rate "
           "schedule over all of them\n", n, NMZCI_S(st->remote.model), first ? first : "?", last ? last : "?", epochs ? epochs : ep,
           epochs ? (strcmp(epochs, "1") ? " epochs" : " epoch") : "", epochs ? " each" : "");
    for (k = 0; dss && k < dss->n; k++) { /* how each dataset was cut */
        const nmzp_val *d = nmzp_at(dss, k);
        long long b = 0, r = 0, parts = 1;
        nmzp_get_int(d, "bytes", &b);
        nmzp_get_int(d, "rows", &r);
        nmzp_get_int(d, "parts", &parts);
        if (parts > 1) {
            char per[32];
            nmzci_printf("  split: %s (%s", nmzp_get_str(d, "dataset"), nmzci_fmt_size(b, sz, sizeof sz));
            if (r > 0) nmzci_printf(", %lld rows", r);
            nmzci_printf(") into %lld parts of about %s", parts, nmzci_fmt_size(b / parts, per, sizeof per));
            nmzci_printf(" (the server's limits: %lld MiB%s", mb, rows > 0 && r > 0 ? ", " : "");
            if (rows > 0 && r > 0) nmzci_printf("%lld rows", rows);
            nmzci_printf(" a stage)\n");
        }
    }
    if (nmzp_get_str(pv, "cut") && !strcmp(nmzp_get_str(pv, "cut"), "per_stage")) /* (round 5e: split-on-demand) */
        for (k = 0; dss && k < dss->n; k++) {
            long long parts = 1;
            nmzp_get_int(nmzp_at(dss, k), "parts", &parts);
            if (parts > 1) {
                nmzci_printf("  parts: each cut when its stage starts and deleted when it ends (on the server's disk: "
                             "the dataset and one part)\n");
                break;
            }
        }
    if (dss && dss->n > 1) nmzci_printf("  data: %d datasets in this order\n", (int)dss->n);
    if (n_vals == 1) nmzci_printf("  validation: %s, the same for every stage\n", vals[0]);
    else if (n_vals > 1) nmzci_printf("  validation: %d files (%s ...), the same for every stage\n", n_vals, vals[0]);
    if (items && items->n)
        nmzci_printf("  jobs %s ... %s%s%s\n", nmzp_get_str(nmzp_at(items, 0), "job"),
               nmzp_get_str(nmzp_at(items, items->n - 1), "job"), batch ? ", batch " : "", batch ? batch : "");
}

/* the sizes of the training option at argv[i] (--batch, --seq-len, --warmup N), sent as the program spells them:
 * past 2^31-1 only to a server that reads them whole (PROTOCOL §4.5) */
static void train_sizes(nmzci_state *st, req *r, int argc, char **argv, int i) {
    nmz_train_opts o = nmz_train_defaults();
    unsigned mask = 0;
    int j = i;
    if (nmz_train_option(argc, argv, &j, &o, &mask) <= 0) { /* (not one; a wrong value: the server says so) */
        nmz_train_opts_free(&o);
        return;
    }
    nmzci_req_size(st, r, argv[i], o.batch_size); /* (the defaults are small: only the option's own value counts) */
    nmzci_req_size(st, r, argv[i], o.seq_len);
    nmzci_req_size(st, r, argv[i], o.warmup_steps);
    nmz_train_opts_free(&o); /* (a --lr-steps's lists: the options own them since the library's 2.3.0) */
}

static int r_train(nmzci_state *st, int argc, char **argv) {
    const char *val = NULL, *device = nmzci_server_device(st), *norm_from = NULL, *groups = NULL;
    const char **vals = NULL; /* every --val-file, joined by the server (any number; a server before no-fixed-limits:
                               * at most 64, PROTOCOL §12.4 validations) */
    int n_vals = 0;
    const char *ds = NULL, **vds = NULL, *nfds = NULL, **names = NULL; /* (the context's: whole) */
    char *jid = NULL, **specs = NULL, **files = NULL; /* (jid: the server's id, whole: it was jid[32]) */
    int64_t limit = 0;
    int64_t every = 0;
    long long seed = -1;
    int i, k, header = -1, quiet = 0, rc = 1, kind, ce, n_specs = 0, n_files = 0, shuffle_files = 0, stages = 0;
    int no_split = 0, plans = 0, split = 0; /* a server's plans (train-plans): the data cut to fit, by default */
    const char *sample = NULL;              /* --sample TEXT: the model's continuation of it after each epoch */
    int64_t sample_length = 0;
    int64_t health_rows = 0; /* (round 6a) --health-rows N: the rows of the collapse checks (0: the server's, 256) */
    const char *as = NULL;     /* --as NAME: a copy of the model, named NAME, is trained (and current from then on) */
    const char *label = NULL;  /* --label LABEL: the result also as the read-only version MODEL@LABEL */
    const char *ckpt = NULL;   /* --checkpoint-every N (epochs) or 30m, 2h */
    const char *epochs = NULL; /* --epochs N, for the --stages plan's summary */
    long long def_epochs = 0;  /* the model's own epochs (its training settings) */
    int64_t shuffle_from = 0;
    req r;
    reply info, rp;
    follow s;
    nmzci_data_opts d;
    memset(&s, 0, sizeof s);
    nmzci_data_defaults(&d);
    if (!nmzci_need_model(st) || nmzci_model_info(st, &info)) return 1;
    kind = nmzci_data_kind(&info);
    ce = nmzci_cross_entropy(&info);
    d.diffusion = nmzci_is_diffusion(&info);
    nmzp_get_int(nmzp_get(info.v, "config"), "epochs", &def_epochs);
    nmzci_reply_free(&info);
    if (!(specs = calloc((size_t)argc + 1, sizeof *specs)) || !(vals = calloc((size_t)argc + 1, sizeof *vals))) {
        free(specs);
        return nmzci_fail("out of memory%s", NULL);
    }
    begin(&r, "jobs.train");
    nmzp_mw_key(&r.w, "args"); /* the training options as the program spells them: the server parses them the same way */
    nmzp_mw_arr(&r.w);
    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        int dr = nmzci_is_option(a) ? nmzci_data_option(argc, argv, &i, &d) : 0;
        if (dr < 0) {
            nmzp_buf_free(&r.b);
            free(specs);
            free((void *)vals);
            return 1;
        }
        if (dr) continue;
        if (!strcmp(a, "--shuffle-files")) shuffle_files = 1;
        else if (!strcmp(a, "--stages")) stages = 1; /* one job per file, in order */
        else if (!strcmp(a, "--no-split")) no_split = 1; /* the data as it is, in one job (a server's plans) */
        else if (!strcmp(a, "--sample")) {
            if (!(sample = nmzci_opt_value(argc, argv, &i))) {
                nmzp_buf_free(&r.b);
                free(specs);
                free((void *)vals);
                return 1;
            }
        } else if (!strcmp(a, "--sample-length")) {
            const char *v = nmzci_opt_value(argc, argv, &i);
            if (!v || !nmzci_parse_int(v, 1, INT64_MAX, &sample_length)) { /* (any; a server before no-fixed-limits:
                                                                                * at most 4000, below) */
                nmzp_buf_free(&r.b);
                free(specs);
                free((void *)vals);
                return v ? nmzci_fail("--sample-length needs a positive number of characters, got '%s'", v) : 1;
            }
        }
        else if (!strcmp(a, "--health-rows")) {
            const char *v = nmzci_opt_value(argc, argv, &i);
            if (!v || !nmzci_parse_int(v, 1, INT64_MAX, &health_rows)) {
                nmzp_buf_free(&r.b);
                free(specs);
                free((void *)vals);
                return v ? nmzci_fail("--health-rows takes a number of rows, 1 or more, got '%s'", v) : 1;
            }
        }
        else if (!strcmp(a, "--as") && i + 1 < argc) as = argv[++i]; /* a new model: the trained copy */
        else if (!strcmp(a, "--label") && i + 1 < argc) label = argv[++i]; /* a saved version, MODEL@LABEL */
        else if (!strcmp(a, "--checkpoint-every") && i + 1 < argc) ckpt = argv[++i];
        else if (!strcmp(a, "--shuffle-files-from") && i + 1 < argc) shuffle_from = atoll(argv[++i]);
        else if (!strcmp(a, "--seed") && i + 1 < argc) seed = atoll(argv[++i]);
        else if (!strcmp(a, "--normalize-from") && i + 1 < argc) norm_from = argv[++i];
        else if (!strcmp(a, "--normalize-groups") && i + 1 < argc) groups = argv[++i];
        else if (!strcmp(a, "--limit") && i + 1 < argc) limit = atoll(argv[++i]); /* (64-bit: a long is 32 on Windows) */
        else if (!strcmp(a, "--val-file") && i + 1 < argc) val = vals[n_vals++] = argv[++i];
        else if (!strcmp(a, "--header") || !strcmp(a, "--no-header")) header = !strcmp(a, "--header");
        else if (!strcmp(a, "--quiet")) quiet = 1;
        else if (!strcmp(a, "--every") && i + 1 < argc) every = atoll(argv[++i]);
        else if ((!strcmp(a, "--device") && i + 1 < argc) || !strncmp(a, "--device=", 9)) device = a[8] == '=' ? a + 9 : argv[++i];
        else if (nmzci_is_option(a)) {
            if (!strcmp(a, "--epochs") && i + 1 < argc) epochs = argv[i + 1];
            train_sizes(st, &r, argc, argv, i); /* --batch, --seq-len, --warmup past 2^31-1: a server that reads them */
            nmzp_mw_str(&r.w, a);
            if (takes_value(a) && i + 1 < argc) nmzp_mw_str(&r.w, argv[++i]); /* its value */
        } else {
            specs[n_specs++] = (char *)a;
        }
    }
    nmzp_mw_end_arr(&r.w);
    d.header = header;
    if (d.val_rows && !val) { /* as locally */
        nmzp_buf_free(&r.b);
        free(specs);
        free((void *)vals);
        return nmzci_fail("--val-window-rows is for the validation file: give it with --val-file FILE (it may be the same "
                        "file)%s",
                        NULL);
    }
    if (!n_specs) {
        nmzp_buf_free(&r.b);
        free(specs);
        free((void *)vals);
        return nmzci_fail("usage: train DATA... [options]   DATA = FILE.csv, FILE.nmzd, a glob, @LIST, a text file, mnist, or "
                        "an IDX images file%s", NULL);
    }
    if (sample_length && !sample) {
        nmzp_buf_free(&r.b);
        free(specs);
        free((void *)vals);
        return nmzci_fail("--sample-length goes with --sample TEXT (the text it continues)%s", NULL);
    }
    if (nmzci_remote_client(st) && nmzci_fetch_caps(st)) goto fail;
    if (sample_length > CLI_SAMPLE_MAX) { /* (a server before no-fixed-limits: 1 to 4000 characters) */
        char *what = nmzci_aprintf("--sample-length %" PRId64, sample_length);
        int bad = nmzci_old_limit(st, what ? what : "--sample-length", sample_length, CLI_SAMPLE_MAX,
                                  "a sample of at most 4000 characters");
        free(what);
        if (bad) goto fail;
    }
    plans = !need_cap_quiet(st, "train-plans");
    split = plans && !no_split && limit <= 0; /* (--limit: the first rows, not cut) */
    if (stages && !plans) { /* an older server: one job per file, in order, queued behind each other; then followed */
        char **av = NULL, **ids = NULL, *stage = NULL; /* ids: the stages' jobs, whole (they were ids[][32]) */
        int n = 0, j, ok = 1, detach = st->remote.detach, na;
        if (nmzci_expand_files(n_specs, specs, &files, &n_files)) goto fail;
        if (n_files < 2) { /* (any number: 64 at most before) */
            nmzci_fail("--stages takes 2 or more files: one training job each, in order%s", NULL);
            goto fail;
        }
        if (label) { /* one label per stage */
            int commas = 0;
            for (i = 0; label[i]; i++) commas += label[i] == ',';
            if (commas + 1 != n_files) {
                char m[160];
                snprintf(m, sizeof m, "%d file(s), so %d label(s)", n_files, n_files);
                nmzci_fail("--label with --stages names each stage's version, comma-separated: %s (without --label they "
                         "are stage1, stage2, ...)", m);
                goto fail;
            }
        }
        if (as && ((nmzci_remote_client(st) && nmzci_fetch_caps(st)) || nmzci_need_cap(st, "train-updates", "--as")))
            goto fail; /* refused before any stage is queued */
        stages_summary(st, n_files, files, epochs, def_epochs, n_vals, vals, as);
        if (!(av = calloc((size_t)argc + 6, sizeof *av)) || !(ids = calloc((size_t)n_files, sizeof *ids))) {
            free(av);
            goto fail;
        }
        st->remote.detach = 1;
        for (k = 0; k < n_files && ok; k++) {
            na = 0;
            av[na++] = argv[0];
            av[na++] = files[k];
            for (i = 1; i < argc; i++) {
                int spec = 0;
                for (j = 0; j < n_specs; j++) spec |= argv[i] == specs[j];
                if ((!strcmp(argv[i], "--as") || !strcmp(argv[i], "--label")) && i + 1 < argc) {
                    i++;
                    continue;
                }
                if (!spec && strcmp(argv[i], "--stages")) av[na++] = argv[i];
            }
            if (as && k == 0) { /* the first stage trains the copy; it is the current model then, for the others */
                av[na++] = "--as";
                av[na++] = (char *)as;
            }
            if (label) { /* the k-th label */
                const char *p = label;
                int c = 0;
                while (c < k && (p = strchr(p, ',')) != NULL) p++, c++;
                free(stage);
                stage = nmzci_aprintf("%.*s", (int)strcspn(p, ","), p); /* (whole: r_train checks it) */
            } else {
                free(stage);
                stage = nmzci_aprintf("stage%d", k + 1); /* each stage's result, MODEL@stageK */
            }
            if (!stage) {
                nmzci_fail("out of memory%s", "");
                ok = 0;
                break;
            }
            if (label || !need_cap_quiet(st, "model-versions")) { /* (an older server: no versions) */
                av[na++] = "--label";
                av[na++] = stage;
            }
            free(st->remote.last_job);
            st->remote.last_job = NULL;
            st->remote.stage_unsaid = !(detach && k == n_files - 1); /* (detached: the last one is said, as a plan's) */
            if (r_train(st, na, av) || !NMZCI_S(st->remote.last_job)[0]) ok = 0;
            else { /* (taken over) */
                ids[n++] = st->remote.last_job;
                st->remote.last_job = NULL;
            }
            st->remote.stage_unsaid = 0;
        }
        st->remote.detach = detach;
        free(stage);
        nmzci_json_begin_arr("jobs"); /* the stages' ids, as a plan's (once in the step) */
        for (j = 0; j < n; j++) nmzci_json_str(NULL, ids[j]);
        nmzci_json_end_arr();
        free(av);
        nmzp_buf_free(&r.b);
        if (!ok || detach) {
            if (!ok && n) nmzci_eprintf("(the stages before it were submitted: `status %s` shows them)\n", NMZCI_S(st->remote.model));
            rc = !ok;
            for (j = 0; j < n; j++) free(ids[j]);
            free(ids);
            goto out;
        }
        {
            char **pids = calloc((size_t)n + 1, sizeof *pids);
            for (j = 0; pids && j < n; j++) pids[j] = ids[j];
            rc = !pids ? nmzci_fail("out of memory%s", "") : nmzci_remote_jobs_wait(st, n, pids, 0) ? 1 : 0; /* (`jobs` is the ids already) */
            free(pids);
        }
        for (j = 0; j < n; j++) free(ids[j]);
        free(ids);
        goto out;
    }
    if (ckpt) { /* MODEL@checkpoint every N epochs, or every N minutes (within an epoch too) */
        int64_t ep, mins;
        if (nmzci_checkpoint_arg(ckpt, &ep, &mins)) goto fail;
        if ((nmzci_remote_client(st) && nmzci_fetch_caps(st)) ||
            nmzci_need_cap(st, ep >= 0 ? "job-metrics" : "checkpoint-minutes", "--checkpoint-every"))
            goto fail;
        if (ep > 100000 || mins > 100000) { /* a server before no-fixed-limits: checkpoint_every and
                                             * checkpoint_minutes of 0..100000 (PROTOCOL §12.4); a newer one: any */
            char *what = nmzci_aprintf("--checkpoint-every %s", ckpt);
            int bad = nmzci_old_limit(st, what ? what : "--checkpoint-every", ep > mins ? ep : mins, 100000,
                                      ep >= 0 ? "a checkpoint every 100000 epochs at most" : "a checkpoint every 100000 minutes at most");
            free(what);
            if (bad) goto fail;
        }
        if (ep >= 0) nmzp_mw_kint(&r.w, "checkpoint_every", ep);
        else nmzp_mw_kint(&r.w, "checkpoint_minutes", mins);
    }
    if (as) {
        if (!nmzp_name_valid(as) || strchr(as, '@')) {
            nmzci_fail("--as NAME: the new model's name (letters, digits, . _ -), not '%s'", as);
            goto fail;
        }
        if (nmzci_old_name(st, "--as", as)) goto fail; /* (a server before no-fixed-limits: at most 64) */
        if ((nmzci_remote_client(st) && nmzci_fetch_caps(st)) || nmzci_need_cap(st, "train-updates", "--as")) goto fail;
        nmzp_mw_kstr(&r.w, "output_model", as);
    }
    if (label) { /* one: the version the run saves (a plan's: its last stage's); with commas: each stage's, in order */
        const char *p = label;
        int many = strchr(label, ',') != NULL;
        if ((nmzci_remote_client(st) && nmzci_fetch_caps(st)) || nmzci_need_cap(st, "model-versions", "--label")) goto fail;
        if (many && !(plans && stages)) {
            nmzci_fail("--label with commas names each stage's version: give --stages too%s", NULL);
            goto fail;
        }
        if (many) {
            nmzp_mw_key(&r.w, "labels");
            nmzp_mw_arr(&r.w);
        }
        for (;;) {
            size_t len = strcspn(p, ",");
            char *one = nmzci_aprintf("%.*s", (int)len, p); /* (whole, in the message too: it was cut at 63) */
            if (!one) {
                nmzci_fail("out of memory%s", "");
                goto fail;
            }
            if (!nmzp_name_valid(one)) { /* (of any length; a server before no-fixed-limits: below) */
                nmzci_fail("--label LABEL: the version's label is a name (letters, digits, . _ -), not '%s'", one);
                free(one);
                goto fail;
            }
            { /* a server before no-fixed-limits: a label of at most 24 characters, MODEL@LABEL of at most 64 */
                const char *of = as ? as : NMZCI_S(st->remote.model);
                char *what = nmzci_aprintf("--label '%s' has %zu characters", one, len);
                int bad = nmzci_old_limit(st, what ? what : "--label", (long long)len, NMZCI_OLD_LABEL_MAX,
                                          "a version's label of at most 24 characters");
                free(what);
                if (!bad) {
                    what = nmzci_aprintf("the version %s@%s has %zu characters", of, one, strlen(of) + 1 + len);
                    bad = nmzci_old_limit(st, what ? what : "--label", (long long)(strlen(of) + 1 + len), NMZCI_OLD_NAME_MAX,
                                          "a model's name, @ and the label, at most 64 characters");
                    free(what);
                }
                if (bad) {
                    free(one);
                    goto fail;
                }
            }
            if (many) nmzp_mw_str(&r.w, one);
            else nmzp_mw_kstr(&r.w, "as", one);
            free(one);
            if (!p[len]) break;
            p += len + 1;
        }
        if (many) nmzp_mw_end_arr(&r.w);
    }
    if (stages || split) { /* a plan: the server makes its stages (and cuts the data that does not fit in one) */
        nmzp_mw_kbool(&r.w, "stages", stages);
        nmzp_mw_kbool(&r.w, "split", split);
    }
    if (health_rows > 0) {
        if (nmzci_need_cap(st, "count-options", "--health-rows")) goto fail;
        nmzci_req_size(st, &r, "--health-rows", health_rows);
        nmzp_mw_kint(&r.w, "health_rows", health_rows);
    }
    if (sample) {
        if (nmzci_need_cap(st, "train-sample", "--sample")) goto fail;
        nmzp_mw_kstr(&r.w, "sample", sample);
        if (sample_length > 0) nmzp_mw_kint(&r.w, "sample_length", sample_length);
    }
    if (nmzci_expand_files(n_specs, specs, &files, &n_files) || nmzci_selection_caps(st, &d) ||
        ((n_files > 1 || shuffle_files || norm_from || groups) && nmzci_need_cap(st, "train-datasets", "several files, "
                                                                           "--shuffle-files, --normalize-from")) ||
        (shuffle_from > 0 && nmzci_need_cap(st, "train-curriculum", "--shuffle-files-from")) ||
        !(names = calloc((size_t)n_files, sizeof *names)))
        goto fail;
    for (k = 0; k < n_files; k++)
        if (nmzci_remote_data(st, files[k], 0, kind, &names[k])) goto fail;
    ds = names[0];
    if (n_vals > 1 && nmzci_need_cap(st, "train-validations", "several --val-file")) goto fail;
    if (n_vals > NMZCI_OLD_VALIDATIONS) { /* (a server before no-fixed-limits: 1 to 64 validation datasets) */
        char *what = nmzci_aprintf("--val-file: %d files", n_vals);
        int bad = nmzci_old_limit(st, what ? what : "--val-file", n_vals, NMZCI_OLD_VALIDATIONS,
                                  "at most 64 validation files on a job");
        free(what);
        if (bad) goto fail;
    }
    if (n_vals && !(vds = calloc((size_t)n_vals, sizeof *vds))) goto fail;
    for (k = 0; k < n_vals; k++)
        if (nmzci_remote_data(st, vals[k], 0, kind, &vds[k])) goto fail;
    if (norm_from && nmzci_remote_data(st, norm_from, 0, kind, &nfds)) goto fail;
    nmzp_mw_kstr(&r.w, "model", NMZCI_S(st->remote.model));
    if (n_files == 1) {
        nmzp_mw_kstr(&r.w, "dataset", ds);
    } else {
        nmzp_mw_key(&r.w, "datasets");
        nmzp_mw_arr(&r.w);
        for (k = 0; k < n_files; k++) nmzp_mw_str(&r.w, names[k]);
        nmzp_mw_end_arr(&r.w);
    }
    if (shuffle_files) nmzp_mw_kbool(&r.w, "shuffle_files", 1);
    if (shuffle_from > 0) nmzp_mw_kint(&r.w, "shuffle_files_from", shuffle_from); /* a curriculum */
    if (seed >= 0) nmzp_mw_kint(&r.w, "seed", seed);
    d.noise_seed = seed >= 0 ? (uint64_t)seed : 1; /* --noise's (a diffusion model's) draws: as a local run's */
    if (norm_from) nmzp_mw_kstr(&r.w, "normalize_from", nfds);
    if (groups) nmzp_mw_kstr(&r.w, "normalize_groups", groups);
    nmzci_put_selection(st, &r, &d);
    nmzci_keep_alive_arg(st, &r.w);
    if (n_vals == 1) nmzp_mw_kstr(&r.w, "validation", vds[0]);
    if (n_vals > 1) { /* the server joins them in order */
        nmzp_mw_key(&r.w, "validations");
        nmzp_mw_arr(&r.w);
        for (k = 0; k < n_vals; k++) nmzp_mw_str(&r.w, vds[k]);
        nmzp_mw_end_arr(&r.w);
    }
    if (device) nmzp_mw_kstr(&r.w, "device", device);
    if (st->remote.save) nmzp_mw_kstr(&r.w, "save", st->remote.save);
    if (limit > 0) {
        nmzci_req_size(st, &r, "--limit", limit);
        nmzp_mw_kint(&r.w, "limit", limit);
    }
    if (header >= 0) nmzp_mw_kbool(&r.w, "header", header);
    gpu_driver_arg(st, &r.w);
    job_extras(st, &r.w);
    if (nmzci_remote_call(st, &r, &rp) != 0) {
        rc = nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp);
        goto out;
    }
    if (nmzp_get(rp.v, "plan")) { /* a plan: one stage is one job, as without; more are followed together */
        const nmzp_val *jv = nmzp_get(rp.v, "jobs"), *pv = nmzp_get(rp.v, "plan");
        int n = jv && jv->type == NMZP_ARRAY ? (int)jv->n : 0;
        if (n > 1) {
            char **pids = calloc((size_t)n, sizeof *pids);
            int q, ok = pids != NULL;
            plan_summary(st, pv, epochs, def_epochs, n_vals, vals);
            nmzci_json_begin_arr("jobs");
            for (q = 0; ok && q < n; q++) {
                const char *id = nmzp_get_str(nmzp_at(jv, (size_t)q), "id");
                ok = id && (pids[q] = nmzci_strdup(id)) != NULL;
                if (ok) nmzci_json_str(NULL, id);
            }
            nmzci_json_end_arr();
            if (as) { /* the first stage trains the copy: the current model from now on */
                (void)nmzci_set_str(&st->remote.model, as);
                st->remote.fetched = 0, st->remote_serial++;
            }
            nmzci_reply_free(&rp);
            if (!ok) rc = nmzci_fail("out of memory%s", NULL);
            else if (st->remote.detach) rc = print_detached(st, pids[n - 1], "train", 0);
            else rc = nmzci_remote_jobs_wait(st, n, pids, 0) ? 1 : 0; /* (`jobs` is the ids already) */
            for (q = 0; pids && q < n; q++) free(pids[q]);
            free(pids);
            goto out;
        }
        jid = nmzci_strdup(n == 1 && nmzp_get_str(nmzp_at(jv, 0), "id") ? nmzp_get_str(nmzp_at(jv, 0), "id") : "");
    } else {
        jid = nmzci_strdup(nmzp_get_str(rp.v, "id") ? nmzp_get_str(rp.v, "id") : "");
        if (jid) tell_job_state(jid, rp.v); /* (the first: a subscription tells only what changes) */
    }
    nmzci_reply_free(&rp);
    if (!jid) {
        nmzci_fail("out of memory%s", "");
        goto out;
    }
    if (as) { /* the copy is the current model from now on: it is the one trained */
        if (!nmzci_json_enabled()) nmzci_printf("Model %s: a copy of %s, trained by job %s\n", as, NMZCI_S(st->remote.model), jid);
        (void)nmzci_set_str(&st->remote.model, as);
        st->remote.fetched = 0, st->remote_serial++;
    }
    if (n_files == 1 && nmzci_verbose())
        nmzci_printf("Training model %s on %s: job %s, dataset %s%s%s\n", NMZCI_S(st->remote.model), nmzci_remote_where(st), jid, ds,
               device ? ", device " : "", device ? device : "");
    if (n_files > 1 && nmzci_verbose())
        nmzci_printf("Training model %s on %s: job %s, %d datasets (%s ... %s)%s%s%s\n", NMZCI_S(st->remote.model), nmzci_remote_where(st),
               jid, n_files, names[0], names[n_files - 1], shuffle_files ? ", a new order every epoch" : "",
               device ? ", device " : "", device ? device : "");
    if (st->remote.detach) {
        rc = print_detached(st, jid, "train", 0);
        goto out;
    }
    nmzci_json_str("job", jid);
    nmzci_flush(NMZC_OUT);
    memset(&s, 0, sizeof s);
    s.ce = ce;
    s.every = every > INT_MAX ? INT_MAX : every > 0 ? (int)every : 1;
    s.quiet = quiet;
    s.sample = sample;
    s.val_names = vals; /* (the files as given: their losses, one by one) */
    s.n_val_names = n_vals;
    s.job = jid;
    s.t0 = nmzci_now();
    s.loss = s.acc = s.vloss = s.vacc = s.psnr = s.vpsnr = NAN;
    nmzci_prog_init(&s.line, 0, s.every, 0, ce, quiet);
    /* the progress is pushed by the server on this connection (PROTOCOL §9) */
    begin(&r, "jobs.subscribe");
    nmzp_mw_kstr(&r.w, "id", jid);
    nmzp_mw_end_map(&r.w);
    nmzci_json_begin_arr("history");
    nmzci_timing("%s: subscribed", r.op);
    {
        nmzp_error e = {0};
        int st2;
        detach_begin(st, jid);
        st2 = nmzp_call_events(nmzci_remote_client(st), &r.b, NULL, on_event, &s, &e);
        detach_end(st);
        nmzp_buf_free(&r.b);
        nmzci_prog_end(&s.line);
        nmzci_json_end_arr();
        if (detached_by_stop()) {
            nmzp_error_clear(&e);
            rc = 130;
            goto out;
        }
        if (st2 != 0) {
            nmzci_eprintf("error: %s: the progress of job %s broke off: %s\nhint: the job goes on on the server; `jobs show %s` tells "
                "what became of it\n",
                    nmzci_remote_where(st), jid, nmzp_error_message(&e), jid);
            nmzp_error_clear(&e);
            goto out;
        }
        nmzp_error_clear(&e);
    }
    if (!s.ended) {
        nmzci_fail("the server ended the progress before the job finished%s", NULL);
        goto out;
    }
    if (!strcmp(s.state, "failed")) {
        nmzci_eprintf("error: training failed on %s: %s\n", nmzci_remote_where(st), nmzci_with_files(nmzci_follow_err(&s)));
        if (!strcmp(s.err_name, "out_of_memory")) nmzci_eprintf("  (try a smaller --batch)\n");
        goto out;
    }
    if (!s.has_early) /* an older server: patience stopped it when the run ended before its epochs */
        s.early = s.best > 0 && s.best < s.epochs && s.max_epochs > 0 && s.epochs < s.max_epochs;
    if (s.n_train > 0 && s.val_random) /* how many rows trained and validated */
        nmzci_printf("%lld %s: %lld train, %lld validate (taken at random; --val 0: all of them train)\n", s.n_train + s.n_val,
               n_files > 0 && nmzci_is_csv(files[0]) ? "rows" : "lines", s.n_train, s.n_val);
    { /* the same summary as locally */
        nmzci_train_end te;
        memset(&te, 0, sizeof te);
        te.cancelled = !strcmp(s.state, "cancelled");
        te.converged = s.converged;
        te.early = s.early;
        te.in_training = s.in_training;
        te.epochs = (int64_t)s.epochs;
        te.best = (int64_t)s.best;
        te.loss = s.loss;
        te.target = s.target;
        te.acc = s.acc;
        te.vloss = s.vloss;
        te.vacc = s.vacc;
        te.psnr = s.psnr;
        te.vpsnr = s.vpsnr;
        te.ce = ce;
        te.secs = s.secs >= 0 ? s.secs : nmzci_now() - s.t0;
        te.batch = s.batch;
        te.accumulate = (int)s.accumulate; /* (the library's: an int) */
        te.where = nmzci_remote_on(st, NULL);
        nmzci_print_train_summary(&te);
        nmzci_print_output_metrics(s.kept.auc, s.kept.acc, s.kept.n);
        nmzci_print_val_parts(s.val_names, s.n_val_names, &s.vparts); /* (round 6a: several validation files) */
    }
    if (s.peak > 0 && nmzci_verbose()) nmzci_printf("  GPU memory: %.*f MiB at most for this job's tensors (on the server)\n", s.peak < 10 ? 1 : 0, s.peak);
    st->remote.fetched = 0, st->remote_serial++;
    {
        nmz_train_result tr;
        memset(&tr, 0, sizeof tr);
        tr.epochs = (int)s.epochs;
        tr.loss = s.loss;
        tr.accuracy = s.acc;
        tr.val_loss = s.vloss;
        tr.val_accuracy = s.vacc;
        tr.psnr = s.psnr;
        tr.val_psnr = s.vpsnr;
        tr.best_epoch = (int)s.best;
        tr.converged = s.converged;
        tr.measured_in_training = s.in_training;
        tr.n_train = s.n_train;
        tr.n_val = s.n_val;
        tr.val_random = s.val_random;
        tr.norm_fit_rows = s.norm_fit_rows;
        nmzci_json_train(&tr, n_files, s.n_train + s.n_val); /* the server's counts (0 from an older one) */
    }
    rc = 0;
    goto out;
fail:
    nmzp_buf_free(&r.b);
out:
    nmzci_follow_free(&s);
    nmzci_free_files(files, n_files);
    free((void *)names);
    free(specs);
    free((void *)vals);
    free((void *)vds);
    free(jid);
    return rc;
}

/* -------------------------------------------------------------- trace */

/* one JSON line of the library's trace format back into an event, recorded */
static int record_line(nmz_trace_recorder *rec, const char *line, size_t n) {
    nmzp_json *j = nmzp_json_parse(line, n, 16, NULL, 0);
    const nmzp_json *sc, *it;
    nmz_trace_event ev;
    nmz_tensor t[NMZ_TRACE_MAX_ITEMS];
    const char *phase;
    double d;
    size_t i;
    int p, k = 0, ok = 1;
    if (!j) return -1;
    memset(&ev, 0, sizeof ev);
    memset(t, 0, sizeof t);
    phase = nmzp_json_get_str(j, "phase");
    for (p = 0; p <= NMZ_TRACE_UPDATE; p++)
        if (phase && !strcmp(phase, nmz_trace_phase_name((nmz_trace_phase)p))) ev.phase = (nmz_trace_phase)p;
    ev.step = nmzp_json_get_num(j, "step", &d) ? (int64_t)d : 0;
    ev.layer = nmzp_json_get_num(j, "layer", &d) ? (int)d : -1;
    ev.time_step = nmzp_json_get_num(j, "time_step", &d) ? (int64_t)d : -1;
    ev.layer_type = nmzp_json_get_str(j, "type") ? nmzp_json_get_str(j, "type") : "";
    ev.detail = nmzp_json_get_str(j, "detail") ? nmzp_json_get_str(j, "detail") : "";
    sc = nmzp_json_get(j, "scalars");
    for (i = 0; sc && i < sc->n && ev.n_scalars < NMZ_TRACE_MAX_SCALARS; i++) {
        ev.scalars[ev.n_scalars].name = sc->items[i]->key;
        ev.scalars[ev.n_scalars].value = nmzp_json_num(sc->items[i], &d) ? d : NAN;
        ev.n_scalars++;
    }
    it = nmzp_json_get(j, "items");
    for (i = 0; it && i < it->n && k < NMZ_TRACE_MAX_ITEMS && ok; i++) {
        const nmzp_json *shape = nmzp_json_get(it->items[i], "shape"), *data = nmzp_json_get(it->items[i], "data");
        int64_t sh[NMZ_MAX_RANK];
        int r, rank = shape && shape->n <= NMZ_MAX_RANK ? (int)shape->n : 0;
        size_t e;
        if (rank < 1 || rank > NMZ_MAX_RANK || !data) continue;
        for (r = 0; r < rank; r++) sh[r] = nmzp_json_num(shape->items[r], &d) ? (int64_t)d : 1;
        if (nmz_tensor_init(&t[k], rank, sh) != NMZ_OK || (size_t)t[k].size != data->n) {
            ok = 0;
            break;
        }
        for (e = 0; e < data->n; e++) t[k].data[e] = nmzp_json_num(data->items[e], &d) ? (float)d : NAN;
        ev.items[ev.n_items].name = it->items[i]->key;
        ev.items[ev.n_items].t = &t[k];
        ev.n_items++;
        k++;
    }
    if (ok) nmz_trace_recorder_fn(&ev, rec); /* the recorder copies the event */
    for (p = 0; p < k + 1 && p < NMZ_TRACE_MAX_ITEMS; p++) nmz_tensor_free(&t[p]);
    nmzp_json_free(j);
    return ok ? 0 : -1;
}

/* the sample of a trace, step or gradcheck request (PROTOCOL §12.6) into r: --text for a text model, --sample N
 * [--data SPEC], or X1 ... Xn --target T ...; xs and ts get the inputs and the target (what a trace file records) */
/* the sample a trace, a step or a gradcheck runs on, into the request; with xs and ts, what the trace file records as
 * its input and target: every number given (malloc'd into *xs and *ts, to free; they were cut at 4096 before) */
static int sample_req(nmzci_state *st, int argc, char **argv, req *r, const char *what, const char **text, float **xs,
                      int64_t *nx, float **ts, int64_t *nt) {
    const char *data = NULL;
    int64_t sample = 0;
    int i, targets = 0, seq = nmz_net_is_sequence(st->net);
    *text = NULL;
    *nx = *nt = 0;
    if (xs && ts) { /* (at most argc inputs; a target is a number or a class name's one-hot outputs) */
        size_t per = nmz_net_output_size(st->net) > 0 ? (size_t)nmz_net_output_size(st->net) : 1;
        *xs = malloc((size_t)argc * sizeof **xs + 1);
        *ts = (size_t)argc <= SIZE_MAX / sizeof **ts / per ? malloc((size_t)argc * per * sizeof **ts + 1) : NULL;
        if (!*xs || !*ts) return nmzci_fail("out of memory%s", "");
    }
    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--text") && i + 1 < argc) *text = argv[++i];
        else if (!strcmp(a, "--sample") && i + 1 < argc) sample = atoll(argv[++i]);
        else if (!strcmp(a, "--data") && i + 1 < argc) data = argv[++i];
        else if (!strcmp(a, "--target") || !strcmp(a, "-t")) targets = i;
        else if (nmzci_is_option(a) && i + 1 < argc && !nmzci_is_option(argv[i + 1])) i++; /* a view's or a step's option */
    }
    if (seq) {
        if (!*text) return nmzci_fail("a text model: %s --text \"some text\" (in remote mode)", what);
        nmzp_mw_kstr(&r->w, "text", *text);
    } else if (sample > 0) {
        const char *ds;
        if (nmzci_remote_data(st, data ? data : "mnist:test", 1, 0, &ds)) return 1;
        nmzp_mw_kstr(&r->w, "dataset", ds);
        nmzci_req_size(st, r, "--sample", sample - 1);
        nmzp_mw_kint(&r->w, "sample", sample - 1);
    } else {
        int stop = targets ? targets : argc;
        nmzp_mw_key(&r->w, "inputs");
        nmzp_mw_arr(&r->w);
        for (i = 1; i < stop; i++) {
            double d;
            if (nmzci_is_option(argv[i])) break;
            if (!nmzci_parse_double(argv[i], &d)) return nmzci_fail("X1 ... Xn --target T ...: '%s' is not a number", argv[i]);
            nmzp_mw_float(&r->w, d);
            if (xs) (*xs)[(*nx)++] = (float)d;
        }
        nmzp_mw_end_arr(&r->w);
        nmzp_mw_key(&r->w, "target");
        nmzp_mw_arr(&r->w);
        for (i = targets + 1; targets && i < argc && !nmzci_is_option(argv[i]); i++) {
            double d;
            if (nmzci_parse_double(argv[i], &d)) {
                nmzp_mw_float(&r->w, d);
                if (ts) (*ts)[(*nt)++] = (float)d;
            } else if (nmz_net_class_count(st->net) > 0) { /* a class name: one-hot */
                int64_t c, n = nmz_net_output_size(st->net), n_cls = nmz_net_class_count(st->net);
                for (c = 0; c < n; c++) {
                    const char *cn = c < n_cls ? nmz_net_class_name(st->net, (int)c) : NULL; /* (classes: an int) */
                    int hot = cn && !strcmp(cn, argv[i]);
                    nmzp_mw_float(&r->w, hot);
                    if (ts) (*ts)[(*nt)++] = (float)hot;
                }
            }
        }
        nmzp_mw_end_arr(&r->w);
    }
    return 0;
}

/* the server's JSON lines into a recorder */
static int lines_to_rec(const nmzp_buf *lines, nmz_trace_recorder *rec) {
    const char *p = lines->data;
    size_t left = lines->len;
    while (p && left) {
        const char *nl = memchr(p, '\n', left);
        size_t len = nl ? (size_t)(nl - p) : left;
        if (len && record_line(rec, p, len)) return nmzci_fail("the server's trace has a line this program cannot read%s", NULL);
        if (!nl) break;
        left -= len + 1;
        p = nl + 1;
    }
    return 0;
}

static int r_trace(nmzci_state *st, int argc, char **argv) {
    req r;
    reply rp;
    nmzp_buf lines;
    const char *text = NULL, *out_file = NULL;
    int i, rc = 1, full = nmzci_full(), seq;
    int64_t nx = 0, nt = 0;
    float *xs = NULL, *ts = NULL; /* what the trace file records as its input and target */
    nmz_trace_recorder *rec = NULL;
    print_opts po;
    if (!nmzci_need_model(st) || nmzci_fetch(st)) return 1; /* the model is needed here to print (vocabulary, layers) */
    seq = nmz_net_is_sequence(st->net);
    for (i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--out") && i + 1 < argc) out_file = argv[++i];
    begin(&r, "models.trace");
    nmzp_mw_kstr(&r.w, "name", NMZCI_S(st->remote.model));
    if (sample_req(st, argc, argv, &r, "trace", &text, &xs, &nx, &ts, &nt)) {
        nmzp_buf_free(&r.b);
        free(xs);
        free(ts);
        return 1;
    }
    nmzci_device_arg(st, &r.w);
    nmzp_buf_init(&lines);
    if (nmzci_remote_download(st, &r, &lines, &rp) != 0) { /* the library's JSON lines, carried as bytes */
        rc = nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp);
        nmzp_buf_free(&lines);
        free(xs);
        free(ts);
        return rc;
    }
    if (nmz_trace_recorder_create(&rec) != NMZ_OK) {
        nmzci_reply_free(&rp);
        nmzp_buf_free(&lines);
        free(xs);
        free(ts);
        return nmzci_lib_fail("trace");
    }
    if (lines_to_rec(&lines, rec)) goto out;
    { /* the loss of the pass, for --json */
        size_t k;
        double L;
        for (k = 0; k < nmz_trace_recorder_count(rec); k++)
            if (nmz_trace_recorder_get(rec, k)->phase == NMZ_TRACE_LOSS &&
                nmz_trace_scalar_get(nmz_trace_recorder_get(rec, k), "L", &L)) {
                nmzci_json_num("loss", L);
                break;
            }
        nmzci_json_bool("applied", 0);
    }
    memset(&po, 0, sizeof po);
    po.full = full;
    po.max_rows = full ? 0 : 12;
    po.max_terms = full ? 0 : 6;
    if (out_file) { /* one JSON object, and one line here unless --verbose */
        if (nmzci_write_trace(out_file, rec, NMZCI_S(st->remote.model), xs, nx, text, ts, nt)) goto out;
        if (!nmzci_verbose()) {
            nmzci_wrote_file("trace", out_file);
            rc = 0;
            goto out;
        }
    }
    {
        const char *dev = nmzp_get_str(rp.v, "device");
        int trunc = 0;
        nmzp_get_bool(rp.v, "truncated", &trunc);
        if (nmzci_verbose()) nmzci_printf("(computed on %s, device %s)\n", nmzci_remote_where(st), dev ? dev : "?");
        if (trunc) nmzci_printf("(the server cut the trace at its [trace] max_events)\n");
    }
    if (seq) nmzci_printf("TRACE of one sequence: every value of the forward and backward pass\n");
    else nmzci_printf("TRACE for one sample: every value of the forward and backward pass\n");
    po.ascii = nmzci_print_is_ascii();
    po.legend = nmzci_explain();
    nmz_explain_trace(rec, st->net, &po, 0, NULL, nmzci_print_line, NULL); /* the events of the file, shown here */
    rc = 0;
out:
    nmz_trace_recorder_free(rec);
    nmzci_reply_free(&rp);
    nmzp_buf_free(&lines);
    free(xs);
    free(ts);
    return rc;
}

static void tensor_arg(nmzci_state *st, req *r, const char *k, const nmz_tensor *t) {
    nmzp_mw *w = &r->w;
    int i;
    nmzp_mw_key(w, k);
    nmzp_mw_map(w);
    nmzp_mw_key(w, "shape");
    nmzp_mw_arr(w);
    for (i = 0; i < t->rank; i++) {
        nmzci_req_size(st, r, "a dimension of the sample", t->shape[i]);
        nmzp_mw_int(w, t->shape[i]);
    }
    nmzp_mw_end_arr(w);
    nmzp_mw_key(w, "data");
    nmzp_mw_f32(w, t->data, (size_t)t->size);
    nmzp_mw_end_map(w);
}

static int train_args(nmzci_state *st, req *r, int argc, char **argv, int *n_out);

int nmzci_remote_view(nmzci_state *st, int apply, const nmz_tensor *x, const nmz_tensor *t, const int *classes, int argc,
                    char **argv, const nmz_explain_opts *eo, const nmz_explain_seq *seq, double *loss, int64_t *step,
                    char **lines, size_t *n_lines) {
    req r;
    reply rp;
    nmzp_buf text;
    long long v = 0;
    begin(&r, apply ? "models.step" : "models.trace");
    nmzp_mw_kstr(&r.w, "name", NMZCI_S(st->remote.model));
    nmzp_mw_key(&r.w, "view");
    nmzp_mw_map(&r.w);
    nmzp_mw_kbool(&r.w, "ascii", eo->ascii);
    nmzp_mw_kbool(&r.w, "legend", eo->legend);
    nmzp_mw_kbool(&r.w, "full", eo->full);
    nmzp_mw_kint(&r.w, "max_rows", eo->max_rows);
    nmzp_mw_kint(&r.w, "max_terms", eo->max_terms);
    if (eo->at_set) {
        nmzci_req_size(st, &r, "--at", eo->at_c);
        nmzci_req_size(st, &r, "--at", eo->at_y);
        nmzci_req_size(st, &r, "--at", eo->at_x);
        nmzp_mw_key(&r.w, "at");
        nmzp_mw_arr(&r.w);
        nmzp_mw_int(&r.w, eo->at_c);
        nmzp_mw_int(&r.w, eo->at_y);
        nmzp_mw_int(&r.w, eo->at_x);
        nmzp_mw_end_arr(&r.w);
    }
    if (seq) {
        nmzp_mw_kint(&r.w, "unit", seq->unit);
        nmzp_mw_kint(&r.w, "layer", seq->layer);
        nmzci_req_size(st, &r, "--pos", seq->pos);
        nmzp_mw_kint(&r.w, "pos", seq->pos);
        nmzp_mw_kint(&r.w, "head", seq->head);
        nmzp_mw_kint(&r.w, "attn_n", seq->attn_n);
    }
    nmzp_mw_end_map(&r.w);
    tensor_arg(st, &r, "x", x); /* the program's own sample, as its trace reads it */
    if (classes) { /* the target as classes, x's shape: one-hot it would be T x V floats (PROTOCOL §12.6) */
        int i;
        nmzp_mw_key(&r.w, "t");
        nmzp_mw_map(&r.w);
        nmzp_mw_key(&r.w, "shape");
        nmzp_mw_arr(&r.w);
        for (i = 0; i < x->rank; i++) {
            nmzci_req_size(st, &r, "a dimension of the sample", x->shape[i]);
            nmzp_mw_int(&r.w, x->shape[i]);
        }
        nmzp_mw_end_arr(&r.w);
        nmzp_mw_key(&r.w, "ids");
        nmzp_mw_i32(&r.w, classes, (size_t)x->size);
        nmzp_mw_end_map(&r.w);
    } else {
        tensor_arg(st, &r, "t", t);
    }
    if (train_args(st, &r, argc, argv, NULL)) {
        nmzp_buf_free(&r.b);
        return 1;
    }
    nmzci_device_arg(st, &r.w);
    nmzp_buf_init(&text);
    if (nmzci_remote_download(st, &r, &text, &rp) != 0) {
        int rc = nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp);
        nmzp_buf_free(&text);
        return rc ? rc : 1;
    }
    nmzp_get_num(rp.v, "loss", loss);
    nmzp_get_int(rp.v, "step", &v);
    *step = v;
    if (nmzci_verbose()) {
        const char *dev = nmzp_get_str(rp.v, "device");
        nmzci_printf("(computed on %s, device %s%s)\n", nmzci_remote_where(st), dev ? dev : "?",
               apply ? "; the model's version changed in place" : "");
    }
    *lines = text.data; /* the view's lines, as the library wrote them: the caller's */
    *n_lines = text.len;
    nmzci_reply_free(&rp);
    return 0;
}

/* the options of a step or a set that are training options (--lr X, --optimizer adam, ...): "args" */
static int train_args(nmzci_state *st, req *rq, int argc, char **argv, int *n_out) {
    nmzp_mw *w = &rq->w;
    int i, n = 0;
    nmzp_mw_key(w, "args");
    nmzp_mw_arr(w);
    for (i = 1; i < argc; i++) {
        nmz_train_opts o = nmz_train_defaults();
        unsigned mask = 0;
        int j = i, r = nmz_train_option(argc, argv, &j, &o, &mask), k;
        if (r < 0) {
            nmzp_mw_end_arr(w);
            nmzci_fail("%s", nmz_last_error());
            nmz_train_opts_free(&o);
            return 1;
        }
        nmz_train_opts_free(&o); /* (only whether it is one counts here: its lists are given back at once) */
        if (r == 0) continue;
        train_sizes(st, rq, argc, argv, i);
        for (k = i; k <= j; k++) nmzp_mw_str(w, argv[k]);
        n++;
        i = j;
    }
    nmzp_mw_end_arr(w);
    if (n_out) *n_out = n;
    return 0;
}

/* step on a server: the model's current version changes in place; two lines, or the trace (--verbose,
 * --full) or a file (--out) */
static int r_step(nmzci_state *st, int argc, char **argv) {
    req r;
    reply rp;
    nmzp_buf lines;
    const char *text = NULL, *out_file = NULL;
    int i, rc = 1, full = nmzci_full(), seq, print = nmzci_verbose() || nmzci_full();
    int64_t nx = 0, nt = 0;
    float *xs = NULL, *ts = NULL;
    nmz_trace_recorder *rec = NULL;
    double L = 0, L_after = 0, norm = 0, mx = 0, t0 = nmzci_now();
    long long step = 0, weights = 0;
    if (!nmzci_need_model(st) || nmzci_need_cap(st, "model-ops", "step") || nmzci_fetch(st)) return 1;
    seq = nmz_net_is_sequence(st->net);
    for (i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--out") && i + 1 < argc) out_file = argv[++i];
    begin(&r, "models.step");
    nmzp_mw_kstr(&r.w, "name", NMZCI_S(st->remote.model));
    if (sample_req(st, argc, argv, &r, "step", &text, &xs, &nx, &ts, &nt) || train_args(st, &r, argc, argv, NULL)) {
        nmzp_buf_free(&r.b);
        free(xs);
        free(ts);
        return 1;
    }
    if (print || out_file) nmzp_mw_kbool(&r.w, "trace", 1);
    nmzci_device_arg(st, &r.w);
    nmzp_buf_init(&lines);
    if (nmzci_remote_download(st, &r, &lines, &rp) != 0) {
        rc = nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp);
        nmzp_buf_free(&lines);
        free(xs);
        free(ts);
        return rc;
    }
    nmzp_get_int(rp.v, "step", &step);
    nmzp_get_int(rp.v, "weights", &weights);
    nmzp_get_num(rp.v, "loss", &L);
    nmzp_get_num(rp.v, "loss_after", &L_after);
    nmzp_get_num(rp.v, "update_norm", &norm);
    nmzp_get_num(rp.v, "update_max", &mx);
    if (nmz_trace_recorder_create(&rec) != NMZ_OK || lines_to_rec(&lines, rec)) goto out;
    if (out_file) {
        if (nmzci_write_trace(out_file, rec, NMZCI_S(st->remote.model), xs, nx, text, ts, nt)) goto out;
        if (!nmzci_verbose()) nmzci_wrote_file("step", out_file);
    }
    if (print) {
        print_opts po;
        memset(&po, 0, sizeof po);
        po.full = full;
        po.max_rows = full ? 0 : 12;
        po.max_terms = full ? 0 : 6;
        if (nmzci_verbose()) {
            const char *dev = nmzp_get_str(rp.v, "device");
            nmzci_printf("(computed on %s, device %s; the model's version changed in place)\n", nmzci_remote_where(st),
                   dev ? dev : "?");
        }
        if (seq) nmzci_printf("STEP of one sequence: every value of the forward and backward pass\n");
        else nmzci_printf("STEP for one sample: every value of the forward and backward pass\n");
        po.ascii = nmzci_print_is_ascii();
        po.legend = nmzci_explain();
        nmz_explain_trace(rec, st->net, &po, 1, NULL, nmzci_print_line, NULL); /* the events of the file, shown here */
        nmzci_printf("Weights updated (step %lld). Loss before: %.6g\n", step, L);
    } else {
        nmzci_printf("step %lld done in %s, loss %.4g -> %.4g\n", step, CLI_DUR(nmzci_now() - t0), L, L_after); /* one line */
        (void)weights;
    }
    nmzci_json_num("loss", L);
    nmzci_json_bool("applied", 1);
    nmzci_json_int("step_number", step);
    nmzci_json_num("loss_after", L_after);
    nmzci_json_num("update_norm", norm);
    nmzci_json_num("update_max", mx);
    rc = 0;
out:
    nmz_trace_recorder_free(rec);
    nmzci_reply_free(&rp);
    nmzp_buf_free(&lines);
    free(xs);
    free(ts);
    return rc;
}

/* gradcheck on a server: it reads the model */
static int r_gradcheck(nmzci_state *st, int argc, char **argv) {
    req r;
    reply rp;
    const char *text = NULL;
    const nmzp_val *worst;
    int64_t nx = 0, nt = 0;
    int rc;
    long long checked = 0, failures = 0, kinks = 0, layer = 0, index = 0;
    double maxabs = 0, an = 0, nu = 0;
    if (!nmzci_need_model(st) || nmzci_need_cap(st, "model-ops", "gradcheck") || nmzci_fetch(st)) return 1;
    begin(&r, "models.gradcheck");
    nmzp_mw_kstr(&r.w, "name", NMZCI_S(st->remote.model));
    if (sample_req(st, argc, argv, &r, "gradcheck", &text, NULL, &nx, NULL, &nt)) { /* (nothing recorded) */
        nmzp_buf_free(&r.b);
        return 1;
    }
    nmzci_device_arg(st, &r.w);
    if (nmzci_remote_call(st, &r, &rp) != 0) {
        rc = nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp);
        return rc;
    }
    nmzp_get_int(rp.v, "checked", &checked);
    nmzp_get_int(rp.v, "failures", &failures);
    nmzp_get_int(rp.v, "kinks", &kinks);
    nmzp_get_num(rp.v, "max_abs_error", &maxabs);
    worst = nmzp_get(rp.v, "worst");
    nmzp_get_int(worst, "layer", &layer);
    nmzp_get_int(worst, "index", &index);
    nmzp_get_num(worst, "analytic", &an);
    nmzp_get_num(worst, "numeric", &nu);
    nmzci_printf("Numerical gradient check: %lld gradients compared with (L(w+e) - L(w-e)) / 2e, e = 0.001\n", checked);
    nmzci_printf("  max |backprop - numeric| = %.3g\n", maxabs);
    nmzci_printf("  largest mismatch: %s of %s %lld, index %lld: backprop %.6g vs numeric %.6g\n",
           nmzp_get_str(worst, "param") ? nmzp_get_str(worst, "param") : "?", layer < 0 ? "input" : "layer",
           layer < 0 ? 0 : layer, index, an, nu);
    if (kinks) nmzci_printf("  skipped %lld check(s) at kinks (a relu, a max-pool or an l1 residual switching within +-e)\n", kinks);
    nmzci_json_int("checked", checked);
    nmzci_json_int("failures", failures);
    nmzci_json_int("kinks", kinks);
    nmzci_json_num("max_abs_error", maxabs);
    nmzci_json_bool("passed", failures == 0);
    if (failures == 0) nmzci_printf("PASS: backpropagation agrees with the numerical derivative\n");
    else nmzci_printf("FAIL: %lld gradient(s) differ\n", failures);
    nmzci_reply_free(&rp);
    return failures ? 1 : 0;
}

/* reinit on a server: a new version with new random weights */
static int r_reinit(nmzci_state *st, int argc, char **argv) {
    req r;
    reply rp;
    uint64_t seed = nmz_random_seed(); /* without SEED: new weights each time (sent, so any server uses it) */
    long long v = 0;
    int rc;
    if (!nmzci_need_model(st) || nmzci_need_cap(st, "model-ops", "reinit")) return 1;
    if (argc > 2 || (argc == 2 && !nmzci_parse_u64(argv[1], &seed))) return nmzci_fail("usage: reinit [SEED]%s", NULL);
    begin(&r, "models.reinit");
    nmzp_mw_kstr(&r.w, "name", NMZCI_S(st->remote.model));
    nmzp_mw_kint(&r.w, "seed", (long long)seed);
    if (nmzci_remote_call(st, &r, &rp) != 0) {
        rc = nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp);
        return rc;
    }
    nmzp_get_int(nmzp_get(rp.v, "model"), "version", &v);
    nmzci_printf("New random weights (seed %llu); training steps and optimizer state reset (version %lld on %s).\n",
           (unsigned long long)seed, v, nmzci_remote_where(st));
    nmzci_json_int("seed", (long long)seed);
    nmzci_reply_free(&rp);
    return 0;
}

/* set on a server: the settings stored with the model, in place (models.set) */
static int r_set(nmzci_state *st, int argc, char **argv) {
    req r;
    reply rp;
    int i, rc, train = 0;
    const char *norm = NULL;
    nmzci_gen_set gs;
    memset(&gs, 0, sizeof gs);
    if (nmzci_set_pairs(argc, argv)) return 1;
    if (!nmzci_need_model(st) || nmzci_need_cap(st, "model-ops", "set")) return 1;
    for (i = 1; i < argc; i += 2) {
        int j = i, g2 = nmzci_gen_setting(argc, argv, &j, &gs);
        if (g2 < 0) return 1;
        if (g2 > 0) {
            continue; /* in gs */
        } else if (!strcmp(argv[i], "normalize")) {
            norm = argv[i + 1];
        } else if (nmz_train_setting_index(argv[i]) >= 0) {
            train = 1;
        } else {
            return nmzci_fail("unknown setting '%s' (see `help set`)", argv[i]);
        }
    }
    if ((gs.has_chat_user || gs.has_chat_agent) && nmzci_need_cap(st, "chat", "set chat-user or chat-agent")) return 1;
    if ((gs.has_context_layout || gs.has_context_item || gs.has_context_k) &&
        nmzci_need_collections(st, "set context-layout, context-item or context-k"))
        return 1;
    if ((gs.has_length || gs.has_temperature || gs.has_end) &&
        nmzci_need_cap(st, "generate-settings", "set length, temperature or end"))
        return 1;
    if (train && nmzci_need_cap(st, "training-settings", "set a training setting")) return 1;
    begin(&r, "models.set");
    nmzp_mw_kstr(&r.w, "name", NMZCI_S(st->remote.model));
    if (norm) nmzp_mw_kstr(&r.w, "normalize", norm);
    if (gs.has_length) {
        nmzci_req_size(st, &r, "length", gs.length);
        nmzp_mw_kint(&r.w, "length", gs.length); /* 0: none */
    }
    if (gs.has_temperature) nmzp_mw_kfloat(&r.w, "temperature", gs.temperature);
    if (gs.has_end) nmzp_mw_kstr(&r.w, "end", gs.end);
    if (gs.has_chat_user) nmzp_mw_kstr(&r.w, "chat_user", gs.chat_user); /* "": none */
    if (gs.has_chat_agent) nmzp_mw_kstr(&r.w, "chat_agent", gs.chat_agent);
    if (gs.has_context_layout) nmzp_mw_kstr(&r.w, "context_layout", gs.context_layout); /* "": unset (round 6d) */
    if (gs.has_context_item) nmzp_mw_kstr(&r.w, "context_item", gs.context_item);
    if (gs.has_context_k) nmzp_mw_kint(&r.w, "context_k", gs.context_k);
    if (train) { /* {"lr": "0.005", ...}: the words and values as `set` takes them */
        nmzp_mw_key(&r.w, "settings");
        nmzp_mw_map(&r.w);
        for (i = 1; i < argc; i += 2)
            if (nmz_train_setting_index(argv[i]) >= 0) nmzp_mw_kstr(&r.w, argv[i], argv[i + 1]);
        nmzp_mw_end_map(&r.w);
    }
    if (nmzci_remote_call(st, &r, &rp) != 0) {
        rc = nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp);
        return rc;
    }
    if (norm) nmzci_printf("Normalization: %s (fitted at the next train)\n", nmzp_get_str(rp.v, "normalize") ? nmzp_get_str(rp.v, "normalize") : norm);
    if (gs.has_chat_user || gs.has_chat_agent) {
        const nmzp_val *cv = nmzp_get(rp.v, "chat");
        const char *u = nmzp_get_str(cv, "user"), *ag = nmzp_get_str(cv, "agent");
        nmzci_printf("Chat: ");
        nmzci_print_chat_text(u && *u ? u : NULL, ag && *ag ? ag : NULL);
    }
    if (gs.has_context_layout || gs.has_context_item || gs.has_context_k) {
        const nmzp_val *cv = nmzp_get(rp.v, "context");
        long long ck = 0;
        nmzp_get_int(cv, "k", &ck);
        nmzci_printf("Context: ");
        nmzci_print_context_settings(nmzp_get_str(cv, "layout"), nmzp_get_str(cv, "item"), ck);
    }
    if (gs.has_length || gs.has_temperature || gs.has_end) {
        const nmzp_val *gv = nmzp_get(rp.v, "generate");
        long long gl = 0;
        double gt = 0;
        nmzp_get_int(gv, "length", &gl);
        nmzp_get_num(gv, "temperature", &gt);
        nmzci_printf("Generation: ");
        nmzci_print_gen_settings(gl, gt, nmzp_get_str(gv, "end"));
        nmzci_json_gen(gl, gt, nmzp_get_str(gv, "end"));
    }
    if (train) {
        const nmzp_val *tv = nmzp_get(rp.v, "training");
        int k, said = 0;
        nmzci_printf("Training: ");
        for (i = 1; i < argc; i += 2) /* what changed, whole (it was changed[600]) */
            if (nmz_train_setting_index(argv[i]) >= 0) nmzci_printf("%s%s %s", said++ ? ", " : "", argv[i], argv[i + 1]);
        nmzci_printf(" (stored with the model on %s; `train --NAME VALUE` changes one run only)\n", nmzci_remote_where(st));
        nmzci_json_begin_obj("training");
        for (k = 0; k < nmz_train_setting_count(); k++) {
            const char *v = nmzp_get_str(tv, nmz_train_setting_name(k));
            if (v) nmzci_json_str(nmz_train_setting_name(k), v);
        }
        nmzci_json_end_obj();
    }
    st->remote.fetched = 0; /* the stored settings changed: fetched again for show */
    nmzci_reply_free(&rp);
    return 0;
}

/* ---------------------------------------------------------------- import */

/* one of an import's files on the server: what it holds already is not sent again (models.import_offset), the
 * rest goes from there, and a lost connection resumes from what arrived. 0, or 1 with the error printed */
static int import_file(nmzci_state *st, const char *model, const nmz_import_file *f, char hex[65], long long *size) {
    static const int wait_s[] = {2, 5, 10};
    req r;
    reply rp;
    int attempt, rc;
    long long have = 0, mtime = 0;
    if (nmzci_file_stamp(f->path, size, &mtime) || nmzci_remote_file_sha256(f->path, hex)) return nmzci_fail_file(NULL, f->path);
    for (attempt = 0;; attempt++) {
        nmzp_client *c = nmzci_remote_client(st);
        FILE *in;
        have = 0;
        begin(&r, "models.import_offset");
        nmzp_mw_kstr(&r.w, "name", model);
        nmzp_mw_kint(&r.w, "size", *size);
        nmzp_mw_kstr(&r.w, "sha256", hex);
        if (nmzci_remote_call(st, &r, &rp) != 0) {
            rc = nmzci_server_error(st, &rp);
            nmzci_reply_free(&rp);
            return rc;
        }
        nmzp_get_int(rp.v, "offset", &have);
        nmzci_reply_free(&rp);
        if (have < 0 || have > *size) have = 0;
        if (have == *size) { /* there already, whole */
            if (nmzci_verbose()) nmzci_printf("  %s: on the server already (%.1f MiB)\n", f->rel, *size / 1048576.0);
            return 0;
        }
        if (have > 0)
            nmzci_printf("(resuming the upload of %s at %.1f of %.1f MiB: the server kept what it received)\n", f->rel,
                   have / 1048576.0, *size / 1048576.0);
        if (!(in = nmzci_fopen(f->path, "rb")) || nmzci_fseek64(in, have)) {
            if (in) fclose(in);
            return nmzci_fail_file(NULL, f->path);
        }
        begin(&r, "models.import_upload");
        nmzp_mw_kstr(&r.w, "name", model);
        nmzp_mw_kstr(&r.w, "sha256", hex);
        nmzp_mw_kint(&r.w, "offset", have);
        nmzp_mw_kint(&r.w, "size", *size); /* the whole file's; the stream is the bytes from offset */
        nmzp_mw_end_map(&r.w);
        memset(&rp, 0, sizeof rp);
        nmzci_transfer_begin(NMZC_TRANSFER_SENDING, f->path, *size, have);
        rp.status = c ? nmzp_call_upload(c, &r.b, (uint64_t)(*size - have), nmzci_file_read, in, &rp.v, &rp.e) : -1;
        nmzci_transfer_end();
        nmzp_buf_free(&r.b);
        fclose(in);
        if (rp.status == 0) {
            nmzci_reply_free(&rp);
            if (nmzci_verbose()) nmzci_printf("  %s: uploaded (%.1f MiB)\n", f->rel, (*size - have) / 1048576.0);
            return 0;
        }
        if (rp.status > 0 || attempt >= CX->transfer_retries) { /* (client.conf's transfer_retries, 3) */
            rc = nmzci_server_error(st, &rp);
            if (rp.status < 0)
                nmzci_eprintf("  (the server keeps what it received for 24 hours: the same command resumes the upload)\n");
            nmzci_reply_free(&rp);
            return rc;
        }
        nmzci_eprintf("(the connection to %s was lost during the upload of %s: %s; trying again in %d s, from what the "
                        "server received)\n",
                nmzci_remote_where(st), f->rel, nmzp_error_message(&rp.e), attempt < 3 ? wait_s[attempt] : 10);
        if (nmzci_wait_ms((attempt < 3 ? wait_s[attempt] : 10) * 1000)) { /* stopped while it waits (10 s after the third) */
            rc = nmzci_server_error(st, &rp);
            nmzci_eprintf("  (the server keeps what it received for 24 hours: the same command resumes the upload)\n");
            nmzci_reply_free(&rp);
            return rc;
        }
        nmzci_reply_free(&rp);
    }
}

/* import on a server: the files the library's import reads (nmz_import_files) are uploaded, then imported there
 * at the same relative paths: the same model as a local import. NAME: --name, else the file's or folder's name */
static int r_import_files(nmzci_state *st, const char *path, const char *named, int overwrite, nmz_import_file *fl, int nf,
                          const char *rel);

static int r_import(nmzci_state *st, int argc, char **argv) {
    nmz_import_file *fl = NULL;
    const char *path = NULL, *named = NULL;
    char *rel;
    int nf = 0, i, overwrite = 0, rc;
    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--name") && i + 1 < argc) named = argv[++i];
        else if (!strcmp(argv[i], "--overwrite")) overwrite = 1;
        else if (argv[i][0] == '-' || path) return nmzci_fail("usage: import FILE|DIR [--name NAME] [--overwrite] (on a server)%s", "");
        else path = argv[i];
    }
    if (!path) return nmzci_fail("usage: import FILE|DIR [--name NAME] [--overwrite] (on a server)%s", "");
    if (nmzci_need_cap(st, "model-import", "import")) return 1;
    if (named && !nmzp_name_valid(named)) return nmzci_fail("'%s' is not a model name (letters, digits, . _ -)", named);
    { /* the import's path below the folder: never longer than PATH and the onnx/ folder above it */
        size_t rn = strlen(path) + 64;
        if (!(rel = malloc(rn))) return nmzci_fail("out of memory%s", "");
        if (nmz_import_files(path, &fl, &nf, rel, rn) != NMZ_OK) {
            free(rel);
            return nmzci_lib_fail("import");
        }
    }
    rc = r_import_files(st, path, named, overwrite, fl, nf, rel);
    free(rel);
    return rc;
}

static int r_import_files(nmzci_state *st, const char *path, const char *named, int overwrite, nmz_import_file *fl, int nf,
                          const char *rel) {
    char *own = NULL, (*hexes)[65] = NULL; /* (own: a name the client makes, whole: it was own[80], cut at 64) */
    const char *name = named; /* (--name: whole) */
    long long *sizes = NULL, total = 0;
    req r;
    reply rp;
    int i, rc = 1;
    if (nf > NMZCI_OLD_IMPORT_FILES) { /* (any number; a server before no-fixed-limits: at most 16, PROTOCOL §12.2) */
        char *what = nmzci_aprintf("import: %d files", nf);
        int bad = nmzci_old_limit(st, what ? what : "import", nf, NMZCI_OLD_IMPORT_FILES, "at most 16 files in one import");
        free(what);
        if (bad) {
            free(fl);
            return 1;
        }
    }
    if (named) {
        if (nmzci_old_name(st, "the model name", named)) { /* (a server before no-fixed-limits: at most 64) */
            free(fl);
            return 1;
        }
    } else { /* the folder's name, or the file's without its extension */
        size_t n;
        char *dot, *base = nmzci_strdup(path);
        if (!base) {
            free(fl);
            return nmzci_fail("out of memory%s", "");
        }
        while ((n = strlen(base)) > 1 && (base[n - 1] == '/' || base[n - 1] == '\\')) base[n - 1] = '\0';
        if (!nmzci_is_dir(path) && (dot = strrchr(base, '.')) != NULL && !strchr(dot, '/') && !strchr(dot, '\\')) *dot = '\0';
        own = nmzci_name_from_file(st, base);
        free(base);
        if (!own) {
            free(fl);
            return nmzci_fail("out of memory%s", "");
        }
        name = own;
    }
    if (!(hexes = calloc((size_t)(nf > 0 ? nf : 1), sizeof *hexes)) || !(sizes = calloc((size_t)(nf > 0 ? nf : 1), sizeof *sizes))) {
        free(hexes);
        free(fl);
        free(own);
        return nmzci_fail("out of memory%s", "");
    }
    if (!overwrite) { /* a name in use: said before anything is sent */
        begin(&r, "models.describe");
        nmzp_mw_kstr(&r.w, "name", name);
        if (nmzci_remote_call(st, &r, &rp) == 0) {
            nmzci_reply_free(&rp);
            rc = nmzci_fail_hint("a model named '%s' exists on the server", name,
                                 "`import ... --overwrite` replaces it, `import ... --name OTHER` names this one");
            goto done;
        }
        nmzci_reply_free(&rp);
    }
    for (i = 0; i < nf; i++) { /* each file, what the server does not hold yet */
        if (import_file(st, name, &fl[i], hexes[i], &sizes[i])) goto done;
        total += sizes[i];
    }
    begin(&r, "models.import");
    nmzp_mw_kstr(&r.w, "name", name);
    nmzp_mw_kstr(&r.w, "import", rel);
    if (overwrite) nmzp_mw_kbool(&r.w, "overwrite", 1);
    if (st->remote.save) nmzp_mw_kstr(&r.w, "save", st->remote.save);
    nmzp_mw_key(&r.w, "files");
    nmzp_mw_arr(&r.w);
    for (i = 0; i < nf; i++) {
        nmzp_mw_map(&r.w);
        nmzp_mw_kstr(&r.w, "path", fl[i].rel);
        nmzp_mw_kstr(&r.w, "sha256", hexes[i]);
        nmzp_mw_kint(&r.w, "size", sizes[i]);
        nmzp_mw_end_map(&r.w);
    }
    nmzp_mw_end_arr(&r.w);
    free(fl);
    fl = NULL;
    if (nmzci_remote_call(st, &r, &rp) != 0) {
        rc = nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp);
        goto done;
    }
    {
        long long params = 0, ctx = 0;
        const char *fmt = nmzp_get_str(rp.v, "format"), *dq = nmzp_get_str(rp.v, "dequantised");
        char size[32];
        nmzp_get_int(rp.v, "params", &params);
        nmzp_get_int(rp.v, "context", &ctx);
        (void)nmzci_set_str(&st->remote.model, name);
        free(st->remote.from_file);
        st->remote.from_file = NULL;
        st->remote.fetched = 0, st->remote_serial++;
        nmzci_printf("Imported %s as %s on %s: %s parameters, context %lld tokens\n", path, name, nmzci_remote_where(st),
               nmzci_fmt_count(params, size, sizeof size), ctx);
        if (dq) nmzci_printf("Weights dequantised to float32 from %s.\n", dq);
        if (nmzci_verbose()) nmzci_printf("(%d file%s, %.1f MiB; format %s)\n", nf, nf == 1 ? "" : "s", total / 1048576.0, fmt ? fmt : "?");
        nmzci_json_str("name", name);
        nmzci_json_str("format", fmt ? fmt : "");
        if (dq) nmzci_json_str("dequantised", dq);
        nmzci_json_int("params", params);
        nmzci_json_int("context", ctx);
        rc = 0;
    }
    nmzci_reply_free(&rp);
done:
    free(fl);
    free(hexes);
    free(sizes);
    free(own);
    return rc;
}

/* ------------------------------------------------------------------ chat */

int nmzci_remote_chat_open(nmzci_state *st, char **sid) {
    req r;
    reply rp;
    int rc;
    if (!nmzci_need_model(st) || nmzci_need_cap(st, "chat", "chat")) return 1;
    begin(&r, "chat.open");
    nmzp_mw_kstr(&r.w, "name", NMZCI_S(st->remote.model));
    nmzci_device_arg(st, &r.w); /* the session computes every turn there (without it, the server's default) */
    if (nmzci_remote_call(st, &r, &rp) != 0) {
        rc = nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp);
        return rc;
    }
    *sid = nmzp_get_str(rp.v, "session") && *nmzp_get_str(rp.v, "session") ? nmzci_strdup(nmzp_get_str(rp.v, "session")) : NULL;
    if (*sid) /* (the server's device whole: it was cut at 15 bytes) */
        nmzci_timing("chat: session %s on the server, device %s", *sid,
                     nmzp_get_str(rp.v, "device") ? nmzp_get_str(rp.v, "device") : "?");
    nmzci_reply_free(&rp);
    if (!*sid) return nmzci_fail("chat: %s gave no session", nmzci_remote_where(st));
    return 0;
}

static int chat_piece(void *user, const void *p, size_t n) { return nmzci_chat_piece(user, (const char *)p, n); }

int nmzci_remote_chat_turn(nmzci_state *st, const char *sid, const nmz_gen_opts *g, nmzci_answer *a, int64_t *reused) {
    req r;
    reply rp;
    nmzp_client *c = nmzci_remote_client(st);
    nmzp_val *head = NULL, *end = NULL;
    nmzp_error e = {0};
    int k, rc;
    long long v = 0;
    *reused = 0;
    begin(&r, "chat.turn");
    nmzp_mw_kstr(&r.w, "session", sid);
    { /* the history whole, a zero byte of an answer too (round 6c: it was cut there) */
        size_t np = NMZCI_PRIME_LEN(g);
        if (nmzp_utf8_valid(g->prime, np)) {
            nmzp_mw_key(&r.w, "prime");
            nmzp_mw_strn(&r.w, g->prime, np);
        } else {
            nmzp_mw_kbin(&r.w, "prime", g->prime, np); /* a byte-level model's answer, as bytes */
        }
    }
    nmzci_req_size(st, &r, "--length", g->length);
    nmzci_req_size(st, &r, "the context", g->context);
    nmzp_mw_kint(&r.w, "length", g->length);
    nmzp_mw_kfloat(&r.w, "temperature", g->temperature);
    nmzp_mw_kint(&r.w, "top_k", g->top_k);
    nmzp_mw_kint(&r.w, "seed", (long long)g->seed);
    if (g->context > 0) nmzp_mw_kint(&r.w, "context", g->context);
    nmzp_mw_key(&r.w, "stop");
    nmzp_mw_arr(&r.w);
    for (k = 0; k < g->n_stops; k++) nmzp_mw_str(&r.w, g->stops[k]);
    nmzp_mw_end_arr(&r.w);
    nmzp_mw_end_map(&r.w);
    memset(&rp, 0, sizeof rp);
    memset(&e, 0, sizeof e);
    if (nmzci_req_refused(st, &r, &rp)) { /* a size the server cannot read: not sent */
        nmzci_printf("\n");
        rc = nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp);
        return rc;
    }
    if (!c) nmzp_error_say(&e, "%s", st->remote.no_login ? "" : "out of memory");
    rc = c ? nmzp_call_download_end(c, &r.b, &head, chat_piece, a, &end, &e) : -1;
    nmzp_buf_free(&r.b);
    nmzp_val_free(head);
    if (rc != 0) {
        nmzci_printf("\n");
        rp.status = rc;
        rp.e = e;
        rc = nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp); /* (rp.e: e's text) */
        return rc;
    }
    nmzp_error_clear(&e);
    if (nmzp_get_int(end, "reused", &v)) *reused = v; /* positions of the prompt the server's cache gave */
    nmzp_val_free(end);
    return 0;
}

void nmzci_remote_chat_close(nmzci_state *st, const char *sid) {
    req r;
    reply rp;
    begin(&r, "chat.close");
    nmzp_mw_kstr(&r.w, "session", sid);
    nmzci_remote_call(st, &r, &rp); /* the server ends it with the connection anyway */
    nmzci_reply_free(&rp);
}

/* compare in remote mode: model `name`'s last-position-only pass over text, as trace events (models.trace
 * with last_only) */
int nmzci_remote_survival(nmzci_state *st, const char *name, const int *ids, int64_t n, int layer_n, nmzp_val **out) {
    req r;
    reply rp;
    *out = NULL;
    if (nmzci_need_cap(st, "trace-views", "compare")) return 1;
    begin(&r, "models.survival");
    nmzp_mw_kstr(&r.w, "name", name);
    nmzp_mw_key(&r.w, "ids"); /* the text as the program encoded it */
    nmzp_mw_i32(&r.w, ids, (size_t)n); /* (its length is the bin's: a byte size) */
    nmzp_mw_kint(&r.w, "layer", layer_n);
    nmzci_device_arg(st, &r.w);
    if (nmzci_remote_call(st, &r, &rp) != 0) {
        int rc = nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp);
        return rc ? rc : 1;
    }
    *out = rp.v; /* the caller's */
    rp.v = NULL;
    nmzci_reply_free(&rp);
    return 0;
}

/* --------------------------------------------------------------- show */

static int show_device_remote(nmzci_state *st) {
    req r;
    reply rp;
    const nmzp_val *b;
    size_t i;
    begin(&r, "server.capabilities");
    if (nmzci_remote_call(st, &r, &rp) != 0) {
        int rc = nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp);
        return rc;
    }
    b = nmzp_get(rp.v, "backends");
    if (!nmzci_full()) { /* the device and whether it is ready; the backends, GPU states and drivers: --full */
        const char *dev = nmzci_server_device(st) ? nmzci_server_device(st) : nmzp_get_str(rp.v, "default_device");
        const char *why = NULL, *what = NULL;
        int ready = 0;
        for (i = 0; b && i < b->n; i++) {
            const char *nm = nmzp_get_str(b->items[i], "name");
            if (nm && dev && !strcmp(nm, dev)) {
                nmzp_get_bool(b->items[i], "available", &ready);
                why = nmzp_get_str(b->items[i], "reason");
                what = nmzp_get_str(b->items[i], "device");
            }
        }
        /* (round 6a) which machine: the server's (`set device` is this computer's) */
        if (ready) nmzci_printf("Device on %s: %s, ready (%s%s)\n", nmzci_remote_where(st), dev ? dev : "?",
                                nmzci_server_device(st) ? "asked by --device: " : "the server's default: ", what ? what : "");
        else nmzci_printf("Device on %s: %s, not usable: %s\n", nmzci_remote_where(st), dev ? dev : "?", why ? why : "?");
        nmzci_json_str("device", dev);
        nmzci_json_bool("ready", ready);
        nmzci_json_str("machine", "server");
        nmzci_reply_free(&rp);
        return 0;
    }
    nmzci_printf("Device on %s: %s (the server's default; --device D with a command asks the server for another; "
                 "`set device` is this computer's)\n",
                 nmzci_remote_where(st), nmzp_get_str(rp.v, "default_device"));
    nmzci_json_str("machine", "server");
    for (i = 0; b && i < b->n; i++) {
        const nmzp_val *x = b->items[i];
        int av = 0;
        double tot = 0, fr = 0, used = 0, lim = 0;
        nmzp_get_bool(x, "available", &av);
        if (!av) {
            nmzci_printf("  %-6s not usable: %s\n", nmzp_get_str(x, "name"), nmzp_get_str(x, "reason"));
        } else if (nmzp_get_num(x, "memory_total_mb", &tot)) {
            char free_s[48];
            nmzp_get_num(x, "memory_used_mb", &used);
            nmzp_get_num(x, "memory_limit_mb", &lim);
            if (nmzp_get_num(x, "memory_free_mb", &fr)) snprintf(free_s, sizeof free_s, "%.0f free", fr);
            else snprintf(free_s, sizeof free_s, "free not asked: released"); /* nil: asking would start it again */
            nmzci_printf("  %-6s ready: %s, compute capability %s, %.0f MiB (%s; jobs hold %.1f MiB, may hold %.0f)\n",
                   nmzp_get_str(x, "name"), nmzp_get_str(x, "device"),
                   nmzp_get_str(x, "compute_capability") ? nmzp_get_str(x, "compute_capability") : "?", tot, free_s,
                   used, lim);
            { /* the server's per-thread GPU states: as many as compute at once, never one per request */
                long long ns = 0, nb = 0;
                double smb = 0;
                if (nmzp_get_int(x, "thread_states", &ns)) {
                    nmzp_get_int(x, "thread_states_busy", &nb);
                    nmzp_get_num(x, "thread_states_mb", &smb);
                    nmzci_printf("         per-thread GPU states: %lld (%lld held by a thread now), %.1f MiB of the %.1f MiB "
                           "held\n",
                           ns, nb, smb, used);
                    nmzci_json_int("gpu_thread_states", ns);
                    nmzci_json_num("gpu_held_mb", used);
                }
            }
            if (nmzp_get_str(x, "gpu_driver")) { /* the server's GPU driver and cuDNN */
                const char *dn = nmzp_get_str(x, "cudnn");
                long long calls = 0;
                nmzp_get_int(x, "cudnn_convs", &calls);
                if (dn)
                    nmzci_printf("         GPU driver: %s by default (cuDNN %s there, %lld convolution calls so far; "
                           "--gpu-driver chooses per command)\n",
                           nmzp_get_str(x, "gpu_driver"), dn, calls);
                else
                    nmzci_printf("         GPU driver: %s by default (cuDNN not available there: %s)\n",
                           nmzp_get_str(x, "gpu_driver"), nmzp_get_str(x, "cudnn_reason") ? nmzp_get_str(x, "cudnn_reason") : "?");
                nmzci_json_str("server_gpu_driver", nmzp_get_str(x, "gpu_driver"));
                nmzci_json_str("server_cudnn", dn);
            }
        } else {
            const char *ck = nmzp_get_str(x, "cpu_kernels");
            nmzci_printf("  %-6s ready: %s", nmzp_get_str(x, "name"), nmzp_get_str(x, "device"));
            if (ck) { /* the server's CPU kernels (fast or reference) */
                nmzci_printf(", CPU kernels %s (%s)", ck, nmzp_get_str(x, "cpu_isa") ? nmzp_get_str(x, "cpu_isa") : "?");
                nmzci_json_str("server_cpu_kernels", ck);
            }
            nmzci_printf("\n");
        }
        { /* what the server holds on the GPU */
            const nmzp_val *h = nmzp_get(x, "holding");
            int rel = 0;
            double idle = 0, left = 0, keep = 0, total = 0;
            long long inuse = 0, mins = 0, sessions = 0;
            const char *why = h ? nmzp_get_str(h, "release_reason") : NULL;
            double ago = -1;
            if (h && h->type == NMZP_MAP) {
                nmzp_get_bool(h, "released", &rel);
                nmzp_get_int(h, "in_use", &inuse);
                nmzp_get_int(h, "sessions", &sessions); /* chat sessions keep their model and cache there */
                nmzp_get_int(h, "idle_release_minutes", &mins);
                nmzp_get_num(h, "released_mb_total", &total);
                char when[48] = "";
                if (nmzp_get_num(h, "released_s", &ago) && ago >= 0) snprintf(when, sizeof when, ", %s ago", CLI_DUR(ago));
                if (rel && why && !strcmp(why, "request")) /* the reason the server gives */
                    nmzci_printf("         holding: nothing (released by `release`%s; the next GPU job starts it again)\n", when);
                else if (rel && why)
                    nmzci_printf("         holding: nothing (released after %lld idle minutes%s; the next GPU job starts it again)\n",
                           mins, when);
                else if (rel) /* an older server does not say why */
                    nmzci_printf("         holding: nothing (released; the next GPU job starts it again)\n");
                else if (inuse || sessions) {
                    nmzci_printf("         holding: in use by");
                    if (inuse) nmzci_printf(" %lld job(s) or request(s)%s", inuse, sessions ? " and" : "");
                    if (sessions) nmzci_printf(" %lld chat session(s)", sessions);
                    nmzci_printf("\n");
                } else if (nmzp_get_num(h, "idle_s", &idle)) {
                    nmzci_printf("         holding: idle %s", CLI_DUR(idle));
                    if (nmzp_get_num(h, "release_in_s", &left)) nmzci_printf(", released in %s", CLI_DUR(left));
                    else nmzci_printf(" (never released: gpu_idle_release_minutes = 0)");
                    if (nmzp_get_num(h, "keep_alive_s", &keep)) nmzci_printf(" (kept alive %s more)", CLI_DUR(keep));
                    nmzci_printf("\n");
                } else
                    nmzci_printf("         holding: nothing yet (no GPU job since the start)\n");
                nmzci_json_bool("gpu_released", rel);
            }
        }
    }
    nmzci_reply_free(&rp);
    begin(&r, "server.info");
    if (nmzci_remote_call(st, &r, &rp) == 0) {
        /* the protocol both sides speak: the smaller minor of the two (PROTOCOL §5.4), as the handshake agreed it */
        const nmzp_client *c = nmzci_remote_client(st);
        char agreed[16], own[48] = "";
        snprintf(agreed, sizeof agreed, "%d.%d", c ? c->major : 0, c ? c->minor : 0);
        if (strcmp(agreed, NMZP_PROTOCOL)) snprintf(own, sizeof own, " (this program speaks %s)", NMZP_PROTOCOL);
        nmzci_printf("Server: %s %s, protocol %s%s, library %s; you are %s (session %s)\n", nmzp_get_str(rp.v, "name"),
               nmzp_get_str(rp.v, "version"), agreed, own, nmzp_get_str(rp.v, "library"),
               nmzp_get_str(nmzp_get(rp.v, "user"), "name"), nmzp_get_str(rp.v, "session"));
        nmzci_json_str("protocol", agreed);
    }
    nmzci_reply_free(&rp);
    return 0;
}

/* show importance: a job on the server, ranked and printed here */
/* an importance job's result as the library's struct (the program prints both alike) */
static void importance_clear(nmz_importance *imp) {
    int i;
    if (imp->names)
        for (i = 0; i < imp->n_groups; i++) free(imp->names[i]);
    free(imp->names);
    free(imp->size);
    free(imp->delta);
    free(imp->ci);
    free(imp->weight);
    free(imp->seeds);
    free(imp->repeat_delta);
    free(imp->target_base);
    free(imp->target_delta);
    free(imp->target_ci);
    memset(imp, 0, sizeof *imp);
}

static int importance_decode(const nmzp_val *res, nmz_importance *imp) {
    const nmzp_val *g = nmzp_get(res, "groups"), *seeds = nmzp_get(res, "seeds"), *tb = nmzp_get(res, "target_base");
    long long v = 0;
    size_t k, n = g && g->type == NMZP_ARRAY ? g->n : 0, t;
    memset(imp, 0, sizeof *imp);
    if (!n) return nmzci_fail("the server's importance result has no groups%s", NULL);
    imp->n_groups = (int)n;
    imp->samples = nmzp_get_int(res, "samples", &v) ? v : 0;
    imp->repeats = nmzp_get_int(res, "repeats", &v) ? (int)v : 0; /* (1..1000) */
    {
        int b = 0;
        imp->stopped = nmzp_get_bool(res, "stopped", &b) && b; /* a cancel's finished groups (an older server: repeats) */
    }
    imp->base_loss = num_or_nan(res, "base_loss");
    imp->scale_ratio = num_or_nan(res, "scale_ratio");
    imp->names = calloc(n, sizeof *imp->names);
    imp->size = calloc(n, sizeof *imp->size);
    imp->delta = calloc(n, sizeof *imp->delta);
    imp->ci = calloc(n, sizeof *imp->ci);
    imp->weight = calloc(n, sizeof *imp->weight);
    if (!imp->names || !imp->size || !imp->delta || !imp->ci || !imp->weight) return nmzci_fail("out of memory%s", NULL);
    /* a server with importance-outputs: the seeds, each repeat, each target's term */
    if (seeds && seeds->type == NMZP_ARRAY && (int)seeds->n == imp->repeats && imp->repeats > 0 &&
        (imp->seeds = calloc(seeds->n, sizeof *imp->seeds)) != NULL &&
        (imp->repeat_delta = calloc(n * seeds->n, sizeof *imp->repeat_delta)) != NULL)
        for (k = 0; k < seeds->n; k++) imp->seeds[k] = nmzp_int(seeds->items[k], &v) ? (uint64_t)v : 0;
    if (tb && tb->type == NMZP_ARRAY && tb->n > 0 && (imp->target_base = calloc(tb->n, sizeof *imp->target_base)) != NULL &&
        (imp->target_delta = calloc(n * tb->n, sizeof *imp->target_delta)) != NULL) {
        imp->n_targets = (int64_t)tb->n;
        if (nmzp_get(g->items[0], "targets_ci95") && (imp->target_ci = malloc(n * tb->n * sizeof *imp->target_ci)) != NULL)
            for (t = 0; t < n * tb->n; t++) imp->target_ci[t] = NAN; /* each target's 95% half-width, read below */
        for (t = 0; t < tb->n; t++)
            if (!nmzp_num(tb->items[t], &imp->target_base[t])) imp->target_base[t] = NAN;
    }
    for (k = 0; k < n; k++) {
        const nmzp_val *x = g->items[k], *rp = nmzp_get(x, "repeats"), *tg = nmzp_get(x, "targets");
        imp->names[k] = nmzci_strdup(nmzp_get_str(x, "name") ? nmzp_get_str(x, "name") : "?");
        imp->size[k] = nmzp_get_int(x, "inputs", &v) ? v : 0;
        imp->delta[k] = num_or_nan(x, "delta");
        imp->ci[k] = num_or_nan(x, "ci95");
        imp->weight[k] = num_or_nan(x, "weight_rms");
        for (t = 0; imp->repeat_delta && rp && t < rp->n && (int)t < imp->repeats; t++)
            if (!nmzp_num(rp->items[t], &imp->repeat_delta[k * imp->repeats + t])) imp->repeat_delta[k * imp->repeats + t] = NAN;
        for (t = 0; imp->target_delta && tg && t < tg->n && (int64_t)t < imp->n_targets; t++)
            if (!nmzp_num(tg->items[t], &imp->target_delta[k * (size_t)imp->n_targets + t]))
                imp->target_delta[k * (size_t)imp->n_targets + t] = NAN;
        {
            const nmzp_val *tc = nmzp_get(x, "targets_ci95");
            for (t = 0; imp->target_ci && tc && t < tc->n && (int64_t)t < imp->n_targets; t++)
                if (!nmzp_num(tc->items[t], &imp->target_ci[k * (size_t)imp->n_targets + t]))
                    imp->target_ci[k * (size_t)imp->n_targets + t] = NAN;
        }
    }
    return 0;
}

static int r_importance(nmzci_state *st, int argc, char **argv) {
    const char *data = NULL, *groups = NULL;
    int64_t repeats = 0;
    long long seed = -1;
    int64_t limit = 0, sample = 0;
    const char *ds = NULL;
    char *jid = NULL, *gbuf = NULL; /* (jid: the server's id, whole: it was jid[32]) */
    int i, rc = 1;
    req r;
    reply rp;
    follow s;
    nmzp_val *res = NULL;
    nmz_importance imp;
    nmzci_data_opts d;
    nmzci_data_defaults(&d);
    memset(&s, 0, sizeof s);
    memset(&imp, 0, sizeof imp);
    if (!nmzci_need_model(st)) return 1;
    for (i = 2; i < argc; i++) {
        int dr = nmzci_is_option(argv[i]) ? nmzci_data_option(argc, argv, &i, &d) : 0;
        if (dr < 0) return 1;
        if (dr) continue;
        if (!strcmp(argv[i], "--data") && i + 1 < argc) data = argv[++i];
        else if (!strcmp(argv[i], "--groups") && i + 1 < argc) groups = argv[++i];
        else if (!strcmp(argv[i], "--repeats") && i + 1 < argc) repeats = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--limit") && i + 1 < argc) limit = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--sample") && i + 1 < argc) sample = atoll(argv[++i]); /* N rows at random */
        else if (!strcmp(argv[i], "--header") || !strcmp(argv[i], "--no-header")) d.header = !strcmp(argv[i], "--header");
        else return nmzci_fail("unknown argument '%s' for show importance", argv[i]);
    }
    if (!data)
        return nmzci_fail("usage: show importance --data FILE [--groups SPEC|@FILE] [--repeats N] [--seed N] [--limit N]%s",
                        NULL);
    /* (before --groups @FILE's buffer is made: after it, this return leaked the buffer) */
    if (sample != 0 && sample < 2) return nmzci_fail("--sample N: 2 or more rows%s", "");
    if (groups && nmzci_groups_arg(groups, &gbuf)) return 1;
    if (nmzci_remote_client(st) && nmzci_fetch_caps(st)) goto out;
    if (nmzci_need_cap(st, "importance-jobs", "show importance") || (sample && nmzci_need_cap(st, "importance-partial", "--sample")) ||
        nmzci_selection_caps(st, &d) ||
        nmzci_remote_data(st, data, 1, 0, &ds))
        goto out;
    if ((groups || seed >= 0) && !nmzp_client_has(nmzci_remote_client(st), "importance-outputs")) {
        char *lacks = nmzci_server_lacks(st, NULL);
        nmzci_eprintf("note: %s runs %s, older than this program; it lacks: %s. There:\n"
                "  - an input belongs to one group only (a later group takes it from an earlier one)\n"
                "  - --seed %s: one generator draws every permutation of every group and repeat, so the same seed "
                "gives the same ranking there, but there is no seed per repeat (a repeat cannot be run alone) and "
                "the groups are not compared on the same draws\n"
                "  - there is no term per target\n",
                nmzci_remote_where(st), nmzci_server_build(st), NMZCI_S(lacks),
                seed >= 0 ? "still decides the permutations" : "(1 when not given) decides the permutations");
        free(lacks);
    }
    begin(&r, "jobs.importance");
    nmzp_mw_kstr(&r.w, "model", NMZCI_S(st->remote.model));
    nmzp_mw_kstr(&r.w, "dataset", ds);
    if (groups) nmzp_mw_kstr(&r.w, "groups", gbuf ? gbuf : groups);
    if (repeats > 0) nmzp_mw_kint(&r.w, "repeats", repeats);
    if (seed >= 0) nmzp_mw_kint(&r.w, "seed", seed);
    nmzci_req_size(st, &r, "--limit", limit);
    nmzci_req_size(st, &r, "--sample", sample);
    if (limit > 0) nmzp_mw_kint(&r.w, "limit", limit);
    if (sample > 0) nmzp_mw_kint(&r.w, "sample", sample);
    if (d.header >= 0) nmzp_mw_kbool(&r.w, "header", d.header);
    nmzci_put_selection(st, &r, &d);
    nmzci_device_arg(st, &r.w);
    nmzci_keep_alive_arg(st, &r.w);
    job_extras(st, &r.w);
    if (nmzci_remote_call(st, &r, &rp) != 0) {
        rc = nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp);
        goto out;
    }
    jid = nmzci_strdup(nmzp_get_str(rp.v, "id") ? nmzp_get_str(rp.v, "id") : "");
    nmzci_reply_free(&rp);
    if (!jid) {
        nmzci_fail("out of memory%s", "");
        goto out;
    }
    if (st->remote.detach) {
        rc = print_detached(st, jid, "importance", 0);
        goto out;
    }
    s.quiet = 1;
    if (follow_job(st, jid, &s)) goto out;
    res = s.result.len ? nmzp_decode(s.result.data, s.result.len, NULL, 0) : NULL;
    if (importance_decode(res, &imp)) goto out;
    nmzci_print_importance(&imp, data);
    if (nmzci_verbose()) nmzci_printf("(computed on %s, job %s)\n", nmzci_remote_where(st), jid);
    rc = 0;
out:
    importance_clear(&imp);
    nmzp_val_free(res);
    nmzci_follow_free(&s);
    free(gbuf);
    free(jid);
    return rc;
}

/* -------------------------------------------------------------- jobs wait MODEL */

/* a job's id, not a model's name: jN */
static int is_job_id(const char *s) {
    size_t k = 1;
    if (s[0] != 'j' || !s[1]) return 0;
    while (s[k] >= '0' && s[k] <= '9') k++;
    return !s[k];
}

typedef struct stage_job {
    char id[32];
    long long k;    /* its place in the plan, 1-based */
    double secs;    /* a finished one's time */
    int finished;
} stage_job;

static int cmp_stage(const void *a, const void *b) {
    long long x = ((const stage_job *)a)->k, y = ((const stage_job *)b)->k;
    return x < y ? -1 : x > y;
}

/* a finished stage in one line: its version, its losses, its time (*secs, when it succeeded) */
static int stage_end_line(nmzci_state *st, const stage_job *sj, long long n, double *secs) {
    reply rp;
    const char *state, *saved;
    const nmzp_val *res;
    double loss = NAN, val = NAN, el = 0;
    int ok;
    if (job_status(st, sj->id, &rp)) return 1;
    state = nmzp_get_str(rp.v, "state") ? nmzp_get_str(rp.v, "state") : "?";
    saved = nmzp_get_str(rp.v, "version_saved");
    res = nmzp_get(rp.v, "result");
    nmzp_get_num(res, "loss", &loss);
    nmzp_get_num(res, "val_loss", &val);
    nmzp_get_num(nmzp_get(rp.v, "progress"), "elapsed_s", &el);
    ok = !strcmp(state, "succeeded");
    nmzci_printf("  stage %lld/%lld  %-7s %s  %s", sj->k, n, sj->id, saved ? saved : "-", state); /* (round 6a: its whole
                                                                                                * name, MODEL@LABEL) */
    if (!isnan(loss)) nmzci_printf("  loss %.6g", loss);
    if (!isnan(val)) nmzci_printf("  val %.6g", val);
    if (ok) {
        nmzci_printf("  %s", CLI_DUR(el));
        *secs = el;
    }
    else if (nmzp_get_str(nmzp_get(rp.v, "error"), "message")) nmzci_printf(": %s", nmzp_get_str(nmzp_get(rp.v, "error"), "message"));
    nmzci_printf("\n");
    nmzci_flush(NMZC_OUT);
    nmzci_json_begin_obj(NULL);
    nmzci_json_str("job", sj->id);
    nmzci_json_int("stage", sj->k);
    nmzci_json_str("state", state);
    if (!isnan(loss)) nmzci_json_num("loss", loss);
    if (!isnan(val)) nmzci_json_num("val_loss", val);
    nmzci_json_num("elapsed_s", el);
    nmzci_json_end_obj();
    nmzci_reply_free(&rp);
    return ok ? 0 : 1;
}

/* jobs wait MODEL: the model's plan (the stages of the batch of its oldest unfinished job, or else its waiting
 * jobs in turn), followed in one live line (the stage, the job's own progress line, the time left for the stage
 * and for the plan), and a line for each stage as it ends */
static int wait_model(nmzci_state *st, const char *model) {
    reply rp;
    nmzp_val *it = NULL;
    stage_job *sj = NULL;
    long long n = 0, total;
    int m = 0, i, bad = 0;
    double sum = 0;
    int nsum = 0;
    char *batch = NULL; /* (whole: it was batch[64]) */
    int waits = 0;
    if (nmzci_plan_find(st, model, "", &batch, &it, &rp)) { /* (remote_ask.c: as a program finds it) */
        int rc = nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp);
        free(batch);
        return rc;
    }
    if (!batch && !(batch = nmzci_strdup(""))) {
        nmzp_val_free(it);
        return nmzci_fail("out of memory%s", NULL);
    }
    if (!it->n) {
        free(batch);
        nmzp_val_free(it);
        nmzci_printf("Model %s on %s: no job running or waiting\n", model, nmzci_remote_where(st));
        return 0;
    }
    sj = calloc(it->n, sizeof *sj);
    if (!sj) {
        nmzp_val_free(it);
        free(batch);
        return nmzci_fail("out of memory%s", NULL);
    }
    for (i = 0; i < (int)it->n; i++) {
        const nmzp_val *j = it->items[i], *sg = nmzp_get(j, "stage");
        const char *state = nmzp_get_str(j, "state") ? nmzp_get_str(j, "state") : "?";
        snprintf(sj[m].id, sizeof sj[m].id, "%s", nmzp_get_str(j, "id") ? nmzp_get_str(j, "id") : "?");
        sj[m].finished = job_ended(state);
        if (batch[0]) {
            nmzp_get_int(sg, "k", &sj[m].k);
            nmzp_get_int(sg, "n", &n);
        } else {
            sj[m].k = m + 1;
        }
        if (!strcmp(state, "succeeded") && nmzp_get_num(nmzp_get(j, "progress"), "elapsed_s", &sj[m].secs)) {
            sum += sj[m].secs; /* the pace of the stages done */
            nsum++;
        }
        m++;
    }
    nmzp_val_free(it);
    qsort(sj, (size_t)m, sizeof *sj, cmp_stage);
    total = batch[0] && n > 0 ? n : m;
    {
        int done = 0;
        for (i = 0; i < m; i++) done += sj[i].finished;
        if (batch[0]) nmzci_printf("Plan of model %s on %s: %lld stages (batch %s), %d done\n", model, nmzci_remote_where(st), total,
                          batch, done);
        else nmzci_printf("Model %s on %s: %d job%s to wait for\n", model, nmzci_remote_where(st), m, m == 1 ? "" : "s");
    }
    nmzci_json_str("model", model);
    nmzci_json_begin_arr("stages");
    for (i = 0; i < m && sj[i].finished; i++) {
    }
    if ((waits = i < m) != 0) detach_begin(st, sj[i].id); /* one stoppable wait for the stages left, between them too */
    for (i = 0; i < m; i++) {
        nmzci_prog line;
        if (sj[i].finished) { /* ended before: its line */
            double el = -1;
            bad |= stage_end_line(st, &sj[i], total, &el);
            continue;
        }
        nmzci_prog_init(&line, 0, 1, 0, 0, 0);
        snprintf(line.lead, sizeof line.lead, "stage %lld/%lld  ", sj[i].k, total);
        detach_begin(st, sj[i].id);
        for (;;) { /* the stage's status every second: on a terminal its line, the plan's time left after it */
            reply sr;
            const char *state;
            int ended;
            if (nmzci_stopped() || job_status(st, sj[i].id, &sr)) break;
            state = nmzp_get_str(sr.v, "state");
            ended = !state || job_ended(state);
            tell_job_state(sj[i].id, sr.v);
            if (!ended && line.tty) {
                double per = nsum ? sum / nsum : line.frac >= 0.01 ? (nmzci_now() - line.t0) / line.frac : -1;
                line.after = per >= 0 ? per * (double)(total - sj[i].k) : -1;
                draw_status(&line, sr.v);
            }
            nmzci_reply_free(&sr);
            if (ended) break;
            nmzci_sleep_ms(CX->poll_ms); /* client.conf's poll_ms (1000) */
        }
        detach_end(st);
        nmzci_prog_end(&line);
        if (detached_by_stop()) {
            detach_end(st); /* (the wait's) */
            free(sj);
            free(batch);
            return 130;
        }
        {
            double el = -1;
            bad |= stage_end_line(st, &sj[i], total, &el);
            if (el >= 0) { /* the plan's pace, with this stage */
                sum += el;
                nsum++;
            }
        }
    }
    if (waits) detach_end(st);
    nmzci_json_end_arr();
    free(sj);
    free(batch);
    return bad;
}

/* jobs wait ID...: each job followed to its end, its outcome printed as
 * the command that made it would; 0 when every one succeeded */
/* jobs show ID --follow: the job's progress line, live, then its end as `jobs wait` says it */
int nmzci_remote_jobs_follow(nmzci_state *st, const char *id) {
    char *ids[1];
    ids[0] = (char *)id;
    return nmzci_remote_jobs_wait(st, 1, ids, 1);
}

/* jobs wait: each job's progress line until it ends (watch_job), then its end in a line, as an attached command
 * says it */
int nmzci_remote_jobs_wait(nmzci_state *st, int n, char **ids, int count) {
    int k, ok = 0;
    for (k = 0; k < n; k++) {
        follow s;
        nmzp_val *res;
        if (!is_job_id(ids[k])) { /* a model: its plan */
            int w = wait_model(st, ids[k]);
            if (w == 130) return 130; /* stopped: the plan goes on */
            ok += !w;
            continue;
        }
        memset(&s, 0, sizeof s);
        s.quiet = 1; /* the line is watch_job's */
        s.every = 1;
        s.loss = s.acc = s.vloss = s.target = s.psnr = s.vpsnr = NAN;
        s.t0 = nmzci_now();
        /* one stoppable wait from before the first request to its end: a Ctrl-C between the progress line and the
         * end's subscription, or while it connects, detaches as one during them does (the job goes on) */
        detach_begin(st, ids[k]);
        if (watch_job(st, ids[k])) { /* the progress line until it ends; then its end, as before */
            detach_end(st);
            return 130;
        }
        {
            int f = follow_job(st, ids[k], &s);
            detach_end(st);
            if (f) {
                nmzci_follow_free(&s);
                if (f == 130) return 130; /* stopped: the job goes on */
                continue;
            }
        }
        res = s.result.len ? nmzp_decode(s.result.data, s.result.len, NULL, 0) : NULL;
        if (!strcmp(s.type, "train")) { /* the job, then train's own one-line summary */
            nmzci_train_end te;
            if (!s.has_early) s.early = s.best > 0 && s.best < s.epochs && s.max_epochs > 0 && s.epochs < s.max_epochs;
            nmzci_printf("Job %s (train of %s on %s): ", ids[k], NMZCI_S(s.model), NMZCI_S(s.dataset));
            memset(&te, 0, sizeof te);
            te.converged = s.converged;
            te.early = s.early;
            te.in_training = s.in_training;
            te.epochs = (int64_t)s.epochs;
            te.best = (int64_t)s.best;
            te.loss = s.loss;
            te.target = s.target;
            te.acc = s.acc;
            te.vloss = s.vloss;
            te.vacc = s.vacc;
            te.psnr = s.psnr;
            te.vpsnr = s.vpsnr;
            te.ce = s.ce;
            te.secs = s.secs >= 0 ? s.secs : nmzci_now() - s.t0;
            te.where = nmzci_remote_on(st, NULL);
            nmzci_print_train_summary(&te);
            nmzci_print_val_parts(NULL, 0, &s.vparts); /* (round 6a: several validation datasets, numbered) */
            if (NMZCI_S(s.out)[0]) nmzci_printf("  trained model: %s\n", s.out);
            ok++;
        } else if (!strcmp(s.type, "predict")) {
            long long rows = 0;
            nmzci_printf("Job %s (%s of %s on %s) succeeded%s:\n  ", ids[k], s.type, NMZCI_S(s.model), NMZCI_S(s.dataset),
                         nmzci_remote_on(st, NULL));
            double loss = NAN, acc = NAN;
            nmzp_get_int(res, "rows", &rows);
            nmzci_printf("%lld row%s predicted; `jobs output %s --out FILE.csv` fetches %s", rows, CLI_S(rows), ids[k], rows == 1 ? "it" : "them");
            if (nmzp_get_num(res, "loss", &loss)) {
                nmzp_get_num(res, "accuracy", &acc);
                nmzci_printf("\n  loss %.6g   ", loss);
                nmzci_print_acc(acc);
            }
            nmzci_printf("\n");
            ok++;
        } else if (!strcmp(s.type, "collect")) { /* (round 6d) a file into a collection */
            long long added = 0, first = -1, last = -1;
            const nmzp_val *rg = nmzp_get(res, "ids");
            size_t q;
            nmzp_get_int(res, "added", &added);
            for (q = 0; rg && rg->type == NMZP_ARRAY && q < rg->n; q++) { /* [[first, last], ...] */
                long long a = -1, b = -1;
                if (!rg->items[q] || rg->items[q]->type != NMZP_ARRAY || rg->items[q]->n < 2) continue;
                nmzp_int(rg->items[q]->items[0], &a);
                nmzp_int(rg->items[q]->items[1], &b);
                if (first < 0 || a < first) first = a;
                if (b > last) last = b;
            }
            nmzci_printf("Job %s (collect of %s into collection %s by %s) succeeded%s: %lld item%s", ids[k],
                         nmzp_get_str(res, "file") ? nmzp_get_str(res, "file") : "a file",
                         nmzp_get_str(res, "collection") ? nmzp_get_str(res, "collection") : "?", NMZCI_S(s.model),
                         nmzci_remote_on(st, NULL), added, CLI_S(added));
            if (first >= 0) nmzci_printf(" (ids %lld to %lld)", first, last);
            nmzci_printf("\n");
            ok++;
        } else {
            nmz_importance imp;
            int cut = !strcmp(s.state, "cancelled");
            nmzci_printf("Job %s (%s of %s on %s) %s%s:\n  ", ids[k], s.type, NMZCI_S(s.model), NMZCI_S(s.dataset),
                   cut ? "cancelled, with the groups it finished" : "succeeded", nmzci_remote_on(st, NULL));
            if (!importance_decode(res, &imp)) {
                nmzci_print_importance(&imp, NMZCI_S(s.dataset));
                ok += !cut;
            }
            importance_clear(&imp);
        }
        nmzci_json_begin_obj(ids[k]);
        nmzci_json_str("type", s.type);
        nmzci_json_str("state", s.state);
        nmzci_json_end_obj();
        nmzp_val_free(res);
        nmzci_follow_free(&s);
        nmzci_flush(NMZC_OUT);
    }
    if (n > 1) nmzci_printf("%d of %d job(s) succeeded\n", ok, n);
    nmzci_json_int("succeeded", ok);
    if (count) nmzci_json_int("jobs", n);
    return ok == n ? 0 : 1;
}

/* (round 6d) a job the command has just made (a collection's collect job), as train follows its job: --detach
 * returns once the server has started it (print_detached); else its progress line from its status (the server's
 * done/total/unit) until it ends, then its end: 0 with *result its result (decoded, to free; NULL: none), 1 failed
 * (said), 130 stopped (the job goes on) */
int nmzci_remote_job_run(nmzci_state *st, const char *jid, const char *what, nmzp_val **result) {
    follow s;
    int f;
    *result = NULL;
    if (st->remote.detach) return print_detached(st, jid, what, 0);
    memset(&s, 0, sizeof s);
    s.quiet = 1; /* the line is watch_job's */
    s.every = 1;
    s.loss = s.acc = s.vloss = s.target = s.psnr = s.vpsnr = NAN;
    s.t0 = nmzci_now();
    detach_begin(st, jid);
    if (watch_job(st, jid)) {
        detach_end(st);
        return 130;
    }
    f = follow_job(st, jid, &s);
    detach_end(st);
    if (!f && s.result.len) *result = nmzp_decode(s.result.data, s.result.len, NULL, 0);
    nmzci_follow_free(&s);
    return f;
}

/* jobs output ID [--out FILE]: a predict job's rows */
/* an importance job's ranking: its result (a cancel's: the groups it finished), or while it runs the groups
 * finished so far; 1: not an importance job (rows to fetch) */
static int importance_output(nmzci_state *st, const char *id, const char *path, int *rc) {
    reply rp;
    const nmzp_val *res, *part;
    const char *state, *type, *data;
    nmz_importance imp;
    long long total = 0;
    if (job_status(st, id, &rp)) return 1; /* the rows' request says what is wrong */
    type = nmzp_get_str(rp.v, "type");
    if (!type || strcmp(type, "importance")) {
        nmzci_reply_free(&rp);
        return 1;
    }
    res = nmzp_get(rp.v, "result");
    part = nmzp_get(rp.v, "partial");
    state = nmzp_get_str(rp.v, "state") ? nmzp_get_str(rp.v, "state") : "?";
    data = nmzp_get_str(rp.v, "dataset") ? nmzp_get_str(rp.v, "dataset") : "?";
    if (res && nmzp_is_nil(res)) res = NULL;
    if (path && strcmp(path, "-")) {
        *rc = nmzci_fail("an importance job's output is its ranking, printed (--json for its numbers), not a file: drop "
                       "--out%s", "");
    } else if (!res && !part) {
        nmzci_eprintf("error: job %s (importance, %s) has no group finished yet\n", id, state);
        *rc = 1;
    } else if (!(*rc = importance_decode(res ? res : part, &imp))) {
        nmzp_get_int(res ? res : part, "groups_total", &total);
        if (total > imp.n_groups)
            nmzci_printf("Job %s (%s): the %d group%s finished of %lld\n", id, state, imp.n_groups, CLI_S(imp.n_groups), total);
        nmzci_print_importance(&imp, data);
        importance_clear(&imp);
    }
    nmzci_reply_free(&rp);
    return 0;
}

int nmzci_remote_jobs_output(nmzci_state *st, const char *id, const char *path) {
    req r;
    reply rp;
    nmzp_buf data;
    part_sink sink;
    char part[1100], sha[65] = "", got[65];
    long long size = -1;
    int done = 0, i, resume, restarted = 0;
    if (!importance_output(st, id, path, &done)) return done;
    if (!path || !strcmp(path, "-")) { /* the output */
        nmzp_buf_init(&data);
        begin(&r, "jobs.output");
        nmzp_mw_kstr(&r.w, "id", id);
        i = nmzci_remote_download(st, &r, &data, &rp);
        if (i != 0) {
            int rc = nmzci_server_error(st, &rp);
            nmzci_reply_free(&rp);
            nmzp_buf_free(&data);
            return rc;
        }
        nmzci_reply_free(&rp);
        nmzci_fwrite_out(data.data, 1, data.len);
        nmzp_buf_free(&data);
        return 0;
    }
    /* --out FILE: into FILE.part as it arrives, then checked whole (the SHA-256 the server gave) and named FILE; a
     * download that broke off goes on from what FILE.part holds, the next time (download-resume), as save does */
    snprintf(part, sizeof part, "%s.part", path);
    if (nmzci_fetch_caps(st)) return 1;
    resume = nmzp_client_has(nmzci_remote_client(st), "download-resume");
    memset(&rp, 0, sizeof rp);
    for (;;) {
        long long have = resume ? nmzci_file_size(part) : -1;
        sink.n = have > 0 ? have : 0;
        if (!(sink.f = nmzci_fopen(part, sink.n ? "ab" : "wb"))) return nmzci_fail("cannot write %s", part);
        begin(&r, "jobs.output");
        nmzp_mw_kstr(&r.w, "id", id);
        if (sink.n) nmzp_mw_kint(&r.w, "offset", sink.n); /* the rest of what a download began */
        if (sink.n) nmzci_printf("(resuming the output of job %s at %.1f MiB: %s holds what came before)\n", id,
                                 sink.n / 1048576.0, part);
        nmzci_reply_free(&rp);
        sink.rp = &rp;
        nmzci_transfer_begin(NMZC_TRANSFER_RECEIVING, path, 0, sink.n);
        i = nmzci_remote_download_to(st, &r, part_write, &sink, &rp);
        nmzci_transfer_end();
        if (fclose(sink.f)) i = -1;
        if (rp.v && nmzp_get_str(rp.v, "sha256")) snprintf(sha, sizeof sha, "%s", nmzp_get_str(rp.v, "sha256"));
        if (rp.v) nmzp_get_int(rp.v, "size", &size);
        if (i == 0) {
            if (!sha[0] || (!part_sha256(part, got) && !strcmp(got, sha) && (size < 0 || nmzci_file_size(part) == size)))
                break; /* whole (a server that gives no SHA-256: as it came) */
            if (restarted || !sink.n) {
                nmzci_reply_free(&rp);
                return nmzci_fail("the output downloaded is not the one the server described (its SHA-256 differs): "
                                  "`jobs output` again%s", NULL);
            }
            nmzci_remove_file(part); /* a part of another output: from the start */
            restarted = 1;
            continue;
        }
        if (rp.status == 1 && sink.n && !strcmp(rp.e.name, "bad_request") && strstr(nmzp_error_message(&rp.e), "offset") && !restarted++) {
            nmzci_remove_file(part); /* a part longer than this output: from the start */
            continue;
        }
        {
            int rc = nmzci_server_error(st, &rp);
            if (rp.status != 1 && resume && nmzci_file_size(part) > 0)
                nmzci_eprintf("  (%s keeps what came: the same command goes on from it)\n", part);
            nmzci_reply_free(&rp);
            return rc;
        }
    }
    nmzci_reply_free(&rp);
    if (nmzci_replace_file(part, path)) return nmzci_fail("cannot write %s", path);
    nmzci_wrote_file("jobs output", path); /* one line */
    return 0;
}

/* release (admin): the server gives the GPU's memory back now */
static int r_release(nmzci_state *st, int argc, char **argv) {
    req r;
    reply rp;
    double freed = 0, held = 0;
    int ctx = 0;
    (void)argv;
    if (argc > 1) return nmzci_fail("release takes no arguments%s", NULL);
    if (nmzci_remote_client(st) && nmzci_fetch_caps(st)) return 1;
    if (nmzci_need_cap(st, "gpu-release", "release")) return 1;
    begin(&r, "server.release");
    if (nmzci_remote_call(st, &r, &rp) != 0) {
        int rc = nmzci_server_error(st, &rp);
        nmzci_reply_free(&rp);
        return rc;
    }
    nmzp_get_num(rp.v, "freed_mb", &freed);
    nmzp_get_num(rp.v, "held_mb", &held);
    nmzp_get_bool(rp.v, "context_released", &ctx);
    nmzci_printf("Released the GPU of %s: %.1f MiB given back%s; %.1f MiB still held by models in use\n", nmzci_remote_where(st),
           freed, ctx ? ", and the CUDA context" : "", held);
    nmzci_json_num("freed_mb", freed);
    nmzci_json_num("held_mb", held);
    nmzci_json_bool("context_released", ctx);
    nmzci_reply_free(&rp);
    return 0;
}

/* --------------------------------------------------------------- the dispatcher */

/* --detach and --queue-batch B: options of the program, not of the job */
static int job_options(nmzci_state *st, int *argc, char **argv) {
    int k = 1, j, is_job;
    const char *c = argv[0];
    st->remote.detach = 0;
    free(st->remote.queue_batch);
    free(st->remote.tags);
    st->remote.queue_batch = st->remote.tags = NULL;
    st->remote.n_tags = 0;
    if (!strcmp(c, "jobs") || !strcmp(c, "batch")) return 0; /* there --queue-batch B filters the list */
    while (k < *argc) {
        int take = 0;
        if (!strcmp(argv[k], "--detach")) {
            st->remote.detach = 1;
            take = 1;
        } else if (!strcmp(argv[k], "--queue-batch") || !strncmp(argv[k], "--queue-batch=", 14)) {
            const char *v = argv[k][13] == '=' ? argv[k] + 14 : k + 1 < *argc ? argv[k + 1] : NULL;
            if (!v || !*v) return nmzci_fail("--queue-batch needs a batch id (`batch create LABEL` makes one)%s", "");
            if (nmzci_set_str(&st->remote.queue_batch, v)) return nmzci_fail("out of memory%s", ""); /* (whole) */
            take = argv[k][13] == '=' ? 1 : 2;
        } else if (!strcmp(argv[k], "--tag") && k + 1 < *argc) { /* repeatable, any number (a server before
                                                                    * no-fixed-limits: at most 4, below) */
            char *all;
            if (!argv[k + 1][0]) { /* (an empty one names nothing, as before) */
                take = 2;
                goto taken;
            }
            all = nmzci_aprintf("%s%s%s", NMZCI_S(st->remote.tags), st->remote.tags ? "," : "", argv[k + 1]);
            if (!all) return nmzci_fail("out of memory%s", "");
            free(st->remote.tags);
            st->remote.tags = all;
            st->remote.n_tags++;
            take = 2;
        }
    taken:
        if (!take) {
            k++;
            continue;
        }
        for (j = k; j + take < *argc; j++) argv[j] = argv[j + take];
        *argc -= take;
    }
    if (!st->remote.detach && !st->remote.queue_batch && !st->remote.tags) return 0;
    if (!strcmp(c, "collections") && *argc > 1 && !strcmp(argv[1], "add")) { /* (round 6d) its files' collect jobs */
        if (st->remote.queue_batch || st->remote.tags)
            return nmzci_fail("--queue-batch and --tag are for training and the other jobs of a model, not the collect "
                              "jobs of collections add (--detach is)%s", "");
        return 0;
    }
    is_job = !strcmp(c, "train") || !strcmp(c, "test") || (!strcmp(c, "show") && *argc > 1 && !strcmp(argv[1], "importance"));
    if (!strcmp(c, "predict"))
        for (j = 1; j < *argc; j++) is_job |= !strcmp(argv[j], "--data");
    if (!is_job)
        return nmzci_fail("--detach, --queue-batch and --tag are for the commands that run as jobs on the server: train, test, "
                        "predict --data, show importance and collections add --file (not `%s`)", c);
    if (st->remote.queue_batch) {
        if (nmzci_remote_client(st) && nmzci_fetch_caps(st)) return 1;
        if (nmzci_need_cap(st, "batches", "--queue-batch")) return 1;
    }
    if (st->remote.tags && ((nmzci_remote_client(st) && nmzci_fetch_caps(st)) || nmzci_need_cap(st, "job-tags", "--tag"))) return 1;
    if (st->remote.tags) { /* a server before no-fixed-limits: at most 4 tags of at most 24 characters (round 5c) */
        const char *p = st->remote.tags;
        char *what = nmzci_aprintf("--tag: %d tags", st->remote.n_tags);
        int bad = nmzci_old_limit(st, what ? what : "--tag", st->remote.n_tags, NMZCI_OLD_TAGS, "at most 4 tags on a job");
        free(what);
        while (!bad && *p) {
            size_t len = strcspn(p, ",");
            if (len > NMZCI_OLD_TAG_MAX) {
                what = nmzci_aprintf("--tag '%.*s' has %zu characters", (int)len, p, len);
                bad = nmzci_old_limit(st, what ? what : "--tag", (long long)len, NMZCI_OLD_TAG_MAX,
                                      "a tag of at most 24 characters");
                free(what);
            }
            p += len + (p[len] ? 1 : 0);
        }
        if (bad) return 1;
    }
    return 0;
}

/* commands that run here only: they follow every number of one pass, or change a model in ways a server's
 * jobs do not */
int nmzci_remote_run(nmzci_state *st, int argc, char **argv, int *handled) {
    const char *c = argv[0];
    *handled = 1;
    if (job_options(st, &argc, argv)) return 1;
    if (!strcmp(c, "new")) { /* a preset is the program's: its arguments are sent */
        nmzci_args pa;
        int rc;
        if (nmzci_preset_args(argc, argv, &pa)) return 1;
        rc = r_new(st, pa.argc, pa.argv);
        nmzci_args_free(&pa);
        return rc;
    }
    if (!strcmp(c, "tokenize")) return nmzci_cmd_tokenize(st, argc, argv); /* (round 6a: cmd_vocab.c) */
    if (!strcmp(c, "vocab")) return nmzci_cmd_vocab(st, argc, argv);
    if (!strcmp(c, "collections")) return nmzci_cmd_collections(st, argc, argv); /* (round 6d: cmd_collect.c; --detach */
    if (!strcmp(c, "search")) return nmzci_cmd_search(st, argc, argv);          /* taken out above) */
    if (!strcmp(c, "embed")) return nmzci_cmd_embed(st, argc, argv);
    if (!strcmp(c, "load")) return r_load(st, argc, argv);
    if (!strcmp(c, "save")) return r_save(st, argc, argv);
    if (!strcmp(c, "train")) return r_train(st, argc, argv);
    if (!strcmp(c, "test")) return nmzci_r_test(st, argc, argv);
    if (!strcmp(c, "predict")) return nmzci_r_predict(st, argc, argv);
    if (!strcmp(c, "generate")) return nmzci_r_generate(st, argc, argv);
    if (!strcmp(c, "trace") || !strcmp(c, "step")) { /* the views are made there (trace, step --verbose); a file of
                                                        * every value (--out) and a step's two lines come back here */
        int i, out = 0, print = !strcmp(c, "trace") || nmzci_verbose() || nmzci_full();
        for (i = 1; i < argc; i++) out |= !strcmp(argv[i], "--out");
        if (out || !print) return c[0] == 't' ? r_trace(st, argc, argv) : r_step(st, argc, argv);
        if (!nmzci_need_model(st) || nmzci_need_cap(st, "trace-views", c) || nmzci_fetch(st)) return 1; /* the structure: the sample */
        *handled = 0;
        return 0;
    }
    if (!strcmp(c, "gradcheck")) return r_gradcheck(st, argc, argv);
    if (!strcmp(c, "reinit")) return r_reinit(st, argc, argv);
    if (!strcmp(c, "release")) return r_release(st, argc, argv);
    if (!strcmp(c, "show") && argc > 1 && !strcmp(argv[1], "importance")) return r_importance(st, argc, argv);
    if (!strcmp(c, "clear")) {
        free(st->remote.model);
        st->remote.model = NULL;
        st->remote.fetched = 0, st->remote_serial++;
        nmzci_replace_net(st, NULL, NULL);
        nmzci_printf("No model selected on %s.\n", nmzci_remote_where(st));
        return 0;
    }
    {
        int rc = cmd_server_run(st, argc, argv, handled);
        if (*handled) return rc;
        *handled = 1;
    }
    if (!strcmp(c, "show")) {
        const char *view = argc > 1 ? argv[1] : "";
        int a;
        if (nmzci_is_explore_view(argc, argv)) return nmzci_show_explore(st, argc, argv); /* (round 6c) slices only */
        if (!strcmp(view, "device")) return show_device_remote(st);
        if (!strcmp(view, "storage")) return nmzci_remote_show_storage(st, argc, argv);
        if (!strcmp(view, "vocab") && nmzci_full()) { /* (round 6a) a server's listing, page after page */
            int rc = nmzci_r_show_vocab_full(st, handled);
            if (*handled) return rc;
            *handled = 1;
        }
        if (!nmzci_need_model(st) || nmzci_fetch(st)) return 1; /* the structure: names, shapes, vocabulary, classes */
        if (!strcmp(view, "weights") || !strcmp(view, "--weights")) { /* the values it prints, no more */
            int every = 0;
            every = nmzci_full();
            for (a = 2; a < argc; a++) every |= !strcmp(argv[a], "--out");
            if (nmzci_fetch_values(st, NULL, 0, every ? 0 : 12)) return 1;
        } else if (!strcmp(view, "filters")) { /* the convolution layers' kernels */
            int n = nmz_net_layer_count(st->net), k = 0, *idx = malloc(sizeof(int) * (size_t)(n + 1)), rc;
            if (!idx) return nmzci_fail("out of memory%s", NULL);
            for (a = 0; a < n; a++)
                if (!strcmp(nmz_layer_type(nmz_net_layer(st->net, a)), "conv2d")) idx[k++] = a;
            rc = k ? nmzci_fetch_values(st, idx, k, 0) : 0;
            free(idx);
            if (rc) return 1;
        }
        if (nmzci_verbose())
            nmzci_printf("(model %s on %s, version %" PRId64 ": its structure and the values shown; computed there)\n",
                   NMZCI_S(st->remote.model), nmzci_remote_where(st), st->remote.fetched);
        *handled = 0; /* the program's own views; what they compute, the server computes (show sample:
                       * remote_predict_one; gates, attention: remote_gate_stats, remote_attention_stats) */
        return 0;
    }
    if (!strcmp(c, "set")) { /* set device: the device asked of the server from now on; else the model's settings */
        int k, device = 0, other = 0;
        if (nmzci_set_pairs(argc, argv)) return 1;
        for (k = 1; k < argc; k += 2) {
            if (!strcmp(argv[k], "device")) device = 1;
            else other = 1;
        }
        if (device && other) return nmzci_fail("set device on its own, then the model's settings%s", NULL);
        if (device) {
            *handled = 0;
            return 0;
        }
        return r_set(st, argc, argv);
    }
    if (!strcmp(c, "import")) return r_import(st, argc, argv);
    if (!strcmp(c, "chat")) { /* the program's chat, its turns answered by a session on the server */
        if (!nmzci_need_model(st) || nmzci_need_cap(st, "chat", "chat") || nmzci_fetch(st)) return 1;
        *handled = 0;
        return 0;
    }
    if (!strcmp(c, "compare")) {
        *handled = 0; /* the program's compare: each model's structure and its trace from the server */
        return 0;
    }
    *handled = 0; /* help, quit, exit */
    return 0;
}
