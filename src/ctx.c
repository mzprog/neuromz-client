/* ctx.c — the interface (neuromz_client.h): contexts, what a command writes, stopping, the command line.
 *
 * A command writes through nmzci_write, which hands the bytes to the caller's write callback or, while the
 * output is JSON, keeps them (the command's step says what they said). Nothing here prints or reads a
 * terminal: whatever a terminal would give (a password, a line) comes from the caller. */
#include "client.h"
#include "ctx.h"
#include "nmzp.h"

#include <math.h>
#include <stdarg.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

#include "nmzc_layer_build_id.h"

#if defined(_MSC_VER) && !defined(__clang__)
#define NMZC_TLS __declspec(thread)
#else
#define NMZC_TLS _Thread_local
#endif

static NMZC_TLS nmzc_ctx *t_cur;

static void start_free(nmzc_ctx *c);

const char *nmzc_version(void) { return NMZC_VERSION; }
const char *nmzc_build(void) { return NMZC_LAYER_BUILD_ID; }

nmzc_ctx *nmzci_cur(void) { return t_cur; }

/* the library's CPU kernels and GPU driver on this thread: those of the context that runs (another context of the
 * program has its own); and where the CUDA module is looked for: the context's cuda_module ("": none; the library
 * loads the module once per process, so the context that asks first decides) */
static void apply_settings(const nmzc_ctx *ctx) {
    nmz_cpu_kernels_set_thread(ctx ? ctx->cpu_kernels : -1);
    nmz_gpu_driver_set_thread(ctx ? ctx->gpu_driver : -1);
    nmz_cuda_module_set(ctx && ctx->cuda_module ? ctx->cuda_module : "");
}

static void publish(nmzc_ctx *ctx);
static void views_free(nmzc_ctx *ctx);

nmzc_ctx *nmzci_enter(nmzc_ctx *ctx) {
    nmzc_ctx *before = t_cur;
    if (ctx && ctx->lock) { /* (a call of another thread on ctx: this one waits for it to end) */
        nmzci_lock_take(ctx->lock);
        ctx->lock_depth++;
    }
    t_cur = ctx;
    apply_settings(ctx);
    return before;
}

void nmzci_leave(nmzc_ctx *before) {
    nmzc_ctx *ctx = t_cur;
    if (ctx && ctx->lock) {
        if (ctx->lock_depth == 1 && !ctx->dying) publish(ctx); /* (the last call leaves: what it changed is seen) */
        ctx->lock_depth--;
        nmzci_lock_give(ctx->lock);
    }
    t_cur = before;
    apply_settings(before);
}

/* ------------------------------------------------------------ buffers */

void nmzci_sbuf_put(nmzci_sbuf *b, const char *s, size_t n) {
    if (b->n + n + 1 > b->cap) {
        size_t nc = b->cap ? b->cap * 2 : 4096;
        char *q;
        while (nc < b->n + n + 1) nc *= 2;
        if (!(q = realloc(b->p, nc))) return;
        b->p = q;
        b->cap = nc;
    }
    memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = '\0';
}

void nmzci_sbuf_free(nmzci_sbuf *b) {
    free(b->p);
    b->p = NULL;
    b->n = b->cap = 0;
}

static char *sbuf_take(nmzci_sbuf *b) {
    char *p = b->p;
    if (!p && (p = malloc(1)) != NULL) p[0] = '\0';
    b->p = NULL;
    b->n = b->cap = 0;
    return p;
}

static char *dup_str(const char *s) {
    size_t n;
    char *d;
    if (!s) return NULL;
    n = strlen(s);
    if ((d = malloc(n + 1)) != NULL) memcpy(d, s, n + 1);
    return d;
}

/* ------------------------------------------------------------ output */

void nmzci_write(int stream, const char *p, size_t n) {
    nmzc_ctx *c = CX;
    if (!n || !c) return;
    if (stream != NMZC_TRACE && c->capturing) {
        nmzci_sbuf_put(stream == NMZC_OUT ? &c->cap_out : &c->cap_err, p, n);
        return;
    }
    if (stream == NMZC_ERR && c->recording) nmzci_sbuf_put(&c->rec_err, p, n);
    if (c->cb.write) c->cb.write(c->cb.user, stream, p, n);
}

void nmzci_flush(int stream) {
    nmzc_ctx *c = CX;
    if (c && !c->capturing && c->cb.flush) c->cb.flush(c->cb.user, stream);
}

static int vput(int stream, const char *fmt, va_list ap) {
    char small[1024], *big = NULL;
    va_list cp;
    int n;
    va_copy(cp, ap);
    n = vsnprintf(small, sizeof small, fmt, cp);
    va_end(cp);
    if (n < 0) return n;
    if ((size_t)n < sizeof small) {
        nmzci_write(stream, small, (size_t)n);
        return n;
    }
    if (!(big = malloc((size_t)n + 1))) return -1;
    vsnprintf(big, (size_t)n + 1, fmt, ap);
    nmzci_write(stream, big, (size_t)n);
    free(big);
    return n;
}

int nmzci_vprintf(const char *fmt, va_list ap) { return vput(NMZC_OUT, fmt, ap); }
int nmzci_veprintf(const char *fmt, va_list ap) { return vput(NMZC_ERR, fmt, ap); }

int nmzci_printf(const char *fmt, ...) {
    va_list ap;
    int n;
    va_start(ap, fmt);
    n = vput(NMZC_OUT, fmt, ap);
    va_end(ap);
    return n;
}

int nmzci_eprintf(const char *fmt, ...) {
    va_list ap;
    int n;
    va_start(ap, fmt);
    n = vput(NMZC_ERR, fmt, ap);
    va_end(ap);
    return n;
}

int nmzci_putchar(int c) {
    char b = (char)c;
    nmzci_write(NMZC_OUT, &b, 1);
    return (unsigned char)c;
}

int nmzci_fputc_out(int c) { return nmzci_putchar(c); }

int nmzci_fputc_err(int c) {
    char b = (char)c;
    nmzci_write(NMZC_ERR, &b, 1);
    return (unsigned char)c;
}

int nmzci_puts(const char *s) {
    nmzci_write(NMZC_OUT, s, strlen(s));
    nmzci_write(NMZC_OUT, "\n", 1);
    return 1;
}

int nmzci_fputs_out(const char *s) {
    nmzci_write(NMZC_OUT, s, strlen(s));
    return 1;
}

int nmzci_fputs_err(const char *s) {
    nmzci_write(NMZC_ERR, s, strlen(s));
    return 1;
}

size_t nmzci_fwrite_out(const void *p, size_t size, size_t n) {
    nmzci_write(NMZC_OUT, (const char *)p, size * n);
    return n;
}

size_t nmzci_fwrite_err(const void *p, size_t size, size_t n) {
    nmzci_write(NMZC_ERR, (const char *)p, size * n);
    return n;
}

void nmzci_trace_line(const char *line) { nmzci_write(NMZC_TRACE, line, strlen(line)); }

FILE *nmzci_out_file(void) { return tmpfile(); }

void nmzci_out_file_end(FILE *f) {
    char buf[8192];
    size_t n;
    if (!f) return;
    fflush(f);
    rewind(f);
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) nmzci_write(NMZC_OUT, buf, n);
    fclose(f);
}

void nmzci_capture_begin(int json) {
    nmzc_ctx *c = CX;
    nmzci_sbuf_free(&c->cap_out);
    nmzci_sbuf_free(&c->cap_err);
    nmzci_sbuf_free(&c->rec_err);
    c->capturing = json != 0;
    c->recording = 1;
    nmzci_failure_clear(c); /* (of this command) */
    c->transfer_stopped = 0;
    free(c->job_told);
    free(c->job_state_told);
    c->job_told = c->job_state_told = NULL;
}

void nmzci_capture_end(char **out_text, char **err_text) {
    nmzc_ctx *c = CX;
    if (c->capturing) {
        *out_text = sbuf_take(&c->cap_out);
        *err_text = sbuf_take(&c->cap_err);
    } else {
        *out_text = NULL;
        *err_text = sbuf_take(&c->rec_err);
    }
    { /* its first error, for nmzc_failure_get */
        const char *err = *err_text ? *err_text : "", *at = !strncmp(err, "error: ", 7) ? err : strstr(err, "\nerror: ");
        if (at) {
            at += *at == '\n' ? 8 : 7;
            nmzci_failure_message(c, at, strcspn(at, "\n"));
        }
    }
    c->capturing = c->recording = 0;
    nmzci_sbuf_free(&c->rec_err);
}

void nmzci_capture_keep(const char *out, const char *err) {
    nmzc_ctx *c = CX;
    free(c->last_out);
    free(c->last_err);
    c->last_out = dup_str(out ? out : "");
    c->last_err = dup_str(err ? err : "");
}

/* ------------------------------------------------------------ the caller's facts */

int nmzci_stdout_is_tty(void) { return CX->stdout_terminal; }
int nmzci_stdin_is_tty(void) { return CX->stdin_terminal; }

char *nmzci_read_password(const char *prompt) {
    nmzc_ctx *c = CX;
    char *pw;
    if (c->cb.read_password) return c->cb.read_password(c->cb.user, prompt); /* whole */
    if (!c->cb.read_secret) return NULL;
    /* a program of before 2.0.0's round 5a: its callback fills a buffer, of the size the layer gave it then */
    if (!(pw = calloc(1, NMZCI_SECRET_ROOM))) return NULL;
    if (c->cb.read_secret(c->cb.user, prompt, pw, NMZCI_SECRET_ROOM)) {
        nmzci_wipe_free(&pw);
        return NULL;
    }
    return pw;
}

int nmzci_confirm(const char *question) {
    nmzc_ctx *c = CX;
    int a;
    if (!c->cb.confirm || nmzci_json_enabled()) return -1;
    nmzci_flush(NMZC_OUT); /* (the list it asks about, first) */
    a = c->cb.confirm(c->cb.user, question);
    return a < 0 ? -1 : a > 0;
}

char *nmzci_input_line(void) {
    nmzc_ctx *c = CX;
    return c->cb.read_line ? c->cb.read_line(c->cb.user) : NULL;
}

const char *nmzci_getenv(const char *name) {
    nmzc_ctx *c = CX;
    if (c && c->cb.getenv) return c->cb.getenv(c->cb.user, name);
    return getenv(name);
}

char *nmzci_env_text(const char *name) {
    nmzc_ctx *c = CX;
    if (c && c->cb.getenv) {
        const char *v = c->cb.getenv(c->cb.user, name);
        return v && *v ? nmzci_strdup(v) : NULL;
    }
    return nmzci_env_process_text(name);
}

int nmzci_env_utf8(const char *name, char *out, size_t n) {
    nmzc_ctx *c = CX;
    if (c && c->cb.getenv) {
        const char *v = c->cb.getenv(c->cb.user, name);
        if (!v || !*v) {
            if (n) out[0] = '\0';
            return -1;
        }
        snprintf(out, n, "%s", v);
        return 0;
    }
    return nmzci_env_process(name, out, n);
}

/* ------------------------------------------------------------ stopping, progress */

void nmzc_request_stop(nmzc_ctx *ctx) {
    if (ctx) ctx->stop_flag = 1;
}

int nmzci_stopped(void) {
    nmzc_ctx *c = CX;
    if (c->stop_flag) return 1;
    if (c->cb.stop && c->cb.stop(c->cb.user)) c->stop_flag = 1;
    return c->stop_flag != 0;
}

const volatile sig_atomic_t *nmzci_stop_flag(void) { return &CX->stop_flag; }

int nmzci_wait_ms(int ms) {
    while (ms > 0 && !nmzci_stopped()) {
        int slice = ms < 100 ? ms : 100;
        nmzci_sleep_ms(slice);
        ms -= slice;
    }
    return nmzci_stopped();
}

void nmzci_stoppable_inner(int kind, int on, const char *message) {
    nmzc_ctx *c = CX;
    nmzc_event ev;
    if (!c->cb.event) return;
    memset(&ev, 0, sizeof ev);
    ev.kind = NMZC_EVENT_STOPPABLE;
    ev.on = on;
    ev.stop = kind;
    ev.message = message;
    c->cb.event(c->cb.user, &ev);
}

void nmzci_stoppable(int kind, int on, const char *message) {
    nmzc_ctx *c = CX;
    if (on) c->stop_flag = 0;
    c->stop_kind = on ? kind : 0;
    nmzci_stoppable_inner(kind, on, message);
}

void nmzci_catch_ctrl_c(int on) {
    nmzci_stoppable(NMZC_STOP_GENERATE, on, NULL);
    if (!on) CX->stop_flag = 0;
}

void nmzci_progress(const nmzc_progress *p) {
    nmzc_ctx *c = CX;
    nmzc_event ev;
    if (!c->cb.event) return;
    memset(&ev, 0, sizeof ev);
    ev.kind = NMZC_EVENT_PROGRESS;
    ev.progress = p;
    c->cb.event(c->cb.user, &ev);
}

/* ------------------------------------------------------------ contexts */

nmzc_ctx *nmzc_create(const nmzc_callbacks *cb, const nmzc_options *o) {
    nmzc_ctx *c = calloc(1, sizeof *c);
    nmzc_ctx *before;
    if (!c) return NULL;
    c->lock = nmzci_lock_new();
    c->view_lock = nmzci_lock_new();
    if (!c->lock || !c->view_lock) {
        nmzci_lock_free(c->lock);
        nmzci_lock_free(c->view_lock);
        free(c);
        return NULL;
    }
    if (cb) c->cb = *cb;
    if (o) {
        c->program = dup_str(o->program);
        c->program_version = dup_str(o->program_version);
        c->program_build = dup_str(o->program_build);
        c->stdout_terminal = o->stdout_terminal;
        c->stdin_terminal = o->stdin_terminal;
        c->progress = o->progress;
        c->no_run_object = o->no_run_object;
        c->reply_timeout_default_ms = o->reply_timeout_ms > 0 ? o->reply_timeout_ms : 0;
        c->stop_name = dup_str(o->stop_name);
    }
    c->jall_ok = 1;
    c->timing = -1;
    c->cpu_kernels = c->gpu_driver = -1;
    c->checkpoint_minutes = CLI_CHECKPOINT_MINUTES; /* (client.conf's, once a command starts: nmzci_conf_numbers) */
    c->transfer_retries = NMZCI_TRANSFER_RETRIES;
    c->hashes_kept = NMZCI_HASHES_KEPT;
    c->poll_ms = NMZCI_POLL_MS;
    c->detach_wait_s = NMZCI_DETACH_WAIT_S;
    c->history = NMZCI_HISTORY;
    c->page_size = NMZCI_PAGE_SIZE;
    c->generate_attempts = NMZCI_GENERATE_ATTEMPTS;
    c->max_payload_values = NMZCI_MAX_PAYLOAD_VALUES;
    c->max_payload_depth = NMZCI_MAX_PAYLOAD_DEPTH;
    { /* (round 6d) the local collections' settings */
        static const int64_t k_coll[10] = {NMZCI_COLL_CHUNK,    NMZCI_COLL_OVERLAP,      NMZCI_COLL_HNSW_MIN,
                                           NMZCI_COLL_HNSW_M,   NMZCI_COLL_HNSW_EFC,     NMZCI_COLL_HNSW_EFS,
                                           NMZCI_COLL_HNSW_REBUILD, NMZCI_COLL_COMPACT,  NMZCI_COLL_SEARCH_K,
                                           NMZCI_COLL_CONTEXT_K};
        memcpy(c->coll, k_coll, sizeof c->coll);
    }
    before = nmzci_enter(c);
    nmzci_json_reset();
    nmzci_timing_init(); /* NEUROMZ_TIMING=1 */
    nmzci_leave(before);
    return c;
}

static void session_free(nmzc_ctx *c) {
    nmzci_remote_free(&c->st);
    nmzci_state_free(&c->st);
}

void nmzc_destroy(nmzc_ctx *ctx) {
    int k;
    NMZC_ENTER(ctx);
    if (!ctx) {
        NMZC_LEAVE();
        return;
    }
    session_free(ctx);
    nmzci_failure_clear(ctx);
    nmzci_json_depth_free();
    for (k = 0; k < ctx->n_names; k++) {
        free(ctx->names[k].name);
        free(ctx->names[k].path);
    }
    free(ctx->names);
    {
        size_t kk;
        for (kk = 0; kk < ctx->n_kept; kk++) free(ctx->kept[kk]);
        free(ctx->kept);
    }
    free(ctx->with_files);
    nmzci_sbuf_free(&ctx->cap_out);
    nmzci_sbuf_free(&ctx->cap_err);
    nmzci_sbuf_free(&ctx->rec_err);
    nmzci_sbuf_free(&ctx->jsteps);
    nmzci_sbuf_free(&ctx->jtimings);
    free(ctx->jbuf);
    free(ctx->jerr_msg);
    free(ctx->jerr_hint);
    free(ctx->jerr_code);
    free(ctx->last_out);
    free(ctx->last_err);
    free(ctx->last_step);
    start_free(ctx);
    free(ctx->program);
    free(ctx->program_version);
    free(ctx->program_build);
    free(ctx->stop_name);
    free(ctx->stopped_by);
    free(ctx->detach_msg);
    free(ctx->job_told);
    free(ctx->job_state_told);
    free(ctx->transfer_file);
    free(ctx->cuda_module);
    {
        int ck;
        for (ck = 0; ck < NMZCI_CONF_N; ck++) free(ctx->conf[ck]);
    }
    free(ctx->phrase);
    free(ctx->on_text);
    free(ctx->where_buf);
    nmzc_set_password(ctx, NULL);
    ctx->dying = 1; /* (nothing left to show: the caller has no other thread in it now) */
    NMZC_LEAVE();
    nmzci_lock_free(ctx->lock);
    nmzci_lock_free(ctx->view_lock);
    views_free(ctx);
    free(ctx);
}

const char *nmzci_program_name(void) { return CX->program ? CX->program : "neuromz-client"; }
const char *nmzci_program_version(void) { return CX->program_version ? CX->program_version : NMZC_VERSION; }
const char *nmzci_build_id(void) { return CX->program_build ? CX->program_build : NMZC_LAYER_BUILD_ID; }

/* ------------------------------------------------------------ the command line (as main had it) */

/* an error before any command ran: on stderr, and with --json the run's error */
static int early_fail(const char *fmt, ...) CLI_PRINTF(1, 2);
static int early_fail(const char *fmt, ...) {
    char *msg;
    va_list ap;
    va_start(ap, fmt);
    msg = nmzci_vaprintf(fmt, ap); /* (whole: it was msg[600]) */
    va_end(ap);
    nmzci_failure_message(CX, msg ? msg : "out of memory", msg ? strlen(msg) : 13); /* (nmzc_failure_get) */
    if (nmzci_json_enabled()) nmzci_json_run_error(msg ? msg : "out of memory", NULL);
    else nmzci_eprintf("error: %s\n", msg ? msg : "out of memory");
    free(msg);
    return 2;
}

/* a failure before any command ran that said why on standard error ("error: ..."): its first message for
 * nmzc_failure_get, as a command's (else what --json says of it) */
static void early_said(nmzc_ctx *c, const char *otherwise) {
    const char *err = c->rec_err.p ? c->rec_err.p : "", *at = !strncmp(err, "error: ", 7) ? err : strstr(err, "\nerror: ");
    if (c->failure.failed) return;
    if (at) {
        at += *at == '\n' ? 8 : 7;
        nmzci_failure_message(c, at, strcspn(at, "\n"));
    } else {
        nmzci_failure_message(c, otherwise, strlen(otherwise));
    }
}

static int start(nmzc_ctx *c, int argc, char **args, int *shell) {
    nmzci_state *st = &c->st;
    const char *model = NULL;
    char **rest, **home, **argv; /* argv: the words, a list of the context's (the caller's stays as it is) */
    const char *profile = NULL, *host = NULL, *token = NULL, *user = NULL, *project = NULL, *keep_alive = NULL;
    const char *kernels = NULL, *gpu_driver = NULL, *device = NULL;
    int n_rest = 0, i, rc = 0, quiet = 0, ended = 0, verbose = 0, full = 0, explain = 0, version = 0, help = 0;
    int no_compress = 0;
    *shell = 0;
    nmzci_timing("main");
    rest = calloc((size_t)argc + 2, sizeof *rest);
    home = calloc((size_t)argc + 1, sizeof *home);
    argv = calloc((size_t)argc + 1, sizeof *argv);
    if (!rest || !home || !argv) {
        free(rest);
        free(home);
        free(argv);
        nmzci_failure_message(c, "out of memory", 13);
        return 2;
    }
    if (argc > 0) memcpy(argv, args, (size_t)argc * sizeof *argv);
    c->start_rest = rest;
    c->start_argv = argv;
    c->owned_argv = home;
    c->owned_argc = argc;
    for (i = 1; i < argc; i++) /* ~/x.csv and @~/list.txt that the shell left (quoted; Windows): as in the shell */
        if ((home[i] = nmzci_home_path(argv[i])) != NULL) argv[i] = home[i];
    if ((i = nmzc_args_json(argc, argv)) != 0) /* first --json/--jsonl: every error after is in it */
        nmzci_json_enable(i == 2 ? CLI_JSON_LINES : CLI_JSON_ONE);
    for (i = 1; i < argc; i++) {
        const char *a = argv[i], *cmd = n_rest ? rest[0] : NULL;
        int kind = ended ? 0 : nmzci_global_kind(a);
        if (!ended && !strcmp(a, "--")) { /* the end of the global options: the rest is the command's */
            ended = 1;
            if (n_rest) rest[n_rest++] = argv[i]; /* kept: the command's own flags end there too (nmzci_take_flags) */
            continue;
        }
        if (kind && cmd && nmzci_command_owns(cmd, n_rest > 1 ? rest[1] : NULL, a)) kind = 0;
        if (!strcmp(a, "-v") || (!strcmp(a, "--version") && !ended)) {
            if (n_rest == 0) {
                version = 1;
                continue;
            }
        }
        if (kind == 0) {
            rest[n_rest++] = argv[i];
            continue;
        }
        if (kind == 2 && i + 1 >= argc) {
            const char *what = !strcmp(a, "-m") || !strcmp(a, "--model") || !strcmp(a, "-o") || !strcmp(a, "--output")
                                   ? "a file name"
                               : !strcmp(a, "--device")      ? "auto, cpu or cuda"
                               : !strcmp(a, "--cpu-kernels") ? "fast or reference"
                               : !strcmp(a, "--gpu-driver")  ? "native or cudnn"
                               : !strcmp(a, "--keep-alive")  ? "a duration (30s, 10m, 2h; -1 = the most allowed)"
                                                             : "a value";
            return early_fail("%s needs %s", a, what);
        }
        if (!strcmp(a, "-m") || !strcmp(a, "--model")) model = argv[++i];
        else if (!strcmp(a, "-o") || !strcmp(a, "--output")) st->output = argv[++i];
        else if (!strcmp(a, "--profile")) profile = argv[++i];
        else if (!strcmp(a, "--host")) host = argv[++i];
        else if (!strcmp(a, "--token")) token = argv[++i];
        else if (!strcmp(a, "--user")) user = argv[++i];
        else if (!strcmp(a, "--project")) project = argv[++i];
        else if (!strcmp(a, "--keep-alive")) keep_alive = argv[++i];
        else if (!strcmp(a, "--marker")) st->marker = argv[++i]; /* after each command of a piped shell */
        else if (!strcmp(a, "--cpu-kernels")) kernels = argv[++i];
        else if (!strncmp(a, "--cpu-kernels=", 14)) kernels = a + 14;
        else if (!strcmp(a, "--gpu-driver")) gpu_driver = argv[++i];
        else if (!strncmp(a, "--gpu-driver=", 13)) gpu_driver = a + 13;
        else if (!strcmp(a, "--device")) device = argv[++i];
        else if (!strncmp(a, "--device=", 9)) device = a + 9;
        else if (!strcmp(a, "--json") || !strcmp(a, "--jsonl")) continue; /* taken above */
        else if (!strcmp(a, "--verbose")) verbose = 1;
        else if (!strcmp(a, "--full")) full = 1;
        else if (!strcmp(a, "--explain")) explain = 1;
        else if (!strcmp(a, "--ascii")) nmzci_print_set_ascii(1);
        else if (!strcmp(a, "--echo")) st->echo = 1;
        else if (!strcmp(a, "--quiet")) quiet = 1; /* no provenance at all */
        else if (!strcmp(a, "--no-compress")) no_compress = 1; /* dataset uploads as they are */
        else if (!strcmp(a, "--help") || !strcmp(a, "-h")) help = 1;
    }
    nmzci_flags_cmdline(verbose, full, explain);
    if (version || help) { /* `version`, `help [CMD]`: commands, so --json has them as steps */
        static char k_version[] = "version", k_help[] = "help";
        if (version || n_rest == 0) {
            rest[0] = version ? k_version : k_help;
            n_rest = 1;
        } else {
            rest[1] = rest[0];
            rest[0] = k_help;
            n_rest = 2;
        }
        st->output = NULL;
        st->oneshot = 1;
        return nmzci_run(st, n_rest, rest);
    }
    if (device && nmzci_device_set(st, device, 1)) {
        early_said(c, "--device needs auto, cpu or cuda");
        if (nmzci_json_enabled()) nmzci_json_run_error("--device needs auto, cpu or cuda", NULL);
        return 2;
    }
    st->oneshot = n_rest > 0;
    /* local, or a server: client.conf's default profile, --profile, --host, --token, --user, --project */
    if (nmzci_remote_setup(st, profile, host, token, user, project)) {
        early_said(c, "the client configuration or the server options are wrong");
        if (nmzci_json_enabled()) nmzci_json_run_error("the client configuration or the server options are wrong", NULL);
        return 2;
    }
    nmzci_timing("configuration read (%s)", st->remote.active ? nmzci_remote_where(st) : "local");
    if (keep_alive && nmzci_set_str(&st->remote.keep_alive, keep_alive)) return early_fail("out of memory%s", "");
    st->remote.quiet = quiet;
    { /* the CPU kernels (fast or reference): --cpu-kernels, else client.conf's cpu_kernels, else fast */
        const char *want = kernels ? kernels : nmzci_conf_cpu_kernels()[0] ? nmzci_conf_cpu_kernels() : "fast";
        nmz_cpu_kernels k;
        if (nmz_cpu_kernels_parse(want, &k) != NMZ_OK)
            return early_fail("%s%s", kernels ? "--cpu-kernels: " : "client.conf: ", nmz_last_error());
        CX->cpu_kernels = (int)k; /* (this context's) */
        nmz_cpu_kernels_set_thread(CX->cpu_kernels);
    }
    { /* the GPU driver (native or cuDNN): --gpu-driver, else client.conf's gpu_driver, else the
       * library's native; locally for this context, remotely sent with every request that computes */
        const char *want = gpu_driver ? gpu_driver : nmzci_conf_gpu_driver()[0] ? nmzci_conf_gpu_driver() : NULL;
        nmz_gpu_driver d = NMZ_GPU_NATIVE;
        if (want && nmz_gpu_driver_parse(want, &d) != NMZ_OK)
            return early_fail("%s%s", gpu_driver ? "--gpu-driver: " : "client.conf: ", nmz_last_error());
        if (want) {
            CX->gpu_driver = (int)d;
            nmz_gpu_driver_set_thread(CX->gpu_driver);
            if (nmzci_set_str(&st->remote.gpu_driver, want)) return early_fail("out of memory%s", "");
        }
        if (nmzci_conf_cudnn_path()[0]) nmz_cudnn_path_set(nmzci_conf_cudnn_path());
        if (nmzci_set_str(&CX->cuda_module, nmzci_conf_cuda_module())) return early_fail("out of memory%s", "");
        nmz_cuda_module_set(CX->cuda_module); /* before "cuda" is used (this context's) */
    }
    { /* compressed uploads: --no-compress, else client.conf's compress (yes/no) and compress_level (1..19) */
        const char *cz = nmzci_conf_compress(), *lv = nmzci_conf_compress_level();
        int64_t level = NMZP_ZSTD_LEVEL;
        st->remote.compress = 1;
        if (cz[0] && !strcmp(cz, "no")) st->remote.compress = 0;
        else if (cz[0] && strcmp(cz, "yes")) return early_fail("client.conf: compress is yes or no, not '%s'", cz);
        if (lv[0] && !nmzci_parse_int(lv, 1, 19, &level))
            return early_fail("client.conf: compress_level is 1..19, not '%s'", lv);
        st->remote.compress_level = (int)level;
        if (no_compress) st->remote.compress = 0;
    }
    { /* how long a server's answer is waited for: client.conf's reply_timeout_ms */
        const char *to = nmzci_conf_reply_timeout();
        int64_t ms = CX->reply_timeout_default_ms ? CX->reply_timeout_default_ms : NMZCI_REPLY_TIMEOUT_MS;
        if (to[0] && !nmzci_parse_int(to, 1, INT_MAX, &ms))
            return early_fail("client.conf: reply_timeout_ms is a whole number of milliseconds, 1 or more, not '%s'", to);
        st->remote.reply_timeout_ms = (int)ms;
    }
    { /* checkpoint_minutes, transfer_retries, hashes_kept, poll_ms, detach_wait_s, history, page_size,
       * generate_attempts */
        char *why = NULL;
        if (nmzci_conf_numbers(&why)) {
            rc = early_fail("%s", why ? why : "out of memory");
            free(why);
            return rc;
        }
    }
    if (model) {
        static char k_load[] = "load";
        char *load_argv[2];
        load_argv[0] = k_load;
        load_argv[1] = (char *)model;
        if (nmzci_run(st, 2, load_argv) != 0) return 1;
    }
    if (n_rest == 0) {
        if (st->output) nmzci_eprintf("note: -o is for one command; in the shell use `save FILE`\n");
        st->output = NULL;
        st->interactive = nmzci_stdin_is_tty();
        *shell = 1;
        return 0;
    }
    rc = nmzci_run(st, n_rest, rest);
    if (rc == 0 && st->output) {
        static char k_save[] = "save";
        char *save_argv[2];
        save_argv[0] = k_save;
        save_argv[1] = (char *)st->output;
        rc = nmzci_run(st, 2, save_argv);
    }
    return rc;
}

/* the arguments start kept, freed at the session's end */
static void start_free(nmzc_ctx *c) {
    if (c->owned_argv) nmzci_free_tokens(c->owned_argv, c->owned_argc);
    free(c->start_rest);
    free(c->start_argv);
    c->owned_argv = NULL;
    c->start_rest = NULL;
    c->start_argv = NULL;
    c->owned_argc = 0;
    c->started = 0;
}

int nmzc_start(nmzc_ctx *ctx, int argc, char **argv, int *shell) {
    int rc, sh = 0;
    NMZC_ENTER(ctx);
    if (ctx->started) { /* once a session: nmzc_finish ends it */
        static const char m[] = "nmzc_start: the session has started already (nmzc_finish ends it)";
        nmzci_failure_clear(ctx);
        nmzci_failure_message(ctx, m, sizeof m - 1);
        nmzci_eprintf("error: %s\n", m);
        NMZC_LEAVE();
        return 2;
    }
    ctx->started = 1;
    nmzci_failure_clear(ctx);
    nmzci_sbuf_free(&ctx->rec_err); /* what the setup says, kept for its failure until a command runs */
    ctx->recording = 1;
    rc = start(ctx, argc, argv, &sh);
    if (ctx->recording) { /* (no command ran: a failure is the setup's own) */
        if (rc) early_said(ctx, "the command line or the client configuration is wrong");
        ctx->recording = 0;
        nmzci_sbuf_free(&ctx->rec_err);
    }
    if (shell) *shell = sh;
    NMZC_LEAVE();
    return rc;
}

int nmzc_run(nmzc_ctx *ctx, int argc, char **argv) {
    int rc;
    if (!ctx->started) { /* a session with no options: the client configuration's default, as `neuromz` alone */
        char *a[2];
        int sh;
        a[0] = ctx->program ? ctx->program : (char *)"neuromz-client";
        a[1] = NULL;
        if ((rc = nmzc_start(ctx, 1, a, &sh)) != 0) return rc;
    }
    NMZC_ENTER(ctx);
    rc = nmzci_run(&ctx->st, argc, argv);
    NMZC_LEAVE();
    return rc;
}

int nmzc_split_line(nmzc_ctx *ctx, const char *line, char ***words, const char **err) {
    int n;
    NMZC_ENTER(ctx);
    *words = NULL;
    n = nmzci_tokenize(line, words, err);
    if (n > 0) nmzci_expand_home(n, *words); /* ~/data.csv */
    NMZC_LEAVE();
    return n;
}

void nmzc_free_words(char **words, int n) { nmzci_free_tokens(words, n > 0 ? n : 0); }

int nmzc_run_line(nmzc_ctx *ctx, const char *line, int *ran) {
    char **tok = NULL;
    const char *err = NULL;
    int n, rc = 0;
    if (ran) *ran = 0;
    n = nmzc_split_line(ctx, line, &tok, &err);
    if (n < 0) {
        NMZC_ENTER(ctx);
        nmzci_failure_clear(ctx); /* (the line's: nmzc_failure_get) */
        nmzci_failure_message(ctx, err, strlen(err));
        nmzci_eprintf("error: %s\n", err);
        NMZC_LEAVE();
        return 1;
    }
    if (n > 0) {
        if (ran) *ran = 1;
        rc = nmzc_run(ctx, n, tok);
    }
    nmzc_free_words(tok, n);
    return rc;
}

int nmzc_finish(nmzc_ctx *ctx, int rc) {
    NMZC_ENTER(ctx);
    nmzci_json_finish(&ctx->st, rc);
    session_free(ctx);
    memset(&ctx->st, 0, sizeof ctx->st);
    start_free(ctx);
    nmzci_timing("exit %d", rc);
    NMZC_LEAVE();
    return rc;
}

/* ------------------------------------------------------------ results */

/* (round 5d: copies, under the context's lock, so a thread's next command cannot free them while they are read; they
 * were the context's own texts, read without the lock) */
char *nmzc_result(const nmzc_ctx *cctx) {
    nmzc_ctx *ctx = (nmzc_ctx *)cctx;
    char *s;
    if (!ctx) return nmzci_strdup("");
    {
        NMZC_ENTER(ctx); /* (it waits for another thread's call) */
        s = nmzci_strdup(ctx->last_step ? ctx->last_step : "");
        NMZC_LEAVE();
    }
    return s;
}

char *nmzc_result_text(const nmzc_ctx *cctx, int stream) {
    nmzc_ctx *ctx = (nmzc_ctx *)cctx;
    char *s;
    if (!ctx) return nmzci_strdup("");
    {
        NMZC_ENTER(ctx);
        const char *t = stream == NMZC_OUT ? ctx->last_out : stream == NMZC_ERR ? ctx->last_err : NULL;
        s = nmzci_strdup(t ? t : "");
        NMZC_LEAVE();
    }
    return s;
}

char *nmzc_run_json(nmzc_ctx *ctx, int rc) {
    char *s;
    NMZC_ENTER(ctx);
    s = nmzci_json_run_object(&ctx->st, rc, 0);
    NMZC_LEAVE();
    return s;
}

int nmzc_args_json(int argc, char **argv) {
    int i, json = 0;
    for (i = 1; i < argc && strcmp(argv[i], "--"); i++) {
        if (!strcmp(argv[i], "--json")) json = 1;
        if (!strcmp(argv[i], "--jsonl")) json = 2;
        if (nmzci_global_kind(argv[i]) == 2) i++;
    }
    return json;
}

char *nmzc_stopped_json(nmzc_ctx *ctx, int lines, const char *message) {
    char *s;
    NMZC_ENTER(ctx);
    s = nmzci_json_stopped_object(&ctx->st, lines, message);
    NMZC_LEAVE();
    return s;
}

/* ------------------------------------------------------------ the link, the session and the failure, from any thread
 * (round 5d): each a copy of the caller's (nmzc_link_free, nmzc_session_free, nmzc_failure_free), made under the
 * context's lock; while another thread's call runs, a copy of what the last call that ended left (the view) */

static char k_none[1]; /* a text that could not be copied (no memory): "", never freed */

/* a copy of t (NULL stays NULL; without memory, k_none) */
static char *dupt(const char *t) {
    size_t n;
    char *d;
    if (!t) return NULL;
    n = strlen(t);
    if (!(d = malloc(n + 1))) return k_none;
    memcpy(d, t, n + 1);
    return d;
}

static void freet(char **t) {
    if (*t && *t != k_none) free(*t);
    *t = NULL;
}

/* the link as it stands (the caller entered the context) */
static void link_now(nmzc_ctx *ctx, nmzc_link *l) {
    const nmzp_client *c = (const nmzp_client *)ctx->st.remote.client;
    memset(l, 0, sizeof *l);
    l->needs_password = ctx->st.remote.no_login && NMZCI_S(ctx->st.remote.user)[0] && !ctx->st.remote.refused;
    if (c) {
        l->connected = c->connected;
        l->greeted = c->server[0] != '\0';
    }
    l->server = dupt(c ? c->server : "");
    l->server_version = dupt(c ? c->server_version : "");
    l->auth = dupt(c ? c->auth_used : "");
}

static void link_copy(nmzc_link *to, const nmzc_link *from) {
    *to = *from;
    to->server = dupt(from->server ? from->server : "");
    to->server_version = dupt(from->server_version ? from->server_version : "");
    to->auth = dupt(from->auth ? from->auth : "");
}

void nmzc_link_free(nmzc_link *l) {
    if (!l) return;
    freet(&l->server);
    freet(&l->server_version);
    freet(&l->auth);
}

/* the session as it stands (the caller entered the context) */
static void session_now(nmzc_ctx *ctx, nmzc_session *s) {
    const nmzci_state *st = &ctx->st;
    memset(s, 0, sizeof *s);
    s->remote = st->remote.active;
    s->host = dupt(st->remote.host);
    s->port = st->remote.port;
    s->model = dupt(NMZCI_S(st->remote.model));
    s->file = dupt(st->path);
    s->has_model = st->net != NULL;
    s->unsaved = st->dirty;
    s->json = ctx->json_on;
    s->interactive = st->interactive;
    s->echo = st->echo;
    s->marker = dupt(st->marker);
    s->quit = st->quit;
    s->history = ctx->started ? ctx->history : NMZCI_HISTORY;
    s->server_line = st->remote.active ? dupt(nmzci_remote_server(st)) : NULL;
    { /* (round 6a) the user as the server knows them: its WELCOME's, else a password login's own name */
        const nmzp_client *c = (const nmzp_client *)st->remote.client;
        const char *u = c && c->user && c->user[0] ? c->user : NMZCI_S(st->remote.user);
        s->user = dupt(st->remote.active ? u : "");
    }
}

static void session_copy(nmzc_session *to, const nmzc_session *from) {
    *to = *from;
    to->host = dupt(from->host ? from->host : "");
    to->model = dupt(from->model ? from->model : "");
    to->file = dupt(from->file);
    to->marker = dupt(from->marker);
    to->server_line = dupt(from->server_line);
    to->user = dupt(from->user ? from->user : "");
}

void nmzc_session_free(nmzc_session *s) {
    if (!s) return;
    freet(&s->host);
    freet(&s->model);
    freet(&s->file);
    freet(&s->marker);
    freet(&s->server_line);
    freet(&s->user);
}

/* the failure as it stands (the caller entered the context) */
static void failure_now(const nmzc_ctx *ctx, nmzc_failure *f) {
    memset(f, 0, sizeof *f);
    f->failed = ctx->failure.failed;
    f->reached = ctx->failure.reached;
    f->code = ctx->failure.code;
    f->retry_after_s = ctx->failure.retry_after_s;
    snprintf(f->name, sizeof f->name, "%s", ctx->failure.name);
    f->message = dupt(NMZCI_S(ctx->failure.message));
    f->server_message = dupt(NMZCI_S(ctx->failure.server_message));
    f->job = dupt(NMZCI_S(ctx->failure.job));
}

static void failure_copy(nmzc_failure *to, const nmzc_failure *from) {
    *to = *from;
    to->message = dupt(from->message ? from->message : "");
    to->server_message = dupt(from->server_message ? from->server_message : "");
    to->job = dupt(from->job ? from->job : "");
}

void nmzc_failure_free(nmzc_failure *f) {
    if (!f) return;
    freet(&f->message);
    freet(&f->server_message);
    freet(&f->job);
}

/* what the last call left, for the threads that ask while another call runs (the old view freed: nothing piles up) */
static void publish(nmzc_ctx *ctx) {
    nmzc_link l, old_l;
    nmzc_session s, old_s;
    nmzc_failure f, old_f;
    if (!ctx->view_lock) return;
    link_now(ctx, &l);
    session_now(ctx, &s);
    failure_now(ctx, &f);
    nmzci_lock_take(ctx->view_lock);
    old_l = ctx->view_link;
    old_s = ctx->view_session;
    old_f = ctx->view_failure;
    ctx->view_link = l;
    ctx->view_session = s;
    ctx->view_failure = f;
    nmzci_lock_give(ctx->view_lock);
    nmzc_link_free(&old_l);
    nmzc_session_free(&old_s);
    nmzc_failure_free(&old_f);
}

static void views_free(nmzc_ctx *ctx) {
    nmzc_link_free(&ctx->view_link);
    nmzc_session_free(&ctx->view_session);
    nmzc_failure_free(&ctx->view_failure);
}

/* 1: the caller holds the context's lock now (no other thread's call runs: give it back after), 0: another's runs */
static int lock_now(nmzc_ctx *ctx) { return !ctx->lock || nmzci_lock_try(ctx->lock); }

void nmzc_link_get(const nmzc_ctx *cctx, nmzc_link *l) {
    nmzc_ctx *ctx = (nmzc_ctx *)cctx;
    if (!lock_now(ctx)) { /* another thread's call runs: the link as the last call left it */
        nmzci_lock_take(ctx->view_lock);
        link_copy(l, &ctx->view_link);
        nmzci_lock_give(ctx->view_lock);
        return;
    }
    {
        NMZC_ENTER(ctx);
        link_now(ctx, l);
        NMZC_LEAVE();
    }
    if (ctx->lock) nmzci_lock_give(ctx->lock);
}

void nmzc_session_get(const nmzc_ctx *cctx, nmzc_session *s) {
    nmzc_ctx *ctx = (nmzc_ctx *)cctx;
    if (!lock_now(ctx)) {
        nmzci_lock_take(ctx->view_lock);
        session_copy(s, &ctx->view_session);
        nmzci_lock_give(ctx->view_lock);
        return;
    }
    {
        NMZC_ENTER(ctx);
        session_now(ctx, s);
        NMZC_LEAVE();
    }
    if (ctx->lock) nmzci_lock_give(ctx->lock);
}

void nmzc_failure_get(const nmzc_ctx *cctx, nmzc_failure *f) {
    nmzc_ctx *ctx = (nmzc_ctx *)cctx;
    if (!ctx) {
        memset(f, 0, sizeof *f);
        f->message = dupt("");
        f->server_message = dupt("");
        f->job = dupt("");
        return;
    }
    if (!lock_now(ctx)) { /* another thread's call runs: the failure the last call that ended left */
        nmzci_lock_take(ctx->view_lock);
        failure_copy(f, &ctx->view_failure);
        nmzci_lock_give(ctx->view_lock);
        return;
    }
    {
        NMZC_ENTER(ctx);
        failure_now(ctx, f);
        NMZC_LEAVE();
    }
    if (ctx->lock) nmzci_lock_give(ctx->lock);
}

int nmzc_glob(const char *pattern, int dirs, char ***out, int *n) {
    return dirs ? nmzci_glob_all(pattern, out, n) : nmzci_glob(pattern, out, n);
}

int nmzc_is_dir(const char *path) { return nmzci_is_dir(path); }

const char *nmzc_format_duration(double seconds, char *buf, size_t len) { return nmzci_fmt_duration(seconds, buf, len); }
long long nmzc_parse_duration(const char *s) { return nmzci_parse_duration(s); }

char *nmzc_client_config_path(nmzc_ctx *ctx) {
    NMZC_ENTER(ctx);
    char *p = nmzci_config_path(); /* (whole: it was cut to the caller's room) */
    NMZC_LEAVE();
    return p;
}

/* ------------------------------------------------------------ the caller's password, failures */

void nmzc_set_password(nmzc_ctx *ctx, const char *password) {
    if (!ctx) return;
    if (ctx->lock) nmzci_lock_take(ctx->lock); /* (a call of another thread may be reading it) */
    if (ctx->password) { /* (wiped: it was typed) */
        volatile char *p = ctx->password;
        while (*p) *p++ = 0;
        free(ctx->password);
        ctx->password = NULL;
    }
    if (password && *password) ctx->password = dup_str(password);
    if (ctx->lock) nmzci_lock_give(ctx->lock);
}

const char *nmzci_given_password(void) { return CX->password ? CX->password : ""; }
const char *nmzci_stopped_by(void) {
    nmzc_ctx *c = CX;
    if (!c->stop_name) return "Stopped (Ctrl-C)";
    if (!*c->stop_name) return "Stopped";
    if (!c->stopped_by) c->stopped_by = nmzci_aprintf("Stopped (%s)", c->stop_name); /* (whole: it was cut at 40) */
    return c->stopped_by ? c->stopped_by : "Stopped";
}

void nmzci_note_failure(int code, const char *name, const char *message, const char *job, int64_t retry_after_s) {
    nmzci_failure *f = &CX->failure;
    char *m = dup_str(message ? message : "");
    f->failed = 1;
    f->reached = 1;
    f->code = code;
    snprintf(f->name, sizeof f->name, "%s", name ? name : "");
    free(f->server_message);
    f->server_message = m; /* (without memory: none) */
    free(f->job);
    f->job = job && *job ? dup_str(job) : NULL; /* (without memory: none) */
    f->retry_after_s = retry_after_s;
}

void nmzci_failure_clear(nmzc_ctx *c) {
    free(c->failure.message);
    free(c->failure.server_message);
    free(c->failure.job);
    memset(&c->failure, 0, sizeof c->failure);
}

void nmzci_failure_message(nmzc_ctx *c, const char *message, size_t n) {
    char *m = malloc(n + 1);
    c->failure.failed = 1;
    free(c->failure.message);
    if (m) {
        memcpy(m, message, n);
        m[n] = '\0';
    }
    c->failure.message = m ? m : dup_str("out of memory");
}


/* ------------------------------------------------------------ files on their way, a chat's turns */

static void tell_transfer(nmzc_ctx *c, int now) {
    nmzc_progress p;
    double t = nmzci_now();
    if (!now && t < c->transfer_told + 0.1) return; /* (ten a second at most) */
    c->transfer_told = t;
    memset(&p, 0, sizeof p);
    p.what = NMZC_PROGRESS_BYTES;
    p.now = now;
    p.phase = p.lead = p.text = "";
    p.loss = p.val = NAN;
    p.left = p.after = -1;
    p.transfer = c->transfer;
    p.done = c->transfer_done;
    p.size = c->transfer_size;
    p.file = c->transfer_file ? c->transfer_file : "";
    p.elapsed = t - c->transfer_start;
    { /* (round 6a) the time left at the pace so far, once a second of it and some bytes have gone */
        long long moved = c->transfer_done - c->transfer_from;
        if (c->transfer_size > 0 && moved > 0 && p.elapsed >= 1.0 && c->transfer_done <= c->transfer_size)
            p.left = p.elapsed * (double)(c->transfer_size - c->transfer_done) / (double)moved;
        if (c->transfer_size > 0 && c->transfer_done >= c->transfer_size) p.left = 0;
        if (c->transfer_size > 0) p.fraction = (double)c->transfer_done / (double)c->transfer_size;
    }
    nmzci_progress(&p);
}

void nmzci_transfer_begin(int transfer, const char *file, long long size, long long done) {
    nmzc_ctx *c = CX;
    c->transfer = transfer;
    if (nmzci_set_str(&c->transfer_file, file)) { /* (without memory: no name) */
        free(c->transfer_file);
        c->transfer_file = NULL;
    }
    c->transfer_size = size;
    c->transfer_done = done;
    c->transfer_from = done;
    c->transfer_start = nmzci_now();
    tell_transfer(c, 1);
}

void nmzci_transfer_size(long long size) { CX->transfer_size = size; }

int nmzci_transfer_add(long long n) {
    nmzc_ctx *c = CX;
    if (!c->transfer) return 0;
    c->transfer_done += n;
    tell_transfer(c, c->transfer_size > 0 && c->transfer_done >= c->transfer_size);
    if (!c->cb.stop || !c->cb.stop(c->cb.user)) return 0; /* (not the flag: a terminal's Ctrl-C ends the program here) */
    c->transfer_stopped = c->transfer;
    /* An upload ends with the connection, not with ABORT: to the server an ABORT is an upload given up, and it deletes
     * what it received, while a connection that goes keeps it for the same command to go on from. It is let go in
     * order (what was sent is read to its end first, where a plain close with answers unread would reset it), within
     * the connection's own time for an answer. */
    if (c->transfer == NMZC_TRANSFER_SENDING && c->st.remote.client) {
        nmzp_client *link = (nmzp_client *)c->st.remote.client;
        nmzp_close_graceful(link->sock, link->timeout_ms);
        link->sock = NMZP_NO_SOCKET;
        nmzp_client_close(link);
    }
    return 1;
}

int nmzci_transfer_stopped(const char **what, const char **file) {
    nmzc_ctx *c = CX;
    if (!c->transfer_stopped) return 0;
    *what = c->transfer_stopped == NMZC_TRANSFER_RECEIVING ? "download" : "upload";
    *file = c->transfer_file ? c->transfer_file : "";
    return 1;
}

void nmzci_transfer_end(void) { CX->transfer = 0; }

void nmzci_job_state(const char *job, const char *state, const char *waiting) {
    nmzc_ctx *c = CX;
    nmzc_event ev;
    if (!job || !state || !c->cb.event ||
        (c->job_told && c->job_state_told && !strcmp(c->job_told, job) && !strcmp(c->job_state_told, state)))
        return;
    if (nmzci_set_str(&c->job_told, job) || nmzci_set_str(&c->job_state_told, state)) { /* (no memory: told again) */
        free(c->job_told);
        free(c->job_state_told);
        c->job_told = c->job_state_told = NULL;
    }
    memset(&ev, 0, sizeof ev);
    ev.kind = NMZC_EVENT_JOB;
    ev.job = job;
    ev.state = state;
    ev.waiting = waiting;
    c->cb.event(c->cb.user, &ev);
}

int nmzci_job_state_wanted(const char *job) { return CX->cb.event && job && (!CX->job_told || strcmp(CX->job_told, job) != 0); }

void nmzci_turn(int on, int failed) {
    nmzc_ctx *c = CX;
    nmzc_event ev;
    if (!c->cb.event) return;
    memset(&ev, 0, sizeof ev);
    ev.kind = NMZC_EVENT_TURN;
    ev.on = on;
    ev.stop = failed;
    c->cb.event(c->cb.user, &ev);
}
