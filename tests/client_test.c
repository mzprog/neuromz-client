/* client_test.c — the command layer through its interface only (neuromz_client.h), without the CLI: each command
 * family locally and, with --server PATH, against a neuromz-server started here (port 0, its own folders and
 * home); progress events, stopping long work (the stop callback and nmzc_request_stop from another thread), JSON
 * results, and one context per thread.
 *
 *   client_test [--server PATH/TO/neuromz-server] [--keep]
 *
 * Every file is in a folder of its own under TMPDIR (removed at the end; --keep leaves it): client.conf and
 * client.state come from the context's own environment (the getenv callback), never the user's. Nothing secret
 * is printed. Exit 0 when every check passed. */
#define _POSIX_C_SOURCE 200809L
#define _XOPEN_SOURCE 700
#include "neuromz_client.h"
#include "neuromz.h"
#include "nmzp.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <ftw.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#if defined(__linux__)
#include <sys/prctl.h>
#endif
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

/* ------------------------------------------------------------ checks */

static int g_checks, g_fails;
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;

typedef struct buf {
    char *p;
    size_t n, cap;
} buf;

static void buf_put(buf *b, const char *s, size_t n) {
    if (b->n + n + 1 > b->cap) {
        size_t nc = b->cap ? b->cap * 2 : 1024;
        char *q;
        while (nc < b->n + n + 1) nc *= 2;
        if (!(q = realloc(b->p, nc))) abort();
        b->p = q;
        b->cap = nc;
    }
    memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = '\0';
}

static const char *buf_s(const buf *b) { return b->p ? b->p : ""; }
static void buf_clear(buf *b) { b->n = 0; if (b->p) b->p[0] = '\0'; }
static void buf_free(buf *b) { free(b->p); memset(b, 0, sizeof *b); }

/* a test context: what the callbacks saw */
typedef struct tc {
    const char *name;
    buf out, err;
    buf trace; /* NMZC_TRACE: NEUROMZ_TIMING's lines (round 6c) */
    char conf[1024], home[1024];
    const char *env_name[8], *env_val[8];
    int n_env;
    int progress[4]; /* events by kind: [NMZC_PROGRESS_LINE], [TEXT], [CLEAR] */
    char last_phase[64]; /* the last line's phase */
    int last_progress;
    double last_frac;
    int frac_back;  /* the fraction went back */
    int stoppable_on[8], stoppable_off[8];
    char detach_msg[400];
    int steps;              /* NMZC_EVENT_STEP */
    int stop_after_events;  /* the stop callback says stop once this many progress events came (0: never) */
    int stop_polls;
    const char *secret;     /* read_secret's answer */
    const char *const *lines; /* read_line's answers */
    int bytes[4];           /* NMZC_PROGRESS_BYTES events by transfer: [NMZC_TRANSFER_READING], [SENDING], [RECEIVING] */
    long long bytes_done, bytes_size; /* the last one's */
    int stop_on_send;       /* the stop callback says stop once bytes are sent: at this many pieces read to send */
    int send_polls;         /* (the pieces read to send so far) */
    pid_t kill_pid;         /* the server killed once this many pieces are read to send (kill_on_send), and a stop */
    int kill_on_send;       /* asked stop_after_kill seconds later */
    double killed_at, stop_after_kill;
    int stop_on_recv;       /* the stop callback says stop once this many pieces were received */
    int kill_on_recv;       /* the server killed once this many pieces were received (and a stop, as kill_on_send) */
    size_t stop_at_out;     /* the stop callback says stop once the output has this many bytes (0: never) */
    int turns[3];           /* NMZC_EVENT_TURN: [0] ended, [1] began, [2] failed */
    int job_events;         /* NMZC_EVENT_JOB: how many, and the last one's */
    char job_seen[32], job_state[24];
    int next_line;
    int kernels_seen, driver_seen; /* the library's CPU kernels and GPU driver in force when the last step came */
    int refuse_connect;      /* the connect callback refuses; the connections it was asked about: */
    int stop_in_connect;     /* the connect callback asks the context to stop (a Ctrl-C while it connects) */
    int connect_in_detach;   /* the last connection was asked about while a job was followed (NMZC_STOP_DETACH on) */
    int detach_depth, detach_starts; /* NMZC_STOP_DETACH on and not off; how often it went on from off */
    int connects;
    char connect_host[256];
    int connect_port;
    int stop_on_read;       /* (round 6b) read_line asks the context to stop at its Nth call, and gives no line (a
                             * terminal's Ctrl-C while generate --top waits for a number) */
    int confirm_answer;     /* the confirm callback's answer: 1 yes, 0 no, -1 no one to ask (the default) */
    int confirms;           /* how often it was asked, and the last question */
    char confirm_q[160];
    nmzc_ctx *ctx;
} tc;

static void check_at(const tc *t, int ok, int line, const char *fmt, ...) {
    va_list ap;
    pthread_mutex_lock(&g_mu);
    g_checks++;
    if (!ok) {
        g_fails++;
        printf("FAIL client_test.c:%d [%s] ", line, t ? t->name : "-");
        va_start(ap, fmt);
        vprintf(fmt, ap);
        va_end(ap);
        printf("\n");
        if (t) printf("  --- out:\n%s\n  --- err:\n%s\n", buf_s(&t->out), buf_s(&t->err));
    }
    pthread_mutex_unlock(&g_mu);
}
#define CHECK(t, cond, ...) check_at((t), (cond) != 0, __LINE__, __VA_ARGS__)

static int has(const buf *b, const char *s) { return strstr(buf_s(b), s) != NULL; }

/* ------------------------------------------------------------ callbacks */

static void on_write(void *user, int stream, const char *text, size_t n) {
    tc *t = user;
    if (stream == NMZC_OUT) buf_put(&t->out, text, n);
    else if (stream == NMZC_ERR) buf_put(&t->err, text, n);
    else if (stream == NMZC_TRACE) buf_put(&t->trace, text, n);
}

static void on_event(void *user, const nmzc_event *ev) {
    tc *t = user;
    if (ev->kind == NMZC_EVENT_PROGRESS) {
        const nmzc_progress *p = ev->progress;
        if (p->what >= 1 && p->what <= 3) t->progress[p->what]++;
        if (p->what == NMZC_PROGRESS_BYTES && p->transfer >= 1 && p->transfer <= 3) {
            t->bytes[p->transfer]++;
            t->bytes_done = p->done;
            t->bytes_size = p->size;
            return; /* (not a terminal's line) */
        }
        t->last_progress = p->what;
        if (p->what == NMZC_PROGRESS_LINE) {
            if (p->fraction + 1e-12 < t->last_frac) t->frac_back = 1;
            t->last_frac = p->fraction;
            snprintf(t->last_phase, sizeof t->last_phase, "%s", p->phase ? p->phase : "");
        }
    } else if (ev->kind == NMZC_EVENT_STOPPABLE && ev->stop >= 0 && ev->stop < 8) {
        if (ev->on) t->stoppable_on[ev->stop]++;
        else t->stoppable_off[ev->stop]++;
        if (ev->stop == NMZC_STOP_DETACH && ev->on && t->detach_depth++ == 0) t->detach_starts++;
        if (ev->stop == NMZC_STOP_DETACH && !ev->on && t->detach_depth > 0) t->detach_depth--;
        if (ev->on && ev->message) snprintf(t->detach_msg, sizeof t->detach_msg, "%s", ev->message);
    } else if (ev->kind == NMZC_EVENT_STEP) {
        t->steps++;
        t->kernels_seen = (int)nmz_cpu_kernels_get();
        t->driver_seen = (int)nmz_gpu_driver_get();
    }
    else if (ev->kind == NMZC_EVENT_TURN)
        t->turns[ev->on ? 1 : ev->stop ? 2 : 0]++;
    else if (ev->kind == NMZC_EVENT_JOB) {
        t->job_events++;
        snprintf(t->job_seen, sizeof t->job_seen, "%s", ev->job ? ev->job : "");
        snprintf(t->job_state, sizeof t->job_state, "%s", ev->state ? ev->state : "");
    }
}

static double now_s(void);

static int on_stop(void *user) {
    tc *t = user;
    t->stop_polls++;
    if (t->kill_on_send && t->bytes[NMZC_TRANSFER_SENDING] > 0 && ++t->send_polls >= t->kill_on_send) {
        kill(t->kill_pid, SIGKILL); /* the connection is lost during the upload */
        t->kill_on_send = 0;
        t->killed_at = now_s();
    }
    if (t->kill_on_recv && t->bytes[NMZC_TRANSFER_RECEIVING] >= t->kill_on_recv) {
        kill(t->kill_pid, SIGKILL); /* the connection is lost during the download */
        t->kill_on_recv = 0;
        t->killed_at = now_s();
    }
    if (t->killed_at > 0 && now_s() - t->killed_at >= t->stop_after_kill) return 1;
    if (t->stop_on_recv && t->bytes[NMZC_TRANSFER_RECEIVING] >= t->stop_on_recv) return 1;
    if (t->stop_at_out && t->out.n >= t->stop_at_out) return 1;
    if (t->stop_on_send && t->bytes[NMZC_TRANSFER_SENDING] > 0 && ++t->send_polls >= t->stop_on_send) return 1;
    return t->stop_after_events > 0 && t->progress[NMZC_PROGRESS_LINE] + t->progress[NMZC_PROGRESS_TEXT] >= t->stop_after_events;
}

static char *on_read_line(void *user) {
    tc *t = user;
    const char *l = t->lines ? t->lines[t->next_line] : NULL;
    char *d;
    if (t->stop_on_read && t->next_line + 1 >= t->stop_on_read) {
        nmzc_request_stop(t->ctx);
        return NULL;
    }
    if (!l) return NULL;
    t->next_line++;
    if ((d = malloc(strlen(l) + 1)) != NULL) strcpy(d, l);
    return d;
}

static int on_confirm(void *user, const char *question) { /* (round 5e: a delete's y/n) */
    tc *t = user;
    t->confirms++;
    snprintf(t->confirm_q, sizeof t->confirm_q, "%s", question);
    return t->confirm_answer;
}

static int on_read_secret(void *user, const char *prompt, char *out, size_t n) {
    tc *t = user;
    (void)prompt;
    if (!t->secret) return -1;
    snprintf(out, n, "%s", t->secret);
    return 0;
}

static char *on_read_password(void *user, const char *prompt) { /* (whole: the caller's malloc'd copy) */
    tc *t = user;
    char *p;
    (void)prompt;
    if (!t->secret || !(p = malloc(strlen(t->secret) + 1))) return NULL;
    strcpy(p, t->secret);
    return p;
}

static const char *on_getenv(void *user, const char *name) {
    tc *t = user;
    int i;
    if (!strcmp(name, "NEUROMZ_CLIENT_CONFIG")) return t->conf;
    if (!strcmp(name, "HOME") || !strcmp(name, "USERPROFILE")) return t->home;
    for (i = 0; i < t->n_env; i++)
        if (!strcmp(name, t->env_name[i])) return t->env_val[i];
    return NULL; /* nothing of the process's own environment */
}

static int on_connect(void *user, const char *host, int port) {
    tc *t = user;
    t->connects++;
    snprintf(t->connect_host, sizeof t->connect_host, "%s", host);
    t->connect_port = port;
    t->connect_in_detach = t->detach_depth > 0;
    if (t->stop_in_connect) nmzc_request_stop(t->ctx);
    return t->refuse_connect;
}

static void tc_env(tc *t, const char *name, const char *val) {
    t->env_name[t->n_env] = name;
    t->env_val[t->n_env++] = val;
}

/* the options of the contexts tc_init makes from now on */
static const char *g_stop_name;

/* a context with every callback; progress: progress events (a terminal's line) */
static int g_no_run_object; /* the next context keeps no steps */
static int g_reply_timeout_ms; /* and waits so long for an answer when client.conf sets nothing (0: the program's) */
static int g_read_password;    /* and reads a password with read_password (whole), not read_secret (a buffer) */
static const char *g_program, *g_program_version; /* and names the program so (NULL: client_test 1.0) */
static int g_timing; /* and has NEUROMZ_TIMING=1 from its start (read when the context is made; round 6c) */
static void tc_init(tc *t, const char *name, const char *dir, int progress) {
    nmzc_callbacks cb;
    nmzc_options o;
    memset(t, 0, sizeof *t);
    t->name = name;
    if (g_timing) tc_env(t, "NEUROMZ_TIMING", "1");
    snprintf(t->conf, sizeof t->conf, "%s/client.conf", dir);
    snprintf(t->home, sizeof t->home, "%s/home", dir);
    memset(&cb, 0, sizeof cb);
    cb.user = t;
    cb.write = on_write;
    cb.event = on_event;
    cb.stop = on_stop;
    cb.read_line = on_read_line;
    cb.read_secret = on_read_secret;
    cb.confirm = on_confirm;
    if (g_read_password) cb.read_password = on_read_password;
    cb.getenv = on_getenv;
    cb.connect = on_connect;
    memset(&o, 0, sizeof o);
    o.program = g_program ? g_program : "client_test";
    o.program_version = g_program_version ? g_program_version : "1.0";
    o.program_build = "test";
    o.progress = progress;
    o.stop_name = g_stop_name;
    o.no_run_object = g_no_run_object;
    o.reply_timeout_ms = g_reply_timeout_ms;
    t->ctx = nmzc_create(&cb, &o);
    if (!t->ctx) abort();
}

static void tc_free(tc *t) {
    nmzc_destroy(t->ctx);
    buf_free(&t->out);
    buf_free(&t->err);
    buf_free(&t->trace);
}

/* a line as the shell takes it; out and err hold what it wrote */
static int run(tc *t, const char *fmt, ...) {
    char *line;
    int n, rc;
    va_list ap;
    va_start(ap, fmt);
    n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n < 0 || !(line = malloc((size_t)n + 1))) return -1;
    va_start(ap, fmt);
    vsnprintf(line, (size_t)n + 1, fmt, ap); /* (whole: a line of 70 --val-file too) */
    va_end(ap);
    buf_clear(&t->out);
    buf_clear(&t->err);
    rc = nmzc_run_line(t->ctx, line, NULL);
    free(line);
    return rc;
}

/* ------------------------------------------------------------ files */

static char g_dir[1024];

static void write_file(const char *path, const char *text) {
    FILE *f = fopen(path, "wb");
    if (!f || fputs(text, f) < 0 || fclose(f)) {
        printf("FAIL cannot write %s\n", path);
        exit(1);
    }
}

static void path_in(char *out, size_t n, const char *dir, const char *name) { snprintf(out, n, "%s/%s", dir, name); }

/* rows of x1,x2,y: y = 1 when x1 and x2 are on the same side (a bigger XOR for training that takes a while) */
static void write_big(const char *path, int rows) {
    FILE *f = fopen(path, "wb");
    unsigned s = 12345;
    int i;
    if (!f) exit(1);
    fprintf(f, "x1,x2,y\n");
    for (i = 0; i < rows; i++) {
        double a, b;
        s = s * 1103515245u + 12345u;
        a = (double)(s >> 8 & 0xffff) / 65535.0 - 0.5;
        s = s * 1103515245u + 12345u;
        b = (double)(s >> 8 & 0xffff) / 65535.0 - 0.5;
        fprintf(f, "%.4f,%.4f,%d\n", a, b, (a > 0) == (b > 0));
    }
    fclose(f);
}

static int rm_one(const char *p, const struct stat *s, int flag, struct FTW *w) {
    (void)s;
    (void)flag;
    (void)w;
    return remove(p);
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void sleep_ms(int ms) {
    struct timespec ts;
    ts.tv_sec = ms / 1000;
    ts.tv_nsec = (long)(ms % 1000) * 1000000L;
    nanosleep(&ts, NULL);
}

/* a stop asked from another thread after a delay (nmzc_request_stop) */
typedef struct stopper {
    nmzc_ctx *ctx;
    int ms;
} stopper;

static void *stop_later(void *arg) {
    stopper *s = arg;
    sleep_ms(s->ms);
    nmzc_request_stop(s->ctx);
    return NULL;
}

/* a stop asked after ms unless the test is done first (a bound for a wait that a bug would not end) */
typedef struct guard {
    nmzc_ctx *ctx;
    int ms;
    volatile int done;
} guard;

static void *stop_unless_done(void *arg) {
    guard *g = arg;
    int k;
    for (k = 0; k < g->ms / 50 && !g->done; k++) sleep_ms(50);
    if (!g->done) nmzc_request_stop(g->ctx);
    return NULL;
}

/* ------------------------------------------------------------ the getters' copies (round 5d)
 * nmzc_result, nmzc_result_text, nmzc_failure_get, nmzc_link_get and nmzc_session_get give the caller copies of its
 * own: the checks read them through these, which keep the last KEPT_N of each and free the older ones */
#define KEPT_N 64
static char *g_kept_res[KEPT_N];
static size_t g_kept_res_at;
static nmzc_failure g_kept_f[KEPT_N];
static size_t g_kept_f_at;
static nmzc_link g_kept_l[KEPT_N];
static size_t g_kept_l_at;
static nmzc_session g_kept_s[KEPT_N];
static size_t g_kept_s_at;

static const char *kept_res(char *r) {
    free(g_kept_res[g_kept_res_at % KEPT_N]);
    g_kept_res[g_kept_res_at++ % KEPT_N] = r;
    return r ? r : "";
}
static const char *tres(nmzc_ctx *c) { return kept_res(nmzc_result(c)); }
static const char *tres_text(nmzc_ctx *c, int stream) { return kept_res(nmzc_result_text(c, stream)); }
static void tfail(nmzc_ctx *c, nmzc_failure *f) {
    nmzc_failure_get(c, f);
    nmzc_failure_free(&g_kept_f[g_kept_f_at % KEPT_N]);
    g_kept_f[g_kept_f_at++ % KEPT_N] = *f;
}
static void tlink(nmzc_ctx *c, nmzc_link *l) {
    nmzc_link_get(c, l);
    nmzc_link_free(&g_kept_l[g_kept_l_at % KEPT_N]);
    g_kept_l[g_kept_l_at++ % KEPT_N] = *l;
}
static void tsess(nmzc_ctx *c, nmzc_session *ss) {
    nmzc_session_get(c, ss);
    nmzc_session_free(&g_kept_s[g_kept_s_at % KEPT_N]);
    g_kept_s[g_kept_s_at++ % KEPT_N] = *ss;
}
static void kept_free_all(void) {
    size_t i;
    for (i = 0; i < KEPT_N; i++) {
        free(g_kept_res[i]);
        nmzc_failure_free(&g_kept_f[i]);
        nmzc_link_free(&g_kept_l[i]);
        nmzc_session_free(&g_kept_s[i]);
    }
}

/* ------------------------------------------------------------ local */

static char g_xor[1100], g_big[1100], g_model[1100];

static void test_basics(void) {
    tc t;
    char **w = NULL, buf1[32];
    const char *err = NULL;
    int n;
    nmzc_ctx *bare = nmzc_create(NULL, NULL); /* no callbacks: commands write nowhere */
    CHECK(NULL, bare != NULL, "nmzc_create(NULL, NULL)");
    nmzc_destroy(bare);
    nmzc_destroy(NULL);
    CHECK(NULL, !strcmp(nmzc_version(), "2.0.0-dev"), "nmzc_version: %s", nmzc_version());
    CHECK(NULL, nmzc_build()[0] != '\0', "nmzc_build");
    CHECK(NULL, !strcmp(nmzc_format_duration(100, buf1, sizeof buf1), "1m 40s"), "duration 100: %s", buf1);
    CHECK(NULL, nmzc_parse_duration("90m") == 5400 && nmzc_parse_duration("x") == -1, "parse_duration");

    tc_init(&t, "basics", g_dir, 0);
    n = nmzc_split_line(t.ctx, "train \"a b.csv\" --lr 0.5 # a comment", &w, &err);
    CHECK(&t, n == 4 && !strcmp(w[1], "a b.csv") && !strcmp(w[3], "0.5"), "split: %d words", n);
    nmzc_free_words(w, n);
    n = nmzc_split_line(t.ctx, "train \"unclosed", &w, &err);
    CHECK(&t, n < 0 && err && err[0], "split: an unclosed quote is an error");
    n = nmzc_split_line(t.ctx, "   ", &w, &err);
    CHECK(&t, n == 0, "split: an empty line");
    nmzc_free_words(w, n > 0 ? n : 0);
    {
        char *p = nmzc_client_config_path(t.ctx);
        CHECK(&t, p && !strcmp(p, t.conf), "client.conf from the context's environment: %s", p ? p : "(none)");
        free(p);
    }
    /* version and help: commands, with a result object */
    CHECK(&t, run(&t, "version") == 0 && has(&t.out, " 1.0"), "version: the program's");
    CHECK(&t, run(&t, "version --full") == 0 && has(&t.out, "client_test 1.0 (build test;"), "version --full names the program");
    CHECK(&t, strstr(tres(t.ctx), "\"step\": \"version\"") && strstr(tres(t.ctx), "\"ok\": true"),
          "version's result: %s", tres(t.ctx));
    CHECK(&t, run(&t, "help train") == 0 && has(&t.out, "train"), "help train");
    /* reading and checking commands: errors are the command's, the result says so */
    CHECK(&t, run(&t, "nosuchcommand") != 0 && has(&t.err, "error: "), "an unknown command");
    CHECK(&t, strstr(tres(t.ctx), "\"ok\": false") != NULL, "an unknown command's result: %s", tres(t.ctx));
    CHECK(&t, run(&t, "train %s --lr -1", g_xor) != 0 && has(&t.err, "error: "), "train without a model");
    CHECK(&t, run(&t, "new 2 x 1") != 0 && has(&t.err, "'x' is not a layer"), "new with a bad layer");
    CHECK(&t, run(&t, "train \"unclosed") == 1 && has(&t.err, "error: "), "a line that cannot be split");
    CHECK(&t, t.steps >= 5, "a step event for each command (%d)", t.steps);
    tc_free(&t);
}

static void test_models_local(void) {
    tc t, u;
    nmzc_session s;
    char pred[512];
    tc_init(&t, "local", g_dir, 0);
    CHECK(&t, run(&t, "new 2 4 1 --seed 1") == 0 && has(&t.out, "17 parameters"), "new 2 4 1");
    tsess(t.ctx, &s);
    CHECK(&t, !s.remote && s.has_model && s.unsaved && !s.file, "a new model: local, unsaved");
    CHECK(&t, run(&t, "train %s --lr 0.5", g_xor) == 0 && has(&t.out, "Converged"), "train");
    CHECK(&t, strstr(tres(t.ctx), "\"step\": \"train\"") != NULL, "train's result");
    CHECK(&t, run(&t, "test %s", g_xor) == 0 && has(&t.out, "accuracy 100.0%"), "test");
    CHECK(&t, run(&t, "predict 1 0") == 0 && t.out.n > 0, "predict");
    snprintf(pred, sizeof pred, "%s", buf_s(&t.out));
    CHECK(&t, run(&t, "save %s", g_model) == 0, "save");
    tsess(t.ctx, &s);
    CHECK(&t, s.file && !strcmp(s.file, g_model) && !s.unsaved, "saved: the session's file");
    CHECK(&t, run(&t, "show") == 0 && t.out.n > 0, "show");
    CHECK(&t, run(&t, "load %s", g_model) == 0, "load");
    CHECK(&t, run(&t, "predict 1 0") == 0 && !strcmp(buf_s(&t.out), pred), "predict after load: the same");
    t.lines = (const char *const[]){"1,0", "0,0", NULL};
    CHECK(&t, run(&t, "predict --rows -") == 0 && t.out.n > 0, "predict --rows -: the rows from read_line");
    CHECK(&t, run(&t, "exit") == 0, "exit");
    tsess(t.ctx, &s);
    CHECK(&t, s.quit, "exit: the session says quit");
    tc_free(&t);

    /* the same command text through a whole command line (nmzc_start): the same result */
    tc_init(&u, "command line", g_dir, 0);
    {
        char *argv[] = {"client_test", "-m", g_model, "predict", "1", "0", NULL};
        int shell = -1, rc = nmzc_start(u.ctx, 6, argv, &shell);
        CHECK(&u, rc == 0 && shell == 0 && !strcmp(buf_s(&u.out), pred), "-m FILE predict 1 0 as one command line");
        CHECK(&u, nmzc_finish(u.ctx, rc) == 0, "finish");
    }
    tc_free(&u);

    /* --json: the commands' text is kept, the run's object written at the end */
    tc_init(&u, "json", g_dir, 0);
    {
        char *argv[] = {"client_test", "--json", NULL}, *whole;
        int shell = 0, rc = nmzc_start(u.ctx, 2, argv, &shell);
        nmzc_session s2;
        CHECK(&u, rc == 0 && shell == 1, "--json alone: a shell session");
        tsess(u.ctx, &s2);
        CHECK(&u, s2.json == 1, "the session says JSON");
        CHECK(&u, run(&u, "load %s", g_model) == 0 && u.out.n == 0, "load under --json writes nothing");
        CHECK(&u, run(&u, "predict 1 0") == 0 && u.out.n == 0 && !strcmp(tres_text(u.ctx, NMZC_OUT), pred),
              "predict under --json: its text kept (nmzc_result_text)");
        CHECK(&u, strstr(tres(u.ctx), "\"step\": \"predict\"") != NULL, "predict's result object");
        whole = nmzc_run_json(u.ctx, 0);
        CHECK(&u, whole && strstr(whole, "\"steps\"") && strstr(whole, "\"load\""), "nmzc_run_json: %s", whole ? whole : "");
        free(whole);
        buf_clear(&u.out);
        nmzc_finish(u.ctx, 0);
        CHECK(&u, u.out.n > 0 && u.out.p[0] == '{' && has(&u.out, "\"predict\""), "finish writes the run's object");
    }
    tc_free(&u);

    /* a context used again after nmzc_finish: a new session */
    tc_init(&u, "again", g_dir, 0);
    CHECK(&u, run(&u, "load %s", g_model) == 0, "a session without nmzc_start");
    nmzc_finish(u.ctx, 0);
    tsess(u.ctx, &s);
    CHECK(&u, !s.has_model, "finish ends the session");
    CHECK(&u, run(&u, "load %s", g_model) == 0 && run(&u, "predict 1 0") == 0 && !strcmp(buf_s(&u.out), pred),
          "a second session in the same context");
    tc_free(&u);
}

static void test_progress_and_stop(void) {
    tc t;
    double t0;
    pthread_t th;
    stopper sp;
    /* progress events: a terminal's line, as data */
    tc_init(&t, "progress", g_dir, 1);
    CHECK(&t, run(&t, "new 2 16 1 --seed 3") == 0, "new");
    CHECK(&t, run(&t, "train %s --epochs 40 --lr 0.1 --target-loss 0", g_big) == 0, "train with progress");
    CHECK(&t, t.progress[NMZC_PROGRESS_LINE] > 0, "progress lines (%d)", t.progress[NMZC_PROGRESS_LINE]);
    CHECK(&t, t.progress[NMZC_PROGRESS_CLEAR] > 0 && t.last_progress == NMZC_PROGRESS_CLEAR, "the line is cleared at the end");
    CHECK(&t, !t.frac_back && t.last_frac > 0.5, "the fraction never goes back (last %.3f)", t.last_frac);
    CHECK(&t, !strchr(buf_s(&t.out), '\r'), "no line drawing in the output");
    CHECK(&t, t.stoppable_on[NMZC_STOP_TRAIN] == 1 && t.stoppable_off[NMZC_STOP_TRAIN] == 1, "training is stoppable");
    /* a ranking's line: its passes */
    memset(t.progress, 0, sizeof t.progress);
    t.last_frac = 0;
    CHECK(&t, run(&t, "show importance --data %s --repeats 3", g_big) == 0, "importance with progress");
    CHECK(&t, t.progress[NMZC_PROGRESS_LINE] > 0 && !strncmp(t.last_phase, "pass ", 5) && strstr(t.last_phase, " of "),
          "its passes, as progress lines (%d, the last: %s)", t.progress[NMZC_PROGRESS_LINE], t.last_phase);
    CHECK(&t, !t.frac_back && t.last_progress == NMZC_PROGRESS_CLEAR, "the fraction never goes back, the line is cleared");

    /* stopped by the stop callback once progress came */
    t.stop_after_events = 2;
    t0 = now_s();
    CHECK(&t, run(&t, "train %s --epochs 100000 --lr 0.1 --target-loss 0", g_big) == 0, "a stopped training succeeds");
    CHECK(&t, now_s() - t0 < 60, "the stop callback stopped it (%.1fs)", now_s() - t0);
    CHECK(&t, has(&t.out, "Stopped") && strstr(tres(t.ctx), "\"interrupted\": true"), "stopped: said, and in the result");
    CHECK(&t, t.stop_polls > 0, "the stop callback was asked");
    t.stop_after_events = 0;
    CHECK(&t, run(&t, "predict 0.1 0.2") == 0, "the model is kept after the stop");
    tc_free(&t);

    /* stopped from another thread (no progress events: not a terminal) */
    tc_init(&t, "request_stop", g_dir, 0);
    CHECK(&t, run(&t, "new 2 16 1 --seed 3") == 0, "new");
    sp.ctx = t.ctx;
    sp.ms = 400;
    t0 = now_s();
    pthread_create(&th, NULL, stop_later, &sp);
    CHECK(&t, run(&t, "train %s --epochs 100000 --lr 0.1 --target-loss 0", g_big) == 0, "train, stopped from a thread");
    pthread_join(th, NULL);
    CHECK(&t, now_s() - t0 < 60 && has(&t.out, "Stopped"), "nmzc_request_stop stopped it (%.1fs)", now_s() - t0);
    CHECK(&t, t.progress[NMZC_PROGRESS_LINE] == 0, "no progress events without nmzc_options.progress");
    /* importance: a stop keeps the groups finished */
    sp.ms = 300;
    pthread_create(&th, NULL, stop_later, &sp);
    t0 = now_s();
    { /* stopped after a group: the groups finished; before the first: nothing to rank (an error) */
        int rc = run(&t, "show importance --data %s --repeats 1000", g_big);
        CHECK(&t, (rc == 0 && has(&t.out, "Stopped")) || (rc == 1 && has(&t.err, "stopped before a whole group")),
              "importance, stopped: %d", rc);
    }
    pthread_join(th, NULL);
    CHECK(&t, now_s() - t0 < 120 && t.stoppable_on[NMZC_STOP_REPEATS] == 1 && t.stoppable_off[NMZC_STOP_REPEATS] == 1,
          "importance is stoppable (%.1fs)", now_s() - t0);
    /* a generation: a stop ends it with what it made */
    CHECK(&t, run(&t, "new text 16 8:embed 8:heads=2 96:out --vocab ascii --seed 1") == 0, "new text");
    sp.ms = 500;
    pthread_create(&th, NULL, stop_later, &sp);
    t0 = now_s();
    CHECK(&t, run(&t, "generate ab --length 1000000 --end \"\"") == 0 && has(&t.out, "Stopped (Ctrl-C)"),
          "generate, stopped");
    pthread_join(th, NULL);
    CHECK(&t, now_s() - t0 < 60 && t.stoppable_on[NMZC_STOP_GENERATE] >= 1 &&
                  t.stoppable_on[NMZC_STOP_GENERATE] == t.stoppable_off[NMZC_STOP_GENERATE],
          "generation is stoppable (%.1fs)", now_s() - t0);
    /* a stop asked before the work: the work begins afresh */
    CHECK(&t, run(&t, "new 2 4 1 --seed 1") == 0, "new");
    nmzc_request_stop(t.ctx);
    CHECK(&t, run(&t, "train %s --epochs 3 --lr 0.1", g_xor) == 0 && !has(&t.out, "Stopped"), "an old stop is forgotten");
    tc_free(&t);

    /* a program's own name for what stops the work, or none */
    g_stop_name = "the Stop button";
    tc_init(&t, "stop_name", g_dir, 1);
    CHECK(&t, run(&t, "new 2 16 1 --seed 3") == 0, "new");
    t.stop_after_events = 2;
    CHECK(&t, run(&t, "train %s --epochs 100000 --lr 0.1 --target-loss 0", g_big) == 0 &&
                  has(&t.out, "Stopped (the Stop button) ") && !has(&t.out, "Ctrl-C"),
          "the stop, named");
    tc_free(&t);
    g_stop_name = "";
    tc_init(&t, "stop_name none", g_dir, 1);
    CHECK(&t, run(&t, "new 2 16 1 --seed 3") == 0, "new");
    t.stop_after_events = 2;
    CHECK(&t, run(&t, "train %s --epochs 100000 --lr 0.1 --target-loss 0", g_big) == 0 && has(&t.out, "Stopped after") &&
                  !has(&t.out, "Stopped (") && !has(&t.out, "Ctrl-C"),
          "the stop, unnamed");
    tc_free(&t);
    g_stop_name = NULL;
}

/* why a command failed, in parts; a chat's turns */
static void test_failure_and_turns(void) {
    tc t;
    nmzc_failure f;
    tc_init(&t, "failure", g_dir, 0);
    tfail(t.ctx, &f);
    CHECK(&t, !f.failed && !f.message[0], "no failure before a command");
    CHECK(&t, run(&t, "new 2 4 1 --seed 1") == 0, "new");
    CHECK(&t, run(&t, "train %s/no-such.csv --epochs 1", g_dir) != 0, "a missing file");
    tfail(t.ctx, &f);
    CHECK(&t, f.failed && !f.reached && strstr(f.message, "no-such.csv") && strncmp(f.message, "error", 5),
          "its failure: %s", f.message);
    CHECK(&t, run(&t, "predict 1 0") == 0, "predict");
    tfail(t.ctx, &f);
    CHECK(&t, !f.failed && !f.message[0], "a command that worked: no failure");
    /* a chat: its answers begin and end */
    CHECK(&t, run(&t, "new text 64 8:embed 8 96:out --length 4 --chat-user \"U: \" --chat-agent \"A: \" --seed 1") == 0,
          "a chat model");
    CHECK(&t, run(&t, "chat --say Hi --say Again --length 4 --seed 1") == 0 && has(&t.out, "A: "), "chat");
    CHECK(&t, t.turns[1] == 2 && t.turns[0] == 2 && t.turns[2] == 0, "two turns began and ended (%d %d %d)", t.turns[1],
          t.turns[0], t.turns[2]);
    tc_free(&t);
}

/* one context per thread: the same commands give the same results at once */
typedef struct worker {
    char dir[1100], pred[512];
    int rc;
} worker;

static void *work(void *arg) {
    worker *w = arg;
    tc t;
    tc_init(&t, "thread", w->dir, 0);
    w->rc = run(&t, "new 2 8 1 --seed 7");
    w->rc |= run(&t, "train %s --epochs 300 --lr 0.5", g_xor);
    w->rc |= run(&t, "predict 1 0");
    snprintf(w->pred, sizeof w->pred, "%s", buf_s(&t.out));
    tc_free(&t);
    return NULL;
}

static void test_threads(void) {
    enum { N = 4 };
    pthread_t th[N];
    worker w[N];
    int i;
    for (i = 0; i < N; i++) {
        memset(&w[i], 0, sizeof w[i]);
        snprintf(w[i].dir, sizeof w[i].dir, "%s", g_dir);
        pthread_create(&th[i], NULL, work, &w[i]);
    }
    for (i = 0; i < N; i++) pthread_join(th[i], NULL);
    for (i = 0; i < N; i++)
        CHECK(NULL, w[i].rc == 0 && w[i].pred[0] && !strcmp(w[i].pred, w[0].pred), "thread %d: %s", i, w[i].pred);
}

/* two contexts in one program: each its own CPU kernels and GPU driver (round 4b, item 6) */
static void test_two_settings(void) {
    tc a, b;
    char *av[] = {"client_test", "--cpu-kernels", "reference", "--gpu-driver", "cudnn", NULL};
    char *bv[] = {"client_test", "--cpu-kernels", "fast", "--gpu-driver", "native", NULL};
    int shell = 0;
    tc_init(&a, "settings a", g_dir, 0);
    tc_init(&b, "settings b", g_dir, 0);
    CHECK(&a, nmzc_start(a.ctx, 5, av, &shell) == 0, "a: reference kernels, cuDNN");
    CHECK(&b, nmzc_start(b.ctx, 5, bv, &shell) == 0, "b: fast kernels, native");
    CHECK(&a, run(&a, "show device --full") == 0 && has(&a.out, "CPU kernels: reference") &&
                  a.kernels_seen == NMZ_CPU_REFERENCE && a.driver_seen == NMZ_GPU_CUDNN,
          "a keeps its own (kernels %d, driver %d)", a.kernels_seen, a.driver_seen);
    CHECK(&b, run(&b, "show device --full") == 0 && has(&b.out, "CPU kernels: fast") &&
                  b.kernels_seen == NMZ_CPU_FAST && b.driver_seen == NMZ_GPU_NATIVE,
          "b keeps its own (kernels %d, driver %d)", b.kernels_seen, b.driver_seen);
    CHECK(&a, run(&a, "show device --full") == 0 && has(&a.out, "CPU kernels: reference") &&
                  a.kernels_seen == NMZ_CPU_REFERENCE && a.driver_seen == NMZ_GPU_CUDNN,
          "a again (kernels %d, driver %d)", a.kernels_seen, a.driver_seen);
    nmzc_finish(a.ctx, 0);
    nmzc_finish(b.ctx, 0);
    tc_free(&a);
    tc_free(&b);
}

/* ------------------------------------------------------------ a server */

static const char *g_server;

typedef struct server {
    pid_t pid;
    int port;
    char dir[1100];
} server;

/* the server with its own folders, home and port; extra: more arguments (NULL-ended) */
static int server_start(server *s, const char *name, const char *const *extra, const char *stdin_file) {
    char a[40][1200], port_file[1200], log[1200];
    char *argv[48];
    int n = 0, i;
    snprintf(s->dir, sizeof s->dir, "%s/%s", g_dir, name);
    mkdir(s->dir, 0700);
    snprintf(a[0], sizeof a[0], "%s/home", s->dir);
    mkdir(a[0], 0700);
    snprintf(port_file, sizeof port_file, "%s/port", s->dir);
    snprintf(log, sizeof log, "%s/server.out", s->dir);
    argv[n++] = (char *)g_server;
#define ARG(...) (snprintf(a[n], sizeof a[n], __VA_ARGS__), argv[n] = a[n], n++)
    ARG("--models-dir");
    ARG("%s/models", s->dir);
    ARG("--datasets-dir");
    ARG("%s/datasets", s->dir);
    ARG("--tokens-file");
    ARG("%s/tokens.conf", s->dir);
    ARG("--set");
    ARG("auth.accounts_file=%s/accounts.json", s->dir);
    ARG("--set");
    ARG("jobs.dir=%s/jobs", s->dir);
    ARG("--set");
    ARG("logging.audit_file=%s/audit.log", s->dir);
    for (i = 0; extra && extra[i]; i++) ARG("%s", extra[i]);
    if (!stdin_file) {
        ARG("--port");
        ARG("0");
        ARG("--port-file");
        ARG("%s", port_file);
        ARG("--log-file");
        ARG("%s/server.log", s->dir);
    }
#undef ARG
    argv[n] = NULL;
    {
        pid_t parent = getpid();
        s->pid = fork();
        if (s->pid == 0) {
#if defined(__linux__)
            /* the server ends with the test, however the test ends (a crash, a timeout's kill): no server left behind */
            prctl(PR_SET_PDEATHSIG, SIGTERM);
#endif
            if (getppid() != parent) _exit(127); /* (the test ended already) */
        }
    }
    if (s->pid < 0) return -1;
    if (s->pid == 0) {
        char home[1200];
        int fd = open(log, O_WRONLY | O_CREAT | O_APPEND, 0600);
        snprintf(home, sizeof home, "%s/home", s->dir);
        setenv("HOME", home, 1);
        unsetenv("XDG_CONFIG_HOME");
        if (fd >= 0) {
            dup2(fd, 1);
            dup2(fd, 2);
        }
        if (stdin_file) {
            int in = open(stdin_file, O_RDONLY);
            if (in >= 0) dup2(in, 0);
        }
        execv(g_server, argv);
        _exit(127);
    }
    if (stdin_file) { /* a one-off run (--create-admin): its exit code */
        int st = 0;
        waitpid(s->pid, &st, 0);
        s->pid = 0;
        return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
    }
    for (i = 0; i < 1200 && s->port <= 0; i++) { /* (up to 60 s, a loaded machine's; not past the server's end) */
        FILE *f = fopen(port_file, "r");
        int st;
        if (f) {
            if (fscanf(f, "%d", &s->port) != 1) s->port = 0;
            fclose(f);
        }
        if (s->port <= 0 && waitpid(s->pid, &st, WNOHANG) == s->pid) {
            s->pid = 0; /* (it ended: server.out says why) */
            break;
        }
        if (s->port <= 0) sleep_ms(50);
    }
    return s->port > 0 && s->port != 6769 ? 0 : -1;
}

static void server_stop(server *s) {
    int st;
    if (s->pid <= 0) return;
    kill(s->pid, SIGTERM);
    waitpid(s->pid, &st, 0);
    s->pid = 0;
}

/* the job id in "Job j12 (...": "" when none */
static void job_id(const buf *b, char *out, size_t n) {
    const char *p = strstr(buf_s(b), "Job j");
    size_t k = 0;
    out[0] = '\0';
    if (!p) return;
    p += 4;
    while (p[k] && p[k] != ' ' && p[k] != ':' && k + 1 < n) k++;
    memcpy(out, p, k);
    out[k] = '\0';
}

static void test_server_tokens(void) {
    server s;
    tc t;
    nmzc_session ss;
    char conf_dir[1100], tok_path[1200], conf[2400], jid[64], jid2[64];
    const char *tok = "client-test-admin-token-0123456789abcdef";
    double t0;
    pthread_t th;
    stopper sp;
    memset(&s, 0, sizeof s);
    snprintf(conf_dir, sizeof conf_dir, "%s/tok", g_dir);
    mkdir(conf_dir, 0700);
    path_in(tok_path, sizeof tok_path, conf_dir, "tokens.conf");
    snprintf(conf, sizeof conf, "admin admin %s\n", tok);
    write_file(tok_path, conf);
    {
        const char *extra[] = {"--set", "jobs.max_concurrent=2", NULL};
        if (server_start(&s, "tok", extra, NULL)) {
            CHECK(NULL, 0, "the test server did not start (see %s/server.out)", s.dir);
            server_stop(&s);
            return;
        }
    }
    tc_init(&t, "server", conf_dir, 1);
    /* (uploads not compressed: what is sent before a stop is that much of the file, not still in the compressor; the
     * CLI's tests compress) */
    snprintf(conf, sizeof conf, "default = srv\n[srv]\nhost = 127.0.0.1:%d\ntoken = %s\nsave = server\ncompress = no\n",
             s.port, tok);
    write_file(t.conf, conf);
    chmod(t.conf, 0600);
    {
        char *argv[] = {"client_test", NULL};
        int shell = 0;
        CHECK(&t, nmzc_start(t.ctx, 1, argv, &shell) == 0 && shell == 1, "a session on the default profile");
    }
    tsess(t.ctx, &ss);
    CHECK(&t, ss.remote && ss.port == s.port && ss.server_line && strstr(ss.server_line, "127.0.0.1"), "the session is the server's");
    CHECK(&t, run(&t, "show device") == 0 && has(&t.out, "Device on server 127.0.0.1:"), "show device: the server's");
    CHECK(&t, run(&t, "show server") == 0, "show server");
    /* models */
    CHECK(&t, run(&t, "new 2 4 1 --name ct-xor --seed 1") == 0 && has(&t.out, "17 parameters"), "new on the server");
    tsess(t.ctx, &ss);
    CHECK(&t, !strcmp(ss.model, "ct-xor"), "the current model is the server's: %s", ss.model);
    t.job_events = 0;
    CHECK(&t, run(&t, "train %s --lr 0.5", g_xor) == 0 && has(&t.out, "Converged"), "train on the server (an upload)");
    CHECK(&t, t.job_events >= 2 && t.job_seen[0] == 'j' && !strcmp(t.job_state, "succeeded"),
          "its job's states, told (%d, the last: %s %s)", t.job_events, t.job_seen, t.job_state);
    CHECK(&t, run(&t, "test %s", g_xor) == 0 && has(&t.out, "accuracy 100.0%"), "test on the server");
    { /* a step that uploads two files: upload_bytes once, their sum (round 4a, item 9) */
        char tr[1200], val[1200];
        const char *r, *at;
        int n = 0;
        path_in(tr, sizeof tr, g_dir, "xor-train.csv");
        path_in(val, sizeof val, g_dir, "xor-val.csv");
        write_file(tr, "x1,x2,xor\n0,0,0\n0,1,1\n1,0,1\n1,1,0\n0,0,0\n0,0,0\n");
        write_file(val, "x1,x2,xor\n0,0,0\n0,1,1\n1,0,1\n1,1,0\n1,1,0\n");
        CHECK(&t, run(&t, "train %s --val-file %s --epochs 2", tr, val) == 0, "train with a validation file");
        r = tres(t.ctx);
        for (at = r; (at = strstr(at, "\"upload_bytes\": ")) != NULL; at++) n++;
        CHECK(&t, n == 1 && strstr(r, "\"upload_bytes\": 86,") && strstr(r, "\"upload_wire_bytes\": "),
              "upload_bytes once (%d), 46 + 40 bytes: %s", n, r);
        for (n = 0, at = r; (at = strstr(at, "\"upload_wire_bytes\": ")) != NULL; at++) n++;
        CHECK(&t, n == 1, "upload_wire_bytes once (%d)", n);
    }
    { /* Ctrl-C's object under --json, --jsonl (round 4a, item 6) */
        char *j = nmzc_stopped_json(t.ctx, 0, "Stopped (Ctrl-C)"), *l = nmzc_stopped_json(t.ctx, 1, "Stopped (Ctrl-C)");
        CHECK(&t, j && !strncmp(j, "{\"ok\": false, \"stopped\": true, \"server\": {\"host\": ", 49) && strstr(j, "\"steps\": [{") &&
                      strstr(j, "\"error\": {\"message\": \"Stopped (Ctrl-C)\"}}\n"),
              "nmzc_stopped_json: %s", j ? j : "(null)");
        CHECK(&t, l && !strcmp(l, "{\"ok\": false, \"stopped\": true, \"error\": {\"message\": \"Stopped (Ctrl-C)\"}}\n"),
              "nmzc_stopped_json, a line: %s", l ? l : "(null)");
        { /* lines 2: the same object with "steps": [], the run's steps between the brackets make it whole */
            char *e = nmzc_stopped_json(t.ctx, 2, "Stopped (Ctrl-C)"), *run = nmzc_run_json(t.ctx, 0), *at, *rs;
            int same = 0;
            if (e && run && j && strlen(j) > strlen(e) && (at = strstr(e, "\"steps\": []")) &&
                (rs = strstr(run, "\"steps\": [")) != NULL) { /* j: e with the run's steps between the brackets */
                size_t head = (size_t)(at - e) + strlen("\"steps\": ["), sn = strlen(j) - strlen(e);
                same = !strncmp(j, e, head) && strlen(rs) > strlen("\"steps\": [") + sn &&
                       !strncmp(j + head, rs + strlen("\"steps\": ["), sn) && rs[strlen("\"steps\": [") + sn] == ']' &&
                       !strcmp(j + head + sn, e + head);
            }
            CHECK(&t, same, "nmzc_stopped_json without its steps: %s", e ? e : "(null)");
            free(e);
            free(run);
        }
        free(j);
        free(l);
    }
    { /* a server's generate written as it came: its step has the text (round 4a, item 10) */
        char vocab[1200], want[600];
        size_t n;
        path_in(vocab, sizeof vocab, g_dir, "run.txt");
        CHECK(&t, run(&t, "new text 16 16:embed 16 29:out --vocab %s --seed 1 --name ct-text", vocab) == 0, "a text model there");
        CHECK(&t, run(&t, "generate the --seed 3 --length 10") == 0 && t.out.n > 3, "its generate");
        n = t.out.n;
        while (n > 0 && t.out.p[n - 1] == '\n') n--;
        snprintf(want, sizeof want, "\"text\": \"%.*s\"", (int)n, t.out.p);
        CHECK(&t, strstr(tres(t.ctx), want) != NULL, "the step has the text (%s): %s", want, tres(t.ctx));
        { /* stopped while it streams: the step has the text that came until then */
            const char *stop;
            t.stop_at_out = 40;
            CHECK(&t, run(&t, "generate the --seed 3 --length 100000") == 0, "a long generate, stopped");
            t.stop_at_out = 0;
            stop = t.out.p ? strstr(t.out.p, "\nStopped") : NULL;
            n = stop ? (size_t)(stop - t.out.p) : 0;
            { /* as JSON writes it (a model's text may end with a newline) */
                size_t i, w = (size_t)snprintf(want, sizeof want, "\"text\": \"");
                for (i = 0; i < n && w + 4 < sizeof want; i++) {
                    if (t.out.p[i] == '\n' || t.out.p[i] == '"' || t.out.p[i] == '\\') want[w++] = '\\';
                    want[w++] = t.out.p[i] == '\n' ? 'n' : t.out.p[i];
                }
                snprintf(want + w, sizeof want - w, "\"");
            }
            CHECK(&t, n > 3 && strstr(tres(t.ctx), want) && strstr(tres(t.ctx), "\"interrupted\": true"),
                  "its step has the text until the stop (%s): %s", want, tres(t.ctx));
        }
        CHECK(&t, run(&t, "models delete ct-text --yes") == 0 && run(&t, "load ct-xor") == 0, "back to ct-xor");
    }
    CHECK(&t, run(&t, "predict 1 0") == 0 && t.out.n > 0, "predict on the server");
    CHECK(&t, run(&t, "models list") == 0 && has(&t.out, "ct-xor"), "models list");
    CHECK(&t, run(&t, "models copy ct-xor ct-copy") == 0 && has(&t.out, "Copied"), "models copy");
    CHECK(&t, run(&t, "models delete ct-copy --yes") == 0 && has(&t.out, "Deleted model ct-copy"), "models delete");
    { /* (round 5e) a delete lists first and asks: the confirm callback's answer; --dry-run never asks */
        int ask0;
        t.confirm_answer = -1; /* no one to ask: nothing deleted */
        t.confirms = 0;
        CHECK(&t, run(&t, "models copy ct-xor ct-del") == 0, "a model to delete");
        CHECK(&t, run(&t, "models delete ct-del") == 1 && has(&t.err, "there is no terminal to ask on: nothing deleted") &&
                      has(&t.err, "hint: --yes deletes without asking") && t.confirms == 1 && has(&t.out, "ct-del"),
              "no one to ask: refused (%d asked)", t.confirms);
        CHECK(&t, run(&t, "models list") == 0 && has(&t.out, "ct-del "), "and the model is still there");
        t.confirm_answer = 0;
        CHECK(&t, run(&t, "models delete ct-del") == 1 && has(&t.err, "nothing deleted (the answer was not yes)") &&
                      strstr(t.confirm_q, "Delete it? [y/N]"),
              "the answer no: nothing deleted (%s)", t.confirm_q);
        ask0 = t.confirms;
        { /* (the result read once, after the run: a check's message is read in any order with its condition) */
            int rc = run(&t, "models delete ct-del --dry-run");
            const char *res = tres(t.ctx);
            int preview = nmzc_has(t.ctx, "delete-preview") == 1;
            CHECK(&t, rc == 0 && has(&t.out, "Would delete in ") && t.confirms == ask0 && strstr(res, "\"dry_run\": true") &&
                          strstr(res, "\"items\": [{\"name\": \"ct-del\"") && strstr(res, "\"listed\": ") &&
                          strstr(res, "\"freed_known\": ") && !strstr(res, "\"done\""),
                  "--dry-run: the list as data, not asked: %s", res);
            CHECK(&t, !preview || (strstr(res, "\"freed_known\": true") && !strstr(res, "\"freed\": null")),
                  "a server with delete-preview: the space freed: %s", res);
            CHECK(&t, preview || (strstr(res, "\"freed\": null") && strstr(res, "no capability delete-preview")),
                  "a server without: freed null, and its note: %s", res);
            CHECK(&t, run(&t, "models list") == 0 && has(&t.out, "ct-del "), "and nothing deleted");
        }
        t.confirm_answer = 1;
        {
            int rc = run(&t, "models delete ct-del");
            const char *res = tres(t.ctx);
            CHECK(&t, rc == 0 && has(&t.out, "Deleted model ct-del") && t.confirms == ask0 + 1 &&
                          strstr(res, "\"deleted\": [\"ct-del\"]") &&
                          (nmzc_has(t.ctx, "delete-preview") != 1 || strstr(res, "\"done\": {\"items\": [")),
                  "the answer yes: deleted: %s", res);
        }
        CHECK(&t, run(&t, "models delete ct-del --yes") == 1, "and gone");
        t.confirm_answer = -1;
        CHECK(&t, run(&t, "datasets delete zz-none*") == 1 &&
                      (nmzc_has(t.ctx, "datasets-delete-many") == 1 ? has(&t.err, "no dataset's name") && !has(&t.err, "not_found")
                                                                    : has(&t.err, "no capability datasets-delete-many")),
              "a pattern that matches none: the server's error (or the capability it lacks)");
        if (nmzc_has(t.ctx, "datasets-delete-many") == 1) { /* the datasets of a model: listed, not asked, kept */
            int rc = run(&t, "datasets delete -m ct-xor --dry-run");
            const char *res = tres(t.ctx);
            CHECK(&t, rc == 0 && has(&t.out, "Would delete in ") && strstr(res, "\"models\": [{\"name\": \"ct-xor\"") &&
                          strstr(res, "\"blocked\": [") && strstr(res, "\"unlinked\": ["),
                  "datasets delete -m: the server's list: %s", res);
        }
        CHECK(&t, run(&t, "datasets delete *") == 1 && has(&t.err, "a pattern is the start of a dataset's name"),
              "* alone: refused");
        CHECK(&t, run(&t, "datasets delete a b -m c") == 1 && has(&t.err, "not both"), "names and -m: refused");
    }
    /* datasets: a file is sent once */
    CHECK(&t, run(&t, "datasets upload %s", g_big) == 0 && has(&t.out, "Dataset "), "datasets upload");
    CHECK(&t, t.bytes[NMZC_TRANSFER_READING] > 0 && t.bytes[NMZC_TRANSFER_SENDING] > 0 && t.bytes_size > 0 &&
                  t.bytes_done == t.bytes_size,
          "the upload's bytes: read %d, sent %d (%lld of %lld)", t.bytes[NMZC_TRANSFER_READING],
          t.bytes[NMZC_TRANSFER_SENDING], t.bytes_done, t.bytes_size);
    {
        char other[1200];
        nmzc_failure f;
        path_in(other, sizeof other, g_dir, "other.csv");
        write_big(other, 60000); /* (pieces of 256 KiB: some are sent before the stop) */
        t.stop_on_send = 3;
        t.send_polls = 0;
        memset(t.bytes, 0, sizeof t.bytes); /* (the earlier upload's: it stops while this one is sent, not read) */
        CHECK(&t, run(&t, "datasets upload %s", other) == 1 && has(&t.err, "error: the upload of ") &&
                      has(&t.err, " was stopped"),
              "an upload stopped by the stop callback");
        tfail(t.ctx, &f);
        CHECK(&t, f.failed && !f.reached && strstr(f.message, "was stopped"), "its failure: %s", f.message);
        t.stop_on_send = 0;
        CHECK(&t, run(&t, "datasets upload %s", other) == 0 && has(&t.out, "Dataset ") &&
                      has(&t.out, "resuming the upload of ") && has(&t.out, "the server kept what it received"),
              "the same upload goes on from what the server kept");

        CHECK(&t, run(&t, "models delete ct-none --yes") == 1, "a model that is not there");
        tfail(t.ctx, &f);
        CHECK(&t, f.failed && f.reached && f.code > 0 && !strcmp(f.name, "not_found") && f.server_message[0] &&
                      !strstr(f.message, "not_found") && strstr(f.message, f.server_message),
              "the server's failure: %d %s: %s (the message without its name, round 6a: %s)", f.code, f.name,
              f.server_message, f.message);
        CHECK(&t, strstr(tres(t.ctx), "\"code\": \"not_found\"") != NULL,
              "the step's error object has the server's code (round 6a): %s", tres(t.ctx));
    }
    {
        char saved[1200];
        path_in(saved, sizeof saved, g_dir, "saved.nmz");
        memset(t.bytes, 0, sizeof t.bytes);
        CHECK(&t, run(&t, "save %s", saved) == 0 && has(&t.out, "Saved model ct-xor"), "save");
        CHECK(&t, t.bytes[NMZC_TRANSFER_RECEIVING] > 0 && t.bytes_size > 0 && t.bytes_done == t.bytes_size,
              "the download's bytes: %d (%lld of %lld)", t.bytes[NMZC_TRANSFER_RECEIVING], t.bytes_done, t.bytes_size);
    }
    CHECK(&t, run(&t, "datasets upload %s", g_big) == 0 && has(&t.out, "Dataset "), "the same file again");
    CHECK(&t, run(&t, "datasets upload %s --images --format nmzd", g_big) == 1 && has(&t.err, "--images goes with CSV files"),
          "--images is for a CSV");
    CHECK(&t, run(&t, "datasets list") == 0 && has(&t.out, "Datasets in"), "datasets list");
    /* jobs: detached, followed, stopped while followed (the job goes on), cancelled */
    CHECK(&t, run(&t, "train %s --epochs 10000 --lr 0.1 --target-loss 0 --detach", g_big) == 0 && has(&t.out, "detached"),
          "train --detach");
    job_id(&t.out, jid, sizeof jid);
    CHECK(&t, jid[0] == 'j', "a job id: %s", jid);
    { /* --detach: the job object, as jobs show has it (round 4a, item 5) */
        char want[200];
        snprintf(want, sizeof want, "\"job\": {\"id\": \"%s\", \"type\": \"train\"", jid);
        CHECK(&t, strstr(tres(t.ctx), want) && strstr(tres(t.ctx), "\"detached\": true"),
              "train --detach's job object: %s", tres(t.ctx));
    }
    CHECK(&t, run(&t, "jobs list") == 0 && has(&t.out, jid), "jobs list");
    CHECK(&t, run(&t, "jobs show %s", jid) == 0, "jobs show");
    sp.ctx = t.ctx;
    sp.ms = 1500;
    pthread_create(&th, NULL, stop_later, &sp);
    t0 = now_s();
    {
        int rc = run(&t, "jobs wait %s", jid);
        char want[200];
        snprintf(want, sizeof want, "detached: job %s goes on", jid);
        CHECK(&t, rc == 130 && has(&t.err, want), "jobs wait stopped: %d (%.1fs)", rc, now_s() - t0);
        CHECK(&t, strstr(t.detach_msg, want) != NULL, "the stoppable event's message");
    }
    pthread_join(th, NULL);
    CHECK(&t, run(&t, "jobs show %s", jid) == 0 && !has(&t.out, "cancelled"), "the job goes on after the stop");
    CHECK(&t, run(&t, "jobs cancel %s", jid) == 0, "jobs cancel");
    CHECK(&t, run(&t, "jobs wait %s", jid) == 1 && has(&t.err, "cancelled"), "the job ends cancelled");
    /* a plan: two stages, then waited for */
    CHECK(&t, run(&t, "train %s %s --epochs 2 --stages", g_xor, g_xor) == 0, "train --stages");
    CHECK(&t, run(&t, "jobs wait ct-xor") == 0 && has(&t.out, "Plan of model ct-xor"), "the plan, waited for");
    { /* on a terminal (its progress line, then its end): one stoppable wait, no moment between the two where a Ctrl-C
       * ends the program unsaid (round 5c, D7) */
        char sj[64];
        CHECK(&t, run(&t, "train %s --epochs 3 --detach", g_xor) == 0, "a short job");
        job_id(&t.out, sj, sizeof sj);
        t.detach_starts = 0;
        CHECK(&t, run(&t, "jobs wait %s", sj) == 0 && t.detach_starts == 1 && t.detach_depth == 0,
              "jobs wait on a terminal: one stoppable wait (%d, %d)", t.detach_starts, t.detach_depth);
    }
    CHECK(&t, run(&t, "status ct-xor") == 0, "status of the model");
    /* a training on the server stopped by the stop callback: it goes on there */
    CHECK(&t, run(&t, "train %s --epochs 10000 --lr 0.1 --target-loss 0 --detach", g_big) == 0, "another job");
    job_id(&t.out, jid2, sizeof jid2);
    t.stop_after_events = 1;
    memset(t.progress, 0, sizeof t.progress);
    {
        int rc = run(&t, "jobs wait %s", jid2);
        CHECK(&t, rc == 130 && has(&t.err, "detached: job"), "the stop callback during jobs wait: %d", rc);
    }
    t.stop_after_events = 0;
    { /* jobs wait: one stoppable wait from before its first request to its end (round 5c, D7). A stop asked while it
       * connects (a Ctrl-C then) detaches as one later does; the job goes on. It was asked before the wait was
       * stoppable, and lost: the wait went on to the job's end (a terminal's Ctrl-C ended the program, 130, unsaid) */
        tc w;
        guard g;
        char want[200];
        int rc;
        snprintf(want, sizeof want, "detached: job %s goes on", jid2);
        tc_init(&w, "jobs wait, stopped while it connects", conf_dir, 0);
        w.stop_in_connect = 1;
        memset(&g, 0, sizeof g);
        g.ctx = w.ctx;
        g.ms = 20000;
        pthread_create(&th, NULL, stop_unless_done, &g);
        t0 = now_s();
        rc = run(&w, "jobs wait %s", jid2);
        g.done = 1;
        pthread_join(th, NULL);
        CHECK(&w, w.connects == 1 && w.connect_in_detach == 1, "it connects within the stoppable wait (%d, %d)", w.connects,
              w.connect_in_detach);
        CHECK(&w, rc == 130 && has(&w.err, want) && now_s() - t0 < 15, "stopped while it connects: detached (%d, %.1f s)", rc,
              now_s() - t0);
        CHECK(&w, w.detach_starts == 1 && w.detach_depth == 0, "one stoppable wait (%d, %d)", w.detach_starts, w.detach_depth);
        CHECK(&w, run(&w, "jobs show %s", jid2) == 0 && !has(&w.out, "cancelled"), "the job goes on");
        tc_free(&w);
    }
    CHECK(&t, run(&t, "jobs cancel %s", jid2) == 0, "cancelled");
    CHECK(&t, run(&t, "jobs wait %s", jid2) == 1, "the second job ends cancelled");
    { /* jobs output --out stopped while it downloads: the next one goes on from FILE.part (round 4a, item 7) */
        char rows[1200], out[1200], whole[1200], part[1300], pj[64];
        struct stat a, b;
        path_in(rows, sizeof rows, g_dir, "rows.csv");
        path_in(out, sizeof out, g_dir, "rows-out.csv");
        path_in(whole, sizeof whole, g_dir, "rows-whole.csv");
        snprintf(part, sizeof part, "%s.part", out);
        write_big(rows, 300000);
        CHECK(&t, run(&t, "predict --data %s --detach", rows) == 0, "a predict job with an output");
        job_id(&t.out, pj, sizeof pj);
        CHECK(&t, run(&t, "jobs wait %s", pj) == 0, "it ends");
        CHECK(&t, run(&t, "jobs output %s --out %s", pj, whole) == 0, "its output whole");
        memset(t.bytes, 0, sizeof t.bytes);
        t.stop_on_recv = 2;
        CHECK(&t, run(&t, "jobs output %s --out %s", pj, out) != 0 && stat(part, &a) == 0 && a.st_size > 0 && stat(out, &b) != 0,
              "stopped while it downloads: FILE.part holds what came");
        t.stop_on_recv = 0;
        CHECK(&t, run(&t, "jobs output %s --out %s", pj, out) == 0 && has(&t.out, "resuming the output of job"),
              "the next one goes on from it");
        CHECK(&t, stat(out, &a) == 0 && stat(whole, &b) == 0 && a.st_size == b.st_size && stat(part, &b) != 0,
              "the same output, FILE.part gone");
        {
            FILE *x = fopen(out, "rb"), *y = fopen(whole, "rb");
            int same = x && y, c1 = 0, c2 = 0;
            while (same && (c1 = fgetc(x)) != EOF) same = (c2 = fgetc(y)) == c1;
            CHECK(&t, same && fgetc(y) == EOF, "byte for byte");
            if (x) fclose(x);
            if (y) fclose(y);
        }
    }
    CHECK(&t, run(&t, "models delete ct-xor --yes") == 0, "delete the model");
    { /* the connection lost during an upload: a stop while it waits to try again ends it at once (round 4a, item 3;
       * the server is gone after this) */
        char lost[1200];
        double took;
        int rc;
        path_in(lost, sizeof lost, g_dir, "lost.csv");
        write_big(lost, 70000);
        t.kill_pid = s.pid;
        t.kill_on_send = 3;
        t.send_polls = 0;
        t.stop_after_kill = 0.5;
        memset(t.bytes, 0, sizeof t.bytes);
        rc = run(&t, "datasets upload %s", lost);
        took = now_s() - t.killed_at;
        CHECK(&t, t.killed_at > 0 && rc != 0 && has(&t.err, "trying again in 2 s") && took < 1.5,
              "stopped in the wait: rc %d, %.2f s after the server went (the wait is 2 s)", rc, took);
        t.killed_at = 0;
    }
    nmzc_finish(t.ctx, 0);
    tc_free(&t);
    server_stop(&s);
}

static char *repeat_char(char c, int n);

static void test_server_users(void) {
    server s;
    tc r, a;
    char dir[1100], pw[1200], conf[2400];
    const char *extra[] = {"--set", "auth.mode=users", "--set", "auth.password_iterations=4096", NULL};
    const char *create[] = {"--set", "auth.mode=users", "--set", "auth.password_iterations=4096", "--create-admin",
                            "root", NULL};
    memset(&s, 0, sizeof s);
    snprintf(dir, sizeof dir, "%s/users", g_dir);
    mkdir(dir, 0700);
    path_in(pw, sizeof pw, dir, "pw");
    write_file(pw, "root password 1234\n");
    {
        char tok[1200];
        path_in(tok, sizeof tok, dir, "tokens.conf");
        write_file(tok, "");
    }
    CHECK(NULL, server_start(&s, "users", create, pw) == 0, "create-admin root");
    if (server_start(&s, "users", extra, NULL)) {
        CHECK(NULL, 0, "the users-mode server did not start (see %s/server.out)", s.dir);
        server_stop(&s);
        return;
    }
    tc_init(&r, "users root", dir, 0);
    tc_init(&a, "users alice", dir, 0);
    snprintf(conf, sizeof conf,
             "[root]\nhost = 127.0.0.1:%d\nuser = root\npassword_env = CT_ROOT_PW\n"
             "[alice]\nhost = 127.0.0.1:%d\nuser = alice\npassword_env = CT_ALICE_PW\n"
             "[carol]\nhost = 127.0.0.1:%d\nuser = carol\npassword_env = CT_CAROL_PW\n",
             s.port, s.port, s.port);
    write_file(r.conf, conf);
    chmod(r.conf, 0600);
    tc_env(&r, "CT_ROOT_PW", "root password 1234");
    tc_env(&a, "CT_ALICE_PW", "alice password 1");
    {
        char *argv[] = {"client_test", "--profile", "root", NULL};
        int shell = 0;
        CHECK(&r, nmzc_start(r.ctx, 3, argv, &shell) == 0, "root's session");
    }
    CHECK(&r, run(&r, "show server") == 0 && has(&r.out, "You: root (password)"), "signed in with a password");
    r.secret = "alice password 1"; /* --password-stdin: through read_secret */
    CHECK(&r, run(&r, "user create alice --password-stdin") == 0 && has(&r.out, "Created user alice"), "user create");
    CHECK(&r, run(&r, "user list") == 0 && has(&r.out, "alice"), "user list");
    { /* a password of 2,000 bytes, whole (round 5a): made through read_password, signed in with from password_env; its
       * first 511 bytes (all a password was before) do not sign in */
        tc c, d;
        char *long_pw = malloc(2001), *cut = malloc(512);
        if (!long_pw || !cut) abort();
        memset(long_pw, 'q', 2000);
        long_pw[1000] = 'Q';
        long_pw[2000] = '\0';
        memcpy(cut, long_pw, 511);
        cut[511] = '\0';
        g_read_password = 1;
        tc_init(&c, "users carol made", dir, 0);
        g_read_password = 0;
        tc_env(&c, "CT_ROOT_PW", "root password 1234");
        {
            char *argv[] = {"client_test", "--profile", "root", NULL};
            int shell = 0;
            CHECK(&c, nmzc_start(c.ctx, 3, argv, &shell) == 0, "root's session, reading passwords whole");
        }
        c.secret = long_pw;
        CHECK(&c, run(&c, "user create carol --password-stdin") == 0 && has(&c.out, "Created user carol"),
              "user create with a 2,000-byte password");
        tc_init(&d, "users carol", dir, 0);
        tc_env(&d, "CT_CAROL_PW", long_pw);
        {
            char *argv[] = {"client_test", "--profile", "carol", NULL};
            int shell = 0;
            CHECK(&d, nmzc_start(d.ctx, 3, argv, &shell) == 0, "carol's session");
        }
        CHECK(&d, run(&d, "show server") == 0 && has(&d.out, "You: carol"), "signed in with the 2,000-byte password");
        tc_free(&d);
        tc_init(&d, "users carol cut", dir, 0);
        tc_env(&d, "CT_CAROL_PW", cut);
        {
            char *argv[] = {"client_test", "--profile", "carol", NULL};
            int shell = 0;
            CHECK(&d, nmzc_start(d.ctx, 3, argv, &shell) == 0, "carol's session, cut");
        }
        CHECK(&d, run(&d, "show server") != 0, "its first 511 bytes do not sign in");
        tc_free(&d);
        CHECK(&c, run(&c, "user delete carol") == 0, "user delete carol");
        tc_free(&c);
        free(long_pw);
        free(cut);
    }
    { /* (round 5d) a user name of 100 characters: a server with no-fixed-limits signs it in (it was cut at 64 bytes in
       * the protocol client, and refused by the commands); an older one refuses it before the password is sent, as
       * it would. And the program's name and version of 300 and 200 characters in the handshake (cut at 64 and 32
       * before): every server takes them (an older one cuts them in its log) */
        tc c, d;
        char *u100 = repeat_char('u', 100), *conf2 = malloc(strlen(conf) + 400);
        char *pn = repeat_char('P', 300), *pv = repeat_char('9', 200);
        int nfl = nmzc_has(r.ctx, "no-fixed-limits");
        if (!u100 || !conf2 || !pn || !pv) abort();
        sprintf(conf2, "%s[long]\nhost = 127.0.0.1:%d\nuser = %s\npassword_env = CT_LONG_PW\n", conf, s.port, u100);
        write_file(r.conf, conf2);
        r.secret = "long password 1";
        if (nfl == 1)
            CHECK(&r, run(&r, "user create %s --password-stdin", u100) == 0 && has(&r.out, u100),
                  "user create of a 100-character name (%s)", buf_s(&r.err));
        else
            CHECK(&r, run(&r, "user create %s --password-stdin", u100) != 0 &&
                          has(&r.err, "' has 100 characters, more than the server at 127.0.0.1:") &&
                          has(&r.err, "the server does not have the capability no-fixed-limits"),
                  "an older server: user create of a 100-character name refused before it is sent (%s)", buf_s(&r.err));
        g_program = pn;
        g_program_version = pv;
        tc_init(&d, "users long", dir, 0);
        g_program = g_program_version = NULL;
        tc_env(&d, "CT_LONG_PW", "long password 1");
        {
            char *argv[] = {"client_test", "--profile", "long", NULL};
            int shell = 0;
            CHECK(&d, nmzc_start(d.ctx, 3, argv, &shell) == 0, "the long user's session");
        }
        if (nfl == 1) {
            CHECK(&d, run(&d, "show server") == 0 && has(&d.out, u100), "signed in as the 100-character user (%s)",
                  buf_s(&d.err));
        } else {
            CHECK(&d, run(&d, "show server") != 0 && has(&d.err, "the user name '") &&
                          has(&d.err, "' has 100 characters, more than the server at 127.0.0.1:") &&
                          has(&d.err, "takes (a name of at most 64 characters): the server does not have the capability "
                                      "no-fixed-limits") && !has(&d.err, "unauthorized"),
                  "an older server: the login refused before the password is sent (%s)", buf_s(&d.err));
        }
        tc_free(&d);
        g_program = pn;
        g_program_version = pv;
        tc_init(&c, "users program names", dir, 0);
        g_program = g_program_version = NULL;
        tc_env(&c, "CT_ROOT_PW", "root password 1234");
        {
            char *argv[] = {"client_test", "--profile", "root", NULL};
            int shell = 0;
            CHECK(&c, nmzc_start(c.ctx, 3, argv, &shell) == 0 && run(&c, "show server") == 0 && has(&c.out, "You: root"),
                  "a program of a 300-character name and a 200-character version signs in (%s)", buf_s(&c.err));
        }
        tc_free(&c);
        if (nfl == 1) CHECK(&r, run(&r, "user delete %s", u100) == 0, "user delete of the long one");
        write_file(r.conf, conf);
        free(u100);
        free(conf2);
        free(pn);
        free(pv);
    }
    { /* more users than a page of users.list (1000): user list has them all (round 4a, item 2) */
        int i, made = 0, lines = 0;
        const char *at;
        for (i = 0; i < 1001; i++) made += run(&r, "user create many%04d --no-password", i) == 0;
        CHECK(&r, made == 1001, "1001 users made (%d)", made);
        CHECK(&r, run(&r, "user list") == 0, "user list of them all");
        for (at = buf_s(&r.out); (at = strstr(at, "\n  many")) != NULL; at++) lines++; /* (a line each) */
        CHECK(&r, lines == 1001 && has(&r.out, "many1000"), "every user listed: %d of 1001", lines);
        { /* (round 5d) client.conf's page_size: pages of 7 (the page was 1000, fixed), every user still listed; pages of
           * 5000: an older server's page is at most 1000, so the client asks it for 1000 (every user listed); a 2.3
           * one of before round 5e refuses a limit past its max_page (its refusal, as it wrote it), and one of round 5e
           * on (it announces limits.max_page) gives a page of max_page with "next": every user listed */
            int nfl = nmzc_has(r.ctx, "no-fixed-limits"), k;
            for (k = 0; k < 2; k++) {
                tc c;
                int page = k ? 5000 : 7;
                char *conf2 = malloc(strlen(conf) + 200);
                if (!conf2) abort();
                sprintf(conf2, "%s[rootp]\nhost = 127.0.0.1:%d\nuser = root\npassword_env = CT_ROOT_PW\npage_size = %d\n",
                        conf, s.port, page);
                write_file(r.conf, conf2);
                tc_init(&c, k ? "users, pages of 5000" : "users, pages of 7", dir, 0);
                tc_env(&c, "CT_ROOT_PW", "root password 1234");
                {
                    char *argv[] = {"client_test", "--profile", "rootp", NULL};
                    int shell = 0;
                    CHECK(&c, nmzc_start(c.ctx, 3, argv, &shell) == 0, "a session with page_size %d", page);
                }
                if (k && nfl == 1 && !(run(&c, "show server") == 0 && strstr(tres(c.ctx), "\"max_page\": "))) {
                    /* (a 2.3 server before round 5e: a "limit" past its max_page refused) */
                    CHECK(&c, run(&c, "user list") != 0 && has(&c.err, "limit is 1 to 1000"),
                          "page_size 5000 to a server whose page is 1000: its refusal (%s)", buf_s(&c.err));
                } else { /* (round 5e: a server that announces max_page gives a page of it, with "next") */
                    CHECK(&c, run(&c, "user list") == 0, "user list in pages of %d (%s)", page, buf_s(&c.err));
                    for (lines = 0, at = buf_s(&c.out); (at = strstr(at, "\n  many")) != NULL; at++) lines++;
                    CHECK(&c, lines == 1001, "every user listed in pages of %d: %d of 1001", page, lines);
                }
                tc_free(&c);
                write_file(r.conf, conf);
                free(conf2);
            }
        }
        for (i = 0, made = 0; i < 1001; i++) made += run(&r, "user delete many%04d", i) == 0;
        CHECK(&r, made == 1001, "and deleted (%d)", made);
    }
    { /* more batches than a page of batches.list (1000), and a --limit over 1000: batch list and show progress-status
       * read the pages until it (round 4c, item 21) */
        int i, made = 0, lines = 0;
        const char *at;
        for (i = 0; i < 1005; i++) made += run(&r, "batch create") == 0;
        CHECK(&r, made == 1005, "1005 batches made (%d)", made);
        CHECK(&r, run(&r, "batch list --limit 2000") == 0, "batch list --limit 2000");
        for (at = buf_s(&r.out); (at = strstr(at, " finished, ")) != NULL; at++) lines++; /* (a line each) */
        CHECK(&r, lines == 1005 && !has(&r.out, "... more"), "every batch listed: %d of 1005", lines);
        CHECK(&r, run(&r, "batch list --limit 1003") == 0, "batch list --limit 1003");
        for (at = buf_s(&r.out), lines = 0; (at = strstr(at, " finished, ")) != NULL; at++) lines++;
        CHECK(&r, lines == 1003 && has(&r.out, "  ... more: --limit N shows more\n"), "1003 of them, and more: %d", lines);
        CHECK(&r, run(&r, "batch list") == 0, "batch list");
        for (at = buf_s(&r.out), lines = 0; (at = strstr(at, " finished, ")) != NULL; at++) lines++;
        CHECK(&r, lines == 50 && has(&r.out, "(50, newest first)") && has(&r.out, "... more"), "the newest 50 (the server counts no total): %d", lines);
        CHECK(&r, run(&r, "show progress-status --limit 2000") == 0, "show progress-status --limit 2000");
        for (at = buf_s(&r.out), lines = 0; (at = strstr(at, "\n  batch ")) != NULL; at++) lines++;
        CHECK(&r, lines == 1005, "every batch's progress: %d of 1005", lines);
    }
    {
        char *argv[] = {"client_test", "--profile", "alice", NULL};
        int shell = 0;
        CHECK(&a, nmzc_start(a.ctx, 3, argv, &shell) == 0, "alice's session");
    }
    CHECK(&a, run(&a, "show server") == 0 && has(&a.out, "You: alice"), "alice signed in");
    CHECK(&a, run(&a, "project create shared") == 0 && has(&a.out, "Created project shared"), "project create");
    CHECK(&a, run(&a, "project use shared") == 0 && has(&a.out, "Using project shared"), "project use (client.state)");
    if (nmzc_has(a.ctx, "project-info") == 1) { /* (round 6a) a description, the stored size by kind, when last used */
        CHECK(&a, run(&a, "project set shared --description \"the tests' project\"") == 0, "project set --description (%s)",
              buf_s(&a.err));
        CHECK(&a, run(&a, "project show shared") == 0 && has(&a.out, "the tests' project") && has(&a.out, "last used") &&
                      has(&a.out, "stored: models "),
              "project info (%s)", buf_s(&a.out));
    } else
        CHECK(&a, run(&a, "project set shared --description x") == 1 && has(&a.err, "no capability project-info"),
              "project set on an older server: refused, named (%s)", buf_s(&a.err));
    {
        char state[1200];
        struct stat sb;
        path_in(state, sizeof state, dir, "client.state");
        CHECK(&a, stat(state, &sb) == 0 && (sb.st_mode & 077) == 0, "client.state beside the test's client.conf, private");
    }
    CHECK(&a, run(&a, "models list") == 0 && has(&a.out, "Models in shared"), "models in the project");
    { /* --json: every field that show server, project show and user show print (round 4a, item 1) */
        tc j;
        char *argv[] = {"client_test", "--json", "--profile", "root", NULL};
        int shell = 0;
        tc_init(&j, "users json", dir, 0);
        tc_env(&j, "CT_ROOT_PW", "root password 1234");
        CHECK(&j, nmzc_start(j.ctx, 4, argv, &shell) == 0, "root's --json session");
        CHECK(&j, run(&j, "show server") == 0 && strstr(tres(j.ctx), "\"protocol\": ") &&
                      strstr(tres(j.ctx), "\"library_build\": ") && strstr(tres(j.ctx), "\"auth\": \"password\"") &&
                      strstr(tres(j.ctx), "\"limits\": {") && strstr(tres(j.ctx), "\"model_cache\": {") &&
                      strstr(tres(j.ctx), "\"authentication\": {") && strstr(tres(j.ctx), "\"settings\": {") &&
                      strstr(tres(j.ctx), "\"capabilities\": ["),
              "show server --json has what its text has: %s", tres(j.ctx));
        CHECK(&j, run(&j, "user show alice") == 0 && strstr(tres(j.ctx), "\"user\": {\"name\": \"alice\"") &&
                      strstr(tres(j.ctx), "\"tokens\": ") && strstr(tres(j.ctx), "\"projects\": ["),
              "user show --json: %s", tres(j.ctx));
        CHECK(&j, run(&j, "project show shared") == 0 && strstr(tres(j.ctx), "\"project\": {\"name\": \"shared\""),
              "project show --json: %s", tres(j.ctx));
        nmzc_finish(j.ctx, 0);
        tc_free(&j);
    }
    CHECK(&a, run(&a, "project use -") == 0, "back to the default project");
    CHECK(&a, run(&a, "grant root reader --project shared") == 0 && has(&a.out, "root is reader of project shared"), "grant");
    CHECK(&a, run(&a, "revoke root --project shared") == 0, "revoke");
    nmzc_finish(a.ctx, 0);
    { /* alice's password as a program's dialog gives it; a profile's password key, where the program takes one */
        tc b;
        char conf2[2400];
        tc_init(&b, "users given", dir, 0);
        snprintf(b.conf, sizeof b.conf, "%.1000s/given.conf", dir);
        snprintf(conf2, sizeof conf2, "[alice]\nhost = 127.0.0.1:%d\nuser = alice\npassword_env = CT_NONE\n", s.port);
        write_file(b.conf, conf2);
        chmod(b.conf, 0600);
        tc_env(&b, "CT_NONE", "a wrong password");
        nmzc_set_password(b.ctx, "alice password 1");
        {
            char *argv[] = {"client_test", "--profile", "alice", NULL};
            int shell = 0;
            CHECK(&b, nmzc_start(b.ctx, 3, argv, &shell) == 0, "a session with the given password");
        }
        CHECK(&b, run(&b, "show server") == 0 && has(&b.out, "You: alice"), "signed in with the given password");
        tc_free(&b);
        snprintf(conf2, sizeof conf2, "[alice]\nhost = 127.0.0.1:%d\nuser = alice\npassword = alice password 1\n", s.port);
        tc_init(&b, "users key", dir, 0); /* a saved password works in every program (round 4b, item 2) */
        snprintf(b.conf, sizeof b.conf, "%.1000s/given.conf", dir);
        write_file(b.conf, conf2);
        chmod(b.conf, 0600);
        {
            char *argv[] = {"client_test", "--profile", "alice", NULL};
            int shell = 0;
            CHECK(&b, nmzc_start(b.ctx, 3, argv, &shell) == 0, "a session with the password key");
        }
        CHECK(&b, run(&b, "show server") == 0 && has(&b.out, "You: alice"), "signed in with the password key");
        tc_free(&b);
        { /* --user and --token on the command line before it: the saved password is alice's, not another user's */
            char *uv[] = {"client_test", "--profile", "alice", "--user", "root", NULL};
            char *tv[] = {"client_test", "--profile", "alice", "--token", "not-a-token-of-this-server-0123456789", NULL};
            int shell = 0, rc;
            tc_init(&b, "users key --user", dir, 0);
            snprintf(b.conf, sizeof b.conf, "%.1000s/given.conf", dir);
            rc = nmzc_start(b.ctx, 5, uv, &shell);
            if (rc == 0) rc = run(&b, "show server");
            CHECK(&b, rc != 0 && has(&b.err, "no password for root") && !has(&b.out, "You: "),
                  "--user root: not alice's saved password");
            tc_free(&b);
            tc_init(&b, "users key --token", dir, 0);
            snprintf(b.conf, sizeof b.conf, "%.1000s/given.conf", dir);
            rc = nmzc_start(b.ctx, 5, tv, &shell);
            if (rc == 0) rc = run(&b, "show server");
            CHECK(&b, rc != 0 && !has(&b.out, "You: alice"), "--token: the token, not the saved password");
            tc_free(&b);
        }
    }
    { /* settings set --system asks for the system level, which the server keeps to its configuration file; it changes
       * not the default project in its place (round 4c, item 10) */
        CHECK(&r, run(&r, "settings show --project default") == 0 && !has(&r.out, "(set here)"), "nothing set in default");
        CHECK(&r, run(&r, "settings set max_epochs 5 --system") != 0 &&
                      has(&r.err, "the system's settings are the configuration file's") && !has(&r.out, "Set max_epochs"),
              "settings set --system: the server's refusal as it wrote it");
        CHECK(&r, run(&r, "settings show --project default") == 0 && !has(&r.out, "(set here)"),
              "and the default project is as it was");
    }
    CHECK(&r, run(&r, "user delete alice") == 0 && has(&r.out, "Deleted user alice"), "user delete");
    nmzc_finish(r.ctx, 0);
    tc_free(&a);
    tc_free(&r);
    server_stop(&s);
}

/* client.conf's reply_timeout_ms: how long an answer is waited for (round 4a, item 4). A server that never answers:
 * a socket that listens and says nothing */
static void test_reply_timeout(void) {
    tc u;
    char dir[1100], conf[1400];
    struct sockaddr_in a;
    socklen_t al = sizeof a;
    int s = socket(AF_INET, SOCK_STREAM, 0), rc;
    double t0, took;
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (s < 0 || bind(s, (struct sockaddr *)&a, sizeof a) || listen(s, 4) || getsockname(s, (struct sockaddr *)&a, &al)) {
        CHECK(NULL, 0, "a silent socket");
        if (s >= 0) close(s);
        return;
    }
    snprintf(dir, sizeof dir, "%s/silent", g_dir);
    mkdir(dir, 0700);
    tc_init(&u, "reply timeout", dir, 0);
    snprintf(conf, sizeof conf, "reply_timeout_ms = 300\n[q]\nhost = 127.0.0.1:%d\ntoken = silent-test-token\n", ntohs(a.sin_port));
    write_file(u.conf, conf);
    chmod(u.conf, 0600);
    {
        char *argv[] = {"client_test", "--profile", "q", NULL};
        int shell = 0;
        CHECK(&u, nmzc_start(u.ctx, 3, argv, &shell) == 0, "a session on the silent server");
    }
    t0 = now_s();
    rc = run(&u, "show server");
    took = now_s() - t0;
    CHECK(&u, rc != 0 && took < 3, "no answer: given up after reply_timeout_ms (rc %d, %.2f s)", rc, took);
    nmzc_finish(u.ctx, 0);
    tc_free(&u);
    tc_init(&u, "reply timeout bad", dir, 0);
    snprintf(conf, sizeof conf, "reply_timeout_ms = soon\n[q]\nhost = 127.0.0.1:%d\ntoken = silent-test-token\n", ntohs(a.sin_port));
    write_file(u.conf, conf);
    {
        char *argv[] = {"client_test", "--profile", "q", NULL};
        int shell = 0;
        CHECK(&u, nmzc_start(u.ctx, 3, argv, &shell) != 0 && has(&u.err, "reply_timeout_ms is a whole number"),
              "a bad reply_timeout_ms, refused");
    }
    tc_free(&u);
    close(s);
}

/* the connect callback is asked before a connection, to the profile's server or to --host's, and may refuse it
 * (round 4b, item 5) */
static void test_connect_refused(void) {
    tc u;
    char dir[1100];
    int rc;
    snprintf(dir, sizeof dir, "%s/refuse", g_dir);
    mkdir(dir, 0700);
    tc_init(&u, "connect refused", dir, 0);
    write_file(u.conf, "default = far\n[far]\nhost = far.invalid:6769\ntoken = refused-test-token\n");
    chmod(u.conf, 0600);
    u.refuse_connect = 1;
    {
        char *argv[] = {"client_test", NULL};
        int shell = 0;
        CHECK(&u, nmzc_start(u.ctx, 1, argv, &shell) == 0, "a session on the profile");
    }
    rc = run(&u, "models list");
    CHECK(&u, rc != 0 && u.connects == 1 && !strcmp(u.connect_host, "far.invalid") && u.connect_port == 6769 &&
                  has(&u.err, "the connection is refused by client_test"),
          "the profile's server, asked and refused (%d: %s:%d)", u.connects, u.connect_host, u.connect_port);
    rc = run(&u, "jobs list");
    CHECK(&u, rc != 0 && u.connects == 1, "said once in the session (%d)", u.connects);
    nmzc_finish(u.ctx, 0);
    tc_free(&u);
    tc_init(&u, "connect refused --host", dir, 0);
    u.refuse_connect = 1;
    {
        char *argv[] = {"client_test", "--host", "127.0.0.1:1", "--token", "refused-test-token", "models", "list", NULL};
        int shell = 0;
        rc = nmzc_start(u.ctx, 7, argv, &shell);
    }
    CHECK(&u, rc != 0 && u.connects == 1 && !strcmp(u.connect_host, "127.0.0.1") && u.connect_port == 1 &&
                  has(&u.err, "the connection is refused by client_test"),
          "--host's server, asked and refused (%d: %s:%d)", u.connects, u.connect_host, u.connect_port);
    nmzc_finish(u.ctx, rc);
    tc_free(&u);
}

/* a failure before any command ran (the command line, client.conf, the session), a line that cannot be split, a preset
 * that is not there, a server that cannot be reached: each in nmzc_failure_get as a command's is, its first message as
 * written after "error: " (round 5c, D5: these said it on standard error only, and nmzc_failure_get had nothing) */
static int start_with(tc *u, const char *const *args) {
    char *argv[16];
    int argc = 0, shell = 0;
    argv[argc++] = "client_test";
    while (*args && argc < 15) argv[argc++] = (char *)*args++;
    argv[argc] = NULL;
    return nmzc_start(u->ctx, argc, argv, &shell);
}

static void early_check(tc *u, int rc, int want_rc, const char *want, int line) {
    nmzc_failure f;
    char said[600];
    tfail(u->ctx, &f);
    snprintf(said, sizeof said, "error: %s", f.message);
    /* (the message as standard error said it; --json says it in the run's object instead) */
    check_at(u, rc == want_rc && f.failed && !f.reached && f.message[0] && (!want || strstr(f.message, want)) &&
                    (has(&u->err, said) || !u->err.n),
             line, "rc %d (want %d), failed %d, message '%s' (want '%s')", rc, want_rc, f.failed, f.message, want ? want : "");
}
#define EARLY(u, rc, want_rc, want) early_check((u), (rc), (want_rc), (want), __LINE__)

static void test_early_failures(void) {
    tc u;
    char dir[1100];
    nmzc_failure f;
    char **args = NULL;
    int count = 0, rc;
    snprintf(dir, sizeof dir, "%s/early", g_dir);
    mkdir(dir, 0700);
    {
        static const char *const a[] = {"-m", NULL};
        tc_init(&u, "early: an option without its value", dir, 0);
        EARLY(&u, start_with(&u, a), 2, "-m needs a file name");
        tc_free(&u);
    }
    {
        static const char *const a[] = {"--json", "-m", NULL};
        tc_init(&u, "early: --json", dir, 0);
        EARLY(&u, start_with(&u, a), 2, "-m needs a file name"); /* (in the run's object, not on standard error) */
        tc_free(&u);
    }
    {
        static const char *const a[] = {"version", NULL};
        tc_init(&u, "early: client.conf", dir, 0);
        write_file(u.conf, "compress = maybe\n");
        EARLY(&u, start_with(&u, a), 2, "client.conf: compress is yes or no, not 'maybe'");
        tc_free(&u);
    }
    {
        static const char *const a[] = {"--profile", "nosuch", "version", NULL};
        tc_init(&u, "early: no such profile", dir, 0);
        write_file(u.conf, "[a]\nmode = local\n");
        EARLY(&u, start_with(&u, a), 2, "nosuch");
        tc_free(&u);
    }
    {
        static const char *const a[] = {"--device", "abacus", "version", NULL};
        tc_init(&u, "early: --device", dir, 0);
        write_file(u.conf, "");
        EARLY(&u, start_with(&u, a), 2, "abacus");
        tc_free(&u);
    }
    {
        static const char *const a[] = {NULL};
        tc_init(&u, "early: the session twice, a line, a preset", dir, 0);
        CHECK(&u, start_with(&u, a) == 0, "a session");
        tfail(u.ctx, &f);
        CHECK(&u, !f.failed, "no failure after a start that worked");
        EARLY(&u, start_with(&u, a), 2, "the session has started already");
        buf_clear(&u.err);
        EARLY(&u, run(&u, "predict \"1 1"), 1, NULL);
        CHECK(&u, run(&u, "version") == 0 && (tfail(u.ctx, &f), !f.failed), "a command that works clears it");
        EARLY(&u, nmzc_preset_args(u.ctx, "no-such-preset", &args, &count, NULL) == -1 ? 1 : 0, 1,
              "no preset named 'no-such-preset'");
        nmzc_preset_args_free(args, count);
        EARLY(&u, nmzc_preset_args(u.ctx, "not a name", &args, &count, NULL) == -1 ? 1 : 0, 1, "is not a preset name");
        nmzc_preset_args_free(args, count);
        nmzc_finish(u.ctx, 0);
        tc_free(&u);
    }
    {
        static const char *const a[] = {"--host", "127.0.0.1:1", "--token", "early-test-token", NULL};
        tc_init(&u, "early: a server that cannot be reached", dir, 0);
        CHECK(&u, start_with(&u, a) == 0, "a session on 127.0.0.1:1");
        rc = nmzc_has(u.ctx, "events");
        tfail(u.ctx, &f);
        CHECK(&u, rc == -1 && f.failed && !f.reached && strstr(f.message, "127.0.0.1:1"), "nmzc_has: -1, and why: '%s'",
              f.message);
        nmzc_finish(u.ctx, 0);
        tc_free(&u);
    }
}

/* a download's writes: whether its head was there at the first */
typedef struct dl_seen {
    struct nmzp_val **head;
    int writes, head_at_first;
} dl_seen;
static int on_download(void *user, const void *p, size_t n) {
    dl_seen *s = user;
    (void)p, (void)n;
    if (!s->writes++) s->head_at_first = *s->head != NULL;
    return 0;
}

/* the configuration and the server for a program that shows them itself (NeuroMZ Lab): a profile read as a command
 * reads it, client.conf's lines, a request on the session's connection, a model's plan, the queue's order, and a
 * context that keeps no steps (round 4b, item 1) */
static void test_for_programs(void) {
    server s;
    tc t;
    nmzc_profile p;
    nmzc_conf_line l;
    nmzc_link link;
    char dir[1100], tok_path[1200], conf[2400], *message = NULL, *batch = NULL;
    const char *tok = "client-test-program-token-0123456789";
    struct nmzp_val *answer = NULL, *jobs = NULL;
    int64_t line = -1;
    int kinds[8], k = 0, rc;
    memset(&s, 0, sizeof s);
    snprintf(dir, sizeof dir, "%s/programs", g_dir);
    mkdir(dir, 0700);
    /* the lines, as the commands read them */
    memset(&l, 0, sizeof l);
    l.text = "\xEF\xBB\xBF# a comment\ndefault = a\n[a]\nhost = h # its host\n[b\n";
    while (k < 8 && (kinds[k] = nmzc_conf_line_next(&l)) != NMZC_CONF_END && kinds[k] != NMZC_CONF_BROKEN) {
        if (kinds[k] == NMZC_CONF_KEY && !strcmp(l.key, "host"))
            CHECK(NULL, !strcmp(l.value, "h") && !strcmp(l.profile, "a") && !strncmp(l.text + l.value_at, "h", 1),
                  "a key's value, its section and its place");
        k++;
    }
    CHECK(NULL, k == 4 && kinds[0] == NMZC_CONF_OTHER && kinds[1] == NMZC_CONF_KEY && kinds[2] == NMZC_CONF_SECTION &&
                    kinds[4] == NMZC_CONF_BROKEN && l.number == 5 && !strcmp(l.problem, "a bad [profile] line"),
          "the kinds of lines (%d, line %lld)", k, (long long)l.number);
    nmzc_conf_line_free(&l); /* (it stopped at the broken line: since round 5d every line is in the reader's memory) */
    path_in(tok_path, sizeof tok_path, dir, "tokens.conf");
    snprintf(conf, sizeof conf, "admin admin %s\n", tok);
    write_file(tok_path, conf);
    if (server_start(&s, "programs", NULL, NULL)) {
        CHECK(NULL, 0, "the test server did not start (see %s/server.out)", s.dir);
        server_stop(&s);
        return;
    }
    tc_init(&t, "for programs", dir, 1);
    /* a profile, with a saved password, and one with a mistake */
    snprintf(conf, sizeof conf,
             "default = srv\ncpu_kernels = reference\n[srv]\nhost = 127.0.0.1:%d\ntoken = %s\nsave = server\n"
             "[pw]\nhost = 127.0.0.1:%d\nuser = alice\npassword = saved one\n[bad]\nhost = h\nport = 70000\n",
             s.port, tok, s.port);
    write_file(t.conf, conf);
    chmod(t.conf, 0600);
    rc = nmzc_profile_read(t.ctx, NULL, &p, &message, &line);
    CHECK(&t, rc == 0 && !message && !strcmp(p.name, "srv") && !p.local && p.port == s.port &&
                  !strcmp(p.cpu_kernels, "reference") && !strcmp(p.save, "server"),
          "the default profile (%d: %s)", rc, message ? message : "");
    nmzc_profile_free(&p);
    rc = nmzc_profile_read(t.ctx, "pw", &p, &message, &line);
    CHECK(&t, rc == 0 && !strcmp(p.user, "alice") && !strcmp(p.password, "saved one"), "a saved password (%d)", rc);
    nmzc_profile_free(&p);
    rc = nmzc_profile_read(t.ctx, "bad", &p, &message, &line);
    CHECK(&t, rc == -1 && line == 13 && message && strstr(message, ":13: port is 1..65535"),
          "a mistake, and its line (%lld: %s)", (long long)line, message ? message : "");
    free(message);
    nmzc_profile_free(&p);
    rc = nmzc_profile_read(t.ctx, "local", &p, &message, &line);
    CHECK(&t, rc == 0 && p.local && !strcmp(p.name, "local"), "this computer (%d, %s)", rc, p.name);
    nmzc_profile_free(&p);
    {
        char *argv[] = {"client_test", NULL};
        int shell = 0;
        CHECK(&t, nmzc_start(t.ctx, 1, argv, &shell) == 0 && shell == 1, "a session on the server");
    }
    tlink(t.ctx, &link);
    CHECK(&t, !link.connected && !link.greeted, "not connected before a request");
    {
        nmzp_buf b;
        nmzp_mw w;
        nmzp_buf_init(&b);
        nmzp_mw_init(&w, &b);
        nmzp_mw_map(&w);
        nmzp_mw_kstr(&w, "op", "server.info");
        nmzp_mw_end_map(&w);
        rc = nmzc_ask(t.ctx, b.data, b.len, &answer);
        CHECK(&t, rc == 0 && answer && nmzp_get_str(answer, "version"), "asked directly (%d)", rc);
        nmzp_val_free(answer);
        nmzp_buf_free(&b);
        nmzp_buf_init(&b);
        nmzp_mw_init(&w, &b);
        nmzp_mw_map(&w);
        nmzp_mw_kstr(&w, "op", "models.describe");
        nmzp_mw_kstr(&w, "name", "none-such");
        nmzp_mw_end_map(&w);
        rc = nmzc_ask(t.ctx, b.data, b.len, &answer);
        {
            nmzc_failure f;
            tfail(t.ctx, &f);
            CHECK(&t, rc == 1 && !answer && f.reached && f.code == NMZP_E_NOT_FOUND && f.server_message[0],
                  "a refusal, in the server's words (%d: %s)", rc, f.server_message);
        }
        nmzp_buf_free(&b);
    }
    tlink(t.ctx, &link);
    CHECK(&t, link.connected && link.greeted && link.server[0] && !link.needs_password, "connected");
    CHECK(&t, nmzc_has(t.ctx, "job-queue") == 1 && nmzc_has(t.ctx, "no-such-capability") == 0, "its capabilities");
    /* a plan: none, then a job of no plan */
    rc = nmzc_plan(t.ctx, NULL, "ct-plan", NULL, &batch, &jobs);
    CHECK(&t, rc == 0 && jobs && jobs->n == 0 && batch && !batch[0], "no plan (%d)", rc);
    nmzp_val_free(jobs);
    free(batch);
    /* a plan in a project given for it, with the session's own project unset: that is put back as it was (2.0.0: it
     * was the "" text, then freed) */
    rc = nmzc_plan(t.ctx, "ct-plan-project", "ct-plan", NULL, &batch, &jobs);
    CHECK(&t, jobs || rc != 0, "a plan in a given project (%d)", rc);
    nmzp_val_free(jobs);
    free(batch);
    jobs = NULL;
    CHECK(&t, run(&t, "models") == 0, "the session's project afterwards");
    CHECK(&t, run(&t, "new 2 4 1 --name ct-plan --seed 1") == 0, "a model");
    {
        char data[1200];
        path_in(data, sizeof data, dir, "xor.csv");
        write_file(data, "a,b,y\n0,0,0\n0,1,1\n1,0,1\n1,1,0\n");
        CHECK(&t, run(&t, "train %s --epochs 2000 --batch 1 --detach", data) == 0, "a job");
    }
    rc = nmzc_plan(t.ctx, NULL, "ct-plan", NULL, &batch, &jobs);
    CHECK(&t, rc == 0 && jobs && (jobs->n == 1 || jobs->n == 0) && batch && !batch[0], "the model's job, in no plan (%d, %zu)", rc,
          jobs ? jobs->n : 0);
    free(batch);
    if (jobs && jobs->n) {
        const struct nmzp_val *q[2];
        q[0] = jobs->items[0];
        q[1] = jobs->items[0];
        nmzc_queue_order(q, 2);
        CHECK(&t, q[0] == jobs->items[0], "the queue's order");
    }
    nmzp_val_free(jobs);
    { /* a download's first map is there for the first write (Lab reads the size from it there) */
        nmzp_buf b;
        nmzp_mw w;
        struct nmzp_val *head = NULL;
        dl_seen seen = {&head, 0, 0};
        nmzp_buf_init(&b);
        nmzp_mw_init(&w, &b);
        nmzp_mw_map(&w);
        nmzp_mw_kstr(&w, "op", "models.download");
        nmzp_mw_kstr(&w, "name", "ct-plan");
        nmzp_mw_kbool(&w, "parameters", 0);
        nmzp_mw_end_map(&w);
        rc = nmzc_ask_download(t.ctx, b.data, b.len, &head, on_download, &seen);
        CHECK(&t, rc == 0 && head && seen.writes > 0 && seen.head_at_first, "a download's head, before its bytes (%d, %d)",
              rc, seen.writes);
        nmzp_val_free(head);
        nmzp_buf_free(&b);
    }
    /* a connection made anew greets anew: the link says what this one did */
    nmzc_disconnect(t.ctx);
    tlink(t.ctx, &link);
    CHECK(&t, !link.connected, "disconnected");
    CHECK(&t, nmzc_has(t.ctx, "job-queue") == 1, "connected again");
    tlink(t.ctx, &link);
    CHECK(&t, link.connected && link.greeted && link.auth[0], "greeted again (%s)", link.auth);
    nmzc_finish(t.ctx, 0);
    tc_free(&t);
    server_stop(&s);
}

/* the presets and the devices, as the `preset` command and `show device --full` keep and tell them; each context
 * with its own CPU kernels (round 4b, items 1 and 6); a program's own reply timeout */
static void test_presets_devices(void) {
    tc t, u;
    char dir[1100], **args = NULL, *summary = NULL;
    const char *const mine[] = {"2", "8:relu", "1", "--loss", "bce"};
    nmzc_preset *all = NULL;
    nmzc_devices d;
    size_t count = 0, shipped = 0, i;
    int n = 0, rc, written = 0, found = 0;
    snprintf(dir, sizeof dir, "%s/presets", g_dir);
    mkdir(dir, 0700);
    tc_init(&t, "presets", dir, 0);
    write_file(t.conf, "default = here\ncpu_kernels = reference\n[here]\nmode = local\n");
    chmod(t.conf, 0600);
    while (nmzc_shipped_preset(shipped)) shipped++;
    CHECK(&t, shipped > 0, "the shipped ones (%zu)", shipped);
    rc = nmzc_preset_list(t.ctx, &all, &count);
    for (i = 0; i < count; i++) found += !strcmp(all[i].name, nmzc_shipped_preset(0));
    CHECK(&t, rc == 0 && count == shipped && found == 1, "written, and listed (%d, %zu)", rc, count);
    nmzc_preset_list_free(all, count);
    CHECK(&t, nmzc_preset_save(t.ctx, "mine", 5, mine) == 0, "saved");
    rc = nmzc_preset_args(t.ctx, "mine", &args, &n, &summary);
    CHECK(&t, rc == 0 && n == 5 && !strcmp(args[1], "8:relu") && !strcmp(args[4], "bce") && summary && !summary[0],
          "its arguments (%d, %d), no summary", rc, n);
    nmzc_preset_args_free(args, n);
    free(summary);
    summary = NULL;
    { /* (round 5d) a preset's name of 200 characters (at most 64 before) and a summary of 2,000 bytes (cut at 299 in
       * nmzc_preset and nmzc_preset_args before): whole */
        char name[201], *path, *text;
        FILE *f;
        size_t k;
        memset(name, 'q', 200);
        name[200] = '\0';
        CHECK(&t, nmzc_preset_save(t.ctx, name, 5, mine) == 0, "a preset of a 200-character name: saved");
        path = malloc(strlen(t.conf) + 300);
        text = malloc(2100);
        if (!path || !text) abort();
        strcpy(path, t.conf);
        *strrchr(path, '/') = '\0';
        sprintf(path + strlen(path), "/presets/%s.preset", name);
        memset(text, 's', 2000);
        text[0] = '#';
        text[1] = ' ';
        text[2000] = '\0';
        if ((f = fopen(path, "ab")) != NULL) {
            fprintf(f, "%s\n", text);
            fclose(f);
        }
        rc = nmzc_preset_args(t.ctx, name, &args, &n, &summary);
        CHECK(&t, rc == 0 && n == 5 && summary && strlen(summary) == 1998, "its arguments, its 1,998-byte summary whole (%d, %zu)",
              rc, summary ? strlen(summary) : 0);
        nmzc_preset_args_free(args, n);
        free(summary);
        summary = NULL;
        rc = nmzc_preset_list(t.ctx, &all, &count);
        for (k = 0, found = 0; k < count; k++)
            found += !strcmp(all[k].name, name) && strlen(all[k].summary) == 1998;
        CHECK(&t, rc == 0 && found == 1, "listed, the name and the summary whole (%d)", found);
        nmzc_preset_list_free(all, count);
        all = NULL;
        CHECK(&t, nmzc_preset_delete(t.ctx, name) == 0, "deleted");
        free(path);
        free(text);
    }
    CHECK(&t, nmzc_preset_delete(t.ctx, "mine") == 0, "deleted");
    {
        nmzc_failure f;
        rc = nmzc_preset_delete(t.ctx, "mine");
        tfail(t.ctx, &f);
        CHECK(&t, rc == -1 && f.failed && strstr(f.message, "no preset named 'mine' (`preset list`)"), "gone (%s)",
              f.message);
        rc = nmzc_preset_restore(t.ctx, "mine", &written);
        tfail(t.ctx, &f);
        CHECK(&t, rc == -1 && strstr(f.message, "'mine' is not a preset shipped with the program"), "not shipped (%s)",
              f.message);
    }
    CHECK(&t, nmzc_preset_restore(t.ctx, NULL, &written) == 0 && written == (int)shipped, "restored (%d)", written);
    CHECK(&t, !t.out.n && !t.err.n, "and nothing written");
    {
        char *argv[] = {"client_test", NULL};
        int shell = 0;
        CHECK(&t, nmzc_start(t.ctx, 1, argv, &shell) == 0, "a local session");
    }
    {
        char other[1200], *argv[] = {"client_test", NULL};
        int shell = 0;
        snprintf(other, sizeof other, "%s/other", dir);
        mkdir(other, 0700);
        tc_init(&u, "devices, defaults", other, 0);
        write_file(u.conf, "default = here\n[here]\nmode = local\n");
        chmod(u.conf, 0600);
        CHECK(&u, nmzc_start(u.ctx, 1, argv, &shell) == 0, "another local session");
    }
    nmzc_devices_get(t.ctx, &d);
    CHECK(&t, d.count == 2 && !strcmp(d.all[0].name, "cpu") && d.all[0].ready && !strcmp(d.all[1].name, "cuda") &&
                  d.chosen[0] && !d.fast_kernels && d.threads > 0,
          "the devices, with client.conf's reference kernels (%s)", d.chosen);
    nmzc_devices_get(u.ctx, &d);
    CHECK(&u, d.fast_kernels, "another context: its own, the fast ones");
    nmzc_devices_get(t.ctx, &d);
    CHECK(&t, !d.fast_kernels, "and the first one's stay");
    nmzc_finish(u.ctx, 0);
    tc_free(&u);
    nmzc_finish(t.ctx, 0);
    tc_free(&t);
    /* (round 5d) the texts are whole and the library's, so they outlive the context (Lab reads them after closing
     * its reader): they were arrays of 16 to 192 bytes */
    CHECK(NULL, !strcmp(d.all[0].name, "cpu") && !strncmp(d.all[0].device, "host CPU", 8) && d.all[1].note && d.chosen[0] &&
                    !strcmp(d.cpu_isa, "reference") && d.cudnn && d.cudnn_reason,
          "the devices' texts after the context (%s, %s, %s)", d.all[0].device, d.chosen, d.cpu_isa);
    { /* a program's own timeout, where client.conf sets none: a server that never greets is given up on then */
        struct sockaddr_in a;
        socklen_t len = sizeof a;
        int lsock = socket(AF_INET, SOCK_STREAM, 0);
        double t0;
        memset(&a, 0, sizeof a);
        a.sin_family = AF_INET;
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (lsock < 0 || bind(lsock, (struct sockaddr *)&a, sizeof a) || listen(lsock, 4) ||
            getsockname(lsock, (struct sockaddr *)&a, &len)) {
            CHECK(NULL, 0, "a silent server");
            if (lsock >= 0) close(lsock);
            return;
        }
        g_reply_timeout_ms = 1500;
        tc_init(&t, "a program's timeout", dir, 0);
        g_reply_timeout_ms = 0;
        {
            char conf[300];
            snprintf(conf, sizeof conf, "default = s\n[s]\nhost = 127.0.0.1:%d\ntoken = silent-test-token\n",
                     ntohs(a.sin_port));
            write_file(t.conf, conf);
            chmod(t.conf, 0600);
        }
        {
            char *argv[] = {"client_test", NULL};
            int shell = 0;
            CHECK(&t, nmzc_start(t.ctx, 1, argv, &shell) == 0, "a session on it");
        }
        t0 = now_s();
        rc = nmzc_has(t.ctx, "job-queue");
        CHECK(&t, rc == -1 && now_s() - t0 < 10, "given up on after the program's 1.5 s (%d, %.1f s)", rc, now_s() - t0);
        nmzc_finish(t.ctx, 0);
        tc_free(&t);
        close(lsock);
    }
}

/* the queue's order with orders that are not numbers (a NaN that arrived): such an order counts as none (0), as a
 * missing one does, and the others keep theirs (round 4c, item 23) */
static void test_queue_nan(void) {
    static const double orders[] = {5, -1, 3, 4, -1, 1, 2, -1, 6, 0.5}; /* (-1: a NaN) */
    enum { N = sizeof orders / sizeof orders[0] };
    nmzp_buf b;
    nmzp_mw w;
    nmzp_val *v;
    const struct nmzp_val *q[N];
    char err[200];
    double last = -1e300, x;
    size_t i;
    int ok = 1, nans = 0;
    nmzp_buf_init(&b);
    nmzp_mw_init(&w, &b);
    nmzp_mw_arr(&w);
    for (i = 0; i < N; i++) {
        nmzp_mw_map(&w);
        nmzp_mw_key(&w, "order");
        if (orders[i] < 0) nmzp_mw_float32(&w, nanf("")); /* (float 64 writes a NaN as nil) */
        else nmzp_mw_float(&w, orders[i]);
        nmzp_mw_end_map(&w);
    }
    nmzp_mw_end_arr(&w);
    v = nmzp_decode_value(b.data, b.len, err, sizeof err);
    CHECK(NULL, v && v->n == N, "the jobs decoded (%s)", v ? "" : err);
    if (v && v->n == N) {
        for (i = 0; i < N; i++) q[i] = v->items[i];
        nmzc_queue_order(q, N);
        for (i = 0; i < N; i++) {
            if (!nmzp_get_num(q[i], "order", &x)) x = 0;
            if (x != x) {
                x = 0;
                nans++;
            }
            if (x < last) ok = 0;
            last = x;
        }
        CHECK(NULL, ok && nans == 3, "the queue's order with NaN orders: the NaNs as 0, the rest in order (%d)", nans);
    }
    nmzp_val_free(v);
    nmzp_buf_free(&b);
}

/* a context's cuda_module is its own: another context of the program, without one, looks for the CUDA module as if
 * none were set (round 4c, item 22). The library loads the module once per process: the first context to ask
 * decides, so the other one asks first here. */
static void test_cuda_module_own(void) {
    tc a, b;
    char dir[1100], adir[1200], conf[1400];
    char *argv[] = {"client_test", "--quiet", NULL};
    int shell = 0;
    snprintf(dir, sizeof dir, "%s/cudamod", g_dir);
    mkdir(dir, 0700);
    snprintf(adir, sizeof adir, "%s/a", dir);
    mkdir(adir, 0700);
    tc_init(&a, "cuda_module, a", adir, 0);
    snprintf(conf, sizeof conf, "default = here\ncuda_module = %s/nowhere-a\n[here]\nmode = local\n", adir);
    write_file(a.conf, conf);
    chmod(a.conf, 0600);
    CHECK(&a, nmzc_start(a.ctx, 2, argv, &shell) == 0, "a session with a cuda_module");
    tc_init(&b, "cuda_module, b", dir, 0);
    write_file(b.conf, "default = here\n[here]\nmode = local\n");
    chmod(b.conf, 0600);
    CHECK(&b, nmzc_start(b.ctx, 2, argv, &shell) == 0, "a session without one");
    {
        int rc = run(&b, "show device --full");
        CHECK(&b, rc == 0 && has(&b.out, "  cuda ") && !has(&b.out, "nowhere-a"),
              "the other context's cuda_module is not this one's (%d): %s%s", rc, buf_s(&b.out), buf_s(&b.err));
    }
    nmzc_finish(b.ctx, 0);
    tc_free(&b);
    nmzc_finish(a.ctx, 0);
    tc_free(&a);
}

/* a context that keeps no steps: its run's object stays as it was */
static void test_no_run_object(void) {
    tc t;
    char dir[1100], *json;
    int i;
    snprintf(dir, sizeof dir, "%s/nosteps", g_dir);
    mkdir(dir, 0700);
    g_no_run_object = 1;
    tc_init(&t, "no run object", dir, 1);
    g_no_run_object = 0;
    for (i = 0; i < 3; i++) run(&t, "version");
    CHECK(&t, strstr(tres(t.ctx), "\"version\"") != NULL, "the last result is there");
    json = nmzc_run_json(t.ctx, 0);
    CHECK(&t, json && !strstr(json, "\"version\""), "no step kept (%s)", json ? json : "");
    free(json);
    nmzc_finish(t.ctx, 0);
    tc_free(&t);
}

/* the connection lost while a model downloads: a stop while it waits to ask for the rest ends it at once (round 4b,
 * item 6) */
static void test_download_stop(void) {
    server s;
    tc t;
    char dir[1100], tok_path[1200], conf[2400], file[1200];
    const char *tok = "client-test-download-token-0123456789";
    double took;
    int rc;
    memset(&s, 0, sizeof s);
    snprintf(dir, sizeof dir, "%s/dl", g_dir);
    mkdir(dir, 0700);
    path_in(tok_path, sizeof tok_path, dir, "tokens.conf");
    snprintf(conf, sizeof conf, "admin admin %s\n", tok);
    write_file(tok_path, conf);
    if (server_start(&s, "dl", NULL, NULL)) {
        CHECK(NULL, 0, "the test server did not start (see %s/server.out)", s.dir);
        server_stop(&s);
        return;
    }
    tc_init(&t, "download stop", dir, 1);
    snprintf(conf, sizeof conf, "default = srv\n[srv]\nhost = 127.0.0.1:%d\ntoken = %s\nsave = server\n", s.port, tok);
    write_file(t.conf, conf);
    chmod(t.conf, 0600);
    {
        char *argv[] = {"client_test", NULL};
        int shell = 0;
        CHECK(&t, nmzc_start(t.ctx, 1, argv, &shell) == 0 && shell == 1, "a session on the server");
    }
    CHECK(&t, run(&t, "new 2 2048 2048 1 --name ct-big --seed 1") == 0, "a large model on the server");
    path_in(file, sizeof file, dir, "big.nmz");
    t.kill_pid = s.pid;
    t.kill_on_recv = 2;
    t.stop_after_kill = 0.5;
    memset(t.bytes, 0, sizeof t.bytes);
    rc = run(&t, "save %s", file);
    took = now_s() - t.killed_at;
    CHECK(&t, t.killed_at > 0 && rc != 0 && has(&t.err, "asking for the rest") && took < 1.5,
          "stopped in the wait: rc %d, %.2f s after the server went (the wait is 2 s)", rc, took);
    nmzc_finish(t.ctx, 0);
    tc_free(&t);
    server_stop(&s);
}

/* generate's step (NMZC_EVENT_STEP, nmzc_result) has the text it made also when the text was written as it came
 * (round 4a, item 10) */
/* round 5a: no fixed limits. client.conf's lines whole (a 5,000-byte line), the settings that were fixed numbers read
 * from it (a wrong one refused), a failure's message whole */

static void test_no_limits(void) {
    tc t;
    nmzc_conf_line l;
    nmzc_profile p;
    nmzc_failure f;
    nmzc_session s;
    char dir[1100], *message = NULL, *text, *path, *cmd;
    int64_t line = -1;
    int kinds[4], k = 0, rc;
    size_t i;
    snprintf(dir, sizeof dir, "%s/limits", g_dir);
    mkdir(dir, 0700);
    /* the lines whole: a comment and a value of 5,000 bytes each (before: pieces of 1,023 bytes, the rest a broken line) */
    text = malloc(10100);
    if (!text) abort();
    strcpy(text, "; ");
    memset(text + 2, 'c', 5000);
    strcpy(text + 5002, "\ncudnn_path = ");
    i = strlen(text);
    memset(text + i, 'v', 5000);
    strcpy(text + i + 5000, "\n[here]\nmode = local\n");
    memset(&l, 0, sizeof l);
    l.text = text;
    k = 0;
    while (k < 4 && (kinds[k] = nmzc_conf_line_next(&l)) != NMZC_CONF_END && kinds[k] != NMZC_CONF_BROKEN) {
        if (kinds[k] == NMZC_CONF_KEY && !strcmp(l.key, "cudnn_path"))
            CHECK(NULL, strlen(l.value) == 5000 && l.value[4999] == 'v' && l.number == 2, "a 5,000-byte value, whole (%d)",
                  (int)strlen(l.value));
        k++;
    }
    CHECK(NULL, k == 4 && kinds[0] == NMZC_CONF_OTHER && kinds[1] == NMZC_CONF_KEY && kinds[2] == NMZC_CONF_SECTION,
          "5,000-byte lines: each one line (%d lines)", k);
    nmzc_conf_line_free(&l);
    /* the settings that were fixed numbers, from client.conf: above the profiles and in one */
    tc_init(&t, "no limits", dir, 0);
    write_file(t.conf, "default = here\ncheckpoint_minutes = 7\ntransfer_retries = 0\nhashes_kept = 1000\npoll_ms = 250\n"
                       "detach_wait_s = 9\n[here]\nmode = local\nhistory = 300\n");
    chmod(t.conf, 0600);
    rc = nmzc_profile_read(t.ctx, NULL, &p, &message, &line);
    CHECK(&t, rc == 0 && p.checkpoint_minutes == 7 && p.transfer_retries == 0 && p.hashes_kept == 1000 && p.poll_ms == 250 &&
                  p.detach_wait_s == 9 && p.history == 300 && p.page_size == 1000 && p.generate_attempts == 50,
          "the number settings of client.conf (%d: %s; %lld %lld %lld %lld %lld %lld)", rc, message ? message : "",
          (long long)p.checkpoint_minutes, (long long)p.transfer_retries, (long long)p.hashes_kept,
          (long long)p.poll_ms, (long long)p.detach_wait_s, (long long)p.history);
    nmzc_profile_free(&p);
    {
        char *argv[] = {"client_test", NULL};
        int shell = 0;
        CHECK(&t, nmzc_start(t.ctx, 1, argv, &shell) == 0, "a session with them");
        tsess(t.ctx, &s);
        CHECK(&t, s.history == 300, "the shell's history: client.conf's (%lld)", (long long)s.history);
    }
    tc_free(&t);
    tc_init(&t, "no limits, defaults", dir, 0);
    write_file(t.conf, "default = here\n[here]\nmode = local\n");
    chmod(t.conf, 0600);
    rc = nmzc_profile_read(t.ctx, NULL, &p, &message, &line);
    CHECK(&t, rc == 0 && p.checkpoint_minutes == 30 && p.transfer_retries == 3 && p.hashes_kept == 500 && p.poll_ms == 1000 &&
                  p.detach_wait_s == 5 && p.history == 200 && p.page_size == 1000,
          "their defaults: the numbers they were (%d)", rc);
    nmzc_profile_free(&p);
    tc_free(&t);
    /* (round 5d) the number settings past an int (they were refused past 2^31 - 1) */
    tc_init(&t, "no limits, past an int", dir, 0);
    write_file(t.conf, "default = here\nhashes_kept = 5000000000\n[here]\nmode = local\nhistory = 3000000000\n"
                       "page_size = 4000000000\ngenerate_attempts = 6000000000\n");
    chmod(t.conf, 0600);
    rc = nmzc_profile_read(t.ctx, NULL, &p, &message, &line);
    CHECK(&t, rc == 0 && p.hashes_kept == 5000000000LL && p.history == 3000000000LL && p.page_size == 4000000000LL &&
                  p.generate_attempts == 6000000000LL,
          "number settings past 2^31 - 1, whole (%d: %s)", rc, message ? message : "");
    free(message);
    message = NULL;
    nmzc_profile_free(&p);
    tc_free(&t);
    /* (round 5d) a profile's name and its texts of any length: a 3,000-byte [profile] name (cut at 63 bytes before, a
     * longer one a bad line), its default line, a 5,000-byte token, user name, password, password_env and paths (a
     * profile with one past nmzc_profile's fixed fields could not be used) */
    {
        size_t big = 3000, tl = 5000;
        char *name = malloc(big + 1), *tokv = malloc(tl + 1), *conf = malloc(4 * big + 6 * tl + 400), *at;
        if (!name || !tokv || !conf) abort();
        memset(name, 'p', big);
        name[big] = '\0';
        memset(tokv, 't', tl);
        tokv[tl] = '\0';
        at = conf;
        at += sprintf(at, "default = %s\n[%s]\nhost = 127.0.0.1:1\nuser = %s\npassword = %s\npassword_env = E%s\n"
                          "cudnn_path = /%s\n",
                      name, name, name, tokv, tokv, tokv);
        (void)at;
        memset(&l, 0, sizeof l);
        l.text = conf;
        k = 0;
        while ((rc = nmzc_conf_line_next(&l)) != NMZC_CONF_END && rc != NMZC_CONF_BROKEN)
            if (rc == NMZC_CONF_SECTION) k = strlen(l.profile) == big;
        CHECK(NULL, rc == NMZC_CONF_END && k, "a [profile] line of a 3,000-byte name: the name whole");
        nmzc_conf_line_free(&l);
        tc_init(&t, "no limits, long texts", dir, 0);
        write_file(t.conf, conf);
        chmod(t.conf, 0600);
        rc = nmzc_profile_read(t.ctx, NULL, &p, &message, &line);
        CHECK(&t, rc == 0 && !strcmp(p.name, name) && !strcmp(p.user, name) && !strcmp(p.password, tokv) &&
                      strlen(p.password_env) == tl + 1 && strlen(p.cudnn_path) == tl + 1,
              "a profile of a 3,000-byte name, user name and 5,000-byte texts: whole (%d: %s)", rc,
              message ? message : "");
        free(message);
        message = NULL;
        nmzc_profile_free(&p);
        rc = nmzc_profile_read(t.ctx, name, &p, &message, &line);
        CHECK(&t, rc == 0 && !strcmp(p.name, name), "--profile of a 3,000-byte name (%d)", rc);
        free(message);
        message = NULL;
        /* the password whole into nmzc_profile (it was refused past 511 bytes) */
        free(p.password);
        p.password = NULL;
        rc = nmzc_profile_password(t.ctx, &p, &message);
        CHECK(&t, rc == 1 && message && strstr(message, "no password for ") && strlen(message) > big,
              "no password: the message, the user name whole (%d)", rc);
        free(message);
        message = NULL;
        free(p.password_command);
        p.password_command = malloc(tl + 20);
        if (!p.password_command) abort();
        sprintf(p.password_command, "echo %s", tokv);
        rc = nmzc_profile_password(t.ctx, &p, &message);
        CHECK(&t, rc == 0 && !message && p.password && !strcmp(p.password, tokv),
              "a 5,000-byte password from password_command, whole (%d)", rc);
        nmzc_profile_free(&p);
        tc_free(&t);
        free(name);
        free(tokv);
        free(conf);
    }
    tc_init(&t, "no limits, a wrong one", dir, 0);
    write_file(t.conf, "poll_ms = 0\n");
    chmod(t.conf, 0600);
    {
        char *argv[] = {"client_test", "version", NULL};
        int shell = 0;
        CHECK(&t, nmzc_start(t.ctx, 2, argv, &shell) != 0 &&
                      has(&t.err, "client.conf: poll_ms is a whole number of milliseconds, 1 or more, not '0'"),
              "a wrong poll_ms, refused: %s", buf_s(&t.err));
    }
    tc_free(&t);
    /* a failure's message whole: a 3,000-byte file name (the message was 1,200 bytes at most) */
    tc_init(&t, "no limits, a long message", dir, 0);
    write_file(t.conf, "default = here\n[here]\nmode = local\n");
    chmod(t.conf, 0600);
    path = malloc(3100);
    cmd = malloc(3200);
    if (!path || !cmd) abort();
    snprintf(path, 3100, "%s/", dir);
    for (i = strlen(path); i < 3000; i++) path[i] = 'n';
    path[3000] = '\0';
    snprintf(cmd, 3200, "load %s.nmz", path);
    CHECK(&t, nmzc_run_line(t.ctx, cmd, NULL) != 0, "load of a file that is not there");
    tfail(t.ctx, &f);
    CHECK(&t, f.failed && strstr(f.message, path) != NULL && strlen(f.message) > 3000,
          "the failure's message, whole (%d bytes)", (int)strlen(f.message));
    tc_free(&t);
    free(path);
    free(cmd);
    free(text);
}

/* sizes past 2^31 and 2^32 in options (round 5b): taken whole (not cut, not refused as past an int), and said whole
 * in messages; nothing of that size is allocated */
/* the layer's readers of the two answers that have a 64-bit layout (PROTOCOL 1.3, "wide": true) */
void nmzci_read_n_keep(const unsigned char *b, size_t n, int64_t T, int wide, int64_t **out);
int nmzci_read_parameters(nmz_net *net, const unsigned char *p, size_t n, int wide);

static size_t put_le(unsigned char *p, uint64_t v, size_t w) {
    size_t i;
    for (i = 0; i < w; i++, v >>= 8) p[i] = (unsigned char)(v & 0xff);
    return w;
}

/* models.parameters' bytes of layer 0's parameter 0 of net (every column, value k + 0.5), w = 4 or 8 */
static size_t param_bytes(nmz_net *net, unsigned char *p, size_t w, int64_t keep) {
    nmz_tensor *t = nmz_layer_param_value(nmz_net_layer(net, 0), 0);
    size_t n = 0, k, rows = (size_t)(t->size / t->shape[t->rank - 1]);
    int d;
    n += put_le(p + n, 0, 4);
    n += put_le(p + n, 0, 4);
    n += put_le(p + n, (uint64_t)t->rank, w);
    for (d = 0; d < t->rank; d++) n += put_le(p + n, (uint64_t)t->shape[d], w);
    n += put_le(p + n, (uint64_t)keep, w);
    for (k = 0; k < rows * (size_t)keep; k++) {
        float f = (float)k + 0.5f;
        uint32_t u;
        memcpy(&u, &f, 4);
        n += put_le(p + n, u, 4);
    }
    return n;
}

static void test_wide_layouts(void) {
    nmz_net *net = NULL;
    int64_t sizes[3] = {2, 4, 1}, *nk = NULL;
    unsigned char b[4096], kb[64];
    size_t n, cols, k, rows;
    nmz_tensor *t;
    int w, ok;
    CHECK(NULL, nmz_net_create_quick(&net, 3, sizes, 1, NULL) == NMZ_OK, "a net for the readers");
    if (!net) return;
    t = nmz_layer_param_value(nmz_net_layer(net, 0), 0);
    cols = (size_t)t->shape[t->rank - 1];
    rows = (size_t)t->size / cols;
    for (w = 4; w <= 8; w += 4) {
        n = param_bytes(net, b, (size_t)w, (int64_t)cols);
        memset(t->data, 0, (size_t)t->size * sizeof(float));
        CHECK(NULL, nmzci_read_parameters(net, b, n, w == 8) == 0, "models.parameters, %s layout: read",
              w == 8 ? "the wide (u64)" : "today's (u32)");
        for (ok = 1, k = 0; k < rows * cols; k++) ok &= t->data[k] == (float)k + 0.5f;
        CHECK(NULL, ok, "models.parameters, %d-byte sizes: every value in its place", w);
        CHECK(NULL, nmzci_read_parameters(net, b, n, w == 4) == 1, "models.parameters, %d-byte sizes read as the other "
              "layout: refused, not misread", w);
        CHECK(NULL, nmzci_read_parameters(net, b, n - 1, w == 8) == 1, "models.parameters, %d-byte sizes, one byte short: "
              "refused", w);
        n = param_bytes(net, b, (size_t)w, (int64_t)cols + 1);
        CHECK(NULL, nmzci_read_parameters(net, b, n, w == 8) == 1, "models.parameters, %d-byte sizes, more columns "
              "kept than a row has: refused", w);
        n = param_bytes(net, b, (size_t)w, 1); /* the first column of each row; the rest 0 */
        CHECK(NULL, nmzci_read_parameters(net, b, n, w == 8) == 0 && t->data[0] == 0.5f &&
                        (cols < 2 || t->data[1] == 0.0f) && t->data[cols] == 1.5f,
              "models.parameters, %d-byte sizes, max_columns 1", w);
    }
    n = param_bytes(net, b, 8, (int64_t)cols);
    put_le(b + 8 + 8, (uint64_t)1 << 32 | (uint64_t)t->shape[0], 8); /* a dimension of 2^32 + its own */
    CHECK(NULL, nmzci_read_parameters(net, b, n, 1) == 1, "models.parameters, wide: a shape past 2^32 that is not the "
          "model's is refused, not cut");
    nmz_net_free(net);
    n = 0; /* models.survival's n_keep: int32 as today, int64 with "wide" */
    n += put_le(kb + n, (uint32_t)-1, 4);
    n += put_le(kb + n, 5, 4);
    n += put_le(kb + n, 2147483647u, 4);
    nmzci_read_n_keep(kb, n, 3, 0, &nk);
    CHECK(NULL, nk && nk[0] == -1 && nk[1] == 5 && nk[2] == 2147483647, "n_keep, int32: read with its sign");
    free(nk);
    nmzci_read_n_keep(kb, n, 3, 1, &nk);
    CHECK(NULL, !nk, "n_keep, 12 bytes read as int64: none, not misread");
    n = 0;
    n += put_le(kb + n, (uint64_t)1 << 33, 8);
    n += put_le(kb + n, 3000000000u, 8);
    n += put_le(kb + n, (uint64_t)-1, 8);
    nmzci_read_n_keep(kb, n, 3, 1, &nk);
    CHECK(NULL, nk && nk[0] == (int64_t)1 << 33 && nk[1] == 3000000000 && nk[2] == -1, "n_keep, int64 (wide): whole");
    free(nk);
    nmzci_read_n_keep(kb, n, 3, 0, &nk);
    CHECK(NULL, !nk, "n_keep, 24 bytes read as 3 int32: none, not misread");
    nmzci_read_n_keep(NULL, 0, 3, 0, &nk);
    CHECK(NULL, !nk, "n_keep nil: none");
}

static void test_sizes_local(void) {
    tc t;
    char dir[1100];
    snprintf(dir, sizeof dir, "%s/sizes", g_dir);
    mkdir(dir, 0700);
    tc_init(&t, "sizes", dir, 0);
    write_file(t.conf, "default = here\n[here]\nmode = local\n");
    chmod(t.conf, 0600);
    CHECK(&t, run(&t, "new 2 4 1 --seed 1") == 0, "a model");
    CHECK(&t, run(&t, "test %s --limit 3000000000", g_xor) == 0 && has(&t.out, "Tested on ") && has(&t.out, ": 4 samples"),
          "--limit past 2^31: every row (%s%s)", buf_s(&t.out), buf_s(&t.err));
    CHECK(&t, run(&t, "test %s --limit 4294967297", g_xor) == 0 && has(&t.out, ": 4 samples"),
          "--limit past 2^32 (2^32 + 1, not 1): every row (%s%s)", buf_s(&t.out), buf_s(&t.err));
    CHECK(&t, run(&t, "trace --sample 4294967297 --data %s", g_xor) != 0 &&
                  has(&t.err, "sample 4294967297 is out of range (1..4)"),
          "--sample past 2^32, said whole: %s", buf_s(&t.err));
    CHECK(&t, run(&t, "trace --sample 3000000000 --data %s", g_xor) != 0 &&
                  has(&t.err, "sample 3000000000 is out of range (1..4)"),
          "--sample past 2^31, said whole: %s", buf_s(&t.err));
    CHECK(&t, run(&t, "test %s --window 5000000000 --inputs x1,x2 --targets xor", g_xor) != 0 &&
                  has(&t.err, "no window of 5000000000 row(s) fits (4 data rows)"),
          "--window past 2^32: taken whole, the library's message names it: %s", buf_s(&t.err));
    CHECK(&t, run(&t, "test %s --limit 9223372036854775808", g_xor) != 0 && has(&t.err, "--limit needs a positive integer"),
          "--limit past 2^63-1: refused: %s", buf_s(&t.err));
    tc_free(&t);
}

/* the same against a server (round 5b): a size past 2^31-1 goes to a server that reads sizes whole (wide-sizes); an
 * older one never gets it: the request is refused here, with the protocol's message, and the session goes on; every
 * size within 32 bits works with both */
static void test_sizes_server(void) {
    server s;
    tc t;
    char dir[1100], tok_path[1200], conf[2400], want[400];
    const char *tok = "client-test-sizes-token-0123456789abcdef";
    int wide, fits;
    nmzc_failure f;
    memset(&s, 0, sizeof s);
    snprintf(dir, sizeof dir, "%s/sizes-srv", g_dir);
    mkdir(dir, 0700);
    path_in(tok_path, sizeof tok_path, dir, "tokens.conf");
    snprintf(conf, sizeof conf, "admin admin %s\n", tok);
    write_file(tok_path, conf);
    if (server_start(&s, "sizes-srv", NULL, NULL)) {
        CHECK(NULL, 0, "the test server did not start (see %s/server.out)", s.dir);
        server_stop(&s);
        return;
    }
    tc_init(&t, "sizes, server", dir, 0);
    snprintf(conf, sizeof conf, "default = srv\n[srv]\nhost = 127.0.0.1:%d\ntoken = %s\nsave = server\ncompress = no\n",
             s.port, tok);
    write_file(t.conf, conf);
    chmod(t.conf, 0600);
    {
        char *argv[] = {"client_test", NULL};
        int shell = 0;
        CHECK(&t, nmzc_start(t.ctx, 1, argv, &shell) == 0, "a session on the server");
    }
    CHECK(&t, nmzc_size_fits(t.ctx, "a size", 2147483647LL) == 1 && nmzc_size_fits(t.ctx, "a size", -2147483648LL) == 1,
          "within 32 bits: every server");
    wide = nmzc_has(t.ctx, "wide-sizes");
    printf("(the server %s wide-sizes)\n", wide == 1 ? "has" : "lacks");
    CHECK(&t, run(&t, "new 2 4 1 --name sz-xor --seed 1") == 0, "new on the server");
    CHECK(&t, run(&t, "train %s --lr 0.5 --epochs 3", g_xor) == 0, "train on it (sizes within 32 bits)");
    CHECK(&t, run(&t, "test %s --limit 1000000000", g_xor) == 0 && has(&t.out, ": 4 samples"),
          "--limit 10^9 (round 4a's server takes 0..10^9) goes to any server (%s%s)", buf_s(&t.out), buf_s(&t.err));
    fits = nmzc_size_fits(t.ctx, "a dimension", 4294967297LL);
    if (wide == 1) {
        CHECK(&t, fits == 1, "past 2^32: fits a server with wide-sizes (%d)", fits);
        CHECK(&t, run(&t, "test %s --limit 3000000000", g_xor) == 0 && has(&t.out, ": 4 samples"),
              "--limit past 2^31 to a server with wide-sizes: read whole (%s%s)", buf_s(&t.out), buf_s(&t.err));
        CHECK(&t, run(&t, "test %s --limit 4294967297", g_xor) == 0 && has(&t.out, ": 4 samples"),
              "--limit past 2^32 too (%s%s)", buf_s(&t.out), buf_s(&t.err));
    } else {
        tfail(t.ctx, &f);
        CHECK(&t, fits == 0 && f.failed && strstr(f.message, "a dimension of 4294967297 is past 2^31-1 (2147483647)") &&
                      strstr(f.message, "cannot read: the server does not have the capability wide-sizes"),
              "nmzc_size_fits: past 2^32 does not fit an older server (%d): %s", fits, f.failed ? f.message : "");
        snprintf(want, sizeof want,
                 "error: server 127.0.0.1:%d: --limit of 3000000000 is past 2^31-1 (2147483647), which the "
                 "server at 127.0.0.1:%d (",
                 s.port, s.port);
        CHECK(&t, run(&t, "test %s --limit 3000000000", g_xor) != 0 && has(&t.err, want) &&
                      has(&t.err, "cannot read: the server does not have the capability wide-sizes\n") && !has(&t.out, "Tested"),
              "--limit past 2^31 to an older server: refused before it is sent: %s", buf_s(&t.err));
        CHECK(&t, run(&t, "test %s --limit 4294967297", g_xor) != 0 && has(&t.err, "--limit of 4294967297 is past"),
              "past 2^32: refused whole (not as 1): %s", buf_s(&t.err));
        CHECK(&t, run(&t, "predict --data %s --limit 3000000000", g_xor) != 0 && has(&t.err, "--limit of"),
              "predict --data (a job): refused too: %s", buf_s(&t.err));
        CHECK(&t, run(&t, "train %s --batch 3000000000 --epochs 1", g_xor) != 0 &&
                      has(&t.err, "--batch of 3000000000 is past"),
              "train --batch past 2^31: refused: %s", buf_s(&t.err));
        tfail(t.ctx, &f);
        CHECK(&t, f.failed && !strcmp(f.name, "payload_too_large") && f.code == NMZP_E_PAYLOAD_TOO_LARGE,
              "the failure: payload_too_large (%s)", f.name);
        CHECK(&t, run(&t, "test %s --limit 4", g_xor) == 0 && has(&t.out, ": 4 samples"),
              "the session goes on: a size within 32 bits works (%s%s)", buf_s(&t.out), buf_s(&t.err));
    }
    tc_free(&t);
    server_stop(&s);
}

/* A (round 5c): names, tags, labels and counts past the old limits. (Several --tag go through nmzc_start, as they did
 * when a shell line with --tag before other words freed a word twice: fixed in round 5d, test_words_*.) A server with
 * no-fixed-limits takes them whole; one before it (round 4a's) has each refused by the client before it is sent,
 * saying the limit and the capability the server lacks (no-fixed-limits; round 5d: it said a version). */
static char *repeat_char(char c, int n) {
    char *s = malloc((size_t)n + 1);
    if (s) {
        memset(s, c, (size_t)n);
        s[n] = '\0';
    }
    return s;
}

/* protocol buffers by hand: a varint, a length-delimited field */
static size_t pb_varint(unsigned char *o, uint64_t v) {
    size_t n = 0;
    do {
        o[n] = (unsigned char)(v & 0x7F);
        v >>= 7;
        if (v) o[n] |= 0x80;
        n++;
    } while (v);
    return n;
}
static size_t pb_ld(unsigned char *o, int field, const unsigned char *p, size_t n) {
    size_t k = pb_varint(o, (uint64_t)field << 3 | 2);
    k += pb_varint(o + k, n);
    memcpy(o + k, p, n);
    return k + n;
}
static size_t pb_entry(unsigned char *o, const char *key, const char *val) { /* StringStringEntryProto */
    unsigned char e[256];
    size_t n = pb_ld(e, 1, (const unsigned char *)key, strlen(key));
    n += pb_ld(e + n, 2, (const unsigned char *)val, strlen(val));
    return pb_ld(o, 13, e, n);
}

/* DIR/model.onnx with n initializers of one float each, each in its own data file beside it (dNN.bin), and a
 * config.json: an import of n + 2 files (nmz_import_files lists them; the weights fit no architecture) */
static void write_many_file_onnx(const char *dir, int n) {
    unsigned char *graph = malloc((size_t)n * 512 + 64), *model = malloc((size_t)n * 512 + 128), t[512];
    size_t gn = 0, mn = 0, pn = strlen(dir) + 64;
    char *path = malloc(pn), loc[32], name[32];
    int k;
    FILE *f;
    if (!graph || !model || !path) goto out;
    for (k = 0; k < n; k++) {
        size_t tn = 0;
        float one = 1.0f;
        snprintf(loc, sizeof loc, "d%02d.bin", k);
        snprintf(name, sizeof name, "w%02d", k);
        tn += pb_varint(t + tn, 1 << 3 | 0); /* dims: [1] */
        tn += pb_varint(t + tn, 1);
        tn += pb_varint(t + tn, 2 << 3 | 0); /* data_type: FLOAT */
        tn += pb_varint(t + tn, 1);
        tn += pb_ld(t + tn, 8, (const unsigned char *)name, strlen(name));
        tn += pb_entry(t + tn, "location", loc);
        tn += pb_entry(t + tn, "offset", "0");
        tn += pb_entry(t + tn, "length", "4");
        tn += pb_varint(t + tn, 14 << 3 | 0); /* data_location: EXTERNAL */
        tn += pb_varint(t + tn, 1);
        gn += pb_ld(graph + gn, 5, t, tn);
        snprintf(path, pn, "%s/%s", dir, loc);
        if ((f = fopen(path, "wb")) != NULL) {
            fwrite(&one, 4, 1, f);
            fclose(f);
        }
    }
    mn = pb_ld(model, 7, graph, gn);
    snprintf(path, pn, "%s/model.onnx", dir);
    if ((f = fopen(path, "wb")) != NULL) {
        fwrite(model, 1, mn, f);
        fclose(f);
    }
    snprintf(path, pn, "%s/config.json", dir);
    write_file(path, "{\"model_type\": \"gpt2\"}\n");
out:
    free(path);
    free(graph);
    free(model);
}

/* `--project P models list` in a session of its own: with no-fixed-limits P goes whole and the server answers for it
 * (no such project); without, the client refuses it before sending */
static void project_check(const char *dir, int port, const char *tok, const char *project, int nfl) {
    tc u;
    char conf[2400];
    nmzc_failure f;
    int rc;
    const char *argv[] = {"client_test", "--project", project, "models", "list", NULL};
    int shell = 0;
    tc_init(&u, "names, server: a long project", dir, 0);
    snprintf(conf, sizeof conf, "default = srv\n[srv]\nhost = 127.0.0.1:%d\ntoken = %s\nsave = server\ncompress = no\n", port,
             tok);
    write_file(u.conf, conf);
    chmod(u.conf, 0600);
    rc = nmzc_start(u.ctx, 5, (char **)argv, &shell);
    tfail(u.ctx, &f);
    if (nfl)
        CHECK(&u, rc != 0 && f.reached && strstr(f.message, project) && !strstr(f.message, "does not have the capability"),
              "a project of %d characters goes whole: the server answers for it (%s)", (int)strlen(project), f.message);
    else
        CHECK(&u, rc != 0 && !strcmp(f.name, "bad_request") && strstr(f.message, "the project '") &&
                      strstr(f.message, "' has 100 characters, more than the server at 127.0.0.1:") &&
                      strstr(f.message, "the server does not have the capability no-fixed-limits"),
              "a project of 100: refused before it is sent: %s (%s)", f.message, f.name);
    tc_free(&u);
}

/* one command as nmzc_start runs it (its argv the test's own: a shell line with several job options frees a word
 * twice, the bug above); u is the caller's to free; the exit code */
static int oneshot(tc *u, const char *dir, int port, const char *tok, int argc, const char *const *argv) {
    char conf[2400];
    int shell = 0;
    tc_init(u, "names, server: one command", dir, 0);
    snprintf(conf, sizeof conf, "default = srv\n[srv]\nhost = 127.0.0.1:%d\ntoken = %s\nsave = server\ncompress = no\n", port,
             tok);
    write_file(u->conf, conf);
    chmod(u->conf, 0600);
    return nmzc_start(u->ctx, argc, (char **)argv, &shell);
}

static void test_names_server(void) {
    server s;
    tc t;
    char dir[1100], tok_path[1200], conf[2400], many[1200], *vals = NULL;
    const char *tok = "client-test-names-token-0123456789abcdef";
    char *m100 = repeat_char('m', 100), *t30 = repeat_char('t', 30), *l30 = repeat_char('l', 30), *a100 = repeat_char('a', 100);
    char *p100 = repeat_char('p', 100), *m300 = repeat_char('n', 300);
    int nfl, k;
    size_t vn = 0;
    memset(&s, 0, sizeof s);
    snprintf(dir, sizeof dir, "%s/names-srv", g_dir);
    mkdir(dir, 0700);
    path_in(tok_path, sizeof tok_path, dir, "tokens.conf");
    snprintf(conf, sizeof conf, "admin admin %s\n", tok);
    write_file(tok_path, conf);
    if (!m100 || !t30 || !l30 || !a100 || !p100 || !m300 || server_start(&s, "names-srv", NULL, NULL)) {
        CHECK(NULL, 0, "the test server did not start (see %s/server.out)", s.dir);
        goto out;
    }
    snprintf(many, sizeof many, "%s/many-files", dir);
    mkdir(many, 0700);
    write_many_file_onnx(many, 20);
    tc_init(&t, "names, server", dir, 0);
    snprintf(conf, sizeof conf, "default = srv\n[srv]\nhost = 127.0.0.1:%d\ntoken = %s\nsave = server\ncompress = no\n",
             s.port, tok);
    write_file(t.conf, conf);
    chmod(t.conf, 0600);
    {
        char *argv[] = {"client_test", NULL};
        int shell = 0;
        CHECK(&t, nmzc_start(t.ctx, 1, argv, &shell) == 0, "a session on the server");
    }
    nfl = nmzc_has(t.ctx, "no-fixed-limits");
    printf("(the server %s no-fixed-limits)\n", nfl == 1 ? "has" : "lacks");
    CHECK(&t, run(&t, "new 2 4 1 --name nm-xor --seed 1") == 0, "a model of a short name");
    vals = malloc(70 * (strlen(g_xor) + 16) + 1);
    if (vals) {
        vals[0] = '\0';
        for (k = 0; k < 70; k++) vn += (size_t)sprintf(vals + vn, " --val-file %s", g_xor);
    }
    if (nfl == 1) {
        CHECK(&t, run(&t, "new 2 4 1 --name %s --seed 1", m100) == 0, "a model name of 100 characters (%s)", buf_s(&t.err));
        CHECK(&t, run(&t, "models list") == 0 && has(&t.out, m100), "... listed whole");
        {
            tc u;
            const char *const av[] = {"client_test", "-m", m100, "train", g_xor, "--epochs", "1", "--tag", t30, "--tag", "b",
                                      "--tag", "c", "--tag", "d", "--tag", "e", "--label", l30, "--as", a100, NULL};
            CHECK(&u, oneshot(&u, dir, s.port, tok, 21, av) == 0,
                  "5 tags, one of 30 characters, a label of 30 and --as of 100 (%s)", buf_s(&u.err));
            tc_free(&u);
        }
        CHECK(&t, run(&t, "jobs list --tag %s", t30) == 0 && has(&t.out, t30), "the tag of 30 is whole in the list (%s)", buf_s(&t.out));
        CHECK(&t, run(&t, "load %s@%s", a100, l30) == 0, "the version %s@LABEL (131 characters) loads (%s)", "A100",
              buf_s(&t.err));
        CHECK(&t, run(&t, "load nm-xor") == 0, "back to nm-xor");
        CHECK(&t, vals && run(&t, "train %s --epochs 1%s", g_xor, vals) == 0 && has(&t.out, "val "),
              "70 --val-file (past the old 64) (%s)", buf_s(&t.err));
        CHECK(&t, run(&t, "test %s --batch 2000000", g_xor) == 0 && has(&t.out, ": 4 samples"),
              "test --batch 2000000 (past the old 1000000) (%s)", buf_s(&t.err));
        CHECK(&t, run(&t, "train %s --epochs 1 --checkpoint-every 200000", g_xor) == 0,
              "--checkpoint-every 200000 (past the old 100000) (%s)", buf_s(&t.err));
        CHECK(&t, run(&t, "new 2 4 1 --name %s", m300) != 0 && has(&t.err, "error: server 127.0.0.1:") && !has(&t.err, "invalid_name") && !has(&t.err, "does not have the capability"),
              "a name of 300: the server's own refusal, its file system's limit (%s)", buf_s(&t.err));
        project_check(dir, s.port, tok, p100, 1);
        CHECK(&t, run(&t, "import %s --name nm-many", many) != 0 && has(&t.err, "error: server 127.0.0.1:") &&
                      !has(&t.err, "does not have the capability") && !has(&t.err, "at most 16"),
              "an import of 22 files (past the old 16) is sent, and the server answers for its content (%s)", buf_s(&t.err));
    } else {
        const char *newer = "the server does not have the capability no-fixed-limits";
        CHECK(&t, run(&t, "new 2 4 1 --name %s", m100) != 0 && has(&t.err, "the model name '") &&
                      has(&t.err, "' has 100 characters, more than the server at 127.0.0.1:") &&
                      has(&t.err, "takes (a name of at most 64 characters): ") && has(&t.err, newer),
              "a model name of 100: refused before it is sent: %s", buf_s(&t.err));
        CHECK(&t, run(&t, "models list") == 0 && !has(&t.out, m100), "... and nothing was made");
        {
            tc u;
            const char *const av[] = {"client_test", "-m", "nm-xor", "train", g_xor, "--epochs", "1", "--tag", "a", "--tag", "b",
                                      "--tag", "c", "--tag", "d", "--tag", "e", NULL};
            CHECK(&u, oneshot(&u, dir, s.port, tok, 17, av) != 0 &&
                          has(&u.err, "--tag: 5 tags, more than the server") &&
                          has(&u.err, "(at most 4 tags on a job)") && has(&u.err, newer),
                  "5 tags: refused: %s", buf_s(&u.err));
            tc_free(&u);
        }
        CHECK(&t, run(&t, "train %s --epochs 1 --tag %s", g_xor, t30) != 0 &&
                      has(&t.err, "' has 30 characters, more than the server") && has(&t.err, "(a tag of at most 24 characters)"),
              "a tag of 30: refused: %s", buf_s(&t.err));
        CHECK(&t, run(&t, "train %s --epochs 1 --label %s", g_xor, l30) != 0 &&
                      has(&t.err, "(a version's label of at most 24 characters)"),
              "a label of 30: refused: %s", buf_s(&t.err));
        CHECK(&t, run(&t, "train %s --epochs 1 --as %s", g_xor, a100) != 0 &&
                      has(&t.err, "--as '") && has(&t.err, "(a name of at most 64 characters)"),
              "--as of 100: refused: %s", buf_s(&t.err));
        CHECK(&t, vals && run(&t, "train %s --epochs 1%s", g_xor, vals) != 0 &&
                      has(&t.err, "--val-file: 70 files, more than the server") &&
                      has(&t.err, "(at most 64 validation files on a job)"),
              "70 --val-file: refused: %s", buf_s(&t.err));
        CHECK(&t, run(&t, "test %s --batch 2000000", g_xor) != 0 &&
                      has(&t.err, "--batch 2000000, more than the server") &&
                      has(&t.err, "(a test pass of at most 1000000 rows)"),
              "test --batch 2000000: refused: %s", buf_s(&t.err));
        CHECK(&t, run(&t, "train %s --epochs 1 --checkpoint-every 200000", g_xor) != 0 &&
                      has(&t.err, "(a checkpoint every 100000 epochs at most)"),
              "--checkpoint-every 200000: refused: %s", buf_s(&t.err));
        CHECK(&t, run(&t, "import %s --name nm-many", many) != 0 &&
                      has(&t.err, "import: 22 files, more than the server") &&
                      has(&t.err, "(at most 16 files in one import)") && has(&t.err, newer),
              "an import of 22 files: refused before anything is sent: %s", buf_s(&t.err));
        project_check(dir, s.port, tok, p100, 0);
        CHECK(&t, run(&t, "user create %s --no-password", a100) != 0 && has(&t.err, "the user name '") &&
                      has(&t.err, "(a name of at most 64 characters)") && has(&t.err, newer),
              "user create of a name of 100: refused before it is sent: %s", buf_s(&t.err));
        CHECK(&t, run(&t, "models rename nm-xor %s", a100) != 0 && has(&t.err, "the model name '") &&
                      has(&t.err, newer),
              "models rename to a name of 100: refused: %s", buf_s(&t.err));
        CHECK(&t, run(&t, "models list") == 0 && has(&t.out, "nm-xor"), "... and nm-xor is as it was");
        {
            tc u;
            const char *const av[] = {"client_test", "-m", "nm-xor", "train", g_xor, "--epochs", "1", "--label",
                                      "llllllllllllllllllllllll", "--tag", "a", "--tag", "b", "--tag", "c", "--tag",
                                      "dddddddddddddddddddddddd", NULL};
            CHECK(&u, oneshot(&u, dir, s.port, tok, 17, av) == 0,
                  "at the old limits (4 tags, one of 24, a label of 24): sent, and taken (%s)", buf_s(&u.err));
            tc_free(&u);
        }
    }
    { /* (round 5d) a model's name made from its file's: whole with a server that has no-fixed-limits (it was cut at 64
       * characters), cut at 64 for an older one, which takes no longer name */
        char *file = malloc(strlen(dir) + 120), *cut = repeat_char('f', 64), *f100 = repeat_char('f', 100);
        char *as_cut = malloc(200), *as_whole = malloc(200); /* (" as model NAME (": the name, not the file's path) */
        if (!file || !cut || !f100 || !as_cut || !as_whole) abort();
        sprintf(file, "%s/%s.nmz", dir, f100);
        sprintf(as_cut, " as model %s (", cut);
        sprintf(as_whole, " as model %s (", f100);
        CHECK(&t, run(&t, "load nm-xor") == 0 && run(&t, "save %s", file) == 0, "nm-xor saved as a file of a 100-character name");
        CHECK(&t, run(&t, "load %s", file) == 0, "and loaded (%s)", buf_s(&t.err));
        if (nfl == 1)
            CHECK(&t, has(&t.out, as_whole), "the model named after the file, all 100 characters (%s)", buf_s(&t.out));
        else
            CHECK(&t, has(&t.out, as_cut), "an older server: the name cut at 64 characters (%s)", buf_s(&t.out));
        remove(file);
        free(as_cut);
        free(as_whole);
        free(file);
        free(cut);
        free(f100);
    }
    tc_free(&t);
out:
    server_stop(&s);
    free(vals);
    free(m100);
    free(t30);
    free(l30);
    free(a100);
    free(p100);
    free(m300);
}

/* ------------------------------------------------------------ the words of a line (round 5d, A1)
 *
 * A line whose command reads options out of its words (--verbose, --full, --explain, --help, --detach, --queue-batch,
 * --tag, trace's --no-weights, the server commands' --user, --project, --add, ...) and has more words after them freed
 * some words twice: those options were taken out of the caller's own list of words, by shifting it, and the caller then
 * freed the list by its old count (`train X --tag a --epochs 1`). Every option of every command, as the commands' help
 * lists them (their option tables: generated, not chosen by hand), in every place on a line (first, in the middle,
 * last, last without its value, twice, as a flag), through nmzc_run_line and through nmzc_split_line + nmzc_run (whose
 * caller's list must not change); the sanitizer build stops at the first word freed twice. */

typedef struct strs {
    char **v;
    int n, cap;
} strs;

static int strs_has(const strs *s, const char *x) {
    int i;
    for (i = 0; i < s->n; i++)
        if (!strcmp(s->v[i], x)) return 1;
    return 0;
}

static void strs_add_n(strs *s, const char *x, size_t len) {
    char *d;
    if (!(d = malloc(len + 1))) abort();
    memcpy(d, x, len);
    d[len] = '\0';
    if (strs_has(s, d)) {
        free(d);
        return;
    }
    if (s->n == s->cap) {
        char **nv = realloc(s->v, (size_t)(s->cap = s->cap ? s->cap * 2 : 16) * sizeof *nv);
        if (!nv) abort();
        s->v = nv;
    }
    s->v[s->n++] = d;
}

static void strs_add(strs *s, const char *x) { strs_add_n(s, x, strlen(x)); }

static void strs_free(strs *s) {
    int i;
    for (i = 0; i < s->n; i++) free(s->v[i]);
    free(s->v);
    memset(s, 0, sizeof *s);
}

/* the options a help text names: --word, --word=, -x */
static void help_options(const char *text, strs *opts) {
    const char *p = text;
    for (; *p; p++) {
        size_t k = 0;
        if (*p != '-' || (p > text && (isalnum((unsigned char)p[-1]) || p[-1] == '-'))) continue;
        if (p[1] == '-' && isalpha((unsigned char)p[2])) {
            k = 2;
            while (isalnum((unsigned char)p[k]) || p[k] == '-') k++;
            if (p[k] == '=') k++;
        } else if (isalpha((unsigned char)p[1]) && !isalnum((unsigned char)p[2]) && p[2] != '-') {
            k = 2;
        }
        if (k) {
            strs_add_n(opts, p, k);
            p += k - 1;
        }
    }
}

/* The commands' forms ("train", "jobs list", "quota set": the usage's words up to the first option or placeholder),
 * each with the options its command's help names */
typedef struct form {
    char *prefix;
    strs opts;
} form;

static int command_forms(tc *t, form **out) {
    strs names = {0};
    form *f = NULL;
    int nf = 0, cap = 0, i;
    const char *p;
    char *help;
    if (run(t, "help") != 0) return 0;
    help = strdup(buf_s(&t->out));
    if (!help) abort();
    for (p = help; *p;) { /* "  train      train on data files" */
        const char *e = strchr(p, '\n');
        size_t len = e ? (size_t)(e - p) : strlen(p), k = 2;
        if (len > 2 && p[0] == ' ' && p[1] == ' ' && (islower((unsigned char)p[2]) || p[2] == '!')) {
            while (k < len && p[k] != ' ') k++;
            strs_add_n(&names, p + 2, k - 2);
        }
        p += len + (e ? 1 : 0);
    }
    free(help);
    for (i = 0; i < names.n; i++) {
        strs opts = {0}, prefixes = {0};
        const char *u;
        int j;
        if (run(t, "help %s", names.v[i]) != 0 && !t->out.n) continue;
        help_options(buf_s(&t->out), &opts);
        u = strstr(buf_s(&t->out), "usage: ");
        if (u) { /* each form of the usage: "jobs list [--state S] ... | jobs show ID ..." */
            const char *end = strchr(u, '\n');
            u += 7;
            while (u && *u && (!end || u < end)) {
                const char *bar = strstr(u, " | "), *stop = bar && (!end || bar < end) ? bar : end ? end : u + strlen(u);
                const char *w = u, *sp;
                size_t plen = 0;
                int words = 0;
                while (w < stop && words < 2) { /* the command, and a word of its own after it (a subcommand) */
                    size_t wl;
                    sp = w;
                    while (sp < stop && *sp != ' ' && *sp != '|') sp++;
                    wl = (size_t)(sp - w);
                    if (!wl || (words && !islower((unsigned char)w[0]))) break;
                    if (words == 0 && (wl != strlen(names.v[i]) || strncmp(w, names.v[i], wl))) break;
                    plen = (size_t)(sp - u);
                    words++;
                    while (sp < stop && *sp != ' ') sp++; /* (cancel|retry|delete: the first) */
                    w = sp + 1;
                }
                if (words) strs_add_n(&prefixes, u, plen);
                u = bar && (!end || bar < end) ? bar + 3 : NULL;
            }
        }
        if (!strs_has(&prefixes, names.v[i])) strs_add(&prefixes, names.v[i]);
        for (j = 0; j < prefixes.n; j++) {
            int k;
            if (nf == cap) {
                form *nfm = realloc(f, (size_t)(cap = cap ? cap * 2 : 32) * sizeof *nfm);
                if (!nfm) abort();
                f = nfm;
            }
            memset(&f[nf], 0, sizeof f[nf]);
            f[nf].prefix = strdup(prefixes.v[j]);
            if (!f[nf].prefix) abort();
            for (k = 0; k < opts.n; k++) strs_add(&f[nf].opts, opts.v[k]);
            nf++;
        }
        strs_free(&opts);
        strs_free(&prefixes);
    }
    strs_free(&names);
    *out = f;
    return nf;
}

/* one line both ways: nmzc_run_line, and its words to nmzc_run (they must be as they were after it) */
static int line_both(tc *t, const char *line) {
    char **w = NULL, **was = NULL;
    const char *err = NULL;
    int n, same = 1, i;
    run(t, "%s", line);
    n = nmzc_split_line(t->ctx, line, &w, &err);
    if (n > 0) {
        if (!(was = malloc((size_t)n * sizeof *was))) abort();
        memcpy(was, w, (size_t)n * sizeof *was);
        buf_clear(&t->out);
        buf_clear(&t->err);
        nmzc_run(t->ctx, n, w);
        for (i = 0; i < n; i++) same &= w[i] == was[i];
        free(was);
    }
    nmzc_free_words(w, n);
    return same;
}

/* every option of every form, every place; global: the options of the command line too (`help options`) */
static int words_all(tc *t, const char *what, int *lines) {
    static const char *const special[] = {"--verbose", "--full", "--explain", "--help", "-h", "--", "--detach", "--tag",
                                          "--queue-batch", "--queue-batch=nmzv", "--no-weights", "--user", "--project",
                                          NULL};
    form *f = NULL;
    strs global = {0};
    int nf = command_forms(t, &f), i, j, k, changed = 0, n_opts = 0;
    char *line;
    if (run(t, "help options") == 0) help_options(buf_s(&t->out), &global);
    if (!(line = malloc(4096))) abort();
    for (i = 0; i < nf; i++) {
        strs all = {0};
        for (k = 0; k < f[i].opts.n; k++) strs_add(&all, f[i].opts.v[k]);
        for (k = 0; special[k]; k++) strs_add(&all, special[k]);
        if (i == 0)
            for (k = 0; k < global.n; k++) strs_add(&all, global.v[k]);
        n_opts += all.n;
        for (j = 0; j < all.n; j++) {
            const char *P = f[i].prefix, *o = all.v[j];
            static const char *const shapes[] = {"%s %s nmzv nmzw nmzw",     "%s nmzw %s nmzv nmzw", "%s nmzw nmzw %s nmzv",
                                                 "%s nmzw nmzw %s",          "%s %s nmzv nmzw %s nmzv nmzw",
                                                 "%s %s nmzw nmzw",          NULL};
            for (k = 0; shapes[k]; k++) {
                if (k == 4) snprintf(line, 4096, shapes[k], P, o, o);
                else snprintf(line, 4096, shapes[k], P, o);
                changed += !line_both(t, line);
                (*lines)++;
            }
        }
        strs_free(&all);
    }
    printf("(%s: %d forms of the commands, %d options in all, %d lines)\n", what, nf, n_opts, *lines);
    CHECK(NULL, nf > 40 && n_opts > 400, "%s: the commands' option tables, from their help (%d forms, %d options)", what, nf,
          n_opts);
    for (i = 0; i < nf; i++) {
        free(f[i].prefix);
        strs_free(&f[i].opts);
    }
    free(f);
    strs_free(&global);
    free(line);
    return changed;
}

static void test_words_local(void) {
    tc t;
    char dir[1100], cwd[4096];
    int lines = 0, changed;
    snprintf(dir, sizeof dir, "%s/words", g_dir);
    mkdir(dir, 0700);
    if (!getcwd(cwd, sizeof cwd)) abort();
    if (chdir(dir)) abort(); /* (what a line writes, it writes here) */
    tc_init(&t, "words, local", dir, 0);
    changed = words_all(&t, "words, local", &lines);
    CHECK(NULL, changed == 0, "words, local: nmzc_run leaves its caller's words as they were (%d lines changed them)",
          changed);
    CHECK(NULL, lines > 2000, "words, local: every option in every place ran, no word freed twice (%d lines)", lines);
    { /* (round 5d) the steps of a schedule are the library's lists since its 2.3.0: a set that fails puts the stored
       * ones back (a copy of its own, not one by value of lists the net gives back), and a run's --lr-steps of 40
       * steps, past the old 16, are freed with its options (the sanitizer build tells a leak) */
        char steps[1024];
        int k, n = 0;
        for (k = 0; k < 39; k++) n += snprintf(steps + n, sizeof steps - (size_t)n, "%.4fx1,", 0.1 - k * 0.002);
        snprintf(steps + n, sizeof steps - (size_t)n, "0.0011");
        CHECK(&t, run(&t, "new 2 4 1 --name lrs --seed 1") == 0, "a model for the steps");
        CHECK(&t, run(&t, "set lr-steps 0.1x2,0.01") == 0, "set lr-steps (%s)", buf_s(&t.err));
        CHECK(&t, run(&t, "set lr-steps 0.2x1,0.02 optimizer nothing") != 0, "a set that fails (%s)", buf_s(&t.err));
        CHECK(&t, run(&t, "train %s --epochs 3 --verbose", g_xor) == 0 && has(&t.out, "rate steps 0.1 x2, 0.01"),
              "the stored steps after the undo, as they were (%s)", buf_s(&t.out));
        CHECK(&t, run(&t, "train %s --epochs 2 --verbose --lr-steps %s", g_xor, steps) == 0 && has(&t.out, ", 0.0011") &&
                      has(&t.out, "rate steps 0.1 x1, 0.098 x1"),
              "a run of 40 steps, its line whole (%s)", buf_s(&t.err));
        CHECK(&t, run(&t, "trace 0 1 -t 1 --lr-steps %s", steps) == 0 && run(&t, "step 0 1 -t 1 --lr-steps %s", steps) == 0,
              "trace and step with 40 steps (%s)", buf_s(&t.err));
        CHECK(&t, run(&t, "set lr-steps %s", steps) == 0 && run(&t, "train %s --epochs 2 --verbose", g_xor) == 0 &&
                      has(&t.out, ", 0.0011") && has(&t.out, "rate steps 0.1 x1, 0.098 x1"),
              "set lr-steps of 40: stored whole, and trained with (%s)", buf_s(&t.err));
    }
    tc_free(&t);
    if (chdir(cwd)) abort();
}

static void test_words_server(void) {
    server s;
    tc t;
    char dir[1100], tok_path[1200], conf[2400], cwd[4096];
    const char *tok = "client-test-words-token-0123456789abcdef";
    int lines = 0, changed;
    memset(&s, 0, sizeof s);
    snprintf(dir, sizeof dir, "%s/words-srv", g_dir);
    mkdir(dir, 0700);
    path_in(tok_path, sizeof tok_path, dir, "tokens.conf");
    snprintf(conf, sizeof conf, "admin admin %s\n", tok);
    write_file(tok_path, conf);
    if (server_start(&s, "words-srv", NULL, NULL)) {
        CHECK(NULL, 0, "the test server did not start (see %s/server.out)", s.dir);
        server_stop(&s);
        return;
    }
    if (!getcwd(cwd, sizeof cwd)) abort();
    if (chdir(dir)) abort();
    tc_init(&t, "words, server", dir, 0);
    snprintf(conf, sizeof conf, "default = srv\n[srv]\nhost = 127.0.0.1:%d\ntoken = %s\nsave = server\ncompress = no\n",
             s.port, tok);
    write_file(t.conf, conf);
    chmod(t.conf, 0600);
    {
        char *argv[] = {"client_test", NULL};
        int shell = 0;
        CHECK(NULL, nmzc_start(t.ctx, 1, argv, &shell) == 0, "words, server: a session on the server");
    }
    changed = words_all(&t, "words, server", &lines);
    CHECK(NULL, changed == 0, "words, server: nmzc_run leaves its caller's words as they were (%d lines changed them)",
          changed);
    CHECK(NULL, lines > 2000, "words, server: every option in every place ran, no word freed twice (%d lines)", lines);
    { /* the line of the report, and the start's own words: nmzc_start leaves them as they were too */
        tc u;
        const char *const av[] = {"client_test", "train", "nmzw.csv", "--tag", "a", "--epochs", "1", "--detach",
                                  "--queue-batch", "b1", "--verbose", NULL};
        const char *was[11];
        int shell = 0, ok = 1;
        memcpy(was, av, sizeof was);
        tc_init(&u, "words, server: the start", dir, 0);
        write_file(u.conf, conf);
        chmod(u.conf, 0600);
        nmzc_start(u.ctx, 11, (char **)av, &shell);
        for (lines = 0; lines < 11; lines++) ok &= av[lines] == was[lines];
        CHECK(NULL, ok, "words, server: nmzc_start leaves its caller's words as they were");
        CHECK(&u, run(&u, "new 2 4 1 --name words-xor") == 0, "words, server: a model (%s)", buf_s(&u.err));
        CHECK(NULL, run(&u, "train nmzw.csv --tag a --epochs 1") != 0 && has(&u.err, "nmzw.csv"),
              "words, server: `train X --tag a --epochs 1` (the report's line) fails for its file alone: %s",
              buf_s(&u.err));
        tc_free(&u);
    }
    tc_free(&t);
    if (chdir(cwd)) abort();
    server_stop(&s);
}

/* ------------------------------------------------------------ one context, two threads (round 5d, A2)
 *
 * A program (Lab) asks how the connection stands (nmzc_link_get, nmzc_session_get, nmzc_has) from one thread while
 * another runs requests on the same context: nmzc_link_get read the connection without a lock, and a reconnection
 * on the other thread (nmzc_disconnect, then a request) freed what it was reading. Here one thread drops the
 * connection and asks again, over and over, while this one reads the link and the session; the sanitizers see a
 * word read after it was freed, or two threads at the same memory. */

typedef struct link_worker {
    tc *t;
    int rounds, failed;
    atomic_int done;
} link_worker;

static void *link_requests(void *arg) {
    link_worker *w = arg;
    int i;
    for (i = 0; i < w->rounds; i++) {
        nmzp_buf b;
        nmzp_mw mw;
        nmzp_val *answer = NULL;
        nmzc_disconnect(w->t->ctx);
        nmzp_buf_init(&b);
        nmzp_mw_init(&mw, &b);
        nmzp_mw_map(&mw);
        nmzp_mw_kstr(&mw, "op", "models.list");
        nmzp_mw_end_map(&mw);
        if (nmzc_ask(w->t->ctx, b.data, b.len, &answer) != 0) w->failed++;
        nmzp_val_free(answer);
        nmzp_buf_free(&b);
        if (i % 3 == 0 && nmzc_has(w->t->ctx, "events") != 1) w->failed++;
        if (i % 5 == 0 && run(w->t, "models list") != 0) w->failed++;
    }
    atomic_store(&w->done, 1);
    return NULL;
}

static void test_link_threads(void) {
    server s;
    tc t;
    pthread_t th;
    link_worker w;
    char dir[1100], tok_path[1200], conf[2400];
    const char *tok = "client-test-link-token-0123456789abcdef";
    long reads = 0, odd = 0, results = 0;
    memset(&s, 0, sizeof s);
    snprintf(dir, sizeof dir, "%s/link-srv", g_dir);
    mkdir(dir, 0700);
    path_in(tok_path, sizeof tok_path, dir, "tokens.conf");
    snprintf(conf, sizeof conf, "admin admin %s\n", tok);
    write_file(tok_path, conf);
    if (server_start(&s, "link-srv", NULL, NULL)) {
        CHECK(NULL, 0, "the test server did not start (see %s/server.out)", s.dir);
        server_stop(&s);
        return;
    }
    tc_init(&t, "link, two threads", dir, 0);
    snprintf(conf, sizeof conf, "default = srv\n[srv]\nhost = 127.0.0.1:%d\ntoken = %s\nsave = server\ncompress = no\n",
             s.port, tok);
    write_file(t.conf, conf);
    chmod(t.conf, 0600);
    {
        char *argv[] = {"client_test", NULL};
        int shell = 0;
        CHECK(&t, nmzc_start(t.ctx, 1, argv, &shell) == 0, "link: a session on the server");
    }
    memset(&w, 0, sizeof w);
    w.t = &t;
    w.rounds = 200;
    pthread_create(&th, NULL, link_requests, &w);
    while (!atomic_load(&w.done)) { /* (the link, the session and the failure, read while the other thread connects,
                                     * asks and disconnects: each the caller's copy, freed here) */
        nmzc_link l;
        nmzc_session ss;
        nmzc_failure f;
        size_t n;
        nmzc_link_get(t.ctx, &l);
        n = strlen(l.server) + strlen(l.server_version) + strlen(l.auth);
        if (l.greeted && strcmp(l.server, "neuromz-server")) odd++;
        nmzc_link_free(&l);
        nmzc_session_get(t.ctx, &ss);
        n += ss.host ? strlen(ss.host) : 0;
        n += ss.server_line ? strlen(ss.server_line) : 0;
        n += ss.model ? strlen(ss.model) : 0;
        if (!ss.remote || n == 0) odd++;
        nmzc_session_free(&ss);
        nmzc_failure_get(t.ctx, &f); /* (round 5d: it read the failure without the lock) */
        if (!f.message || !f.server_message || !f.job || (f.failed && !f.message[0] && !f.server_message[0] && !f.name[0]))
            odd++;
        nmzc_failure_free(&f);
        if (reads % 64 == 0) { /* the last result and its text: copies, made under the lock (they wait for the call) */
            char *r = nmzc_result(t.ctx), *o = nmzc_result_text(t.ctx, NMZC_OUT);
            if (!r || !o) odd++;
            else results += strlen(r) + strlen(o) > 0;
            free(r);
            free(o);
        }
        reads++;
    }
    pthread_join(th, NULL);
    printf("(link: %d rounds of requests, %ld reads of the link, the session and the failure meanwhile, %ld results)\n",
           w.rounds, reads, results);
    CHECK(NULL, w.failed == 0, "link: every request on the other thread worked (%d failed)", w.failed);
    CHECK(NULL, odd == 0 && reads > 0, "link: what the link and the session said was whole and sane (%ld of %ld odd)", odd,
          reads);
    {
        nmzc_link l;
        nmzc_link_get(t.ctx, &l);
        CHECK(&t, l.connected && l.greeted && !strcmp(l.server, "neuromz-server") && l.server_version[0] &&
                      !strcmp(l.auth, "hmac-sha256"),
              "link: afterwards, as it stands (%d %d %s %s %s)", l.connected, l.greeted, l.server, l.server_version, l.auth);
        nmzc_link_free(&l);
    }
    tc_free(&t);
    server_stop(&s);
}

/* (round 5d) the link's, the session's and the failure's texts are the caller's copies: a program that keeps one
 * context for its whole run and asks after every command (Lab) does not make the context grow. Before, each
 * distinct text (a model's file, a server line) was kept in the context until nmzc_destroy. Here 3,000 saves to
 * distinct files of 200-character names, each followed by the three getters, must leave the heap where it was. */
#if defined(__SANITIZE_ADDRESS__)
size_t __sanitizer_get_current_allocated_bytes(void); /* (the sanitizer's own; GCC has no header for it) */
static size_t heap_now(void) { return __sanitizer_get_current_allocated_bytes(); }
#elif defined(__GLIBC__) && (__GLIBC__ > 2 || __GLIBC_MINOR__ >= 33)
#include <malloc.h>
static size_t heap_now(void) {
    struct mallinfo2 mi = mallinfo2();
    return mi.uordblks + mi.hblkhd; /* (the heap's blocks and the mmapped ones) */
}
#else
static size_t heap_now(void) { return 0; } /* (no way to ask here: the check passes, the saves are still checked) */
#endif

static void test_getters_bounded(void) {
    tc t;
    char dir[1100], *pad = repeat_char('p', 200); /* (a file name: 255 bytes at most) */
    size_t before = 0, after;
    int i, saved = 0;
    if (!pad) abort();
    snprintf(dir, sizeof dir, "%s/getters", g_dir);
    mkdir(dir, 0700);
    g_no_run_object = 1; /* (as Lab: the run's steps, kept for --json's object at the end, would grow by design) */
    tc_init(&t, "getters, bounded", dir, 0);
    g_no_run_object = 0;
    CHECK(&t, run(&t, "new 2 2 1 --seed 1") == 0, "a model to save");
    for (i = 0; i < 3200; i++) {
        nmzc_link l;
        nmzc_session ss;
        nmzc_failure f;
        if (i == 200) before = heap_now(); /* (after the first ones: the buffers that grow once have grown) */
        saved += run(&t, "save %s/%s-%04d.nmz", dir, pad, i) == 0;
        nmzc_link_get(t.ctx, &l);
        nmzc_session_get(t.ctx, &ss);
        nmzc_failure_get(t.ctx, &f);
        if (!ss.file || !strstr(ss.file, pad)) saved = -100000;
        nmzc_link_free(&l);
        nmzc_session_free(&ss);
        nmzc_failure_free(&f);
        {
            char *name = malloc(strlen(dir) + 220);
            if (!name) abort();
            sprintf(name, "%s/%s-%04d.nmz", dir, pad, i);
            remove(name);
            free(name);
        }
    }
    after = heap_now();
    printf("(getters: the heap %zu bytes before the 3,000 last saves, %zu after)\n", before, after);
    CHECK(&t, saved == 3200, "3,200 saves to distinct files, the session naming each (%d)", saved);
    CHECK(&t, after < before + 256 * 1024,
          "the heap after 3,000 more distinct files: %zu bytes more (it grew by about 0.7 MB before: each file kept)",
          after > before ? after - before : 0);
    tc_free(&t);
    free(pad);
}

static void test_generate_step(void) {
    tc u;
    char vocab[1200];
    path_in(vocab, sizeof vocab, g_dir, "run.txt");
    write_file(vocab, "the quick brown fox jumps over the lazy dog. the quick brown fox jumps over the lazy dog.\n");
    tc_init(&u, "generate step", g_dir, 0);
    CHECK(&u, run(&u, "new text 16 16:embed 16 29:out --vocab %s --seed 1", vocab) == 0, "a text model");
    CHECK(&u, run(&u, "generate the --seed 3 --length 10") == 0 && u.out.n > 3, "generate writes its text");
    {
        char want[600];
        size_t n = u.out.n;
        while (n > 0 && u.out.p[n - 1] == '\n') n--;
        snprintf(want, sizeof want, "\"text\": \"%.*s\"", (int)n, u.out.p);
        CHECK(&u, strstr(tres(u.ctx), want) != NULL, "the step has the text (%s): %s", want, tres(u.ctx));
    }
    /* chat: a turn that fails is said, and the next prompt goes on (round 4a, item 8) */
    CHECK(&u, run(&u, "new text 16 16:embed 16 29:out --vocab %s --seed 1 --chat-user \"u \" --chat-agent \"a \"", vocab) == 0,
          "a chat model");
    memset(u.turns, 0, sizeof u.turns);
    CHECK(&u, run(&u, "chat --say ZZZ --say the --length 5 --seed 1") == 1 && has(&u.err, "not in the model's vocabulary") &&
                  has(&u.out, "u the\na "),
          "the second prompt after the first failed");
    CHECK(&u, u.turns[2] == 1 && u.turns[0] == 1, "one turn failed, one ended (%d, %d)", u.turns[2], u.turns[0]);
    tc_free(&u);
}

/* --only NAME: the tests whose function's name has NAME, alone (a quicker run while working on one) */
static const char *g_only;
/* ------------------------------------------------------------ round 6a: a text model's units, the counts, devices
 *
 * tokenize, predict TEXT --top N, show vocab --full and vocab remove (asked as a delete is: refused at once when it
 * cannot happen), the BPE rules of `new`, --health-rows and --confusion-max, validation loss per file, `set device`
 * (this computer's), here; and on a server the same through its operations, or refused naming the capability an
 * older server lacks (--server PATH of round 4a's server). */

static void write_words(const char *path, int n) { /* a running text of common words (a BPE learns merges from it) */
    static const char *const w[] = {"the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "and", "then",
                                    "runs", "into", "forest", "where", "trees", "grow", "tall", "under", "bright",
                                    "summer", "skies", "while", "birds", "sing", "their", "songs", "about", "rivers",
                                    "mountains", "valleys", "stones", "flowers", "winter", "comes", "with", "snow"};
    FILE *f = fopen(path, "wb");
    unsigned x = 12345;
    int i;
    if (!f) abort();
    for (i = 0; i < n; i++) {
        x = x * 1103515245u + 12345u;
        fprintf(f, "%s%s", w[(x >> 16) % (sizeof w / sizeof w[0])], i % 12 == 11 ? ".\n" : " ");
    }
    fclose(f);
}

static void test_vocab_local(void) {
    tc t;
    char dir[1100], text[1200], req[1200], v1[1200], v2[1200], tr[1200], first[128];
    snprintf(dir, sizeof dir, "%s/vocab", g_dir);
    mkdir(dir, 0700);
    path_in(text, sizeof text, dir, "words.txt");
    path_in(req, sizeof req, dir, "required.txt");
    write_words(text, 6000);
    write_file(req, "summer skies\n<|sep|>\n");
    tc_init(&t, "vocab, local", dir, 0);
    CHECK(&t, run(&t, "new text 32 16:embed 16 320:out --vocab %s --bpe 320 --required %s --max-repeat 3 --digits 1 "
                      "--seed 1",
                  text, req) == 0,
          "new --bpe with the rules and required tokens (%s)", buf_s(&t.err));
    CHECK(&t, run(&t, "save %s/b.nmz", dir) == 0 && run(&t, "load %s/b.nmz", dir) == 0, "saved and loaded");
    CHECK(&t, run(&t, "tokenize the quick fox <|sep|> 2026") == 0 && has(&t.out, " tokens") && has(&t.out, "<|sep|>") &&
                  strstr(tres(t.ctx), "\"count\": ") && strstr(tres(t.ctx), "\"tokens\": [{\"id\": "),
          "tokenize: each token, its id, the count (%s)", tres(t.ctx));
    CHECK(&t, strstr(tres(t.ctx), "\"text\": \"6\"") != NULL, "--digits 1: each digit its own token (%s)", tres(t.ctx));
    CHECK(&t, run(&t, "predict the quick --top 3") == 0 && has(&t.out, "The 3 most likely next tokens after") &&
                  strstr(tres(t.ctx), "\"top\": 3") && strstr(tres(t.ctx), "\"p\": "),
          "predict TEXT --top 3 (%s)", buf_s(&t.out));
    CHECK(&t, run(&t, "predict the --top 0") != 0 && has(&t.err, "--top takes"), "--top 0: refused");
    CHECK(&t, run(&t, "show vocab --full") == 0 && has(&t.out, "Vocabulary: 320 tokens") && has(&t.out, "max-repeat 3") &&
                  has(&t.out, "required") && has(&t.out, "`vocab remove TOKEN...`") &&
                  strstr(tres(t.ctx), "\"editable\": true") && strstr(tres(t.ctx), "\"merge\": ["),
          "show vocab --full: every token, its merge, the recipe (%s)", buf_s(&t.err));
    { /* the first merged token (id 256), as the listing writes it */
        const char *l = strstr(buf_s(&t.out), "\n      256  ");
        size_t k = 0;
        first[0] = '\0';
        if (l)
            for (l += 12; *l && *l != ' ' && *l != '\n' && k + 1 < sizeof first; l++) first[k++] = *l;
        first[k] = '\0';
        CHECK(&t, first[0] != '\0', "the first merged token: %s", first);
    }
    t.confirm_answer = -1;
    t.confirms = 0;
    CHECK(&t, run(&t, "vocab remove %s --dry-run", first) == 0 && has(&t.out, "Would remove") && t.confirms == 0 &&
                  strstr(tres(t.ctx), "\"dry_run\": true"),
          "vocab remove --dry-run: listed, not asked (%s)", buf_s(&t.out));
    CHECK(&t, run(&t, "vocab remove %s", first) == 1 && t.confirms == 1 && has(&t.err, "nothing removed"),
          "no one to ask: nothing removed (%s)", buf_s(&t.err));
    t.confirm_answer = 0;
    CHECK(&t, run(&t, "vocab remove %s", first) == 1 && strstr(t.confirm_q, "[y/N]") && has(&t.err, "the answer was not yes"),
          "the answer no (%s)", t.confirm_q);
    t.confirm_answer = 1;
    CHECK(&t, run(&t, "vocab remove %s", first) == 0 && has(&t.out, "Removed ") && has(&t.out, "The vocabulary has 320 tokens") &&
                  strstr(tres(t.ctx), "\"added\": ["),
          "the answer yes: removed, refilled to 320 (%s)", buf_s(&t.out));
    CHECK(&t, !strstr(tres(t.ctx), "\"also_gone\"") && !has(&t.out, "Also no longer"),
          "only the listed tokens went: no also_gone (%s)", buf_s(&t.out));
    {
        nmzc_session ss;
        tsess(t.ctx, &ss);
        CHECK(&t, ss.unsaved, "the session's model is changed, not saved");
    }
    CHECK(&t, run(&t, "vocab remove nosuchtoken --yes") == 1 && has(&t.err, "has no token 'nosuchtoken'"),
          "a token the vocabulary lacks");
    CHECK(&t, run(&t, "train %s --epochs 1 --limit 40 --health-rows 8", text) == 0, "train --health-rows 8 (%s)",
          buf_s(&t.err));
    t.confirms = 0;
    CHECK(&t, run(&t, "vocab remove %s --yes", first) == 1 && has(&t.err, "has been trained") && t.confirms == 0,
          "a trained model: refused at once, saying why (%s)", buf_s(&t.err));
    CHECK(&t, run(&t, "show vocab --full") == 0 && has(&t.out, "`vocab remove` is not possible: the model has been trained") &&
                  strstr(tres(t.ctx), "\"editable\": false"),
          "and the listing says so");
    CHECK(&t, run(&t, "new text 32 16:embed 16 96:out --seed 1") == 0 && run(&t, "tokenize héé") == 0 &&
                  has(&t.out, "3 characters") && strstr(tres(t.ctx), "\"unknown\": 2"),
          "a character model: its characters, -1 for those it lacks (%s)", tres(t.ctx));
    CHECK(&t, run(&t, "tokenize 'a\\nb'") == 0 && has(&t.out, "3 characters") && strstr(tres(t.ctx), "\"unknown\": 0"),
          "tokenize reads \\n as a line break, as generate does (round 6c) (%s)", tres(t.ctx));
    CHECK(&t, run(&t, "vocab remove a --yes") == 1 && has(&t.err, "no tokenizer"), "vocab remove on a character model");
    CHECK(&t, run(&t, "predict hel --top 2") == 0 && has(&t.out, "The 2 most likely next characters"), "predict TEXT, characters");
    /* validation loss per file, the counts as options */
    path_in(tr, sizeof tr, dir, "tr.csv");
    path_in(v1, sizeof v1, dir, "v1.csv");
    path_in(v2, sizeof v2, dir, "v2.csv");
    write_file(tr, "a,b,y\n0,0,0\n0,1,1\n1,0,1\n1,1,0\n0,0,0\n0,1,1\n1,0,1\n1,1,0\n");
    write_file(v1, "a,b,y\n0,0,0\n0,1,1\n1,0,1\n1,1,0\n");
    write_file(v2, "a,b,y\n0,0,1\n0,1,0\n");
    CHECK(&t, run(&t, "new 2 4 1 --seed 1") == 0, "a model of numbers");
    CHECK(&t, run(&t, "train %s --val-file %s --val-file %s --epochs 2", tr, v1, v2) == 0 &&
                  has(&t.out, "validation per file") && has(&t.out, "v1.csv") && has(&t.out, "v2.csv") &&
                  strstr(tres(t.ctx), "\"val_losses\": [") && strstr(tres(t.ctx), "\"val_accuracies\": ["),
          "two validation files: each one's loss (%s)", buf_s(&t.out));
    CHECK(&t, run(&t, "new 2 4 3 --loss ce --seed 1") == 0, "a classifier of 3");
    write_file(tr, "a,b,c\n0,0,x\n0,1,y\n1,0,z\n");
    CHECK(&t, run(&t, "test %s", tr) == 0 && has(&t.out, "confusion matrix"), "the matrix by default (%s%s)", buf_s(&t.out),
          buf_s(&t.err));
    CHECK(&t, run(&t, "test %s --confusion-max 2", tr) == 0 && !has(&t.out, "confusion matrix"),
          "--confusion-max 2: no matrix for 3 outputs (%s)", buf_s(&t.out));
    CHECK(&t, run(&t, "test %s --confusion-max 1", tr) == 1 && has(&t.err, "2 or more"), "--confusion-max 1: refused");
    CHECK(&t, run(&t, "train %s --health-rows 0", tr) == 1 && has(&t.err, "--health-rows takes"), "--health-rows 0: refused");
    /* set device here: this computer's */
    CHECK(&t, run(&t, "set device cpu") == 0 && has(&t.out, "Device: cpu") && strstr(tres(t.ctx), "\"machine\": \"local\""),
          "set device locally (%s)", tres(t.ctx));
    CHECK(&t, run(&t, "show device") == 0 && strstr(tres(t.ctx), "\"machine\": \"local\""), "show device locally");
    {
        nmzc_session ss;
        tsess(t.ctx, &ss);
        CHECK(&t, ss.user && !ss.user[0], "the session's user here: \"\" (%s)", ss.user ? ss.user : "(null)");
    }
    tc_free(&t);
}

static void last_job(nmzc_ctx *c, char *out, size_t n) { /* the step's "job" */
    const char *r = tres(c), *j = strstr(r, "\"job\": \"");
    size_t k = 0;
    out[0] = '\0';
    if (!j) return;
    for (j += 8; *j && *j != '"' && k + 1 < n; j++) out[k++] = *j;
    out[k] = '\0';
}

/* the first string value of "KEY" in a JSON text, into out; 1 = found */
static int json_str(const char *json, const char *key, char *out, size_t n) {
    char pat[80];
    const char *p;
    size_t k = 0;
    snprintf(pat, sizeof pat, "\"%s\": \"", key);
    out[0] = '\0';
    if (!json || !(p = strstr(json, pat))) return 0;
    for (p += strlen(pat); *p && *p != '"' && k + 1 < n; p++) out[k++] = *p;
    out[k] = '\0';
    return k > 0;
}

/* the label of the first merged token in a `show vocab --full` listing (a line "ID  LABEL ... = L + R") */
static void first_merged(const char *out, char *dst, size_t n) {
    const char *l = out;
    dst[0] = '\0';
    for (; l && *l; l = strchr(l, '\n') ? strchr(l, '\n') + 1 : NULL) {
        const char *e = strchr(l, '\n'), *p = l, *q;
        size_t k = 0;
        const char *eq = strstr(l, " = ");
        const char *plus = eq ? strstr(eq, " + ") : NULL;
        if (!eq || (e && eq > e) || !plus || (e && plus > e)) continue;
        while (*p == ' ') p++;
        if (*p < '0' || *p > '9') continue;
        while (*p >= '0' && *p <= '9') p++;
        while (*p == ' ') p++;
        for (q = p; *q && *q != ' ' && *q != '\n' && k + 1 < n; q++) dst[k++] = *q;
        dst[k] = '\0';
        return;
    }
}

/* ------------------------------------------------------------ round 6b: a text built one unit at a time
 *
 * generate TEXT --top N: the list, a number a line (read_line), a wrong one asked again, 0, the input's end and a
 * stop (Ctrl-C) end it with the text; the options of a drawn text refused; --json's shape; and nmzc_steps_* (Lab's
 * calls): the same list as predict TEXT --top, a choice, another count, the refusals. Here on a BPE and a character
 * model, and on a server (this build's: the same list as the downloaded model gives here; round 4a's: refused). */

static int json_ids(const char *res, const char *key, int *ids, int max) { /* the "id"s of an array of objects */
    char pat[64];
    const char *p, *end;
    int n = 0;
    snprintf(pat, sizeof pat, "\"%s\": [", key);
    if (!(p = strstr(res, pat))) return -1;
    p += strlen(pat);
    end = strstr(p, "]");
    while (n < max && (p = strstr(p, "\"id\": ")) != NULL && (!end || p < end)) {
        ids[n++] = atoi(p + 6);
        p += 6;
    }
    return n;
}

static void steps_checks(tc *t, const char *what, const char *prime, int tokens) {
    static const char *const lines1[] = {"1", "x", "", "99", "2", "0", NULL};
    static const char *const lines_eof[] = {"1", NULL};
    static const char *const lines0[] = {"0", NULL};
    nmzc_steps *s = NULL;
    const nmzc_unit *c;
    size_t n = 0, tl = 0, k, ni = 0;
    const char *text;
    int pid[8], np = 0, ok = 1;
    nmzc_failure f;
    t->lines = lines1;
    t->next_line = 0;
    memset(t->stoppable_on, 0, sizeof t->stoppable_on);
    memset(t->stoppable_off, 0, sizeof t->stoppable_off);
    CHECK(t, run(t, "generate \"%s\" --top 3", prime) == 0 && has(&t->out, "The text so far: ") &&
                  has(&t->out, "Next (1-3, or 0 to end): ") && has(&t->out, "     1. ") &&
                  has(&t->out, tokens ? "(2 tokens chosen)" : "(2 characters chosen)"),
          "%s: generate --top 3, two chosen, then 0 (%s%s)", what, buf_s(&t->out), buf_s(&t->err));
    CHECK(t, has(&t->err, "'x' is not one of the numbers: type 1 to 3") && has(&t->err, "'99' is not one") &&
                  strstr(tres(t->ctx), "\"notes\": [\"'x' is not one"),
          "%s: a wrong number refused in a sentence and asked again (%s)", what, buf_s(&t->err));
    CHECK(t, t->next_line == 6, "%s: every line read, the empty one asked again (%d)", what, t->next_line);
    CHECK(t, strstr(tres(t->ctx), "\"top\": 3") && strstr(tres(t->ctx), "\"chosen\": [{\"choice\": 1, \"id\": ") &&
                  strstr(tres(t->ctx), "{\"choice\": 2, \"id\": ") && strstr(tres(t->ctx), "\"next\": [{\"id\": ") &&
                  strstr(tres(t->ctx), "\"bytes\": \"") && strstr(tres(t->ctx), "\"ids\": [") &&
                  strstr(tres(t->ctx), tokens ? "\"units\": \"tokens\"" : "\"units\": \"characters\"") &&
                  !strstr(tres(t->ctx), "\"interrupted\""),
          "%s: --json's top, chosen, next, ids, units (%s)", what, tres(t->ctx));
    CHECK(t, t->stoppable_on[NMZC_STOP_CHOICE] == 1 && t->stoppable_off[NMZC_STOP_CHOICE] == 1,
          "%s: the choosing is stoppable (NMZC_STOP_CHOICE)", what);
    t->lines = lines_eof;
    t->next_line = 0;
    CHECK(t, run(t, "generate \"%s\" --top 2", prime) == 0 && has(&t->out, tokens ? "(1 token chosen)" : "(1 character chosen)"),
          "%s: the input's end ends it with the text (%s)", what, buf_s(&t->out));
    t->lines = lines0;
    t->next_line = 0;
    CHECK(t, run(t, "generate \"%s\" --top 2", prime) == 0 && has(&t->out, tokens ? "(0 tokens chosen):\n" : "(0 characters chosen):\n") &&
                  has(&t->out, prime),
          "%s: 0 at once: the prime alone (%s)", what, buf_s(&t->out));
    t->lines = lines1;
    t->next_line = 0;
    t->stop_on_read = 2; /* (Ctrl-C at the second question) */
    CHECK(t, run(t, "generate \"%s\" --top 3", prime) == 0 && has(&t->out, "Stopped (Ctrl-C)") &&
                  has(&t->out, tokens ? "(1 token chosen)" : "(1 character chosen)") &&
                  strstr(tres(t->ctx), "\"interrupted\": true"),
          "%s: a stop ends it with the text so far (%s)", what, buf_s(&t->out));
    t->stop_on_read = 0;
    CHECK(t, run(t, "generate \"%s\" --top 3 --temperature 2", prime) == 1 && has(&t->err, "--temperature does not apply with --top"),
          "%s: --temperature refused with --top (%s)", what, buf_s(&t->err));
    CHECK(t, run(t, "generate \"%s\" --top 3 --length 5", prime) == 1 && has(&t->err, "--length does not apply with --top") &&
                  run(t, "generate \"%s\" --top 3 --seed 1", prime) == 1 && run(t, "generate \"%s\" --top-k 2 --top 3", prime) == 1 &&
                  run(t, "generate \"%s\" --top 3 --stop x", prime) == 1,
          "%s: --length, --seed, --top-k, --stop refused with --top", what);
    CHECK(t, run(t, "generate \"%s\" --top 0", prime) == 1 && has(&t->err, "--top takes any whole number") &&
                  run(t, "generate \"%s\" --top x", prime) == 1 && run(t, "generate \"%s\" --top", prime) == 1,
          "%s: --top 0, x and none refused", what);
    /* the calls for a program: the list predict TEXT --top gives */
    CHECK(t, run(t, "predict %s --top 4", prime) == 0 && (np = json_ids(tres(t->ctx), "next", pid, 8)) == 4,
          "%s: predict TEXT --top 4 (%s)", what, tres(t->ctx));
    CHECK(t, nmzc_steps_start(t->ctx, prime, 4, &s) == 0 && s, "%s: nmzc_steps_start", what);
    if (!s) return;
    c = nmzc_steps_candidates(s, &n);
    for (k = 0; k < n; k++) {
        ok &= c[k].label && c[k].label[0] && c[k].n_bytes > 0 && c[k].p >= 0 && c[k].p <= 1 && (k == 0 || c[k].p <= c[k - 1].p);
        ok &= np == 4 && c[k].id == pid[k];
    }
    CHECK(t, n == 4 && ok, "%s: four candidates, labels, bytes, the likeliest first, predict's list (%zu)", what, n);
    text = nmzc_steps_text(s, &tl);
    CHECK(t, tl == strlen(prime) && !strcmp(text, prime) && nmzc_steps_count(s) == 0 && nmzc_steps_tokens(s) == tokens,
          "%s: the text so far is the prime (%s)", what, text);
    {
        nmzc_unit u = c[1];
        unsigned char b[64];
        size_t bn = u.n_bytes < sizeof b ? u.n_bytes : sizeof b;
        int id = u.id;
        memcpy(b, u.bytes, bn);
        CHECK(t, nmzc_steps_choose(s, id) == 0 && nmzc_steps_count(s) == 1, "%s: the second candidate chosen", what);
        text = nmzc_steps_text(s, &tl);
        CHECK(t, tl == strlen(prime) + bn && !memcmp(text + strlen(prime), b, bn), "%s: its bytes added to the text", what);
        nmzc_steps_ids(s, &ni);
        CHECK(t, ni >= 2 && nmzc_steps_ids(s, &ni)[ni - 1] == id, "%s: its id last of the text's (%zu)", what, ni);
    }
    CHECK(t, nmzc_steps_choose(s, -5) == 1, "%s: an id that is not a candidate: refused", what);
    tfail(t->ctx, &f);
    CHECK(t, f.failed && strstr(f.message, "is not one of the candidates") && nmzc_steps_count(s) == 1,
          "%s: ... said, nothing changed (%s)", what, f.message);
    CHECK(t, nmzc_steps_top(s, 2) == 0 && (nmzc_steps_candidates(s, &n), n == 2), "%s: another count: 2 (%zu)", what, n);
    CHECK(t, nmzc_steps_top(s, 0) == 1 && (nmzc_steps_candidates(s, &n), n == 2), "%s: a count of 0 refused", what);
    CHECK(t, nmzc_steps_top(s, 1000000) == 0 && (nmzc_steps_candidates(s, &n), n > 2 && n < 1000000),
          "%s: a count past the vocabulary: all of it (%zu)", what, n);
    nmzc_steps_end(s);
    nmzc_steps_end(NULL);
}

static void test_steps_local(void) {
    static const char *const lines[] = {"1", "0", NULL};
    tc t;
    char dir[1100], text[1200], names[1200];
    nmzc_steps *s = NULL;
    snprintf(dir, sizeof dir, "%s/steps", g_dir);
    mkdir(dir, 0700);
    path_in(text, sizeof text, dir, "words.txt");
    path_in(names, sizeof names, dir, "names.txt");
    write_words(text, 6000);
    write_file(names, "anna\nbob\ncarl\ndave\nemma\nfrank\n");
    tc_init(&t, "steps, local", dir, 0);
    CHECK(&t, run(&t, "generate the --top 3") == 1 && has(&t.err, "no model"), "no model: refused (%s)", buf_s(&t.err));
    CHECK(&t, nmzc_steps_start(t.ctx, "the", 3, &s) == 1 && !s && nmzc_steps_is_stale(NULL) == 0,
          "no model: nmzc_steps_start refused");
    CHECK(&t, run(&t, "new text 32 16:embed 16 320:out --vocab %s --bpe 320 --seed 1", text) == 0, "a BPE model (%s)",
          buf_s(&t.err));
    steps_checks(&t, "BPE", "the quick", 1);
    { /* (round 6b) the byte token 0x00: the text holds it whole, and --json writes it as \u0000 */
        nmzc_steps *z = NULL;
        const nmzc_unit *c = NULL;
        size_t n = 0, k, len = 0;
        long zi = -1;
        char num[32];
        const char *zl[3];
        CHECK(&t, nmzc_steps_start(t.ctx, "the", 1000000000000LL, &z) == 0 && (c = nmzc_steps_candidates(z, &n)) && n == 320,
              "--top past the vocabulary: every unit listed (%zu)", n);
        for (k = 0; c && k < n; k++)
            if (c[k].n_bytes == 1 && c[k].bytes[0] == 0) zi = (long)k;
        CHECK(&t, zi >= 0 && nmzc_steps_choose(z, c[zi].id) == 0 && memcmp(nmzc_steps_text(z, &len), "the\0", 4) == 0 &&
                      len == 4,
              "the byte 0x00 chosen: the text holds it (%zu bytes)", len);
        nmzc_steps_end(z);
        snprintf(num, sizeof num, "%ld", zi + 1);
        zl[0] = num;
        zl[1] = "0";
        zl[2] = NULL;
        t.lines = zl;
        t.next_line = 0;
        CHECK(&t, run(&t, "generate the --top 1000000000000") == 0 && strstr(tres(t.ctx), "\"text\": \"the\\u0000\"") &&
                      strstr(tres(t.ctx), "\"top\": 1000000000000"),
              "... and the step's text has it as \\u0000 (%s)", tres(t.ctx));
        t.lines = NULL;
        CHECK(&t, run(&t, "predict the --top 3000000000") == 0 && strstr(tres(t.ctx), "\"top\": 3000000000"),
              "predict --top past 2^31: the JSON's top as asked");
    }
    CHECK(&t, run(&t, "new text 32 16:embed 16 14:out --vocab %s --seed 1", names) == 0, "a character model (%s)", buf_s(&t.err));
    steps_checks(&t, "characters", "an", 0);
    CHECK(&t, run(&t, "generate zq --top 3") == 1 && has(&t.err, "not in the model's vocabulary"),
          "a character the model lacks: the library's sentence (%s)", buf_s(&t.err));
    t.lines = lines;
    t.next_line = 0;
    CHECK(&t, run(&t, "generate --top 2") == 0 && strstr(tres(t.ctx), "\"prime\": \"\"") &&
                  strstr(tres(t.ctx), "\"chosen\": [{\"choice\": 1"),
          "no text: it begins after the end of a text (%s)", tres(t.ctx));
    CHECK(&t, nmzc_steps_start(t.ctx, NULL, 2, &s) == 0 && nmzc_steps_text(s, NULL)[0] == '\0' &&
                  (nmzc_steps_ids(s, NULL), 1),
          "nmzc_steps_start with no prime");
    {
        size_t ni = 9;
        nmzc_steps_ids(s, &ni);
        CHECK(&t, ni == 0, "... the text has no ids yet (%zu)", ni);
    }
    CHECK(&t, s && !nmzc_steps_is_stale(s), "not stale while the model is the one it began with");
    CHECK(&t, s && run(&t, "new 2 4 1 --seed 1") == 0 && nmzc_steps_choose(s, nmzc_steps_candidates(s, NULL)[0].id) == 1,
          "the session's model changed: the next choice refused");
    CHECK(&t, nmzc_steps_is_stale(s) == 1 && nmzc_steps_top(s, 3) == 1 && nmzc_steps_is_stale(s) == 1,
          "... stale (nmzc_steps_is_stale), and every later call refused");
    {
        nmzc_failure f;
        tfail(t.ctx, &f);
        CHECK(&t, strstr(f.message, "no longer the one this text began with") != NULL, "... saying so (%s)", f.message);
    }
    nmzc_steps_end(s);
    CHECK(&t, run(&t, "generate --top 3") == 1 && has(&t.err, "needs a text model"), "a model of numbers: refused (%s)",
          buf_s(&t.err));
    tc_free(&t);
}

/* ------------------------------------------------------------ (round 6c) the network explorer */

static int same_floats(const float *a, const float *b, size_t n) {
    size_t k;
    for (k = 0; k < n; k++)
        if (memcmp(&a[k], &b[k], sizeof *a)) return 0;
    return 1;
}

/* the checks of a text model's walk (here, or on a server), against a walk through its file here (ref, or NULL) */
static void explore_checks(tc *t, const char *what, nmzc_explore *e, nmzc_explore *ref) {
    int n = nmzc_explore_stage_count(e), s, dense = -1, one = -1, ffn = -1, k, unique = 1, same = 1;
    nmzc_stage st, st2;
    nmzc_failure f;
    float w[64 * 64], b[64], w2[64 * 64], b2[64];
    CHECK(t, n > 8 && nmzc_explore_stage(e, 0, &st) == 0 && st.links == NMZC_LINKS_TABLE && st.source == -1 &&
                  st.inputs == 14 && st.units == 16 && !st.has_bias && st.has_values,
          "%s: the stages, the first an embedding of the vocabulary (%d stages)", what, n);
    CHECK(t, nmzc_explore_stage(e, n, &st) == 1 && nmzc_explore_stage(e, -1, &st) == 1 && nmzc_explore_stage(NULL, 0, &st) == 1,
          "%s: no stage past the last", what);
    for (s = 0; s < n; s++) {
        nmzc_explore_stage(e, s, &st);
        if (st.links == NMZC_LINKS_DENSE && dense < 0 && st.has_bias) dense = s;
        if (st.links == NMZC_LINKS_ONE_TO_ONE && one < 0) one = s;
        if (strstr(st.name, "ffn hidden") && ffn < 0) ffn = s;
        for (k = 0; k < s; k++) {
            nmzc_explore_stage(e, k, &st2);
            unique &= strcmp(st.name, st2.name) != 0;
        }
        if (ref) {
            nmzc_explore_stage(ref, s, &st2);
            same &= !strcmp(st.name, st2.name) && st.layer == st2.layer && st.source == st2.source && st.units == st2.units &&
                    st.inputs == st2.inputs && st.links == st2.links && st.kernel == st2.kernel &&
                    st.has_bias == st2.has_bias && st.has_values == st2.has_values &&
                    !st.activation == !st2.activation && (!st.activation || !strcmp(st.activation, st2.activation));
        }
    }
    CHECK(t, unique && dense > 0 && one > 0 && ffn > 0, "%s: names unique; dense, one-to-one and ffn stages (%d %d %d)", what,
          dense, one, ffn);
    if (ref) CHECK(t, same && nmzc_explore_stage_count(ref) == n, "%s: the same stages as the file's here", what);
    if (dense < 0 || one < 0 || ffn < 0) return;
    nmzc_explore_stage(e, dense, &st);
    CHECK(t, nmzc_explore_weights(e, dense, 2, 3, 1, 5, w, b) == 0, "%s: a dense slice: neurons 2-4, inputs 1-5", what);
    if (ref)
        CHECK(t, nmzc_explore_weights(ref, dense, 2, 3, 1, 5, w2, b2) == 0 && same_floats(w, w2, 15) && same_floats(b, b2, 3),
              "%s: ... the numbers of the file's slice here, bit for bit", what);
    {
        float all[16 * 16];
        int ok = nmzc_explore_weights(e, dense, 0, st.units, 0, st.inputs, all, NULL) == 0, j, i;
        for (j = 0; ok && j < 3; j++)
            for (i = 0; i < 5; i++) ok &= !memcmp(&all[(2 + j) * st.inputs + 1 + i], &w[j * 5 + i], sizeof(float));
        CHECK(t, st.units <= 16 && st.inputs <= 16 && ok, "%s: the slice is its place in the whole stage", what);
    }
    CHECK(t, nmzc_explore_weights(e, dense, 0, 2, 0, 0, NULL, b) == 0, "%s: the biases alone", what);
    CHECK(t, nmzc_explore_weights(e, one, 1, 4, 1, 4, w, b) == 0, "%s: a one-to-one slice (its gains and biases)", what);
    CHECK(t, nmzc_explore_weights(e, dense, 0, st.units + 1, 0, 1, w, b) == 1 && !nmzc_explore_is_stale(e),
          "%s: a range past its neurons: refused, not stale", what);
    tfail(t->ctx, &f);
    CHECK(t, f.failed && f.message[0] && !strstr(f.message, "error:"), "%s: ... in a sentence (%s)", what, f.message);
    CHECK(t, nmzc_explore_weights(e, n + 3, 0, 1, 0, 1, w, b) == 1, "%s: no such stage: refused", what);
    { /* the values of a text: labels, the last position, A = gelu(Z) of the ffn */
        float in[64], z[64], a[64], in2[64], z2[64], a2[64];
        nmzc_stage_ask ask[2];
        size_t nl = 0;
        const char *const *lb;
        nmzc_explore_stage(e, ffn, &st);
        memset(ask, 0, sizeof ask);
        ask[0].stage = ffn, ask[0].from = 0, ask[0].count = 8, ask[0].input = in, ask[0].z = z, ask[0].a = a;
        ask[1].stage = 0, ask[1].from = 2, ask[1].count = 3, ask[1].z = z2;
        CHECK(t, nmzc_explore_values(e, "an\n", 3, -1, ask, 2) == 0, "%s: the values of a text at its last token", what);
        lb = nmzc_explore_labels(e, &nl);
        CHECK(t, nl == 3 && lb && !strcmp(lb[0], "a") && !strcmp(lb[1], "n") && nmzc_explore_pos(e) == 2,
              "%s: its tokens and the position read (%zu, %lld)", what, nl, (long long)nmzc_explore_pos(e));
        {
            int ok = st.activation && !strcmp(st.activation, "gelu"), j;
            for (j = 0; ok && j < 8; j++) {
                double g = 0.5 * z[j] * (1 + erf(z[j] / sqrt(2.0)));
                ok = fabs(g - a[j]) < 1e-4 + 1e-3 * fabs(g);
            }
            CHECK(t, ok, "%s: A = gelu(Z) at the ffn (%s)", what, st.activation ? st.activation : "none");
        }
        if (ref) {
            memset(ask, 0, sizeof ask);
            ask[0].stage = ffn, ask[0].from = 0, ask[0].count = 8, ask[0].input = in2, ask[0].z = a2;
            CHECK(t, nmzc_explore_values(ref, "an\n", 3, -1, ask, 1) == 0 && same_floats(in, in2, 8) &&
                          fabs(a2[3] - z[3]) < 1e-5,
                  "%s: ... the numbers of the file's pass here", what);
        }
        memset(ask, 0, sizeof ask);
        ask[0].stage = ffn, ask[0].from = 0, ask[0].count = 2, ask[0].a = a;
        CHECK(t, nmzc_explore_values(e, "an", 2, 0, ask, 1) == 0 && nmzc_explore_pos(e) == 0 &&
                      (nmzc_explore_labels(e, &nl), nl == 2),
              "%s: at position 0 (%zu tokens)", what, nl);
        CHECK(t, nmzc_explore_values(e, "an", 2, 7, ask, 1) == 1 && !nmzc_explore_is_stale(e),
              "%s: a position past the text: refused, not stale", what);
        tfail(t->ctx, &f);
        CHECK(t, strstr(f.message, "position") != NULL, "%s: ... saying so (%s)", what, f.message);
        CHECK(t, nmzc_explore_values(e, "", 0, -1, ask, 1) == 0 && (nmzc_explore_labels(e, &nl), nl == 1),
              "%s: an empty text begins after the end of a text (%zu)", what, nl);
        CHECK(t, nmzc_explore_values(e, "zq", 2, -1, ask, 1) == 1, "%s: a character the model lacks: refused", what);
        { /* (round 6c) a walk that may keep nothing loads the file's net for each pass, and gives the same numbers */
            float k1[2], k2[2];
            memset(ask, 0, sizeof ask);
            ask[0].stage = ffn, ask[0].from = 0, ask[0].count = 2, ask[0].a = k1;
            nmzc_explore_keep(e, 0);
            CHECK(t, nmzc_explore_values(e, "an", 2, -1, ask, 1) == 0, "%s: keep 0: a pass", what);
            ask[0].a = k2;
            CHECK(t, nmzc_explore_values(e, "an", 2, -1, ask, 1) == 0 && same_floats(k1, k2, 2),
                  "%s: keep 0: the next pass, the same numbers", what);
            nmzc_explore_keep(e, -1);
        }
    }
}

static void test_explore_local(void) {
    tc t;
    char dir[1100], names[1200], file[1200], file2[1200];
    nmzc_explore *e = NULL, *fe = NULL;
    nmzc_failure f;
    size_t n = 9;
    char *u;
    u = nmzc_text_unescape("a\\nb\\\\c\\td", &n); /* (the CLI's reading: \n and \\, any other backslash stays) */
    CHECK(NULL, u && n == 8 && !memcmp(u, "a\nb\\c\\td", 9), "nmzc_text_unescape: \\n, \\\\, \\t stays (%s)", u ? u : "");
    nmzc_free(u);
    u = nmzc_text_unescape(NULL, &n);
    CHECK(NULL, u && n == 0 && !u[0], "nmzc_text_unescape(NULL): an empty text");
    nmzc_free(u);
    nmzc_free(NULL);
    snprintf(dir, sizeof dir, "%s/explore", g_dir);
    mkdir(dir, 0700);
    path_in(names, sizeof names, dir, "names.txt");
    path_in(file, sizeof file, dir, "ex.nmz");
    path_in(file2, sizeof file2, dir, "ex2.nmz");
    write_file(names, "anna\nbob\ncarl\ndave\nemma\nfrank\nanna\nbob\ncarl\ndave\nemma\nfrank\nanna\nbob\ncarl\n"
                      "dave\nemma\nfrank\nanna\nbob\ncarl\ndave\nemma\nfrank\nanna\nbob\ncarl\ndave\nemma\nfrank\n");
    tc_init(&t, "explore, local", dir, 0);
    CHECK(&t, nmzc_explore_open(t.ctx, &e) == 1 && !e, "no model: nmzc_explore_open refused");
    tfail(t.ctx, &f);
    CHECK(&t, strstr(f.message, "no model") != NULL, "... saying so (%s)", f.message);
    CHECK(&t, run(&t, "show stages") == 1 && has(&t.err, "no model"), "show stages: no model (%s)", buf_s(&t.err));
    CHECK(&t, nmzc_explore_open_file(t.ctx, file, &e) == 1 && !e, "no such file: refused");
    CHECK(&t, run(&t, "new text 32 16:embed 16 14:out --vocab %s --seed 1", names) == 0 && run(&t, "save %s", file) == 0,
          "a Transformer of characters, saved (%s)", buf_s(&t.err));
    CHECK(&t, nmzc_explore_open(t.ctx, &e) == 0 && e && !nmzc_explore_is_stale(e), "nmzc_explore_open: the session's model");
    CHECK(&t, nmzc_explore_open_file(t.ctx, file, &fe) == 0 && fe, "nmzc_explore_open_file: its file, slice by slice");
    if (e) explore_checks(&t, "here", e, fe);
    if (fe) explore_checks(&t, "its file", fe, NULL);
    /* the CLI's views */
    CHECK(&t, run(&t, "show stages") == 0 && has(&t.out, "layer 1 · embedding") && has(&t.out, "block 1 · ffn hidden") &&
                  strstr(tres(t.ctx), "\"stages\": [{\"stage\": 1, \"name\": \"layer 1 · embedding\", \"layer\": 0, \"source\": 0"),
          "show stages (%s)", buf_s(&t.out));
    CHECK(&t, run(&t, "show weights --stage 1 --units 2-3 --tokens 0-4") == 0 && has(&t.out, "neurons 2-3 of 16, tokens 0-4") &&
                  strstr(tres(t.ctx), "\"links\": \"table\"") && strstr(tres(t.ctx), "\"tokens\": [0, 4]") &&
                  strstr(tres(t.ctx), "\"weights\": [["),
          "show weights --stage 1 --tokens (%s%s)", buf_s(&t.out), buf_s(&t.err));
    CHECK(&t, run(&t, "show weights --stage 1 --inputs 1-2") == 1 && has(&t.err, "give --tokens"),
          "--inputs of an embedding: refused, --tokens named (%s)", buf_s(&t.err));
    CHECK(&t, run(&t, "show weights --stage 'block 1 . ffn hidden' --units 1 --inputs 3-4") == 0 &&
                  has(&t.out, "neurons 1-1 of 64, inputs 3-4 of 16") && strstr(tres(t.ctx), "\"bias\": ["),
          "a stage by its name, the dot typed as . (%s%s)", buf_s(&t.out), buf_s(&t.err));
    CHECK(&t, run(&t, "show weights --stage 0") == 1 && has(&t.err, "stages 1 to") &&
                  run(&t, "show weights --stage 3 --units 5-2") == 1 && has(&t.err, "give a range A-B"),
          "stage 0 and a backward range: refused (%s)", buf_s(&t.err));
    CHECK(&t, run(&t, "show values --text an\\n --stage 'block 1 · ffn hidden' --units 1-4") == 0 &&
                  has(&t.out, "The text in 3 tokens: a n ⏎") && has(&t.out, "at position 2 (from 0): ⏎") &&
                  strstr(tres(t.ctx), "\"text\": \"an\\n\"") && strstr(tres(t.ctx), "\"units\": [1, 4], \"input\": ["),
          "show values --text (\\n read as a line break) (%s%s)", buf_s(&t.out), buf_s(&t.err));
    CHECK(&t, run(&t, "show values --text an --pos 0 --stage 3 --file %s", file) == 0 && has(&t.out, "at position 0"),
          "show values --file (%s)", buf_s(&t.err));
    CHECK(&t, run(&t, "show values --stage 3") == 1 && has(&t.err, "needs the text"), "show values without a text: refused");
    CHECK(&t, run(&t, "show stages --units 1") == 1 && run(&t, "show weights --stage 2 --text a") == 1,
          "options of another view: refused");
    /* stale: the model trained here, its file written again */
    CHECK(&t, e && run(&t, "train %s --epochs 1", names) == 0, "the session's model trained (%s)", buf_s(&t.err));
    if (e) {
        float w[4];
        CHECK(&t, nmzc_explore_weights(e, 0, 0, 1, 0, 1, w, NULL) == 1 && nmzc_explore_is_stale(e) == 1,
              "after training: the walk begun before is stale");
        tfail(t.ctx, &f);
        CHECK(&t, strstr(f.message, "changed since its network was opened") != NULL, "... saying so (%s)", f.message);
        CHECK(&t, nmzc_explore_stage_count(e) > 0, "... its stages still readable");
    }
    nmzc_explore_close(e);
    CHECK(&t, nmzc_explore_open(t.ctx, &e) == 0 && e && run(&t, "load %s", file) == 0 &&
                  nmzc_explore_values(e, "a", 1, -1, NULL, 0) == 1 && nmzc_explore_is_stale(e),
          "load: stale too");
    nmzc_explore_close(e);
    e = NULL;
    if (fe) {
        float w[4];
        sleep_ms(20);
        CHECK(&t, run(&t, "save %s", file2) == 0 && rename(file2, file) == 0 &&
                      nmzc_explore_weights(fe, 0, 0, 1, 0, 1, w, NULL) == 1 && nmzc_explore_is_stale(fe),
              "its file written again: the file's walk is stale");
    }
    nmzc_explore_close(fe);
    fe = NULL;
    /* a model of numbers: values with a sample's numbers */
    CHECK(&t, run(&t, "new 4 8:relu 3:softmax --loss ce --seed 1") == 0 && nmzc_explore_open(t.ctx, &e) == 0 && e,
          "a model of numbers: opened");
    if (e) {
        float x[4] = {1, 2, 3, 4}, z[8], a[8];
        nmzc_stage_ask ask;
        nmzc_stage st;
        int ok;
        memset(&ask, 0, sizeof ask);
        ask.stage = 0, ask.count = 8, ask.z = z, ask.a = a;
        CHECK(&t, nmzc_explore_stage_count(e) == 2 && nmzc_explore_stage(e, 0, &st) == 0 && st.links == NMZC_LINKS_DENSE &&
                      st.inputs == 4 && st.activation && !strcmp(st.activation, "relu"),
              "two stages, the first dense + relu of the 4 inputs");
        ok = nmzc_explore_values_inputs(e, x, 4, 0, &ask, 1) == 0;
        for (n = 0; ok && n < 8; n++) ok = a[n] == (z[n] > 0 ? z[n] : 0);
        CHECK(&t, ok, "nmzc_explore_values_inputs: A = relu(Z)");
        CHECK(&t, nmzc_explore_values(e, "ab", 2, -1, &ask, 1) == 1, "a text to a model of numbers: refused");
        tfail(t.ctx, &f);
        CHECK(&t, strstr(f.message, "does not read text") != NULL, "... saying so (%s)", f.message);
        CHECK(&t, nmzc_explore_values_inputs(e, x, 3, 0, &ask, 1) == 1, "3 numbers to a model of 4: refused");
    }
    CHECK(&t, run(&t, "show values 1 2 3 4 --stage 2") == 0 && has(&t.out, "The sample's 4 numbers") &&
                  strstr(tres(t.ctx), "\"inputs\": [1, 2, 3, 4]"),
          "show values X1 ... Xn (%s%s)", buf_s(&t.out), buf_s(&t.err));
    nmzc_explore_close(e);
    nmzc_explore_close(NULL);
    tc_free(&t);
}

/* (round 6c) a byte 0x00 in a server job's sample (printed whole, kept across a restart of the server) and in chat's
 * history on a server (the next turn's prompt has the whole answer) */
static void nul_conf(tc *t, int port, const char *tok) {
    char conf[600];
    snprintf(conf, sizeof conf, "default = srv\n[srv]\nhost = 127.0.0.1:%d\ntoken = %s\nsave = server\n", port, tok);
    write_file(t->conf, conf);
    chmod(t->conf, 0600);
}

static int g_nul_old; /* the server is older than round 6c: it cuts a job's sample at a 0x00 itself */
static int out_has_nul_after(const buf *b, const char *s) {
    const char *p = strstr(buf_s(b), s); /* (strstr stops at the first 0x00: s comes before it) */
    return p && (g_nul_old || memchr(p, '\0', b->n - (size_t)(p - b->p)) != NULL);
}

static size_t nuls_in(const buf *b) { /* the 0x00 bytes of all the output */
    size_t i, n = 0;
    for (i = 0; i < b->n; i++) n += b->p[i] == '\0';
    return n;
}

static void test_nul_server(void) {
    server s;
    tc t;
    char dir[1100], tok_path[1200], vocab[1200], port_file[1200];
    const char *tok = "client-test-r6c-nul-0123456789abcdef";
    FILE *f;
    int k, old;
    memset(&s, 0, sizeof s);
    snprintf(dir, sizeof dir, "%s/r6c-nul", g_dir);
    mkdir(dir, 0700);
    path_in(tok_path, sizeof tok_path, dir, "tokens.conf");
    {
        char line[200];
        snprintf(line, sizeof line, "admin admin %s\n", tok);
        write_file(tok_path, line);
    }
    path_in(vocab, sizeof vocab, dir, "nul2.txt");
    f = fopen(vocab, "wb");
    for (k = 0; f && k < 10; k++) fwrite("a\0b\nU:A:\n", 1, 9, f);
    if (f) fclose(f);
    if (server_start(&s, "r6c-nul", NULL, NULL)) {
        CHECK(NULL, 0, "the test server did not start (see %s/server.out)", s.dir);
        server_stop(&s);
        return;
    }
    tc_init(&t, "0x00, server", dir, 0);
    nul_conf(&t, s.port, tok);
    CHECK(&t, run(&t, "new text 64 8:embed 8 7:out --vocab %s --seed 1 --name nulm", vocab) == 0,
          "a model whose vocabulary has the byte 0x00, on the server (%s)", buf_s(&t.err));
    old = g_nul_old = nmzc_has(t.ctx, "explore") != 1;
    if (old) printf("(0x00, server: an older server, which cuts a job's sample there itself: the sample is not checked)\n");
    CHECK(&t, run(&t, "load nulm") == 0 && run(&t, "train %s --epochs 1 --sample a --sample-length 30", vocab) == 0 &&
                  out_has_nul_after(&t.out, "sample after epoch 1: a"),
          "train --sample on the server: the sample printed whole, its 0x00 too (%s%s)", buf_s(&t.out), buf_s(&t.err));
    CHECK(&t, run(&t, "jobs show j1") == 0 && out_has_nul_after(&t.out, "sample after epoch 1: a"),
          "jobs show: the sample whole (%s)", buf_s(&t.err));
    CHECK(&t, run(&t, "set chat-user U: chat-agent A:") == 0 &&
                  run(&t, "chat --say a --say b --length 10 --temperature 3 --seed 1") == 0,
          "chat on the server (%s)", buf_s(&t.err));
    {
        const char *r = tres(t.ctx), *a = strstr(r, "\"agent\": \""), *z = a ? strstr(a, "\\u0000") : NULL;
        const char *c2 = strstr(r, "\"cached\": "), *c3 = c2 ? strstr(c2 + 1, "\"cached\": ") : NULL;
        long cached = c3 ? strtol(c3 + 10, NULL, 10) : -1;
        /* (the history U:a\nA:ANSWER\nU:b\nA:: all of the answer before its 0x00 is 6 + that many; a 6c server caches
         * the prompt whole, past the 0x00; an older one reads the prompt as a C string, cut there) */
        long before = a && z ? (long)strlen("U:a\nA:") + (long)(z - (a + 10)) : -1; /* (no other escape before it) */
        if (a && z)
            CHECK(&t, old ? cached >= 0 : cached > before + 1,
                  "chat's history on the server: the answer whole, past its 0x00 (cached %ld, the bytes before it %ld)",
                  cached, before);
        else
            printf("(0x00, server: the first answer has no 0x00 here: %s)\n", r);
    }
    { /* (round 6d) generate --new-only on the server: an item with a 0x00 in it is known by all of its bytes */
        char items[1200];
        FILE *g;
        path_in(items, sizeof items, dir, "nulitems.txt");
        g = fopen(items, "wb");
        for (k = 0; g && k < 40; k++) fwrite("a\0b\nb\0a\n", 1, 8, g);
        if (g) fclose(g);
        CHECK(&t, run(&t, "new text 16 16:embed 32:lstm 4:out --vocab %s --items --length 8 --seed 1 --name nuli", items) == 0 &&
                      run(&t, "load nuli") == 0 && run(&t, "train %s --epochs 30 --lr 0.02", items) == 0,
              "a model of items with a 0x00 in them, trained on the server (%s)", buf_s(&t.err));
        CHECK(&t, run(&t, "generate --count 2 --temperature 0.2 --seed 1 --data %s", items) == 0 &&
                      (old || nuls_in(&t.out) == 2),
              "its items, printed whole: the 0x00 too (%s%s)", buf_s(&t.out), buf_s(&t.err));
        {
            const char *r = tres(t.ctx);
            int known = strstr(r, "\"text\": \"a\\u0000b\", \"known\": true") || strstr(r, "\"text\": \"b\\u0000a\", \"known\": true");
            if (!old)
                CHECK(&t, known, "an item of the training data with a 0x00 in it: known, by all of its bytes (%s)", r);
        }
        CHECK(&t, run(&t, "generate --count 2 --temperature 0.2 --seed 1 --new-only --data %s", items) == 0 &&
                      (old || (!strstr(tres(t.ctx), "\"text\": \"a\\u0000b\"") && !strstr(tres(t.ctx), "\"text\": \"b\\u0000a\""))),
              "generate --new-only on the server: the training items with a 0x00 left out (%s)", tres(t.ctx));
    }
    tc_free(&t);
    server_stop(&s);
    /* the server again, on the same folders: the job's sample as it was */
    path_in(port_file, sizeof port_file, s.dir, "port");
    unlink(port_file);
    s.port = 0;
    if (server_start(&s, "r6c-nul", NULL, NULL)) {
        CHECK(NULL, 0, "the test server did not start again (see %s/server.out)", s.dir);
        server_stop(&s);
        return;
    }
    tc_init(&t, "0x00, server again", dir, 0);
    nul_conf(&t, s.port, tok);
    CHECK(&t, run(&t, "jobs show j1") == 0 && out_has_nul_after(&t.out, "sample after epoch 1: a"),
          "after a restart of the server: the job's sample whole, its 0x00 too (%s%s)", buf_s(&t.out), buf_s(&t.err));
    CHECK(&t, old || strstr(tres(t.ctx), "\\u0000") != NULL,
          "... and in --json, as \\u0000");
    tc_free(&t);
    server_stop(&s);
}

/* ------------------------------------------------------------ (round 6d) collections, search, --collection */

/* a text file of n lines, each a sentence or two (its name in path) */
static void notes_file(const char *path, int n) {
    FILE *f = fopen(path, "wb");
    int i;
    for (i = 0; f && i < n; i++)
        fprintf(f, "Line %d of the notes. The cat sat on mat %d, and the dog ran %d miles away.\n", i, i, i % 7);
    if (f) fclose(f);
}

/* the count after KEY in the last result (-1: none) */
static long long res_int(nmzc_ctx *c, const char *key) {
    const char *r = tres(c), *p = strstr(r, key);
    return p ? strtoll(p + strlen(key), NULL, 10) : -1;
}

static void test_collections_local(void) {
    tc t;
    char dir[1100], kb[1200], notes[1200], model[1200];
    long long all = 0, part = -1;
    nmzc_explore *e = NULL;
    snprintf(dir, sizeof dir, "%s/r6d-coll", g_dir);
    mkdir(dir, 0700);
    path_in(kb, sizeof kb, dir, "kb");
    path_in(notes, sizeof notes, dir, "notes.txt");
    path_in(model, sizeof model, dir, "m.nmz");
    notes_file(notes, 3000);
    tc_init(&t, "collections, local", dir, 1);
    CHECK(&t, run(&t, "new text 128 16:embed 16 96:out --seed 1") == 0 && run(&t, "save %s", model) == 0, "a text model");
    CHECK(&t, run(&t, "embed 'hello there'") == 0 && res_int(t.ctx, "\"dim\": ") == 16 && has(&t.out, "length 1"),
          "embed: its vector (%s)", buf_s(&t.err));
    CHECK(&t, run(&t, "collections create %s", kb) == 0 && strstr(tres(t.ctx), "\"collection\": {\"name\": \"kb\""),
          "collections create (%s)", buf_s(&t.err));
    memset(t.progress, 0, sizeof t.progress);
    t.last_frac = 0;
    CHECK(&t, run(&t, "collections add %s --file %s", kb, notes) == 0 && (all = res_int(t.ctx, "\"added\": ")) > 100 &&
                  res_int(t.ctx, "\"added\": ") > 0 && strstr(tres(t.ctx), "], \"added\": ") &&
                  res_int(t.ctx, "\"bytes\": ") > 0,
          "collections add --file (%s%s)", buf_s(&t.out), buf_s(&t.err));
    CHECK(&t, t.progress[NMZC_PROGRESS_LINE] > 0 && !strncmp(t.last_phase, "embedding ", 10) && !t.frac_back &&
                  t.last_progress == NMZC_PROGRESS_CLEAR,
          "its progress: lines of the chunks embedded, the fraction never back, cleared (%d, %s)",
          t.progress[NMZC_PROGRESS_LINE], t.last_phase);
    CHECK(&t, t.stoppable_on[NMZC_STOP_GENERATE] >= 1 && t.stoppable_on[NMZC_STOP_GENERATE] == t.stoppable_off[NMZC_STOP_GENERATE],
          "an add is stoppable");
    t.stop_after_events = 3; /* stopped: what was added stays */
    CHECK(&t, run(&t, "collections add %s --file %s", kb, notes) == 0 && has(&t.out, "stopped") &&
                  strstr(tres(t.ctx), "\"interrupted\": true") && (part = res_int(t.ctx, "\"added\": ")) >= 0 && part < all,
          "an add stopped: said, the items added kept (%s)", tres(t.ctx));
    t.stop_after_events = 0;
    CHECK(&t, run(&t, "search %s 'the cat sat on mat 12' --k 3", kb) == 0 && strstr(tres(t.ctx), "\"hits\": [{\"id\": ") &&
                  strstr(tres(t.ctx), "\"search\": \"exact\""),
          "search (%s)", buf_s(&t.err));
    /* the searched collection is kept open in the session: an add closes it, and the next search sees the new item */
    CHECK(&t, run(&t, "collections add %s 'zebra quartz violin'", kb) == 0 &&
                  run(&t, "search %s 'zebra quartz violin' --k 1", kb) == 0 &&
                  strstr(tres(t.ctx), "\"text\": \"zebra quartz violin\""),
          "a search after an add in the same session: the new item found (%s)", tres(t.ctx));
    CHECK(&t, run(&t, "clear") == 0 && run(&t, "search %s cat --k 1", kb) == 0,
          "search without a model: the collection's own, read from its file (%s)", buf_s(&t.err));
    CHECK(&t, run(&t, "load %s", model) == 0 && run(&t, "generate 'Where is the cat?' --collection %s --k 2 --prompt-only", kb) == 0 &&
                  strstr(tres(t.ctx), "\"prompt\": \"") && strstr(tres(t.ctx), "\"context\": {\"collection\": "),
          "generate --prompt-only (%s)", buf_s(&t.err));
    { /* (round 6d fixes) {text} without its trailing line ends; (round 6e) --context N beside --collection NAME */
        char kb2[1200], num[1200], cwd[4096];
        path_in(kb2, sizeof kb2, dir, "kb2");
        path_in(num, sizeof num, dir, "2024.nmzc");
        CHECK(&t, run(&t, "collections create %s", kb2) == 0 && run(&t, "collections add %s 'the cat sat\\n' 'the dog ran\\n'", kb2) == 0,
              "a collection of two texts that end in a line end (%s)", buf_s(&t.err));
        CHECK(&t, run(&t, "generate 'Where is the cat?' --collection %s --k 2 --prompt-only", kb2) == 0 &&
                      strstr(tres(t.ctx), "\\n\\nWhere is the cat?\"") && !strstr(tres(t.ctx), "\\n\\n\\n") &&
                      strstr(tres(t.ctx), "\"dropped\": []"),
              "the default item: each text, then one blank line (%s)", tres(t.ctx));
        CHECK(&t, run(&t, "generate 'Where is the cat?' --collection %s --k 2 --context 30 --prompt-only", kb2) == 0 &&
                      strstr(tres(t.ctx), "\"dropped\": [") && !strstr(tres(t.ctx), "\"dropped\": []"),
              "--context 30: the items fit the smaller window, one dropped (%s)", tres(t.ctx));
        CHECK(&t, run(&t, "generate 'Where is the cat?' --context 30 --collection %s --k 2 --prompt-only", kb2) == 0 &&
                      !strstr(tres(t.ctx), "\"dropped\": []"),
              "--context 30 before --collection NAME: the same (%s)", tres(t.ctx));
        CHECK(&t, run(&t, "generate Q --context %s", kb2) == 1 && has(&t.err, "--context N is a smaller window") &&
                      has(&t.err, "--collection NAME"),
              "(round 6e) --context NAME: refused, pointing to --collection (%s)", buf_s(&t.err));
        CHECK(&t, run(&t, "generate 'the' --window 20 --length 3") == 1 && has(&t.err, "unknown option '--window'"),
              "(round 6e) generate --window N: gone (%s)", buf_s(&t.err));
        CHECK(&t, run(&t, "generate 'the' --context 20 --length 3") == 0 && has(&t.out, "the"),
              "--context N without a collection: generate's smaller window, as in 2.2.0 (%s)", buf_s(&t.err));
        CHECK(&t, run(&t, "set chat-user 'U: ' chat-agent 'A:'") == 0 &&
                      run(&t, "chat --context %s --say hi --length 2", kb2) == 1 && has(&t.err, "--collection NAME") &&
                      run(&t, "chat --context 20 --say hi --length 2") == 1 && has(&t.err, "chat has no --context N"),
              "(round 6e) chat --context NAME or N: refused, pointing to --collection (%s)", buf_s(&t.err));
        CHECK(&t, run(&t, "chat --collection %s --k 1 --say cat --length 2", kb2) == 0 &&
                      strstr(tres(t.ctx), "\"context\": {\"collection\": "),
              "(round 6e) chat --collection NAME (%s%s)", tres(t.ctx), buf_s(&t.err));
        if (!getcwd(cwd, sizeof cwd) || chdir(dir)) abort(); /* (a bare name: a collection in this folder) */
        CHECK(&t, run(&t, "collections create 2024") == 0 && run(&t, "collections add 2024 'a number of notes'") == 0 &&
                      run(&t, "search 2024 notes --k 1") == 0 &&
                      run(&t, "generate 'notes?' --collection 2024 --k 1 --prompt-only") == 0 &&
                      strstr(tres(t.ctx), "a number of notes") && access(num, F_OK) == 0,
              "(round 6e) a collection named by a plain number: made, searched, used (%s)", buf_s(&t.err));
        if (chdir(cwd)) abort();
        CHECK(&t, run(&t, "show") == 0 && has(&t.out, "  context      layout the default") &&
                      strstr(tres(t.ctx), "\"context_settings\": {\"layout\": \"\""),
              "(round 6e) show: the context settings (%s)", buf_s(&t.out));
        CHECK(&t, run(&t, "search nosuch-coll cat") == 1 &&
                      has(&t.err, "there is no collection named 'nosuch-coll' in this folder (no file nosuch-coll.nmzc)"),
              "a name with no collection: said for a name (%s)", buf_s(&t.err));
        CHECK(&t, run(&t, "search %s/nosuch cat", dir) == 1 && has(&t.err, "there is no collection at ") &&
                      has(&t.err, "nosuch.nmzc (no such file)"),
              "a path with no collection: said for a path (%s)", buf_s(&t.err));
    }
    t.confirm_answer = 1;
    CHECK(&t, run(&t, "collections delete %s", kb) == 0 && has(&t.out, "Deleted collection"),
          "collections delete, asked and answered yes (%s)", buf_s(&t.err));
    /* (round 6d) a model of numbers: the position read is 0, not -1 */
    CHECK(&t, run(&t, "new 4 8:relu 3:softmax --loss ce --seed 1") == 0 && nmzc_explore_open(t.ctx, &e) == 0 && e,
          "a model of numbers: opened");
    if (e) {
        float x[4] = {1, 2, 3, 4}, z[8];
        nmzc_stage_ask ask;
        memset(&ask, 0, sizeof ask);
        ask.stage = 0, ask.count = 8, ask.z = z;
        CHECK(&t, nmzc_explore_values_inputs(e, x, 4, -1, &ask, 1) == 0 && nmzc_explore_pos(e) == 0,
              "pos -1 of a model of numbers: the position read, 0 (%lld)", (long long)nmzc_explore_pos(e));
    }
    CHECK(&t, run(&t, "show values 1 2 3 4 --stage 1 --pos -1") == 0 && strstr(tres(t.ctx), "\"pos\": 0,"),
          "show values --pos -1: pos 0 in the result (%s)", tres(t.ctx));
    nmzc_explore_close(e);
    tc_free(&t);
}

/* (round 6e) a read-only search of an indexed collection without its .hnsw: the index built once (and written beside
 * it), then kept: the next search does not open the collection again */
static void test_coll_index_kept(void) {
    tc t;
    char dir[1100], kb[1200], notes[1200], ix[1300];
    snprintf(dir, sizeof dir, "%s/r6e-ix", g_dir);
    mkdir(dir, 0700);
    path_in(kb, sizeof kb, dir, "kb");
    path_in(notes, sizeof notes, dir, "notes.txt");
    snprintf(ix, sizeof ix, "%s.nmzc.hnsw", kb);
    notes_file(notes, 400);
    g_timing = 1;
    tc_init(&t, "collections, the index kept", dir, 0);
    g_timing = 0;
    write_file(t.conf, "collections.hnsw_min_items = 5\n");
    CHECK(&t, run(&t, "new text 128 16:embed 16 96:out --seed 1") == 0 && run(&t, "save %s/m.nmz", dir) == 0 &&
                  run(&t, "collections create %s", kb) == 0 &&
                  run(&t, "collections add %s --file %s --chunk 40 --overlap 4", kb, notes) == 0 && access(ix, F_OK) == 0,
          "an indexed collection, its .hnsw written by the add (%s)", buf_s(&t.err));
    unlink(ix);
    buf_clear(&t.trace);
    CHECK(&t, run(&t, "search %s 'the cat sat on mat 12' --k 3", kb) == 0 && strstr(tres(t.ctx), "\"search\": \"hnsw\"") &&
                  has(&t.trace, "opened read-only"),
          "a search without the .hnsw: opened, the index built (%s)", buf_s(&t.err));
    CHECK(&t, access(ix, F_OK) == 0, "... and written beside it (the folder is writable)");
    CHECK(&t, run(&t, "system list") == 1 && has(&t.err, "system settings are a neuromz-server's") &&
                  has(&t.err, "this is local mode"),
          "(round 6e) system locally: refused in a sentence (%s)", buf_s(&t.err));
    buf_clear(&t.trace);
    CHECK(&t, run(&t, "search %s 'the dog ran 3 miles' --k 3", kb) == 0 && strstr(tres(t.ctx), "\"search\": \"hnsw\"") &&
                  !has(&t.trace, "opened read-only"),
          "the next search: the collection and its index kept, not opened again (%s)", buf_s(&t.err));
    tc_free(&t);
}

static void test_collections_server(void) {
    server s;
    tc t;
    char dir[1100], tok_path[1200], conf[2400], notes[1200];
    const char *tok = "client-test-r6d-token-0123456789abcdef";
    char jid[64] = "";
    nmzc_explore *e = NULL;
    int old;
    memset(&s, 0, sizeof s);
    snprintf(dir, sizeof dir, "%s/r6d-srv", g_dir);
    mkdir(dir, 0700);
    path_in(tok_path, sizeof tok_path, dir, "tokens.conf");
    snprintf(conf, sizeof conf, "admin admin %s\n", tok);
    write_file(tok_path, conf);
    path_in(notes, sizeof notes, dir, "notes.txt");
    notes_file(notes, 800);
    if (server_start(&s, "r6d-srv", NULL, NULL)) {
        CHECK(NULL, 0, "the test server did not start (see %s/server.out)", s.dir);
        server_stop(&s);
        return;
    }
    tc_init(&t, "collections, server", dir, 1);
    snprintf(conf, sizeof conf, "default = srv\n[srv]\nhost = 127.0.0.1:%d\ntoken = %s\nsave = server\n", s.port, tok);
    write_file(t.conf, conf);
    chmod(t.conf, 0600);
    {
        char *argv[] = {"client_test", NULL};
        int shell = 0;
        CHECK(NULL, nmzc_start(t.ctx, 1, argv, &shell) == 0, "round 6d: a session on the server");
    }
    old = nmzc_has(t.ctx, "collections") != 1;
    printf("(collections, server: %s)\n", old ? "an older server: the refusals" : "this build's");
    CHECK(&t, run(&t, "new text 128 16:embed 16 96:out --seed 1 --name r6d-m") == 0, "a text model there (%s)", buf_s(&t.err));
    /* (round 6d) a model of numbers on the server: the position read, not -1 (an older server: from its structure) */
    CHECK(&t, run(&t, "new 4 8:relu 3:softmax --loss ce --seed 1 --name r6d-num") == 0 &&
                  (nmzc_explore_open(t.ctx, &e) == 0 ? e != NULL : nmzc_has(t.ctx, "explore") != 1),
          "a model of numbers there: opened (an older server without the explorer: refused) (%s)", buf_s(&t.err));
    if (e) {
        float x[4] = {1, 2, 3, 4}, z[8];
        nmzc_stage_ask ask;
        memset(&ask, 0, sizeof ask);
        ask.stage = 0, ask.count = 8, ask.z = z;
        CHECK(&t, nmzc_explore_values_inputs(e, x, 4, -1, &ask, 1) == 0 && nmzc_explore_pos(e) == 0,
              "pos -1 of a model of numbers on the server: 0 (%lld)", (long long)nmzc_explore_pos(e));
        nmzc_explore_close(e);
    } else if (old) {
        printf("(collections, server: an older server has no explorer: the position is not checked there)\n");
    }
    CHECK(&t, run(&t, "load r6d-m") == 0, "the text model (%s)", buf_s(&t.err));
    if (old) {
        CHECK(&t, run(&t, "collections list") == 1 && has(&t.err, "older than collections") && !has(&t.err, "capability"),
              "collections list: refused in a plain sentence (%s)", buf_s(&t.err));
        CHECK(&t, run(&t, "embed hi") == 1 && has(&t.err, "older than collections: embed needs a newer server"),
              "embed: refused (%s)", buf_s(&t.err));
        CHECK(&t, run(&t, "collections add kb --file %s", notes) == 1 && t.bytes[NMZC_TRANSFER_SENDING] == 0 &&
                      has(&t.err, "older"),
              "collections add --file: refused before anything is sent (%s)", buf_s(&t.err));
        CHECK(&t, run(&t, "search kb cat") == 1 && run(&t, "generate hi --collection kb") == 1 && has(&t.err, "older") &&
                      run(&t, "set context-k 2") == 1 && has(&t.err, "older"),
              "search, generate --collection, set context-k: refused (%s)", buf_s(&t.err));
        CHECK(&t, run(&t, "generate hi --context 20 --length 3") == 0, "generate --context N: a window, as before (%s)",
              buf_s(&t.err));
        tc_free(&t);
        server_stop(&s);
        return;
    }
    CHECK(&t, run(&t, "embed 'hello there'") == 0 && res_int(t.ctx, "\"dim\": ") == 16, "embed on the server (%s)",
          buf_s(&t.err));
    CHECK(&t, run(&t, "collections create kb") == 0, "collections create there (%s)", buf_s(&t.err));
    memset(t.bytes, 0, sizeof t.bytes);
    t.job_events = 0;
    CHECK(&t, run(&t, "collections add kb --file %s --chunk 40 --overlap 4", notes) == 0 &&
                  res_int(t.ctx, "\"added\": ") > 50 && strstr(tres(t.ctx), "\"job\": \"j") &&
                  strstr(tres(t.ctx), "}], \"upload_bytes\": "),
          "collections add --file there: uploaded, the collect job followed (%s%s)", buf_s(&t.out), buf_s(&t.err));
    CHECK(&t, t.bytes[NMZC_TRANSFER_READING] > 0 && t.bytes[NMZC_TRANSFER_SENDING] > 0 && t.job_events > 0 &&
                  t.detach_starts > 0,
          "its progress: the hash, the upload, the job's events (%d %d %d)", t.bytes[NMZC_TRANSFER_READING],
          t.bytes[NMZC_TRANSFER_SENDING], t.job_events);
    memset(t.bytes, 0, sizeof t.bytes);
    CHECK(&t, run(&t, "collections add kb --file %s --chunk 40 --overlap 4 --detach", notes) == 0 &&
                  strstr(tres(t.ctx), "\"detached\": true"),
          "--detach: the job's id, the command back (%s%s)", tres(t.ctx), buf_s(&t.err));
    {
        const char *j = strstr(tres(t.ctx), "\"job\": \"");
        snprintf(jid, sizeof jid, "%.*s", j ? (int)strcspn(j + 8, "\"") : 0, j ? j + 8 : "");
    }
    CHECK(&t, run(&t, "search kb 'the cat sat on mat 12' --k 3") == 0 && strstr(tres(t.ctx), "\"hits\": [{\"id\": "),
          "search there (%s)", buf_s(&t.err));
    CHECK(&t, run(&t, "generate 'Where is the cat?' --collection kb --k 2 --length 4") == 0 &&
                  strstr(tres(t.ctx), "\"context\": {\"collection\": \"kb\"") && has(&t.out, "Where is the cat?"),
          "generate --collection there (%s%s)", buf_s(&t.out), buf_s(&t.err));
    t.confirm_answer = 1;
    CHECK(&t, jid[0] && run(&t, "jobs wait %s", jid) == 0 && run(&t, "collections delete kb") == 0 && has(&t.out, "Deleted"),
          "collections delete there (%s%s)", buf_s(&t.out), buf_s(&t.err));
    tc_free(&t);
    server_stop(&s);
}

/* a file's text (malloc'd; NULL: none) */
static char *slurp(const char *path) {
    FILE *f = fopen(path, "rb");
    char *b = NULL;
    long n;
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) == 0 && (n = ftell(f)) >= 0 && fseek(f, 0, SEEK_SET) == 0 && (b = malloc((size_t)n + 1))) {
        if (fread(b, 1, (size_t)n, f) != (size_t)n) n = 0;
        b[n] = 0;
    }
    fclose(f);
    return b;
}

static int file_has(const char *path, const char *text) {
    char *b = slurp(path);
    int r = b && strstr(b, text) != NULL;
    free(b);
    return r;
}

/* a session on a test server's port with a token (the profile "srv"), in t */
static void srv_session(tc *t, int port, const char *tok, const char *what) {
    char conf[600];
    char *argv[] = {"client_test", NULL};
    int shell = 0;
    snprintf(conf, sizeof conf, "default = srv\n[srv]\nhost = 127.0.0.1:%d\ntoken = %s\n", port, tok);
    write_file(t->conf, conf);
    chmod(t->conf, 0600);
    CHECK(NULL, nmzc_start(t->ctx, 1, argv, &shell) == 0, "%s: a session on the server", what);
}

/* (round 6e) a server's system settings: system list|show|set|unset, as an admin, a user who is not, on a server whose
 * config file does not allow changes, and an older server's refusal */
static void test_system_server(void) {
    server s, s2;
    tc t, u;
    char dir[1100], tok_path[1300], conf[1200], text[1200];
    const char *tok = "client-test-r6e-admin-0123456789abcdef", *tok2 = "client-test-r6e-bob-0123456789abcdef01";
    const char *extra[3] = {"--config", conf, NULL};
    int old;
    memset(&s, 0, sizeof s);
    memset(&s2, 0, sizeof s2);
    snprintf(dir, sizeof dir, "%s/r6e-sys", g_dir);
    mkdir(dir, 0700);
    path_in(tok_path, sizeof tok_path, dir, "tokens.conf");
    snprintf(text, sizeof text, "admin admin %s\nbob train %s\n", tok, tok2);
    write_file(tok_path, text);
    path_in(conf, sizeof conf, dir, "server.conf");
    write_file(conf, "# a test config: its comments stay\n[jobs]\nqueue_size = 50   # the queue\n\n"
                     "[admin]\nremote_system_settings = true\n");
    if (server_start(&s, "r6e-sys", extra, NULL)) { /* an older server does not read the [admin] section: without it */
        server_stop(&s);
        memset(&s, 0, sizeof s);
        snprintf(text, sizeof text, "%s/r6e-sys-old", g_dir);
        mkdir(text, 0700);
        path_in(tok_path, sizeof tok_path, text, "tokens.conf");
        snprintf(text, sizeof text, "admin admin %s\n", tok);
        write_file(tok_path, text);
        if (server_start(&s, "r6e-sys-old", NULL, NULL)) {
            CHECK(NULL, 0, "the test server did not start (see %s/server.out)", s.dir);
            server_stop(&s);
            return;
        }
    }
    tc_init(&t, "system settings, server", dir, 0);
    srv_session(&t, s.port, tok, "round 6e");
    old = nmzc_has(t.ctx, "system-config") != 1;
    printf("(system settings, server: %s)\n", old ? "an older server: the refusal" : "this build's");
    if (old) {
        CHECK(&t, run(&t, "system list") == 1 && has(&t.err, "which is older than system settings") &&
                      !has(&t.err, "capability"),
              "an older server: system list refused in a plain sentence (%s)", buf_s(&t.err));
        CHECK(&t, run(&t, "system set jobs.queue_size 60") == 1 && has(&t.err, "older than system settings"),
              "... and system set (%s)", buf_s(&t.err));
        tc_free(&t);
        server_stop(&s);
        return;
    }
    CHECK(&t, run(&t, "system list") == 0 && strstr(tres(t.ctx), "\"editable\": true") &&
                  strstr(tres(t.ctx), "\"name\": \"jobs.queue_size\"") && has(&t.out, "an admin may change them"),
          "system list: every key, editable (%s)", buf_s(&t.err));
    CHECK(&t, run(&t, "system list jobs --changed") == 0 && has(&t.out, "jobs.queue_size") && has(&t.out, "50") &&
                  !has(&t.out, "jobs.max_concurrent"),
          "system list SECTION --changed (%s%s)", buf_s(&t.out), buf_s(&t.err));
    CHECK(&t, run(&t, "system show jobs.queue_size") == 0 && has(&t.out, "value     50 (from the file)") &&
                  has(&t.out, "applies   at once") && strstr(tres(t.ctx), "\"setting\": {"),
          "system show: the value, where from, when a change applies (%s%s)", buf_s(&t.out), buf_s(&t.err));
    CHECK(&t, run(&t, "system show admin.remote_system_settings") == 0 && has(&t.out, "never from a client"),
          "admin.remote_system_settings: the file only (%s)", buf_s(&t.out));
    CHECK(&t, run(&t, "system set jobs.queue_size 60") == 0 && has(&t.out, "jobs.queue_size = 60  (in effect now)") &&
                  !has(&t.out, "must be restarted") && strstr(tres(t.ctx), "\"restart\": false"),
          "system set of a key that applies now (%s%s)", buf_s(&t.out), buf_s(&t.err));
    CHECK(&t, file_has(conf, "# a test config: its comments stay\n[jobs]\nqueue_size = 60   # the queue\n"),
          "... written to the config file, its comments and layout kept");
    CHECK(&t, run(&t, "system show jobs.queue_size") == 0 && has(&t.out, "value     60 (from the file)"),
          "... and the running value (%s)", buf_s(&t.out));
    CHECK(&t, run(&t, "system set network.listen_backlog 200") == 0 && has(&t.out, "after a restart") &&
                  has(&t.out, "The server must be restarted for network.listen_backlog to take effect.") &&
                  strstr(tres(t.ctx), "\"restart\": true") && file_has(conf, "listen_backlog = 200"),
          "system set of a key that needs a restart: said (%s%s)", buf_s(&t.out), buf_s(&t.err));
    CHECK(&t, run(&t, "system list --changed") == 0 && has(&t.out, "restart pending: the file says 200"),
          "system list: the restart pending (%s)", buf_s(&t.out));
    CHECK(&t, run(&t, "system set admin.remote_system_settings false") == 1 &&
                  has(&t.err, "admin.remote_system_settings can only be changed in the server's config file."),
          "admin.remote_system_settings: refused, in the server's words (%s)", buf_s(&t.err));
    CHECK(&t, run(&t, "system set jobs.queue_size x") == 1 && has(&t.err, "queue_size") &&
                  file_has(conf, "queue_size = 60   # the queue"),
          "a bad value: the parser's sentence, the file as it was (%s)", buf_s(&t.err));
    CHECK(&t, run(&t, "system set jobs.queue_size 61 jobs.queue_size 62") == 1 && has(&t.err, "given twice"),
          "a key twice: refused here (%s)", buf_s(&t.err));
    CHECK(&t, run(&t, "system set nokey 1") == 1 && has(&t.err, "SECTION.KEY"), "not SECTION.KEY: refused here (%s)",
          buf_s(&t.err));
    CHECK(&t, run(&t, "system set jobs.queue_size 70 --unset network.listen_backlog") == 0 &&
                  file_has(conf, "queue_size = 70") && !file_has(conf, "listen_backlog"),
          "system set with --unset: one write (%s%s)", buf_s(&t.out), buf_s(&t.err));
    CHECK(&t, run(&t, "system unset jobs.queue_size") == 0 && !file_has(conf, "queue_size") &&
                  file_has(conf, "# a test config: its comments stay\n[jobs]\n"),
          "system unset: the line taken out, the rest kept (%s%s)", buf_s(&t.out), buf_s(&t.err));
    CHECK(&t, run(&t, "system show nosuch.key") == 1 && has(&t.err, "nosuch"), "an unknown key: the server's sentence (%s)",
          buf_s(&t.err));
    snprintf(text, sizeof text, "%s/bob", dir);
    mkdir(text, 0700);
    tc_init(&u, "system settings, not an admin", text, 0);
    srv_session(&u, s.port, tok2, "not an admin");
    CHECK(&u, run(&u, "system list") == 1 && has(&u.err, "may not do server.config"),
          "not an admin: the server's refusal as written (%s)", buf_s(&u.err));
    tc_free(&u);
    tc_free(&t);
    server_stop(&s);
    /* a config file without admin.remote_system_settings: seen, not changed */
    write_file(conf, "[jobs]\nqueue_size = 40\n");
    snprintf(text, sizeof text, "%s/r6e-sys2", g_dir); /* (the server's own folder: its tokens file) */
    mkdir(text, 0700);
    path_in(tok_path, sizeof tok_path, text, "tokens.conf");
    snprintf(text, sizeof text, "admin admin %s\n", tok);
    write_file(tok_path, text);
    if (server_start(&s2, "r6e-sys2", extra, NULL)) {
        CHECK(NULL, 0, "the second test server did not start (see %s/server.out)", s2.dir);
        server_stop(&s2);
        return;
    }
    tc_init(&t, "system settings, not editable", dir, 0);
    srv_session(&t, s2.port, tok, "not editable");
    CHECK(&t, run(&t, "system list") == 0 && strstr(tres(t.ctx), "\"editable\": false") &&
                  has(&t.out, "changes from a client are not allowed"),
          "system list of a server that does not allow changes (%s)", buf_s(&t.out));
    CHECK(&t, run(&t, "system set jobs.queue_size 45") == 1 && has(&t.err, "does not allow its system settings to be changed") &&
                  file_has(conf, "queue_size = 40"),
          "system set: refused, the file as it was (%s)", buf_s(&t.err));
    tc_free(&t);
    server_stop(&s2);
}

/* the explorer on a server (this build's), or round 4a's refusal */
static void test_explore_server(void) {
    server s;
    tc t, u;
    char dir[1100], tok_path[1200], conf[2400], names[1200], saved[1200], here[1200];
    const char *tok = "client-test-r6c-token-0123456789abcdef";
    nmzc_explore *e = NULL, *le = NULL;
    nmzc_failure f;
    int old;
    memset(&s, 0, sizeof s);
    snprintf(dir, sizeof dir, "%s/r6c-srv", g_dir);
    mkdir(dir, 0700);
    path_in(tok_path, sizeof tok_path, dir, "tokens.conf");
    snprintf(conf, sizeof conf, "admin admin %s\n", tok);
    write_file(tok_path, conf);
    if (server_start(&s, "r6c-srv", NULL, NULL)) {
        CHECK(NULL, 0, "the test server did not start (see %s/server.out)", s.dir);
        server_stop(&s);
        return;
    }
    path_in(names, sizeof names, dir, "names.txt");
    write_file(names, "anna\nbob\ncarl\ndave\nemma\nfrank\nanna\nbob\ncarl\ndave\nemma\nfrank\nanna\nbob\ncarl\n"
                      "dave\nemma\nfrank\nanna\nbob\ncarl\ndave\nemma\nfrank\nanna\nbob\ncarl\ndave\nemma\nfrank\n");
    g_timing = 1;
    tc_init(&t, "explore, server", dir, 0);
    g_timing = 0;
    snprintf(conf, sizeof conf, "default = srv\n[srv]\nhost = 127.0.0.1:%d\ntoken = %s\nsave = server\ncompress = no\n",
             s.port, tok);
    write_file(t.conf, conf);
    chmod(t.conf, 0600);
    {
        char *argv[] = {"client_test", NULL};
        int shell = 0;
        CHECK(NULL, nmzc_start(t.ctx, 1, argv, &shell) == 0, "round 6c: a session on the server");
    }
    old = nmzc_has(t.ctx, "explore") != 1;
    printf("(explore, server: %s)\n", old ? "an older server: the refusals" : "this build's");
    CHECK(&t, run(&t, "new text 32 16:embed 16 14:out --vocab %s --seed 1 --name r6c-ex", names) == 0,
          "a Transformer on the server (%s)", buf_s(&t.err));
    if (old) {
        CHECK(&t, nmzc_explore_open(t.ctx, &e) == 1 && !e, "nmzc_explore_open: refused");
        tfail(t.ctx, &f);
        CHECK(&t, strstr(f.message, "older than the network explorer") != NULL, "... the server is older (%s)", f.message);
        CHECK(&t, run(&t, "show stages") == 1 && has(&t.err, "older than the network explorer") &&
                      !has(&t.err, "capability"),
              "show stages: refused in a plain sentence (%s)", buf_s(&t.err));
        CHECK(&t, run(&t, "show weights --stage 2") == 1 && has(&t.err, "older") &&
                      run(&t, "show values --text an --stage 2") == 1 && has(&t.err, "older"),
              "show weights --stage, show values: refused (%s)", buf_s(&t.err));
        tc_free(&t);
        server_stop(&s);
        return;
    }
    buf_clear(&t.trace);
    CHECK(&t, run(&t, "show weights --stage 'block 1 · ffn hidden' --units 1-2 --inputs 1-3") == 0 &&
                  has(&t.out, "neurons 1-2 of 64, inputs 1-3 of 16"),
          "show weights --stage on the server (%s%s)", buf_s(&t.out), buf_s(&t.err));
    CHECK(&t, has(&t.trace, "models.stages") && has(&t.trace, "models.stage_weights") && !has(&t.trace, "models.download") &&
                  !has(&t.trace, "models.parameters") && !has(&t.trace, "models.describe") && t.bytes[NMZC_TRANSFER_RECEIVING] == 0,
          "... the slice alone: the model is not downloaded, nor its structure (%s)", buf_s(&t.trace));
    buf_clear(&t.trace);
    CHECK(&t, run(&t, "show values --text an --stage 3 --units 1-2") == 0 && has(&t.out, "The text in 2 tokens: a n") &&
                  has(&t.trace, "models.stage_values") && !has(&t.trace, "models.download"),
          "show values on the server (%s%s)", buf_s(&t.out), buf_s(&t.err));
    CHECK(&t, run(&t, "show stages") == 0 && has(&t.out, "block 1 · attention q"), "show stages there (%s)", buf_s(&t.out));
    CHECK(&t, nmzc_explore_open(t.ctx, &e) == 0 && e, "nmzc_explore_open on the server");
    path_in(saved, sizeof saved, dir, "r6c-ex.nmz");
    CHECK(&t, run(&t, "save %s", saved) == 0, "the model downloaded, to compare (%s)", buf_s(&t.err));
    path_in(here, sizeof here, dir, "here");
    mkdir(here, 0700);
    tc_init(&u, "explore, the server's model here", here, 0);
    CHECK(&u, nmzc_explore_open_file(u.ctx, saved, &le) == 0 && le, "its file here");
    if (e) explore_checks(&t, "server", e, le);
    if (e) { /* the model changed on the server: a new revision, stale */
        float w[4];
        CHECK(&t, run(&t, "train %s --epochs 1", names) == 0, "the model trained there (%s)", buf_s(&t.err));
        CHECK(&t, nmzc_explore_weights(e, 0, 0, 1, 0, 1, w, NULL) == 1 && nmzc_explore_is_stale(e) == 1,
              "the walk begun before is stale");
        tfail(t.ctx, &f);
        CHECK(&t, strstr(f.message, "changed since its network was opened") != NULL, "... saying so (%s)", f.message);
    }
    nmzc_explore_close(e);
    nmzc_explore_close(le);
    CHECK(&t, run(&t, "show weights --stage 3 --file %s --units 1", saved) == 0 && has(&t.out, "neurons 1-1"),
          "--file FILE on a server profile: the file here (%s)", buf_s(&t.err));
    tc_free(&u);
    tc_free(&t);
    server_stop(&s);
}

static void test_round6a_server(void) {
    server s;
    tc t;
    nmzc_session ss;
    char dir[1100], tok_path[1200], conf[2400], text[1200], req[1200], tr[1200], v1[1200], v2[1200], lg[1200], jid[64],
        first[256];
    const char *tok = "client-test-r6a-token-0123456789abcdef";
    int old; /* round 4a's server: the refusals */
    memset(&s, 0, sizeof s);
    snprintf(dir, sizeof dir, "%s/r6a-srv", g_dir);
    mkdir(dir, 0700);
    path_in(tok_path, sizeof tok_path, dir, "tokens.conf");
    snprintf(conf, sizeof conf, "admin admin %s\n", tok);
    write_file(tok_path, conf);
    if (server_start(&s, "r6a-srv", NULL, NULL)) {
        CHECK(NULL, 0, "the test server did not start (see %s/server.out)", s.dir);
        server_stop(&s);
        return;
    }
    path_in(text, sizeof text, dir, "words.txt");
    path_in(req, sizeof req, dir, "required.txt");
    write_words(text, 6000);
    write_file(req, "summer skies\n");
    tc_init(&t, "round 6a, server", dir, 0);
    snprintf(conf, sizeof conf, "default = srv\n[srv]\nhost = 127.0.0.1:%d\ntoken = %s\nsave = server\ncompress = no\n",
             s.port, tok);
    write_file(t.conf, conf);
    chmod(t.conf, 0600);
    {
        char *argv[] = {"client_test", NULL};
        int shell = 0;
        CHECK(NULL, nmzc_start(t.ctx, 1, argv, &shell) == 0, "round 6a: a session on the server");
    }
    old = nmzc_has(t.ctx, "tokenize") != 1;
    printf("(round 6a, server: %s)\n", old ? "an older server: the refusals" : "this build's");
    tsess(t.ctx, &ss);
    CHECK(&t, ss.user && !strcmp(ss.user, "admin"), "the session's user is the server's name for the token's (%s)",
          ss.user ? ss.user : "(null)");
    /* devices: show is the server's, set is this computer's */
    CHECK(&t, run(&t, "show device") == 0 && has(&t.out, "Device on server 127.0.0.1:") &&
                  strstr(tres(t.ctx), "\"machine\": \"server\""),
          "show device: the server's (%s)", buf_s(&t.out));
    CHECK(&t, run(&t, "set device cpu") == 0 && has(&t.out, "Device of this computer: cpu") &&
                  has(&t.out, "is not changed") && strstr(tres(t.ctx), "\"machine\": \"local\""),
          "set device: this computer's, said (%s)", buf_s(&t.out));
    CHECK(&t, run(&t, "show device") == 0 && has(&t.out, "the server's default"),
          "and the server's device is still its own (%s)", buf_s(&t.out));
    /* a text model there */
    CHECK(&t, run(&t, "new text 32 16:embed 16 320:out --vocab %s --bpe 320 --seed 1 --name r6-bpe", text) == 0,
          "a BPE model on the server (%s)", buf_s(&t.err));
    if (old) {
        CHECK(&t, run(&t, "tokenize the fox") == 1 && has(&t.err, "no capability tokenize"), "tokenize: refused, named");
        CHECK(&t, run(&t, "vocab remove the --yes") == 1 && has(&t.err, "no capability vocab-review"),
              "vocab remove: refused, named");
        CHECK(&t, run(&t, "new text 32 16:embed 16 320:out --vocab %s --bpe 320 --required %s --name r6-req", text, req) == 1 &&
                      has(&t.err, "no capability vocab-review"),
              "new --required FILE: refused, named (%s)", buf_s(&t.err));
        CHECK(&t, run(&t, "predict the --top 12") == 0 && has(&t.err, "gives the 10 most likely only"),
              "predict TEXT --top 12: the server's ten, said (%s)", buf_s(&t.err));
        CHECK(&t, strstr(tres(t.ctx), "\"notes\": [\"") && strstr(tres(t.ctx), "gives the 10 most likely only"),
              "... and the note in the step's notes (--json) (%s)", tres(t.ctx));
        CHECK(&t, run(&t, "generate the --top 3") == 1 && has(&t.err, "no capability predict-ids"),
              "generate --top: refused, the server named older (%s)", buf_s(&t.err));
        {
            nmzc_steps *st6 = NULL;
            nmzc_failure f6;
            CHECK(&t, nmzc_steps_start(t.ctx, "the", 3, &st6) == 1 && !st6, "nmzc_steps_start: refused");
            tfail(t.ctx, &f6);
            CHECK(&t, strstr(f6.message, "predict-ids") != NULL, "... saying why (%s)", f6.message);
        }
        CHECK(&t, run(&t, "batch pause r6-bpe") == 1 && has(&t.err, "no capability batch-pause"), "batch pause: refused");
        CHECK(&t, run(&t, "load r6-bpe") == 0 && run(&t, "test %s --confusion-max 5", text) == 1 &&
                      has(&t.err, "no capability count-options"),
              "--confusion-max: refused (%s)", buf_s(&t.err));
    } else {
        CHECK(&t, run(&t, "tokenize the quick fox") == 0 && has(&t.out, "r6-bpe: 10 tokens") &&
                      strstr(tres(t.ctx), "\"tokens\": [{\"id\": "),
              "tokenize on the server (%s)", buf_s(&t.out));
        CHECK(&t, run(&t, "predict the --top 3") == 0 && has(&t.out, "The 3 most likely next tokens"),
              "predict TEXT --top 3 on the server (%s)", buf_s(&t.out));
        { /* (round 6b) generate --top on the server: its list is the one this computer gives for the same model */
            static const char *const lines[] = {"1", "2", "0", NULL};
            char saved[1200], here[1200];
            nmzc_steps *rs = NULL, *ls = NULL;
            tc u;
            int pid[8], np = 0;
            t.lines = lines;
            t.next_line = 0;
            CHECK(&t, run(&t, "generate \"the quick\" --top 3") == 0 && has(&t.out, "Next (1-3, or 0 to end): ") &&
                          has(&t.out, "(2 tokens chosen)") && strstr(tres(t.ctx), "\"chosen\": [{\"choice\": 1"),
                  "generate --top on the server (%s%s)", buf_s(&t.out), buf_s(&t.err));
            CHECK(&t, run(&t, "predict the quick --top 3") == 0 && (np = json_ids(tres(t.ctx), "next", pid, 8)) == 3,
                  "predict TEXT --top 3 there (%s)", tres(t.ctx));
            CHECK(&t, nmzc_steps_start(t.ctx, "the quick", 3, &rs) == 0 && rs, "nmzc_steps_start on the server");
            path_in(saved, sizeof saved, dir, "r6-bpe.nmz");
            CHECK(&t, run(&t, "save %s", saved) == 0, "the model downloaded (%s)", buf_s(&t.err));
            path_in(here, sizeof here, dir, "here"); /* (a context of its own: no client.conf, this computer) */
            mkdir(here, 0700);
            tc_init(&u, "steps, the server's model here", here, 0);
            CHECK(&u, run(&u, "load %s", saved) == 0 && nmzc_steps_start(u.ctx, "the quick", 3, &ls) == 0 && ls,
                  "the same model here (%s)", buf_s(&u.err));
            if (rs && ls) {
                size_t nr = 0, nl = 0, k;
                const nmzc_unit *cr = nmzc_steps_candidates(rs, &nr), *cl = nmzc_steps_candidates(ls, &nl);
                int same = nr == 3 && nl == 3;
                for (k = 0; same && k < nr; k++)
                    same = cr[k].id == cl[k].id && cr[k].id == pid[k] && fabs(cr[k].p - cl[k].p) < 1e-6 &&
                           cr[k].n_bytes == cl[k].n_bytes && !memcmp(cr[k].bytes, cl[k].bytes, cr[k].n_bytes) &&
                           !strcmp(cr[k].label, cl[k].label);
                CHECK(&t, same, "the server's list is this computer's: ids, p, bytes, labels");
                CHECK(&t, nmzc_steps_choose(rs, cr[2].id) == 0 && nmzc_steps_choose(ls, cl[2].id) == 0, "the third chosen on both");
                cr = nmzc_steps_candidates(rs, &nr);
                cl = nmzc_steps_candidates(ls, &nl);
                same = nr == nl && nr == 3 && !strcmp(nmzc_steps_text(rs, NULL), nmzc_steps_text(ls, NULL));
                for (k = 0; same && k < nr; k++) same = cr[k].id == cl[k].id && fabs(cr[k].p - cl[k].p) < 1e-6;
                CHECK(&t, same, "... and the next lists are the same (%s)", nmzc_steps_text(rs, NULL));
                CHECK(&t, nmzc_steps_choose(rs, -1) == 1 && !nmzc_steps_is_stale(rs),
                      "an id that is not a candidate: refused there too (not stale: try again)");
            }
            { /* no text: the server begins after the model's end of a text, as here (nothing downloaded) */
                nmzc_steps *re = NULL, *le = NULL;
                size_t nr = 0, nl = 0, ni = 9, k;
                const nmzc_unit *cr, *cl;
                int same;
                CHECK(&t, nmzc_steps_start(t.ctx, NULL, 3, &re) == 0 && re && nmzc_steps_start(u.ctx, NULL, 3, &le) == 0 && le,
                      "no text: begun there and here");
                if (re && le) {
                    cr = nmzc_steps_candidates(re, &nr);
                    cl = nmzc_steps_candidates(le, &nl);
                    same = nr == 3 && nl == 3 && nmzc_steps_text(re, NULL)[0] == '\0';
                    for (k = 0; same && k < nr; k++) same = cr[k].id == cl[k].id && fabs(cr[k].p - cl[k].p) < 1e-6;
                    nmzc_steps_ids(re, &ni);
                    CHECK(&t, same && ni == 0, "... the same list, the text empty, no ids of its own (%zu)", ni);
                }
                nmzc_steps_end(re);
                nmzc_steps_end(le);
            }
            { /* the byte 0x00 chosen on the server: the text holds it whole */
                nmzc_steps *z = NULL;
                const nmzc_unit *c = NULL;
                size_t n = 0, k, len = 0;
                long zi = -1;
                CHECK(&t, nmzc_steps_start(t.ctx, "the", 1000000000000LL, &z) == 0 && (c = nmzc_steps_candidates(z, &n)) &&
                              n == 320,
                      "--top past the vocabulary on the server: every unit (%zu)", n);
                for (k = 0; c && k < n; k++)
                    if (c[k].n_bytes == 1 && c[k].bytes[0] == 0) zi = (long)k;
                CHECK(&t, zi >= 0 && nmzc_steps_choose(z, c[zi].id) == 0 &&
                              memcmp(nmzc_steps_text(z, &len), "the\0", 4) == 0 && len == 4,
                      "the byte 0x00 chosen there: the text holds it (%zu bytes)", len);
                nmzc_steps_end(z);
            }
            if (rs) { /* the session's model loaded again (or another one): the text begun before is not continued */
                nmzc_failure f;
                const nmzc_unit *c = nmzc_steps_candidates(rs, NULL);
                CHECK(&t, run(&t, "load r6-bpe") == 0 && nmzc_steps_choose(rs, c[0].id) == 1, "after load: refused");
                tfail(t.ctx, &f);
                CHECK(&t, strstr(f.message, "no longer the one this text began with") != NULL, "... saying so (%s)", f.message);
                CHECK(&t, nmzc_steps_top(rs, 5) == 1 && nmzc_steps_is_stale(rs) == 1, "... nmzc_steps_top too; stale");
            }
            { /* the model changed on the server by someone else (another session trains it: a new revision): the
               * next choice refused, as a change here is */
                nmzc_steps *rv = NULL;
                tc w;
                char wdir[1200];
                snprintf(wdir, sizeof wdir, "%s/other", dir);
                mkdir(wdir, 0700);
                tc_init(&w, "steps, another session on the server", wdir, 0);
                snprintf(conf, sizeof conf, "default = srv\n[srv]\nhost = 127.0.0.1:%d\ntoken = %s\nsave = server\ncompress = no\n",
                         s.port, tok);
                write_file(w.conf, conf);
                chmod(w.conf, 0600);
                {
                    char *argv[] = {"client_test", NULL};
                    int shell = 0;
                    CHECK(&w, nmzc_start(w.ctx, 1, argv, &shell) == 0, "another session on the server");
                }
                CHECK(&t, run(&t, "new text 32 16:embed 16 320:out --vocab %s --bpe 320 --seed 2 --name r6-rev", text) == 0 &&
                              nmzc_steps_start(t.ctx, "the", 3, &rv) == 0 && rv,
                      "a text begun there, on a model of its own (%s)", buf_s(&t.err));
                CHECK(&w, run(&w, "load r6-rev") == 0 && run(&w, "train %s --epochs 1 --limit 40", text) == 0,
                      "another session trains the model (%s)", buf_s(&w.err));
                if (rv) {
                    nmzc_failure f;
                    CHECK(&t, !nmzc_steps_is_stale(rv) && nmzc_steps_choose(rv, nmzc_steps_candidates(rv, NULL)[0].id) == 1 &&
                                  nmzc_steps_is_stale(rv) == 1,
                          "the model changed on the server: the next choice refused, stale");
                    tfail(t.ctx, &f);
                    CHECK(&t, strstr(f.message, "no longer the one this text began with") != NULL, "... saying so (%s)",
                          f.message);
                }
                nmzc_steps_end(rv);
                tc_free(&w);
                CHECK(&t, run(&t, "load r6-bpe") == 0, "the session's model again (%s)", buf_s(&t.err));
            }
            nmzc_steps_end(rs);
            nmzc_steps_end(ls);
            tc_free(&u);
        }
        CHECK(&t, run(&t, "show vocab --full") == 0 && has(&t.out, "Vocabulary of r6-bpe: 320 tokens") &&
                      strstr(tres(t.ctx), "\"editable\": true"),
              "show vocab --full on the server (%s)", buf_s(&t.out));
        first_merged(buf_s(&t.out), first, sizeof first);
        CHECK(&t, first[0] != '\0', "the first merged token there: %s", first);
        t.confirm_answer = -1;
        t.confirms = 0;
        CHECK(&t, run(&t, "vocab remove %s --dry-run", first) == 0 && has(&t.out, "Would remove") && t.confirms == 0,
              "vocab remove --dry-run on the server (%s)", buf_s(&t.err));
        CHECK(&t, run(&t, "vocab remove %s", first) == 1 && t.confirms == 1 && has(&t.err, "nothing removed"),
              "no one to ask: nothing removed (%s)", buf_s(&t.err));
        t.confirm_answer = 1;
        CHECK(&t, run(&t, "vocab remove %s --yes", first) == 0 && has(&t.out, "Removed from the vocabulary of r6-bpe"),
              "--yes: removed on the server (%s%s)", buf_s(&t.out), buf_s(&t.err));
        CHECK(&t, run(&t, "show vocab --full") == 0 && has(&t.out, "removed so far"), "the removal, recorded (%s)",
              buf_s(&t.out));
        CHECK(&t, run(&t, "new text 32 16:embed 16 320:out --vocab %s --bpe 320 --required %s --seed 1 --name r6-req", text,
                      req) == 0 &&
                      run(&t, "show vocab --full") == 0 && has(&t.out, "required"),
              "new --required FILE: the tokens sent one by one (%s)", buf_s(&t.err));
        CHECK(&t, run(&t, "train %s --epochs 1 --limit 40 --health-rows 8", text) == 0, "train --health-rows on the server (%s)",
              buf_s(&t.err));
        t.confirms = 0;
        CHECK(&t, run(&t, "vocab remove %s --yes", first) == 1 && t.confirms == 0 && has(&t.err, "trained"),
              "a trained model: refused at once, the server's words (%s)", buf_s(&t.err));
        CHECK(&t, run(&t, "models list") == 0 && has(&t.out, "kind") && has(&t.out, "context") && has(&t.out, " text "),
              "models list: kind, parameters, context (%s)", buf_s(&t.out));
    }
    /* a plan: its full version names, its metrics as a file, a pause after the running stage */
    path_in(tr, sizeof tr, dir, "tr.csv");
    path_in(v1, sizeof v1, dir, "v1.csv");
    path_in(v2, sizeof v2, dir, "v2.csv");
    write_file(tr, "a,b,y\n0,0,0\n0,1,1\n1,0,1\n1,1,0\n");
    write_file(v1, "a,b,y\n0,0,0\n0,1,1\n1,0,1\n1,1,0\n");
    write_file(v2, "a,b,y\n0,0,1\n0,1,0\n");
    CHECK(&t, run(&t, "new 2 4 1 --seed 1 --name r6-plan") == 0, "a model for a plan");
    CHECK(&t, run(&t, "train %s %s --stages --epochs 2 --val-file %s --val-file %s", tr, v1, v1, v2) == 0,
          "a plan of two stages, two validation files (%s)", buf_s(&t.err));
    CHECK(&t, run(&t, "status r6-plan") == 0 && has(&t.out, "r6-plan@stage1") && has(&t.out, "r6-plan@stage2"),
          "status: the versions' full names (%s)", buf_s(&t.out));
    {
        char csv[1200], json[1200];
        FILE *f;
        char line[4096] = "";
        path_in(csv, sizeof csv, dir, "metrics.csv");
        path_in(json, sizeof json, dir, "metrics.json");
        CHECK(&t, run(&t, "status r6-plan --export %s", csv) == 0 && has(&t.out, "2 stages, 4 epoch rows"),
              "status --export CSV (%s%s)", buf_s(&t.out), buf_s(&t.err));
        if ((f = fopen(csv, "rb")) != NULL) {
            if (!fgets(line, sizeof line, f)) line[0] = '\0';
            fclose(f);
        }
        CHECK(&t, !strncmp(line, "stage,job,version,dataset,epoch,loss", 36) && (old || strstr(line, "val_loss_2")),
              "its header (%s)", line);
        CHECK(&t, run(&t, "status r6-plan --export %s", json) == 0 && (f = fopen(json, "rb")) != NULL,
              "status --export JSON");
        if (f) {
            size_t n = fread(line, 1, sizeof line - 1, f);
            line[n] = '\0';
            fclose(f);
            CHECK(&t, strstr(line, "\"stages\": [") && strstr(line, "\"epochs\": ["), "its JSON (%.200s)", line);
        }
    }
    { /* (jobs that run long enough: many rows, below a server's 10 000 rows that would cut them, at most the epochs
       * a server allows) */
        FILE *f;
        int k;
        path_in(lg, sizeof lg, dir, "long.csv");
        if ((f = fopen(lg, "w")) != NULL) {
            fputs("a,b,y\n", f);
            for (k = 0; k < 8000; k++) /* (targets no function of the inputs: it never converges) */
                fprintf(f, "%d,%d,%d\n", k & 1, (k >> 1) & 1, (int)(((unsigned)k * 2654435761u) >> 31));
            fclose(f);
        }
    }
    if (!old) {
        char bid[32] = "";
        const char *p;
        CHECK(&t, run(&t, "train %s %s %s --stages --epochs 10000 --detach", lg, lg, lg) == 0, "a plan, detached");
        CHECK(&t, run(&t, "batch pause r6-plan") == 0 && (p = strstr(buf_s(&t.out), "Paused batch ")) != NULL,
              "batch pause MODEL (%s)", buf_s(&t.err));
        if ((p = strstr(buf_s(&t.out), "Paused batch ")) != NULL) {
            size_t k = 0;
            for (p += 13; *p && *p != ' ' && k + 1 < sizeof bid; p++) bid[k++] = *p;
            bid[k] = '\0';
        }
        CHECK(&t, bid[0] && run(&t, "batch show %s", bid) == 0 && has(&t.out, " paused"), "the batch's paused count (%s)",
              buf_s(&t.out));
        CHECK(&t, run(&t, "batch resume r6-plan") == 0 && has(&t.out, "Resumed batch b"), "batch resume MODEL (%s)",
              buf_s(&t.err));
        CHECK(&t, bid[0] && run(&t, "batch cancel %s", bid) == 0, "the plan cancelled (%s)", buf_s(&t.err));
        run(&t, "jobs wait r6-plan"); /* (until its running stage has stopped) */
    }
    /* check before asking: a delete that a job blocks is refused before the question */
    CHECK(&t, run(&t, "train %s --val-file %s --epochs 10000 --patience 100000 --detach", lg, v1) == 0, "a long job on r6-plan (%s)",
          buf_s(&t.err));
    last_job(t.ctx, jid, sizeof jid);
    t.confirm_answer = 1;
    t.confirms = 0;
    {
        int rc = run(&t, "models delete r6-plan");
        const char *u = strstr(buf_s(&t.err), "is used by job ");
        CHECK(&t, rc == 1 && t.confirms == 0 && u, "a delete a job blocks: refused before the question (%d asked: %s)",
              t.confirms, buf_s(&t.err));
        if (u) { /* (the job's id, as the refusal names it) */
            size_t k = 0;
            for (u += 15; *u && *u != ',' && *u != ' ' && k + 1 < sizeof jid; u++) jid[k++] = *u;
            jid[k] = '\0';
        }
    }
    { /* the same for the datasets it reads, its data and its validation data (on round 4a's server too: from the
       * jobs list, before the question) */
        char data[128] = "", val[128] = "";
        CHECK(&t, jid[0] && run(&t, "jobs show %s", jid) == 0 && json_str(tres(t.ctx), "dataset", data, sizeof data) &&
                      json_str(tres(t.ctx), "validation", val, sizeof val),
              "the job's datasets (%s, %s)", data, val);
        t.confirms = 0;
        CHECK(&t, data[0] && run(&t, "datasets delete %s", data) == 1 && t.confirms == 0 && has(&t.err, "is used by"),
              "datasets delete of its data: refused before the question (%d asked: %s)", t.confirms, buf_s(&t.err));
        t.confirms = 0;
        CHECK(&t, val[0] && run(&t, "datasets delete %s", val) == 1 && t.confirms == 0 && has(&t.err, "is used by"),
              "datasets delete of its validation data: refused before the question (%d asked: %s)", t.confirms,
              buf_s(&t.err));
    }
    CHECK(&t, jid[0] && run(&t, "jobs cancel %s", jid) == 0, "the job cancelled (%s)", jid);
    { /* (1a) a job that holds more than a frame: jobs list whole on a server that splits, today's refusal on an old one */
        size_t n = 5u << 20, k;
        char *big = malloc(n + 200);
        if (!big) abort();
        int nv = 0;
        const char *w;
        k = (size_t)snprintf(big, 200, "train %s --epochs 1 --limit 40 --detach --sample ", text);
        memset(big + k, 'a', n);
        big[k + n] = '\0';
        /* a model of characters (its samples are whole characters: valid UTF-8, whatever it makes) */
        run(&t, "new text 32 16:embed 16 9999:out --vocab %s --name r6-chr", text);
        if ((w = strstr(buf_s(&t.err), "write ")) != NULL) nv = atoi(w + 6);
        CHECK(&t, nv > 0 && run(&t, "new text 32 16:embed 16 %d:out --vocab %s --name r6-chr", nv, text) == 0,
              "a model of characters (%d: %s)", nv, buf_s(&t.err));
        if (run(&t, "%s", big) == 0) {
            int rc;
            last_job(t.ctx, jid, sizeof jid);
            rc = run(&t, "jobs list");
            CHECK(&t, nmzc_has(t.ctx, "split-messages") == 1 ? rc == 0 && has(&t.out, "r6-chr") : rc != 0,
                  "jobs list with a job of 5 MiB (split: %d, rc %d): %s", nmzc_has(t.ctx, "split-messages"), rc,
                  buf_s(&t.err));
            run(&t, "jobs cancel %s", jid);
        } else
            CHECK(&t, nmzc_has(t.ctx, "split-messages") != 1, "a job with a sample of 5 MiB (%s)", buf_s(&t.err));
        free(big);
    }
    if (!old) { /* a BPE model's samples (its tokens can end inside a character): the jobs list still reads */
        CHECK(&t, run(&t, "load r6-bpe") == 0 && run(&t, "train %s --epochs 2 --limit 40 --sample hello", text) == 0,
              "a BPE model's training with --sample (%s)", buf_s(&t.err));
        CHECK(&t, run(&t, "jobs list") == 0 && has(&t.out, "r6-bpe"), "jobs list with its samples (%s)", buf_s(&t.err));
    }
    tc_free(&t);
    server_stop(&s);
}

#define TEST(f) (!g_only || strstr(#f, g_only) ? f() : (void)0)

int main(int argc, char **argv) {
    const char *tmp = getenv("TMPDIR");
    int i, keep = 0;
    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--server") && i + 1 < argc) g_server = argv[++i];
        else if (!strcmp(argv[i], "--keep")) keep = 1;
        else if (!strcmp(argv[i], "--only") && i + 1 < argc) g_only = argv[++i];
    }
    if (g_server && !g_server[0]) g_server = NULL;
    setvbuf(stdout, NULL, _IONBF, 0);
    snprintf(g_dir, sizeof g_dir, "%s/nmzc_test.XXXXXX", tmp && tmp[0] ? tmp : "/tmp");
    if (!mkdtemp(g_dir)) {
        printf("FAIL mkdtemp\n");
        return 1;
    }
    {
        char home[1100];
        path_in(home, sizeof home, g_dir, "home");
        mkdir(home, 0700);
    }
    path_in(g_xor, sizeof g_xor, g_dir, "xor.csv");
    path_in(g_big, sizeof g_big, g_dir, "big.csv");
    path_in(g_model, sizeof g_model, g_dir, "m.nmz");
    write_file(g_xor, "x1,x2,xor\n0,0,0\n0,1,1\n1,0,1\n1,1,0\n");
    write_big(g_big, 4000);
    TEST(test_cuda_module_own); /* (first: the library asks for the CUDA module once per process) */
    TEST(test_basics);
    TEST(test_queue_nan);
    TEST(test_models_local);
    TEST(test_progress_and_stop);
    TEST(test_failure_and_turns);
    TEST(test_threads);
    TEST(test_generate_step);
    TEST(test_reply_timeout);
    TEST(test_download_stop);
    TEST(test_two_settings);
    TEST(test_connect_refused);
    TEST(test_early_failures);
    TEST(test_for_programs);
    TEST(test_presets_devices);
    TEST(test_no_run_object);
    TEST(test_no_limits);
    TEST(test_words_local);
    TEST(test_getters_bounded);
    TEST(test_sizes_local);
    TEST(test_wide_layouts);
    TEST(test_vocab_local); /* (round 6a) */
    TEST(test_steps_local); /* (round 6b) */
    TEST(test_explore_local); /* (round 6c) */
    TEST(test_collections_local); /* (round 6d) */
    TEST(test_coll_index_kept); /* (round 6e) */
    if (g_server) {
        TEST(test_round6a_server); /* (round 6a: this server's, or round 4a's refusals) */
        TEST(test_explore_server); /* (round 6c: this server's, or round 4a's refusals) */
        TEST(test_nul_server);     /* (round 6c) */
        TEST(test_collections_server); /* (round 6d: this server's, or round 4a's refusals) */
        TEST(test_system_server); /* (round 6e: this server's, or round 4a's refusal) */
        TEST(test_sizes_server); /* (with --server PATH of round 4a's server: the refusals; of this one: read whole) */
        TEST(test_names_server); /* (the same for the fixed limits of names and counts, round 5c) */
        TEST(test_words_server); /* (every option in every place of a line, round 5d) */
        TEST(test_link_threads); /* (one context, two threads: the link read while the other asks, round 5d) */
        TEST(test_server_tokens);
        TEST(test_server_users);
    } else
        printf("(no --server: the server checks are skipped)\n");
    if (!keep) nftw(g_dir, rm_one, 16, FTW_DEPTH | FTW_PHYS);
    kept_free_all();
    printf("%d checks, %d failed\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
