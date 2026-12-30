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

#include <errno.h>
#include <fcntl.h>
#include <ftw.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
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
    if (!l) return NULL;
    t->next_line++;
    if ((d = malloc(strlen(l) + 1)) != NULL) strcpy(d, l);
    return d;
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
static void tc_init(tc *t, const char *name, const char *dir, int progress) {
    nmzc_callbacks cb;
    nmzc_options o;
    memset(t, 0, sizeof *t);
    t->name = name;
    snprintf(t->conf, sizeof t->conf, "%s/client.conf", dir);
    snprintf(t->home, sizeof t->home, "%s/home", dir);
    memset(&cb, 0, sizeof cb);
    cb.user = t;
    cb.write = on_write;
    cb.event = on_event;
    cb.stop = on_stop;
    cb.read_line = on_read_line;
    cb.read_secret = on_read_secret;
    if (g_read_password) cb.read_password = on_read_password;
    cb.getenv = on_getenv;
    cb.connect = on_connect;
    memset(&o, 0, sizeof o);
    o.program = "client_test";
    o.program_version = "1.0";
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
        char p[1024];
        nmzc_client_config_path(t.ctx, p, sizeof p);
        CHECK(&t, !strcmp(p, t.conf), "client.conf from the context's environment: %s", p);
    }
    /* version and help: commands, with a result object */
    CHECK(&t, run(&t, "version") == 0 && has(&t.out, " 1.0"), "version: the program's");
    CHECK(&t, run(&t, "version --full") == 0 && has(&t.out, "client_test 1.0 (build test;"), "version --full names the program");
    CHECK(&t, strstr(nmzc_result(t.ctx), "\"step\": \"version\"") && strstr(nmzc_result(t.ctx), "\"ok\": true"),
          "version's result: %s", nmzc_result(t.ctx));
    CHECK(&t, run(&t, "help train") == 0 && has(&t.out, "train"), "help train");
    /* reading and checking commands: errors are the command's, the result says so */
    CHECK(&t, run(&t, "nosuchcommand") != 0 && has(&t.err, "error: "), "an unknown command");
    CHECK(&t, strstr(nmzc_result(t.ctx), "\"ok\": false") != NULL, "an unknown command's result: %s", nmzc_result(t.ctx));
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
    nmzc_session_get(t.ctx, &s);
    CHECK(&t, !s.remote && s.has_model && s.unsaved && !s.file, "a new model: local, unsaved");
    CHECK(&t, run(&t, "train %s --lr 0.5", g_xor) == 0 && has(&t.out, "Converged"), "train");
    CHECK(&t, strstr(nmzc_result(t.ctx), "\"step\": \"train\"") != NULL, "train's result");
    CHECK(&t, run(&t, "test %s", g_xor) == 0 && has(&t.out, "accuracy 100.0%"), "test");
    CHECK(&t, run(&t, "predict 1 0") == 0 && t.out.n > 0, "predict");
    snprintf(pred, sizeof pred, "%s", buf_s(&t.out));
    CHECK(&t, run(&t, "save %s", g_model) == 0, "save");
    nmzc_session_get(t.ctx, &s);
    CHECK(&t, s.file && !strcmp(s.file, g_model) && !s.unsaved, "saved: the session's file");
    CHECK(&t, run(&t, "show") == 0 && t.out.n > 0, "show");
    CHECK(&t, run(&t, "load %s", g_model) == 0, "load");
    CHECK(&t, run(&t, "predict 1 0") == 0 && !strcmp(buf_s(&t.out), pred), "predict after load: the same");
    t.lines = (const char *const[]){"1,0", "0,0", NULL};
    CHECK(&t, run(&t, "predict --rows -") == 0 && t.out.n > 0, "predict --rows -: the rows from read_line");
    CHECK(&t, run(&t, "exit") == 0, "exit");
    nmzc_session_get(t.ctx, &s);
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
        nmzc_session_get(u.ctx, &s2);
        CHECK(&u, s2.json == 1, "the session says JSON");
        CHECK(&u, run(&u, "load %s", g_model) == 0 && u.out.n == 0, "load under --json writes nothing");
        CHECK(&u, run(&u, "predict 1 0") == 0 && u.out.n == 0 && !strcmp(nmzc_result_text(u.ctx, NMZC_OUT), pred),
              "predict under --json: its text kept (nmzc_result_text)");
        CHECK(&u, strstr(nmzc_result(u.ctx), "\"step\": \"predict\"") != NULL, "predict's result object");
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
    nmzc_session_get(u.ctx, &s);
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
    CHECK(&t, has(&t.out, "Stopped") && strstr(nmzc_result(t.ctx), "\"interrupted\": true"), "stopped: said, and in the result");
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
    nmzc_failure_get(t.ctx, &f);
    CHECK(&t, !f.failed && !f.message[0], "no failure before a command");
    CHECK(&t, run(&t, "new 2 4 1 --seed 1") == 0, "new");
    CHECK(&t, run(&t, "train %s/no-such.csv --epochs 1", g_dir) != 0, "a missing file");
    nmzc_failure_get(t.ctx, &f);
    CHECK(&t, f.failed && !f.reached && strstr(f.message, "no-such.csv") && strncmp(f.message, "error", 5),
          "its failure: %s", f.message);
    CHECK(&t, run(&t, "predict 1 0") == 0, "predict");
    nmzc_failure_get(t.ctx, &f);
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
    for (i = 0; i < 200 && s->port <= 0; i++) {
        FILE *f = fopen(port_file, "r");
        if (f) {
            if (fscanf(f, "%d", &s->port) != 1) s->port = 0;
            fclose(f);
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
    nmzc_session_get(t.ctx, &ss);
    CHECK(&t, ss.remote && ss.port == s.port && ss.server_line && strstr(ss.server_line, "127.0.0.1"), "the session is the server's");
    CHECK(&t, run(&t, "show device") == 0 && has(&t.out, "Device: "), "show device");
    CHECK(&t, run(&t, "show server") == 0, "show server");
    /* models */
    CHECK(&t, run(&t, "new 2 4 1 --name ct-xor --seed 1") == 0 && has(&t.out, "17 parameters"), "new on the server");
    nmzc_session_get(t.ctx, &ss);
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
        r = nmzc_result(t.ctx);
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
        CHECK(&t, strstr(nmzc_result(t.ctx), want) != NULL, "the step has the text (%s): %s", want, nmzc_result(t.ctx));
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
            CHECK(&t, n > 3 && strstr(nmzc_result(t.ctx), want) && strstr(nmzc_result(t.ctx), "\"interrupted\": true"),
                  "its step has the text until the stop (%s): %s", want, nmzc_result(t.ctx));
        }
        CHECK(&t, run(&t, "models delete ct-text") == 0 && run(&t, "load ct-xor") == 0, "back to ct-xor");
    }
    CHECK(&t, run(&t, "predict 1 0") == 0 && t.out.n > 0, "predict on the server");
    CHECK(&t, run(&t, "models list") == 0 && has(&t.out, "ct-xor"), "models list");
    CHECK(&t, run(&t, "models copy ct-xor ct-copy") == 0 && has(&t.out, "Copied"), "models copy");
    CHECK(&t, run(&t, "models delete ct-copy") == 0 && has(&t.out, "Deleted model ct-copy"), "models delete");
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
        nmzc_failure_get(t.ctx, &f);
        CHECK(&t, f.failed && !f.reached && strstr(f.message, "was stopped"), "its failure: %s", f.message);
        t.stop_on_send = 0;
        CHECK(&t, run(&t, "datasets upload %s", other) == 0 && has(&t.out, "Dataset ") &&
                      has(&t.out, "resuming the upload of ") && has(&t.out, "the server kept what it received"),
              "the same upload goes on from what the server kept");

        CHECK(&t, run(&t, "models delete ct-none") == 1, "a model that is not there");
        nmzc_failure_get(t.ctx, &f);
        CHECK(&t, f.failed && f.reached && f.code > 0 && !strcmp(f.name, "not_found") && f.server_message[0] &&
                      strstr(f.message, "not_found"),
              "the server's failure: %d %s: %s", f.code, f.name, f.server_message);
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
        CHECK(&t, strstr(nmzc_result(t.ctx), want) && strstr(nmzc_result(t.ctx), "\"detached\": true"),
              "train --detach's job object: %s", nmzc_result(t.ctx));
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
    CHECK(&t, run(&t, "models delete ct-xor") == 0, "delete the model");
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
    { /* more users than a page of users.list (1000): user list has them all (round 4a, item 2) */
        int i, made = 0, lines = 0;
        const char *at;
        for (i = 0; i < 1001; i++) made += run(&r, "user create many%04d --no-password", i) == 0;
        CHECK(&r, made == 1001, "1001 users made (%d)", made);
        CHECK(&r, run(&r, "user list") == 0, "user list of them all");
        for (at = buf_s(&r.out); (at = strstr(at, "\n  many")) != NULL; at++) lines++; /* (a line each) */
        CHECK(&r, lines == 1001 && has(&r.out, "many1000"), "every user listed: %d of 1001", lines);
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
        CHECK(&j, run(&j, "show server") == 0 && strstr(nmzc_result(j.ctx), "\"protocol\": ") &&
                      strstr(nmzc_result(j.ctx), "\"library_build\": ") && strstr(nmzc_result(j.ctx), "\"auth\": \"password\"") &&
                      strstr(nmzc_result(j.ctx), "\"limits\": {") && strstr(nmzc_result(j.ctx), "\"model_cache\": {") &&
                      strstr(nmzc_result(j.ctx), "\"authentication\": {") && strstr(nmzc_result(j.ctx), "\"settings\": {") &&
                      strstr(nmzc_result(j.ctx), "\"capabilities\": ["),
              "show server --json has what its text has: %s", nmzc_result(j.ctx));
        CHECK(&j, run(&j, "user show alice") == 0 && strstr(nmzc_result(j.ctx), "\"user\": {\"name\": \"alice\"") &&
                      strstr(nmzc_result(j.ctx), "\"tokens\": ") && strstr(nmzc_result(j.ctx), "\"projects\": ["),
              "user show --json: %s", nmzc_result(j.ctx));
        CHECK(&j, run(&j, "project show shared") == 0 && strstr(nmzc_result(j.ctx), "\"project\": {\"name\": \"shared\""),
              "project show --json: %s", nmzc_result(j.ctx));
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
    nmzc_failure_get(u->ctx, &f);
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
        nmzc_failure_get(u.ctx, &f);
        CHECK(&u, !f.failed, "no failure after a start that worked");
        EARLY(&u, start_with(&u, a), 2, "the session has started already");
        buf_clear(&u.err);
        EARLY(&u, run(&u, "predict \"1 1"), 1, NULL);
        CHECK(&u, run(&u, "version") == 0 && (nmzc_failure_get(u.ctx, &f), !f.failed), "a command that works clears it");
        EARLY(&u, nmzc_preset_args(u.ctx, "no-such-preset", &args, &count, NULL, 0) == -1 ? 1 : 0, 1,
              "no preset named 'no-such-preset'");
        nmzc_preset_args_free(args, count);
        EARLY(&u, nmzc_preset_args(u.ctx, "not a name", &args, &count, NULL, 0) == -1 ? 1 : 0, 1, "is not a preset name");
        nmzc_preset_args_free(args, count);
        nmzc_finish(u.ctx, 0);
        tc_free(&u);
    }
    {
        static const char *const a[] = {"--host", "127.0.0.1:1", "--token", "early-test-token", NULL};
        tc_init(&u, "early: a server that cannot be reached", dir, 0);
        CHECK(&u, start_with(&u, a) == 0, "a session on 127.0.0.1:1");
        rc = nmzc_has(u.ctx, "events");
        nmzc_failure_get(u.ctx, &f);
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
    char dir[1100], tok_path[1200], conf[2400], message[1200], batch[64];
    const char *tok = "client-test-program-token-0123456789";
    struct nmzp_val *answer = NULL, *jobs = NULL;
    int line = -1, kinds[8], k = 0, rc;
    memset(&s, 0, sizeof s);
    snprintf(dir, sizeof dir, "%s/programs", g_dir);
    mkdir(dir, 0700);
    /* the lines, as the commands read them */
    memset(&l, 0, sizeof l);
    l.text = "\xEF\xBB\xBF# a comment\ndefault = a\n[a]\nhost = h # its host\n[b\n";
    while (k < 8 && (kinds[k] = nmzc_conf_line_next(&l)) != NMZC_CONF_END && kinds[k] != NMZC_CONF_BROKEN) {
        if (kinds[k] == NMZC_CONF_KEY && !strcmp(l.key, "host"))
            CHECK(NULL, !strcmp(l.value, "h") && !strcmp(l.section, "a") && !strncmp(l.text + l.value_at, "h", 1),
                  "a key's value, its section and its place");
        k++;
    }
    CHECK(NULL, k == 4 && kinds[0] == NMZC_CONF_OTHER && kinds[1] == NMZC_CONF_KEY && kinds[2] == NMZC_CONF_SECTION &&
                    kinds[4] == NMZC_CONF_BROKEN && l.number == 5 && !strcmp(l.problem, "a bad [profile] line"),
          "the kinds of lines (%d, line %d)", k, l.number);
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
    rc = nmzc_profile_read(t.ctx, NULL, &p, message, sizeof message, &line);
    CHECK(&t, rc == 0 && !strcmp(p.name, "srv") && !p.local && p.port == s.port && !strcmp(p.cpu_kernels, "reference") &&
                  !strcmp(p.save, "server"),
          "the default profile (%d: %s)", rc, message);
    rc = nmzc_profile_read(t.ctx, "pw", &p, message, sizeof message, &line);
    CHECK(&t, rc == 0 && !strcmp(p.user, "alice") && !strcmp(p.password, "saved one"), "a saved password (%d)", rc);
    rc = nmzc_profile_read(t.ctx, "bad", &p, message, sizeof message, &line);
    CHECK(&t, rc == -1 && line == 13 && strstr(message, ":13: port is 1..65535"), "a mistake, and its line (%d: %s)",
          line, message);
    rc = nmzc_profile_read(t.ctx, "local", &p, message, sizeof message, &line);
    CHECK(&t, rc == 0 && p.local && !strcmp(p.name, "local"), "this computer (%d, %s)", rc, p.name);
    {
        char *argv[] = {"client_test", NULL};
        int shell = 0;
        CHECK(&t, nmzc_start(t.ctx, 1, argv, &shell) == 0 && shell == 1, "a session on the server");
    }
    nmzc_link_get(t.ctx, &link);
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
            nmzc_failure_get(t.ctx, &f);
            CHECK(&t, rc == 1 && !answer && f.reached && f.code == NMZP_E_NOT_FOUND && f.server_message[0],
                  "a refusal, in the server's words (%d: %s)", rc, f.server_message);
        }
        nmzp_buf_free(&b);
    }
    nmzc_link_get(t.ctx, &link);
    CHECK(&t, link.connected && link.greeted && link.server[0] && !link.needs_password, "connected");
    CHECK(&t, nmzc_has(t.ctx, "job-queue") == 1 && nmzc_has(t.ctx, "no-such-capability") == 0, "its capabilities");
    /* a plan: none, then a job of no plan */
    rc = nmzc_plan(t.ctx, NULL, "ct-plan", NULL, batch, sizeof batch, &jobs);
    CHECK(&t, rc == 0 && jobs && jobs->n == 0 && !batch[0], "no plan (%d)", rc);
    nmzp_val_free(jobs);
    /* a plan in a project given for it, with the session's own project unset: that is put back as it was (2.0.0: it
     * was the "" text, then freed) */
    rc = nmzc_plan(t.ctx, "ct-plan-project", "ct-plan", NULL, batch, sizeof batch, &jobs);
    CHECK(&t, jobs || rc != 0, "a plan in a given project (%d)", rc);
    nmzp_val_free(jobs);
    jobs = NULL;
    CHECK(&t, run(&t, "models") == 0, "the session's project afterwards");
    CHECK(&t, run(&t, "new 2 4 1 --name ct-plan --seed 1") == 0, "a model");
    {
        char data[1200];
        path_in(data, sizeof data, dir, "xor.csv");
        write_file(data, "a,b,y\n0,0,0\n0,1,1\n1,0,1\n1,1,0\n");
        CHECK(&t, run(&t, "train %s --epochs 2000 --batch 1 --detach", data) == 0, "a job");
    }
    rc = nmzc_plan(t.ctx, NULL, "ct-plan", NULL, batch, sizeof batch, &jobs);
    CHECK(&t, rc == 0 && jobs && (jobs->n == 1 || jobs->n == 0) && !batch[0], "the model's job, in no plan (%d, %zu)", rc,
          jobs ? jobs->n : 0);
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
    nmzc_link_get(t.ctx, &link);
    CHECK(&t, !link.connected, "disconnected");
    CHECK(&t, nmzc_has(t.ctx, "job-queue") == 1, "connected again");
    nmzc_link_get(t.ctx, &link);
    CHECK(&t, link.connected && link.greeted && link.auth[0], "greeted again (%s)", link.auth);
    nmzc_finish(t.ctx, 0);
    tc_free(&t);
    server_stop(&s);
}

/* the presets and the devices, as the `preset` command and `show device --full` keep and tell them; each context
 * with its own CPU kernels (round 4b, items 1 and 6); a program's own reply timeout */
static void test_presets_devices(void) {
    tc t, u;
    char dir[1100], **args = NULL, summary[300];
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
    free(all);
    CHECK(&t, nmzc_preset_save(t.ctx, "mine", 5, mine) == 0, "saved");
    rc = nmzc_preset_args(t.ctx, "mine", &args, &n, summary, sizeof summary);
    CHECK(&t, rc == 0 && n == 5 && !strcmp(args[1], "8:relu") && !strcmp(args[4], "bce"), "its arguments (%d, %d)", rc, n);
    nmzc_preset_args_free(args, n);
    CHECK(&t, nmzc_preset_delete(t.ctx, "mine") == 0, "deleted");
    {
        nmzc_failure f;
        rc = nmzc_preset_delete(t.ctx, "mine");
        nmzc_failure_get(t.ctx, &f);
        CHECK(&t, rc == -1 && f.failed && strstr(f.message, "no preset named 'mine' (`preset list`)"), "gone (%s)",
              f.message);
        rc = nmzc_preset_restore(t.ctx, "mine", &written);
        nmzc_failure_get(t.ctx, &f);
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
    CHECK(&t, strstr(nmzc_result(t.ctx), "\"version\"") != NULL, "the last result is there");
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
    char dir[1100], message[1200], *text, *path, *cmd;
    int line = -1, kinds[4], k = 0, rc;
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
    rc = nmzc_profile_read(t.ctx, NULL, &p, message, sizeof message, &line);
    CHECK(&t, rc == 0 && p.checkpoint_minutes == 7 && p.transfer_retries == 0 && p.hashes_kept == 1000 && p.poll_ms == 250 &&
                  p.detach_wait_s == 9 && p.history == 300,
          "the number settings of client.conf (%d: %s; %d %d %d %d %d %d)", rc, message, p.checkpoint_minutes,
          p.transfer_retries, p.hashes_kept, p.poll_ms, p.detach_wait_s, p.history);
    {
        char *argv[] = {"client_test", NULL};
        int shell = 0;
        CHECK(&t, nmzc_start(t.ctx, 1, argv, &shell) == 0, "a session with them");
        nmzc_session_get(t.ctx, &s);
        CHECK(&t, s.history == 300, "the shell's history: client.conf's (%d)", s.history);
    }
    tc_free(&t);
    tc_init(&t, "no limits, defaults", dir, 0);
    write_file(t.conf, "default = here\n[here]\nmode = local\n");
    chmod(t.conf, 0600);
    rc = nmzc_profile_read(t.ctx, NULL, &p, message, sizeof message, &line);
    CHECK(&t, rc == 0 && p.checkpoint_minutes == 30 && p.transfer_retries == 3 && p.hashes_kept == 500 && p.poll_ms == 1000 &&
                  p.detach_wait_s == 5 && p.history == 200,
          "their defaults: the numbers they were (%d)", rc);
    tc_free(&t);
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
    nmzc_failure_get(t.ctx, &f);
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
        nmzc_failure_get(t.ctx, &f);
        CHECK(&t, fits == 0 && f.failed && strstr(f.message, "a dimension of 4294967297 is past 2^31-1 (2147483647)") &&
                      strstr(f.message, "needs a newer NeuroMZ server (2.3 or later)"),
              "nmzc_size_fits: past 2^32 does not fit an older server (%d): %s", fits, f.failed ? f.message : "");
        snprintf(want, sizeof want,
                 "error: server 127.0.0.1:%d: payload_too_large: --limit of 3000000000 is past 2^31-1 (2147483647), which the "
                 "server at 127.0.0.1:%d (",
                 s.port, s.port);
        CHECK(&t, run(&t, "test %s --limit 3000000000", g_xor) != 0 && has(&t.err, want) &&
                      has(&t.err, "cannot read: it needs a newer NeuroMZ server (2.3 or later)\n") && !has(&t.out, "Tested"),
              "--limit past 2^31 to an older server: refused before it is sent: %s", buf_s(&t.err));
        CHECK(&t, run(&t, "test %s --limit 4294967297", g_xor) != 0 && has(&t.err, "--limit of 4294967297 is past"),
              "past 2^32: refused whole (not as 1): %s", buf_s(&t.err));
        CHECK(&t, run(&t, "predict --data %s --limit 3000000000", g_xor) != 0 && has(&t.err, "payload_too_large: --limit of"),
              "predict --data (a job): refused too: %s", buf_s(&t.err));
        CHECK(&t, run(&t, "train %s --batch 3000000000 --epochs 1", g_xor) != 0 &&
                      has(&t.err, "payload_too_large: --batch of 3000000000 is past"),
              "train --batch past 2^31: refused: %s", buf_s(&t.err));
        nmzc_failure_get(t.ctx, &f);
        CHECK(&t, f.failed && !strcmp(f.name, "payload_too_large") && f.code == NMZP_E_PAYLOAD_TOO_LARGE,
              "the failure: payload_too_large (%s)", f.name);
        CHECK(&t, run(&t, "test %s --limit 4", g_xor) == 0 && has(&t.out, ": 4 samples"),
              "the session goes on: a size within 32 bits works (%s%s)", buf_s(&t.out), buf_s(&t.err));
    }
    tc_free(&t);
    server_stop(&s);
}

/* A (round 5c): names, tags, labels and counts past the old limits. (Several --tag go through nmzc_start, not a shell
 * line: a shell line with --tag, --detach or --queue-batch before other words frees a word twice, a bug of before
 * this round that is not this round's to fix.) A server with no-fixed-limits takes them whole;
 * one before it (round 4a's) has each refused by the client before it is sent, saying the limit and that the server
 * needs a newer NeuroMZ. */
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
    nmzc_failure_get(u.ctx, &f);
    if (nfl)
        CHECK(&u, rc != 0 && f.reached && strstr(f.message, project) && !strstr(f.message, "newer NeuroMZ"),
              "a project of %d characters goes whole: the server answers for it (%s)", (int)strlen(project), f.message);
    else
        CHECK(&u, rc != 0 && !strcmp(f.name, "bad_request") && strstr(f.message, "the project '") &&
                      strstr(f.message, "' has 100 characters, more than the server at 127.0.0.1:") &&
                      strstr(f.message, "it needs a newer NeuroMZ server (2.3 or later)"),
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
        CHECK(&t, run(&t, "new 2 4 1 --name %s", m300) != 0 && has(&t.err, "invalid_name: ") && !has(&t.err, "newer NeuroMZ"),
              "a name of 300: the server's own refusal, its file system's limit (%s)", buf_s(&t.err));
        project_check(dir, s.port, tok, p100, 1);
        CHECK(&t, run(&t, "import %s --name nm-many", many) != 0 && has(&t.err, "error: server 127.0.0.1:") &&
                      !has(&t.err, "newer NeuroMZ") && !has(&t.err, "at most 16"),
              "an import of 22 files (past the old 16) is sent, and the server answers for its content (%s)", buf_s(&t.err));
    } else {
        const char *newer = "it needs a newer NeuroMZ server (2.3 or later)";
        CHECK(&t, run(&t, "new 2 4 1 --name %s", m100) != 0 && has(&t.err, "bad_request: the model name '") &&
                      has(&t.err, "' has 100 characters, more than the server at 127.0.0.1:") &&
                      has(&t.err, "takes (a name of at most 64 characters): ") && has(&t.err, newer),
              "a model name of 100: refused before it is sent: %s", buf_s(&t.err));
        CHECK(&t, run(&t, "models list") == 0 && !has(&t.out, m100), "... and nothing was made");
        {
            tc u;
            const char *const av[] = {"client_test", "-m", "nm-xor", "train", g_xor, "--epochs", "1", "--tag", "a", "--tag", "b",
                                      "--tag", "c", "--tag", "d", "--tag", "e", NULL};
            CHECK(&u, oneshot(&u, dir, s.port, tok, 17, av) != 0 &&
                          has(&u.err, "bad_request: --tag: 5 tags, more than the server") &&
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
                      has(&t.err, "bad_request: --as '") && has(&t.err, "(a name of at most 64 characters)"),
              "--as of 100: refused: %s", buf_s(&t.err));
        CHECK(&t, vals && run(&t, "train %s --epochs 1%s", g_xor, vals) != 0 &&
                      has(&t.err, "bad_request: --val-file: 70 files, more than the server") &&
                      has(&t.err, "(at most 64 validation files on a job)"),
              "70 --val-file: refused: %s", buf_s(&t.err));
        CHECK(&t, run(&t, "test %s --batch 2000000", g_xor) != 0 &&
                      has(&t.err, "bad_request: --batch 2000000, more than the server") &&
                      has(&t.err, "(a test pass of at most 1000000 rows)"),
              "test --batch 2000000: refused: %s", buf_s(&t.err));
        CHECK(&t, run(&t, "train %s --epochs 1 --checkpoint-every 200000", g_xor) != 0 &&
                      has(&t.err, "(a checkpoint every 100000 epochs at most)"),
              "--checkpoint-every 200000: refused: %s", buf_s(&t.err));
        CHECK(&t, run(&t, "import %s --name nm-many", many) != 0 &&
                      has(&t.err, "bad_request: import: 22 files, more than the server") &&
                      has(&t.err, "(at most 16 files in one import)") && has(&t.err, newer),
              "an import of 22 files: refused before anything is sent: %s", buf_s(&t.err));
        project_check(dir, s.port, tok, p100, 0);
        CHECK(&t, run(&t, "user create %s --no-password", a100) != 0 && has(&t.err, "bad_request: the user name '") &&
                      has(&t.err, "(a name of at most 64 characters)") && has(&t.err, newer),
              "user create of a name of 100: refused before it is sent: %s", buf_s(&t.err));
        CHECK(&t, run(&t, "models rename nm-xor %s", a100) != 0 && has(&t.err, "bad_request: the model name '") &&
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
        CHECK(&u, strstr(nmzc_result(u.ctx), want) != NULL, "the step has the text (%s): %s", want, nmzc_result(u.ctx));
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

int main(int argc, char **argv) {
    const char *tmp = getenv("TMPDIR");
    int i, keep = 0;
    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--server") && i + 1 < argc) g_server = argv[++i];
        else if (!strcmp(argv[i], "--keep")) keep = 1;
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
    test_cuda_module_own(); /* (first: the library asks for the CUDA module once per process) */
    test_basics();
    test_queue_nan();
    test_models_local();
    test_progress_and_stop();
    test_failure_and_turns();
    test_threads();
    test_generate_step();
    test_reply_timeout();
    test_download_stop();
    test_two_settings();
    test_connect_refused();
    test_early_failures();
    test_for_programs();
    test_presets_devices();
    test_no_run_object();
    test_no_limits();
    test_sizes_local();
    test_wide_layouts();
    if (g_server) {
        test_sizes_server(); /* (with --server PATH of round 4a's server: the refusals; of this one: read whole) */
        test_names_server(); /* (the same for the fixed limits of names and counts, round 5c) */
        test_server_tokens();
        test_server_users();
    } else
        printf("(no --server: the server checks are skipped)\n");
    if (!keep) nftw(g_dir, rm_one, 16, FTW_DEPTH | FTW_PHYS);
    printf("%d checks, %d failed\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
