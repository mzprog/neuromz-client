/* json.c — `--json`: ONE JSON object per run (docs/JSON.md).
 *
 * Every command runs as always, with its stdout and stderr captured
 * (platform.c); its fields make a step, and at the end of the run one line
 * is written to stdout:
 *   {"ok": true, "server": {"host", "profile"} | null, "model": {...} | null,
 *    "steps": [{"step": "load", ...}, {"step": "train", ...}],
 *    "error": {"message", "hint"?}   (only with "ok": false)}
 * A step has "step", "ok", the command's fields, "notes" (when there are
 * some) and, when it failed, "error". The printed text is not part of it:
 * the fields carry what it says. The fields have stable names and full
 * precision (floats %.9g, doubles %.17g: they read back bit for bit; NaN
 * and infinities are null). Remote commands fill the same fields as local
 * ones. --jsonl instead: each step on its own line as it ends (a stream: a
 * long shell script, a program driving the shell). */
#include "client.h"
#include "ctx.h"

#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>


int nmzci_json_enabled(void) { return CX->json_on; }
void nmzci_json_enable(int on) { CX->json_on = on; }

static void put(const char *s, size_t n) {
    if (CX->jlen + n + 1 > CX->jcap) {
        size_t nc = CX->jcap ? CX->jcap * 2 : 4096;
        char *p;
        while (nc < CX->jlen + n + 1) nc *= 2;
        if (!(p = realloc(CX->jbuf, nc))) return;
        CX->jbuf = p;
        CX->jcap = nc;
    }
    memcpy(CX->jbuf + CX->jlen, s, n);
    CX->jlen += n;
    CX->jbuf[CX->jlen] = '\0';
}

static void puts_(const char *s) { put(s, strlen(s)); }

static void putf(const char *fmt, ...) {
    char tmp[128];
    va_list ap;
    int n;
    va_start(ap, fmt);
    n = vsnprintf(tmp, sizeof tmp, fmt, ap);
    va_end(ap);
    if (n > 0) put(tmp, (size_t)n < sizeof tmp ? (size_t)n : sizeof tmp - 1);
}

/* a JSON string: UTF-8, control characters escaped. A byte that is not part of valid UTF-8 (a text cut inside a
 * character, as a byte-level BPE model can generate) becomes U+FFFD, so the output stays valid JSON. Its len bytes
 * all: a NUL byte in it is \u0000, not its end (round 6b) */
static void put_strn(const char *s, size_t len) {
    uint32_t *cps = NULL;
    size_t n = 0, i;
    char u[5];
    if (!s) s = "", len = 0;
    if (nmz_utf8_decode(s, len, &cps, &n, NULL) != NMZ_OK) n = 0;
    puts_("\"");
    for (i = 0; i < n; i++) {
        uint32_t c = cps[i];
        if (c == '"' || c == '\\') {
            char e[2] = {'\\', (char)c};
            put(e, 2);
        } else if (c == '\n') {
            puts_("\\n");
        } else if (c == '\t') {
            puts_("\\t");
        } else if (c == '\r') {
            puts_("\\r");
        } else if (c < 0x20) {
            putf("\\u%04x", (unsigned)c);
        } else {
            put(u, (size_t)nmz_utf8_encode(c, u));
        }
    }
    puts_("\"");
    free(cps);
}

static void put_str(const char *s) { put_strn(s, s ? strlen(s) : 0); }

/* room for depth d (0 = the top); 0 = there is */
static int depth_room(int d) {
    int cap;
    int *first;
    size_t *start;
    if (d < CX->jdepth_cap) return 0;
    if (CX->jdepth_cap > INT_MAX / 2 - 1) return -1;
    cap = CX->jdepth_cap ? CX->jdepth_cap * 2 : 32;
    if ((size_t)cap > SIZE_MAX / sizeof *start) return -1;
    if (!(first = realloc(CX->jdepth_first, (size_t)cap * sizeof *first))) return -1;
    CX->jdepth_first = first;
    if (!(start = realloc(CX->jdepth_start, (size_t)cap * sizeof *start))) return -1;
    CX->jdepth_start = start;
    CX->jdepth_cap = cap;
    return 0;
}

/* an object or array begins: one level deeper (without memory for it, it stays at this one) */
static void deeper(void) {
    if (depth_room(CX->jdepth + 1)) return;
    CX->jdepth_first[++CX->jdepth] = 1;
    CX->jdepth_start[CX->jdepth] = CX->jlen;
}

static void sep(void) {
    if (!CX->jdepth_cap) return;
    if (!CX->jdepth_first[CX->jdepth]) puts_(", ");
    CX->jdepth_first[CX->jdepth] = 0;
}

static void key(const char *k) {
    sep();
    if (k) {
        put_str(k);
        puts_(": ");
    }
}

void nmzci_json_reset(void) {
    CX->jlen = 0;
    if (CX->jbuf) CX->jbuf[0] = '\0';
    CX->jdepth = 0;
    if (depth_room(0)) return;
    CX->jdepth_first[0] = 1;
    CX->jdepth_start[0] = 0;
}

void nmzci_json_depth_free(void) {
    free(CX->jdepth_first);
    free(CX->jdepth_start);
    CX->jdepth_first = NULL;
    CX->jdepth_start = NULL;
    CX->jdepth = CX->jdepth_cap = 0;
}

/* k may be NULL inside an array */
void nmzci_json_str(const char *k, const char *v) {
    key(k);
    if (v) put_str(v);
    else puts_("null");
}

/* a text of n bytes, which may hold a NUL byte (a generated text: \u0000 in the JSON) */
void nmzci_json_strn(const char *k, const char *v, size_t n) {
    key(k);
    if (v) put_strn(v, n);
    else puts_("null");
}

void nmzci_json_num(const char *k, double v) {
    key(k);
    if (isfinite(v)) putf("%.17g", v);
    else puts_("null");
}

void nmzci_json_float(const char *k, float v) {
    key(k);
    if (isfinite(v)) putf("%.9g", (double)v);
    else puts_("null");
}

void nmzci_json_int(const char *k, long long v) {
    key(k);
    putf("%lld", v);
}

/* an int key that a step may write more than once (a step that uploads several files): the first time it is
 * written as nmzci_json_int does; again in the same object, its value becomes the sum, so the key is there once */
void nmzci_json_add_int(const char *k, long long v) {
    size_t i = CX->jdepth_cap ? CX->jdepth_start[CX->jdepth] : 0, kl = strlen(k);
    int d = 0;
    while (CX->jbuf && i < CX->jlen) {
        char c = CX->jbuf[i];
        if (c == '"') { /* a string: a key of this object when it is k and ": " follows */
            size_t e = i + 1;
            while (e < CX->jlen && CX->jbuf[e] != '"') e += CX->jbuf[e] == '\\' ? 2 : 1;
            if (d == 0 && e - i - 1 == kl && !memcmp(CX->jbuf + i + 1, k, kl) && e + 2 < CX->jlen &&
                !memcmp(CX->jbuf + e + 1, ": ", 2)) {
                size_t at = e + 3, end = at;
                char num[32], *rest;
                long long old;
                size_t rl, nl;
                while (end < CX->jlen && (CX->jbuf[end] == '-' || (CX->jbuf[end] >= '0' && CX->jbuf[end] <= '9'))) end++;
                if (end == at || end - at >= sizeof num) break;
                memcpy(num, CX->jbuf + at, end - at);
                num[end - at] = '\0';
                old = strtoll(num, NULL, 10);
                nl = (size_t)snprintf(num, sizeof num, "%lld", old + v);
                rl = CX->jlen - end;
                if (!(rest = malloc(rl + 1))) return;
                memcpy(rest, CX->jbuf + end, rl);
                CX->jlen = at;
                put(num, nl);
                put(rest, rl);
                free(rest);
                for (d = 0; d <= CX->jdepth; d++)
                    if (CX->jdepth_start[d] > at) CX->jdepth_start[d] += nl - (end - at);
                return;
            }
            i = e + 1;
            continue;
        }
        if (c == '{' || c == '[') d++;
        else if (c == '}' || c == ']') d--;
        i++;
    }
    nmzci_json_int(k, v);
}

void nmzci_json_bool(const char *k, int v) {
    key(k);
    puts_(v ? "true" : "false");
}

void nmzci_json_null(const char *k) {
    key(k);
    puts_("null");
}

void nmzci_json_begin_obj(const char *k) {
    key(k);
    puts_("{");
    deeper();
}

void nmzci_json_end_obj(void) {
    puts_("}");
    if (CX->jdepth > 0) CX->jdepth--;
}

void nmzci_json_begin_arr(const char *k) {
    key(k);
    puts_("[");
    deeper();
}

void nmzci_json_end_arr(void) {
    puts_("]");
    if (CX->jdepth > 0) CX->jdepth--;
}

void nmzci_json_floats(const char *k, const float *v, int64_t n) {
    int64_t i;
    nmzci_json_begin_arr(k);
    for (i = 0; i < n; i++) nmzci_json_float(NULL, v[i]);
    nmzci_json_end_arr();
}

/* ------------------------------------------------- the run's one object */

typedef nmzci_sbuf sbuf;


static void sb_put(sbuf *b, const char *s, size_t n) {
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

static void sb_puts(sbuf *b, const char *s) { sb_put(b, s, strlen(s)); }

static void sb_str(sbuf *b, const char *s, size_t n) {
    const unsigned char *p = (const unsigned char *)s;
    size_t i;
    char e[8];
    sb_puts(b, "\"");
    for (i = 0; i < n; i++) {
        unsigned c = p[i];
        if (c == '"' || c == '\\') {
            e[0] = '\\';
            e[1] = (char)c;
            sb_put(b, e, 2);
        } else if (c == '\n') sb_puts(b, "\\n");
        else if (c == '\t') sb_puts(b, "\\t");
        else if (c == '\r') sb_puts(b, "\\r");
        else if (c < 0x20) {
            snprintf(e, sizeof e, "\\u%04x", c);
            sb_puts(b, e);
        } else sb_put(b, (const char *)p + i, 1);
    }
    sb_puts(b, "\"");
}

static char *dup_n(const char *s, size_t n) {
    char *d = malloc(n + 1);
    if (d) {
        memcpy(d, s, n);
        d[n] = '\0';
    }
    return d;
}

static void set_error(const char *msg, size_t mn, const char *hint, size_t hn, const char *code) {
    if (CX->jerr_msg) return; /* the first one: what went wrong first */
    CX->jerr_msg = dup_n(msg, mn);
    CX->jerr_hint = hint ? dup_n(hint, hn) : NULL;
    CX->jerr_code = code && *code ? dup_n(code, strlen(code)) : NULL;
}

/* (round 6a) the error object's "code": the server's own code of the error (its name, "conflict", "not_found"),
 * for programs; the text says it in words, without it */
static void put_code(sbuf *b, const char *code) {
    if (!code || !*code) return;
    sb_puts(b, ", \"code\": ");
    sb_str(b, code, strlen(code));
}

int nmzci_json_lines(void) { return CX->json_on == CLI_JSON_LINES; }

/* an error outside every step (the command line, client.conf): the run's error */
void nmzci_json_run_error(const char *msg, const char *hint) {
    CX->jall_ok = 0;
    set_error(msg, strlen(msg), hint, hint ? strlen(hint) : 0, NULL); /* (kept in text mode too: the run's result) */
}

/* after a command: its step. The text it printed is not kept (the fields say it); from its stderr the
 * "error: " line, the "hint: " line after it, and the notes ("note:", "warning:") when there are some. */
void nmzci_json_step(const char *name, int rc, const char *err_text) {
    sbuf b = {NULL, 0, 0}, notes = {NULL, 0, 0};
    const char *p = err_text ? err_text : "", *em = NULL, *eh = NULL;
    size_t emn = 0, ehn = 0;
    int n_notes = 0;
    while (*p) {
        const char *e = strchr(p, '\n');
        size_t n = e ? (size_t)(e - p) : strlen(p), m = n && p[n - 1] == '\r' ? n - 1 : n;
        if (m >= 7 && !strncmp(p, "error: ", 7)) {
            em = p + 7;
            emn = m - 7;
            eh = NULL;
        } else if (m >= 6 && !strncmp(p, "hint: ", 6) && em) {
            eh = p + 6;
            ehn = m - 6;
        } else if (m > 0) {
            const char *t = p;
            size_t tn = m;
            if (tn >= 6 && !strncmp(t, "note: ", 6)) t += 6, tn -= 6;
            if (n_notes++) sb_puts(&notes, ", ");
            sb_str(&notes, t, tn);
        }
        p = e ? e + 1 : p + n;
    }
    sb_puts(&b, "{\"step\": ");
    sb_str(&b, name, strlen(name));
    sb_puts(&b, rc == 0 ? ", \"ok\": true" : ", \"ok\": false");
    if (CX->jbuf && CX->jlen) {
        sb_puts(&b, ", ");
        sb_put(&b, CX->jbuf, CX->jlen);
    }
    if (n_notes) {
        sb_puts(&b, ", \"notes\": [");
        if (notes.p) sb_puts(&b, notes.p);
        sb_puts(&b, "]");
    }
    if (rc != 0) {
        static const char k_failed[] = "the command failed";
        if (!em) em = k_failed, emn = sizeof k_failed - 1;
        const char *code = CX->failure.reached && CX->failure.name[0] ? CX->failure.name : NULL;
        sb_puts(&b, ", \"error\": {\"message\": ");
        sb_str(&b, em, emn);
        if (eh) {
            sb_puts(&b, ", \"hint\": ");
            sb_str(&b, eh, ehn);
        }
        put_code(&b, code);
        sb_puts(&b, "}");
        CX->jall_ok = 0;
        set_error(em, emn, eh, ehn, code);
    }
    sb_puts(&b, "}");
    if (CX->json_on == CLI_JSON_LINES) { /* a stream: the step now, on its own line */
        if (b.p) nmzci_printf("%s\n", b.p);
        nmzci_flush(NMZC_OUT);
    }
    if (b.p) { /* the run's steps (written at its end with --json), and the result of this one */
        if (!CX->no_run_object) {
            if (CX->jn_steps) sb_puts(&CX->jsteps, ", ");
            sb_puts(&CX->jsteps, b.p);
        }
        free(CX->last_step);
        CX->last_step = b.p;
        b.p = NULL;
        if (CX->cb.event) {
            nmzc_event ev;
            memset(&ev, 0, sizeof ev);
            ev.kind = NMZC_EVENT_STEP;
            ev.step_json = CX->last_step;
            CX->cb.event(CX->cb.user, &ev);
        }
    }
    CX->jn_steps++;
    free(b.p);
    free(notes.p);
    nmzci_json_reset();
}

/* the end of the run: its one object (--json). With --jsonl the steps are out already; an error outside every
 * step gets a line of its own. */
/* NEUROMZ_TIMING=1 with --json: the timings as the run's "timings", [{"at", "step", "what"}, ...] */

void nmzci_json_timing(double at, double step, const char *what) {
    char num[64];
    if (!CX->json_on) return;
    if (CX->jtimings.n) sb_puts(&CX->jtimings, ", ");
    snprintf(num, sizeof num, "{\"at\": %.6f, \"step\": %.6f, \"what\": ", at, step);
    sb_puts(&CX->jtimings, num);
    sb_str(&CX->jtimings, what, strlen(what));
    sb_puts(&CX->jtimings, "}");
}

void nmzci_json_finish(const nmzci_state *st, int rc) {
    sbuf b = {NULL, 0, 0};
    int ok = rc == 0 && CX->jall_ok;
    if (!CX->json_on) return;
    if (CX->json_on == CLI_JSON_LINES) {
        if (!ok && CX->jerr_msg && CX->jn_steps == 0) {
            sb_puts(&b, "{\"ok\": false, \"error\": {\"message\": ");
            sb_str(&b, CX->jerr_msg, strlen(CX->jerr_msg));
            if (CX->jerr_hint) {
                sb_puts(&b, ", \"hint\": ");
                sb_str(&b, CX->jerr_hint, strlen(CX->jerr_hint));
            }
            put_code(&b, CX->jerr_code);
            sb_puts(&b, "}}");
            nmzci_printf("%s\n", b.p);
        }
        free(b.p);
        nmzci_flush(NMZC_OUT);
        return;
    }
    b.p = nmzci_json_run_object(st, rc, 1);
    if (b.p) nmzci_printf("%s\n", b.p);
    nmzci_flush(NMZC_OUT);
    free(b.p);
    free(CX->jsteps.p);
    CX->jsteps.p = NULL;
    CX->jsteps.n = CX->jsteps.cap = 0;
    free(CX->jerr_msg);
    free(CX->jerr_hint);
    free(CX->jerr_code);
    CX->jerr_msg = CX->jerr_hint = CX->jerr_code = NULL;
}

/* the run's object (malloc'd); timings: NEUROMZ_TIMING's, taken (they are written once) */
char *nmzci_json_run_object(const nmzci_state *st, int rc, int timings) {
    sbuf b = {NULL, 0, 0};
    char num[32];
    int ok = rc == 0 && CX->jall_ok;
    sb_puts(&b, ok ? "{\"ok\": true" : "{\"ok\": false");
    sb_puts(&b, ", \"server\": ");
    if (st && st->remote.active) {
        sb_puts(&b, "{\"host\": ");
        snprintf(num, sizeof num, ":%d", st->remote.port);
        {
            char hp[300];
            snprintf(hp, sizeof hp, "%s%s", st->remote.host, num);
            sb_str(&b, hp, strlen(hp));
        }
        sb_puts(&b, ", \"profile\": ");
        if (NMZCI_S(st->remote.profile)[0]) sb_str(&b, st->remote.profile, strlen(st->remote.profile));
        else sb_puts(&b, "null");
        if (NMZCI_S(st->remote.project)[0]) {
            sb_puts(&b, ", \"project\": ");
            sb_str(&b, NMZCI_S(st->remote.project), strlen(NMZCI_S(st->remote.project)));
        }
        sb_puts(&b, "}");
    } else {
        sb_puts(&b, "null");
    }
    sb_puts(&b, ", \"model\": ");
    if (st && st->remote.active && NMZCI_S(st->remote.model)[0]) {
        sb_puts(&b, "{\"name\": ");
        sb_str(&b, NMZCI_S(st->remote.model), strlen(NMZCI_S(st->remote.model)));
        if (st->remote.from_file && st->remote.from_file[0]) {
            char *abs = nmzci_abspath(st->remote.from_file);
            sb_puts(&b, ", \"file\": ");
            sb_str(&b, abs ? abs : st->remote.from_file, strlen(abs ? abs : st->remote.from_file));
            free(abs);
        }
        sb_puts(&b, "}");
    } else if (st && !st->remote.active && st->net) {
        sb_puts(&b, "{");
        if (st->path) {
            char *abs = nmzci_abspath(st->path);
            sb_puts(&b, "\"file\": ");
            sb_str(&b, abs ? abs : st->path, strlen(abs ? abs : st->path));
            free(abs);
            sb_puts(&b, ", ");
        }
        snprintf(num, sizeof num, "%zu", nmz_net_param_count(st->net));
        sb_puts(&b, "\"params\": ");
        sb_puts(&b, num);
        if (st->dirty) sb_puts(&b, ", \"unsaved\": true");
        sb_puts(&b, "}");
    } else {
        sb_puts(&b, "null");
    }
    sb_puts(&b, ", \"steps\": [");
    if (CX->jsteps.p) sb_puts(&b, CX->jsteps.p);
    sb_puts(&b, "]");
    if (timings && CX->jtimings.p) { /* NEUROMZ_TIMING=1 */
        sb_puts(&b, ", \"timings\": [");
        sb_puts(&b, CX->jtimings.p);
        sb_puts(&b, "]");
        free(CX->jtimings.p);
        CX->jtimings.p = NULL;
        CX->jtimings.n = CX->jtimings.cap = 0;
    }
    if (!ok) {
        const char *m = CX->jerr_msg ? CX->jerr_msg : "the command failed";
        sb_puts(&b, ", \"error\": {\"message\": ");
        sb_str(&b, m, strlen(m));
        if (CX->jerr_hint) {
            sb_puts(&b, ", \"hint\": ");
            sb_str(&b, CX->jerr_hint, strlen(CX->jerr_hint));
        }
        put_code(&b, CX->jerr_code);
        sb_puts(&b, "}");
    }
    sb_puts(&b, "}");
    return b.p;
}

/* the object written when the run is stopped from outside (Ctrl-C ends the program): the run's object so far,
 * "ok": false, "stopped": true and the stop's message as the error; lines 1 (--jsonl): one line of them; lines 2:
 * the object with "steps": [] (its steps left out). malloc'd, ended by a newline */
char *nmzci_json_stopped_object(const nmzci_state *st, int lines, const char *message) {
    sbuf b = {NULL, 0, 0};
    char *run, *msg = CX->jerr_msg, *hint = CX->jerr_hint, *code = CX->jerr_code, *steps = CX->jsteps.p;
    if (!message) message = "stopped";
    if (lines == 1) {
        sb_puts(&b, "{\"ok\": false, \"stopped\": true, \"error\": {\"message\": ");
        sb_str(&b, message, strlen(message));
        sb_puts(&b, "}}\n");
        return b.p;
    }
    CX->jerr_msg = (char *)message;
    CX->jerr_hint = CX->jerr_code = NULL;
    if (lines == 2) CX->jsteps.p = NULL;
    run = nmzci_json_run_object(st, 1, 0);
    CX->jsteps.p = steps;
    CX->jerr_msg = msg;
    CX->jerr_hint = hint;
    CX->jerr_code = code;
    if (!run) return NULL;
    sb_puts(&b, "{\"ok\": false, \"stopped\": true");
    sb_puts(&b, run + strlen("{\"ok\": false"));
    sb_puts(&b, "\n");
    free(run);
    return b.p;
}

/* the training result (local and remote) */
void nmzci_json_train(const nmz_train_result *r, int files, int64_t samples) {
    nmzci_json_int("files", files);
    nmzci_json_int("samples", samples);
    nmzci_json_int("epochs", r->epochs);
    nmzci_json_num("loss", r->loss);
    nmzci_json_num("accuracy", r->accuracy);
    nmzci_json_num("val_loss", r->val_loss);
    nmzci_json_num("val_accuracy", r->val_accuracy);
    if (!isnan(r->psnr)) { /* an image output's (C:out), the kept epoch's: as the text output prints them */
        nmzci_json_num("psnr", r->psnr);
        nmzci_json_num("val_psnr", r->val_psnr);
    }
    nmzci_json_int("best_epoch", r->best_epoch);
    nmzci_json_bool("converged", r->converged);
    if (r->measured_in_training) nmzci_json_bool("measured_in_training", 1); /* (2.3.0) as the one epoch trained */
    nmzci_json_int("norm_fit_rows", r->norm_fit_rows);
    if (r->n_train > 0) { /* how many train and validate, and how they were chosen */
        nmzci_json_int("train_samples", r->n_train);
        nmzci_json_int("val_samples", r->n_val);
        nmzci_json_bool("val_random", r->val_random);
    }
}

/* one epoch of the history (train's "history" array) */
void nmzci_json_epoch(const nmz_epoch_info *e) {
    nmzci_json_begin_obj(NULL);
    nmzci_json_int("epoch", e->epoch);
    nmzci_json_num("loss", e->loss);
    nmzci_json_num("accuracy", e->accuracy);
    nmzci_json_num("val_loss", e->val_loss);
    nmzci_json_num("val_accuracy", e->val_accuracy);
    if (!isnan(e->psnr)) { /* an image output's */
        nmzci_json_num("psnr", e->psnr);
        nmzci_json_num("val_psnr", e->val_psnr);
    }
    nmzci_json_float("lr", e->learning_rate);
    nmzci_json_bool("improved", e->improved);
    if (e->measured_in_training) nmzci_json_bool("measured_in_training", 1); /* (2.3.0) */
    if (e->val_part_loss && e->n_val_parts > 0) { /* (round 6a) each validation file's, in their order */
        int k;
        nmzci_json_begin_arr("val_losses");
        for (k = 0; k < e->n_val_parts; k++) nmzci_json_num(NULL, e->val_part_loss[k]);
        nmzci_json_end_arr();
        nmzci_json_begin_arr("val_accuracies");
        for (k = 0; k < e->n_val_parts; k++) nmzci_json_num(NULL, e->val_part_accuracy ? e->val_part_accuracy[k] : NAN);
        nmzci_json_end_arr();
    }
    if (e->val_auc && e->n_val_auc > 0) { /* the epoch's AUC per bce output */
        int64_t k;
        nmzci_json_begin_arr("val_auc");
        for (k = 0; k < e->n_val_auc; k++) nmzci_json_num(NULL, e->val_auc[k]);
        nmzci_json_end_arr();
        if (e->val_output_accuracy) {
            nmzci_json_begin_arr("val_output_accuracy");
            for (k = 0; k < e->n_val_auc; k++) nmzci_json_num(NULL, e->val_output_accuracy[k]);
            nmzci_json_end_arr();
        }
    }
    nmzci_json_end_obj();
}
