/* ctx.h — a context's state (nmzc_ctx), private to the layer. Every value a command keeps between calls is
 * here: nothing lives in a global. The functions of the layer find the context of the call in progress with
 * nmzci_cur(): each interface function sets it for its thread (NMZC_ENTER) and puts the one before back
 * (NMZC_LEAVE), so a callback may call into another context. */
#ifndef NMZC_CTX_H
#define NMZC_CTX_H

#include <signal.h>
#include <stddef.h>

#include "client.h"
#include "neuromz_client.h"

typedef struct nmzci_sbuf {
    char *p;
    size_t n, cap;
} nmzci_sbuf;

void nmzci_sbuf_put(nmzci_sbuf *b, const char *s, size_t n);
void nmzci_sbuf_free(nmzci_sbuf *b);

/* why the last command failed (nmzc_failure_get): its texts whole, in memory of their own */
typedef struct nmzci_failure {
    int failed, reached, code;
    char *message, *server_message; /* NULL = "" */
    char name[64]; /* an error's name (§11's words, 20 bytes at most) */
    char *job;     /* a job id (nmzp_error_job; whole, malloc'd, NULL = "": it was job[32]) */
    int64_t retry_after_s;
} nmzci_failure;

struct nmzc_ctx {
    nmzc_callbacks cb;
    char *program, *program_version, *program_build;
    int stdout_terminal, stdin_terminal, progress;
    nmzci_state st;
    char **owned_argv; /* nmzc_start's: ~ expanded */
    int owned_argc;
    char **start_rest;
    char **start_argv; /* nmzc_start's words: its own list of them (the caller's is not changed) */
    int started; /* nmzc_start ran (nmzc_run starts a session of its own without it) */
    /* Two threads may call into one context (round 5d): every call that enters it (NMZC_ENTER) holds its lock until it
     * leaves, so such calls run one after the other (a thread that holds it may take it again: a callback may call
     * in). When the last of them leaves, the link and the session are written into view (under view_lock), for a
     * thread that asks while another one's call runs (nmzc_link_get, nmzc_session_get, nmzc_failure_get: they do not
     * wait for it). The view's texts are its own, replaced at each publish; a caller is given copies of its own. */
    nmzci_lock *lock, *view_lock;
    int lock_depth, dying;
    nmzc_link view_link;
    nmzc_session view_session;
    nmzc_failure view_failure;
    int cpu_kernels, gpu_driver; /* this context's: in force on its thread while it runs (-1: the process's) */
    char *cuda_module;           /* this context's cuda_module (NULL: none), where the library looks while it runs */

    /* stopping */
    volatile sig_atomic_t stop_flag;
    int stop_kind; /* the stoppable work running (NMZC_STOP_*), 0 none */

    /* output: a command's, captured while the output is JSON; its messages kept for its result */
    int capturing;
    nmzci_sbuf cap_out, cap_err;
    int recording;        /* a command runs: its messages are kept */
    nmzci_sbuf rec_err;
    char *last_out, *last_err; /* the last command's captured output (nmzc_result_text) */
    char *last_step;           /* the last command's result object */

    /* json.c */
    int json_on;
    char *jbuf;
    size_t jlen, jcap;
    int *jdepth_first;     /* (as deep as the values go: [jdepth_cap]) */
    size_t *jdepth_start;  /* where each open object or array begins in jbuf (nmzci_json_add_int) */
    int jdepth, jdepth_cap;
    nmzci_sbuf jsteps;
    int jn_steps, jall_ok;
    char *jerr_msg, *jerr_hint;
    char *jerr_code; /* (round 6a) the server's error code of the run's error (its name: "conflict"), NULL: none */
    nmzci_sbuf jtimings;

    /* options.c */
    int verbose, full, explain, cl_verbose, cl_full, cl_explain;
    /* print.c */
    int ascii;
    /* commands.c */
    const nmzci_state *trace_no_weights;
    int help_failed;
    int run_depth;
    /* remote.c */
    int gpu_driver_noted;
    char *detach_msg;                  /* (whole, malloc'd: it was detach_msg[300]) */
    int detach_depth; /* following a job: its begins not yet ended (a wait in parts nests them: one stoppable wait) */
    char *job_told, *job_state_told;   /* the last NMZC_EVENT_JOB (malloc'd; NULL = none) */
    /* remote_config.c */
    char *conf[NMZCI_CONF_N]; /* client.conf's preferences as it has them (malloc'd, NULL = not set) */
    int conf_warned;
    /* the settings of client.conf that are numbers, in force (ctx.c: start) */
    int64_t checkpoint_minutes, transfer_retries, hashes_kept, poll_ms, detach_wait_s, history; /* (ints before round 5d) */
    int64_t page_size; /* client.conf's page_size (round 5d: it was 1000, fixed) */
    int64_t generate_attempts; /* client.conf's generate_attempts (round 5d: it was 50, fixed) */
    int64_t max_payload_values, max_payload_depth; /* client.conf's (round 5e: the protocol's 262144 and 32, fixed) */
    int64_t coll[10]; /* (round 6d) client.conf's collections.* in NMZCI_CONF_COLL_CHUNK's order (nmzci_coll_setting) */
    int conf_has_text;                    /* nmzc_profile_read_text: client.conf is this text (NULL: no file), */
    const char *conf_text, *conf_text_path; /* at that path */
    char server_buf[400];                  /* (room for the host and a profile's name) */
    char *where_buf;                       /* nmzci_remote_where's (malloc'd, only ever grown: a pointer it gave */
    size_t where_room;                     /* stays good while the text is the same; it was where_buf[1000]) */
    char *on_text;                         /* nmzci_remote_on's last (malloc'd: it was on_buf[1200]) */
    /* remote_data.c */
    struct {
        char *name, *path;
    } *names;
    int n_names, cap_names;
    char **kept;      /* nmzci_remote_data's dataset names, whole, each once (malloc'd: the callers' ds[96] before) */
    size_t n_kept, cap_kept;
    char *with_files; /* nmzci_with_files' last text */
    /* util.c */
    char fmt_out[4][32];
    int fmt_out_k;
    int timing;
    double t_start, t_last;
    char *phrase; /* nmzci_job_state_phrase's last (malloc'd) */
    /* the caller's: nmzc_options, nmzc_set_password */
    char *stop_name;
    int no_run_object; /* nmzc_options' */
    int reply_timeout_default_ms; /* nmzc_options' reply_timeout_ms */
    char *stopped_by; /* nmzci_stopped_by's (malloc'd: the stop's name whole) */
    char *password;
    /* why the last command failed (nmzc_failure_get) */
    nmzci_failure failure;
    /* a file on its way (NMZC_PROGRESS_BYTES) */
    int transfer;
    char *transfer_file; /* (whole, malloc'd: it was transfer_file[1024]) */
    long long transfer_done, transfer_size;
    long long transfer_from; /* (round 6a) where it began (a resumed one: what had arrived), for its pace */
    double transfer_start, transfer_told;
    int transfer_stopped; /* (the transfer that was: NMZC_TRANSFER_*) */
    int escape_out;
};

/* the context of the call in progress on this thread (never NULL inside the layer) */
nmzc_ctx *nmzci_cur(void);
nmzc_ctx *nmzci_enter(nmzc_ctx *ctx); /* returns the one before */
void nmzci_leave(nmzc_ctx *before);
#define NMZC_ENTER(ctx) nmzc_ctx *nmzci_before = nmzci_enter(ctx)
#define NMZC_LEAVE() nmzci_leave(nmzci_before)
#define CX (nmzci_cur())

/* the stop of stoppable work: on = begins (the flag cleared) or ends; kind NMZC_STOP_*; message: DETACH's */
void nmzci_stoppable(int kind, int on, const char *message);
/* the same within work of that kind that goes on (a wait that follows its job in parts): the event alone, a stop
 * asked for meanwhile still asked */
void nmzci_stoppable_inner(int kind, int on, const char *message);
int nmzci_stopped(void); /* asked to stop (nmzc_request_stop, the stop callback) */
int nmzci_wait_ms(int ms); /* a wait that a stop ends at once: 1 = it was stopped */
const volatile sig_atomic_t *nmzci_stop_flag(void);
/* a progress event */
void nmzci_progress(const nmzc_progress *p);
/* A file on its way (NMZC_TRANSFER_*): `size` bytes in all (0: not known), `done` of them there already (a resumed
 * transfer). nmzci_transfer_add counts n more: 1 = the caller asks to stop it (its stop callback; a terminal's
 * Ctrl-C does not), and the transfer breaks off. Begin another or end it. */
void nmzci_transfer_begin(int transfer, const char *file, long long size, long long done);
int nmzci_transfer_add(long long n);
void nmzci_transfer_size(long long size); /* it is known now */
void nmzci_transfer_end(void);
/* 1 = the caller stopped a transfer of this command: what ("upload", "download") and its file */
int nmzci_transfer_stopped(const char **what, const char **file);
/* a chat's answer begins or ends (NMZC_EVENT_TURN), failed or not */
void nmzci_turn(int on, int failed);
/* a followed job's state (NMZC_EVENT_JOB), told when it is another than the last one told of that job */
void nmzci_job_state(const char *job, const char *state, const char *waiting);
/* no state of this job was told yet, and a program listens to events (else there is no need to ask for one) */
int nmzci_job_state_wanted(const char *job);
/* how the message of a stop begins: "Stopped (Ctrl-C)", or with the caller's name for what stops ("": "Stopped") */
const char *nmzci_stopped_by(void);
/* the caller's options: a profile's password key is taken; the password it gave ("" = none) */
const char *nmzci_given_password(void);
/* a server's error, for nmzc_failure_get */
void nmzci_note_failure(int code, const char *name, const char *message, const char *job, int64_t retry_after_s);
/* the context's failure: none (its texts freed); or failed, with this message (n bytes of it) */
void nmzci_failure_clear(nmzc_ctx *c);
void nmzci_failure_message(nmzc_ctx *c, const char *message, size_t n);

#endif
