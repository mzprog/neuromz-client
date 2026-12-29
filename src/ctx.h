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

#define CLI_MAX_NAMES 256

struct nmzc_ctx {
    nmzc_callbacks cb;
    char *program, *program_version, *program_build;
    int stdout_terminal, stdin_terminal, progress;
    nmzci_state st;
    char **owned_argv; /* nmzc_start's: ~ expanded */
    int owned_argc;
    char **start_rest;
    int started; /* nmzc_start ran (nmzc_run starts a session of its own without it) */
    int cpu_kernels, gpu_driver; /* this context's: in force on its thread while it runs (-1: the process's) */
    char cuda_module[1024];      /* this context's cuda_module ("": none), where the library looks while it runs */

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
    int jdepth_first[32];
    size_t jdepth_start[32]; /* where each open object or array begins in jbuf (nmzci_json_add_int) */
    int jdepth;
    nmzci_sbuf jsteps;
    int jn_steps, jall_ok;
    char *jerr_msg, *jerr_hint;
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
    char detach_msg[300];
    char job_told[32], job_state_told[24]; /* the last NMZC_EVENT_JOB */
    /* remote_config.c */
    char conf_kernels[16], conf_gpu_driver[16], conf_cudnn_path[1024], conf_compress[8], conf_compress_level[8];
    char conf_reply_timeout[24];
    char conf_cuda_module[1024];
    int conf_warned;
    int conf_has_text;                    /* nmzc_profile_read_text: client.conf is this text (NULL: no file), */
    const char *conf_text, *conf_text_path; /* at that path */
    char server_buf[400], on_buf[1200], where_buf[1000];
    /* remote_data.c */
    struct {
        char name[96];
        char *path;
    } names[CLI_MAX_NAMES];
    int n_names;
    /* util.c */
    char fmt_out[4][32];
    int fmt_out_k;
    int timing;
    double t_start, t_last;
    char phrase[64];
    /* the caller's: nmzc_options, nmzc_set_password */
    char *stop_name;
    int no_run_object; /* nmzc_options' */
    int reply_timeout_default_ms; /* nmzc_options' reply_timeout_ms */
    char stopped_by[64];
    char *password;
    /* why the last command failed (nmzc_failure_get) */
    nmzc_failure failure;
    /* a file on its way (NMZC_PROGRESS_BYTES) */
    int transfer;
    char transfer_file[1024];
    long long transfer_done, transfer_size;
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
void nmzci_note_failure(int code, const char *name, const char *message, const char *job, long retry_after_s);

#endif
