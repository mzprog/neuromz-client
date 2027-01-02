/* neuromz_client.h — the NeuroMZ command layer: every command of the `neuromz` program, for any program.
 *
 * A program creates a context (nmzc_create) with its callbacks, gives it a command line or a command, and
 * gets back what the command printed (through the write callback) and its result as data (a JSON object,
 * nmzc_result). The layer never prints, never reads a terminal and keeps no state outside its contexts;
 * long work reports its progress through the event callback and stops when asked (nmzc_request_stop, or
 * the stop callback). Several threads use one context each; two threads may also call into one context (since
 * 2.0.0's round 5d): a call waits until the other thread's call into it has ended, and nmzc_link_get,
 * nmzc_session_get and nmzc_failure_get do not wait: while another thread's call runs they tell the link, the session
 * and the failure as the last call that ended left them. What they and nmzc_result give is the caller's own copy (free
 * it: nmzc_link_free, nmzc_session_free, nmzc_failure_free, free), so nothing of the context's is read after its lock
 * is given back. A callback may call into its own context again (not into one that another thread is in while that
 * thread waits for it).
 *
 * The commands, their options and their text are those of the `neuromz` program (its `help`); the result
 * objects are those of its --json output (neuromz-cli's docs/JSON.md). */
#ifndef NEUROMZ_CLIENT_H
#define NEUROMZ_CLIENT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(NMZC_SHARED)
#if defined(NMZC_BUILDING)
#define NMZC_API __declspec(dllexport)
#else
#define NMZC_API __declspec(dllimport)
#endif
#elif defined(__GNUC__) && defined(NMZC_SHARED)
#define NMZC_API __attribute__((visibility("default")))
#else
#define NMZC_API
#endif

/* the layer's own version ("2.0.0-dev") and build ("SHA DATE") */
NMZC_API const char *nmzc_version(void);
NMZC_API const char *nmzc_build(void);

typedef struct nmzc_ctx nmzc_ctx;

/* ------------------------------------------------------------ what a command writes */

/* the streams of the write callback */
#define NMZC_OUT 1   /* the command's output (the program's standard output) */
#define NMZC_ERR 2   /* its messages: "error: ...", "hint: ...", "note: ...", "warning: ..." (standard error) */
#define NMZC_TRACE 3 /* NEUROMZ_TIMING's lines: never part of a result (standard error) */

/* ------------------------------------------------------------ events */

#define NMZC_EVENT_PROGRESS 1  /* a long command's progress (nmzc_progress) */
#define NMZC_EVENT_STOPPABLE 2 /* work that can be stopped begins (on = 1) or ends (on = 0) */
#define NMZC_EVENT_STEP 3      /* a command ended: its result object (step_json) */
#define NMZC_EVENT_TURN 4      /* a chat's answer begins (on = 1), after the agent's prefix, or ends (on = 0; stop = 1:
                                * it failed, and an error follows) */
#define NMZC_EVENT_JOB 5       /* a server's job that the command follows or waits for is in another state: job, state
                                * ("queued", "held", "preparing", "running", "succeeded", ...) and waiting (why it
                                * waits: the server's words, or "after ID"; NULL: it does not say). These come
                                * whatever options.progress says, and while the command's output is quiet */

/* what a progress event says */
#define NMZC_PROGRESS_LINE 1  /* where the run is: epoch, part done, phase, losses, times */
#define NMZC_PROGRESS_TEXT 2  /* a line of text instead (a job that waits, prepares, uploads) */
#define NMZC_PROGRESS_CLEAR 3 /* the line is done with: a message, or the command's end, follows */
#define NMZC_PROGRESS_BYTES 4 /* a file on its way: read for its hash, sent, or received (transfer, done, size,
                               * file, elapsed). These come whatever options.progress says; a terminal may ignore
                               * them */

/* what a file on its way is at (NMZC_PROGRESS_BYTES) */
#define NMZC_TRANSFER_READING 1   /* read for its SHA-256: the server may hold it already */
#define NMZC_TRANSFER_SENDING 2   /* sent to the server */
#define NMZC_TRANSFER_RECEIVING 3 /* received from it */

typedef struct nmzc_progress {
    int what;          /* NMZC_PROGRESS_* */
    int now;           /* 1: a change worth showing at once (a new phase or epoch); 0: one of many */
    int64_t epoch;     /* the epoch running, 1-based (0: not known; a long before 2.0.0's round 5c) */
    int max_epochs;    /* the run's epochs (0: not known) */
    double fraction;   /* the part of the run done, 0..1 (it never goes back; NMZC_PROGRESS_BYTES, round 6a: of the
                        * file, 0 when its size is not known) */
    const char *phase; /* what the epoch is at: "training 45%", "validating 45%", "saving"; "" between epochs */
    const char *lead;  /* a plan's "stage 6/87  ", else "" */
    const char *text;  /* NMZC_PROGRESS_TEXT: the text */
    int timed;         /* NMZC_PROGRESS_TEXT: show the time since the start after it */
    double loss, val;  /* the last epoch's losses (NaN: none yet) */
    double elapsed;    /* seconds since the run began */
    double left;       /* seconds left at the pace so far (-1: not known yet; NMZC_PROGRESS_BYTES too, since 2.0.0's
                        * round 6a: the file's rest at its pace so far, after its first second) */
    double after;      /* a plan's stages after this run, in seconds (-1: none) */
    int transfer;      /* NMZC_PROGRESS_BYTES: NMZC_TRANSFER_* */
    long long done, size; /* NMZC_PROGRESS_BYTES: the bytes of the file so far (from where a resumed transfer
                           * began) and of all of it (0: not known) */
    const char *file;  /* NMZC_PROGRESS_BYTES: the file here */
} nmzc_progress;

/* what stops when stoppable work is asked to stop */
#define NMZC_STOP_TRAIN 1    /* training: it stops after the mini-batch running, the model kept as it is */
#define NMZC_STOP_GENERATE 2 /* a generation (here or on a server): it ends with what it made */
#define NMZC_STOP_REPEATS 3  /* importance: it ends with the repeats it finished (asking again does no more) */
#define NMZC_STOP_DETACH 4   /* following a server's job: the job goes on there; `message` says how to follow it
                              * again, and the command returns 130 */
#define NMZC_STOP_CHOICE 5   /* (since 2.0.0's round 6b) the command waits for the user's choice (generate TEXT --top N
                              * reads a number with read_line): a stop ends the choosing with the text built so far. A
                              * terminal's program lets Ctrl-C break off the wait for the line (read_line returns NULL,
                              * or a line, which is not used) */

typedef struct nmzc_event {
    int kind; /* NMZC_EVENT_* */
    const nmzc_progress *progress;
    int on, stop;            /* NMZC_EVENT_STOPPABLE: begins/ends, NMZC_STOP_* */
    const char *message;     /* NMZC_STOP_DETACH: the line to show when the program is stopped there */
    const char *step_json;   /* NMZC_EVENT_STEP: the result object */
    const char *job, *state, *waiting; /* NMZC_EVENT_JOB */
} nmzc_event;

/* ------------------------------------------------------------ the context */

typedef struct nmzc_callbacks {
    void *user; /* given back to every callback */
    /* what a command prints, as it prints it: bytes of stream NMZC_OUT, NMZC_ERR or NMZC_TRACE */
    void (*write)(void *user, int stream, const char *text, size_t n);
    /* the end of a piece of output that belongs together (a line before a pause): a terminal flushes */
    void (*flush)(void *user, int stream);
    void (*event)(void *user, const nmzc_event *ev);
    /* polled by long work between its pieces (epochs, tokens, the parts of a file on its way): non-zero = stop (as
     * nmzc_request_stop). A wait for the server (a job followed or waited for, an answer) is not broken off by it:
     * nmzc_request_stop from another thread does that */
    int (*stop)(void *user);
    /* the next line of the user's input (chat, `predict --rows -`): malloc'd, without its newline; NULL at its end */
    char *(*read_line)(void *user);
    /* a password: the prompt shown, the answer into out (n bytes, NUL-terminated) without echo; 0 = got it */
    int (*read_secret)(void *user, const char *prompt, char *out, size_t n);
    /* an environment variable (UTF-8); NULL = not set. Without this callback: the process's environment */
    const char *(*getenv)(void *user, const char *name);
    /* before the context connects to a server (the profile's, or the one --host names): 0 = it may; else the
     * connection is not made and the command fails ("error: ... the connection is refused by PROGRAM"). A program's
     * tests refuse every server they did not start. Without this callback: every connection is made */
    int (*connect)(void *user, const char *host, int port);
    /* a password of any length (since 2.0.0's round 5a): the prompt shown, the answer without echo and without its
     * end of line, malloc'd (the layer wipes and frees it); NULL = none. Without this callback, read_secret is asked
     * into 512 bytes, as before */
    char *(*read_password)(void *user, const char *prompt);
    /* a yes or a no before a command deletes what it listed (since 2.0.0's round 5e: models delete, datasets delete,
     * datasets truncate): the question shown ("Delete these 3? [y/N] "), 1 = yes, 0 = no, -1 = there is no one to ask
     * (no terminal). Asked only while the output is text, and never with the command's --yes. Without this callback
     * (or -1) such a command deletes nothing without --yes and says so; its --dry-run lists what it would delete (with
     * --json, as data) and never asks */
    int (*confirm)(void *user, const char *question);
} nmzc_callbacks;

typedef struct nmzc_options {
    /* the program, as `version` names it: "neuromz-cli", "2.3.0", its build "SHA DATE" (NULL: the layer's) */
    const char *program, *program_version, *program_build;
    int stdout_terminal; /* the output is a terminal: `generate --run` lets its command write there itself */
    int stdin_terminal;  /* the input is a terminal: a password can be asked, the shell is interactive */
    int progress;        /* progress events (NMZC_EVENT_PROGRESS) while the output is text: a terminal's line */
    const char *stop_name;  /* what stops the work, in the message a stop ends with: "Stopped (Ctrl-C) ..." (NULL:
                             * "Ctrl-C"; "": "Stopped ..." alone) */
    int reply_timeout_ms; /* how long a server's answer is waited for when client.conf sets no reply_timeout_ms; 0: the
                           * neuromz program's 600000 */
    int no_run_object; /* the run's object is never wanted (nmzc_run_json, --json's end): the steps are not kept for
                        * it, and a context that runs commands for long stays as large as it was (nmzc_result has the
                        * last one) */
} nmzc_options;

/* a context: everything a session of commands has (its model, its server, its settings). cb and o are
 * copied (o's strings too); either may be NULL. NULL when out of memory */
NMZC_API nmzc_ctx *nmzc_create(const nmzc_callbacks *cb, const nmzc_options *o);
NMZC_API void nmzc_destroy(nmzc_ctx *ctx);

/* ------------------------------------------------------------ commands */

/* A whole command line, as the program takes it: `neuromz [OPTIONS] [CMD ARGS...]` without argv[0]'s
 * program (argv[0] is skipped, as in main). The global options are read (--json, --profile, -m FILE, ...),
 * the client configuration and the server are set up, and CMD runs (with -m's load before it and -o's save
 * after it). Without CMD nothing runs: *shell is set to 1 and the caller reads the commands (nmzc_run_line)
 * until their end. Returns the exit code so far (0 = ok; 2 = the command line or the configuration is wrong: why is in
 * nmzc_failure_get, as a command's failure is, since 2.0.0's round 5c).
 * Once a session (nmzc_finish ends it); nmzc_run without it starts one as `neuromz` alone would. The arguments
 * must stay valid until nmzc_finish. */
NMZC_API int nmzc_start(nmzc_ctx *ctx, int argc, char **argv, int *shell);

/* One command: argv[0] is its name ("train", "jobs", ...). 0 = it succeeded. The words stay the caller's, as they
 * were (before 2.0.0's round 5d some options were taken out of the caller's list itself, and a caller that freed the
 * list by its count freed some words twice); the same for nmzc_start's. */
NMZC_API int nmzc_run(nmzc_ctx *ctx, int argc, char **argv);

/* A line of the shell: split into words as the shell does (`help quoting`, ~ expanded) and run.
 * An empty line runs nothing; *ran (may be NULL) says whether a command ran. A line that cannot be split
 * writes "error: ..." and returns 1 (nmzc_failure_get has it). */
NMZC_API int nmzc_run_line(nmzc_ctx *ctx, const char *line, int *ran);

/* The words of a line as the shell splits them, ~ expanded (malloc'd; nmzc_free_words): their number, 0 for
 * an empty line, or -1 with *err set (static text) */
NMZC_API int nmzc_split_line(nmzc_ctx *ctx, const char *line, char ***words, const char **err);
NMZC_API void nmzc_free_words(char **words, int n);

/* The end of the session: with --json the run's object is written (NMZC_OUT). Returns the exit code. */
NMZC_API int nmzc_finish(nmzc_ctx *ctx, int rc);

/* Asks the long work running in ctx to stop (training, generation, importance, following a job): safe from
 * any thread and from a signal handler. */
NMZC_API void nmzc_request_stop(nmzc_ctx *ctx);

/* The password of the profile's user for the commands that follow, before its password_command and the
 * environment (as the user typed it in a dialog): copied, wiped with the context. NULL or "": none */
NMZC_API void nmzc_set_password(nmzc_ctx *ctx, const char *password);

/* ------------------------------------------------------------ results */

/* why the last command failed, in parts (a caller shows a server's own words, a hint of its own, a time to wait) */
typedef struct nmzc_failure {
    int failed;          /* it did */
    char *message;       /* its first error message, without "error: " ("" = none) */
    int reached;         /* a server answered: it refused or failed the request */
    int code;            /* then its error code (NMZP_E_*), */
    char name[64];       /* its name ("conflict": one of the protocol's §11 words, the longest 20 bytes), */
    char *server_message; /* and what it wrote (whole: they were message[1200] and server_message[1024], cut to fit,
                           * before 2.0.0's round 5a) */
    char *job;           /* the job the error is about ("" = none; whole: it was job[32] before 2.0.0's round 5d) */
    int64_t retry_after_s; /* a login locked after too many failures: the seconds to wait (0 = none; a long before
                            * 2.0.0's round 5c) */
} nmzc_failure;
/* From any thread. Its texts are whole, never NULL, and the caller's: free them with nmzc_failure_free (since 2.0.0's
 * round 5d: they were the context's, freed by its next call, and read without its lock). While another thread's call
 * runs it does not wait: the failure of the last call that ended. */
NMZC_API void nmzc_failure_get(const nmzc_ctx *ctx, nmzc_failure *f);
NMZC_API void nmzc_failure_free(nmzc_failure *f);

/* the last command's result: its JSON object ({"step", "ok", ..., "error"}); "" before any. Malloc'd: the caller frees
 * it (NULL: no memory; since 2.0.0's round 5d: it was the context's text, valid until the next command). It waits for
 * another thread's call into the context to end. */
NMZC_API char *nmzc_result(const nmzc_ctx *ctx);
/* the run's whole object so far (as --json writes it at the end): malloc'd, the caller frees it */
NMZC_API char *nmzc_run_json(nmzc_ctx *ctx, int rc);
/* what a program writes under --json or --jsonl when Ctrl-C ends it: malloc'd, ended by a newline. lines = 0
 * (--json): the run's object so far with "ok": false, "stopped": true and "error": {"message": message}; lines = 1
 * (--jsonl): one line {"ok": false, "stopped": true, "error": {"message": message}}; lines 2: the object of lines 0
 * with "steps": [] (a program that keeps the steps NMZC_EVENT_STEP gives puts them between its brackets, joined by
 * ", ": cheaper than the whole run again after each step). Built beforehand (also before
 * nmzc_start), so that a signal handler only writes it */
NMZC_API char *nmzc_stopped_json(nmzc_ctx *ctx, int lines, const char *message);
/* what nmzc_start's arguments ask for: 0 text, 1 --json, 2 --jsonl (before it runs a command) */
NMZC_API int nmzc_args_json(int argc, char **argv);
/* the last command's output while the output is JSON (--json, --jsonl), where it is not written:
 * stream NMZC_OUT or NMZC_ERR; "" otherwise. Malloc'd, as nmzc_result's (since 2.0.0's round 5d) */
NMZC_API char *nmzc_result_text(const nmzc_ctx *ctx, int stream);

/* the session as it stands */
typedef struct nmzc_session {
    int remote;          /* commands go to a server */
    char *host;          /* its host and port, the current model there ("" = none) */
    int port;
    char *model;
    char *file;          /* local: the current model's file (NULL = none) */
    int has_model;       /* local: a model is loaded */
    int unsaved;         /* local: changed since it was saved */
    int json;            /* 0 text, 1 --json, 2 --jsonl */
    int interactive;     /* the shell reads a terminal */
    int echo;            /* --echo: a piped shell shows each line it runs */
    char *marker;        /* --marker TEXT (NULL = none) */
    int quit;            /* `exit` or `quit` ran */
    char *server_line;   /* remote: "server HOST:PORT (PROFILE)", as a run names its server (NULL: local) */
    int64_t history;     /* client.conf's history: the lines a shell's line editor keeps (default 200; 2.0.0's round 5a; an int
                          * before round 5d) */
    char *user;          /* remote (2.0.0's round 6a): the name the server knows the user by (its WELCOME's: the account's,
                          * or the token's user) once connected, else the profile's user of a password login; "" = not
                          * known yet (a token's, before the first connection), never NULL. Never a token */
} nmzc_session;
/* From any thread. Its texts are the caller's: free them with nmzc_session_free (since 2.0.0's round 5d: they were the
 * context's own, changed by the next command). A thread that asks while another one's call runs is told the session
 * as the last call left it (it does not wait). */
NMZC_API void nmzc_session_get(const nmzc_ctx *ctx, nmzc_session *s);
NMZC_API void nmzc_session_free(nmzc_session *s);

/* the files a pattern matches, as the commands read FILE arguments (*, ?, [...]), sorted bytewise; dirs: folders
 * too (a shell's completion). 0 = ok (also with none); free the list with nmzc_free_words */
NMZC_API int nmzc_glob(const char *pattern, int dirs, char ***out, int *n);
/* 1: a folder */
NMZC_API int nmzc_is_dir(const char *path);

/* a duration as the commands print it: 3.2s, 42s, 1m 40s, 1h 40m 0s, 2d 2h 0m 0s */
NMZC_API const char *nmzc_format_duration(double seconds, char *buf, size_t len);
/* a typed age: a whole number and its unit, s, m, h or d (90m, 72h, 3d; 0 alone) in seconds; -1 when it is
 * not one */
NMZC_API long long nmzc_parse_duration(const char *s);

/* ------------------------------------------------------------ the server, asked directly */

/* For a program that shows a server's data itself (NeuroMZ Lab): requests on the session's connection, made and logged
 * in as for the commands (the profile or --host, its login, nmzc_set_password, the connect callback). Requests and
 * answers are the protocol's (nmzp.h, neuromz-protocol): the program writes the request map with nmzp_mw ("op", the
 * project where it applies, its arguments) and reads the answer's value. Nothing is written: why one failed is in
 * nmzc_failure_get, as a command's would be (a server's own words in server_message, as it wrote them). */
struct nmzp_val;

/* 0 = *answer is the server's answer (nmzp_val_free); 1 = the server refused or failed it; -1 = no connection (or the
 * session is on this computer) */
NMZC_API int nmzc_ask(nmzc_ctx *ctx, const void *request, size_t n, struct nmzp_val **answer);
/* the same with what the answer's stream brings, to write (0 = go on): *head is its first map, there before the first
 * write (to free, also when it failed) */
NMZC_API int nmzc_ask_download(nmzc_ctx *ctx, const void *request, size_t n, struct nmzp_val **head,
                               int (*write)(void *user, const void *p, size_t n), void *user);
/* the server has this capability: 1, or 0; -1 when it cannot be reached (it is connected to for it), and
 * nmzc_failure_get says why (since 2.0.0's round 5c) */
NMZC_API int nmzc_has(nmzc_ctx *ctx, const char *capability);
/* A size of data that a request would carry (a dimension, a count of rows or elements, an index: PROTOCOL §4.5; what
 * names it in the message, e.g. "--limit"): 1 = it may be sent (it fits in 32 bits, or the server reads sizes whole:
 * capability wide-sizes); 0 = it may not: nmzc_failure_get says why as nmzc_ask's failures do (payload_too_large, the
 * server needs a newer NeuroMZ); -1 = the server cannot be reached (or the session is on this computer). A size
 * within 32 bits is 1 without connecting. Since 2.3.0 */
NMZC_API int nmzc_size_fits(nmzc_ctx *ctx, const char *what, long long v);
/* the connection is closed; the next request makes a new one, and logs in again (with the password given since) */
NMZC_API void nmzc_disconnect(nmzc_ctx *ctx);

/* the session's connection as it stands */
typedef struct nmzc_link {
    int connected;      /* there is one */
    int greeted;        /* a server answered its last attempt: its program, its version and the login taken: */
    char *server, *server_version, *auth; /* ("" = not yet; never NULL) */
    int needs_password; /* a password login has no password: none was given, saved, printed by its command or set */
} nmzc_link;
/* From any thread (since 2.0.0's round 5d: it read the connection while another thread's request changed it): while
 * another thread's call runs, the link as the last call that ended left it (it does not wait). Its texts are the
 * caller's: free them with nmzc_link_free. */
NMZC_API void nmzc_link_get(const nmzc_ctx *ctx, nmzc_link *l);
NMZC_API void nmzc_link_free(nmzc_link *l);

/* ---------------------------------------------------------- the devices
 * What `show device --full` tells, with the context's own settings (its profile's cpu_kernels and gpu_driver). */
/* Its texts are whole, never NULL, and readable to the end of the program (the library's own, which it keeps; since
 * 2.3.0: they were name[16], device[128], note[256], chosen[16], cpu_isa[64], cudnn[32] and cudnn_reason[192], cut to
 * fit), so the struct may be kept and copied after the context is gone. */
typedef struct nmzc_device {
    const char *name;    /* "cpu", "cuda" */
    int ready;
    const char *device;  /* what it is ("host CPU", the GPU's name) */
    const char *note;    /* not ready: why */
    int cc_major, cc_minor;
    double total_mb, free_mb; /* a GPU's memory (0 for the CPU) */
} nmzc_device;
typedef struct nmzc_devices {
    nmzc_device all[2];  /* cpu, cuda: as `show device --full` lists them (the library's two backends) */
    size_t count;
    const char *chosen;  /* what --device auto selects; "": none can be */
    int fast_kernels;    /* the CPU kernels: fast (else the reference loops), */
    const char *cpu_isa; /* their instructions, */
    int threads;         /* and the threads */
    int has_gpu;         /* the GPU driver, where there is a GPU: */
    int cudnn_driver;    /* cudnn (else native), */
    const char *cudnn;   /* cuDNN's version ("": not available, */
    const char *cudnn_reason; /* for this reason) */
    double used_mb, peak_mb, limit_mb; /* what this program holds on the GPU, at most, and may hold */
} nmzc_devices;
NMZC_API void nmzc_devices_get(nmzc_ctx *ctx, nmzc_devices *out);

/* ---------------------------------------------------------- the presets
 * As the `preset` command keeps them, in the folder `presets` beside client.conf: before any is used, the shipped ones
 * are written there if they never were, and an unedited copy follows a newer program. Each says what went wrong
 * (nmzc_failure_get) as the command says it. */
typedef struct nmzc_preset {
    char *name;        /* whole (malloc'd: it was name[80]) */
    char *summary;     /* the first line of its comments; "" (whole, malloc'd: it was summary[300], cut there) */
    int newer_shipped; /* an edited copy of a shipped one, while the program ships another version */
} nmzc_preset;
/* All of them, by name: *out to free with nmzc_preset_list_free (since 2.0.0's round 5d: it was free()). 0 = ok;
 * -1 = failed. A preset's name is of any length (at most 64 characters before round 5d): the file system's own limit
 * on a file's name is the one there is. */
NMZC_API int nmzc_preset_list(nmzc_ctx *ctx, nmzc_preset **out, size_t *count);
NMZC_API void nmzc_preset_list_free(nmzc_preset *all, size_t count);
/* Its arguments of `new` (*args, nmzc_preset_args_free) and its summary (*summary, if summary is not NULL: malloc'd,
 * whole, the caller frees it; NULL when there is no preset. Since 2.0.0's round 5d: it was written into a buffer of
 * n bytes). 0 = ok; -1 = there is none (said in nmzc_failure_get since 2.0.0's round 5c). */
NMZC_API int nmzc_preset_args(nmzc_ctx *ctx, const char *name, char ***args, int *count, char **summary);
NMZC_API void nmzc_preset_args_free(char **args, int count);
/* `preset save NAME ARGS...`, `preset delete NAME`, `preset restore [NAME]` (NULL or "": all; *count written).
 * 0 = ok; -1 = failed. */
NMZC_API int nmzc_preset_save(nmzc_ctx *ctx, const char *name, int argc, const char *const *argv);
NMZC_API int nmzc_preset_delete(nmzc_ctx *ctx, const char *name);
NMZC_API int nmzc_preset_restore(nmzc_ctx *ctx, const char *name, int *count);
/* the name of the i-th preset shipped with the program; NULL after the last */
NMZC_API const char *nmzc_shipped_preset(size_t i);

/* The jobs of a model's plan, as `jobs wait MODEL` finds them, in a project (NULL or "": the session's): with batch_in "" (or NULL) the plan of the model's oldest
 * job that has not ended, else its newest plan; with a batch, that one. Its batch into *batch ("": the model's jobs that
 * have not ended, in no plan, are taken; malloc'd and whole, NULL when it failed: the caller frees it. Since 2.0.0's
 * round 5d: it was written into a buffer of n bytes). *jobs: an array of the job maps, by stage (else the oldest first), to free
 * with nmzp_val_free; empty: there is no such job. 0 = ok; else as nmzc_ask. */
NMZC_API int nmzc_plan(nmzc_ctx *ctx, const char *project, const char *model, const char *batch_in, char **batch,
                       struct nmzp_val **jobs);
/* Waiting jobs (their maps, as jobs.list gives them) into the order in which they start, as `jobs queue` shows them. */
NMZC_API void nmzc_queue_order(const struct nmzp_val **jobs, size_t n);

/* ------------------------------------------------------------ a text built one unit at a time
 *
 * (Since 2.0.0's round 6b) What `generate TEXT --top N` does, a call per choice: a program shows the text so far and the
 * N most likely next units of a text model (characters or tokens) with their probabilities, and the user picks one.
 * On this computer (the session's model, on its device) or on a server (its model, by models.predict with the ids:
 * capability predict-ids; an older server is refused in a sentence that says so). The text is kept as unit ids: the
 * prime is cut once, as `tokenize` cuts it, then each chosen id is appended (never cut again from the text). An empty
 * prime begins with the model's end of a text, as generate begins (not part of the text).
 *
 * The calls that ask the model (start, choose, top) return 0, or 1 when they are refused or fail: nmzc_failure_get says
 * why, as the command says it (a server's own words in server_message, as it wrote them), and the text and the list
 * are as they were. They take the context's lock as a command does; the getters read the object's own memory, valid
 * until its next start, choose, top or end. One thread uses an object at a time; end it before nmzc_destroy. */
typedef struct nmzc_unit {
    int id;                     /* its id in the model's vocabulary or tokenizer */
    const char *label;          /* as `tokenize` shows it (UTF-8): a space ␣, a line break ⏎, \xNN a byte that is no
                                 * whole character */
    const unsigned char *bytes; /* the bytes it adds to the text (a token's, a character's UTF-8) */
    size_t n_bytes;
    double p; /* its probability after the text, at temperature 1 (0..1) */
} nmzc_unit;
typedef struct nmzc_steps nmzc_steps;
/* A text begun with prime (UTF-8; NULL or "": none) on the session's model; top: the candidates in each list (1 or more;
 * no bound but the vocabulary, which may give fewer). *out: the object (NULL when it failed) */
NMZC_API int nmzc_steps_start(nmzc_ctx *ctx, const char *prime, int64_t top, nmzc_steps **out);
/* the candidate `id` of the list added to the text; the list for the next unit made. A unit that is not in the list is
 * refused */
NMZC_API int nmzc_steps_choose(nmzc_steps *s, int id);
/* the list made again with another number of candidates (the text as it is) */
NMZC_API int nmzc_steps_top(nmzc_steps *s, int64_t top);
/* the text so far: the prime and the chosen units' bytes, NUL-terminated (*n its bytes; a byte-level token may end it
 * inside a character) */
NMZC_API const char *nmzc_steps_text(const nmzc_steps *s, size_t *n);
/* the list for the next unit, the likeliest first (equal ones: the smaller id first) */
NMZC_API const nmzc_unit *nmzc_steps_candidates(const nmzc_steps *s, size_t *n);
/* the text's unit ids: the prime's, then the chosen ones */
NMZC_API const int *nmzc_steps_ids(const nmzc_steps *s, size_t *n);
/* the units chosen so far */
NMZC_API int64_t nmzc_steps_count(const nmzc_steps *s);
/* 1 once a choose or top was refused because the model changed since the start (on either side: loaded again,
 * trained, its vocabulary edited, here or on the server); every later call is refused the same way (begin again:
 * nmzc_steps_end, nmzc_steps_start). 0 otherwise: a refusal or failure then (a timeout, say) leaves the text as it
 * was, to try again (round 6b) */
NMZC_API int nmzc_steps_is_stale(const nmzc_steps *s);
/* 1: the model reads tokens (BPE), 0: characters */
NMZC_API int nmzc_steps_tokens(const nmzc_steps *s);
/* the end: freed (NULL: nothing) */
NMZC_API void nmzc_steps_end(nmzc_steps *s);

/* ------------------------------------------------------------ typed text */

/* (Since 2.0.0's round 6c) A text as the commands read it when it is typed (generate TEXT, predict TEXT, tokenize TEXT, --text, --stop,
 * --end, --say, set end, ...): `\n` is a line break, `\\` a backslash; any other backslash stays as it is. The one
 * reading every command uses, for a program that takes a text from its user (NeuroMZ Lab's entries), so that both read
 * it alike. Malloc'd, NUL-terminated (*n, if n is not NULL: its bytes); free it with nmzc_free. NULL: out of memory
 * (typed NULL: an empty text) */
NMZC_API char *nmzc_text_unescape(const char *typed, size_t *n);
/* frees what the layer gave to free with it (nmzc_text_unescape's text); NULL: nothing */
NMZC_API void nmzc_free(void *p);

/* ------------------------------------------------------------ a walk through a model's network
 *
 * (Since 2.0.0's round 6c) What NeuroMZ Lab's network explorer draws, and the CLI's `show stages`, `show weights
 * --stage` and `show values` print: a model's network as stages (columns of neurons: a layer, or a part of a layer such
 * as a Transformer block's attention q, k, v, its output, its feed-forward layers), each stage's weights and biases for
 * a range of its neurons, and the Input, Z and A of its neurons at one token of a text run through the model. Only the
 * slices asked for are read: a model on a server sends only them (models.stages, models.stage_weights,
 * models.stage_values: capability explore; an older server is refused in a sentence that says so, and the model is
 * never downloaded); a model file opened with nmzc_explore_open_file is read slice by slice from the file (when the
 * library can read the file so), without the whole network in memory.
 *
 * Input, Z and A of a neuron at a position: Input is what reaches it before its own bias and activation (a dense,
 * kernel or table neuron: the weighted sum of its inputs, Z without the bias; a one-to-one neuron or one without
 * weights: the value it reads); Z is after its own weight and bias (before the activation); A after its activation (A
 * = Z when it has none). The library's neuromz.h says it per kind of stage.
 *
 * Numbers are 0-based here (stages, neurons, positions); the CLI shows stages and neurons from 1, as its --layer and
 * --unit do, and positions from 0, as trace's --pos.
 *
 * The calls that read the model (open, weights, values) return 0, or 1 when they are refused or fail: nmzc_failure_get
 * says why, as the commands say it (a server's own words in server_message, as it wrote them), and nothing of the
 * object changed. They take the context's lock as a command does: a thread that calls while another thread's call
 * into the same context runs waits for it (so a program may read slices on a thread of its own while its window
 * thread runs commands; the calls run one after the other). nmzc_explore_stage_count and nmzc_explore_stage read what
 * open read, which never changes: from any thread, at any time, without the lock; their texts are the object's, valid
 * until nmzc_explore_close. nmzc_explore_is_stale: from any thread. nmzc_explore_labels: the object's memory, valid
 * until the next nmzc_explore_values or nmzc_explore_close (read it on the thread that calls values, or while no values
 * call runs). Close the object before nmzc_destroy, and not while another thread is in one of its calls. */
typedef struct nmzc_explore nmzc_explore;

/* what a stage's lines are (the library's nmz_links) */
#define NMZC_LINKS_NONE 0       /* no weights: attention's mixing, pooling, the positions' encoding, a residual add */
#define NMZC_LINKS_DENSE 1      /* neuron j reads every source neuron i through w[j][i] */
#define NMZC_LINKS_ONE_TO_ONE 2 /* neuron j reads source neuron j (through a weight g[j] when it has one: layer norm) */
#define NMZC_LINKS_KERNEL 3     /* a convolution: filter j reads input channel i through a kh x kw kernel (kernel numbers) */
#define NMZC_LINKS_TABLE 4      /* an embedding: the source is the vocabulary; line t -> j is table[t][j] */

typedef struct nmzc_stage {
    const char *name;       /* "block 3 · ffn hidden": unique, the same in the library, the server, the CLI and Lab */
    int layer;              /* the net's layer it belongs to (0-based) */
    int source;             /* the stage it reads (-1: the net's input: the tokens, the input values) */
    int64_t units;          /* its neurons (a sequence model's per position: a Transformer's d_model; a conv's filters) */
    int64_t inputs;         /* the source's neurons (TABLE: the vocabulary's size; a first stage: the net's inputs) */
    int links;              /* NMZC_LINKS_* */
    int64_t kernel;         /* numbers per line: KERNEL kh*kw, else 1 (0 for NONE) */
    int has_bias;           /* its neurons have biases */
    int has_values;         /* Input/Z/A can be read for it (nmzc_explore_values) */
    const char *activation; /* the activation of its A ("relu", "gelu", ...); NULL: A = Z */
} nmzc_stage;

/* one stage's neurons [from, from+count) at the position asked: each array of count floats, NULL to skip it */
typedef struct nmzc_stage_ask {
    int stage;
    int64_t from, count;
    float *input, *z, *a;
} nmzc_stage_ask;

/* the session's current model (here: the one loaded, as it is in memory; on a server: its model there) */
NMZC_API int nmzc_explore_open(nmzc_ctx *ctx, nmzc_explore **out);
/* a model file on this computer, read slice by slice when the library can (else loaded whole, as `load` would: the
 * memory check refuses it when it does not fit); the session does not change. Values need the whole network: the first
 * nmzc_explore_values loads it (the memory check refuses it in a sentence when it does not fit), and it is kept until
 * nmzc_explore_close */
NMZC_API int nmzc_explore_open_file(nmzc_ctx *ctx, const char *path, nmzc_explore **out);
/* its stages (0 for NULL); stage s into *out: 0, or 1 when there is no such stage */
NMZC_API int nmzc_explore_stage_count(const nmzc_explore *e);
NMZC_API int nmzc_explore_stage(const nmzc_explore *e, int s, nmzc_stage *out);
/* Stage s's neurons [from, from+count) and their source's neurons [in_from, in_from+in_count): w gets count x in_count x
 * kernel floats, row-major (NULL: not asked), bias count floats (NULL: not asked; zeros when it has none). ONE_TO_ONE:
 * the in_ range is the same neurons as from/count, and w gets count floats. TABLE: the in_ range is of the vocabulary
 * (token ids). NONE: w is not asked for (it has none). */
NMZC_API int nmzc_explore_weights(nmzc_explore *e, int s, int64_t from, int64_t count, int64_t in_from, int64_t in_count,
                                  float *w, float *bias);
/* One pass of a text through the model (the model's own text: n bytes, as nmzc_text_unescape gives a typed one; it is
 * cut into tokens as `tokenize` cuts it, special tokens' texts read as those tokens; an empty text begins after the
 * model's end of a text, as generate begins) and, for each ask, its neurons' Input, Z and A at token position pos
 * (0-based; -1: the last). A text model reads its last context window: a position before it is refused, saying so. A
 * model that does not read text is refused in a sentence (nmzc_explore_values_inputs). */
NMZC_API int nmzc_explore_values(nmzc_explore *e, const char *text, size_t n, int64_t pos, nmzc_stage_ask *asks,
                                 int n_asks);
/* the same for a model that does not read text: one sample's n numbers (its inputs, as predict takes them); pos counts
 * the stage's own positions (a map's pixels, row by row; a vector has one, which every pos gives) */
NMZC_API int nmzc_explore_values_inputs(nmzc_explore *e, const float *x, int64_t n, int64_t pos, nmzc_stage_ask *asks,
                                        int n_asks);
/* the last values call's tokens, as `tokenize` shows them (UTF-8: a space ␣, a line break ⏎, \xNN a byte that is no
 * whole character); *n their number (0 before a values call) */
NMZC_API const char *const *nmzc_explore_labels(const nmzc_explore *e, size_t *n);
/* the position the last values call read (pos -1: the last token's), -1 before one */
NMZC_API int64_t nmzc_explore_pos(const nmzc_explore *e);
/* 1 once a call was refused because the model changed since open (loaded again, trained, a new version on the server,
 * its file written again); every later call is refused the same way: close it and open again. 0 otherwise: a refusal
 * or failure then (a timeout, say) can be tried again */
NMZC_API int nmzc_explore_is_stale(const nmzc_explore *e);
/* (round 6c) A model file's values pass loads its whole network; after the pass it is kept for the next one only while
 * its weights take at most max_bytes (-1, the default: kept until close; 0: freed after every pass), so that a program
 * with a memory budget for its walk (NeuroMZ Lab's explore_memory_kb) does not hold a big model between passes. The
 * session's own model and a server's are never held by the walk. */
NMZC_API void nmzc_explore_keep(nmzc_explore *e, int64_t max_bytes);
/* freed (NULL: nothing) */
NMZC_API void nmzc_explore_close(nmzc_explore *e);

/* ------------------------------------------------------------ the client configuration */

/* client.conf's lines, read as the commands read them (one after the other, each whole: before 2.0.0's round 5a a
 * line of more than 1023 bytes came in pieces). Set text, the file's whole text (NUL-terminated), in a zeroed
 * nmzc_conf_line; each nmzc_conf_line_next reads the next line and says what it is. The line and the profile's name
 * are held in the reader's own memory, freed at the end (NMZC_CONF_END), or by nmzc_conf_line_free for a reader that
 * stops before the end. (Since 2.0.0's round 5d there is no fixed room: line[1024] and section[64] are gone; a
 * profile's name was cut at 63 bytes, a longer one a bad line.) */
enum {
    NMZC_CONF_BROKEN = -1, /* not well-formed: problem says what a command says of it */
    NMZC_CONF_END = 0,
    NMZC_CONF_SECTION, /* a [profile] line */
    NMZC_CONF_KEY,     /* KEY = VALUE */
    NMZC_CONF_OTHER    /* empty, or a comment */
};
typedef struct nmzc_conf_line {
    const char *text;
    size_t at, next;    /* the line read last: from at to next in the text, with its end of line */
    int64_t number;     /* its number, from 1 (an int before 2.0.0's round 5d) */
    const char *profile; /* the profile it is in, whole ("" above the profiles; NULL before the first line); a SECTION
                          * line's own */
    char *trimmed;      /* the line without the spaces around it (and a byte-order mark before the first) */
    char *key, *value;  /* a KEY line's, trimmed, the value without its " # comment"; a SECTION line's value: its name */
    size_t value_at;    /* a KEY line's value: where it begins in the text */
    const char *problem; /* a BROKEN line's: "a bad [profile] line", "expected KEY = VALUE" ("out of memory") */
    char *whole;        /* the line, whole, as it is in the text (the reader's own memory) */
    size_t room;        /* (its size) */
    char *own_profile;  /* (the profile's name: the reader's own memory) */
} nmzc_conf_line;
NMZC_API int nmzc_conf_line_next(nmzc_conf_line *l);
NMZC_API void nmzc_conf_line_free(nmzc_conf_line *l);

/* a profile of client.conf, as a command uses it. Since 2.0.0's round 5d its texts are whole, each malloc'd (never NULL
 * once read; "" = not set), freed by nmzc_profile_free: they were fixed arrays (name[64], host[256], token[512],
 * user[65], password[512], password_command[512], password_env[64], project[65], cudnn_path[1024], ...), and a profile
 * with a longer text could not be used. A program that sets one (for nmzc_profile_password) gives it malloc'd text. */
typedef struct nmzc_profile {
    char *name;    /* "" = none: this computer, without a profile (no file, no default profile) */
    int local;     /* this computer; else the server: */
    char *host;    /* (a DNS name: at most 253 bytes) */
    int port;
    char *token, *user, *password, *password_command, *password_env;
    char *project;            /* --project aside: NEUROMZ_PROJECT, `project use` (client.state), the profile's */
    const char *project_from; /* "NEUROMZ_PROJECT", "project use", "profile"; "" = none (the layer's own words) */
    const char *save;         /* "server", "client"; "" = not set (the layer's own words) */
    /* the preferences in force with it: its own, else those above the profiles ("" = not set) */
    char *cpu_kernels, *gpu_driver, *cudnn_path, *cuda_module, *compress, *compress_level, *reply_timeout_ms;
    /* (2.0.0's round 5a) the settings that were fixed numbers: as in force with it, their defaults when not set (64-bit
     * since round 5d: they were ints) */
    int64_t checkpoint_minutes; /* a local training run's checkpoints, every N minutes (0: none; default 30) */
    int64_t transfer_retries;   /* an upload, download or import whose connection broke is tried again N times (3) */
    int64_t hashes_kept;        /* client.hashes: the files whose SHA-256 is remembered (500) */
    int64_t poll_ms;            /* a followed job's status asked every N ms for its progress line (1000) */
    int64_t detach_wait_s;      /* --detach: how long a queued job with nothing ahead of it is waited for (5) */
    int64_t history;            /* the lines the shell's line editor keeps (200) */
    int64_t page_size;          /* (round 5d) a listing's page: the most items asked of the server at once (1000) */
    int64_t generate_attempts;  /* (round 5d) generate of items, locally: the texts tried an item at most (50) */
    int64_t max_payload_values; /* (round 5e) a server's answer: the most values the program reads in one (262144) */
    int64_t max_payload_depth;  /* (round 5e) ... and its deepest nesting (32) */
    /* (round 6d) local collections (a server has its own settings of these names): collections.chunk_tokens (256),
     * chunk_overlap (32), hnsw_min_items (20000), hnsw_m (16), hnsw_ef_construction (200), hnsw_ef_search (100),
     * hnsw_rebuild_removed (20, %), compact_removed (30, %), search_k (10: search's --k), context_k (4: --collection's --k
     * when the model's context-k is unset) */
    int64_t coll_chunk_tokens, coll_chunk_overlap, coll_hnsw_min_items, coll_hnsw_m, coll_hnsw_ef_construction;
    int64_t coll_hnsw_ef_search, coll_hnsw_rebuild_removed, coll_compact_removed, coll_search_k, coll_context_k;
} nmzc_profile;
/* Read a profile as a command reads it for --profile NAME (NULL or "": the default one), with its project, and its
 * preferences checked as a command checks them; the session does not change. 0 = it can be used; -1 = it cannot:
 * *message (if message is not NULL) is why, as a command says it (without "error: "; malloc'd, whole, the caller frees
 * it; NULL when it can be used), and *line the line of client.conf it is about (0: none). p is filled either way (free
 * it with nmzc_profile_free). (Since 2.0.0's round 5d: message was a buffer of n bytes, line an int.) */
NMZC_API int nmzc_profile_read(nmzc_ctx *ctx, const char *name, nmzc_profile *p, char **message, int64_t *line);
/* the same with the text of client.conf at path as it would be (NULL: there is no file) */
NMZC_API int nmzc_profile_read_text(nmzc_ctx *ctx, const char *path, const char *text, const char *name, nmzc_profile *p,
                                    char **message, int64_t *line);
/* its texts freed (the profile as {0} again) */
NMZC_API void nmzc_profile_free(nmzc_profile *p);
/* The password of a profile's user into p->password (malloc'd, whole), as a command gets it before it asks: the one
 * saved there, what its password_command prints, its password_env variable (else NEUROMZ_PASSWORD). 0 = it is there;
 * 1 = there is none: the user must be asked; -1 = its command failed. *message (if message is not NULL) says why not,
 * as a command says it (malloc'd, whole; NULL when the password is there). */
NMZC_API int nmzc_profile_password(nmzc_ctx *ctx, nmzc_profile *p, char **message);

/* the default place of client.conf (NEUROMZ_CLIENT_CONFIG decides first): %APPDATA%\neuromz\client.conf,
 * $XDG_CONFIG_HOME/neuromz/client.conf or ~/.config/neuromz/client.conf; malloc'd, whole (NULL: out of memory). Since
 * 2.0.0's round 5d (it was written into a buffer of n bytes, cut to fit) */
NMZC_API char *nmzc_client_config_path(nmzc_ctx *ctx);

#ifdef __cplusplus
}
#endif

#endif
