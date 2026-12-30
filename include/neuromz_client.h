/* neuromz_client.h — the NeuroMZ command layer: every command of the `neuromz` program, for any program.
 *
 * A program creates a context (nmzc_create) with its callbacks, gives it a command line or a command, and
 * gets back what the command printed (through the write callback) and its result as data (a JSON object,
 * nmzc_result). The layer never prints, never reads a terminal and keeps no state outside its contexts;
 * long work reports its progress through the event callback and stops when asked (nmzc_request_stop, or
 * the stop callback). A context is used by one thread at a time; several threads use one context each.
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
    double fraction;   /* the part of the run done, 0..1 (it never goes back) */
    const char *phase; /* what the epoch is at: "training 45%", "validating 45%", "saving"; "" between epochs */
    const char *lead;  /* a plan's "stage 6/87  ", else "" */
    const char *text;  /* NMZC_PROGRESS_TEXT: the text */
    int timed;         /* NMZC_PROGRESS_TEXT: show the time since the start after it */
    double loss, val;  /* the last epoch's losses (NaN: none yet) */
    double elapsed;    /* seconds since the run began */
    double left;       /* seconds left at the pace so far (-1: not known yet) */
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

/* One command: argv[0] is its name ("train", "jobs", ...). 0 = it succeeded. */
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
    const char *message; /* its first error message, without "error: " ("" = none) */
    int reached;         /* a server answered: it refused or failed the request */
    int code;            /* then its error code (NMZP_E_*), */
    char name[64];       /* its name ("conflict"), */
    const char *server_message; /* and what it wrote. Both texts are whole, never NULL, and the context's: they stay
                                 * until its next command or call that can fail (they were message[1200] and
                                 * server_message[1024], cut to fit, before 2.0.0's round 5a) */
    char job[32];        /* the job the error is about ("" = none) */
    int64_t retry_after_s; /* a login locked after too many failures: the seconds to wait (0 = none; a long before
                            * 2.0.0's round 5c) */
} nmzc_failure;
NMZC_API void nmzc_failure_get(const nmzc_ctx *ctx, nmzc_failure *f);

/* the last command's result: its JSON object ({"step", "ok", ..., "error"}), valid until the next command;
 * "" before any */
NMZC_API const char *nmzc_result(const nmzc_ctx *ctx);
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
 * stream NMZC_OUT or NMZC_ERR; "" otherwise */
NMZC_API const char *nmzc_result_text(const nmzc_ctx *ctx, int stream);

/* the session as it stands */
typedef struct nmzc_session {
    int remote;          /* commands go to a server */
    const char *host;    /* its host and port, the current model there ("" = none) */
    int port;
    const char *model;
    const char *file;    /* local: the current model's file (NULL = none) */
    int has_model;       /* local: a model is loaded */
    int unsaved;         /* local: changed since it was saved */
    int json;            /* 0 text, 1 --json, 2 --jsonl */
    int interactive;     /* the shell reads a terminal */
    int echo;            /* --echo: a piped shell shows each line it runs */
    const char *marker;  /* --marker TEXT (NULL = none) */
    int quit;            /* `exit` or `quit` ran */
    const char *server_line; /* remote: "server HOST:PORT (PROFILE)", as a run names its server */
    int history;         /* client.conf's history: the lines a shell's line editor keeps (default 200; 2.0.0's round 5a) */
} nmzc_session;
NMZC_API void nmzc_session_get(const nmzc_ctx *ctx, nmzc_session *s);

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
    const char *server, *server_version, *auth; /* ("" = not yet) */
    int needs_password; /* a password login has no password: none was given, saved, printed by its command or set */
} nmzc_link;
NMZC_API void nmzc_link_get(const nmzc_ctx *ctx, nmzc_link *l);

/* ---------------------------------------------------------- the devices
 * What `show device --full` tells, with the context's own settings (its profile's cpu_kernels and gpu_driver). */
typedef struct nmzc_device {
    char name[16];       /* "cpu", "cuda" */
    int ready;
    char device[128];    /* what it is ("host CPU", the GPU's name) */
    char note[256];      /* not ready: why */
    int cc_major, cc_minor;
    double total_mb, free_mb; /* a GPU's memory (0 for the CPU) */
} nmzc_device;
typedef struct nmzc_devices {
    nmzc_device all[2];  /* cpu, cuda: as `show device --full` lists them */
    size_t count;
    char chosen[16];     /* what --device auto selects; "": none can be */
    int fast_kernels;    /* the CPU kernels: fast (else the reference loops), */
    char cpu_isa[64];    /* their instructions, */
    int threads;         /* and the threads */
    int has_gpu;         /* the GPU driver, where there is a GPU: */
    int cudnn_driver;    /* cudnn (else native), */
    char cudnn[32];      /* cuDNN's version ("": not available, */
    char cudnn_reason[192]; /* for this reason) */
    double used_mb, peak_mb, limit_mb; /* what this program holds on the GPU, at most, and may hold */
} nmzc_devices;
NMZC_API void nmzc_devices_get(nmzc_ctx *ctx, nmzc_devices *out);

/* ---------------------------------------------------------- the presets
 * As the `preset` command keeps them, in the folder `presets` beside client.conf: before any is used, the shipped ones
 * are written there if they never were, and an unedited copy follows a newer program. Each says what went wrong
 * (nmzc_failure_get) as the command says it. */
typedef struct nmzc_preset {
    char name[80];
    char summary[300]; /* the first line of its comments; "" */
    int newer_shipped; /* an edited copy of a shipped one, while the program ships another version */
} nmzc_preset;
/* All of them, by name: *out to free(). 0 = ok; -1 = failed. */
NMZC_API int nmzc_preset_list(nmzc_ctx *ctx, nmzc_preset **out, size_t *count);
/* Its arguments of `new` (*args, nmzc_preset_args_free) and its summary. 0 = ok; -1 = there is none (said in
 * nmzc_failure_get since 2.0.0's round 5c). */
NMZC_API int nmzc_preset_args(nmzc_ctx *ctx, const char *name, char ***args, int *count, char *summary, size_t n);
NMZC_API void nmzc_preset_args_free(char **args, int count);
/* `preset save NAME ARGS...`, `preset delete NAME`, `preset restore [NAME]` (NULL or "": all; *count written).
 * 0 = ok; -1 = failed. */
NMZC_API int nmzc_preset_save(nmzc_ctx *ctx, const char *name, int argc, const char *const *argv);
NMZC_API int nmzc_preset_delete(nmzc_ctx *ctx, const char *name);
NMZC_API int nmzc_preset_restore(nmzc_ctx *ctx, const char *name, int *count);
/* the name of the i-th preset shipped with the program; NULL after the last */
NMZC_API const char *nmzc_shipped_preset(size_t i);

/* The jobs of a model's plan, as `jobs wait MODEL` finds them, in a project (NULL or "": the session's): with batch_in "" (or NULL) the plan of the model's oldest
 * job that has not ended, else its newest plan; with a batch, that one. Its batch into batch ("": the model's jobs that
 * have not ended, in no plan, are taken). *jobs: an array of the job maps, by stage (else the oldest first), to free
 * with nmzp_val_free; empty: there is no such job. 0 = ok; else as nmzc_ask. */
NMZC_API int nmzc_plan(nmzc_ctx *ctx, const char *project, const char *model, const char *batch_in, char *batch,
                       size_t n, struct nmzp_val **jobs);
/* Waiting jobs (their maps, as jobs.list gives them) into the order in which they start, as `jobs queue` shows them. */
NMZC_API void nmzc_queue_order(const struct nmzp_val **jobs, size_t n);

/* ------------------------------------------------------------ the client configuration */

/* client.conf's lines, read as the commands read them (one after the other, each whole: before 2.0.0's round 5a a
 * line of more than 1023 bytes came in pieces). Set text, the file's whole text (NUL-terminated), in a zeroed
 * nmzc_conf_line; each nmzc_conf_line_next reads the next line and says what it is. A line that does not fit in
 * `line` is held in memory of its own, freed by the next call, at the end (NMZC_CONF_END), or by nmzc_conf_line_free
 * for a reader that stops before the end. */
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
    int number;         /* its number, from 1 */
    char section[64];   /* the profile it is in ("" above the profiles); a SECTION line's own */
    char *trimmed;      /* the line without the spaces around it (and a byte-order mark before the first) */
    char *key, *value;  /* a KEY line's, trimmed, the value without its " # comment"; a SECTION line's value: its name */
    size_t value_at;    /* a KEY line's value: where it begins in the text */
    const char *problem; /* a BROKEN line's: "a bad [profile] line", "expected KEY = VALUE" ("out of memory") */
    char line[1024];    /* the line, when it fits (else in `whole`) */
    char *whole;        /* (a longer line's memory: the reader's own) */
} nmzc_conf_line;
NMZC_API int nmzc_conf_line_next(nmzc_conf_line *l);
NMZC_API void nmzc_conf_line_free(nmzc_conf_line *l);

/* a profile of client.conf, as a command uses it */
typedef struct nmzc_profile {
    char name[64]; /* "" = none: this computer, without a profile (no file, no default profile) */
    int local;     /* this computer; else the server: */
    char host[256];
    int port;
    char token[512], user[65], password[512], password_command[512], password_env[64];
    char project[65];      /* --project aside: NEUROMZ_PROJECT, `project use` (client.state), the profile's */
    char project_from[48]; /* "NEUROMZ_PROJECT", "project use", "profile"; "" = none */
    char save[8];
    /* the preferences in force with it: its own, else those above the profiles ("" = not set) */
    char cpu_kernels[16], gpu_driver[16], cudnn_path[1024], cuda_module[1024], compress[8], compress_level[8];
    char reply_timeout_ms[24];
    /* (2.0.0's round 5a) the settings that were fixed numbers: as in force with it, their defaults when not set */
    int checkpoint_minutes; /* a local training run's checkpoints, every N minutes (0: none; default 30) */
    int transfer_retries;   /* an upload, download or import whose connection broke is tried again N times (3) */
    int hashes_kept;        /* client.hashes: the files whose SHA-256 is remembered (500) */
    int poll_ms;            /* a followed job's status asked every N ms for its progress line (1000) */
    int detach_wait_s;      /* --detach: how long a queued job with nothing ahead of it is waited for (5) */
    int history;            /* the lines the shell's line editor keeps (200) */
} nmzc_profile;
/* Read a profile as a command reads it for --profile NAME (NULL or "": the default one), with its project, and its
 * preferences checked as a command checks them; the session does not change. 0 = it can be used; -1 = it cannot:
 * message is why, as a command says it (without "error: "), and *line the line of client.conf it is about (0: none).
 * A text longer than its field holds is not cut: the profile cannot be used, and message says which. */
NMZC_API int nmzc_profile_read(nmzc_ctx *ctx, const char *name, nmzc_profile *p, char *message, size_t n, int *line);
/* the same with the text of client.conf at path as it would be (NULL: there is no file) */
NMZC_API int nmzc_profile_read_text(nmzc_ctx *ctx, const char *path, const char *text, const char *name, nmzc_profile *p,
                                    char *message, size_t n, int *line);
/* The password of a profile's user into p->password, as a command gets it before it asks: the one saved there, what
 * its password_command prints, its password_env variable (else NEUROMZ_PASSWORD). 0 = it is there; 1 = there is none:
 * the user must be asked; -1 = its command failed. message says why not, as a command says it. */
NMZC_API int nmzc_profile_password(nmzc_ctx *ctx, nmzc_profile *p, char *message, size_t n);

/* the default place of client.conf (NEUROMZ_CLIENT_CONFIG decides first): %APPDATA%\neuromz\client.conf,
 * $XDG_CONFIG_HOME/neuromz/client.conf or ~/.config/neuromz/client.conf */
NMZC_API void nmzc_client_config_path(nmzc_ctx *ctx, char *out, size_t n);

#ifdef __cplusplus
}
#endif

#endif
