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
    long epoch;        /* the epoch running, 1-based (0: not known) */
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
} nmzc_callbacks;

typedef struct nmzc_options {
    /* the program, as `version` names it: "neuromz-cli", "2.3.0", its build "SHA DATE" (NULL: the layer's) */
    const char *program, *program_version, *program_build;
    int stdout_terminal; /* the output is a terminal: `generate --run` lets its command write there itself */
    int stdin_terminal;  /* the input is a terminal: a password can be asked, the shell is interactive */
    int progress;        /* progress events (NMZC_EVENT_PROGRESS) while the output is text: a terminal's line */
    int password_in_config; /* a profile's `password = ...` is taken (the program refuses it: a program that keeps
                             * one there for its user, as NeuroMZ Lab may, says so) */
    const char *stop_name;  /* what stops the work, in the message a stop ends with: "Stopped (Ctrl-C) ..." (NULL:
                             * "Ctrl-C"; "": "Stopped ..." alone) */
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
 * until their end. Returns the exit code so far (0 = ok; 2 = the command line or the configuration is wrong).
 * Once a session (nmzc_finish ends it); nmzc_run without it starts one as `neuromz` alone would. The arguments
 * must stay valid until nmzc_finish. */
NMZC_API int nmzc_start(nmzc_ctx *ctx, int argc, char **argv, int *shell);

/* One command: argv[0] is its name ("train", "jobs", ...). 0 = it succeeded. */
NMZC_API int nmzc_run(nmzc_ctx *ctx, int argc, char **argv);

/* A line of the shell: split into words as the shell does (`help quoting`, ~ expanded) and run.
 * An empty line runs nothing; *ran (may be NULL) says whether a command ran. A line that cannot be split
 * writes "error: ..." and returns 1. */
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
    char message[1200];  /* its first error message, without "error: " ("" = none) */
    int reached;         /* a server answered: it refused or failed the request */
    int code;            /* then its error code (NMZP_E_*), */
    char name[64];       /* its name ("conflict"), */
    char server_message[1024]; /* and what it wrote */
    char job[32];        /* the job the error is about ("" = none) */
    long retry_after_s;  /* a login locked after too many failures: the seconds to wait (0 = none) */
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

/* the default place of client.conf (NEUROMZ_CLIENT_CONFIG decides first): %APPDATA%\neuromz\client.conf,
 * $XDG_CONFIG_HOME/neuromz/client.conf or ~/.config/neuromz/client.conf */
NMZC_API void nmzc_client_config_path(nmzc_ctx *ctx, char *out, size_t n);

#ifdef __cplusplus
}
#endif

#endif
