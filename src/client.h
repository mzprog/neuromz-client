/* client.h — internals of the NeuroMZ command layer (neuromz-client): the commands, their options, what they
 * print and their --json. Every symbol of the layer but its interface (neuromz_client.h, nmzc_) is nmzci_, so it
 * never meets a name of the program that links it. */
#ifndef NMZCI_CLIENT_H
#define NMZCI_CLIENT_H

#include <signal.h>
#include <stdint.h>
#include <stdio.h>

#include "neuromz.h"
#include "duration.h"

/* Any 2.x library will do, if it has what the program uses: with an
 * installed library (NMZ_USE_INSTALLED) these say clearly what is missing
 *. */
#if !defined(NMZ_HAVE_BACKENDS) || !defined(NMZ_HAVE_THREADS) || !defined(NMZ_HAVE_MODEL_WORDS)
#error "neuromz-client needs a NeuroMZ library with device backends, threads and models described in words (NMZ_HAVE_BACKENDS, NMZ_HAVE_THREADS, NMZ_HAVE_MODEL_WORDS)"
#endif

/* the commands' entry points: named cmd_NAME in the source (commands.c's table), nmzci_cmd_NAME as symbols */
#define cmd_chat nmzci_cmd_chat
#define cmd_compare nmzci_cmd_compare
#define cmd_generate nmzci_cmd_generate
#define cmd_new nmzci_cmd_new
#define cmd_pack nmzci_cmd_pack
#define cmd_preset nmzci_cmd_preset
#define cmd_server_local nmzci_cmd_server_local
#define cmd_server_run nmzci_cmd_server_run
#define cmd_show nmzci_cmd_show
#define cmd_test nmzci_cmd_test
#define cmd_train nmzci_cmd_train

/* remote mode (remote.c): a neuromz-server, from a profile of client.conf
 * or --host; the current model is a model on that server */
typedef struct nmzci_remote {
    int refused; /* the program's connect callback refused the connection (said once) */
    int active;
    char *profile;     /* NULL or "" = from --host (whole, malloc'd since 2.0.0's round 5d: it was profile[64]) */
    char host[256];    /* a DNS name (at most 253 bytes) or an address (nmzp_parse_hostport refuses a longer one) */
    int port;
    char *token;       /* NULL or "" = none; a password login: user (whole, malloc'd since 2.0.0's round 5d: they were
                        * token[512] and user[65]; a server before no-fixed-limits takes a user of at most 64) */
    char *user;
    /* The texts below are whole, malloc'd (NULL = none; they were fixed arrays that cut them before 2.0.0's round
     * 5a), freed by nmzci_remote_free */
    char *password;           /* read when first needed, kept for reconnecting, never written (wiped when freed) */
    int no_login;             /* the password could not be had (its error is printed): no client, no further message */
    char *password_env;       /* the variable it comes from (NULL: NEUROMZ_PASSWORD) */
    char *password_command;   /* or a command that prints it (a password manager) */
    char *project;     /* the project requests act in (NULL or "" = the server's default for the user; whole, malloc'd:
                        * it was project[65] before 2.0.0's round 5c) */
    const char *project_from; /* where project came from: "--project", "NEUROMZ_PROJECT", "project use", "profile" (the
                               * program's words; NULL = none) */
    const char *save;  /* "server" | "client" (the program's words; NULL = not set) */
    char *keep_alive;  /* --keep-alive DURATION: the GPU stays loaded after each request (whole, malloc'd; NULL = none) */
    char *model;       /* the current model on the server (NULL or "" = none; whole, malloc'd: it was model[80]) */
    char *from_file;   /* the local file it was uploaded from (-m FILE, load FILE), NULL = none */
    int64_t fetched;   /* version of the copy in st->net (display commands), 0 = none */
    void *client;      /* nmzp_client */
    void *info;        /* nmzp_val: `-m NAME`'s models.describe answer, for the command that follows (one use) */
    char *info_model;    /* the model it describes (malloc'd; NULL = none) */
    int detach;          /* --detach: a job is submitted, its id printed, and the command returns */
    char *queue_batch;    /* --queue-batch B: the job joins batch B (whole, malloc'd; NULL = none) */
    char *last_job;       /* the job a detached command submitted last (train --stages; whole, malloc'd: last_job[32]) */
    int stage_unsaid;     /* train --stages on an older server: a stage's job is not in the step (the run says them) */
    char *tags;           /* --tag T (repeatable): the job's tags, comma-separated (whole, malloc'd; NULL = none; at
                           * most 4, PROTOCOL §12.4: a 5th is refused) */
    int n_tags;
    int shown_where;     /* the "(computed on ...)" line was printed in this session */
    int quiet;           /* --quiet: no provenance lines */
    char *server_build; /* "neuromz-server 2.0.0-dev, build SHA DATE", asked once when a note names it (whole,
                         * malloc'd; NULL = not asked yet) */
    char *gpu_driver;      /* --gpu-driver or the profile's gpu_driver: sent with every request that computes (NULL: none;
                            * malloc'd, it was gpu_driver[16]) */
    int compress;          /* dataset uploads compressed (zstd) when the server takes them: 1 (default), 0 */
    int compress_level;    /* zstd's level, 1..19 (client.conf compress_level; default NMZP_ZSTD_LEVEL) */
    int reply_timeout_ms;  /* how long an answer is waited for (client.conf reply_timeout_ms; default
                            * NMZCI_REPLY_TIMEOUT_MS) */
} nmzci_remote;

typedef struct nmzci_state {
    nmz_net *net;
    nmz_gen_session *gen; /* the generation session of `net`: its KV cache kept between `generate`s */
    char *path;      /* file the net was loaded from / saved to (or NULL) */
    int dirty;       /* changed since last save                          */
    int interactive; /* stdin is a terminal                              */
    int quit;
    int echo;        /* --echo: a piped shell prints each line it reads ("> ...") */
    const char *marker; /* --marker TEXT: a piped shell prints TEXT on its own line after each command */
    int oneshot;        /* running a single command from the shell argv   */
    const char *output; /* -o FILE in one-shot mode (saved after success) */
    char device[8];     /* requested: "auto" (the default), "cpu", "cuda" */
    int device_set;     /* given with --device / set device               */
    int device_ready;   /* the library has selected it                    */
    int device_here;    /* (round 6a) `set device` on a server: the device is this computer's, not asked of the server
                         * (--device asks it again) */
    nmzci_remote remote;  /* remote mode (remote.c)                          */
    uint64_t net_serial;  /* (round 6b) counts the models `net` has been, and changes of its vocabulary: a text
                           * begun on one (generate --top, nmzc_steps) is not continued on another */
    uint64_t remote_serial; /* (round 6b) the same for the server's model of the session: counts its changes here
                             * (load, new, train, vocab remove, rename, delete, another server) */
    uint64_t net_changes;   /* (round 6c) counts the changes of `net`'s values (train, step, set, reinit, ...): a walk
                             * through the network (nmzc_explore) begun before one is stale */
    nmz_net *coll_net;      /* (round 6d) the model a local collection records, read from its file when the session's
                             * is another (search, generate --context): kept for the next one (chat's turns) */
    char *coll_net_path;
    long long coll_net_mtime, coll_net_size;
    void *coll_ro;          /* (round 6d) the local collection last searched (nmz_coll *), open read-only with its index
                             * loaded: the next search of it (a session's, Lab's, chat's turns) does not read the index
                             * again. Dropped by every `collections` command (a write here) and when its files change */
    char *coll_ro_path;
    long long coll_ro_stamp[4]; /* the .nmzc's and the .hnsw's size and mtime when it was opened */
} nmzci_state;
/* `net` changed since it was saved (round 6c: counted, nmzci_state's net_changes) */
#define NMZCI_CHANGED(st) ((st)->dirty = 1, (st)->net_changes++)

/* options.c: the global options, anywhere on the command line */
int nmzci_global_kind(const char *a);               /* 1 flag, 2 takes a value, 0 not global */
int nmzci_command_owns(const char *cmd, const char *sub, const char *opt); /* sub: its subcommand (NULL: none) */
void nmzci_flags_cmdline(int verbose, int full, int explain);
void nmzci_take_flags(int *argc, char **argv);       /* --verbose --full --explain of one command */
int nmzci_shell_refuses(int argc, char **argv);      /* -m and the like on a shell line: 1 = refused */
int nmzci_verbose(void);
int nmzci_full(void);
int nmzci_explain(void);

/* line.c — no fixed-size buffers anywhere */
char *nmzci_read_line(FILE *f);            /* malloc'd, no '\n'; NULL at EOF */
char *nmzci_read_line_n(FILE *f, size_t *n); /* the same, *n its bytes (a zero byte in it too; round 6c) */
int nmzci_tokenize(const char *line, char ***out, const char **err); /* count or -1 */
void nmzci_free_tokens(char **tok, int n);
void nmzci_expand_home(int n, char **tok); /* ~/x -> HOME/x (and @~/x): each token after the command */
char *nmzci_home_path(const char *t);      /* the same for one path: a new string, NULL = nothing to expand */

/* util.c */
/* which training options were given: the library's flags (nmz_train_option) */
#define CLI_SET_LR NMZ_SET_LR
#define CLI_SET_MOMENTUM NMZ_SET_MOMENTUM
#define CLI_SET_BATCH NMZ_SET_BATCH
#define CLI_SET_EPOCHS NMZ_SET_EPOCHS
#define CLI_SET_TARGET NMZ_SET_TARGET
#define CLI_SET_SHUFFLE NMZ_SET_SHUFFLE
#define CLI_SET_OPTIMIZER NMZ_SET_OPTIMIZER
#define CLI_SET_BETAS NMZ_SET_BETAS
#define CLI_SET_SCHEDULE NMZ_SET_SCHEDULE
#define CLI_SET_VAL NMZ_SET_VAL
#define CLI_SET_CLIP NMZ_SET_CLIP
#define CLI_SET_CARRY NMZ_SET_CARRY
#define CLI_SET_PATIENCE NMZ_SET_PATIENCE
#define CLI_SET_SEQLEN NMZ_SET_SEQLEN
#define CLI_SET_DECAY NMZ_SET_DECAY
#define CLI_SET_WARMUP NMZ_SET_WARMUP
int nmzci_fail(const char *fmt, const char *arg); /* prints "error: ...", returns 1 */
int nmzci_lib_fail(const char *what);               /* adds nmz_last_error()          */
int nmzci_fail_hint(const char *fmt, const char *arg, const char *hint); /* + "hint: ..." (NULL: none) */
int nmzci_fail_file(const char *what, const char *path); /* "WHAT: no file /abs/path" */
int nmzci_need_net(nmzci_state *st);
int nmzci_parse_int(const char *s, int64_t lo, int64_t hi, int64_t *out);
int nmzci_parse_u64(const char *s, uint64_t *out);
/* generate's seed without --seed: a new one each run, 1..999999999 (cmd_generate.c) */
uint64_t nmzci_gen_seed(void);
int nmzci_parse_double(const char *s, double *out);
int nmzci_is_option(const char *s);
const char *nmzci_opt_value(int argc, char **argv, int *i);
char *nmzci_strdup(const char *s);
char *nmzci_strndup(const char *s, size_t n); /* its first n bytes (there are as many) */
char *nmzci_train_text(const nmz_train_opts *o); /* nmz_train_describe's text, whole (malloc'd; NULL = no memory) */
void nmzci_wipe_free(char **p); /* a secret: its bytes zeroed, freed, *p = NULL */
#define NMZCI_S(s) ((s) ? (s) : "") /* a text that may be NULL, as "" */
void nmzci_set_path(nmzci_state *st, const char *path);
void nmzci_replace_net(nmzci_state *st, nmz_net *net, const char *path);
void nmzci_print_train_config(const nmz_train_opts *o, int64_t per_epoch);
/* the training settings by name (the library's list): the main ones on one line, or all one per line; and --json's
 * "training" object */
void nmzci_print_train_settings(const nmz_net *net, int all);
void nmzci_json_train_settings(const nmz_net *net);
/* set's arguments are NAME VALUE pairs of words: 0, or 1 with the message printed */
int nmzci_set_pairs(int argc, char **argv);
int nmzci_train_option(int argc, char **argv, int *i, nmz_train_opts *o, unsigned *mask);
/* seq_len: for sequence nets, time steps per sample (0 = the model's setting) */
int nmzci_load_data(nmzci_state *st, const char *spec, int want_test, int64_t limit, int header, int64_t seq_len,
                  nmz_dataset **out);
/* data from tables: columns by name, windows from a series, .nmzd */
typedef struct nmzci_data_opts {
    int header;
    int64_t limit, seq_len;
    const char *inputs, *targets;
    int windowed;
    nmz_window_opts win;
    const char *val_rows; /* --val-window-rows: the validation file's column of window ends (default win.rows) */
    int inputs_only; /* prediction: target columns are not needed */
    int want_names;  /* through a table, for the input names (importance groups) */
    int learn_classes; /* training data: a new model takes its class labels (nmz_dataset_match_classes) */
    const char *window_option; /* the first window option given (--series, --stride, ...): each needs --window */
    int resize; /* --resize: an image model's images of another size fitted, not refused */
    double noise;        /* --noise N: an image-output model's inputs, its images with noise of sigma N (0..255) */
    uint64_t noise_seed; /* the noise's generator: the command's --seed */
    int diffusion;       /* a server's diffusion model: its data's draws come from noise_seed too */
} nmzci_data_opts;
/* an image-output model's input image C x H x W: 1, or 0 */
int nmzci_image_output_input(nmz_net *net, int64_t *c, int64_t *h, int64_t *w);
/* generate's options for an image-output model: --image FILE --out FILE.png [--resize] [--seed N, no effect]; 1 = bad
 * (said) */
int nmzci_gen_image_args(int argc, char **argv, const char **in, const char **out, int *resize);
/* generate's options for a diffusion model: "TEXT" --out FILE.png [--steps N] [--guidance G] [--seed N] [--count N, {n}
 * in --out]; o->seed drawn when not given; 1 = bad (said) */
int nmzci_gen_diffuse_args(int argc, char **argv, const char **text, const char **out, nmz_diffuse_opts *o, int64_t *count);
/* a diffusion model's images into --out's files, {n} the image's number: count of C x H x W in px, else PNG files'
 * bytes (a server's); where: "" or a server's note */
int nmzci_gen_write_images(const float *px, const unsigned char *const *png, const size_t *len, int64_t count, int64_t c,
                         int64_t h, int64_t w, const char *out, const nmz_diffuse_opts *o, const char *where);
void nmzci_print_train_head(int cancelled, int converged, int early, int64_t epochs, int64_t best, double loss,
                            double target);
int nmzci_groups_arg(const char *spec, char **out);
/* --checkpoint-every N (epochs) or a time: 30m, 2h (minutes; 0m: none); the other one -1. 1 = bad (said) */
int nmzci_checkpoint_arg(const char *v, int64_t *epochs, int64_t *minutes);
char *nmzci_checkpoint_path(const char *model); /* beside the model's file, else here (malloc'd; NULL = no memory) */
#define CLI_CHECKPOINT_MINUTES 30 /* a local run's checkpoints, as a server's default (checkpoint_minutes) */
void nmzci_sleep_ms(int64_t ms);
const char *nmzci_build_id(void); /* this program's build: "SHA DATE" (nmzc_options.program_build) */
const char *nmzci_program_name(void);    /* "neuromz-cli" (nmzc_options.program) */
const char *nmzci_program_version(void); /* "2.3.0" (nmzc_options.program_version) */
/* the server's program and build ("neuromz-server 2.0.0-dev, build 23ef77c 2026-11-29"), and the
 * capabilities this program uses that it lacks, comma-separated ("" = none), for older-server notes */
const char *nmzci_server_build(nmzci_state *st);
char *nmzci_server_lacks(nmzci_state *st, int *count); /* malloc'd ("" = nothing; NULL = no memory) */
/* client.conf's preferences: above every profile, or the chosen profile's (which wins); cuda_module above them only */
enum {
    NMZCI_CONF_CPU_KERNELS,
    NMZCI_CONF_GPU_DRIVER,
    NMZCI_CONF_CUDNN_PATH,
    NMZCI_CONF_CUDA_MODULE,
    NMZCI_CONF_COMPRESS,
    NMZCI_CONF_COMPRESS_LEVEL,
    NMZCI_CONF_REPLY_TIMEOUT,
    NMZCI_CONF_CHECKPOINT_MINUTES, /* a local run's checkpoints, every N minutes (0: none) */
    NMZCI_CONF_TRANSFER_RETRIES,   /* an upload, a download or an import whose connection broke: tried again N times */
    NMZCI_CONF_HASHES_KEPT,        /* client.hashes: the files whose SHA-256 it remembers */
    NMZCI_CONF_POLL_MS,            /* a job's status asked every N ms while its progress line shows it (jobs wait) */
    NMZCI_CONF_DETACH_WAIT_S,      /* --detach: N seconds for a queued job with nothing ahead of it to start */
    NMZCI_CONF_HISTORY,            /* the shell's line editor: the lines it keeps (the program's: nmzc_session) */
    NMZCI_CONF_PAGE_SIZE,          /* a listing's page: the most items a request asks the server for (2.0.0's round 5d) */
    NMZCI_CONF_GENERATE_ATTEMPTS,  /* generate of items: the texts tried for each distinct one at most (round 5d) */
    NMZCI_CONF_MAX_PAYLOAD_VALUES, /* a server's answer: the most values it may hold (round 5e: 262 144, fixed) */
    NMZCI_CONF_MAX_PAYLOAD_DEPTH,  /* ... and its deepest nesting (round 5e: 32, fixed) */
    /* (round 6d) local collections (a server's are its settings of the same names) */
    NMZCI_CONF_COLL_CHUNK,          /* collections.chunk_tokens: a file's chunks, about N tokens each */
    NMZCI_CONF_COLL_OVERLAP,        /* collections.chunk_overlap: tokens shared by neighbouring chunks */
    NMZCI_CONF_COLL_HNSW_MIN,       /* collections.hnsw_min_items: from N items on, an HNSW index */
    NMZCI_CONF_COLL_HNSW_M,         /* collections.hnsw_m: the index's links a node */
    NMZCI_CONF_COLL_HNSW_EFC,       /* collections.hnsw_ef_construction */
    NMZCI_CONF_COLL_HNSW_EFS,       /* collections.hnsw_ef_search (a search uses max(it, k)) */
    NMZCI_CONF_COLL_HNSW_REBUILD,   /* collections.hnsw_rebuild_removed: % removed that rebuilds the index */
    NMZCI_CONF_COLL_COMPACT,        /* collections.compact_removed: % removed that rewrites the file */
    NMZCI_CONF_COLL_SEARCH_K,       /* collections.search_k: search's --k when not given */
    NMZCI_CONF_COLL_CONTEXT_K,      /* collections.context_k: --context's --k when the model's context-k is unset */
    NMZCI_CONF_N
};
const char *nmzci_conf(int key);      /* its text as client.conf has it, "" = not set */
/* the context's number settings from client.conf (ctx.h): 0 = right; else -1 and *why (malloc'd; NULL: out of
 * memory) is the first wrong one's message without "error: " */
int nmzci_conf_numbers(char **why);
const char *nmzci_conf_key(int key);  /* its name in client.conf */
/* (round 6d) a collections.* setting in force (key NMZCI_CONF_COLL_*) */
int64_t nmzci_coll_setting(int key);
/* the defaults of the new ones (2.0.0's round 5a: they were fixed numbers) */
#define NMZCI_TRANSFER_RETRIES 3
#define NMZCI_HASHES_KEPT 500
#define NMZCI_POLL_MS 1000
#define NMZCI_DETACH_WAIT_S 5
#define NMZCI_HISTORY 200
#define NMZCI_PAGE_SIZE 1000 /* (round 5d: it was the fixed page every listing asked; 1000 is every 1.2 server's limit) */
#define NMZCI_GENERATE_ATTEMPTS 50 /* (round 5d: it was fixed; a server's own is its [limits] generate_attempts) */
#define NMZCI_MAX_PAYLOAD_VALUES 262144 /* (round 5e: the protocol's NMZP_MAX_VALUES, fixed; a server's own is its [limits]) */
#define NMZCI_MAX_PAYLOAD_DEPTH 32 /* (... NMZP_MAX_DEPTH) */
/* (round 6d) the local collections' settings' defaults: the server's defaults of its settings of the same names */
#define NMZCI_COLL_CHUNK 256
#define NMZCI_COLL_OVERLAP 32
#define NMZCI_COLL_HNSW_MIN 20000
#define NMZCI_COLL_HNSW_M 16
#define NMZCI_COLL_HNSW_EFC 200
#define NMZCI_COLL_HNSW_EFS 100
#define NMZCI_COLL_HNSW_REBUILD 20
#define NMZCI_COLL_COMPACT 30
#define NMZCI_COLL_SEARCH_K 10
#define NMZCI_COLL_CONTEXT_K 4
#define nmzci_conf_cpu_kernels() nmzci_conf(NMZCI_CONF_CPU_KERNELS)
#define nmzci_conf_gpu_driver() nmzci_conf(NMZCI_CONF_GPU_DRIVER)
#define nmzci_conf_compress() nmzci_conf(NMZCI_CONF_COMPRESS)
#define nmzci_conf_compress_level() nmzci_conf(NMZCI_CONF_COMPRESS_LEVEL)
#define nmzci_conf_reply_timeout() nmzci_conf(NMZCI_CONF_REPLY_TIMEOUT)
#define NMZCI_REPLY_TIMEOUT_MS 600000          /* reply_timeout_ms's default: inference on a big model may take a while */
#define nmzci_conf_cudnn_path() nmzci_conf(NMZCI_CONF_CUDNN_PATH)
#define nmzci_conf_cuda_module() nmzci_conf(NMZCI_CONF_CUDA_MODULE)
void nmzci_print_outputs(const float *y, int64_t n_out, int n_cls, const char *const *cls, int ce);
int nmzci_read_rows(const char *path, int64_t n_in, float **out, int64_t *n_rows);
void nmzci_data_defaults(nmzci_data_opts *d);
int nmzci_data_used(const nmzci_data_opts *d);
int nmzci_data_option(int argc, char **argv, int *i, nmzci_data_opts *d); /* 1 consumed, 0 not, -1 bad */
int nmzci_data_check(const nmzci_data_opts *d); /* the options together: 1 = refused (said) */
int nmzci_is_nmzd(const char *path);
char *nmzci_read_file(const char *path, size_t *n); /* the whole file, NUL-terminated; NULL on failure */
void nmzci_gen_session_drop(nmzci_state *st);       /* before the net changes or another command uses it */
int nmzci_nmzd_version(const char *path); /* 1, 2 (float64 columns), 0: not .nmzd */
/* like nmzci_load_data, through a table when columns, windows or a .nmzd file are involved */
int nmzci_is_csv(const char *path); /* ends in .csv */
/* where the data come from: the package's scripts, or a source build's target */
#ifdef _WIN32
#define CLI_DATA_HINT(script, target) \
    "powershell -File scripts\\" script ".ps1 (in the package), or from source: cmake --build build --target " target
#else
#define CLI_DATA_HINT(script, target) "sh scripts/" script ".sh (in the package), or from source: cmake --build build --target " target
#endif
void nmzci_unescape(char *s);                           /* \n -> newline, \\ -> backslash */
void nmzci_unescape_text_options(int argc, char **argv); /* --text, --stop, --say, --end */
/* generate's text: its first argument, or --file FILE (*owned: the file's text, to free) */
int nmzci_generate_text(int argc, char **argv, const char **text, char **owned);
/* generate --out FILE and --run CMD: each result written to FILE ({n}: its number, 1..N) and CMD run after it
 * ({out}: that file, {n}), on this machine whether the model is here or on a server; never stored */
typedef struct nmzci_gen_dest {
    const char *out, *run;
    int results, failed; /* results put; --run commands that failed */
    char **files;        /* the files written, for --json */
    int *codes;          /* each --run's exit code (-1: none ran) */
} nmzci_gen_dest;
int nmzci_gen_dest_option(nmzci_gen_dest *d, const char *opt, const char *val); /* 1: --out or --run taken */
int nmzci_gen_dest_check(const nmzci_gen_dest *d, int64_t count);                   /* 0, or 1 with the error printed */
int nmzci_gen_dest_put(nmzci_gen_dest *d, int n, const char *prime, const char *text); /* 0, or 1: the file failed */
int nmzci_gen_dest_putn(nmzci_gen_dest *d, int n, const char *prime, const char *text, size_t n_text); /* text: n_text bytes */
int nmzci_gen_dest_end(nmzci_gen_dest *d); /* --json's "outputs"; 1 when a file or a --run failed */
void nmzci_gen_window_note(int64_t window);  /* the text goes past the model's context window (nmz_gen_window): said */
void nmzci_gen_stopped(void);            /* after Ctrl-C (nmzci_ctrl_c): said (--json: "interrupted") */
/* generation settings stored with a text model: set length N | temperature X | end TEXT */
typedef struct nmzci_gen_set {
    int has_length, has_temperature, has_end, has_chat_user, has_chat_agent;
    int64_t length;
    double temperature;
    const char *end, *chat_user, *chat_agent;
    int has_context_layout, has_context_item, has_context_k; /* (round 6d) generate/chat --context's layout */
    const char *context_layout, *context_item;
    int64_t context_k;
} nmzci_gen_set;
/* `Context: layout "...", item "...", k N` (NULL / 0: the defaults, said); --json "context_settings" */
void nmzci_print_context_settings(const char *layout, const char *item, int64_t k);
int nmzci_gen_setting(int argc, char **argv, int *i, nmzci_gen_set *gs);
void nmzci_print_gen_settings(int64_t length, double temperature, const char *end); /* one line, with its newline */
void nmzci_json_gen(int64_t length, double temperature, const char *end);
void nmzci_print_chat_format(const nmz_net *net); /* `chat user "..." agent "..."`, or how to set them; --json "chat" */
void nmzci_print_chat_text(const char *user, const char *agent); /* the same from the prefixes (NULL: none) */
void nmzci_print_text_line(const char *line, long long params); /* after `new text` */           /* --json: "generate": {...} */
void nmzci_text_escape(int on);                         /* generate --escape */
void nmzci_put_text(const char *p, size_t n);           /* generated text, escaped with --escape */
int nmzci_load_data_ex(nmzci_state *st, const char *spec, int want_test, const nmzci_data_opts *d, nmz_dataset **out);
/* FILE, glob patterns and @LIST arguments -> files (malloc'd) */
int nmzci_expand_files(int n_specs, char **specs, char ***out, int *n_out);
void nmzci_free_files(char **v, int n);
/* print one code point readably ("a", "⏎" for newline, "␣" for space; ASCII
 * mode: \n, ' ', U+0645) into buf */
const char *nmzci_char_label(uint32_t cp, char *buf, size_t n);

/* ctx.c — what a command writes: to the caller's write callback (NMZC_OUT, NMZC_ERR), captured while the
 * output is JSON; NMZC_TRACE's lines never are */
#include "neuromz_client.h"
#include <stdarg.h>
#if defined(__GNUC__)
#define CLI_PRINTF(f, a) __attribute__((format(printf, f, a)))
#else
#define CLI_PRINTF(f, a)
#endif
void nmzci_write(int stream, const char *p, size_t n);
int nmzci_printf(const char *fmt, ...) CLI_PRINTF(1, 2);
int nmzci_eprintf(const char *fmt, ...) CLI_PRINTF(1, 2);
/* printf's text, whole, malloc'd (NULL: out of memory) */
char *nmzci_aprintf(const char *fmt, ...) CLI_PRINTF(1, 2);
char *nmzci_vaprintf(const char *fmt, va_list ap);
/* *to := a malloc'd copy of s (NULL: ""), the one before freed; -1 = out of memory (*to as it was) */
int nmzci_set_str(char **to, const char *s);
/* a list's next page: the server's cursor, whole (it is opaque), malloc'd into *cursor; NULL = the last page (also
 * when there is no memory: said, -1) */
int nmzci_set_cursor(char **cursor, const char *next);
/* a new file's path in the temporary folder (TEMP, else TMPDIR, else "."): PREFIX, 8 random hex digits, EXT
 * (malloc'd; NULL = no memory) */
char *nmzci_temp_path(const char *prefix, const char *ext);
/* a layer's one-line description, and a text model's line ("" for another model), whole (malloc'd; NULL = no
 * memory) */
char *nmzci_layer_text(const nmz_layer *l);
char *nmzci_net_text_line(const nmz_net *net);
int nmzci_vprintf(const char *fmt, va_list ap);
int nmzci_veprintf(const char *fmt, va_list ap);
int nmzci_putchar(int c);
int nmzci_puts(const char *s); /* and a newline */
int nmzci_fputs_out(const char *s);
int nmzci_fputs_err(const char *s);
int nmzci_fputc_out(int c);
int nmzci_fputc_err(int c);
size_t nmzci_fwrite_out(const void *p, size_t size, size_t n);
size_t nmzci_fwrite_err(const void *p, size_t size, size_t n);
void nmzci_flush(int stream);
void nmzci_trace_line(const char *line); /* NEUROMZ_TIMING's: past the capture, as before */
FILE *nmzci_out_file(void);              /* a file whose bytes go to the output when it ends (nmzci_out_file_end) */
void nmzci_out_file_end(FILE *f);
/* a command's output, captured when json (else only its messages are kept); nmzci_capture_end gives both (malloc'd) */
void nmzci_capture_begin(int json);
void nmzci_capture_end(char **out_text, char **err_text);
void nmzci_capture_keep(const char *out, const char *err); /* the last command's, for nmzc_result_text */
char *nmzci_json_run_object(const nmzci_state *st, int rc, int timings);
char *nmzci_json_stopped_object(const nmzci_state *st, int lines, const char *message); /* (nmzc_stopped_json) */
/* the caller's facts: is the output (input) a terminal, its columns */
int nmzci_stdout_is_tty(void);
int nmzci_stdin_is_tty(void);
/* a password, through the caller (nmzc_callbacks.read_password, else read_secret): malloc'd (the caller wipes and frees
 * it), NULL = none */
char *nmzci_read_password(const char *prompt);
#define NMZCI_SECRET_ROOM 512 /* read_secret's buffer: that callback's own size (a program's of before read_password) */
/* a line of the user's input (nmzc_callbacks.read_line): malloc'd, NULL at its end */
char *nmzci_input_line(void);
/* a yes or no through the caller (nmzc_callbacks.confirm), while the output is text: 1 yes, 0 no, -1 no one to ask */
int nmzci_confirm(const char *question);
/* an environment variable: the caller's getenv callback, else the process's (UTF-8 on Windows); 0 = set, not empty */
int nmzci_env_utf8(const char *name, char *out, size_t n);
/* the same, whole: malloc'd; NULL = not set, empty, or out of memory (the process's own: nmzci_env_process_text) */
char *nmzci_env_text(const char *name);
char *nmzci_env_process_text(const char *name);
const char *nmzci_getenv(const char *name); /* NULL: not set */

/* platform.c — the only file that talks to the operating system */
/* a lock that the thread holding it may take again (a context's: ctx.c); nmzci_lock_try: 1 = taken */
typedef struct nmzci_lock nmzci_lock;
nmzci_lock *nmzci_lock_new(void); /* NULL: out of memory */
void nmzci_lock_free(nmzci_lock *k);
void nmzci_lock_take(nmzci_lock *k);
int nmzci_lock_try(nmzci_lock *k);
void nmzci_lock_give(nmzci_lock *k);
double nmzci_now(void);       /* seconds, monotonic where available */
/* NEUROMZ_TIMING=1: where a call's time goes, one line per step on stderr
 * ("timing: 0.0123 s (+0.0040) what"). Off: nothing is measured. */
void nmzci_timing_init(void);
int nmzci_timing_on(void);
void nmzci_timing(const char *fmt, ...);
/* client.conf's default place (%APPDATA%, $XDG_CONFIG_HOME or ~/.config) */
char *nmzci_client_config_path(void); /* the platform's place for client.conf: malloc'd (NULL: out of memory) */
char *nmzci_home_text(void); /* HOME / USERPROFILE: malloc'd; NULL = not known */
/* the first line CMD prints, whole, without its end (malloc'd; NULL: none, or out of memory); *ok = it ran and
 * exited 0 */
char *nmzci_command_line(const char *cmd, int *ok);
/* CMD through the system's shell on this machine; its exit code, or -1 (platform.c) */
int nmzci_shell_run(const char *cmd, int out_to_err);
int nmzci_make_parents(const char *file); /* the folders of a file's path, made where missing; 0 = there */
/* the process's environment variable as UTF-8 (Windows: not the ANSI code page); 0 = set and not empty */
int nmzci_env_process(const char *name, char *out, size_t n);
int nmzci_predict_dataset(nmz_net *net, const nmz_dataset *ds, float *y); /* every row, lazy windows too */
const char *nmzci_job_state_phrase(const char *state); /* "is running", "has succeeded", "was cancelled" */
#define CLI_S(n) ((n) == 1 ? "" : "s") /* a plural's ending: "%d row%s", n, CLI_S(n) */
FILE *nmzci_fopen(const char *path, const char *mode); /* UTF-8 file names everywhere */
FILE *nmzci_fopen_private(const char *path, const char *mode); /* the user's only: 0600 */
int nmzci_open_to_others(const char *path, unsigned *mode);    /* group/other permission bits */
int nmzci_file_exists(const char *path);               /* a regular file */
int nmzci_replace_file(const char *tmp, const char *path); /* tmp becomes path, in one step; 0 = ok */
int nmzci_remove_file(const char *path);               /* 0 = removed */
long long nmzci_file_size(const char *path);           /* -1 when it is not a file */
int nmzci_fseek64(FILE *f, long long offset);         /* from the start, past 2 GiB too; 0 = ok */
/* a file's size and modification time (ns), for the client's hash cache; 0 = ok */
int nmzci_file_stamp(const char *path, long long *size, long long *mtime);
int nmzci_has_wildcard(const char *s);
/* the files a pattern matches, sorted bytewise (malloc'd); 0 = ok, also with none */
int nmzci_glob(const char *pattern, char ***out, int *n);
int nmzci_glob_all(const char *pattern, char ***out, int *n); /* folders too */

/* cmd_train.c: every row's predictions as CSV (%.9g), "-" = stdout */
int nmzci_write_predictions(nmzci_state *st, const char *path, const nmz_dataset *ds, const float *y, int header,
                          int with_targets);
/* cmd_vocab.c (round 6a): tokenize, predict TEXT --top N, show vocab --full, vocab remove (here and on a server) */
int nmzci_cmd_tokenize(nmzci_state *st, int argc, char **argv);
int nmzci_cmd_vocab(nmzci_state *st, int argc, char **argv);
int nmzci_predict_text(nmzci_state *st, int argc, char **argv);   /* a local text model's next units */
int nmzci_r_predict_text(nmzci_state *st, int argc, char **argv); /* a server's */
int nmzci_show_vocab_full(nmzci_state *st);                       /* a local BPE model's every token */
int nmzci_r_show_vocab_full(nmzci_state *st, int *handled);       /* a server's (vocab-review; else *handled 0) */
/* a unit's bytes as the views show them (a server's bytes, round 6a's way: ␣ a space, ⏎ a line break, \xNN a byte
 * that is no whole character; ASCII when the output is): malloc'd, NULL = no memory */
char *nmzci_label_bytes(const unsigned char *b, size_t len);
void nmzci_json_hex(const char *k, const unsigned char *b, size_t len); /* --json: bytes as lowercase hex */
/* cmd_steps.c (round 6b): generate TEXT --top N, a text built one unit at a time (here and on a server) */
int nmzci_has_top(int argc, char **argv); /* --top is one of the words */
int nmzci_generate_top(nmzci_state *st, int argc, char **argv);
/* cmd_explore.c (round 6c): show stages, show weights --stage S, show values --text T --stage S (here or on a server) */
int nmzci_is_explore_view(int argc, char **argv);
int nmzci_show_explore(nmzci_state *st, int argc, char **argv);

/* cmd_collect.c (round 6d): embed, collections, search, and generate/chat --context COLLECTION (RAG) */
int nmzci_cmd_embed(nmzci_state *st, int argc, char **argv);
int nmzci_cmd_collections(nmzci_state *st, int argc, char **argv);
int nmzci_cmd_search(nmzci_state *st, int argc, char **argv);
int nmzci_is_whole_number(const char *s); /* only digits: generate --context N's window, not a collection */
int nmzci_need_collections(nmzci_state *st, const char *what); /* a server without them: said (older), 1 */
typedef struct nmzci_hit {
    int64_t id, start, end, line;
    double score;
    char *text, *source; /* malloc'd (text: n_text bytes and a NUL) */
    size_t n_text;
} nmzci_hit;
typedef struct nmzci_hits {
    nmzci_hit *h;
    int64_t n, k;
    char *method;          /* "exact" | "hnsw" (malloc'd) */
    int64_t model_version; /* a server's (-1: none) */
    double search_ms;      /* the search's own time, the embedding not counted (the server's there; < 0: none) */
} nmzci_hits;
/* the k nearest items of collection NAME to the text (n bytes), here or on a server; other_ok: the session's model
 * may be another (generate's), and the collection's own is read from its file. 0, or 1 (said) */
void nmzci_coll_uncache(nmzci_state *st); /* closes the searched collection kept open (coll_ro) */
int nmzci_coll_query(nmzci_state *st, const char *name, const char *text, size_t n, int64_t k, int exact, int other_ok,
                     nmzci_hits *out);
void nmzci_hits_free(nmzci_hits *h);
typedef struct nmzci_rag {
    const char *collection; /* --context NAME (NULL: none; the caller's word) */
    int64_t k;              /* --k N (0: the model's context-k, else client.conf's collections.context_k) */
    int prompt_only;        /* generate --prompt-only: the prompt made and printed, nothing generated (Lab's Build) */
    int64_t window;         /* generate's smaller window, --context N or --window N (0: the model's): the items fit it */
    const char *window_opt; /* the option that gave it ("--context" or "--window"; left in argv for generate) */
    nmzci_hits hits;
    int64_t used;           /* the first `used` hits are in the prompt; the rest were dropped (they did not fit) */
    char *prompt;           /* the layout: what the model reads (n_prompt bytes, a NUL after them) */
    size_t n_prompt;
} nmzci_rag;
/* --context NAME (not a whole number: that stays the window, read into r->window, as --window N, its synonym) and
 * --k N out of argv; 0, or 1 (said) */
int nmzci_rag_take(int *argc, char **argv, nmzci_rag *r);
/* the search for question q (nq bytes), the prompt in the model's layout, the farthest items dropped until it fits
 * net's window with `fixed` more units and the answer's room (length, at most a third of the window); say: the items
 * used listed (text output). 0, or 1 (said) */
int nmzci_rag_build(nmzci_state *st, nmzci_rag *r, const nmz_net *net, const char *q, size_t nq, int64_t length,
                    int64_t fixed, int say);
void nmzci_rag_json(const nmzci_rag *r); /* --json: "context" */
int nmzci_rag_prompt_only(const nmzci_rag *r); /* generate --prompt-only: the prompt printed (--json: "prompt", "context") */
void nmzci_rag_free(nmzci_rag *r);
/* cmd_chat.c: a text's length in net's units (BPE tokens, else UTF-8 characters); (size_t)-1: it cannot tell */
size_t nmzci_count_units(const nmz_net *net, const char *s, size_t len);

/* cmd_show.c: an importance result, printed and in --json (local and remote) */
void nmzci_print_importance(const nmz_importance *imp, const char *data);
/* util.c: an output value as both modes print it (%.6g; JSON and files: full precision) */
const char *nmzci_fmt_output(float v);
const char *nmzci_fmt_size(long long n, char *buf, size_t len);   /* "6 KB" */
const char *nmzci_fmt_count(long long n, char *buf, size_t len);  /* "124.4M" */
int nmzci_strcasecmp(const char *a, const char *b);
int nmzci_test_numbers(int argc, char **argv); /* `test 1 1`: 1 = refused */
void nmzci_wrote_file(const char *what, const char *path);       /* "trace -> t.json (6 KB)" */
void nmzci_json_file(const char *path);                          /* --json: "file", "bytes" */
/* commands.c: a trace as one JSON object {"model", "input", "target", "forward", "loss", "backward", "update"};
 * input: x[nx] or text (sequence models: the text, ids as targets) */
int nmzci_write_trace(const char *path, const nmz_trace_recorder *rec, const char *model, const float *x, int64_t nx,
                    const char *text, const float *t, int64_t nt);

/* json.c: --json, one object per command */
int nmzci_json_enabled(void);
void nmzci_json_enable(int on);
void nmzci_json_reset(void);
void nmzci_json_depth_free(void); /* (the context ends) */
void nmzci_json_str(const char *k, const char *v); /* k NULL inside arrays */
void nmzci_json_strn(const char *k, const char *v, size_t n); /* n bytes: a NUL byte is \u0000 (round 6b) */
void nmzci_json_num(const char *k, double v);
void nmzci_json_timing(double at, double step, const char *what); /* NEUROMZ_TIMING with --json */
void nmzci_json_float(const char *k, float v);
void nmzci_json_int(const char *k, long long v);
void nmzci_json_add_int(const char *k, long long v); /* again in one object: the sum */
void nmzci_json_bool(const char *k, int v);
void nmzci_json_null(const char *k);
void nmzci_json_begin_obj(const char *k);
void nmzci_json_end_obj(void);
void nmzci_json_begin_arr(const char *k);
void nmzci_json_end_arr(void);
void nmzci_json_floats(const char *k, const float *v, int64_t n);
#define CLI_JSON_OFF 0
#define CLI_JSON_ONE 1   /* --json: one object for the run */
#define CLI_JSON_LINES 2 /* --jsonl: one line per step, as it ends */
int nmzci_json_lines(void);
void nmzci_json_step(const char *name, int rc, const char *err_text); /* after a command (nmzci_run) */
void nmzci_json_run_error(const char *msg, const char *hint);          /* an error outside every step */
void nmzci_json_finish(const nmzci_state *st, int rc);                   /* the run's object (main) */
void nmzci_json_train(const nmz_train_result *r, int files, int64_t samples);
void nmzci_json_epoch(const nmz_epoch_info *e);
char *nmzci_abspath(const char *path);                 /* malloc'd; the path itself if unresolvable */

/* device.c: where networks compute (--device auto|cpu|cuda) */
int nmzci_device_set(nmzci_state *st, const char *name, int by_user); /* 0 ok, 1 bad name */
/* (round 6a) the device a request asks of the server: --device's, not `set device`'s (this computer's); NULL: none */
const char *nmzci_server_device(const nmzci_state *st);
/* select the requested backend if not done yet (before a command computes) */
int nmzci_device_apply(nmzci_state *st);
/* the selected device for a settings line: value "cuda", tag "[auto]" or
 * "[yours]", and why (device name and memory, or why auto took the CPU) */
char *nmzci_device_describe(const nmzci_state *st, char *value, size_t nv, const char **tag); /* why: malloc'd, whole */
void nmzci_device_memory_report(void); /* on a GPU: "GPU memory: ... at most" */
int nmzci_show_device(nmzci_state *st);

/* remote*.c: the same commands against a neuromz-server */
/* choose local or remote from client.conf, --profile, --host, --token; 0 = ok */
int nmzci_remote_setup(nmzci_state *st, const char *profile, const char *host, const char *token, const char *user,
                     const char *project);
/* run argv in remote mode: *handled = 0 leaves it to the local command (show, help...) */
int nmzci_remote_run(nmzci_state *st, int argc, char **argv, int *handled);
/* compare in remote mode: a model's structure, and its last-position-only pass over text as trace events */
int nmzci_remote_structure(nmzci_state *st, const char *name, nmz_net **out);
/* a comparison's numbers for one model of the server ("ids": the text, n ids; layer_n from 1): its answer */
struct nmzp_val;
int nmzci_remote_survival(nmzci_state *st, const char *name, const int *ids, int64_t n, int layer_n,
                         struct nmzp_val **out);
/* models.survival's n_keep, b (n bytes): T int32, or T int64 when the answer says "wide": true (PROTOCOL 1.3);
 * *out = the T numbers (malloc'd), or NULL when there are none (no bin, not T of them, no memory) */
void nmzci_read_n_keep(const unsigned char *b, size_t n, int64_t T, int wide, int64_t **out);
/* models.parameters' bytes (n of them) into net's structure: u32 rank, shape and columns kept, or u64 when the
 * head says "wide": true (PROTOCOL 1.3). 0 = read, 1 = they do not fit the structure, 2 = out of memory */
int nmzci_read_parameters(nmz_net *net, const unsigned char *p, size_t n, int wide);
/* trace and step of a server's model: the program's sample and view choices go there; the pass and its view are
 * made there and the view's lines are printed here (seq NULL: a model of one sample). The target is t, or classes
 * (a text model's next ids, one per element of x: sent as ids, not one-hot) */
int nmzci_remote_view(nmzci_state *st, int apply, const nmz_tensor *x, const nmz_tensor *t, const int *classes, int argc,
                    char **argv, const nmz_explain_opts *eo, const nmz_explain_seq *seq, double *loss, int64_t *step,
                    char **lines, size_t *n_lines);
/* show gates, show attention of a server's model: the statistics computed by the server (text NULL: of the
 * model's training data there, chars from character `from`, 0 = its default); dataset gets the training
 * data's name, whole ("" for a text; the context's, as nmzci_remote_data's) */
int nmzci_remote_gate_stats(nmzci_state *st, const char *text, int64_t from, int64_t chars, nmz_gate_stats *out, int64_t *n,
                      const char **dataset);
int nmzci_remote_attention_stats(nmzci_state *st, const char *text, int64_t from, int64_t chars, int layer_n, int head_n,
                           nmz_attn_stats *out, int **ids, int64_t *n, const char **dataset);
void nmzci_remote_free(nmzci_state *st);
void nmzci_remote_texts_free(nmzci_remote *r); /* its malloc'd texts (the password wiped) */
/* client.conf's path (NEUROMZ_CLIENT_CONFIG, else the platform's place): malloc'd, NULL = out of memory */
char *nmzci_config_path(void);
const char *nmzci_remote_where(const nmzci_state *st); /* "server HOST:PORT"; --verbose: profile, user, project */
const char *nmzci_remote_server(const nmzci_state *st); /* "server HOST:PORT (P)": the run's provenance line */
const char *nmzci_remote_on(const nmzci_state *st, const char *extra); /* " (on server ..., extra)" with --verbose, else "" */
/* cmd_train.c: the progress line of training (local, and remote from the server's events) */
typedef struct nmzci_prog {
    int every, quiet, tty, max_epochs, ce, has_val;
    int drawn; /* characters of the live line now on screen (0 = none) */
    int64_t epoch;  /* the epoch running, 1-based: never less than before */
    double frac;    /* the part of the run done, 0..1: never less than before */
    double t0, last_draw, loss, val;
    double after;   /* a plan's stages after this run, in seconds (jobs wait MODEL); -1: none */
    char lead[48];  /* before the line: a plan's "stage 6/87  " */
    char phase[48]; /* what the epoch is at: "training 45%", "validating 45%", "saving"; "" between epochs */
} nmzci_prog;
void nmzci_prog_init(nmzci_prog *p, int max_epochs, int every, int has_val, int ce, int quiet);
void nmzci_prog_batch(nmzci_prog *p, int64_t epoch, int64_t batch, int64_t n_batches);
/* the passes after an epoch's mini-batches: WHAT (evaluating, validating) done of total samples, or saving (total 0) */
void nmzci_prog_phase(nmzci_prog *p, int64_t epoch, const char *what, int64_t done, int64_t total);
/* work that is not by epochs (a ranking's passes): what it is at, and the part F of it done (never back) */
void nmzci_prog_part(nmzci_prog *p, const char *what, double f);
void nmzci_prog_epoch(nmzci_prog *p, const nmz_epoch_info *info);
/* the line as TEXT (a server's job that waits, prepares, or counts rows or passes), with the time since t0 if
 * timed */
void nmzci_prog_text(nmzci_prog *p, const char *text, int timed);
void nmzci_prog_end(nmzci_prog *p);
/* the run's time left at its pace so far, in seconds; -1 before there is enough to tell */
double nmzci_prog_left(const nmzci_prog *p);
/* how a training run ended, for its summary line */
typedef struct nmzci_train_end {
    int cancelled, converged, early, ce;
    int in_training; /* (2.3.0) loss and accuracy measured as the one epoch trained, not by a pass after it */
    int64_t epochs, best;
    double loss, target, acc, vloss, vacc, secs;
    double psnr, vpsnr; /* an image output's (NaN otherwise) */
    int64_t batch;
    int accumulate; /* the mini-batch and the mini-batches an update (> 1: the line says the update's samples) */
    const char *val_what; /* " (FILES)", " (last 10% of the data)": --verbose's validation line (the caller's, whole;
                           * NULL = "") */
    const char *where;    /* --verbose: " (on server ...)" after a remote run (the caller's; NULL = "") */
} nmzci_train_end;
void nmzci_print_train_summary(const nmzci_train_end *e);
#define CLI_SAMPLE_LENGTH 200 /* train --sample: the characters of each sample, unless --sample-length says */
#define CLI_SAMPLE_MAX 4000 /* a server's sample_length before no-fixed-limits: 1 to 4000 (PROTOCOL.md, train-sample) */
/* "  AUC per output (validation): 1 0.93 2 0.71" when any is known; --json "output_auc" */
void nmzci_warn_collapse(int bit, int64_t a, int64_t b, int layer, double v, int epoch); /* the collapse warnings */
/* the kept epoch's AUC and accuracy per output, as many outputs as it has (malloc'd, grown: they were 64 before
 * 2.0.0's round 5a, the rest dropped) */
typedef struct nmzci_out_metrics {
    double *auc, *acc;
    int64_t n, cap;
} nmzci_out_metrics;
void nmzci_keep_output_metrics(const nmz_epoch_info *info, nmzci_out_metrics *m);
void nmzci_out_metrics_free(nmzci_out_metrics *m);
/* (round 6a) each validation file's loss and accuracy of the kept epoch (auc = loss, acc = accuracy), and their lines */
void nmzci_keep_val_parts(const nmz_epoch_info *info, nmzci_out_metrics *m);
void nmzci_print_val_parts(const char *const *names, int n_names, const nmzci_out_metrics *m);
void nmzci_print_output_accuracy(const char *what, const char *key, const double *acc, int64_t n);
void nmzci_print_output_metrics(const double *auc, const double *acc, int64_t n);
/* cmd_train.c: the epoch line of train (shared with remote training) */
void nmzci_print_epoch(const nmz_epoch_info *info, int ce, int has_val, double t0);
void nmzci_print_acc(double acc);

/* cmd_new.c */
int cmd_new(nmzci_state *st, int argc, char **argv);
int cmd_preset(nmzci_state *st, int argc, char **argv); /* the presets folder: list, show, save, delete, restore */
/* the presets shipped with the program (generated from presets/NAME.preset), ending with {NULL, NULL} */
typedef struct nmzci_shipped_preset {
    const char *name, *text;
} nmzci_shipped_preset;
extern const nmzci_shipped_preset nmzci_shipped_presets[];
/* `new`'s arguments with --preset NAME replaced by the preset's (first, then the command's own); argv[0] kept */
typedef struct nmzci_args {
    int argc, n_own;
    char **argv, **own;
} nmzci_args;
int nmzci_preset_args(int argc, char **argv, nmzci_args *out); /* 0, or 1 with the error printed */
void nmzci_args_free(nmzci_args *a);
int nmzci_mkdir(const char *path);                      /* 0 = made or there already */
int nmzci_is_dir(const char *path);                     /* 1: a folder */
/* a generation that can be stopped (nmzc_request_stop, the caller's Ctrl-C): on clears the request; read
 * nmzci_stopped() before turning it off (ctx.c) */
void nmzci_catch_ctrl_c(int on);
void nmzci_print_new_summary(const char *const *descs, const char *const *types, int n, long long params, const char *loss,
                           const char *train); /* two lines */
void nmzci_print_net_summary(nmz_net *net); /* as `new` prints it */

/* commands.c */
/* Run one command (argv[0] is the command name). Returns 0 on success. */
int nmzci_run(nmzci_state *st, int argc, char **argv);
void nmzci_state_free(nmzci_state *st);
void nmzci_print_help(const char *topic, const char *sub); /* sub: help new TYPE */

/* print.c: the symbols, the rule, and the library's views (nmz_explain_*) to standard output */
typedef nmz_explain_opts print_opts; /* the views' choices (rows, terms, --full, --at C,Y,X) */
void nmzci_print_set_ascii(int ascii);
int nmzci_print_is_ascii(void);
/* Pick the UTF-8 or the ASCII spelling of a symbol. */
const char *nmzci_sym(const char *utf8, const char *ascii);
void nmzci_print_rule(void);
void nmzci_print_line(const char *line, void *user); /* a view's line to standard output */
nmz_explain_opts nmzci_explain_opts(void);          /* --ascii, --explain, --full */
/* cmd_seq.c: commands for sequence models */
int cmd_compare(nmzci_state *st, int argc, char **argv);
/* cmd_chat.c: a conversation with a text model, here or on a server */
int cmd_chat(nmzci_state *st, int argc, char **argv);
/* a chat answer as it arrives: printed without the spaces and newlines around it (leading ones skipped, trailing
 * ones held back until more text follows); text is what was printed, the answer the history keeps */
/* (round 6c) a prime's bytes, a zero byte in it too (nmz_gen_opts' prime_n; 0: up to its first zero byte) */
#define NMZCI_PRIME_LEN(g) ((g)->prime_n ? (g)->prime_n : (g)->prime ? strlen((g)->prime) : 0)
typedef struct nmzci_answer {
    char *text;
    size_t len, cap;
    char *held;
    size_t n_held, cap_held;
    int started, oom;
} nmzci_answer;
int nmzci_chat_piece(void *user, const char *p, size_t n); /* user: a nmzci_answer; non-zero: out of memory */
/* a chat session on the server (chat.open, chat.turn, chat.close): 0, or non-zero with the error printed.
 * The turn sends g's prime, length, temperature, top-k, seed, context and stops and streams the answer to a */
int nmzci_remote_chat_open(nmzci_state *st, char **sid); /* *sid malloc'd (the server's session, whole) */
int nmzci_remote_chat_turn(nmzci_state *st, const char *sid, const nmz_gen_opts *g, nmzci_answer *a, int64_t *reused);
void nmzci_remote_chat_close(nmzci_state *st, const char *sid);
int nmzci_show_gates(nmzci_state *st, int argc, char **argv);
int nmzci_show_attention(nmzci_state *st, int argc, char **argv);
int nmzci_show_params(nmzci_state *st);
int nmzci_net_has_attention(const nmz_net *net);
/* net layer index of the n-th (1-based) layer with attention, or -1 */
int nmzci_seq_attention_layer(const nmz_net *net, int n);
/* net layer index of the n-th (1-based) recurrent layer, or -1 */
int nmzci_seq_recurrent_layer(const nmz_net *net, int n);
void nmzci_print_rule(void);

#endif
