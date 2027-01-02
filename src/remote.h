/* remote.h — what remote.c shares with the commands of cmd_server.c: the
 * connection, requests and their answers (inside the program only). */
#ifndef NMZ_CLI_REMOTE_H
#define NMZ_CLI_REMOTE_H

#include "client.h"
#include "nmzp.h"

/* a request map being written: "op" first */
typedef struct req {
    nmzp_buf b;
    nmzp_mw w;
    char op[40];        /* its operation (NEUROMZ_TIMING) */
    int refused;           /* it carries a size of data the server cannot read (nmzci_req_size): it is not sent */
    const char *refused_what; /* ... the first such size, named as the caller named it (its text: the caller's, */
    long long refused_v;      /* living as long as the request), and its value: the refusal is said from them */
    int old_project;          /* it names a project longer than a server before no-fixed-limits takes (64) */
} req;

typedef struct reply {
    int status; /* 0 = the answer (v), 1 = the server's ERROR (e), -1 = no connection (e's message) */
    nmzp_val *v;
    nmzp_error e;
} reply;

/* a model's summary from a server's answer (models.create, models.grow), as `new` prints it locally */
void nmzci_remote_print_summary(const nmzp_val *v);
/* the connection (made when first needed; a password login asks for the password then) */
nmzp_client *nmzci_remote_client(nmzci_state *st);
/* "op" and, for operations in a project, "project" (the selected one) */
nmzp_mw *nmzci_remote_begin(nmzci_state *st, req *r, const char *op);
/* send r (consumed) and wait for the answer: 0, 1 (ERROR), -1 (no connection) */
int nmzci_remote_call(nmzci_state *st, req *r, reply *rp);
/* A size of data that r carries (PROTOCOL §4.5; what names it in the message, e.g. "--limit"): 1 = it may go (it fits
 * in 32 bits, or the server reads sizes whole: wide-sizes); 0 = it may not, and r is refused: the calls below answer
 * it as the error payload_too_large without sending it (the connection is made first when it is not yet, to know
 * the server). A size within 32 bits needs no connection. */
int nmzci_req_size(nmzci_state *st, req *r, const char *what, long long v);
/* The fixed limits of a server before capability no-fixed-limits (PROTOCOL.md before 1.3: NeuroMZ 2.2, and 2.3 before
 * its round 5c), which a newer server has none of: what an older one refuses, the client refuses before sending */
#define NMZCI_OLD_NAME_MAX 64     /* a name's characters (§1): a model's (with @ and its version's label), a dataset's, ... */
#define NMZCI_OLD_LABEL_MAX 24    /* a version's label (train's "as") */
#define NMZCI_OLD_TAGS 4          /* a job's tags */
#define NMZCI_OLD_TAG_MAX 24      /* ... and each tag's characters */
#define NMZCI_OLD_VALIDATIONS 64  /* a job's validation datasets */
#define NMZCI_OLD_IMPORT_FILES 16 /* the files of one models.import */
#define NMZCI_OLD_PAGE_MAX 1000   /* a list's page (§7.5) */
/* What a request carries, against such a limit (what: "--tag 'night'", value: its count or length, old: the limit,
 * limit: the limit in words, "a tag of at most 24 characters"): 0 = it may go (within it, the server has
 * no-fixed-limits, or there is no connection: the request says why); 1 = refused, and said as the server would
 * refuse it (bad_request), with the limit and the capability the server lacks (no-fixed-limits): nothing is sent. The
 * connection is made first when it is not yet, to know the server. Locally there is no limit. */
int nmzci_old_limit(nmzci_state *st, const char *what, long long value, long long old, const char *limit);
/* client.conf's page_size, or 1000 toward a server without no-fixed-limits (its page is 1..1000) when it is larger */
int64_t nmzci_page_size(nmzci_state *st);
/* the same for a name (what: "the model name", "--as"; NAME@LABEL counts whole): nmzp_name_valid's characters are
 * the caller's to check */
int nmzci_old_name(nmzci_state *st, const char *what, const char *name);
/* for the requests sent another way: 1 = r was refused (rp has the refusal as an ERROR, status 1; r's buffer is
 * freed); 0 = send it */
int nmzci_req_refused(nmzci_state *st, req *r, reply *rp);
/* the request with a stream of n bytes (§8.1): "size" added, the map closed (remote_data.c) */
int nmzci_upload(nmzci_state *st, req *r, const void *data, size_t n, reply *rp);
/* the same, the stream the n bytes of the open file `in` from where it is, read as they are sent */
int nmzci_upload_file(nmzci_state *st, req *r, FILE *in, long long n, reply *rp);
void nmzci_remote_json_val(const char *k, const nmzp_val *v); /* --json: a server's value as it is */
int nmzci_remote_download(nmzci_state *st, req *r, nmzp_buf *out, reply *rp);
/* the same, each piece to write(user, p, n) as it arrives (nothing held in memory) */
int nmzci_remote_download_to(nmzci_state *st, req *r, nmzp_write_fn write, void *user, reply *rp);
int nmzci_remote_predict_one(nmzci_state *st, const float *x, int64_t n_in, float *y, int64_t n_out); /* show sample */
void nmzci_reply_free(reply *rp);

/* every page of a listing (§7.5), each from the one before's "next": its items in order, and the answers they are in */
typedef struct nmzci_pages {
    reply *pages;
    size_t page_count;
    const nmzp_val **items;
    size_t count;
} nmzci_pages;
/* args (or NULL) adds the request's arguments to each page's (after "op", "project"); 0 = *out has them all, to free;
 * else *fail is the answer that failed (to give to nmzci_server_error and free), and *out is empty */
int nmzci_remote_list(nmzci_state *st, const char *op, void (*args)(nmzp_mw *w, void *user), void *user,
                      nmzci_pages *out, reply *fail);
void nmzci_pages_free(nmzci_pages *p);
/* The jobs of a model's plan, as `jobs wait MODEL` takes them (remote_ask.c): with batch_in "", the plan of the
 * model's oldest job that has not ended, else its newest plan; its batch into batch ("": those jobs are in no plan,
 * and the model's jobs that have not ended are taken). *out: an array of the jobs, by stage (else the oldest first),
 * to free with nmzp_val_free. 0 = ok; 1 = *fail is why not */
int nmzci_plan_find(nmzci_state *st, const char *model, const char *batch_in, char **batch, nmzp_val **out, /* *batch:
                    * malloc'd, whole, NULL or "" = none; the caller frees it */
                    reply *fail);
/* (round 6a) a job that has not ended and works on the model (an older server's delete, checked before it asks):
 * its id into *job (malloc'd; NULL: none). 0 = ok; 1 = *fail is why not */
int nmzci_model_busy(nmzci_state *st, const char *model, char **job, reply *fail);
/* the same for a dataset: a job whose data or validation data names it ("dataset", "datasets", "validation",
 * "validations" of the jobs list, round 4a's too) */
int nmzci_dataset_busy(nmzci_state *st, const char *dataset, char **job, reply *fail);
/* cmd_plan.c (round 6a): status MODEL --export FILE: the stages' every epoch as CSV or JSON. mine: the model's jobs,
 * newest first (the stages when it has no plan) */
int nmzci_status_export(nmzci_state *st, const char *model, const nmzp_val *const *mine, long long n_mine,
                        const char *path, const char *format);
/* waiting jobs in the order they start, as `jobs queue` shows them: by their "order" */
void nmzci_queue_sort(const nmzp_val **jobs, size_t n);
/* the error, with the server, user and project it came from; returns 1 */
int nmzci_server_error(nmzci_state *st, const reply *rp);
/* the project requests act in, as a name for messages */
const char *nmzci_remote_project(const nmzci_state *st);
/* show's first lines for the current model on the server: its name there, the server and project, its version,
 * and the saved versions of it (NAME@LABEL, with the server's model-versions) */
void nmzci_remote_show_heading(nmzci_state *st);
/* project use: remembered for this profile in client.state; 0 = ok */
int nmzci_remote_remember_project(nmzci_state *st, const char *project);

/* jobs wait ID... (0: every job succeeded) and jobs output ID [FILE] (remote.c) */
int nmzci_remote_jobs_wait(nmzci_state *st, int n, char **ids, int count);
int nmzci_remote_jobs_follow(nmzci_state *st, const char *id); /* jobs show ID --follow */
int nmzci_remote_show_storage(nmzci_state *st, int argc, char **argv); /* show storage */
/* (round 6e) system list|show|set|unset: the server's system settings (cmd_system.c) */
int nmzci_remote_system(nmzci_state *st, int argc, char **argv);
int nmzci_remote_jobs_output(nmzci_state *st, const char *id, const char *path);
/* datasets upload FILE: the dataset's name into out */
int nmzci_remote_put_data(nmzci_state *st, const char *file, const char *format, int images, const char **out); /* *out:
                                                                                   * the dataset's name, kept in the context */

/* (round 6d) a job the command made, followed as train follows its job (--detach: returned once it started): 0 with
 * *result its end's result (to free with nmzp_val_free; NULL: none), 1 (said), 130 stopped (the job goes on) */
int nmzci_remote_job_run(nmzci_state *st, const char *jid, const char *what, nmzp_val **result);
/* cmd_delete.c (round 6d): collections delete NAME... on a server (as datasets delete) */
int nmzci_collections_delete(nmzci_state *st, int n, char **names, int dry, int yes);
/* cmd_delete.c: the question before a delete (0 = delete; 1 = not, said): n things; what: "collections delete" */
int nmzci_delete_ask(size_t n, const char *what, int yes);

/* cmd_server.c: users, projects, settings, tokens, jobs, datasets and models, the server.
 * *handled = 0 when argv is not one of them. */
int cmd_server_run(nmzci_state *st, int argc, char **argv, int *handled);
/* the server has cap (connected to for it): 1; else 0, said ("SERVER cannot do WHAT (no capability CAP ...)") */
int nmzci_remote_has_cap(nmzci_state *st, const char *cap, const char *what);
/* cmd_delete.c: models delete, datasets delete (models 0), datasets truncate (truncate 1) */
int nmzci_remote_delete(nmzci_state *st, int argc, char **argv, int models);
/* the same words in local mode: an explanation that they need a server */
int cmd_server_local(nmzci_state *st, int argc, char **argv, int *handled);

#endif
