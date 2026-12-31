/* remote_internal.h — private to the remote mode's sources (remote.c,
 * remote_config.c, remote_data.c, remote_run.c): the
 * functions another of them calls. */
#ifndef NMZ_CLI_REMOTE_INTERNAL_H
#define NMZ_CLI_REMOTE_INTERNAL_H

#include "client.h"
#include "nmzp.h"
#include "nmzp_json.h"
#include "remote.h"


/* the remote commands' requests: begin(&r, "op") starts one on the nmzci_state st in scope */
#define begin(r, op) nmzci_remote_begin(st, (r), (op))

/* a job followed to its end (train, predict and importance jobs) */
typedef struct follow {
    int ce, has_val, ended, every, max_epochs, quiet, ran, held; /* held: it waited for room in the queue */
    int warned; /* the collapse warnings printed (bits 1, 2, 4) */
    double t0;
    double secs; /* the end: the job's own time, the server's (-1: not given, then since t0) */
    /* the end: the final job object's parts */
    char state[16], err_name[40]; /* (a job's state and an error's name: words of the protocol's, §10 and §11) */
    char *out;     /* its output model, whole (malloc'd, NULL = none: it was out[80]) */
    char *err_msg; /* the error's message, whole (NULL: none) */
    long long epochs, best;
    double loss, acc, vloss, vacc, peak, target, setup;
    double psnr, vpsnr; /* an image output's (NaN: not one) */
    nmzci_prog line; /* the progress line */
    int converged, early, has_early, detached;
    int in_training; /* the result's measured_in_training (2.3.0; an older server: never) */
    long long norm_fit_rows;  /* the rows the input normalization was fitted on in this job */
    long long n_train, n_val; /* the samples that trained and validated (0: an older server), and whether the */
    int val_random;           /* validation rows were taken at random (items, CSV rows) */
    char type[16];         /* its type: a word of the protocol's ("train", "predict", "importance") */
    char *model, *dataset; /* whole (malloc'd; NULL = not told: they were model[80] and dataset[80]) */
    nmzp_buf result; /* the end's "result", encoded (predict and importance jobs) */
    nmzci_out_metrics kept; /* the kept epoch's val_auc and val_output_accuracy (every output) */
    double *ev_auc, *ev_acc; /* the epoch event's (malloc'd: ev_cap outputs) */
    size_t ev_cap;
    double *ev_vl, *ev_va;          /* (round 6a) the epoch event's val_losses, val_accuracies (ev_vcap files) */
    size_t ev_vcap;
    nmzci_out_metrics vparts;       /* and the kept epoch's */
    const char *const *val_names;   /* the validation files, as named (the caller's; NULL: "file K") */
    int n_val_names;
    long long batch, accumulate; /* the result's mini-batch and mini-batches an update */
    const char *sample;          /* train --sample: its prime (its texts come as "sample" events) */
    const char *job;             /* its id (NMZC_EVENT_JOB) */
} follow;

/* a followed job's error message ("": none), and what the follow holds freed */
const char *nmzci_follow_err(const follow *s);
void nmzci_follow_free(follow *s);

/* functions of remote.c shared between its files */
char *nmzci_state_path(void); /* client.state beside client.conf: malloc'd, NULL = out of memory */
int nmzci_password_for(nmzci_state *st);
/* msg with the datasets this run uploaded named by their files: whole, the context's until the next call (or msg) */
const char *nmzci_with_files(const char *msg);
int nmzci_need_model(nmzci_state *st);
void nmzci_random_name(char *out, size_t n, const char *prefix);
char *nmzci_name_from_file(nmzci_state *st, const char *file);
int64_t nmzci_file_read(void *user, void *buf, size_t max); /* nmzp_read_fn of a FILE * */
int nmzci_remote_file_sha256(const char *file, char hex[65]); /* through client.hashes; 0 = ok */
/* remote_data's kind: DATA_SEQUENCE, a sequence model's file (a text file goes as text); DATA_IMAGES, a model
 * that reads images (a CSV names them: those the server lacks go first) */
enum { DATA_SEQUENCE = 1, DATA_IMAGES = 2 };
/* *out: the dataset's name on the server, whole (the context's: good until nmzc_destroy; it was a buffer of the
 * caller's, char out[n], before 2.0.0's round 5c) */
int nmzci_remote_data(nmzci_state *st, const char *spec, int want_test, int kind, const char **out);
/* name kept in the context until nmzc_destroy, each text once: NULL = out of memory */
const char *nmzci_keep_name(const char *name);
int nmzci_model_info(nmzci_state *st, reply *rp);
int nmzci_is_sequence(const reply *info);
int nmzci_data_kind(const reply *info);    /* remote_data's kind for models.describe's model */
int nmzci_image_output(const reply *info); /* models.describe's "image_output": an image-output model (C:out) */
int nmzci_is_diffusion(const reply *info); /* models.describe's "diffusion": a diffusion model (its image_output: what it writes) */
int nmzci_cross_entropy(const reply *info);
int nmzci_fetch(nmzci_state *st);
int nmzci_fetch_values(nmzci_state *st, const int *layers, int n_layers, int max_columns);
void nmzci_device_arg(nmzci_state *st, nmzp_mw *w);
int nmzci_fetch_caps(nmzci_state *st);
int nmzci_need_cap(nmzci_state *st, const char *cap, const char *what);
void nmzci_put_selection(nmzci_state *st, req *r, const nmzci_data_opts *d); /* (its sizes checked: nmzci_req_size) */
int nmzci_selection_caps(nmzci_state *st, const nmzci_data_opts *d);
void nmzci_keep_alive_arg(nmzci_state *st, nmzp_mw *w);
int nmzci_predict_job(nmzci_state *st, const char *ds, const nmzci_data_opts *d, int with_targets, int64_t limit, const char *path, follow *s);
int nmzci_r_test(nmzci_state *st, int argc, char **argv);
int nmzci_r_predict(nmzci_state *st, int argc, char **argv);
int nmzci_r_generate(nmzci_state *st, int argc, char **argv);

#endif
