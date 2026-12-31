/* cmd_plan.c — a plan's stage metrics as a file (since 2.0.0's round 6a): `status MODEL --export FILE.csv|FILE.json|-`.
 *
 * The stages are the jobs of the model's plan (as `jobs wait MODEL` finds it: the one that has not ended, else its
 * newest), or without a plan the model's training jobs; each one's every epoch is its history (jobs.status with
 * history, capability job-metrics). One row an epoch: the stage, its job, version and dataset, the epoch's loss,
 * accuracy, validation loss and accuracy, learning rate and time, and with several validation files (a server with
 * val-per-file) each file's loss and accuracy. CSV has a header line; JSON is {"model", "batch", "stages": [{...,
 * "epochs": [...]}]}. */
#include <inttypes.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "ctx.h"
#include "remote.h"
#include "remote_internal.h"

typedef struct stage_rows {
    const nmzp_val *job; /* (the plan's array holds it) */
    reply st;            /* its jobs.status with history */
    int have;
} stage_rows;

static const char *s_or(const nmzp_val *v, const char *k, const char *d) {
    const char *s = nmzp_get_str(v, k);
    return s ? s : d;
}

static void csv_str(FILE *f, const char *s) {
    if (!strpbrk(s, ",\"\n\r")) {
        fputs(s, f);
        return;
    }
    fputc('"', f);
    for (; *s; s++) {
        if (*s == '"') fputc('"', f);
        fputc(*s, f);
    }
    fputc('"', f);
}

static void csv_num(FILE *f, const nmzp_val *v, const char *k) {
    double x;
    fputc(',', f);
    if (nmzp_get_num(v, k, &x) && isfinite(x)) fprintf(f, "%.9g", x);
}

static void csv_item(FILE *f, const nmzp_val *a, size_t i) {
    double x;
    fputc(',', f);
    if (a && a->type == NMZP_ARRAY && i < a->n && nmzp_num(a->items[i], &x) && isfinite(x)) fprintf(f, "%.9g", x);
}

/* JSON: a string with its escapes */
static void json_str(FILE *f, const char *s) {
    fputc('"', f);
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') fprintf(f, "\\%c", c);
        else if (c == '\n') fputs("\\n", f);
        else if (c < 0x20) fprintf(f, "\\u%04x", c);
        else fputc(c, f);
    }
    fputc('"', f);
}

static void json_num(FILE *f, double x) {
    if (isfinite(x)) fprintf(f, "%.9g", x);
    else fputs("null", f);
}

static void json_field(FILE *f, const nmzp_val *v, const char *k, int *first) {
    double x;
    const nmzp_val *a = nmzp_get(v, k);
    size_t i;
    if (!a) return;
    fprintf(f, "%s\"%s\": ", *first ? "" : ", ", k);
    *first = 0;
    if (a->type == NMZP_ARRAY) {
        fputc('[', f);
        for (i = 0; i < a->n; i++) {
            fputs(i ? ", " : "", f);
            json_num(f, nmzp_num(a->items[i], &x) ? x : NAN);
        }
        fputc(']', f);
    } else if (a->type == NMZP_BOOL) {
        int b = 0;
        nmzp_get_bool(v, k, &b);
        fputs(b ? "true" : "false", f);
    } else
        json_num(f, nmzp_get_num(v, k, &x) ? x : NAN);
}

/* the most validation files a stage's epochs have (their columns) */
static size_t parts_of(const stage_rows *s, int n) {
    size_t most = 0, e;
    int k;
    for (k = 0; k < n; k++) {
        const nmzp_val *h = s[k].have ? nmzp_get(s[k].st.v, "history") : NULL;
        for (e = 0; h && h->type == NMZP_ARRAY && e < h->n; e++) {
            const nmzp_val *vl = nmzp_get(h->items[e], "val_losses");
            if (vl && vl->type == NMZP_ARRAY && vl->n > most) most = vl->n;
        }
    }
    return most;
}

static long long write_csv(FILE *f, const stage_rows *s, int n) {
    size_t parts = parts_of(s, n), p, e;
    long long rows = 0;
    int k;
    fputs("stage,job,version,dataset,epoch,loss,accuracy,val_loss,val_accuracy,learning_rate,elapsed_s,improved", f);
    for (p = 0; p < parts; p++) fprintf(f, ",val_loss_%zu,val_accuracy_%zu", p + 1, p + 1);
    fputc('\n', f);
    for (k = 0; k < n; k++) {
        const nmzp_val *j = s[k].job, *h = s[k].have ? nmzp_get(s[k].st.v, "history") : NULL, *sg = nmzp_get(j, "stage");
        char stage[48];
        long long sk = 0;
        if (nmzp_get_int(sg, "k", &sk)) snprintf(stage, sizeof stage, "%lld", sk);
        else snprintf(stage, sizeof stage, "%d", k + 1);
        for (e = 0; h && h->type == NMZP_ARRAY && e < h->n; e++) {
            const nmzp_val *x = h->items[e], *vl = nmzp_get(x, "val_losses"), *va = nmzp_get(x, "val_accuracies");
            long long ep = 0;
            int imp = 0;
            csv_str(f, stage);
            fputc(',', f);
            csv_str(f, s_or(j, "id", ""));
            fputc(',', f);
            csv_str(f, s_or(j, "version_saved", ""));
            fputc(',', f);
            csv_str(f, s_or(j, "dataset", ""));
            nmzp_get_int(x, "epoch", &ep);
            fprintf(f, ",%lld", ep);
            csv_num(f, x, "loss");
            csv_num(f, x, "accuracy");
            csv_num(f, x, "val_loss");
            csv_num(f, x, "val_accuracy");
            csv_num(f, x, "learning_rate");
            csv_num(f, x, "elapsed_s");
            nmzp_get_bool(x, "improved", &imp);
            fprintf(f, ",%d", imp);
            for (p = 0; p < parts; p++) {
                csv_item(f, vl, p);
                csv_item(f, va, p);
            }
            fputc('\n', f);
            rows++;
        }
    }
    return rows;
}

static long long write_json(FILE *f, const char *model, const char *batch, const stage_rows *s, int n) {
    long long rows = 0;
    size_t e, i;
    int k;
    fputs("{\"model\": ", f);
    json_str(f, model);
    fputs(", \"batch\": ", f);
    if (batch && batch[0]) json_str(f, batch);
    else fputs("null", f);
    fputs(", \"stages\": [", f);
    for (k = 0; k < n; k++) {
        const nmzp_val *j = s[k].job, *h = s[k].have ? nmzp_get(s[k].st.v, "history") : NULL, *sg = nmzp_get(j, "stage");
        const nmzp_val *vals = nmzp_get(j, "validations");
        long long sk = k + 1;
        nmzp_get_int(sg, "k", &sk);
        fprintf(f, "%s\n  {\"stage\": %lld, \"job\": ", k ? "," : "", sk);
        json_str(f, s_or(j, "id", ""));
        fputs(", \"version\": ", f);
        if (nmzp_get_str(j, "version_saved")) json_str(f, nmzp_get_str(j, "version_saved"));
        else fputs("null", f);
        fputs(", \"dataset\": ", f);
        json_str(f, s_or(j, "dataset", ""));
        fputs(", \"state\": ", f);
        json_str(f, s_or(j, "state", ""));
        if (vals && vals->type == NMZP_ARRAY) { /* the validation files, in the order of val_losses */
            fputs(", \"validations\": [", f);
            for (i = 0; i < vals->n; i++) {
                const char *v = nmzp_str(vals->items[i]) ? nmzp_str(vals->items[i]) : s_or(vals->items[i], "dataset", "");
                fputs(i ? ", " : "", f);
                json_str(f, v);
            }
            fputc(']', f);
        }
        fputs(", \"epochs\": [", f);
        for (e = 0; h && h->type == NMZP_ARRAY && e < h->n; e++) {
            const nmzp_val *x = h->items[e];
            static const char *const keys[] = {"epoch",        "loss",       "accuracy",   "val_loss", "val_accuracy",
                                               "learning_rate", "elapsed_s", "improved",   "val_losses",
                                               "val_accuracies"};
            int first = 1;
            fputs(e ? ",\n    {" : "\n    {", f);
            for (i = 0; i < sizeof keys / sizeof keys[0]; i++) json_field(f, x, keys[i], &first);
            fputc('}', f);
            rows++;
        }
        fputs("]}", f);
    }
    fputs("\n]}\n", f);
    return rows;
}

int nmzci_status_export(nmzci_state *st, const char *model, const nmzp_val *const *mine, long long n_mine,
                        const char *path, const char *format) {
    nmzp_val *plan = NULL;
    char *batch = NULL;
    reply fail;
    stage_rows *s = NULL;
    int n = 0, k, json, rc = 1;
    long long rows;
    FILE *f;
    const char *dot = strrchr(path, '.');
    if (format && strcmp(format, "csv") && strcmp(format, "json"))
        return nmzci_fail("--format is csv or json, not '%s'", format);
    json = format ? !strcmp(format, "json") : dot && !strcmp(dot, ".json");
    if (!strcmp(path, "-") && nmzci_json_enabled())
        return nmzci_fail("--export - writes to the standard output, which --json's answer uses: give a file%s", "");
    if (nmzci_need_cap(st, "job-metrics", "status --export")) return 1;
    if (nmzci_plan_find(st, model, "", &batch, &plan, &fail)) {
        free(batch);
        rc = nmzci_server_error(st, &fail);
        nmzci_reply_free(&fail);
        return rc;
    }
    if (!(s = calloc((plan && plan->n ? plan->n : 0) + (size_t)n_mine + 1, sizeof *s))) {
        nmzp_val_free(plan);
        free(batch);
        return nmzci_fail("out of memory%s", "");
    }
    if (batch && batch[0] && plan)
        for (k = 0; k < (int)plan->n; k++) s[n++].job = plan->items[k];
    else { /* no plan: the model's training jobs, oldest first */
        long long i;
        for (i = n_mine - 1; i >= 0; i--)
            if (!strcmp(s_or(mine[i], "type", "train"), "train")) s[n++].job = mine[i];
    }
    for (k = 0; k < n; k++) {
        req r;
        begin(&r, "jobs.status");
        nmzp_mw_kstr(&r.w, "id", s_or(s[k].job, "id", ""));
        nmzp_mw_kbool(&r.w, "history", 1);
        if (nmzci_remote_call(st, &r, &s[k].st)) {
            rc = nmzci_server_error(st, &s[k].st);
            goto out;
        }
        s[k].have = 1;
    }
    if (!(f = !strcmp(path, "-") ? nmzci_out_file() : nmzci_fopen(path, "wb"))) {
        nmzci_fail("cannot write %s", path);
        goto out;
    }
    rows = json ? write_json(f, model, batch, s, n) : write_csv(f, s, n);
    if (!strcmp(path, "-")) nmzci_out_file_end(f);
    else if (fclose(f) != 0) {
        nmzci_fail("cannot write %s (the disk may be full)", path);
        goto out;
    } else
        nmzci_printf("%s: %d stage%s, %lld epoch row%s%s%s -> %s\n", model, n, n == 1 ? "" : "s", rows,
                      rows == 1 ? "" : "s", batch && batch[0] ? ", batch " : "", batch && batch[0] ? batch : "", path);
    nmzci_json_str("export", path);
    nmzci_json_str("format", json ? "json" : "csv");
    nmzci_json_int("stages", n);
    nmzci_json_int("rows", rows);
    if (batch && batch[0]) nmzci_json_str("batch", batch);
    rc = 0;
out:
    for (k = 0; k < n; k++) nmzci_reply_free(&s[k].st);
    free(s);
    nmzp_val_free(plan);
    free(batch);
    return rc;
}
