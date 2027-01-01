/* cmd_train.c — `train` and `test`, and their progress lines. */
#include "client.h"
#include "ctx.h"
#include "remote.h"

#include <limits.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "neuromz_layer.h" /* layer shapes for `show` */
#include "commands.h"

/* ----------------------------------------------------------------- train */

void nmzci_print_acc(double acc) {
    if (isnan(acc))
        nmzci_printf("accuracy n/a");
    else
        nmzci_printf("accuracy %5.1f%%", 100.0 * acc);
}
#define print_acc nmzci_print_acc

/* one epoch line (--verbose: local training, and remote training from the server's events) */
void nmzci_print_epoch(const nmz_epoch_info *info, int ce, int has_val, double t0) {
    nmzci_printf("  epoch %6d   loss %-10.5g", info->epoch, info->loss);
    if (ce) nmzci_printf(" (ppl %6.2f)", exp(info->loss));
    if (has_val) {
        nmzci_printf("  val %-9.5g", info->val_loss);
        if (ce) nmzci_printf(" (ppl %6.2f)", exp(info->val_loss));
        nmzci_printf(info->improved ? " *" : "  ");
    }
    nmzci_printf("  %s ", has_val ? "val" : "train");
    if (!isnan(info->psnr)) nmzci_printf("PSNR %5.2f dB", has_val ? info->val_psnr : info->psnr); /* an image output's */
    else nmzci_print_acc(has_val ? info->val_accuracy : info->accuracy);
    if (info->clipped_batches) nmzci_printf("  clipped %" PRId64, (int64_t)info->clipped_batches);
    nmzci_printf("   lr %-8.3g %8s\n", (double)info->learning_rate, CLI_DUR(nmzci_now() - t0));
    if (has_val && info->val_part_loss && info->n_val_parts > 1) { /* (round 6a) each validation file's */
        int k;
        nmzci_printf("           val per file:");
        for (k = 0; k < info->n_val_parts; k++) nmzci_printf("  %d) %.5g", k + 1, info->val_part_loss[k]);
        nmzci_printf("\n");
    }
    nmzci_flush(NMZC_OUT);
}

/* ------------------------------------------------- the progress line
 *
 * When the caller wants progress (nmzc_options.progress: a terminal) and the output is text: where the run is
 * (epoch, loss, val, time; within an epoch how far it is) as progress events, the caller's to show (a terminal
 * draws one line in place, erased at the end for the summary). Otherwise nothing until the summary. --verbose:
 * a line per epoch as well (every --every epochs; every epoch with validation), in the output. */

void nmzci_prog_init(nmzci_prog *p, int max_epochs, int every, int has_val, int ce, int quiet) {
    memset(p, 0, sizeof *p);
    p->max_epochs = max_epochs;
    p->every = every > 0 ? every : 1;
    p->has_val = has_val;
    p->ce = ce;
    p->quiet = quiet;
    p->tty = CX->progress && !nmzci_json_enabled();
    p->t0 = nmzci_now();
    p->loss = p->val = NAN;
    p->after = -1;
}

static void prog_event(nmzci_prog *p, int what, int now_, const char *text, int timed) {
    nmzc_progress e;
    memset(&e, 0, sizeof e);
    e.what = what;
    e.now = now_;
    e.epoch = p->epoch;
    e.max_epochs = p->max_epochs;
    e.fraction = p->frac;
    e.phase = p->phase;
    e.lead = p->lead;
    e.text = text;
    e.timed = timed;
    e.loss = p->loss;
    e.val = p->val;
    e.elapsed = nmzci_now() - p->t0;
    e.left = nmzci_prog_left(p);
    e.after = p->after;
    nmzci_flush(NMZC_OUT); /* what was written before it, first */
    nmzci_progress(&e);
}

static void prog_clear(nmzci_prog *p) {
    if (p->tty && p->drawn > 0) prog_event(p, NMZC_PROGRESS_CLEAR, 1, NULL, 0); /* before a message after it */
    p->drawn = 0;
}

/* the time left at the pace so far: once a little of the run is done (none before: a guess) */
double nmzci_prog_left(const nmzci_prog *p) {
    double el = nmzci_now() - p->t0;
    return p->frac >= 0.02 && p->frac < 1 && el >= 0.5 ? el * (1 - p->frac) / p->frac : -1;
}

/* the line: how much of the run is done (it never goes back), the epoch, what it is at (its phase, with its own
 * percentage), the losses, the time and the time left; at most 10 a second, but every change of phase at once */
static void prog_draw(nmzci_prog *p, int now_) {
    double now = nmzci_now();
    if (p->quiet || !p->tty) return;
    if (!now_ && now - p->last_draw < 0.1) return;
    p->last_draw = now;
    prog_event(p, NMZC_PROGRESS_LINE, now_, NULL, 0);
    p->drawn = 1;
}

void nmzci_prog_text(nmzci_prog *p, const char *text, int timed) {
    if (p->quiet || !p->tty) return;
    prog_event(p, NMZC_PROGRESS_TEXT, 1, text, timed);
    p->drawn = 1;
}

/* where the run is: EPOCH (the one running, 1-based) and the part F of it done; neither goes back (a status or an
 * event late, or a replayed one, never moves the line backwards) */
static void prog_at(nmzci_prog *p, int64_t epoch, double f) {
    double frac;
    if (p->max_epochs > 0 && epoch > p->max_epochs) epoch = p->max_epochs;
    if (epoch > p->epoch) p->epoch = epoch;
    if (p->max_epochs > 0) {
        frac = ((double)(epoch - 1) + (f < 0 ? 0 : f > 1 ? 1 : f)) / p->max_epochs;
        if (frac > p->frac) p->frac = frac;
    }
}

void nmzci_prog_batch(nmzci_prog *p, int64_t epoch, int64_t batch, int64_t n_batches) {
    if (epoch < p->epoch) return; /* (an epoch done already) */
    prog_at(p, epoch, n_batches > 0 ? (double)batch / (double)n_batches : 0);
    if (n_batches > 0) snprintf(p->phase, sizeof p->phase, "training %d%%", (int)(100 * batch / n_batches));
    else snprintf(p->phase, sizeof p->phase, "training");
    prog_draw(p, 0);
}

void nmzci_prog_phase(nmzci_prog *p, int64_t epoch, const char *what, int64_t done, int64_t total) {
    char was[sizeof p->phase];
    if (epoch < p->epoch) return;
    snprintf(was, sizeof was, "%s", p->phase);
    prog_at(p, epoch, 1); /* the epoch's mini-batches are done */
    if (total > 0) /* (100 x done in 64 bits while it fits, else as a double) */
        snprintf(p->phase, sizeof p->phase, "%s %d%%", what,
                 (int)(done <= INT64_MAX / 100 ? 100 * done / total : (int64_t)(100.0 * (double)done / (double)total)));
    else snprintf(p->phase, sizeof p->phase, "%s", what);
    prog_draw(p, strncmp(was, p->phase, strlen(what)) != 0); /* a new phase: drawn at once */
}

void nmzci_prog_part(nmzci_prog *p, const char *what, double f) {
    const int first = !p->drawn;
    if (f > p->frac) p->frac = f > 1 ? 1 : f;
    snprintf(p->phase, sizeof p->phase, "%s", what);
    prog_draw(p, first);
}

void nmzci_prog_epoch(nmzci_prog *p, const nmz_epoch_info *info) {
    if (info->epoch < p->epoch) return; /* (replayed) */
    prog_at(p, info->epoch, 1);
    p->loss = info->loss;
    p->val = p->has_val ? info->val_loss : NAN;
    if (p->quiet) return;
    if (nmzci_verbose() && (info->epoch == 1 || info->epoch % (p->every > 0 ? p->every : 1) == 0 ||
                          info->epoch == p->max_epochs || p->has_val)) {
        prog_clear(p);
        nmzci_print_epoch(info, p->ce, p->has_val, p->t0);
    }
    p->phase[0] = '\0';
    prog_draw(p, 1);
}

void nmzci_prog_end(nmzci_prog *p) { prog_clear(p); }

/* the summary in one line: how it ended, the losses, the accuracy, the time; --verbose: today's lines */
/* --accumulate: the samples of an update, the batch it acts as */
static void print_update(const nmzci_train_end *e) {
    if (e->accumulate > 1 && e->batch > 0)
        nmzci_printf(", batch %" PRId64 " x %d = %" PRId64 " an update", e->batch, e->accumulate, e->batch * e->accumulate);
}

void nmzci_print_train_summary(const nmzci_train_end *e) {
    if (e->accumulate > 1 && e->batch > 0) { /* --json: the effective batch */
        nmzci_json_int("batch", e->batch);
        nmzci_json_int("accumulate", e->accumulate);
    }
    if (nmzci_verbose()) {
        nmzci_print_train_head(e->cancelled, e->converged, e->early, e->epochs, e->best, e->loss, e->target);
        if (!isnan(e->psnr)) nmzci_printf("PSNR %.2f dB", e->psnr);
        else print_acc(e->acc);
        nmzci_printf(" on the training set%s", e->in_training                        ? ", measured as it trained"
                                         : e->best > 0 && e->best < e->epochs ? " (as at that epoch)"
                                                                              : "");
        print_update(e);
        nmzci_printf(", %s%s\n", CLI_DUR(e->secs), NMZCI_S(e->where));
        if (!isnan(e->vloss)) {
            nmzci_printf("  validation%s: loss %.6g", NMZCI_S(e->val_what), e->vloss);
            if (e->ce) nmzci_printf(", perplexity %.3f", exp(e->vloss));
            if (!isnan(e->vacc)) nmzci_printf(", accuracy %.1f%%", 100.0 * e->vacc);
            if (!isnan(e->vpsnr)) nmzci_printf(", PSNR %.2f dB", e->vpsnr);
            nmzci_printf("\n");
        }
    } else {
        char kept[48] = ""; /* a validation set: the epoch whose weights the model has (the best validation loss's) */
        if (e->best > 0) snprintf(kept, sizeof kept, " (kept epoch %" PRId64 ")", e->best);
        if (e->cancelled) nmzci_printf("Cancelled after %" PRId64 " epoch%s%s: ", e->epochs, CLI_S(e->epochs), kept);
        else if (e->converged) nmzci_printf("Converged after %" PRId64 " epoch%s%s: ", e->epochs, CLI_S(e->epochs), kept);
        else if (e->early) nmzci_printf("Early stop after %" PRId64 " epochs%s: ", e->epochs, kept);
        else nmzci_printf("Trained %" PRId64 " epoch%s%s: ", e->epochs, CLI_S(e->epochs), kept);
        nmzci_printf("loss %.6g", e->loss);
        if (e->in_training) nmzci_printf(" (during training)"); /* (2.3.0) a run of one epoch: no pass after it */
        if (e->converged && e->target > 0) nmzci_printf(" <= %g", e->target);
        else if (!e->cancelled && !e->early && e->target > 0 && !kept[0]) nmzci_printf(" (target %g not reached)", e->target);
        if (!isnan(e->vloss)) nmzci_printf(", val %.6g", e->vloss);
        if (!isnan(e->psnr)) nmzci_printf(", PSNR %.2f dB", e->psnr);
        if (!isnan(e->vloss) && !isnan(e->vpsnr)) nmzci_printf(", val PSNR %.2f dB", e->vpsnr);
        if (!isnan(e->vloss) && !isnan(e->vacc)) nmzci_printf(", val accuracy %.1f%%", 100.0 * e->vacc);
        else if (!isnan(e->acc)) nmzci_printf(", accuracy %.1f%%", 100.0 * e->acc);
        print_update(e);
        nmzci_printf(", %s\n", CLI_DUR(e->secs));
    }
    if (nmzci_explain() && !e->converged && !e->cancelled && e->target > 0)
        nmzci_printf("  Not at the target loss: more epochs (--epochs), another learning rate (--lr), more hidden units, or "
               "a looser --target-loss.\n");
}

typedef struct progress {
    nmzci_prog line;
    nmzci_state *st;          /* the checkpoints: the session's net */
    char *ckpt;             /* their file (whole, malloc'd; NULL = none) */
    int64_t ckpt_epochs;    /* every N epochs (0 = none) */
    double ckpt_minutes;    /* and every N minutes, within an epoch too (0 = none) */
    double ckpt_t;          /* the last one (or the start) */
    int ckpt_said;          /* the first one was said */
    nmzci_out_metrics kept; /* the kept epoch's AUC and accuracy per output (validation) */
    nmzci_out_metrics vparts; /* (round 6a) and each validation file's loss and accuracy */
    int64_t n_batches;  /* an epoch's (the batch callback's) */
    nmz_net *net;          /* the health checks (NULL: none) */
    const nmz_dataset *ds; /* their rows: the first ones of the training data */
    int64_t rows;
    int every, warned;
    const char *sample; /* --sample TEXT: its continuation after each epoch (NULL: none) */
    int64_t sample_length;
} progress;

/* --sample: the model's continuation of the text now, after an epoch (the same draw each time: seed 1) */
static void print_sample(progress *p, int epoch) {
    nmz_gen_opts g = nmz_net_gen_opts(p->st->net);
    char *text = NULL;
    size_t n = 0;
    g.prime = p->sample;
    g.length = p->sample_length;
    g.seed = 1;
    if (nmz_net_generate_n(p->st->net, &g, &text, NULL, &n) != NMZ_OK) {
        nmzci_eprintf("warning: --sample after epoch %d: %s\n", epoch, nmz_last_error());
        return;
    }
    if (!nmzci_json_enabled()) { /* the text's bytes, a zero byte too (round 6c: %s cut it there) */
        nmzci_printf("  sample after epoch %d: %s", epoch, p->sample);
        nmzci_fwrite_out(text ? text : "", 1, text ? n : 0);
        nmzci_printf("\n");
    }
    free(text);
    nmzci_flush(NMZC_OUT);
}

/* one collapse warning on stderr (local training, and a server job's): bit 1 dead units (a of b, from
 * layer), 2 a constant output, 4 a pre-activation of v (layer); layer is 1-based */
void nmzci_warn_collapse(int bit, int64_t a, int64_t b, int layer, double v, int epoch) {
    if (bit == 1)
        nmzci_eprintf("warning: %" PRId64 " of %" PRId64 " relu units output 0 for every sample (dead; from layer %d, epoch %d): a lower "
                        "--lr, or leaky_relu, keeps them alive\n",
                a, b, layer, epoch);
    else if (bit == 2)
        nmzci_eprintf("warning: the output is the same for every sample (epoch %d): the net has collapsed to a "
                        "constant; a lower --lr helps, or inputs on a smaller scale\n",
                epoch);
    else if (bit == 4)
        nmzci_eprintf("warning: a pre-activation reaches %.3g (layer %d, epoch %d): the inputs or the weights are very "
                        "large; normalize the inputs or lower --lr\n",
                v, layer, epoch);
}

/* dead units, a constant output, huge pre-activations: one line each, once per run */
static void health_check(progress *p, int epoch) {
    nmz_health h;
    if (!p->net || !p->ds || p->warned == 7 || (epoch != 1 && epoch % p->every)) return;
    if (nmz_net_health(p->net, p->ds, p->rows, &h) != NMZ_OK) return;
    if (!(p->warned & 1) && h.dead_units >= 2 && h.dead_units * 2 >= h.relu_units) {
        nmzci_prog_end(&p->line);
        nmzci_warn_collapse(1, h.dead_units, h.relu_units, h.dead_layer + 1, 0, epoch);
        p->warned |= 1;
    }
    if (!(p->warned & 2) && epoch >= 2 && h.outputs > 0 && h.const_outputs == h.outputs) {
        nmzci_prog_end(&p->line);
        nmzci_warn_collapse(2, 0, 0, 0, 0, epoch);
        p->warned |= 2;
    }
    if (!(p->warned & 4) && h.max_preact > 1e3) {
        nmzci_prog_end(&p->line);
        nmzci_warn_collapse(4, 0, 0, h.preact_layer + 1, h.max_preact, epoch);
        p->warned |= 4;
    }
}

/* A stop asked while the model trains here (the caller's Ctrl-C, nmzc_request_stop): the run stops after the
 * batch running (the callbacks ask the library to stop) with the model as it is: saved to -o FILE (one command)
 * or kept in the session (NMZC_STOP_TRAIN) */

/* the net as it is now to the checkpoint file (written beside it, then put in its place: a crash while it is written
 * leaves the one before); said once */
static void checkpoint(progress *p, int epoch, int64_t batch, int64_t n_batches) {
    char *tmp = nmzci_aprintf("%s.tmp", p->ckpt);
    p->ckpt_t = nmzci_now();
    if (!tmp || nmz_net_save(p->st->net, tmp) != NMZ_OK || nmzci_replace_file(tmp, p->ckpt)) {
        nmzci_prog_end(&p->line);
        nmzci_eprintf("warning: the checkpoint %s was not written: %s (training goes on)\n", p->ckpt,
                      tmp ? nmz_last_error() : "out of memory");
        if (tmp) remove(tmp);
        free(tmp);
        return;
    }
    free(tmp);
    if (!p->ckpt_said) {
        char every[64] = "";
        nmzci_prog_end(&p->line);
        if (p->ckpt_epochs > 0) snprintf(every, sizeof every, "%" PRId64 " epoch%s", p->ckpt_epochs, p->ckpt_epochs == 1 ? "" : "s");
        if (p->ckpt_minutes > 0)
            snprintf(every + strlen(every), sizeof every - strlen(every), "%s%g minute%s", every[0] ? " and " : "",
                     p->ckpt_minutes, p->ckpt_minutes == 1 ? "" : "s");
        nmzci_printf("  checkpoint: %s, the model at batch %" PRId64 " of %" PRId64 " in epoch %d (written again every %s; "
                     "--checkpoint-every)\n",
               p->ckpt, batch, n_batches, epoch, every);
        p->ckpt_said = 1;
    }
}

static int checkpoint_due(const progress *p) {
    return p->ckpt && p->ckpt_minutes > 0 && nmzci_now() - p->ckpt_t >= p->ckpt_minutes * 60.0;
}

static int on_batch(const nmz_batch_info *b, void *user) {
    progress *p = user;
    p->n_batches = b->n_batches;
    nmzci_prog_batch(&p->line, b->epoch, b->batch, b->n_batches);
    if (!nmzci_stopped() && checkpoint_due(p) && b->batch < b->n_batches) /* (an epoch's last: at its end) */
        checkpoint(p, b->epoch, b->batch, b->n_batches);
    return nmzci_stopped();
}

/* the passes that measure an epoch, on the progress line */
static int on_phase(const nmz_phase_info *ph, void *user) {
    progress *p = user;
    nmzci_prog_phase(&p->line, ph->epoch, ph->phase == NMZ_PHASE_VALIDATING ? "validating" : "evaluating", ph->done,
                   ph->total);
    return nmzci_stopped();
}

static int on_epoch(const nmz_epoch_info *info, void *user) {
    progress *p = user;
    nmzci_json_epoch(info);
    nmzci_prog_epoch(&p->line, info);
    health_check(p, info->epoch); /* the collapse warnings */
    nmzci_keep_output_metrics(info, &p->kept);
    nmzci_keep_val_parts(info, &p->vparts);
    if (!nmzci_stopped() && p->ckpt && ((p->ckpt_epochs > 0 && info->epoch % p->ckpt_epochs == 0) || checkpoint_due(p)))
        checkpoint(p, info->epoch, p->n_batches, p->n_batches);
    if (!nmzci_stopped() && p->sample) print_sample(p, info->epoch);
    return nmzci_stopped();
}

/* a run stopped by Ctrl-C after `steps` batches: where, and the model as it is: saved to -o FILE (one command), or
 * kept in the shell's session; one line. 0, or 1 when the save failed */
static int stopped_by_ctrl_c(nmzci_state *st, int64_t steps, int64_t n_batches, int best) {
    char where[160];
    if (n_batches > 0 && steps > 0)
        snprintf(where, sizeof where, "after batch %" PRId64 " of %" PRId64 " in epoch %" PRId64, (steps - 1) % n_batches + 1,
                 n_batches, (steps - 1) / n_batches + 1);
    else
        snprintf(where, sizeof where, "after %" PRId64 " batch%s", steps, steps == 1 ? "" : "es");
    if (best > 0) /* a validation set: the weights of its best epoch, not the stopped batch's */
        snprintf(where + strlen(where), sizeof where - strlen(where), " (kept epoch %d, the best validation loss)", best);
    nmzci_json_bool("interrupted", 1);
    if (st->oneshot && st->output) { /* saved here, so that one line says so */
        if (nmz_net_save(st->net, st->output) != NMZ_OK) return lib_fail("save");
        nmzci_set_path(st, st->output);
        st->dirty = 0;
        st->output = NULL; /* (saved) */
        nmzci_printf("%s %s: the model as it is saved to %s\n", nmzci_stopped_by(), where, st->path);
        nmzci_json_file(st->path);
    } else if (st->oneshot) {
        nmzci_printf("%s %s: the model as it is, not saved (no -o FILE)\n", nmzci_stopped_by(), where);
    } else {
        nmzci_printf("%s %s: the model as it is, in this session (`save FILE` keeps it)\n", nmzci_stopped_by(), where);
    }
    return 0;
}

/* the bce outputs' validation AUC and accuracy of the epoch whose weights are kept (the best validation loss: the
 * last epoch that improved), as the history has them */
void nmzci_keep_output_metrics(const nmz_epoch_info *info, nmzci_out_metrics *m) {
    int64_t k;
    if (!info->val_auc || info->n_val_auc < 1 || !info->improved) return;
    if (info->n_val_auc > m->cap) { /* (every output: no more than memory holds) */
        size_t n = (size_t)info->n_val_auc;
        double *a = n <= SIZE_MAX / 2 / sizeof *a ? realloc(m->auc, 2 * n * sizeof *a) : NULL;
        if (!a) return; /* (no memory: the last kept ones stay) */
        m->auc = a;
        m->acc = a + n;
        m->cap = info->n_val_auc;
    }
    m->n = info->n_val_auc;
    for (k = 0; k < m->n; k++) {
        m->auc[k] = info->val_auc[k];
        m->acc[k] = info->val_output_accuracy ? info->val_output_accuracy[k] : NAN;
    }
}

/* (round 6a) each validation file's loss and accuracy (auc = loss, acc = accuracy) of the epoch whose weights are
 * kept: the best validation loss's (an epoch that improved; the first one until one does) */
void nmzci_keep_val_parts(const nmz_epoch_info *info, nmzci_out_metrics *m) {
    int64_t k;
    if (!info->val_part_loss || info->n_val_parts < 1 || (!info->improved && m->n)) return;
    if (info->n_val_parts > m->cap) {
        size_t n = (size_t)info->n_val_parts;
        double *a = n <= SIZE_MAX / 2 / sizeof *a ? realloc(m->auc, 2 * n * sizeof *a) : NULL;
        if (!a) return;
        m->auc = a;
        m->acc = a + n;
        m->cap = info->n_val_parts;
    }
    m->n = info->n_val_parts;
    for (k = 0; k < m->n; k++) {
        m->auc[k] = info->val_part_loss[k];
        m->acc[k] = info->val_part_accuracy ? info->val_part_accuracy[k] : NAN;
    }
}

/* the kept epoch's loss per validation file, a line each (names[k], or "file K"); --json val_losses, val_accuracies */
void nmzci_print_val_parts(const char *const *names, int n_names, const nmzci_out_metrics *m) {
    int64_t k;
    if (m->n < 1) return;
    nmzci_printf("  validation per file (the kept epoch):\n");
    for (k = 0; k < m->n; k++) {
        char num[32];
        snprintf(num, sizeof num, "file %" PRId64, k + 1);
        nmzci_printf("    %-24s loss %.6g", k < n_names && names[k] ? names[k] : num, m->auc[k]);
        if (!isnan(m->acc[k])) nmzci_printf(", accuracy %.1f%%", 100.0 * m->acc[k]);
        nmzci_printf("\n");
    }
    nmzci_json_begin_arr("val_losses");
    for (k = 0; k < m->n; k++) nmzci_json_num(NULL, m->auc[k]);
    nmzci_json_end_arr();
    nmzci_json_begin_arr("val_accuracies");
    for (k = 0; k < m->n; k++) nmzci_json_num(NULL, m->acc[k]);
    nmzci_json_end_arr();
}

void nmzci_out_metrics_free(nmzci_out_metrics *m) {
    free(m->auc);
    memset(m, 0, sizeof *m);
}

/* several bce outputs each decide: their accuracy one by one (`what`: the data), the accuracy shown is their mean */
void nmzci_print_output_accuracy(const char *what, const char *key, const double *acc, int64_t n) {
    int64_t q, shown = 0;
    for (q = 0; q < n; q++) shown += !isnan(acc[q]);
    if (shown < 2) return;
    nmzci_printf("  accuracy per output (p >= 0.5, %s):", what);
    for (q = 0; q < n; q++)
        if (!isnan(acc[q])) nmzci_printf(" %" PRId64 " %.1f%%", q + 1, 100.0 * acc[q]);
    nmzci_printf("; their mean is the accuracy\n");
    nmzci_json_begin_arr(key);
    for (q = 0; q < n; q++) nmzci_json_num(NULL, acc[q]);
    nmzci_json_end_arr();
}

void nmzci_print_output_metrics(const double *auc, const double *acc, int64_t n) {
    int64_t q, shown = 0;
    nmzci_print_output_accuracy("validation", "val_output_accuracy", acc, n);
    for (q = 0; q < n; q++) shown += !isnan(auc[q]);
    if (!shown) return;
    nmzci_printf("  AUC per output (validation):");
    for (q = 0; q < n; q++)
        if (!isnan(auc[q])) nmzci_printf(" %" PRId64 " %.3f", q + 1, auc[q]);
    nmzci_printf("\n");
    nmzci_json_begin_arr("output_auc");
    for (q = 0; q < n; q++) nmzci_json_num(NULL, auc[q]);
    nmzci_json_end_arr();
}

/* --device D (or --device=D) at argv[*i]: 1 = handled (D in *out), -1 = error, 0 = not --device */
int nmzci_device_option(int argc, char **argv, int *i, const char **out) {
    if (!strncmp(argv[*i], "--device=", 9)) {
        *out = argv[*i] + 9;
        return 1;
    }
    if (strcmp(argv[*i], "--device")) return 0;
    return (*out = nmzci_opt_value(argc, argv, i)) ? 1 : -1;
}

static int train_body(nmzci_state *st, int argc, char **argv);

/* train ... --device D: D for this run only, then the session's device again */
int cmd_train(nmzci_state *st, int argc, char **argv) {
    char **av, old[sizeof st->device];
    const char *device = NULL;
    int i, n = 0, rc, old_set = st->device_set;
    if (!need_net(st)) return 1;
    if (!(av = calloc((size_t)argc + 1, sizeof *av))) return fail("out of memory%s", NULL);
    for (i = 0; i < argc; i++) {
        int r = i ? nmzci_device_option(argc, argv, &i, &device) : 0;
        if (i && (!strcmp(argv[i], "--as") || !strcmp(argv[i], "--label"))) { /* server options */
            free(av);
            return fail(!strcmp(argv[i], "--as") ? "--as NAME trains a copy of a server's model, named NAME; here, -o "
                                                   "FILE (or `save FILE` after) writes the trained model to FILE%s"
                                                 : "--label saves a read-only version on a server, MODEL@LABEL; here, "
                                                   "`save FILE` keeps the model%s",
                        "");
        }
        if (r < 0) {
            free(av);
            return 1;
        }
        if (r == 0) av[n++] = argv[i];
    }
    snprintf(old, sizeof old, "%s", st->device);
    if (device && nmzci_device_set(st, device, 1)) {
        free(av);
        return 1;
    }
    rc = nmzci_device_apply(st) ? 1 : train_body(st, n, av);
    if (device) {
        snprintf(st->device, sizeof st->device, "%s", old);
        st->device_set = old_set;
        st->device_ready = 0;
    }
    free(av);
    return rc;
}

static int train_body(nmzci_state *st, int argc, char **argv) {
    nmz_train_opts o;
    nmz_train_result res;
    nmz_dataset **parts = NULL, *vds = NULL;
    progress pr;
    const char *val_file = NULL, *norm_from = NULL, *groups = NULL, *spec;
    const char **val_files = NULL; /* --val-file, repeated (any number) */
    int n_val_files = 0;
    int64_t *val_rows = NULL; /* (round 6a) the rows of each, for their losses (nmz_train_opts.val_part_rows) */
    char *val_names = NULL, *val_what = NULL;
    char **specs = NULL, **files = NULL;
    nmzci_data_opts d;
    nmz_parts_opts po;
    unsigned mask = 0;
    int i, k, n_specs = 0, n_files = 0, fitted_before = 0, fitted_after = 0, rc = 1, quiet = 0, verbose;
    int interrupted = 0;
    int64_t total = 0, every = 0, step0 = 0;
    int64_t ckpt_minutes = CX->checkpoint_minutes; /* client.conf's checkpoint_minutes (30) */
    int64_t health_rows = 256; /* (round 6a) --health-rows N: the rows the collapse checks read (it was a fixed 256) */
    uint64_t seed = 1;
    nmz_status s;
    memset(&pr, 0, sizeof pr);
    memset(&po, 0, sizeof po);
    nmzci_data_defaults(&d);
    if (!need_net(st)) return 1;
    if (nmz_train_opts_copy(&o, nmz_net_train_config(st->net)) != NMZ_OK) return lib_fail("train"); /* (its own steps) */
    if (!(specs = calloc((size_t)argc + 1, sizeof *specs))) {
        nmz_train_opts_free(&o);
        return fail("out of memory%s", NULL);
    }
    for (i = 1; i < argc; i++) {
        int r;
        if (nmzci_is_option(argv[i])) {
            r = nmzci_train_option(argc, argv, &i, &o, &mask);
            if (r < 0) goto out;
            if (r) continue;
            r = nmzci_data_option(argc, argv, &i, &d);
            if (r < 0) goto out;
            if (r) continue;
            if (nmzci_parse_header_opt(argv[i], &d.header)) continue;
            if (!strcmp(argv[i], "--quiet")) {
                quiet = 1;
            } else if (!strcmp(argv[i], "--limit")) {
                if (!nmzci_parse_limit(argc, argv, &i, &d.limit)) goto out;
            } else if (!strcmp(argv[i], "--val-file")) {
                const char *v = nmzci_opt_value(argc, argv, &i), **g;
                char *names;
                if (!v) goto out;
                g = realloc((void *)val_files, ((size_t)n_val_files + 1) * sizeof *g); /* (n_val_files < argc) */
                names = g ? nmzci_aprintf("%s%s%s", NMZCI_S(val_names), n_val_files ? ", " : "", v) : NULL;
                if (g) val_files = g;
                if (!names) {
                    fail("out of memory%s", "");
                    goto out;
                }
                free(val_names);
                val_names = names;
                val_files[n_val_files++] = v;
                val_file = val_files[0];
            } else if (!strcmp(argv[i], "--normalize-from")) {
                if (!(norm_from = nmzci_opt_value(argc, argv, &i))) goto out;
            } else if (!strcmp(argv[i], "--normalize-groups")) {
                if (!(groups = nmzci_opt_value(argc, argv, &i))) goto out;
                if (strcmp(groups, "feature") && strcmp(groups, "channel")) {
                    fail("--normalize-groups is feature (one per input value) or channel (one per channel or "
                         "feature column), not '%s'", groups);
                    goto out;
                }
            } else if (!strcmp(argv[i], "--shuffle-files")) {
                po.shuffle_parts = 1;
            } else if (!strcmp(argv[i], "--shuffle-files-from")) { /* a curriculum, then shuffled epochs */
                const char *v = nmzci_opt_value(argc, argv, &i);
                int64_t e;
                if (!v || !nmzci_parse_int(v, 1, INT_MAX, &e)) { /* (an epoch: an int) */
                    if (v) fail("--shuffle-files-from needs an epoch >= 1, got '%s'", v);
                    goto out;
                }
                po.shuffle_parts = 1;
                po.shuffle_from = (int)e;
            } else if (!strcmp(argv[i], "--seed")) {
                const char *v = nmzci_opt_value(argc, argv, &i);
                if (!v || !nmzci_parse_u64(v, &seed)) {
                    if (v) fail("--seed needs a whole number >= 0, got '%s'", v);
                    goto out;
                }
            } else if (!strcmp(argv[i], "--checkpoint-every")) {
                const char *v = nmzci_opt_value(argc, argv, &i);
                int64_t ep, mins;
                if (!v || nmzci_checkpoint_arg(v, &ep, &mins)) goto out;
                if (ep >= 0) pr.ckpt_epochs = ep;
                if (mins >= 0) ckpt_minutes = mins;
            } else if (!strcmp(argv[i], "--every")) {
                const char *v = nmzci_opt_value(argc, argv, &i);
                if (!v || !nmzci_parse_int(v, 1, INT_MAX, &every)) { /* (epochs) */
                    if (v) fail("--every needs a positive integer, got '%s'", v);
                    goto out;
                }
            } else if (!strcmp(argv[i], "--health-rows")) {
                const char *v = nmzci_opt_value(argc, argv, &i);
                if (!v || !nmzci_parse_int(v, 1, INT64_MAX, &health_rows)) {
                    if (v) fail("--health-rows takes a number of rows, 1 or more, got '%s'", v);
                    goto out;
                }
            } else if (!strcmp(argv[i], "--sample")) {
                if (!(pr.sample = nmzci_opt_value(argc, argv, &i))) goto out;
            } else if (!strcmp(argv[i], "--sample-length")) {
                const char *v = nmzci_opt_value(argc, argv, &i);
                if (!v || !nmzci_parse_int(v, 1, INT64_MAX, &pr.sample_length)) { /* (here any: a server's 1..4000) */
                    if (v) fail("--sample-length needs a positive number of characters, got '%s'", v);
                    goto out;
                }
            } else {
                fail("unknown option '%s' for train (see `help train`)", argv[i]);
                goto out;
            }
        } else {
            specs[n_specs++] = argv[i];
        }
    }
    if (!n_specs) {
        fail("usage: train DATA... [options]   DATA = FILE.csv, FILE.nmzd, a glob, @LIST, mnist, or an IDX images "
             "file%s", NULL);
        goto out;
    }
    if (nmzci_expand_files(n_specs, specs, &files, &n_files)) goto out;
    spec = files[0];
    po.seed = seed;
    if (pr.sample_length && !pr.sample) {
        fail("--sample-length goes with --sample TEXT (the text it continues)%s", NULL);
        goto out;
    }
    if (!pr.sample_length) pr.sample_length = CLI_SAMPLE_LENGTH;
    if (pr.sample && (!nmz_net_is_sequence(st->net) || (!nmz_net_vocab(st->net) && !nmz_net_tokenizer(st->net)))) {
        fail("--sample: this is not a text model (it has no vocabulary to write with)%s", NULL);
        goto out;
    }
    if (pr.sample && nmz_net_generate_check(st->net) != NMZ_OK) {
        fail("--sample: %s", nmz_last_error());
        goto out;
    }
    if (groups && nmz_net_set_normalization_groups(st->net, !strcmp(groups, "feature") ? NMZ_NORM_GROUPS_FEATURE
                                                                                       : NMZ_NORM_GROUPS_CHANNEL) != NMZ_OK) {
        lib_fail("--normalize-groups");
        goto out;
    }
    if (!(parts = calloc((size_t)n_files, sizeof *parts))) {
        fail("out of memory%s", NULL);
        goto out;
    }
    if (nmz_net_image_output(st->net, NULL, NULL, NULL) && !nmz_net_diffusion(st->net, NULL) && !(d.noise > 0)) {
        fail("an image-output model trains on noisy copies of its images: give --noise N (sigma on 0..255, e.g. 25)%s",
             "");
        goto out;
    }
    d.noise_seed = seed;
    d.seq_len = o.seq_len;
    d.learn_classes = 1; /* the training files: a new model takes their labels as its classes, in the files' order */
    for (k = 0; k < n_files; k++) {
        if (nmzci_load_data_ex(st, files[k], 0, &d, &parts[k])) goto out;
        nmzci_timing("%s: read and parsed (%" PRId64 " sample%s)", files[k], parts[k]->n_samples, CLI_S(parts[k]->n_samples));
        total += parts[k]->n_samples;
    }
    if (d.val_rows && !val_file) {
        fail("--val-window-rows is for the validation file: give it with --val-file FILE (it may be the same file)%s", NULL);
        goto out;
    }
    if (val_file) {
        nmzci_data_opts dv = d;
        dv.limit = 0;
        dv.noise_seed = seed ^ 0x76616cULL; /* ("val") its own noise */
        dv.learn_classes = 0; /* a label the training files did not have: an error */
        if (d.val_rows) dv.win.rows = d.val_rows; /* the validation file's own window ends */
        if (n_val_files == 1) {
            if (nmzci_load_data_ex(st, val_file, 1, &dv, &vds)) goto out;
        } else { /* several files validate as one */
            nmz_dataset **vs = calloc((size_t)n_val_files, sizeof *vs);
            int q, bad = !vs;
            if (bad) fail("out of memory%s", "");
            for (q = 0; q < n_val_files && !bad; q++) bad = nmzci_load_data_ex(st, val_files[q], 1, &dv, &vs[q]) != 0;
            if (!bad && (s = nmz_dataset_concat(&vds, (const nmz_dataset *const *)vs, n_val_files)) != NMZ_OK) {
                lib_fail("--val-file");
                bad = 1;
            }
            if (!bad && (val_rows = calloc((size_t)n_val_files, sizeof *val_rows)) != NULL) {
                int64_t sum = 0; /* (round 6a) each file's rows: its loss of the one validation pass */
                for (q = 0; q < n_val_files; q++) sum += val_rows[q] = vs[q]->n_samples;
                if (sum == vds->n_samples) {
                    o.val_part_rows = val_rows;
                    o.n_val_parts = n_val_files;
                }
            }
            for (q = 0; vs && q < n_val_files; q++) nmz_dataset_free(vs[q]);
            free(vs);
            if (bad) goto out;
            val_file = val_names;
        }
    }
    if (norm_from) { /* fitted on a file you choose, before the run */
        nmz_dataset *nd = NULL;
        nmzci_data_opts dn = d;
        dn.limit = 0;
        dn.learn_classes = 0; /* its inputs fit the normalization: not training data */
        if (nmz_net_normalization(st->net, NULL, NULL, NULL, NULL) == NMZ_NORM_NONE) {
            fail("--normalize-from: this model has no input normalization (set normalize zscore or minmax)%s", NULL);
            goto out;
        }
        if (nmzci_load_data_ex(st, norm_from, 1, &dn, &nd)) goto out;
        s = nmz_net_fit_normalization(st->net, nd);
        if (s == NMZ_OK)
            nmzci_printf("Input normalization (%s, %s groups) fitted on %s: %" PRId64 " rows\n",
                   nmz_norm_name(nmz_net_normalization(st->net, NULL, NULL, NULL, NULL)),
                   nmz_net_normalization_groups(st->net) == NMZ_NORM_GROUPS_FEATURE ? "feature" : "channel", norm_from,
                   nd->n_samples);
        nmz_dataset_free(nd);
        if (s != NMZ_OK) {
            lib_fail("--normalize-from");
            goto out;
        }
    }
    nmzci_prog_init(&pr.line, o.max_epochs, every ? (int)every : (o.max_epochs >= 20 ? o.max_epochs / 20 : 1),
                  o.val_fraction > 0 || vds, nmz_net_loss_kind(st->net) == NMZ_LOSS_CROSS_ENTROPY, quiet);
    o.on_epoch = on_epoch;
    o.on_batch = on_batch;
    o.on_phase = on_phase;
    o.user = &pr;
    pr.st = st;
    pr.ckpt_minutes = (double)ckpt_minutes;
    if ((pr.ckpt_epochs > 0 || ckpt_minutes > 0) && /* beside the file the model goes to (-o, else its own), else here */
        !(pr.ckpt = nmzci_checkpoint_path(st->oneshot && st->output ? st->output : st->path))) {
        fail("out of memory%s", "");
        goto out;
    }
    o.output_metrics = 1; /* the bce outputs' AUC on the validation split (nothing for other losses) */
    if (n_files == 1 && parts[0]->time_steps == 0 && !nmz_net_is_sequence(st->net)) { /* the collapse checks */
        pr.net = st->net;
        pr.ds = parts[0];
        pr.rows = o.batch_size > 0 && o.batch_size < health_rows ? o.batch_size : health_rows; /* the training batch's
                                                                                                * buffers serve */
        pr.every = o.max_epochs >= 10 ? o.max_epochs / 10 : 1;
    }
    nmz_net_normalization(st->net, &fitted_before, NULL, NULL, NULL);
    verbose = nmzci_verbose(); /* what goes in, the device and the settings: --verbose */
    if (verbose && n_files == 1) {
        nmzci_printf("Training on %s: %" PRId64 " samples%s, %" PRId64 " input(s), %" PRId64 " output(s)", spec,
               parts[0]->n_samples,
               d.limit ? " (--limit)" : "", parts[0]->n_inputs, parts[0]->n_outputs);
    } else if (verbose) {
        nmzci_printf("Training on %d files: %" PRId64 " samples%s, %" PRId64 " input(s), %" PRId64 " output(s)", n_files,
               total,
               d.limit ? " (--limit per file)" : "", parts[0]->n_inputs, parts[0]->n_outputs);
    }
    if (verbose && d.windowed)
        nmzci_printf(" (windows of %" PRId64 " rows x %" PRId64 " features, stride %" PRId64 ")", d.win.window,
                     parts[0]->sample_shape[1], d.win.stride);
    if (verbose) nmzci_printf("\n");
    if (verbose && n_files > 1) {
        if (po.shuffle_parts && po.shuffle_from > 2)
            nmzci_printf("  files, in this order for epochs 1-%d, then in a new order every epoch:", po.shuffle_from - 1);
        else if (po.shuffle_parts && po.shuffle_from == 2)
            nmzci_printf("  files, in this order for epoch 1, then in a new order every epoch:");
        else
            nmzci_printf("  files, %s:", po.shuffle_parts ? "in a new order every epoch" : "in this order every epoch");
        for (k = 0; k < n_files && k < 6; k++)
            nmzci_printf(" %s (%" PRId64 ")%s", files[k], parts[k]->n_samples, k + 1 < n_files ? "," : "");
        if (n_files > 6) nmzci_printf(" ... %s (%" PRId64 ")", files[n_files - 1], parts[n_files - 1]->n_samples);
        if (po.shuffle_parts) nmzci_printf(" [--seed %llu]", (unsigned long long)seed);
        nmzci_printf("\n");
    } else if (po.shuffle_parts && n_files == 1) {
        nmzci_printf("note: --shuffle-files with one file: nothing to shuffle\n");
    }
    if (verbose && vds)
        nmzci_printf("Validating on %s: %" PRId64 " sample%s (all of %s is used for training)\n", val_file, vds->n_samples,
               CLI_S(vds->n_samples),
               n_files == 1 ? spec : "the files");
    if (verbose || nmzci_explain()) { /* --explain: what the run will do (the device, the schedule it follows) */
        char value[16], *why;
        const char *tag;
        why = nmzci_device_describe(st, value, sizeof value, &tag);
        nmzci_printf("  device: %s %s %s\n", value, tag, NMZCI_S(why));
        free(why);
        if (strcmp(value, "cpu") && nmz_net_param_count(st->net) < 5000)
            nmzci_printf("  (a network this small usually trains faster on the CPU: every GPU operation costs a launch "
                   "that its arithmetic does not repay; --device cpu)\n");
        nmzci_printf("  ");
        nmzci_print_train_config(&o, nmz_train_batches(&o, (const nmz_dataset *const *)parts, n_files, vds));
        if (n_files == 1 && o.batch_size > parts[0]->n_samples)
            nmzci_printf("  (batch %" PRId64 " > %" PRId64 " samples: using the full dataset as one batch)\n", o.batch_size,
                         parts[0]->n_samples);
        if (!quiet)
            nmzci_printf("  (each epoch line: the whole %s re-evaluated after the epoch's updates)\n",
                   pr.line.has_val ? "training set (loss) and validation set (val)" : "training set");
    }
    if (parts[0]->items) { /* how many rows train and validate, always said */
        int64_t nv = 0;
        int csv = nmzci_is_csv(files[0]);
        const char *what = csv ? "rows" : "lines";
        for (k = 0; !vds && o.val_fraction > 0 && k < n_files; k++) nv += (int64_t)((double)parts[k]->n_samples * o.val_fraction);
        if (vds)
            nmzci_printf("%" PRId64 " %s train; %" PRId64 " validate (%s)\n", total, what, vds->n_samples, val_file);
        else if (nv)
            nmzci_printf("%" PRId64 " %s: %" PRId64 " train, %" PRId64 " validate (taken at random; --val 0: all of them train)\n",
                         total, what, total - nv, nv);
        else
            nmzci_printf("%" PRId64 " %s, all of them train\n", total, what);
        if (csv && verbose)
            nmzci_printf("  each row is one sequence from position 0: input + output, and only the output is counted in the "
                   "loss\n");
    }
    nmzci_json_begin_arr("history"); /* --json: every epoch (on_epoch) */
    step0 = nmz_net_step(st->net);
    pr.ckpt_t = nmzci_now(); /* the checkpoints' minutes count from here */
    nmzci_stoppable(NMZC_STOP_TRAIN, 1, NULL); /* a stop: after the batch */
    nmzci_timing("training starts");
    if (n_files == 1 && !po.shuffle_parts)
        s = nmz_net_train_val(st->net, parts[0], vds, &o, &res);
    else
        s = nmz_net_train_parts(st->net, (const nmz_dataset *const *)parts, n_files, vds, &o, &po, &res);
    nmzci_stoppable(NMZC_STOP_TRAIN, 0, NULL);
    interrupted = nmzci_stopped() && res.stopped;
    nmzci_timing("training done (%d epoch(s))", res.epochs);
    nmzci_json_end_arr();
    nmzci_prog_end(&pr.line);
    NMZCI_CHANGED(st);
    if (s == NMZ_OK) nmzci_remember_data_source(st, spec);
    nmz_net_normalization(st->net, &fitted_after, NULL, NULL, NULL);
    if (!fitted_before && fitted_after && verbose) {
        if (n_files == 1)
            nmzci_printf("  (input normalization was fitted on this data and is now part of the model)\n");
        else
            nmzci_printf("  (input normalization was fitted on the %" PRId64 " training rows of all %d files and is now part of the "
                   "model)\n", res.norm_fit_rows, n_files);
    }
    if (!fitted_before && fitted_after && res.norm_fit_rows > 0 && res.norm_fit_rows < 1000)
        nmzci_eprintf("note: normalization fitted on %" PRId64 " rows only; --normalize-from FILE fits it on more\n",
                res.norm_fit_rows);
    if (s != NMZ_OK) {
        lib_fail("training stopped");
        goto out;
    }
    if (interrupted) {
        rc = stopped_by_ctrl_c(st, nmz_net_step(st->net) - step0, pr.n_batches, res.best_epoch);
        goto out;
    }
    {
        nmzci_train_end e;
        memset(&e, 0, sizeof e);
        e.converged = res.converged;
        e.early = res.early_stopped;
        e.in_training = res.measured_in_training;
        e.epochs = res.epochs;
        e.best = res.best_epoch;
        e.loss = res.loss;
        e.target = o.target_loss;
        e.acc = res.accuracy;
        e.vloss = vds || o.val_fraction > 0 ? res.val_loss : NAN;
        e.vacc = res.val_accuracy;
        e.psnr = res.psnr;
        e.vpsnr = vds || o.val_fraction > 0 ? res.val_psnr : NAN;
        e.ce = pr.line.ce;
        e.secs = nmzci_now() - pr.line.t0;
        e.batch = o.batch_size;
        e.accumulate = o.accumulate;
        if (vds) val_what = nmzci_aprintf(" (%s)", val_file); /* (every file named, whole) */
        else if (res.val_random) val_what = nmzci_aprintf(" (%" PRId64 " %s taken at random)", res.n_val,
                                                          nmzci_is_csv(files[0]) ? "rows" : "lines");
        else if (n_files > 1) val_what = nmzci_aprintf(" (last %g%% of each file)", 100.0 * o.val_fraction);
        else val_what = nmzci_aprintf(" (last %g%% of the data)", 100.0 * o.val_fraction);
        e.val_what = val_what;
        nmzci_print_train_summary(&e);
    }
    { /* a bce head's outputs each decide: their accuracy one by one (the summary's is their mean; every output) */
        int64_t no = nmz_net_output_size(st->net);
        double *acc = n_files == 1 && no > 0 ? malloc((size_t)no * sizeof *acc) : NULL;
        int64_t n = acc ? nmz_net_output_accuracy(st->net, parts[0], acc, no) : 0;
        nmzci_print_output_accuracy("training set", "output_accuracy", acc, n < no ? n : no);
        free(acc);
    }
    nmzci_print_output_metrics(pr.kept.auc, pr.kept.acc, pr.kept.n);
    if (n_val_files > 1) nmzci_print_val_parts(val_files, n_val_files, &pr.vparts);
    nmzci_device_memory_report();
    nmzci_json_train(&res, n_files, total);
    rc = 0;
out:
    for (k = 0; parts && k < n_files; k++) nmz_dataset_free(parts[k]);
    free(parts);
    nmz_dataset_free(vds);
    nmzci_free_files(files, n_files);
    free(specs);
    free((void *)val_files);
    free(val_names);
    free(val_what);
    free(pr.ckpt);
    nmzci_out_metrics_free(&pr.kept);
    nmzci_out_metrics_free(&pr.vparts);
    free(val_rows);
    nmz_train_opts_free(&o); /* (a --lr-steps's lists: the options own them since the library's 2.3.0) */
    return rc;
}

/* the names of the prediction columns: a classifier's classes, a Gaussian
 * NLL's means and standard deviations, else out0, out1, ... */
static void output_name(nmzci_state *st, int64_t k, char *buf, size_t n) {
    int64_t n_out = nmz_net_output_size(st->net);
    int n_cls = nmz_net_class_count(st->net);
    if (n_cls == n_out) {
        snprintf(buf, n, "p_%s", nmz_net_class_name(st->net, (int)k)); /* (k < n_cls, an int) */
    } else if (nmz_net_loss_kind(st->net) == NMZ_LOSS_GAUSSIAN_NLL) {
        snprintf(buf, n, "%s%" PRId64, k < n_out / 2 ? "mean" : "sd", k < n_out / 2 ? k : k - n_out / 2);
    } else {
        snprintf(buf, n, "out%" PRId64, k);
    }
}

/* one line per row: the predictions (and the targets), every number as
 * %.9g, which a float reads back exactly. path "-" = stdout. */
int nmzci_write_predictions(nmzci_state *st, const char *path, const nmz_dataset *ds, const float *y, int header,
                          int with_targets) {
    FILE *f;
    int64_t n_out = nmz_net_output_size(st->net), r, k, nt = with_targets ? ds->n_outputs : 0;
    char nm[96];
    size_t pl = strlen(path);
    if (pl > 5 && !strcmp(path + pl - 5, ".nmzd")) { /* binary float32, the columns named as in the CSV */
        int64_t cols = n_out + nt;
        float *v = malloc((size_t)ds->n_samples * (size_t)cols * sizeof *v + 1);
        char **names = calloc((size_t)cols, sizeof *names);
        nmz_table *t = NULL;
        int rc = 0;
        for (k = 0; v && names && k < cols; k++) {
            if (k < n_out) output_name(st, k, nm, sizeof nm);
            else snprintf(nm, sizeof nm, "target%" PRId64, k - n_out);
            names[k] = nmzci_strdup(nm);
        }
        for (r = 0; v && names && r < ds->n_samples; r++) {
            for (k = 0; k < n_out; k++) v[(size_t)r * (size_t)cols + (size_t)k] = y[(size_t)r * (size_t)n_out + (size_t)k];
            for (k = 0; k < nt; k++)
                v[(size_t)r * (size_t)cols + (size_t)(n_out + k)] = ds->y[(size_t)r * (size_t)nt + (size_t)k];
        }
        if (!v || !names) rc = fail("out of memory%s", NULL);
        else if (nmz_table_create(&t, ds->n_samples, cols, v, (const char *const *)names) != NMZ_OK ||
                 nmz_table_save_nmzd(t, 1, path) != NMZ_OK)
            rc = lib_fail("writing the predictions");
        nmz_table_free(t);
        for (k = 0; names && k < cols; k++) free(names[k]);
        free(names);
        free(v);
        return rc;
    }
    f = !strcmp(path, "-") ? nmzci_out_file() : nmzci_fopen(path, "wb"); /* "-": the output, through a file */
    if (!f) return fail("cannot write '%s'", path);
    if (header) {
        for (k = 0; k < n_out; k++) {
            output_name(st, k, nm, sizeof nm);
            fprintf(f, "%s%s", k ? "," : "", nm);
        }
        for (k = 0; k < nt; k++) fprintf(f, ",target%" PRId64, k);
        fputc('\n', f);
    }
    for (r = 0; r < ds->n_samples; r++) {
        for (k = 0; k < n_out; k++) fprintf(f, "%s%.9g", k ? "," : "", (double)y[(size_t)r * (size_t)n_out + (size_t)k]);
        for (k = 0; k < nt; k++) fprintf(f, ",%.9g", (double)ds->y[(size_t)r * (size_t)nt + (size_t)k]);
        fputc('\n', f);
    }
    if (!strcmp(path, "-")) {
        nmzci_out_file_end(f);
        nmzci_flush(NMZC_OUT);
    } else if (fclose(f) != 0) return fail("cannot write '%s'", path);
    return 0;
}

/* test of an image-output model: --noise's noisy images in, the clean ones the targets */
static int test_images(nmzci_state *st, const char *spec, nmzci_data_opts *d, int64_t batch, int out_path_given) {
    nmz_dataset *ds = NULL;
    double loss, psnr, in_psnr, t0;
    if (out_path_given) return fail("--out: test of an image-output model gives its metrics; generate --image writes an image%s", "");
    if (!(d->noise > 0)) return fail("test of an image-output model needs --noise N, the noise it removes (sigma on 0..255)%s", "");
    if (nmzci_load_data_ex(st, spec, 1, d, &ds)) return 1;
    t0 = nmzci_now();
    if (nmz_net_evaluate_image(st->net, ds, batch, &loss, &psnr, &in_psnr) != NMZ_OK) {
        nmz_dataset_free(ds);
        return lib_fail("test");
    }
    nmzci_printf("Tested on %s: %" PRId64 " image%s, noise %g (%s)\n  L1 %.6g   PSNR %.2f dB (the noisy input: %.2f dB)\n", spec,
           ds->n_samples, CLI_S(ds->n_samples), d->noise, CLI_DUR(nmzci_now() - t0), loss, psnr, in_psnr);
    nmzci_json_int("samples", ds->n_samples);
    nmzci_json_num("loss", loss);
    nmzci_json_num("psnr", psnr);
    nmzci_json_num("input_psnr", in_psnr);
    nmz_dataset_free(ds);
    return 0;
}

/* test of a diffusion model: the mse of the noise it predicts, each row at its own fixed timestep and noise (--seed) */
static int test_diffusion(nmzci_state *st, const char *spec, nmzci_data_opts *d, int64_t batch, int out_path_given) {
    nmz_dataset *ds = NULL;
    double loss, acc, t0;
    if (out_path_given) return fail("--out: test of a diffusion model gives its mse; generate \"TEXT\" --out FILE.png writes an image%s", "");
    if (nmzci_load_data_ex(st, spec, 1, d, &ds)) return 1;
    t0 = nmzci_now();
    if (nmz_net_evaluate_batch(st->net, ds, batch, &loss, &acc, NULL, NULL) != NMZ_OK) {
        nmz_dataset_free(ds);
        return lib_fail("test");
    }
    nmzci_printf("Tested on %s: %" PRId64 " image%s (%s)\n  mse %.6g (the predicted noise, seed %llu)\n", spec, ds->n_samples,
           CLI_S(ds->n_samples), CLI_DUR(nmzci_now() - t0), loss, (unsigned long long)d->noise_seed);
    nmzci_json_int("samples", ds->n_samples);
    nmzci_json_num("loss", loss);
    nmz_dataset_free(ds);
    return 0;
}

static int is_forecast_loss(const nmz_net *net) {
    nmz_loss k = nmz_net_loss_kind(net);
    return k == NMZ_LOSS_HUBER || k == NMZ_LOSS_GAUSSIAN_NLL || k == NMZ_LOSS_HEADS;
}

int cmd_test(nmzci_state *st, int argc, char **argv) {
    nmz_dataset *ds = NULL;
    const char *spec = NULL, *out_path = NULL;
    double loss, acc, t0;
    int i, n_cls, rc = 1;
    int64_t n_out;
    int64_t batch = 0; /* --batch N: the rows (sequences) of a pass; 0 = the library's */
    int64_t cmax = 100; /* (round 6a) --confusion-max N: the most outputs a matrix is made for; 100 as on a server
                         * (here it was a fixed 20, there a fixed 100: one default for both) */
    float *y = NULL;
    nmzci_data_opts d;
    nmzci_data_defaults(&d);
    if (!need_net(st)) return 1;
    for (i = 1; i < argc; i++) {
        int r;
        if (nmzci_parse_header_opt(argv[i], &d.header)) continue;
        if (!strcmp(argv[i], "--batch")) {
            const char *v = nmzci_opt_value(argc, argv, &i);
            if (!v || !nmzci_parse_int(v, 1, INT64_MAX, &batch)) /* (any: the memory check bounds it; it was 1..1000000) */
                return v ? fail("--batch needs a positive number of rows (sequences) a pass, got '%s'", v) : 1;
            continue;
        }
        if (!strcmp(argv[i], "--limit")) {
            if (!nmzci_parse_limit(argc, argv, &i, &d.limit)) return 1;
            continue;
        }
        if (!strcmp(argv[i], "--confusion-max")) {
            const char *v = nmzci_opt_value(argc, argv, &i);
            if (!v || !nmzci_parse_int(v, 2, INT_MAX, &cmax)) /* (the classes' names are read by an int) */
                return v ? fail("--confusion-max takes a number of outputs, 2 or more, got '%s'", v) : 1;
            continue;
        }
        if (!strcmp(argv[i], "--out")) {
            if (!(out_path = nmzci_opt_value(argc, argv, &i))) return 1;
            continue;
        }
        if (!strcmp(argv[i], "--seed")) { /* --noise's */
            const char *v = nmzci_opt_value(argc, argv, &i);
            if (!v || !nmzci_parse_u64(v, &d.noise_seed)) return v ? fail("--seed needs a whole number >= 0, got '%s'", v) : 1;
            continue;
        }
        if (nmzci_is_option(argv[i])) {
            if ((r = nmzci_data_option(argc, argv, &i, &d)) < 0) return 1;
            if (r) continue;
            return fail("unknown option '%s' for test", argv[i]);
        }
        if (spec) return fail("test takes one dataset; unexpected '%s'", argv[i]);
        spec = argv[i];
    }
    if (!spec)
        return fail("usage: test DATA [--limit N] [--batch N] [--out FILE.csv]   DATA = FILE.csv, FILE.nmzd, mnist (= test "
                    "set), or an IDX file%s", NULL);
    if (nmz_net_diffusion(st->net, NULL)) return test_diffusion(st, spec, &d, batch, out_path != NULL);
    if (nmz_net_image_output(st->net, NULL, NULL, NULL)) return test_images(st, spec, &d, batch, out_path != NULL);
    if (nmzci_load_data_ex(st, spec, 1, &d, &ds)) return 1;
    t0 = nmzci_now();
    if (nmz_net_evaluate_batch(st->net, ds, batch, &loss, &acc, NULL, NULL) != NMZ_OK) {
        nmz_dataset_free(ds);
        return lib_fail("test");
    }
    nmzci_printf("Tested on %s: %" PRId64 " sample%s (%s)\n  loss %.6g   ", spec, ds->n_samples, CLI_S(ds->n_samples), CLI_DUR(nmzci_now() - t0),
           loss);
    if (nmz_net_loss_kind(st->net) == NMZ_LOSS_CROSS_ENTROPY && ds->time_steps)
        nmzci_printf("perplexity %.3f (per character)   ", exp(loss));
    print_acc(acc);
    nmzci_printf(ds->time_steps ? " (next character)\n" : "\n");
    nmzci_json_int("samples", ds->n_samples);
    nmzci_json_num("loss", loss);
    nmzci_json_num("accuracy", acc);
    if (nmz_net_loss_kind(st->net) == NMZ_LOSS_CROSS_ENTROPY && ds->time_steps) nmzci_json_num("perplexity", exp(loss));
    n_out = nmz_net_output_size(st->net);
    n_cls = nmz_net_class_count(st->net);
    if (nmz_net_loss_kind(st->net) == NMZ_LOSS_HEADS) { /* each head on its own: accuracy and metrics per head */
        int nh = nmz_net_loss_head_count(st->net), h;
        size_t room = nh > 0 ? (size_t)nh : 1; /* (2.3.0: a loss has any number of heads) */
        double *hl = malloc(2 * room * sizeof *hl), *ha = hl ? hl + room : NULL, L, A;
        if (hl && nmz_net_evaluate_batch(st->net, ds, batch, &L, &A, hl, ha) == NMZ_OK) {
            nmzci_json_begin_arr("heads");
            for (h = 0; h < nh; h++) {
                nmz_loss_head hd;
                nmz_net_loss_head(st->net, h, &hd);
                nmzci_printf("  head %d (%s, outputs %" PRId64 "-%" PRId64 ", weight %g): loss %.6g", h + 1,
                             nmz_head_kind_name(hd.kind), hd.first,
                       hd.first + hd.count - 1, (double)hd.weight, hl[h]);
                if (!isnan(ha[h])) nmzci_printf("   accuracy %.1f%%", 100.0 * ha[h]);
                nmzci_printf("\n");
                nmzci_json_begin_obj(NULL);
                nmzci_json_str("kind", nmz_head_kind_name(hd.kind));
                nmzci_json_int("first", hd.first);
                nmzci_json_int("count", hd.count);
                nmzci_json_float("weight", hd.weight);
                nmzci_json_num("loss", hl[h]);
                nmzci_json_num("accuracy", ha[h]);
                nmzci_json_end_obj();
            }
            nmzci_json_end_arr();
        }
        free(hl);
        { /* (every output) */
            int64_t nout = nmz_net_output_size(st->net);
            double *oa = nout > 0 ? malloc((size_t)nout * sizeof *oa) : NULL;
            int64_t no = oa ? nmz_net_output_accuracy(st->net, ds, oa, nout) : 0;
            nmzci_print_output_accuracy(spec, "output_accuracy", oa, no < nout ? no : nout);
            free(oa);
        }
    } else if (!is_forecast_loss(st->net) && n_out > 1 && n_out <= cmax && isfinite(acc) && ds->n_outputs == n_out &&
               (y = malloc(sizeof(float) * (size_t)n_out)) != NULL) {
        /* a confusion matrix for a classifier only: regression (accuracy n/a) has no classes to confuse */
        /* (n_out <= --confusion-max, an int: the classes are ints) */
        int64_t *cm = calloc((size_t)(n_out * n_out), sizeof *cm), r;
        int c;
        float *xr = malloc((size_t)ds->n_inputs * sizeof *xr + 1); /* a row (cut now from lazy windows) */
        if (cm && xr) {
            for (r = 0; r < ds->n_samples; r++) {
                if (nmz_dataset_inputs(ds, NULL, r, 1, xr) != NMZ_OK || nmz_net_predict(st->net, xr, y) != NMZ_OK) break;
                cm[nmzci_argmax(ds->y + (size_t)r * (size_t)n_out, n_out) * n_out + nmzci_argmax(y, n_out)]++;
            }
            nmzci_printf("  confusion matrix (rows = true class, columns = predicted)\n  %14s", "");
            for (c = 0; c < n_out; c++)
                nmzci_printf(" %*.10s", n_out > 8 ? 6 : 10, n_cls == n_out ? nmz_net_class_name(st->net, c) : "");
            nmzci_printf("\n");
            nmzci_json_begin_arr("confusion");
            for (r = 0; r < n_out; r++) {
                char lbl[32];
                snprintf(lbl, sizeof lbl, "%" PRId64, r + 1);
                nmzci_printf("  %14.14s", n_cls == n_out ? nmz_net_class_name(st->net, (int)r) : lbl);
                nmzci_json_begin_arr(NULL);
                for (c = 0; c < n_out; c++) {
                    nmzci_printf(" %*" PRId64, n_out > 8 ? 6 : 10, cm[r * n_out + c]);
                    nmzci_json_int(NULL, cm[r * n_out + c]);
                }
                nmzci_json_end_arr();
                nmzci_printf("\n");
            }
            nmzci_json_end_arr();
            if (n_cls == n_out) { /* the classes' names, in the order of the rows */
                nmzci_json_begin_arr("classes");
                for (c = 0; c < n_out; c++) nmzci_json_str(NULL, nmz_net_class_name(st->net, c));
                nmzci_json_end_arr();
            }
            free(xr);
        free(cm);
        }
        free(y);
        y = NULL;
    }
    if (out_path) { /* the predictions of every row, beside the targets */
        if (ds->time_steps) {
            fail("test --out is for rows of numbers, not text%s", NULL);
            goto out;
        }
        y = malloc(sizeof(float) * (size_t)ds->n_samples * (size_t)n_out + 1);
        if (!y || nmzci_predict_dataset(st->net, ds, y) != 0) {
            lib_fail("test --out");
            goto out;
        }
        if (nmzci_write_predictions(st, out_path, ds, y, 1, 1)) goto out;
        if (strcmp(out_path, "-")) nmzci_wrote_file("test", out_path); /* the rows: one line */
    }
    rc = 0;
out:
    free(y);
    nmz_dataset_free(ds);
    return rc;
}

/* predict --data FILE [--out FILE.csv] [--limit N]: every row */
int nmzci_predict_file(nmzci_state *st, int argc, char **argv) {
    const char *data = NULL, *out_path = NULL;
    nmz_dataset *ds = NULL;
    float *y = NULL;
    int i, rc = 1, header = 1;
    double t0;
    nmzci_data_opts d;
    nmzci_data_defaults(&d);
    d.inputs_only = 1;
    for (i = 1; i < argc; i++) {
        int r;
        if (!strcmp(argv[i], "--data")) {
            if (!(data = nmzci_opt_value(argc, argv, &i))) return 1;
        } else if (!strcmp(argv[i], "--out")) {
            if (!(out_path = nmzci_opt_value(argc, argv, &i))) return 1;
        } else if (!strcmp(argv[i], "--limit")) {
            if (!nmzci_parse_limit(argc, argv, &i, &d.limit)) return 1;
        } else if (!strcmp(argv[i], "--no-out-header")) {
            header = 0;
        } else if (nmzci_parse_header_opt(argv[i], &d.header)) {
            continue;
        } else if ((r = nmzci_data_option(argc, argv, &i, &d)) != 0) {
            if (r < 0) return 1;
        } else {
            return fail("unknown argument '%s' for predict --data (see `help predict`)", argv[i]);
        }
    }
    if (nmzci_load_data_ex(st, data, 1, &d, &ds)) return 1;
    if (ds->time_steps) {
        nmz_dataset_free(ds);
        return fail("predict --data is for rows of numbers; a text model generates (`generate`)%s", NULL);
    }
    t0 = nmzci_now();
    y = malloc(sizeof(float) * (size_t)ds->n_samples * (size_t)nmz_net_output_size(st->net) + 1);
    if (!y || nmzci_predict_dataset(st->net, ds, y) != 0) {
        lib_fail("predict");
        goto out;
    }
    if (nmzci_write_predictions(st, out_path ? out_path : "-", ds, y, header, 0)) goto out; /* targets: test --out */
    if (out_path && nmzci_verbose()) {
        double dt = nmzci_now() - t0;
        nmzci_printf("Predicted %" PRId64 " row%s of %s into %s (%s, %.0f rows/s)\n", ds->n_samples, CLI_S(ds->n_samples), data, out_path, CLI_DUR(dt),
               dt > 0 ? ds->n_samples / dt : 0.0);
        nmzci_json_file(out_path);
    } else if (out_path) {
        nmzci_wrote_file("predict", out_path); /* one line */
    }
    nmzci_json_int("rows", ds->n_samples);
    rc = 0;
out:
    free(y);
    nmz_dataset_free(ds);
    return rc;
}

/* read exactly n numbers from argv[*i...] (stops at an option) */
int nmzci_read_numbers(int argc, char **argv, int *i, float *out, int64_t n, const char *what) {
    int64_t k = 0;
    double d;
    while (*i < argc && !nmzci_is_option(argv[*i]) && strcmp(argv[*i], "-t")) {
        if (k >= n) return fail("too many %s values", what);
        if (!nmzci_parse_double(argv[*i], &d)) return fail("'%s' is not a number", argv[*i]);
        out[k++] = (float)d;
        (*i)++;
    }
    if (k != n) {
        nmzci_eprintf("error: expected %" PRId64 " %s value(s), got %" PRId64 "%s\n", n, what, k,
                n > 16 ? " (for images use --sample N [--data mnist:test])" : "");
        return 1;
    }
    return 0;
}
