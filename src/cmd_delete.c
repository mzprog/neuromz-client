/* cmd_delete.c — the deletes of a server's models, versions and datasets (since 2.0.0's round 5e):
 *
 *   models delete [--latest] NAME... [--dry-run] [--yes]
 *   datasets delete NAME|PREFIX*... [--dry-run] [--yes]
 *   datasets delete -m MODEL... [--dry-run] [--yes]
 *   datasets truncate [--dry-run] [--yes]
 *
 * Each lists what it will delete, with its listed size and the space the delete really frees (the server's own
 * figures: capabilities delete-preview and datasets-delete-many), then asks y/n on a terminal. --yes deletes without
 * asking; with no one to ask (no terminal, --json) it refuses without --yes, saying so. --dry-run lists and deletes
 * nothing (with --json the list as data: what a program such as NeuroMZ Lab shows in a dialog of its own before it
 * runs the command with --yes). Against an older server: a plain name is deleted as before, its listed size shown
 * with a note that the server cannot tell the space really freed; patterns, -m and truncate say which capability the
 * server lacks. The server's texts (its reasons, its notes, its errors) are shown as it wrote them. */
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>

#include "ctx.h"
#include "remote.h"
#include "remote_internal.h"

#define CAP_PREVIEW "delete-preview"     /* models.delete dry_run, listed, freed, kept */
#define CAP_MANY "datasets-delete-many" /* datasets.delete names, models, dry_run; datasets.truncate */

static const char *str_or(const nmzp_val *m, const char *k, const char *def) {
    const char *s = nmzp_get_str(m, k);
    return s ? s : def;
}

static long long int_or(const nmzp_val *m, const char *k, long long def) {
    long long v;
    return nmzp_get_int(m, k, &v) ? v : def;
}

static size_t count_of(const nmzp_val *a) { return a && a->type == NMZP_ARRAY ? a->n : 0; }

/* bytes for people: 858 B, 1.4 KiB, 2.3 MiB, 1.42 GiB; a negative count (a --latest delete may free less than
 * nothing: the version's copy that replaces the model is larger) with its sign */
static const char *fmt_bytes(long long b, char *out, size_t n) {
    const char *sign = b < 0 ? "-" : "";
    long long a = b < 0 ? -b : b;
    if (a < 1024) snprintf(out, n, "%s%lld B", sign, a);
    else if (a < 1048576) snprintf(out, n, "%s%.1f KiB", sign, (double)a / 1024.0);
    else if (a < 1073741824LL) snprintf(out, n, "%s%.1f MiB", sign, (double)a / 1048576.0);
    else snprintf(out, n, "%s%.2f GiB", sign, (double)a / 1073741824.0);
    return out;
}

/* --flag out of argv (anywhere after the subcommand): 1 = it was there */
static int take_flag(int *argc, char **argv, const char *flag) {
    int i, k, found = 0;
    for (i = 2; i < *argc;) {
        if (strcmp(argv[i], flag)) {
            i++;
            continue;
        }
        for (k = i; k + 1 < *argc; k++) argv[k] = argv[k + 1];
        (*argc)--;
        found = 1;
    }
    return found;
}

/* an array of strings as "a, b, c" (malloc'd; NULL: none, or out of memory) */
static char *joined(const nmzp_val *a) {
    size_t i, n = 1;
    char *s;
    if (!a || !a->n) return NULL;
    for (i = 0; i < a->n; i++) n += strlen(nmzp_str(a->items[i]) ? nmzp_str(a->items[i]) : "?") + 2;
    if (!(s = malloc(n))) return NULL;
    s[0] = '\0';
    for (i = 0; i < a->n; i++) {
        if (i) strcat(s, ", ");
        strcat(s, nmzp_str(a->items[i]) ? nmzp_str(a->items[i]) : "?");
    }
    return s;
}

/* the jobs of a warning, for people: "job j5", "jobs j5, j6", or, of more, "100 jobs (j69 ... j168; --verbose names
 * them)" (a plan's stages are many); --verbose: every one. Malloc'd */
static char *jobs_words(const nmzp_val *a) {
    size_t n = count_of(a);
    char *all;
    if (n <= 2 || nmzci_verbose()) {
        char *w;
        all = joined(a);
        w = nmzci_aprintf("%s %s", n == 1 ? "job" : "jobs", NMZCI_S(all));
        free(all);
        return w;
    }
    return nmzci_aprintf("%zu jobs (%s ... %s; --verbose names them)", n, NMZCI_S(nmzp_str(a->items[0])),
                         NMZCI_S(nmzp_str(a->items[n - 1])));
}

/* the server's "kept": each file that stays, its bytes and why (the server's sentence, as written) */
static void print_kept(const nmzp_val *kept) {
    size_t i;
    char b[32];
    for (i = 0; i < count_of(kept); i++)
        nmzci_printf("  stays: %s (%s): %s\n", str_or(kept->items[i], "what", "?"),
                     fmt_bytes(int_or(kept->items[i], "bytes", 0), b, sizeof b), str_or(kept->items[i], "why", "?"));
}

/* the question after the list: 0 = delete; 1 = not (said). n: the things listed; what: "models delete" */
static int ask(size_t n, const char *what, int yes) {
    char *q;
    int a;
    if (yes) return 0;
    if (!(q = n == 1 ? nmzci_aprintf("Delete it? [y/N] ") : nmzci_aprintf("Delete these %zu? [y/N] ", n)))
        return nmzci_fail("out of memory%s", "");
    a = nmzci_confirm(q);
    free(q);
    if (a > 0) return 0;
    if (a == 0) return nmzci_fail("nothing deleted (the answer was not yes)%s", "");
    return nmzci_fail_hint(nmzci_json_enabled() ? "%s asks before it deletes, and with --json it cannot ask: nothing deleted"
                                                : "%s asks before it deletes, and there is no terminal to ask on: nothing "
                                                  "deleted",
                           what, "--yes deletes without asking; --dry-run lists what it would delete");
}

/* the note of a server without the preview (malloc'd; NULL: out of memory, said) */
static char *note_unknown(nmzci_state *st, const char *cap) {
    char *n = nmzci_aprintf("%s runs %s, which cannot tell how much space a delete really frees (no capability %s): "
                            "the sizes are those it lists",
                            nmzci_remote_where(st), nmzci_server_build(st), cap);
    if (!n) nmzci_fail("out of memory%s", "");
    return n;
}

/* ---------------------------------------------- what an older server lists */

typedef struct listed_item {
    char *name;
    const char *kind; /* "model", "version", "dataset" */
    long long size;
} listed_item;

typedef struct listing {
    listed_item *it;
    size_t n, cap;
} listing;

static void listing_free(listing *l) {
    size_t i;
    for (i = 0; i < l->n; i++) free(l->it[i].name);
    free(l->it);
    memset(l, 0, sizeof *l);
}

static int listing_add(listing *l, const char *name, const char *kind, long long size) {
    size_t i;
    for (i = 0; i < l->n; i++)
        if (!strcmp(l->it[i].name, name)) return 0; /* (once) */
    if (l->n == l->cap) {
        size_t cap = l->cap ? l->cap * 2 : 8;
        listed_item *g = realloc(l->it, cap * sizeof *g);
        if (!g) return nmzci_fail("out of memory%s", "");
        l->it = g;
        l->cap = cap;
    }
    if (!(l->it[l->n].name = nmzci_strdup(name))) return nmzci_fail("out of memory%s", "");
    l->it[l->n].kind = kind;
    l->it[l->n].size = size;
    l->n++;
    return 0;
}

/* the names' items from the server's listing (models.list, datasets.list): a model with its saved versions
 * (NAME@*), unless latest (the current model alone) or a version's name. A name it does not list: the server's own
 * answer to describing it (its error said, ok[i] = 0), else its size. 0 = ok, 1 = the listing failed (said) */
static int list_names(nmzci_state *st, int models, int latest, int n, char **names, listing *l, int *ok) {
    nmzci_pages all;
    reply fail;
    int i;
    if (nmzci_remote_list(st, models ? "models.list" : "datasets.list", NULL, NULL, &all, &fail)) {
        int r = nmzci_server_error(st, &fail);
        nmzci_reply_free(&fail);
        return r;
    }
    for (i = 0; i < n; i++) {
        const char *name = names[i];
        size_t k, len = strlen(name);
        int found = 0, whole = models && !latest && !strchr(name, '@');
        ok[i] = 1;
        for (k = 0; k < all.count; k++) {
            const char *it = nmzp_get_str(all.items[k], "name");
            if (!it || (strcmp(it, name) && !(whole && !strncmp(it, name, len) && it[len] == '@'))) continue;
            found |= !strcmp(it, name);
            const char *kind = !models ? "dataset" : strchr(it, '@') ? "version" : latest ? "latest" : "model";
            if (listing_add(l, it, kind, int_or(all.items[k], "size", 0))) {
                nmzci_pages_free(&all);
                return 1;
            }
        }
        if (!found) { /* not listed: the server says why (or it is there after all) */
            req r;
            reply rp;
            int bad;
            begin(&r, models ? "models.describe" : "datasets.describe");
            nmzp_mw_kstr(&r.w, "name", name);
            if (nmzci_remote_call(st, &r, &rp)) {
                nmzci_server_error(st, &rp);
                nmzci_reply_free(&rp);
                ok[i] = 0;
                continue;
            }
            bad = listing_add(l, name, !models ? "dataset" : strchr(name, '@') ? "version" : latest ? "latest" : "model",
                              int_or(rp.v, "size", 0));
            nmzci_reply_free(&rp);
            if (bad) {
                nmzci_pages_free(&all);
                return 1;
            }
        }
    }
    nmzci_pages_free(&all);
    return 0;
}

/* the listing as text and --json (items, listed, freed null, freed_known false, note) */
static void listing_print(nmzci_state *st, const listing *l, const char *head, const char *note) {
    size_t i;
    long long total = 0;
    char a[32];
    for (i = 0; i < l->n; i++) total += l->it[i].size;
    nmzci_printf("%s in %s on %s: %zu, %s listed\n", head, nmzci_remote_project(st), nmzci_remote_where(st), l->n,
                 fmt_bytes(total, a, sizeof a));
    for (i = 0; i < l->n; i++)
        nmzci_printf("  %-8s %-40s %10s\n", l->it[i].kind, l->it[i].name, fmt_bytes(l->it[i].size, a, sizeof a));
    nmzci_printf("note: %s\n", note);
    nmzci_json_begin_arr("items");
    for (i = 0; i < l->n; i++) {
        nmzci_json_begin_obj(NULL);
        nmzci_json_str("name", l->it[i].name);
        nmzci_json_str("kind", l->it[i].kind);
        nmzci_json_int("size", l->it[i].size);
        nmzci_json_null("freed");
        nmzci_json_end_obj();
    }
    nmzci_json_end_arr();
    nmzci_json_int("listed", total);
    nmzci_json_null("freed");
    nmzci_json_bool("freed_known", 0);
    nmzci_json_str("note", note);
}

/* ---------------------------------------------- models delete */

/* one models.delete: its answer into rp (0), or the server's error said (1, rp empty) */
static int model_call(nmzci_state *st, const char *name, int latest, int dry, reply *rp) {
    req r;
    begin(&r, "models.delete");
    nmzp_mw_kstr(&r.w, "name", name);
    if (latest) nmzp_mw_kbool(&r.w, "latest", 1);
    if (dry) nmzp_mw_kbool(&r.w, "dry_run", 1);
    if (nmzci_remote_call(st, &r, rp)) {
        int rc = nmzci_server_error(st, rp);
        nmzci_reply_free(rp);
        memset(rp, 0, sizeof *rp);
        return rc;
    }
    return 0;
}

/* a deleted model's lines, as before round 5e (with delete-preview: what it freed, after them) */
static void model_done(nmzci_state *st, const char *name, const nmzp_val *v, int preview) {
    const nmzp_val *d = nmzp_get(v, "deleted");
    const char *from = nmzp_get_str(v, "restored_from");
    char a[32], b[32];
    if (from) {
        nmzci_printf("Model %s now continues from %s (the version stays).\n", name, from);
    } else if (d && d->n > 1) {
        size_t k;
        nmzci_printf("Deleted model %s and its %u saved version%s in %s.\n", name, (unsigned)(d->n - 1), d->n == 2 ? "" : "s",
                     nmzci_remote_project(st));
        for (k = 0; k < d->n && nmzci_verbose(); k++)
            if (nmzp_str(d->items[k]) && strcmp(nmzp_str(d->items[k]), name)) nmzci_printf("  %s\n", nmzp_str(d->items[k]));
    } else {
        nmzci_printf("Deleted model %s in %s.\n", name, nmzci_remote_project(st));
    }
    if (preview) {
        nmzci_printf("  freed %s (%s listed)\n", fmt_bytes(int_or(v, "freed", 0), a, sizeof a),
                     fmt_bytes(int_or(v, "listed", 0), b, sizeof b));
        print_kept(nmzp_get(v, "kept"));
    }
    if (!from && !strcmp(name, NMZCI_S(st->remote.model))) {
        free(st->remote.model);
        st->remote.model = NULL;
        st->remote_serial++;
    }
}

static const char *model_kind(const char *name, const nmzp_val *v) {
    return nmzp_get_str(v, "restored_from") ? "latest" : strchr(name, '@') ? "version" : "model";
}

/* --json's items of a models delete with delete-preview: each name's answer; listed, freed in all */
static void model_items(char **names, const reply *ans, int n) {
    int i;
    long long listed = 0, freed = 0;
    nmzci_json_begin_arr("items");
    for (i = 0; i < n; i++) {
        const nmzp_val *v = ans[i].v;
        if (!v) continue;
        listed += int_or(v, "listed", 0);
        freed += int_or(v, "freed", 0);
        nmzci_json_begin_obj(NULL);
        nmzci_json_str("name", names[i]);
        nmzci_json_str("kind", model_kind(names[i], v));
        nmzci_remote_json_val("deleted", nmzp_get(v, "deleted"));
        if (nmzp_get_str(v, "restored_from")) nmzci_json_str("restored_from", nmzp_get_str(v, "restored_from"));
        nmzci_json_int("size", int_or(v, "listed", 0));
        nmzci_json_int("freed", int_or(v, "freed", 0));
        nmzci_remote_json_val("kept", nmzp_get(v, "kept"));
        if (nmzp_get_str(v, "blocked_by")) nmzci_json_str("blocked_by", nmzp_get_str(v, "blocked_by"));
        nmzci_json_end_obj();
    }
    nmzci_json_end_arr();
    nmzci_json_int("listed", listed);
    nmzci_json_int("freed", freed);
    nmzci_json_bool("freed_known", 1);
}

/* the list of a dry run (delete-preview): each name, what it takes with it, its listed size and what it frees; the
 * names it has */
static size_t model_preview_print(nmzci_state *st, char **names, const reply *ans, int n, const char *head) {
    int i;
    size_t count = 0;
    long long listed = 0, freed = 0;
    char a[32], b[32];
    for (i = 0; i < n; i++)
        if (ans[i].v) {
            listed += int_or(ans[i].v, "listed", 0);
            freed += int_or(ans[i].v, "freed", 0);
            count++;
        }
    if (!count) return 0;
    nmzci_printf("%s in %s on %s: %zu, %s listed, frees %s\n", head, nmzci_remote_project(st), nmzci_remote_where(st), count,
                 fmt_bytes(listed, a, sizeof a), fmt_bytes(freed, b, sizeof b));
    for (i = 0; i < n; i++) {
        const nmzp_val *v = ans[i].v, *d = v ? nmzp_get(v, "deleted") : NULL;
        const char *from = v ? nmzp_get_str(v, "restored_from") : NULL;
        if (!v) continue;
        nmzci_printf("  %-8s %-40s %10s   frees %s\n", model_kind(names[i], v), names[i],
                     fmt_bytes(int_or(v, "listed", 0), a, sizeof a), fmt_bytes(int_or(v, "freed", 0), b, sizeof b));
        if (from) {
            nmzci_printf("           (the current model only: it continues from %s, which stays)\n", from);
        } else if (d && d->n > 1) {
            size_t k;
            nmzci_printf("           with its %u saved version%s%s", (unsigned)(d->n - 1), d->n == 2 ? "" : "s",
                         nmzci_verbose() ? ":" : " (--verbose names them)");
            for (k = 0; k < d->n && nmzci_verbose(); k++)
                if (nmzp_str(d->items[k]) && strcmp(nmzp_str(d->items[k]), names[i])) nmzci_printf(" %s", nmzp_str(d->items[k]));
            nmzci_printf("\n");
        }
        print_kept(nmzp_get(v, "kept"));
        if (nmzp_get_str(v, "blocked_by")) /* (a job that uses it: the delete itself is refused while it does) */
            nmzci_printf("warning: model %s is used by job %s: the delete is refused until it ends (or it is cancelled)\n",
                         names[i], nmzp_get_str(v, "blocked_by"));
    }
    return count;
}

/* (round 6a) before the question: a job that uses a model the delete takes refuses it at once (the server would
 * refuse it), with the list above saying which; 1 = refused (said) */
static int models_blocked(char **names, const reply *ans, int n) {
    int i, nb = 0;
    const char *first = NULL, *job = NULL;
    char *m;
    for (i = 0; i < n; i++)
        if (ans[i].v && nmzp_get_str(ans[i].v, "blocked_by") && !nb++) {
            first = names[i];
            job = nmzp_get_str(ans[i].v, "blocked_by");
        }
    if (!nb) return 0;
    m = nb == 1 ? nmzci_aprintf("nothing deleted: model %s is used by job %s, so the delete is refused until the job ends",
                                first, job)
                : nmzci_aprintf("nothing deleted: %d of the models are used by jobs (above), so the delete is refused "
                                "until they end", nb);
    nmzci_fail_hint("%s", m ? m : "nothing deleted: a job uses a model above",
                    nb == 1 ? "wait for the job (`jobs wait ID`) or cancel it (`jobs cancel ID`), then delete again"
                            : "wait for the jobs (`jobs wait ID`) or cancel them (`jobs cancel ID`), then delete again");
    free(m);
    return 1;
}

/* a delete of several names that failed partway (a job came to use one meanwhile): which went, which stay (each
 * name is a request of its own, so those before it are deleted) */
static void partway(char **names, const int *failed, int n, const char *kind) {
    int i, nf = 0;
    for (i = 0; i < n; i++) nf += failed[i] != 0;
    if (!nf || n < 2) return;
    nmzci_eprintf("note: %d of %d %s%s deleted (one request each); not deleted:", n - nf, n, kind, n == 1 ? "" : "s");
    for (i = 0; i < n; i++)
        if (failed[i]) nmzci_eprintf(" %s", names[i]);
    nmzci_eprintf("\n");
    nmzci_json_begin_arr("not_deleted");
    for (i = 0; i < n; i++)
        if (failed[i]) nmzci_json_str(NULL, names[i]);
    nmzci_json_end_arr();
}

static void restored_json(char **names, const reply *ans, int n) {
    int i, any = 0;
    for (i = 0; i < n; i++)
        if (ans[i].v && nmzp_get_str(ans[i].v, "restored_from")) {
            if (!any++) nmzci_json_begin_arr("restored");
            nmzci_json_begin_obj(NULL);
            nmzci_json_str("model", names[i]);
            nmzci_json_str("from", nmzp_get_str(ans[i].v, "restored_from"));
            nmzci_json_end_obj();
        }
    if (any) nmzci_json_end_arr();
}

static int models_delete(nmzci_state *st, int n, char **names, int latest, int dry, int yes) {
    int i, rc = 0, *failed = NULL;
    reply *ans;
    if (latest && !nmzci_remote_has_cap(st, "model-delete", "models delete --latest")) return 1;
    if (nmzci_fetch_caps(st)) return 1;
    if (!(ans = calloc((size_t)n + 1, sizeof *ans))) return nmzci_fail("out of memory%s", "");
    if (nmzp_client_has(nmzci_remote_client(st), CAP_PREVIEW)) {
        size_t count;
        /* the server's dry run of every name first (what each takes, lists and frees): one it refuses, and nothing
         * is deleted (as a datasets-delete-many server checks every dataset before it deletes any) */
        for (i = 0; i < n; i++)
            if (model_call(st, names[i], latest, 1, &ans[i])) rc = 1;
        nmzci_json_bool("dry_run", dry);
        count = model_preview_print(st, names, ans, n, dry ? "Would delete" : "To delete");
        model_items(names, ans, n);
        if (dry || !count) goto out;
        if (rc) {
            if (n > 1) nmzci_fail("nothing deleted: the server refused a name above%s", "");
            goto out;
        }
        if (models_blocked(names, ans, n)) { /* (round 6a) a job uses one: refused now, not asked about */
            rc = 1;
            goto out;
        }
        if (ask(count, "models delete", yes)) {
            rc = 1;
            goto out;
        }
        if (!(failed = calloc((size_t)n + 1, sizeof *failed))) {
            rc = nmzci_fail("out of memory%s", "");
            goto out;
        }
        nmzci_json_begin_arr("deleted");
        for (i = 0; i < n; i++) {
            const nmzp_val *d;
            size_t k;
            nmzci_reply_free(&ans[i]);
            if (model_call(st, names[i], latest, 0, &ans[i])) {
                rc = failed[i] = 1;
                continue;
            }
            model_done(st, names[i], ans[i].v, 1);
            d = nmzp_get(ans[i].v, "deleted");
            for (k = 0; k < count_of(d); k++)
                if (nmzp_str(d->items[k])) nmzci_json_str(NULL, nmzp_str(d->items[k]));
        }
        nmzci_json_end_arr();
        partway(names, failed, n, "model");
        restored_json(names, ans, n);
        nmzci_json_begin_obj("done"); /* what the delete itself removed and freed */
        model_items(names, ans, n);
        nmzci_json_end_obj();
    } else { /* an older server: the listed sizes from its listing, then each name as before */
        listing l;
        int *ok = calloc((size_t)n + 1, sizeof *ok);
        char *note = note_unknown(st, CAP_PREVIEW);
        memset(&l, 0, sizeof l);
        if (!ok || !note || list_names(st, 1, latest, n, names, &l, ok)) {
            free(ok);
            free(note);
            listing_free(&l);
            rc = 1;
            goto out;
        }
        for (i = 0; i < n; i++) rc |= !ok[i];
        if (l.n) {
            nmzci_json_bool("dry_run", dry);
            listing_print(st, &l, dry ? "Would delete" : "To delete", note);
        }
        if (!rc && l.n && !dry) { /* (round 6a) a job on one: refused now, not asked about (the server's jobs list) */
            for (i = 0; i < n && !rc; i++) {
                char *job = NULL;
                reply fail;
                if (nmzci_model_busy(st, names[i], &job, &fail)) {
                    rc = nmzci_server_error(st, &fail);
                    nmzci_reply_free(&fail);
                    break;
                }
                if (job) {
                    char *m = nmzci_aprintf("nothing deleted: model %s is used by job %s, so the delete is refused until "
                                            "the job ends", names[i], job);
                    nmzci_fail_hint("%s", m ? m : "nothing deleted: a job uses a model above",
                                    "wait for the job (`jobs wait ID`) or cancel it (`jobs cancel ID`), then delete again");
                    free(m);
                    free(job);
                    rc = 1;
                }
            }
            if (rc) {
                free(ok);
                free(note);
                listing_free(&l);
                goto out;
            }
        }
        if (rc && l.n && !dry) { /* every name checked first: one refused, and nothing is deleted */
            nmzci_fail("nothing deleted: the server refused a name above%s", "");
        } else if (l.n && !dry && !ask(l.n, "models delete", yes)) {
            nmzci_json_begin_arr("deleted");
            for (i = 0; i < n; i++) {
                const nmzp_val *d;
                if (model_call(st, names[i], latest, 0, &ans[i])) {
                    rc = 1;
                    ok[i] = 0; /* (now: the names not deleted) */
                    continue;
                }
                ok[i] = 2;
                model_done(st, names[i], ans[i].v, 0);
                if ((d = nmzp_get(ans[i].v, "deleted")) != NULL) {
                    size_t k;
                    for (k = 0; k < d->n; k++)
                        if (nmzp_str(d->items[k])) nmzci_json_str(NULL, nmzp_str(d->items[k]));
                } else if (!nmzp_get_str(ans[i].v, "restored_from")) {
                    nmzci_json_str(NULL, names[i]); /* (a server without model-delete answers {}) */
                }
            }
            nmzci_json_end_arr();
            for (i = 0; i < n; i++) ok[i] = ok[i] != 2;
            partway(names, ok, n, "model");
            restored_json(names, ans, n);
        } else if (l.n && !dry) {
            rc = 1;
        }
        free(ok);
        free(note);
        listing_free(&l);
    }
out:
    for (i = 0; i < n; i++) nmzci_reply_free(&ans[i]);
    free(ans);
    free(failed);
    return rc;
}

/* ---------------------------------------------- datasets delete, datasets truncate */

/* the request of a datasets-delete-many server: names (plain or PREFIX*), or models (-m), or truncate */
static int datasets_call(nmzci_state *st, int truncate, int by_model, int n, char **names, int dry, reply *rp) {
    req r;
    int i;
    begin(&r, truncate ? "datasets.truncate" : "datasets.delete");
    if (!truncate) {
        nmzp_mw_key(&r.w, by_model ? "models" : "names");
        nmzp_mw_arr(&r.w);
        for (i = 0; i < n; i++) nmzp_mw_str(&r.w, names[i]);
        nmzp_mw_end_arr(&r.w);
    }
    if (dry) nmzp_mw_kbool(&r.w, "dry_run", 1);
    if (nmzci_remote_call(st, &r, rp)) {
        int rc = nmzci_server_error(st, rp);
        nmzci_reply_free(rp);
        memset(rp, 0, sizeof *rp);
        return rc;
    }
    return 0;
}

/* the server's answer (datasets-delete-many) as text: what it deletes (done: deleted), what only loses a link, the
 * models it could not tell about, the jobs that block it (a dry run), what stays */
static void datasets_print(nmzci_state *st, const nmzp_val *v, int dry, int done) {
    const nmzp_val *del = nmzp_get(v, "deleted"), *un = nmzp_get(v, "unlinked"), *ms = nmzp_get(v, "models");
    const nmzp_val *bl = nmzp_get(v, "blocked");
    size_t i;
    char a[32], b[32];
    if (!done)
        nmzci_printf("%s in %s on %s: %zu dataset%s, %s listed, frees %s\n", dry ? "Would delete" : "To delete",
                     nmzci_remote_project(st), nmzci_remote_where(st), count_of(del), count_of(del) == 1 ? "" : "s",
                     fmt_bytes(int_or(v, "listed", 0), a, sizeof a), fmt_bytes(int_or(v, "freed", 0), b, sizeof b));
    for (i = 0; i < count_of(del); i++) {
        const nmzp_val *d = del->items[i];
        char *pj = joined(nmzp_get(d, "parts")), *mj = joined(nmzp_get(d, "models"));
        if (done)
            nmzci_printf("Deleted dataset %s in %s", str_or(d, "name", "?"), nmzci_remote_project(st));
        else
            nmzci_printf("  dataset  %-40s %10s   frees %s", str_or(d, "name", "?"), fmt_bytes(int_or(d, "size", 0), a, sizeof a),
                         fmt_bytes(int_or(d, "freed", 0), b, sizeof b));
        if (pj || mj)
            nmzci_printf("%s(%s%s%s%s%s)", done ? " " : "   ", pj ? "with its parts " : "", pj ? pj : "", pj && mj ? "; " : "",
                         mj ? "it trained " : "", mj ? mj : "");
        nmzci_printf(done ? ".\n" : "\n");
        free(pj);
        free(mj);
    }
    for (i = 0; i < count_of(un); i++) {
        const nmzp_val *u = un->items[i];
        char *mj = joined(nmzp_get(u, "models")), *kj = joined(nmzp_get(u, "kept_for"));
        if (done)
            nmzci_printf("Kept dataset %s for %s: its link to %s is removed.\n", str_or(u, "name", "?"), NMZCI_S(kj), NMZCI_S(mj));
        else
            nmzci_printf("  kept     %-40s for %s: only its link to %s goes\n", str_or(u, "name", "?"), NMZCI_S(kj), NMZCI_S(mj));
        free(mj);
        free(kj);
    }
    for (i = 0; i < count_of(ms); i++) /* a model the server has no record of (known false): its note, as written */
        if (nmzp_get_str(ms->items[i], "note"))
            nmzci_printf("note: model %s: %s\n", str_or(ms->items[i], "name", "?"), nmzp_get_str(ms->items[i], "note"));
    for (i = 0; i < count_of(bl); i++) {
        const nmzp_val *x = bl->items[i];
        char *jj = jobs_words(nmzp_get(x, "jobs")), *bb = joined(nmzp_get(x, "batches"));
        int one = count_of(nmzp_get(x, "jobs")) == 1, nb = (int)count_of(nmzp_get(x, "batches"));
        nmzci_printf("warning: dataset %s is used by %s%s%s: the delete is refused until %s (or %s cancelled)\n",
                     str_or(x, "name", "?"), NMZCI_S(jj),
                     nb > 1 ? ", of batches " : nb ? ", of batch " : "", nb ? NMZCI_S(bb) : "", one ? "it ends" : "they end",
                     one ? "it is" : "they are");
        free(jj);
        free(bb);
    }
    { /* a truncate's dry run: every waiting or running job of the project stops it (the server's list) */
        const nmzp_val *wr = nmzp_get(v, "waiting_or_running");
        size_t nj = count_of(nmzp_get(wr, "jobs")), nb = count_of(nmzp_get(wr, "batches"));
        if (nj) {
            char *jj = jobs_words(nmzp_get(wr, "jobs")), *bb = joined(nmzp_get(wr, "batches"));
            nmzci_printf("warning: project %s has waiting or running %s%s%s: datasets truncate is refused "
                         "until %s (or %s cancelled)\n", nmzci_remote_project(st), NMZCI_S(jj),
                         nb ? (nb == 1 ? ", of batch " : ", of batches ") : "", nb ? NMZCI_S(bb) : "",
                         nj == 1 ? "it ends" : "they end", nj == 1 ? "it is" : "they are");
            free(jj);
            free(bb);
        }
    }
    if (done)
        nmzci_printf("Freed %s (%s listed).\n", fmt_bytes(int_or(v, "freed", 0), a, sizeof a),
                     fmt_bytes(int_or(v, "listed", 0), b, sizeof b));
    print_kept(nmzp_get(v, "kept"));
}

/* --json: the server's answer as it is: "items" its deleted datasets (name, size, freed, parts, models), unlinked,
 * models (-m), blocked (a dry run), listed, freed, kept; freed_known */
static void datasets_json(const nmzp_val *v) {
    nmzci_remote_json_val("items", nmzp_get(v, "deleted"));
    nmzci_remote_json_val("unlinked", nmzp_get(v, "unlinked"));
    if (nmzp_get(v, "models")) nmzci_remote_json_val("models", nmzp_get(v, "models"));
    if (nmzp_get(v, "blocked")) nmzci_remote_json_val("blocked", nmzp_get(v, "blocked"));
    if (nmzp_get(v, "waiting_or_running")) nmzci_remote_json_val("waiting_or_running", nmzp_get(v, "waiting_or_running"));
    nmzci_json_int("listed", int_or(v, "listed", 0));
    nmzci_json_int("freed", int_or(v, "freed", 0));
    nmzci_json_bool("freed_known", 1);
    nmzci_remote_json_val("kept", nmzp_get(v, "kept"));
}

/* (round 6a) before the question: the jobs that block the delete (the dry run's blocked, a truncate's
 * waiting_or_running) refuse it at once, as the server would; 1 = refused (said; the list above names them) */
static int datasets_blocked(nmzci_state *st, const nmzp_val *v, int truncate) {
    const nmzp_val *bl = nmzp_get(v, "blocked"), *wr = nmzp_get(nmzp_get(v, "waiting_or_running"), "jobs");
    size_t nb = count_of(bl);
    char *m;
    if (truncate && count_of(wr))
        m = nmzci_aprintf("nothing deleted: project %s has jobs waiting or running, so datasets truncate is refused until "
                          "they end", nmzci_remote_project(st));
    else if (nb == 1)
        m = nmzci_aprintf("nothing deleted: dataset %s is used by a job, so the delete is refused until it ends",
                          str_or(bl->items[0], "name", "?"));
    else if (nb)
        m = nmzci_aprintf("nothing deleted: %zu of the datasets are used by jobs (above), so the delete is refused until "
                          "they end", nb);
    else return 0;
    nmzci_fail_hint("%s", m ? m : "nothing deleted: a job uses a dataset above",
                    "wait for the jobs (`jobs wait ID`) or cancel them (`jobs cancel ID`), then try again");
    free(m);
    return 1;
}

/* a real delete's "deleted": the names (as before round 5e) */
static void deleted_names_json(const nmzp_val *v) {
    const nmzp_val *del = nmzp_get(v, "deleted");
    size_t k;
    nmzci_json_begin_arr("deleted");
    for (k = 0; k < count_of(del); k++)
        if (nmzp_get_str(del->items[k], "name")) nmzci_json_str(NULL, nmzp_get_str(del->items[k], "name"));
    nmzci_json_end_arr();
}

/* plain names on a server without datasets-delete-many: every name checked first (its listing), then the server's
 * one-name delete for each in turn. One that fails then (a job came to read it meanwhile) is said and the rest go on;
 * the end says which were deleted and which were not (that server deletes one at a time) */
static int datasets_old(nmzci_state *st, int n, char **names, int dry, int yes) {
    listing l;
    int i, rc = 0, *ok = calloc((size_t)n + 1, sizeof *ok), nfail = 0;
    char *note = note_unknown(st, CAP_MANY);
    memset(&l, 0, sizeof l);
    if (!ok || !note || list_names(st, 0, 0, n, names, &l, ok)) {
        rc = 1;
        goto out;
    }
    for (i = 0; i < n; i++) rc |= !ok[i]; /* (names are given once: nmzci_remote_delete) */
    if (!l.n) goto out; /* (each name's error said) */
    nmzci_json_bool("dry_run", dry);
    listing_print(st, &l, dry ? "Would delete" : "To delete", note);
    if (dry) goto out;
    if (rc) { /* every name checked first: one refused, and nothing is deleted */
        nmzci_fail("nothing deleted: the server refused a name above%s", "");
        goto out;
    }
    for (i = 0; i < n; i++) { /* (round 6a) a job reads one: refused now, not asked about (the server's jobs list) */
        char *job = NULL;
        reply fail;
        if (ok[i] != 1) continue;
        if (nmzci_dataset_busy(st, names[i], &job, &fail)) {
            rc = nmzci_server_error(st, &fail);
            nmzci_reply_free(&fail);
            goto out;
        }
        if (job) {
            char *m = nmzci_aprintf("nothing deleted: dataset %s is used by job %s, so the delete is refused until the "
                                    "job ends", names[i], job);
            nmzci_fail_hint("%s", m ? m : "nothing deleted: a job uses a dataset above",
                            "wait for the job (`jobs wait ID`) or cancel it (`jobs cancel ID`), then delete again");
            free(m);
            free(job);
            rc = 1;
            goto out;
        }
    }
    if (ask(l.n, "datasets delete", yes)) {
        rc = 1;
        goto out;
    }
    nmzci_json_begin_arr("deleted");
    for (i = 0; i < n; i++) {
        req r;
        reply rp;
        if (ok[i] != 1) continue;
        begin(&r, "datasets.delete");
        nmzp_mw_kstr(&r.w, "name", names[i]);
        if (nmzci_remote_call(st, &r, &rp)) {
            rc = nmzci_server_error(st, &rp);
            nmzci_reply_free(&rp);
            ok[i] = 3;
            nfail++;
            continue;
        }
        nmzci_printf("Deleted dataset %s in %s.\n", names[i], nmzci_remote_project(st));
        nmzci_json_str(NULL, names[i]);
        nmzci_reply_free(&rp);
    }
    nmzci_json_end_arr();
    if (nfail) { /* partway: which went, which stay */
        for (i = 0; i < n; i++) ok[i] = ok[i] == 3;
        partway(names, ok, n, "dataset");
    }
out:
    free(ok);
    free(note);
    listing_free(&l);
    return rc;
}

static int datasets_delete(nmzci_state *st, int truncate, int by_model, int n, char **names, int dry, int yes) {
    reply rp;
    int i, pattern = 0;
    const char *what = truncate ? "datasets truncate" : "datasets delete";
    for (i = 0; i < n; i++) pattern |= strchr(names[i], '*') != NULL;
    if (nmzci_fetch_caps(st)) return 1;
    if (!nmzp_client_has(nmzci_remote_client(st), CAP_MANY)) {
        if (truncate || by_model || pattern)
            return !nmzci_remote_has_cap(st, CAP_MANY, truncate ? "datasets truncate" : by_model ? "datasets delete -m MODEL"
                                                                                                  : "datasets delete PREFIX*");
        return datasets_old(st, n, names, dry, yes);
    }
    memset(&rp, 0, sizeof rp);
    { /* the server's dry run first (also with --yes, which only skips the question): what it deletes, unlinks and
       * frees; the jobs that block it */
        size_t count;
        if (datasets_call(st, truncate, by_model, n, names, 1, &rp)) return 1;
        nmzci_json_bool("dry_run", dry);
        datasets_print(st, rp.v, dry, 0);
        datasets_json(rp.v);
        count = count_of(nmzp_get(rp.v, "deleted")) + count_of(nmzp_get(rp.v, "unlinked"));
        if (!dry && datasets_blocked(st, rp.v, truncate)) { /* (round 6a) refused now, before the question */
            nmzci_reply_free(&rp);
            return 1;
        }
        nmzci_reply_free(&rp);
        if (dry) return 0;
        if (!count) {
            nmzci_printf("(nothing to delete)\n");
            return 0;
        }
        if (ask(count, what, yes)) return 1;
    }
    if (datasets_call(st, truncate, by_model, n, names, 0, &rp)) return 1;
    datasets_print(st, rp.v, 0, 1);
    deleted_names_json(rp.v);
    nmzci_json_begin_obj("done"); /* what the delete itself removed and freed */
    datasets_json(rp.v);
    nmzci_json_end_obj();
    nmzci_reply_free(&rp);
    return 0;
}

/* ---------------------------------------------- collections (round 6d) */

int nmzci_delete_ask(size_t n, const char *what, int yes) { return ask(n, what, yes); }

static int collections_call(nmzci_state *st, int n, char **names, int dry, reply *rp) {
    req r;
    int i;
    begin(&r, "collections.delete");
    nmzp_mw_key(&r.w, "names");
    nmzp_mw_arr(&r.w);
    for (i = 0; i < n; i++) nmzp_mw_str(&r.w, names[i]);
    nmzp_mw_end_arr(&r.w);
    if (dry) nmzp_mw_kbool(&r.w, "dry_run", 1);
    if (nmzci_remote_call(st, &r, rp)) {
        int rc = nmzci_server_error(st, rp);
        nmzci_reply_free(rp);
        memset(rp, 0, sizeof *rp);
        return rc;
    }
    return 0;
}

/* the server's answer as text: what it deletes (done: deleted) with its items and the space it frees, the jobs that
 * block it (a dry run: a collect job that waits or runs on it), what stays */
static void collections_print(nmzci_state *st, const nmzp_val *v, int dry, int done) {
    const nmzp_val *del = nmzp_get(v, "deleted"), *bl = nmzp_get(v, "blocked");
    size_t i;
    char a[32], b[32];
    if (!done)
        nmzci_printf("%s in %s on %s: %zu collection%s, frees %s\n", dry ? "Would delete" : "To delete",
                     nmzci_remote_project(st), nmzci_remote_where(st), count_of(del), count_of(del) == 1 ? "" : "s",
                     fmt_bytes(int_or(v, "freed", 0), b, sizeof b));
    for (i = 0; i < count_of(del); i++) {
        const nmzp_val *d = del->items[i];
        long long items = int_or(d, "items", 0);
        if (done)
            nmzci_printf("Deleted collection %s in %s (%lld item%s).\n", str_or(d, "name", "?"), nmzci_remote_project(st),
                         items, items == 1 ? "" : "s");
        else
            nmzci_printf("  collection  %-37s %10s   frees %s   (%lld item%s)\n", str_or(d, "name", "?"),
                         fmt_bytes(int_or(d, "size", 0), a, sizeof a), fmt_bytes(int_or(d, "freed", 0), b, sizeof b), items,
                         items == 1 ? "" : "s");
    }
    for (i = 0; i < count_of(bl); i++) {
        const nmzp_val *x = bl->items[i];
        char *jj = jobs_words(nmzp_get(x, "jobs"));
        int one = count_of(nmzp_get(x, "jobs")) == 1;
        nmzci_printf("warning: collection %s is written by %s: the delete is refused until %s (or %s cancelled)\n",
                     str_or(x, "name", "?"), NMZCI_S(jj), one ? "it ends" : "they end", one ? "it is" : "they are");
        free(jj);
    }
    if (done) nmzci_printf("Freed %s.\n", fmt_bytes(int_or(v, "freed", 0), a, sizeof a));
    print_kept(nmzp_get(v, "kept"));
}

static void collections_json(const nmzp_val *v) {
    nmzci_remote_json_val("items", nmzp_get(v, "deleted"));
    if (nmzp_get(v, "blocked")) nmzci_remote_json_val("blocked", nmzp_get(v, "blocked"));
    if (nmzp_get(v, "listed")) nmzci_json_int("listed", int_or(v, "listed", 0));
    nmzci_json_int("freed", int_or(v, "freed", 0));
    if (nmzp_get(v, "kept")) nmzci_remote_json_val("kept", nmzp_get(v, "kept"));
}

int nmzci_collections_delete(nmzci_state *st, int n, char **names, int dry, int yes) {
    reply rp;
    size_t count, nb;
    memset(&rp, 0, sizeof rp);
    if (collections_call(st, n, names, 1, &rp)) return 1; /* the server's dry run first (also with --yes) */
    nmzci_json_bool("dry_run", dry);
    collections_print(st, rp.v, dry, 0);
    collections_json(rp.v);
    count = count_of(nmzp_get(rp.v, "deleted"));
    nb = count_of(nmzp_get(rp.v, "blocked"));
    nmzci_reply_free(&rp);
    if (dry) return 0;
    if (nb) {
        char *m = nb == 1 ? nmzci_aprintf("nothing deleted: a collection above is written by a job, so the delete is "
                                          "refused until it ends")
                          : nmzci_aprintf("nothing deleted: %zu of the collections are written by jobs (above), so the "
                                          "delete is refused until they end", nb);
        nmzci_fail_hint("%s", m ? m : "nothing deleted: a job writes a collection above",
                        "wait for the jobs (`jobs wait ID`) or cancel them (`jobs cancel ID`), then try again");
        free(m);
        return 1;
    }
    if (!count) {
        nmzci_printf("(nothing to delete)\n");
        return 0;
    }
    if (ask(count, "collections delete", yes)) return 1;
    if (collections_call(st, n, names, 0, &rp)) return 1;
    collections_print(st, rp.v, 0, 1);
    deleted_names_json(rp.v);
    nmzci_json_begin_obj("done");
    collections_json(rp.v);
    nmzci_json_end_obj();
    nmzci_reply_free(&rp);
    return 0;
}

/* ---------------------------------------------- the commands */

#define MODELS_DELETE_USAGE "usage: models delete [--latest] NAME... [--dry-run] [--yes]"
#define DATASETS_DELETE_USAGE "usage: datasets delete NAME|PREFIX*... | datasets delete -m MODEL... [--dry-run] [--yes]"

int nmzci_remote_delete(nmzci_state *st, int argc, char **argv, int models) {
    int dry = take_flag(&argc, argv, "--dry-run"), yes = take_flag(&argc, argv, "--yes");
    int latest = models && take_flag(&argc, argv, "--latest");
    int truncate = !models && !strcmp(argv[1], "truncate");
    int by_model = 0, i, first = 2;
    if (truncate) {
        if (argc != 2) return nmzci_fail("usage: datasets truncate [--dry-run] [--yes]%s", "");
        return datasets_delete(st, 1, 0, 0, NULL, dry, yes);
    }
    if (!models)
        for (i = 2; i < argc; i++)
            if (!strcmp(argv[i], "-m") || !strcmp(argv[i], "--model")) {
                if (i != 2 || by_model)
                    return nmzci_fail("datasets delete takes dataset names, or -m MODEL... (the models whose datasets it "
                                      "deletes), not both%s", "");
                by_model = 1;
                first = 3;
            }
    if (argc <= first) return nmzci_fail(models ? MODELS_DELETE_USAGE "%s" : DATASETS_DELETE_USAGE "%s", "");
    { /* a name given twice is deleted once */
        int k, j, n = first;
        for (i = first; i < argc; i++) {
            for (k = first, j = 0; k < n && !j; k++) j = !strcmp(argv[k], argv[i]);
            if (!j) argv[n++] = argv[i];
        }
        argc = n;
    }
    if (models && !latest) { /* NAME@LABEL with NAME too: the model's delete takes the version (it was counted twice) */
        int k, j, n = first;
        for (i = first; i < argc; i++) {
            const char *at = strchr(argv[i], '@');
            for (k = first, j = 0; at && k < argc && !j; k++)
                j = k != i && !strchr(argv[k], '@') && strlen(argv[k]) == (size_t)(at - argv[i]) &&
                    !strncmp(argv[k], argv[i], (size_t)(at - argv[i]));
            if (!j) argv[n++] = argv[i];
        }
        argc = n;
    }
    for (i = first; i < argc; i++)
        if (argv[i][0] == '-') return nmzci_fail(models ? "unknown option '%s' for models delete" : "unknown option '%s' for datasets delete", argv[i]);
    if (!models && !by_model)
        for (i = first; i < argc; i++) {
            const char *star = strchr(argv[i], '*');
            if (star && (star[1] || star == argv[i]))
                return nmzci_fail_hint("'%s': a pattern is the start of a dataset's name followed by *", argv[i],
                                       "datasets delete NAME* deletes the datasets whose names start with NAME (* alone is "
                                       "refused; datasets truncate deletes every dataset)");
        }
    if (models) return models_delete(st, argc - first, argv + first, latest, dry, yes);
    return datasets_delete(st, 0, by_model, argc - first, argv + first, dry, yes);
}
