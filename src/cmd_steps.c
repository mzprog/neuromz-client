/* cmd_steps.c — a text built one unit at a time (since 2.0.0's round 6b):
 *
 *   generate TEXT --top N     the text so far and the N most likely next units (characters or tokens), numbered,
 *                             each with its probability; the user types a number to add that unit and the list for
 *                             the next one follows; 0, the input's end (Ctrl-D) or Ctrl-C ends it, and the whole
 *                             text is printed
 *
 * and the same for a program, a call per choice (neuromz_client.h's nmzc_steps_*: NeuroMZ Lab's list to click).
 *
 * The sequence is kept as unit ids, never cut again from its text (a text cut anew may be cut otherwise, and a
 * byte-level token can be part of a character): the prime is cut once (nmz_net_tokenize, as `tokenize` cuts it; on
 * a server models.predict with the text, whose answer gives its ids), then each chosen id is appended. Here the
 * library's nmz_net_next_units gives the list, on the session's model and device; on a server models.predict with
 * the ids (capability predict-ids), the same helper there, so both give the same list. An empty prime begins with
 * the model's end of a text, as generate begins; that unit is not part of the text. */
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>

#include "ctx.h"
#include "remote.h"
#include "remote_internal.h"

#define CAP_STEPS "predict-ids" /* models.predict with ids; bytes and label in its answer (protocol 1.3) */

struct nmzc_steps;
static int stale(struct nmzc_steps *s);

struct nmzc_steps {
    nmzc_ctx *ctx;
    int remote, tokens;
    int stale;          /* the model changed since the text began (either side): every later call refused (round 6b) */
    char *model;        /* on a server: the model's name there */
    char *revision;     /* on a server: the model's stored revision its first answer gave (NULL: it gives none) */
    uint64_t serial;    /* the session's model the text began with: nmzci_state's net_serial here, remote_serial on a
                         * server */
    int *ids;           /* every id the model reads: the start (an empty prime's end of a text), the prime's, the chosen */
    int64_t n_ids, cap_ids, start;
    char *text; /* the prime and the chosen units' bytes */
    size_t len, cap;
    nmzc_unit *cand; /* the list for the next unit, the likeliest first */
    int64_t n_cand, top;
    nmzc_unit *chosen; /* the choices so far, in order, and each one's place in its list (1 = the likeliest) */
    int64_t *rank;
    int64_t count, cap_chosen;
};

/* ------------------------------------------------------------ units */

static void unit_free(nmzc_unit *u) {
    free((void *)u->label);
    free((void *)u->bytes);
    u->label = NULL;
    u->bytes = NULL;
}

static void units_free(nmzc_unit *u, int64_t n) {
    int64_t k;
    for (k = 0; u && k < n; k++) unit_free(&u[k]);
    free(u);
}

/* a copy with its own label and bytes: 0 = ok */
static int unit_copy(nmzc_unit *d, const nmzc_unit *s) {
    unsigned char *b = malloc(s->n_bytes ? s->n_bytes : 1);
    char *l = nmzci_strdup(s->label ? s->label : "");
    if (!b || !l) {
        free(b);
        free(l);
        return 1;
    }
    if (s->n_bytes) memcpy(b, s->bytes, s->n_bytes);
    *d = *s;
    d->bytes = b;
    d->label = l;
    return 0;
}

static int push_id(nmzc_steps *s, int id) {
    if (s->n_ids == s->cap_ids) {
        int64_t c = s->cap_ids ? 2 * s->cap_ids : 64;
        int *g = (size_t)c <= SIZE_MAX / sizeof *g ? realloc(s->ids, (size_t)c * sizeof *g) : NULL;
        if (!g) return 1;
        s->ids = g;
        s->cap_ids = c;
    }
    s->ids[s->n_ids++] = id;
    return 0;
}

static int put_bytes(nmzc_steps *s, const void *p, size_t n) {
    if (s->len + n + 1 > s->cap) {
        size_t c = s->cap ? s->cap : 64;
        char *g;
        while (c < s->len + n + 1) c *= 2;
        if (!(g = realloc(s->text, c))) return 1;
        s->text = g;
        s->cap = c;
    }
    if (n) memcpy(s->text + s->len, p, n);
    s->len += n;
    s->text[s->len] = '\0';
    return 0;
}

static void steps_free(nmzc_steps *s) {
    if (!s) return;
    units_free(s->cand, s->n_cand);
    units_free(s->chosen, s->count);
    free(s->rank);
    free(s->ids);
    free(s->text);
    free(s->model);
    free(s->revision);
    free(s);
}

/* ------------------------------------------------------------ the list, here and on a server */

static int list_local(nmzci_state *st, nmzc_steps *s, nmzc_unit **out, int64_t *n) {
    nmz_next_unit *nx = NULL;
    nmzc_unit *u;
    int64_t m = 0, k;
    int ascii = nmzci_print_is_ascii();
    *out = NULL;
    *n = 0;
    if (st->remote.active || !st->net || st->net_serial != s->serial)
        return stale(s);
    if (nmz_net_next_units(st->net, s->ids, s->n_ids, s->top, &nx, &m) != NMZ_OK)
        return nmzci_fail("%s", nmz_last_error()); /* (the library's sentence) */
    if (!(u = calloc((size_t)(m ? m : 1), sizeof *u))) {
        free(nx);
        return nmzci_fail("out of memory%s", "");
    }
    for (k = 0; k < m; k++) {
        size_t ln = nmz_net_unit_label_size(st->net, nx[k].id, ascii), nb = nmz_net_unit_bytes(st->net, nx[k].id, NULL, 0);
        char *l = malloc(ln ? ln : 1);
        unsigned char *b = malloc(nb ? nb : 1);
        u[k].id = nx[k].id;
        u[k].p = nx[k].p;
        u[k].label = l;
        u[k].bytes = b;
        if (!l || !b) {
            units_free(u, k + 1);
            free(nx);
            return nmzci_fail("out of memory%s", "");
        }
        nmz_net_unit_label(st->net, nx[k].id, ascii, l, ln ? ln : 1);
        u[k].n_bytes = nmz_net_unit_bytes(st->net, nx[k].id, b, nb);
    }
    free(nx);
    *out = u;
    *n = m;
    return 0;
}

/* models.predict: with the text (the first list: its answer's ids become the sequence), else with the ids */
static int list_remote(nmzci_state *st, nmzc_steps *s, const char *text, nmzc_unit **out, int64_t *n) {
    req r;
    reply rp;
    const nmzp_val *next;
    nmzc_unit *u = NULL;
    int64_t m = 0;
    size_t k;
    int ascii = nmzci_print_is_ascii();
    *out = NULL;
    *n = 0;
    if (!st->remote.active || st->remote_serial != s->serial)
        return stale(s);
    begin(&r, "models.predict");
    nmzci_keep_alive_arg(st, &r.w);
    nmzp_mw_kstr(&r.w, "name", s->model);
    if (text) {
        nmzp_mw_kstr(&r.w, "text", text);
        nmzp_mw_kbool(&r.w, "special", 1); /* (a special token's text is that token, as here: NMZ_TOKENIZE_SPECIAL) */
    } else {
        size_t nv = (size_t)s->n_ids;
        int32_t *w = nv <= SIZE_MAX / 8 ? malloc((nv ? nv : 1) * sizeof *w) : NULL;
        unsigned char *le = w ? malloc(nv ? 4 * nv : 1) : NULL;
        size_t i;
        if (!le) {
            free(w);
            nmzp_buf_free(&r.b);
            return nmzci_fail("out of memory%s", "");
        }
        for (i = 0; i < nv; i++) w[i] = (int32_t)s->ids[i];
        nmzp_i32_write(w, nv, le); /* (little-endian, PROTOCOL §4) */
        nmzci_req_size(st, &r, "the text's units", s->n_ids);
        nmzp_mw_kbin(&r.w, "ids", le, 4 * nv);
        free(w);
        free(le);
    }
    nmzci_req_size(st, &r, "--top", s->top);
    nmzp_mw_kint(&r.w, "top", s->top);
    nmzci_device_arg(st, &r.w);
    if (nmzci_remote_call(st, &r, &rp)) {
        nmzci_server_error(st, &rp); /* (the server's own words) */
        nmzci_reply_free(&rp);
        return 1;
    }
    { /* the model's stored revision: changed on the server since the text began (a new version, its vocabulary
       * edited, by anyone) is refused as a change here is */
        const nmzp_val *rv = nmzp_get(rp.v, "revision");
        char num[32], *now = NULL;
        if (rv && rv->type == NMZP_STR) now = nmzci_strdup(rv->s);
        else if (rv && rv->type == NMZP_INT) snprintf(num, sizeof num, "%lld", rv->i), now = nmzci_strdup(num);
        if (now && s->revision && strcmp(now, s->revision)) {
            free(now);
            nmzci_reply_free(&rp);
            return stale(s);
        }
        if (now && !s->revision) s->revision = now;
        else free(now);
    }
    if (text) { /* the sequence the server read: the prime's units, as its tokenizer cut them */
        size_t bn = 0;
        const unsigned char *ib = nmzp_bin(nmzp_get(rp.v, "ids"), &bn);
        int64_t i, cnt = ib ? (int64_t)(bn / 4) : 0;
        int32_t *got = cnt ? malloc((size_t)cnt * sizeof *got) : NULL;
        if (!ib || (cnt && !got)) {
            free(got);
            nmzci_reply_free(&rp);
            return ib ? nmzci_fail("out of memory%s", "") : nmzci_fail("the server's answer has no ids of the text%s", "");
        }
        if (cnt) nmzp_i32_read(ib, (size_t)cnt, got);
        s->n_ids = s->start;
        for (i = 0; i < cnt; i++)
            if (push_id(s, got[i])) {
                free(got);
                nmzci_reply_free(&rp);
                return nmzci_fail("out of memory%s", "");
            }
        free(got);
    }
    next = nmzp_get(rp.v, "next");
    if (!next || next->type != NMZP_ARRAY) {
        nmzci_reply_free(&rp);
        return nmzci_fail("the server's answer has no next units%s", "");
    }
    if (!(u = calloc(next->n ? next->n : 1, sizeof *u))) {
        nmzci_reply_free(&rp);
        return nmzci_fail("out of memory%s", "");
    }
    for (k = 0; k < next->n && m < s->top; k++) {
        const nmzp_val *x = next->items[k];
        const char *t = nmzp_get_str(x, "token") ? nmzp_get_str(x, "token") : nmzp_get_str(x, "char");
        const char *lb = nmzp_get_str(x, "label");
        size_t bl = 0;
        const unsigned char *b = nmzp_bin(nmzp_get(x, "bytes"), &bl);
        long long id = -1;
        double p = 0;
        unsigned char *bc;
        if (nmzp_get_str(x, "token")) s->tokens = 1;
        if (!b && t) { /* (a server without the bytes: the unit's text) */
            b = (const unsigned char *)t;
            bl = strlen(t);
        }
        nmzp_get_int(x, "id", &id);
        nmzp_get_num(x, "p", &p);
        u[m].id = (int)id;
        u[m].p = p;
        bc = malloc(bl ? bl : 1);
        if (bc && bl) memcpy(bc, b, bl);
        u[m].bytes = bc;
        u[m].n_bytes = bc ? bl : 0;
        /* the server's label (Unicode); an ASCII output, or none given: from the bytes, as tokenize does */
        u[m].label = lb && !ascii ? nmzci_strdup(lb) : nmzci_label_bytes(b ? b : (const unsigned char *)"", b ? bl : 0);
        m++;
        if (!bc || !u[m - 1].label) {
            units_free(u, m);
            nmzci_reply_free(&rp);
            return nmzci_fail("out of memory%s", "");
        }
    }
    nmzci_reply_free(&rp);
    *out = u;
    *n = m;
    return 0;
}

/* the list for the next unit after the ids (text: a server's first, with the prime's text) */
/* the model changed since the text began: refused, now and from then on (nmzc_steps_is_stale) */
static int stale(nmzc_steps *s) {
    s->stale = 1;
    return nmzci_fail("the session's model is no longer the one this text began with: begin it again%s", "");
}

static int refresh(nmzci_state *st, nmzc_steps *s, const char *text) {
    nmzc_unit *u = NULL;
    int64_t n = 0;
    if (s->stale) return stale(s); /* (begun on another model: no list of this one's is asked) */
    if (s->remote ? list_remote(st, s, text, &u, &n) : list_local(st, s, &u, &n)) return 1;
    units_free(s->cand, s->n_cand);
    s->cand = u;
    s->n_cand = n;
    return 0;
}

static int steps_begin(nmzci_state *st, const char *prime, int64_t top, nmzc_steps **out) {
    nmzc_steps *s = calloc(1, sizeof *s);
    *out = NULL;
    if (!s || put_bytes(s, prime, strlen(prime))) {
        steps_free(s);
        return nmzci_fail("out of memory%s", "");
    }
    s->ctx = CX;
    s->top = top;
    s->remote = st->remote.active;
    if (s->remote) {
        if (!nmzci_need_model(st) || nmzci_fetch_caps(st) || nmzci_need_cap(st, CAP_STEPS, "generate --top")) goto fail;
        s->serial = st->remote_serial;
        if (!(s->model = nmzci_strdup(NMZCI_S(st->remote.model)))) {
            nmzci_fail("out of memory%s", "");
            goto fail;
        }
        /* the prime as text, cut there once (an empty one: the server begins after the model's end of a text, and
         * its answer's ids are that unit's, not the text's) */
        if (refresh(st, s, prime)) goto fail;
        if (!*prime) s->start = s->n_ids;
    } else {
        nmz_unit_span *sp = NULL;
        int64_t n = 0, k;
        if (!nmzci_need_net(st)) goto fail;
        if ((!nmz_net_vocab(st->net) && !nmz_net_tokenizer(st->net)) || !nmz_net_is_sequence(st->net)) {
            nmzci_fail("generate --top needs a text model (see `new --preset names-lstm`)%s", "");
            goto fail;
        }
        if (nmzci_device_apply(st)) goto fail;
        s->serial = st->net_serial;
        s->tokens = nmz_net_tokenizer(st->net) != NULL;
        if (*prime && nmz_net_tokenize(st->net, prime, strlen(prime), NMZ_TOKENIZE_SPECIAL, &sp, &n) != NMZ_OK) {
            nmzci_fail("%s", nmz_last_error()); /* (a character the model does not know, say: the library's words) */
            goto fail;
        }
        if (n == 0) { /* (a prime the model sees nothing of, as an empty one) */
            int id = nmz_net_end_unit(st->net); /* (the model's end of a text, as generate begins: the library's) */
            if (id < 0) {
                free(sp);
                nmzci_fail("generate --top needs a text to begin with: this model has no end of a text to begin "
                           "from%s", "");
                goto fail;
            }
            s->start = 1;
            if (push_id(s, id)) {
                free(sp);
                nmzci_fail("out of memory%s", "");
                goto fail;
            }
        }
        for (k = 0; k < n; k++)
            if (push_id(s, sp[k].id)) {
                free(sp);
                nmzci_fail("out of memory%s", "");
                goto fail;
            }
        free(sp);
        if (refresh(st, s, NULL)) goto fail;
    }
    *out = s;
    return 0;
fail:
    steps_free(s);
    return 1;
}

/* the unit `id` of the list added; the list for the next one. 1 = refused or failed: nothing changed */
static int steps_choose(nmzci_state *st, nmzc_steps *s, int id) {
    int64_t k, n_ids = s->n_ids;
    size_t len = s->len;
    if (s->stale) return stale(s);
    for (k = 0; k < s->n_cand && s->cand[k].id != id; k++) {
    }
    if (k == s->n_cand) {
        char num[24];
        snprintf(num, sizeof num, "%d", id);
        return nmzci_fail("unit %s is not one of the candidates for the next unit", num);
    }
    if (s->count == s->cap_chosen) {
        int64_t c = s->cap_chosen ? 2 * s->cap_chosen : 16;
        nmzc_unit *g = realloc(s->chosen, (size_t)c * sizeof *g);
        int64_t *r;
        if (g) s->chosen = g;
        r = g ? realloc(s->rank, (size_t)c * sizeof *r) : NULL;
        if (!r) return nmzci_fail("out of memory%s", "");
        s->rank = r;
        s->cap_chosen = c;
    }
    memset(&s->chosen[s->count], 0, sizeof s->chosen[s->count]);
    if (unit_copy(&s->chosen[s->count], &s->cand[k]) || push_id(s, id) ||
        put_bytes(s, s->cand[k].bytes, s->cand[k].n_bytes)) {
        unit_free(&s->chosen[s->count]);
        s->n_ids = n_ids;
        s->len = len;
        if (s->text) s->text[len] = '\0';
        return nmzci_fail("out of memory%s", "");
    }
    s->rank[s->count++] = k + 1;
    if (refresh(st, s, NULL)) { /* as it was: the choice can be made again */
        unit_free(&s->chosen[--s->count]);
        s->n_ids = n_ids;
        s->len = len;
        s->text[len] = '\0';
        return 1;
    }
    return 0;
}

/* ------------------------------------------------------------ generate TEXT --top N */

int nmzci_has_top(int argc, char **argv) {
    int i;
    for (i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--top")) return 1;
    return 0;
}

/* the options of generate that draw a text, and the outputs it writes: none of them applies to a text chosen unit
 * by unit */
static int sampling_option(const char *a) {
    static const char *const k[] = {"--length", "--temperature", "--top-k", "--top-p", "--repetition-penalty", "--seed",
                                    "--count", "--end", "--stop", "--data", "--new-only", "--context", "--collection", "--no-cache",
                                    "--continuation", "--out", "--run", "--image", "--resize", "--steps", "--guidance",
                                    NULL};
    int i;
    for (i = 0; k[i]; i++)
        if (!strcmp(a, k[i])) return 1;
    return 0;
}

static const char *unit_word(const nmzc_steps *s, int64_t n) {
    return s->tokens ? (n == 1 ? "token" : "tokens") : (n == 1 ? "character" : "characters");
}

static int width_of(const char *s) { /* (characters of a UTF-8 label) */
    int w = 0;
    for (; *s; s++) w += ((unsigned char)*s & 0xC0) != 0x80;
    return w;
}

/* the text so far and the numbered list */
static void show_step(const nmzc_steps *s) {
    int64_t k;
    nmzci_printf("The text so far%s", s->len ? ": " : ": (nothing yet)");
    nmzci_put_text(s->text ? s->text : "", s->len);
    nmzci_printf("\n");
    for (k = 0; k < s->n_cand; k++) {
        const char *l = s->cand[k].label ? s->cand[k].label : "?";
        int w = width_of(l);
        nmzci_printf("  %4" PRId64 ". %s%*s %6.2f%%\n", k + 1, l, w < 16 ? 16 - w : 0, "", 100.0 * s->cand[k].p);
    }
    nmzci_flush(NMZC_OUT);
}

static void prompt(const nmzc_steps *s) {
    if (s->n_cand == 1) nmzci_printf("Next (1, or 0 to end): ");
    else nmzci_printf("Next (1-%" PRId64 ", or 0 to end): ", s->n_cand);
}

static void json_unit(const nmzc_unit *u, int64_t rank) {
    nmzci_json_begin_obj(NULL);
    if (rank > 0) nmzci_json_int("choice", rank);
    nmzci_json_int("id", u->id);
    nmzci_json_str("text", u->label ? u->label : "");
    nmzci_json_hex("bytes", u->bytes, u->n_bytes);
    nmzci_json_num("p", u->p);
    nmzci_json_end_obj();
}

static char *trimmed(char *line) {
    size_t n;
    while (*line == ' ' || *line == '\t') line++;
    for (n = strlen(line); n && (line[n - 1] == ' ' || line[n - 1] == '\t' || line[n - 1] == '\r'); n--) line[n - 1] = '\0';
    return line;
}

int nmzci_generate_top(nmzci_state *st, int argc, char **argv) {
    const char *prime = NULL;
    char *owned = NULL;
    int64_t top = 0, k;
    int i, rc = 0, stopped = 0, done = 0, interactive;
    nmzc_steps *s = NULL;
    if (nmzci_generate_text(argc, argv, &prime, &owned)) return 1; /* the first argument, or --file FILE */
    for (i = 1; i < argc; i++) {
        const char *a = argv[i], *val;
        if (a[0] != '-' || a[1] != '-') continue; /* the text */
        if (!strcmp(a, "--file")) {
            i++;
            continue;
        }
        if (!strcmp(a, "--escape")) { /* the text on one line: a line break as \n */
            nmzci_text_escape(1);
            continue;
        }
        if (!strcmp(a, "--top")) {
            if (!(val = nmzci_opt_value(argc, argv, &i))) goto fail;
            if (!nmzci_parse_int(val, 1, INT64_MAX, &top)) {
                nmzci_fail("--top takes any whole number of units, 1 or more, got '%s'", val);
                goto fail;
            }
            continue;
        }
        if (sampling_option(a))
            nmzci_fail_hint("%s does not apply with --top: you choose each unit of the text, none is drawn", a,
                            "generate TEXT --top N takes the text (or --file FILE) and --escape");
        else
            nmzci_fail("unknown option '%s' for generate (see `help generate`)", a);
        goto fail;
    }
    if (steps_begin(st, prime ? prime : "", top, &s)) goto fail;
    interactive = nmzci_stdin_is_tty() && !nmzci_json_enabled(); /* (a terminal: the shell's or one command's) */
    if (interactive)
        nmzci_printf("Choose the text one %s at a time: type the number of the next one; 0, Ctrl-D or Ctrl-C "
                     "ends.\n", unit_word(s, 1));
    nmzci_stoppable(NMZC_STOP_CHOICE, 1, NULL); /* Ctrl-C ends the choosing, with the text so far */
    while (!done) {
        show_step(s);
        for (;;) { /* a number: an empty line asks again, a wrong one is refused and asked again */
            char *line, *t;
            int64_t c;
            prompt(s);
            nmzci_flush(NMZC_OUT);
            line = nmzci_input_line();
            if (nmzci_stopped()) {
                if (interactive) nmzci_printf("\n");
                free(line);
                stopped = done = 1;
                break;
            }
            if (!line) { /* the input's end: the text as it is */
                nmzci_printf("\n");
                done = 1;
                break;
            }
            if (!nmzci_stdin_is_tty()) nmzci_printf("%s\n", line); /* (a script's choice: the output reads) */
            t = trimmed(line);
            if (!*t) {
                free(line);
                continue;
            }
            if (!nmzci_parse_int(t, 0, s->n_cand, &c)) {
                nmzci_flush(NMZC_OUT);
                nmzci_eprintf("'%s' is not one of the numbers: type 1 to %" PRId64 " for the next %s, or 0 to end\n", t,
                              s->n_cand, unit_word(s, 1));
                nmzci_flush(NMZC_ERR);
                free(line);
                continue;
            }
            free(line);
            if (c == 0) {
                done = 1;
                break;
            }
            if (steps_choose(st, s, s->cand[c - 1].id)) { /* (said) */
                rc = 1;
                done = 1;
            } else if (nmzci_stopped()) { /* Ctrl-C while the list was made: the choice stands */
                stopped = done = 1;
            }
            break;
        }
    }
    nmzci_stoppable(NMZC_STOP_CHOICE, 0, NULL);
    if (stopped) nmzci_gen_stopped(); /* "Stopped (Ctrl-C)"; --json: interrupted */
    nmzci_flush(NMZC_OUT);
    nmzci_printf("The text (%" PRId64 " %s chosen):\n", s->count, unit_word(s, s->count));
    nmzci_put_text(s->text ? s->text : "", s->len);
    nmzci_printf("\n");
    nmzci_json_int("top", top);
    nmzci_json_str("prime", prime ? prime : "");
    nmzci_json_strn("text", s->text ? s->text : "", s->text ? s->len : 0); /* (a NUL byte in it: \u0000) */
    nmzci_json_str("units", s->tokens ? "tokens" : "characters");
    nmzci_json_begin_arr("ids"); /* the text's units: the prime's, then the chosen */
    for (k = s->start; k < s->n_ids; k++) nmzci_json_int(NULL, s->ids[k]);
    nmzci_json_end_arr();
    nmzci_json_begin_arr("chosen");
    for (k = 0; k < s->count; k++) json_unit(&s->chosen[k], s->rank[k]);
    nmzci_json_end_arr();
    nmzci_json_begin_arr("next"); /* the list when it ended */
    for (k = 0; k < s->n_cand; k++) json_unit(&s->cand[k], 0);
    nmzci_json_end_arr();
    CX->stop_flag = 0;
    steps_free(s);
    free(owned);
    return rc;
fail:
    free(owned);
    return 1;
}

/* ------------------------------------------------------------ for a program (neuromz_client.h) */

/* a call of the context's: what it says goes into the failure (nmzc_failure_get), not out */
static void quiet_begin(void) { nmzci_capture_begin(1); }

static void quiet_end(void) {
    char *o = NULL, *e = NULL;
    nmzci_capture_end(&o, &e);
    free(o);
    free(e);
}

int nmzc_steps_start(nmzc_ctx *ctx, const char *prime, int64_t top, nmzc_steps **out) {
    int rc;
    if (out) *out = NULL;
    if (!ctx || !out) return 1;
    {
        NMZC_ENTER(ctx);
        quiet_begin();
        if (top < 1) rc = nmzci_fail("the number of candidates is 1 or more%s", "");
        else rc = steps_begin(&ctx->st, prime ? prime : "", top, out);
        quiet_end();
        NMZC_LEAVE();
    }
    return rc ? 1 : 0;
}

int nmzc_steps_choose(nmzc_steps *s, int id) {
    int rc;
    if (!s) return 1;
    {
        NMZC_ENTER(s->ctx);
        quiet_begin();
        rc = steps_choose(&s->ctx->st, s, id);
        quiet_end();
        NMZC_LEAVE();
    }
    return rc ? 1 : 0;
}

int nmzc_steps_top(nmzc_steps *s, int64_t top) {
    int rc;
    int64_t was;
    if (!s) return 1;
    {
        NMZC_ENTER(s->ctx);
        quiet_begin();
        was = s->top;
        if (top < 1) rc = nmzci_fail("the number of candidates is 1 or more%s", "");
        else {
            s->top = top;
            if ((rc = refresh(&s->ctx->st, s, NULL)) != 0) s->top = was; /* (the list as it was) */
        }
        quiet_end();
        NMZC_LEAVE();
    }
    return rc ? 1 : 0;
}

const char *nmzc_steps_text(const nmzc_steps *s, size_t *n) {
    if (n) *n = s ? s->len : 0;
    return s && s->text ? s->text : "";
}

const nmzc_unit *nmzc_steps_candidates(const nmzc_steps *s, size_t *n) {
    if (n) *n = s ? (size_t)s->n_cand : 0;
    return s ? s->cand : NULL;
}

const int *nmzc_steps_ids(const nmzc_steps *s, size_t *n) {
    if (n) *n = s ? (size_t)(s->n_ids - s->start) : 0;
    return s && s->ids ? s->ids + s->start : NULL;
}

int64_t nmzc_steps_count(const nmzc_steps *s) { return s ? s->count : 0; }

int nmzc_steps_is_stale(const nmzc_steps *s) { return s && s->stale ? 1 : 0; }

int nmzc_steps_tokens(const nmzc_steps *s) { return s ? s->tokens : 0; }

void nmzc_steps_end(nmzc_steps *s) { steps_free(s); }
