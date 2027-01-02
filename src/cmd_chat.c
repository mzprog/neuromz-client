/* cmd_chat.c — `chat`: a conversation with a text model (characters or byte-level BPE tokens), on this computer
 * or on a server (the same conversation, the same output).
 *
 * The turn format is data stored with the model: a user prefix and an agent prefix (`new ... --chat-user TEXT
 * --chat-agent TEXT`, or `set chat-user TEXT`, `set chat-agent TEXT`). Every turn the program writes the history,
 *
 *     USER first line \n AGENT first answer \n
 *     USER this line \n AGENT
 *
 * and the model continues with its length and temperature. Its answer ends at the model's end text, at the next
 * user prefix (cut there), or after the length. An answer is followed by a newline in the history unless it ends
 * with one or the user prefix starts with one. The history keeps the newest turns that fit the context window
 * with room for the answer; older turns are dropped (and said so).
 *
 * The answer is printed as it is generated. A generation session keeps the model's attention cache between
 * turns (here, or on the server: chat.open, chat.turn, chat.close), so a turn encodes only the text that is new
 * since the last one. */
#include "client.h"
#include "ctx.h"
#include "remote.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

typedef struct turn {
    char *user, *agent;
    size_t n_user, n_agent; /* their bytes (round 6c): an answer may hold a zero byte (a byte-level model's 0x00) */
} turn;

typedef struct format {
    const char *user, *agent; /* the model's prefixes */
} format;

static void turns_free(turn *t, int n) {
    int i;
    for (i = 0; i < n; i++) {
        free(t[i].user);
        free(t[i].agent);
    }
}

/* the newline after an answer of n bytes, unless the answer or the next user prefix brings one */
static const char *after_answer(const format *f, const char *answer, size_t n) {
    return (n && answer[n - 1] == '\n') || f->user[0] == '\n' ? "" : "\n";
}

static void put(char *p, size_t *at, const char *s, size_t n) {
    memcpy(p + *at, s, n);
    *at += n;
}

/* the prompt for turns[from..n) and the new line: *len its bytes (round 6c: built with lengths, so that a zero byte
 * in an answer stays in the history; it was snprintf's %s, which cut the history there) */
static char *build_prompt(const format *f, const turn *t, int from, int n, const char *line, size_t *len) {
    size_t nu = strlen(f->user), na = strlen(f->agent), room = nu + strlen(line) + na + 2, at = 0;
    int i;
    char *p;
    for (i = from; i < n; i++) room += nu + t[i].n_user + na + t[i].n_agent + 2;
    if (!(p = malloc(room + 1))) return NULL;
    for (i = from; i < n; i++) {
        const char *nl = after_answer(f, t[i].agent, t[i].n_agent);
        put(p, &at, f->user, nu);
        put(p, &at, t[i].user, t[i].n_user);
        put(p, &at, "\n", 1);
        put(p, &at, f->agent, na);
        put(p, &at, t[i].agent, t[i].n_agent);
        put(p, &at, nl, strlen(nl));
    }
    put(p, &at, f->user, nu);
    put(p, &at, line, strlen(line));
    put(p, &at, "\n", 1);
    put(p, &at, f->agent, na);
    p[at] = '\0';
    *len = at;
    return p;
}

/* the prompt's length in the model's units: BPE tokens, or characters (of its n bytes) */
static size_t count_units(const nmz_bpe *b, const char *s, size_t len);
size_t nmzci_count_units(const nmz_net *net, const char *s, size_t len) {
    return count_units(net ? nmz_net_tokenizer(net) : NULL, s, len);
}

static size_t count_units(const nmz_bpe *b, const char *s, size_t len) {
    int *ids = NULL;
    size_t n = 0, i;
    if (!b) {
        for (i = 0; i < len; i++) n += ((unsigned char)s[i] & 0xC0) != 0x80; /* UTF-8 characters */
        return n;
    }
    if (nmz_bpe_encode(b, s, len, 1, &ids, &n) != NMZ_OK) return (size_t)-1;
    free(ids);
    return n;
}

static int append(char **p, size_t *len, size_t *cap, const char *s, size_t n) {
    if (*len + n + 1 > *cap) {
        size_t c = *cap ? *cap : 64;
        char *q;
        while (c < *len + n + 1) c *= 2;
        if (!(q = realloc(*p, c))) return 1;
        *p = q;
        *cap = c;
    }
    memcpy(*p + *len, s, n);
    *len += n;
    (*p)[*len] = '\0';
    return 0;
}

int nmzci_chat_piece(void *user, const char *p, size_t n) {
    nmzci_answer *a = (nmzci_answer *)user;
    size_t i;
    for (i = 0; i < n && !a->oom; i++) {
        char c = p[i];
        int space = c == ' ' || c == '\n' || c == '\r';
        if (!a->started && (c == ' ' || c == '\n')) continue;
        a->started = 1;
        if (space) {
            a->oom = append(&a->held, &a->n_held, &a->cap_held, &c, 1);
            continue;
        }
        if (a->n_held) {
            nmzci_fwrite_out(a->held, 1, a->n_held);
            a->oom = append(&a->text, &a->len, &a->cap, a->held, a->n_held);
            a->n_held = 0;
        }
        nmzci_putchar(c);
        a->oom |= append(&a->text, &a->len, &a->cap, &c, 1);
    }
    nmzci_flush(NMZC_OUT);
    return a->oom; /* out of memory: the generation stops */
}

int cmd_chat(nmzci_state *st, int argc, char **argv) {
    nmz_gen_opts g;
    const char *stops[1];
    const nmz_bpe *b;
    format f;
    turn *t = NULL;
    int n = 0, cap = 0, i, n_say = 0, rc = 0, turned = 0, remote = st->remote.active;
    int64_t ctx;
    const char **say = NULL;
    uint64_t seed = 1;
    int64_t v;
    double d;
    char *sid = NULL; /* a server's chat session (whole: it is opaque; it was sid[40]) */
    nmzci_rag rag;    /* --collection NAME (6d: --context NAME): each line's nearest items before it, in the model's layout */
    if (nmzci_rag_take(&argc, argv, &rag)) return 1;
    if (rag.collection && remote && nmzci_need_collections(st, "chat --collection")) return 1;
    if (!nmzci_need_net(st)) return 1; /* on a server: the model's structure, fetched (its format, tokenizer) */
    b = nmz_net_tokenizer(st->net);
    if ((!b && !nmz_net_vocab(st->net)) || !nmz_net_is_sequence(st->net))
        return nmzci_fail("chat needs a text model (new text ..., or an imported model)%s", NULL);
    if (nmz_net_generate_check(st->net) != NMZ_OK) return nmzci_fail("%s", nmz_last_error());
    f.user = nmz_net_chat_user(st->net);
    f.agent = nmz_net_chat_agent(st->net);
    if (!f.user || !f.agent)
        return nmzci_fail("this model has no chat format: chat writes each turn as a user prefix, your line and an agent "
                        "prefix, in the format the model was trained on. Set both, e.g.\n"
                        "       set chat-user \"User said:\\n\" chat-agent \"Agent said:\\n\"\n"
                        "       (then save; new text ... --chat-user TEXT --chat-agent TEXT sets them at creation)%s",
                        "");
    g = nmz_net_gen_opts(st->net); /* the model's length, temperature (0.7) and end, as generate's */
    g.top_k = 40;
    stops[0] = f.user; /* the next user prefix ends a turn too (cut there) */
    g.stops = stops;
    g.n_stops = 1;
    g.stop_at_end = 1;
    say = calloc((size_t)argc + 1, sizeof *say);
    if (!say) return nmzci_fail("out of memory%s", NULL);
    for (i = 1; i < argc; i++) {
        const char *a = argv[i], *val;
        if (strcmp(a, "--say") && strcmp(a, "--length") && strcmp(a, "--temperature") && strcmp(a, "--top-k") &&
            strcmp(a, "--seed")) { /* every option of chat takes a value: name an unknown one as such */
            free(say);
            if (!strcmp(a, "--context")) /* (a whole number: generate's smaller window; chat has none, as in 2.2.0) */
                return nmzci_fail_hint("chat has no --context N (generate's smaller window; chat keeps the model's "
                                       "window)%s: a collection's nearest items are --collection NAME", "",
                                       "chat --collection NAME [--k N]");
            return nmzci_fail("unknown option '%s' for chat (see `help chat`)", a);
        }
        if (!(val = nmzci_opt_value(argc, argv, &i))) {
            free(say);
            return 1;
        }
        if (!strcmp(a, "--say")) say[n_say++] = val; /* a scripted turn (repeatable): no reading from stdin */
        else if (!strcmp(a, "--length")) {
            if (!nmzci_parse_int(val, 1, INT64_MAX, &v)) rc = nmzci_fail("--length needs a positive integer, got '%s'", val);
            else g.length = v;
        } else if (!strcmp(a, "--temperature")) {
            if (!nmzci_parse_double(val, &d) || d <= 0) rc = nmzci_fail("--temperature must be > 0, got '%s'", val);
            else g.temperature = (float)d;
        } else if (!strcmp(a, "--top-k")) {
            if (!nmzci_parse_int(val, 0, INT_MAX, &v)) rc = nmzci_fail("--top-k needs an integer >= 0, got '%s'", val);
            else g.top_k = (int)v;
        } else if (!nmzci_parse_u64(val, &seed)) { /* --seed */
            rc = nmzci_fail("--seed needs a non-negative integer, got '%s'", val);
        }
        if (rc) {
            free(say);
            return rc;
        }
    }
    if (g.length <= 0) {
        free(say);
        return nmzci_fail("no output length: set length N, or chat ... --length N%s", "");
    }
    ctx = nmz_net_context_length(st->net); /* 0: no window (a recurrent model) */
    if (remote ? nmzci_remote_chat_open(st, &sid) != 0
               : !st->gen && nmz_gen_session_new(st->net, &st->gen) != NMZ_OK) {
        if (!remote) nmzci_lib_fail("chat");
        free(say);
        return 1;
    }
    if (st->interactive && !n_say) {
        nmzci_printf("Chat with the model (");
        if (ctx > 0) nmzci_printf("context %" PRId64 " %s, ", ctx, b ? "tokens" : "characters");
        nmzci_printf("temperature %g, top-k %d). /reset starts over, /quit or Ctrl-D ends.\n", (double)g.temperature, g.top_k);
    }
    for (i = 0;; i++) {
        char *line = NULL, *prompt = NULL, *said = NULL; /* said: the turn's text (the layout, with --collection) */
        size_t n_prompt = 0;
        int from = 0, failed;
        int64_t reused = 0;
        nmzci_answer a;
        if (n_say) {
            if (i >= n_say) break;
            line = nmzci_strdup(say[i]);
            nmzci_printf("%s%s\n", f.user, line ? line : ""); /* the turn as the model reads it */
        } else {
            if (st->interactive) {
                nmzci_fputs_out(f.user);
                nmzci_flush(NMZC_OUT);
            }
            if (!(line = nmzci_input_line())) break;
            if (!st->interactive) nmzci_printf("%s%s\n", f.user, line);
        }
        nmzci_flush(NMZC_OUT); /* the line before any message about it */
        if (!line) {
            rc = nmzci_fail("out of memory%s", NULL);
            break;
        }
        if (!strcmp(line, "/quit") || !strcmp(line, "/exit")) {
            free(line);
            break;
        }
        if (!strcmp(line, "/reset")) {
            turns_free(t, n);
            n = 0; /* the next prompt shares nothing with the cache: it is encoded anew */
            nmzci_printf("(a new conversation)\n");
            free(line);
            continue;
        }
        if (rag.collection) { /* the line's nearest items, fitted to the window first; the history makes room */
            size_t fixed = nmzci_count_units(st->net, f.user, strlen(f.user)) + nmzci_count_units(st->net, f.agent, strlen(f.agent));
            int built = !nmzci_rag_build(st, &rag, st->net, line, strlen(line), g.length,
                                         fixed == (size_t)-1 ? 0 : (int64_t)fixed + 1, 1);
            if (!built || !(said = nmzci_strdup(rag.prompt))) {
                if (built) nmzci_fail("out of memory%s", NULL);
                free(line);
                rc = 1; /* said; the next line goes on */
                continue;
            }
        }
        /* the newest turns that leave room for the answer in the context window
         * (a third of the window at most: answers longer than that slide the window) */
        for (;;) {
            size_t nu, room = (size_t)(g.length < ctx / 3 ? g.length : ctx / 3);
            free(prompt);
            if (!(prompt = build_prompt(&f, t, from, n, said ? said : line, &n_prompt))) break;
            nu = count_units(b, prompt, n_prompt);
            if (ctx <= 0 || nu == (size_t)-1 || nu + room <= (size_t)ctx || from >= n) break;
            from++;
        }
        if (!prompt) {
            free(line);
            free(said);
            rc = nmzci_fail("out of memory%s", NULL);
            break;
        }
        if (from > 0) nmzci_printf("(the %d oldest turn%s no longer fit the context window: dropped)\n", from, from > 1 ? "s" : "");
        if (ctx > 0 && count_units(b, prompt, n_prompt) >= (size_t)ctx) {
            nmzci_eprintf("error: this line alone does not fit the context window (%" PRId64 " %s)\n", ctx,
                    b ? "tokens" : "characters");
            free(prompt);
            free(line);
            free(said);
            rc = 1;
            continue;
        }
        g.prime = prompt;
        g.prime_n = n_prompt; /* (its bytes: a zero byte of an answer is part of it) */
        g.seed = seed + (uint64_t)i;
        if (ctx > 0) g.context = ctx;
        memset(&a, 0, sizeof a);
        nmzci_fputs_out(f.agent); /* the answer follows as it is generated */
        nmzci_flush(NMZC_OUT);
        nmzci_turn(1, 0);
        if (remote) {
            failed = nmzci_remote_chat_turn(st, sid, &g, &a, &reused);
        } else {
            char *out = NULL;
            g.on_text = nmzci_chat_piece;
            g.user = &a;
            failed = nmz_gen_session_generate(st->gen, &g, &out, NULL) != NMZ_OK;
            free(out);
            reused = nmz_gen_session_reused(st->gen);
            if (failed) { /* a character the model does not know, say */
                nmzci_turn(0, 1);
                nmzci_printf("\n");
                nmzci_flush(NMZC_OUT); /* the answer's line ends before the message */
                nmzci_lib_fail("chat");
            }
        }
        free(a.held);
        if (failed || a.oom) {
            if (remote || !failed) nmzci_turn(0, 1);
            if (!failed) nmzci_fail("out of memory%s", NULL);
            free(a.text);
            free(prompt);
            free(line);
            free(said);
            rc = 1; /* the error is said; the next prompt goes on */
            continue;
        }
        nmzci_turn(0, 0);
        nmzci_printf("\n");
        nmzci_flush(NMZC_OUT);
        if (!a.text) a.text = nmzci_strdup("");
        nmzci_timing("chat: %" PRId64 " positions of the prompt from the session's cache", reused);
        if (!turned) nmzci_json_begin_arr("turns"); /* --json: {user, agent, cached} per turn */
        nmzci_json_begin_obj(NULL);
        nmzci_json_str("user", line);
        nmzci_json_strn("agent", a.text ? a.text : "", a.text ? a.len : 0); /* (its bytes: a NUL is \u0000) */
        nmzci_json_int("cached", reused);
        if (rag.collection) nmzci_rag_json(&rag); /* the items this turn read */
        nmzci_json_end_obj();
        turned = 1;
        if (from > 0) { /* forget what no longer fits */
            turns_free(t, from);
            memmove(t, t + from, (size_t)(n - from) * sizeof *t);
            n -= from;
        }
        if (n == cap) {
            int c2 = cap ? cap * 2 : 8;
            turn *p = realloc(t, (size_t)c2 * sizeof *t);
            if (!p) {
                free(prompt);
                free(line);
                free(said);
                free(a.text);
                rc = nmzci_fail("out of memory%s", NULL);
                break;
            }
            t = p;
            cap = c2;
        }
        if (said) { /* the history keeps the turn as the model read it, its context too */
            free(line);
            line = said;
        }
        t[n].user = line;
        t[n].n_user = strlen(line);
        t[n].agent = a.text;
        t[n].n_agent = a.text ? a.len : 0;
        n++;
        free(prompt);
    }
    if (turned) nmzci_json_end_arr();
    if (remote) nmzci_remote_chat_close(st, sid);
    free(sid);
    turns_free(t, n);
    free(t);
    free(say);
    nmzci_rag_free(&rag);
    return rc;
}
