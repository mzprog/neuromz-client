/* cmd_new.c — `new`: build a network from an input shape and layer specs,
 * or from a preset (a file of these arguments), and explain every choice in one line.
 *
 * The grammar and the explanations live in the library
 * (nmz_model_new), so the program and neuromz-server
 * build the same model in the same words; this file adds what belongs to
 * the program: --device, the device line, and the note about -o. The
 * grammar is listed in `help new TYPE` and in the library's docs/FORMATS.md. */
#include "client.h"
#include "ctx.h"
#include "nmzp.h" /* nmzp_sha256_hex: the presets' hashes */

#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct new_ctx {
    nmzci_state *st;
    int reported; /* the device check printed its own error */
} new_ctx;

static void print_line(const char *line, void *user) {
    (void)user;
    if (nmzci_explain()) nmzci_printf("%s\n", line); /* the library's reasons for every choice: --explain */
}

/* a new model in two lines, locally and from a server: its layers (an activation joins the layer before it,
 * the init method left out; a long stack shortened), then parameters, loss and optimizer */
void nmzci_print_new_summary(const char *const *descs, const char *const *types, int n, long long params, const char *loss,
                           const char *train) {
    nmzp_buf line; /* (whole: it was line[1024] of items cut at 255 bytes) */
    int i, shown = 0, items = 0;
    nmzp_buf_init(&line);
    for (i = 0; i < n; i++) items += !(types[i] && !strcmp(types[i], "activation") && i > 0);
    for (i = 0; i < n; i++) {
        const char *d = descs[i] ? descs[i] : "?", *par = strstr(d, " (");
        size_t dl = par ? (size_t)(par - d) : strlen(d);
        int act = types[i] && !strcmp(types[i], "activation") && i > 0;
        if (act && !strncmp(d, "activation ", 11)) d += 11, dl -= 11;
        if (!act) {
            if (items > 10 && shown == 4) { /* first 4, ..., last 2 */
                int skip = items - 6, k;
                nmzp_buf_printf(&line, ", ... (%d more)", skip);
                for (k = i; k < n && skip > 0; k++) /* past the skipped layers and their activations */
                    if (!(types[k] && !strcmp(types[k], "activation"))) skip--;
                while (k < n && types[k] && !strcmp(types[k], "activation")) k++;
                i = k - 1;
                shown = 5;
                continue;
            }
            shown++;
        }
        nmzp_buf_printf(&line, "%s%.*s", act ? " " : line.len ? ", " : "", (int)(dl < INT_MAX ? dl : INT_MAX), d);
    }
    if (!nmzci_explain()) nmzci_printf("Network: %s\n", line.oom ? "(out of memory)" : line.data ? line.data : "");
    nmzp_buf_free(&line); /* --explain: the library's lines say it all */
    {
        const char *t = train ? train : "", *comma = strchr(t, ','), *par = strstr(t, " (");
        size_t ol = strlen(t);
        if (comma && (size_t)(comma - t) < ol) ol = (size_t)(comma - t);
        if (par && (size_t)(par - t) < ol) ol = (size_t)(par - t);
        if (ol > INT_MAX) ol = INT_MAX; /* the optimizer and its rate: "adam lr 0.001" (whole: it was opt[128]) */
        if (!nmzci_explain())
            nmzci_printf("%lld parameters, loss %s%s%.*s\n", params, loss ? loss : "?", ol ? ", " : "", (int)ol, t);
    }
    nmzci_json_int("params", params);
    nmzci_json_str("loss", loss);
    nmzci_json_begin_arr("layers");
    for (i = 0; i < n; i++) nmzci_json_str(NULL, descs[i]);
    nmzci_json_end_arr();
}

/* a text model in one line: "text 320 -> embed 64 -> block 64 -> out 96   (126,816 parameters)", locally and
 * from a server */
void nmzci_print_text_line(const char *line, long long params) {
    char num[40], rev[40];
    int n = 0, k = 0;
    unsigned long long p = params < 0 ? 0 : (unsigned long long)params;
    do {
        if (n && n % 3 == 0) rev[k++] = ',';
        rev[k++] = (char)('0' + p % 10);
        p /= 10;
        n++;
    } while (p && k < 38);
    for (n = 0; n < k; n++) num[n] = rev[k - 1 - n];
    num[k] = '\0';
    if (!nmzci_explain()) nmzci_printf("%s   (%s parameters)\n", line, num);
    nmzci_json_str("line", line);
}

/* a model's summary as `new` prints it: a text model in one line, others in two */
void nmzci_print_net_summary(nmz_net *net) {
    int k, n_l = nmz_net_layer_count(net);
    char **descs = calloc((size_t)n_l + 1, sizeof *descs), *train, *text; /* (train whole: it was train[512]) */
    const char **types = calloc((size_t)n_l + 1, sizeof *types);
    for (k = 0; descs && types && k < n_l; k++) {
        descs[k] = nmzci_layer_text(nmz_net_layer(net, k)); /* (whole) */
        types[k] = nmz_layer_type(nmz_net_layer(net, k));
    }
    train = nmzci_train_text(nmz_net_train_config(net));
    if ((text = nmzci_net_text_line(net)) != NULL && text[0]) { /* a text model: one line, whole (1,002 blocks too) */
        nmzci_print_text_line(text, (long long)nmz_net_param_count(net));
        nmzci_json_int("params", (long long)nmz_net_param_count(net));
        nmzci_json_str("loss", nmz_loss_name(nmz_net_loss_kind(net)));
    } else if (descs && types)
        nmzci_print_new_summary((const char *const *)descs, types, n_l, (long long)nmz_net_param_count(net),
                              nmz_loss_name(nmz_net_loss_kind(net)), train ? train : "");
    free(train);
    for (k = 0; descs && k < n_l; k++) free(descs[k]);
    free(descs);
    free(types);
    free(text);
}

static int device_ready(void *user) {
    new_ctx *c = (new_ctx *)user;
    if (nmzci_device_apply(c->st)) {
        c->reported = 1;
        return 1;
    }
    return 0;
}

static void device_line(void *user) {
    new_ctx *c = (new_ctx *)user;
    if (!nmzci_explain()) return;
    char dv[16], *dwhy, *line;
    const char *dtag;
    size_t room;
    dwhy = nmzci_device_describe(c->st, dv, sizeof dv, &dtag);
    room = strlen(dv) + strlen(dtag) + strlen(NMZCI_S(dwhy)) + 64; /* (the texts whole, and the columns: it was line[1024]) */
    if ((line = malloc(room)) != NULL) {
        nmz_model_format(line, room, "device", dv, dtag, NMZCI_S(dwhy));
        nmzci_printf("%s\n", line);
    }
    free(line);
    free(dwhy);
}

/* -------------------------------------------------------------- presets
 *
 * A preset is a file of `new`'s arguments, one per line ('#' lines are comments: what the preset is for, and why
 * each choice), NAME.preset in the presets folder next to client.conf. The presets shipped with the program
 * (presets/NAME.preset, built in: nmzci_shipped_presets) are copied there the first time a preset is needed; from then
 * on the folder is the user's: edit, delete or add presets. A copy the user did not edit follows a newer program;
 * an edited one is kept, and a line says when another version ships; `preset restore [NAME]` writes them again. */

#if defined(_WIN32)
#define PRESET_SEP '\\'
#else
#define PRESET_SEP '/'
#endif
#define PRESET_MARKER ".shipped" /* the shipped presets as last written here: NAME SHA-256 */

/* the folder of the presets: "presets" next to client.conf (NEUROMZ_CLIENT_CONFIG's when set); malloc'd, NULL = out
 * of memory */
static char *presets_dir(void) {
    char *conf = nmzci_config_path(), *slash, *out;
    if (!conf) return NULL;
    slash = strrchr(conf, '/');
#if defined(_WIN32)
    if (!slash || (strrchr(conf, '\\') && strrchr(conf, '\\') > slash)) slash = strrchr(conf, '\\');
#endif
    if (slash) *slash = '\0';
    out = slash ? nmzci_aprintf("%s%cpresets", conf, PRESET_SEP) : nmzci_aprintf(".%cpresets", PRESET_SEP);
    free(conf);
    return out;
}

/* a file in the presets folder (malloc'd, NULL = out of memory) */
static char *presets_file(const char *name, const char *ext) {
    char *dir = presets_dir(), *out = dir ? nmzci_aprintf("%s%c%s%s", dir, PRESET_SEP, name, ext) : NULL;
    free(dir);
    return out;
}

static int preset_name_ok(const char *s) {
    size_t i, n = strlen(s);
    if (!n || s[0] == '.' || s[0] == '-') return 0; /* (of any length since 2.0.0's round 5d: at most 64 before; the file
                                                      * system's own limit on a file's name is the one there is) */
    for (i = 0; i < n; i++)
        if (!((s[i] >= 'a' && s[i] <= 'z') || (s[i] >= 'A' && s[i] <= 'Z') || (s[i] >= '0' && s[i] <= '9') || s[i] == '-' ||
              s[i] == '_' || s[i] == '.'))
            return 0;
    return 1;
}

static char *preset_path(const char *name) { return presets_file(name, ".preset"); }

/* the folder, made with its parent when missing; 0 = there */
static int presets_mkdir(void) {
    char *dir = presets_dir(), *parent, *slash;
    int rc;
    if (!dir) return -1;
    if ((parent = nmzci_strdup(dir)) != NULL && (slash = strrchr(parent, PRESET_SEP)) != NULL) {
        *slash = '\0';
        nmzci_mkdir(parent);
    }
    free(parent);
    rc = nmzci_mkdir(dir);
    free(dir);
    return rc;
}

static int write_text(const char *path, const char *text) {
    FILE *f = nmzci_fopen(path, "wb");
    if (!f) return 1;
    fputs(text, f);
    return fclose(f) != 0;
}

/* The marker file records, for each shipped preset, the SHA-256 of the text the program last wrote here
 * ("NAME SHA256" lines). With it a copy is known unedited (its text hashes to the record), so it follows the
 * program's newer version; an edited copy is kept; a preset deleted after it was written stays deleted. */
typedef struct shipped_rec {
    char name[80], sha[65]; /* (a preset's name has at most 64 characters, a SHA-256 64 hex digits) */
} shipped_rec;

static char *marker_path(void) { return presets_file(PRESET_MARKER, ""); }

/* the records, as many as the marker has, into *r (malloc'd, with room for every shipped preset more; NULL: out of
 * memory); their count, or -1: no marker */
static int marker_read(shipped_rec **r) {
    char *path = marker_path(), *line;
    FILE *f = path ? nmzci_fopen(path, "rb") : NULL;
    size_t n = 0, cap = 0, k;
    free(path);
    for (k = 0; nmzci_shipped_presets[k].name; k++) {
    }
    cap = k + 16;
    if (!(*r = calloc(cap, sizeof **r))) {
        if (f) fclose(f);
        return -1;
    }
    if (!f) return -1;
    while ((line = nmzci_read_line(f)) != NULL) { /* (each line whole) */
        shipped_rec one;
        if (line[0] != '#' && sscanf(line, "%79s %64s", one.name, one.sha) == 2 && strlen(one.sha) == 64) {
            if (n + k == cap) { /* (room for the shipped ones a sync adds stays) */
                shipped_rec *g = cap <= SIZE_MAX / 2 / sizeof *g ? realloc(*r, cap * 2 * sizeof *g) : NULL;
                if (!g) {
                    free(line);
                    break;
                }
                *r = g;
                cap *= 2;
            }
            (*r)[n++] = one;
        }
        free(line);
    }
    fclose(f);
    return n <= INT_MAX ? (int)n : INT_MAX;
}

static int marker_write(const shipped_rec *r, int n) {
    char *path = marker_path();
    FILE *f;
    int i, rc;
    if (!path) return nmzci_fail("out of memory%s", "");
    if (!(f = nmzci_fopen(path, "wb"))) {
        rc = nmzci_fail("cannot write %s", path);
        free(path);
        return rc;
    }
    fputs("# The presets shipped with neuromz, as last written here (NAME SHA-256): an unedited copy follows a newer\n"
          "# program; `neuromz preset restore [NAME]` writes them again.\n",
          f);
    for (i = 0; i < n; i++) fprintf(f, "%s %s\n", r[i].name, r[i].sha);
    rc = fclose(f) != 0 ? nmzci_fail("cannot write %s", path) : 0;
    free(path);
    return rc;
}

static shipped_rec *record_of(shipped_rec *r, int n, const char *name) {
    int i;
    for (i = 0; i < n; i++)
        if (!strcmp(r[i].name, name)) return &r[i];
    return NULL;
}

/* the SHA-256 of a file's bytes; 1 when it cannot be read */
static int file_sha(const char *path, char hex[65]) {
    FILE *f = path ? nmzci_fopen(path, "rb") : NULL;
    char *buf = NULL;
    size_t len = 0, cap = 0, m;
    if (!f) return 1;
    for (;;) {
        if (len + 4096 > cap) {
            char *g = cap <= SIZE_MAX / 2 ? realloc(buf, cap = cap ? 2 * cap : 8192) : NULL;
            if (!g) {
                free(buf);
                fclose(f);
                return 1;
            }
            buf = g;
        }
        m = fread(buf + len, 1, 4096, f);
        len += m;
        if (m < 4096) break;
    }
    fclose(f);
    nmzp_sha256_hex(buf, len, hex);
    free(buf);
    return 0;
}

/* the index of a shipped preset, or -1 (the user's own) */
static int shipped_index(const char *name) {
    int i;
    for (i = 0; nmzci_shipped_presets[i].name; i++)
        if (!strcmp(nmzci_shipped_presets[i].name, name)) return i;
    return -1;
}

/* an edited copy of a shipped preset while the program ships another version: 1 */
static int newer_shipped(const char *name) {
    shipped_rec *r;
    char *path, have[65], now[65];
    int i = shipped_index(name), n, rc;
    const shipped_rec *rec;
    if (i < 0) return 0;
    path = preset_path(name);
    rc = file_sha(path, have);
    free(path);
    if (rc) return 0;
    n = marker_read(&r);
    nmzp_sha256_hex(nmzci_shipped_presets[i].text, strlen(nmzci_shipped_presets[i].text), now);
    rec = n > 0 ? record_of(r, n, name) : NULL;
    rc = strcmp(have, now) && (!rec || strcmp(rec->sha, now));
    free(r);
    return rc;
}

/* the one line said where an edited preset is used while a newer shipped version exists */
static void say_newer_shipped(const char *name) {
    if (newer_shipped(name))
        nmzci_eprintf("note: preset %s is your edited copy; the program ships another version (`preset restore %s` "
                        "writes it, replacing yours)\n",
                name, name);
}

/* The folder in step with the program's presets, before any preset command: a shipped preset that is not here
 * and was never written here is written (all of them the first time); an unedited copy of an older shipped
 * version is updated (said in one line); an edited copy is kept. restore: every shipped preset (or `only`) is
 * written whatever is there. *n_written: how many were written. */
static int presets_sync(int restore, const char *only, int *n_written) {
    shipped_rec *r = NULL;
    char *dir = presets_dir(), *path = NULL, have[65], now[65];
    int i, n, changed = 0, rc = 0;
    *n_written = 0;
    if (!dir) return nmzci_fail("out of memory%s", "");
    if (presets_mkdir()) {
        rc = nmzci_fail("cannot make the presets folder %s", dir);
        free(dir);
        return rc;
    }
    free(dir);
    n = marker_read(&r);
    if (!r) return nmzci_fail("out of memory%s", "");
    if (n < 0) { /* the first time: every shipped preset */
        n = 0;
        restore = 1;
        changed = 1;
    }
    for (i = 0; nmzci_shipped_presets[i].name; i++) {
        const char *name = nmzci_shipped_presets[i].name, *text = nmzci_shipped_presets[i].text;
        shipped_rec *rec = record_of(r, n, name);
        int here, write;
        if (only && strcmp(only, name)) continue;
        free(path);
        if (!(path = preset_path(name))) {
            rc = nmzci_fail("out of memory%s", "");
            goto out;
        }
        nmzp_sha256_hex(text, strlen(text), now);
        here = !file_sha(path, have);
        if (restore) write = 1;
        else if (!here) write = !rec; /* new in this program; else deleted by the user */
        else write = rec && !strcmp(have, rec->sha) && strcmp(have, now); /* unedited, shipped differently now */
        if (write) {
            if (write_text(path, text)) {
                rc = nmzci_fail("cannot write %s", path);
                goto out;
            }
            ++*n_written;
            if (!restore && here) nmzci_printf("Updated preset %s to the program's version (you had not edited it)\n", name);
        }
        if ((write || (here && !strcmp(have, now))) && (!rec || strcmp(rec->sha, now))) { /* what is here now */
            if (!rec) { /* (marker_read made room for every shipped one) */
                rec = &r[n++];
                snprintf(rec->name, sizeof rec->name, "%s", name);
            }
            snprintf(rec->sha, sizeof rec->sha, "%s", now);
            changed = 1;
        }
    }
    rc = changed ? marker_write(r, n) : 0;
out:
    free(path);
    free(r);
    return rc;
}

/* before a preset command: the folder in step with the program */
static int presets_ready(void) {
    int n;
    return presets_sync(0, NULL, &n);
}

/* a preset's arguments, one per line, without the comments (malloc'd; *n of them) and its first comment (the
 * summary, malloc'd into *summary when it is not NULL: "" when there is none); NULL when there is no such preset */
static char **preset_read(const char *name, int *n, char **summary) {
    char *path = preset_path(name), *line, **v = NULL;
    FILE *f;
    int cap = 0;
    *n = 0;
    if (summary) *summary = NULL;
    f = path ? nmzci_fopen(path, "rb") : NULL;
    free(path);
    if (!f) return NULL;
    while ((line = nmzci_read_line(f)) != NULL) { /* (each line whole) */
        size_t l = strlen(line);
        while (l && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = '\0';
        if (!l) {
            free(line);
            continue;
        }
        if (line[0] == '#') {
            if (summary && !*summary) *summary = nmzci_strdup(line + 1 + (line[1] == ' '));
            free(line);
            continue;
        }
        if (*n == cap) {
            char **g = cap <= INT_MAX / 2 ? realloc(v, (size_t)(cap = cap ? cap * 2 : 16) * sizeof *v) : NULL;
            if (!g) {
                free(line);
                break;
            }
            v = g;
        }
        v[(*n)++] = line;
    }
    fclose(f);
    if (!v) v = calloc(1, sizeof *v);
    if (summary && !*summary) *summary = nmzci_strdup("");
    return v;
}

static void preset_free(char **v, int n) {
    int i;
    for (i = 0; v && i < n; i++) free(v[i]);
    free(v);
}

void nmzci_args_free(nmzci_args *a) {
    preset_free(a->own, a->n_own);
    free(a->argv);
    memset(a, 0, sizeof *a);
}

int nmzci_preset_args(int argc, char **argv, nmzci_args *out) {
    int i, k, at = -1;
    memset(out, 0, sizeof *out);
    for (i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--preset")) {
            if (at >= 0) return nmzci_fail("one --preset at a time%s", "");
            if (i + 1 >= argc) return nmzci_fail("--preset needs a name (`preset list`)%s", "");
            at = i;
        }
    if (at >= 0) {
        for (i = 1; i < argc; i++) /* a value that follows no option is an input or a layer: the preset's own */
            if (i != at && i != at + 1 && argv[i][0] != '-' && (i == 1 || argv[i - 1][0] != '-' || i - 1 == at + 1)) {
                char *msg = nmzci_aprintf("--preset %s brings the input and the layers; add options only (got '%s')",
                                          argv[at + 1], argv[i]);
                int rc = nmzci_fail("%s", msg ? msg : "out of memory");
                free(msg);
                return rc;
            }
        if (!preset_name_ok(argv[at + 1]))
            return nmzci_fail("'%s' is not a preset name (letters, digits, . _ -)", argv[at + 1]);
        if (presets_ready()) return 1;
        say_newer_shipped(argv[at + 1]);
        if (!(out->own = preset_read(argv[at + 1], &out->n_own, NULL))) {
            char *dir = presets_dir(), *msg = nmzci_aprintf("no preset named '%s' in %s", argv[at + 1], NMZCI_S(dir));
            int rc = nmzci_fail_hint("%s", msg ? msg : "out of memory",
                                     "`preset list` names them; `preset restore` writes the shipped ones again");
            free(msg);
            free(dir);
            return rc;
        }
        for (k = 0; k < out->n_own; k++)
            if (!strcmp(out->own[k], "--preset")) {
                nmzci_args_free(out);
                return nmzci_fail("preset '%s' names another --preset: a preset holds `new`'s own arguments", argv[at + 1]);
            }
    }
    if (!(out->argv = calloc((size_t)argc + (size_t)out->n_own + 1, sizeof *out->argv))) {
        nmzci_args_free(out);
        return nmzci_fail("out of memory%s", NULL);
    }
    out->argv[out->argc++] = argv[0];
    for (k = 0; k < out->n_own; k++) out->argv[out->argc++] = out->own[k]; /* the preset's, then the command's own */
    for (i = 1; i < argc; i++) {
        if (i == at) {
            i++;
            continue;
        }
        out->argv[out->argc++] = argv[i];
    }
    if (at >= 0 && nmzci_verbose()) nmzci_printf("(preset %s: %d argument%s)\n", argv[at + 1], out->n_own, out->n_own == 1 ? "" : "s");
    return 0;
}

#define PRESET_USAGE "usage: preset list | preset show NAME | preset save NAME ARGS... | preset delete NAME | preset restore [NAME]"

/* a preset's arguments in one line, as `preset list` shows them (malloc'd) */
static char *args_line(char **v, int n) {
    nmzp_buf b;
    int k;
    nmzp_buf_init(&b);
    for (k = 0; k < n; k++) nmzp_buf_printf(&b, "%s%s", k ? " " : "", v[k]);
    if (b.oom) {
        nmzp_buf_free(&b);
        return NULL;
    }
    return b.data ? b.data : nmzci_strdup("");
}

static int preset_cmd(int argc, char **argv, const char *dir, const char *path);

int cmd_preset(nmzci_state *st, int argc, char **argv) {
    char *dir = presets_dir(), *path = NULL;
    int rc;
    (void)st;
    if (!dir) return nmzci_fail("out of memory%s", "");
    if (argc >= 3 && preset_name_ok(argv[2]) && !(path = preset_path(argv[2]))) {
        free(dir);
        return nmzci_fail("out of memory%s", "");
    }
    rc = preset_cmd(argc, argv, dir, path);
    free(dir);
    free(path);
    return rc;
}

static int preset_cmd(int argc, char **argv, const char *dir, const char *path) {
    const char *sub = argc > 1 ? argv[1] : "list";
    char *summary = NULL;
    if (!strcmp(sub, "restore")) { /* every shipped preset, or one, written again */
        int n = 0, i;
        const char *only = argc > 2 ? argv[2] : NULL;
        if (argc > 3) return nmzci_fail("usage: preset restore [NAME]  (writes the shipped presets, or one, again)%s", "");
        if (only && shipped_index(only) < 0)
            return nmzci_fail("'%s' is not a preset shipped with the program (`preset list`)", only);
        if (presets_sync(1, only, &n)) return 1;
        nmzci_printf("Restored %d shipped preset%s in %s:", n, n == 1 ? "" : "s", dir);
        nmzci_json_begin_arr("restored");
        for (i = 0; nmzci_shipped_presets[i].name; i++) {
            if (only && strcmp(only, nmzci_shipped_presets[i].name)) continue;
            nmzci_printf(" %s", nmzci_shipped_presets[i].name);
            nmzci_json_str(NULL, nmzci_shipped_presets[i].name);
        }
        nmzci_json_end_arr();
        nmzci_printf("\n");
        return 0;
    }
    if (presets_ready()) return 1;
    if (!strcmp(sub, "list")) {
        char *pattern = nmzci_aprintf("%s%c*.preset", dir, PRESET_SEP), **files = NULL;
        int nf = 0, i, rc_list = 0;
        if (!pattern || nmzci_glob(pattern, &files, &nf)) nf = 0;
        free(pattern);
        nmzci_printf("Presets (%s): %d\n", dir, nf);
        nmzci_json_begin_arr("presets");
        for (i = 0; i < nf; i++) {
            const char *b = strrchr(files[i], PRESET_SEP) ? strrchr(files[i], PRESET_SEP) + 1 : files[i];
            char *name = nmzci_strndup(b, strlen(b) > 7 ? strlen(b) - 7 : 0), *line; /* (whole: it was name[80]) */
            char **v;
            int n = 0;
            if (!name) {
                rc_list = nmzci_fail("out of memory%s", "");
                free(files[i]);
                continue;
            }
            v = preset_read(name, &n, &summary);
            line = args_line(v, n); /* its arguments, whole */
            {
                int newer = newer_shipped(name);
                const char *sm = NMZCI_S(summary);
                nmzci_printf("  %-20s %s%s\n", name, sm[0] ? sm : NMZCI_S(line),
                       newer ? "  (edited; the program ships another version)" : "");
                nmzci_json_begin_obj(NULL);
                nmzci_json_str("name", name);
                nmzci_json_str("summary", sm);
                nmzci_json_str("args", NMZCI_S(line));
                nmzci_json_bool("newer_shipped", newer);
            }
            nmzci_json_end_obj();
            free(line);
            free(summary);
            summary = NULL;
            preset_free(v, n);
            free(name);
            free(files[i]);
        }
        free(files);
        nmzci_json_end_arr();
        nmzci_printf("  (`preset show NAME`: its arguments; `new --preset NAME [more options]` builds it)\n");
        return rc_list;
    }
    if (argc < 3) return nmzci_fail(PRESET_USAGE "%s", "");
    if (!preset_name_ok(argv[2])) return nmzci_fail("'%s' is not a preset name (letters, digits, . _ -)", argv[2]);
    if (!strcmp(sub, "show")) {
        int n = 0, k;
        char **v = preset_read(argv[2], &n, &summary);
        if (!v) return nmzci_fail("no preset named '%s' (`preset list`)", argv[2]);
        say_newer_shipped(argv[2]);
        if (summary && summary[0]) nmzci_printf("%s: %s\n", argv[2], summary);
        nmzci_printf("new --preset %s =", argv[2]);
        for (k = 0; k < n; k++) nmzci_printf(strpbrk(v[k], " \t\"") ? " \"%s\"" : " %s", v[k]);
        nmzci_printf("\n");
        if (nmzci_verbose()) { /* the file itself: the reason for each choice */
            FILE *f = nmzci_fopen(path, "rb");
            char line[4096];
            nmzci_printf("--- %s\n", path);
            while (f && fgets(line, sizeof line, f)) nmzci_fputs_out(line); /* (a longer line: in pieces, all of it) */
            if (f) fclose(f);
        }
        { /* the training settings the model gets: built here, quietly (a preset's data file must be at hand) */
            nmz_model_env env;
            nmz_net *net = NULL;
            memset(&env, 0, sizeof env);
            nmzci_printf("  training     ");
            if (nmz_model_new(n, v, &env, &net) == NMZ_OK) nmzci_print_train_settings(net, nmzci_full());
            else nmzci_printf("not shown: the model cannot be built here (%s)\n", nmz_last_error());
            nmz_net_free(net);
        }
        nmzci_json_str("summary", NMZCI_S(summary));
        nmzci_json_begin_arr("args");
        for (k = 0; k < n; k++) nmzci_json_str(NULL, v[k]);
        nmzci_json_end_arr();
        free(summary);
        preset_free(v, n);
        return 0;
    }
    if (!strcmp(sub, "delete")) {
        if (nmzci_remove_file(path)) return nmzci_fail("no preset named '%s' (`preset list`)", argv[2]);
        nmzci_printf("Deleted preset %s\n", argv[2]);
        return 0;
    }
    if (!strcmp(sub, "save")) {
        FILE *f;
        int k;
        if (argc < 4) return nmzci_fail("usage: preset save NAME ARGS...  (the arguments of `new`, e.g. 2 8:relu 1 --loss bce)%s", "");
        for (k = 3; k < argc; k++)
            if (!strcmp(argv[k], "--preset")) return nmzci_fail("a preset is made of `new`'s own arguments, not another --preset%s", "");
        if (presets_mkdir() || !(f = nmzci_fopen(path, "wb"))) return nmzci_fail("cannot write %s", path);
        for (k = 3; k < argc; k++) fprintf(f, "%s\n", argv[k]);
        if (fclose(f)) return nmzci_fail("cannot write %s", path);
        nmzci_printf("Saved preset %s (%d argument%s): `new --preset %s` builds it\n", argv[2], argc - 3, argc - 3 == 1 ? "" : "s",
               argv[2]);
        return 0;
    }
    return nmzci_fail(PRESET_USAGE " (got '%s')", sub);
}

/* --name NAME: the model's file, NAME.nmz (NAME as a server's model names are: letters, digits, . _ -; of any
 * length, the file system's own limit the one there is); *path malloc'd */
static int named_file(const char *name, int overwrite, char **path) {
    size_t len = strlen(name);
    int has_ext = len > 4 && !strcmp(name + len - 4, ".nmz");
    char *base = nmzci_aprintf("%.*s", (int)(has_ext ? len - 4 : len), name);
    int ok = base && nmzp_name_valid(base);
    *path = ok ? nmzci_aprintf("%s.nmz", base) : NULL;
    free(base);
    if (!ok) return nmzci_fail("'%s' is not a valid model name (letters, digits, . _ -)", name);
    if (!*path) return nmzci_fail("out of memory%s", "");
    if (!overwrite && nmzci_file_exists(*path)) {
        int rc = nmzci_fail("a model of that name exists here (%s): --overwrite replaces it", *path);
        free(*path);
        *path = NULL;
        return rc;
    }
    return 0;
}

int cmd_new(nmzci_state *st, int argc, char **argv) {
    char **av, *path = NULL; /* (whole: it was path[96]) */
    nmzci_args pa;
    new_ctx c;
    nmz_model_env env;
    nmz_net *net = NULL;
    nmz_status s;
    int i, n = 0, overwrite = 0;
    const char *name = NULL;
    if (nmzci_preset_args(argc, argv, &pa)) return 1; /* --preset NAME: the preset's arguments, then these */
    if (!(av = calloc((size_t)pa.argc + 1, sizeof *av))) {
        nmzci_args_free(&pa);
        return nmzci_fail("out of memory%s", NULL);
    }
    for (i = 1; i < pa.argc; i++) { /* --device, --name and --overwrite are the program's */
        const char *a = pa.argv[i];
        if (!strcmp(a, "--name") || !strncmp(a, "--name=", 7)) { /* the model's name: its file, NAME.nmz */
            if (!(name = a[6] == '=' ? a + 7 : nmzci_opt_value(pa.argc, pa.argv, &i))) {
                free(av);
                nmzci_args_free(&pa);
                return 1;
            }
            continue;
        }
        if (!strcmp(a, "--overwrite")) {
            overwrite = 1;
            continue;
        }
        if (!strcmp(a, "--device") || !strncmp(a, "--device=", 9)) {
            const char *v = a[8] == '=' ? a + 9 : nmzci_opt_value(pa.argc, pa.argv, &i);
            if (!v || nmzci_device_set(st, v, 1)) {
                free(av);
                nmzci_args_free(&pa);
                return 1;
            }
            continue;
        }
        av[n++] = pa.argv[i];
    }
    if (name && named_file(name, overwrite, &path)) {
        free(av);
        nmzci_args_free(&pa);
        return 1;
    }
    c.st = st;
    c.reported = 0;
    memset(&env, 0, sizeof env);
    env.print = print_line;
    env.user = &c;
    env.ready = device_ready;
    env.after_settings = device_line;
    s = nmz_model_new(n, av, &env, &net);
    free(av);
    nmzci_args_free(&pa);
    if (s != NMZ_OK) {
        if (!c.reported && nmz_last_error()[0]) nmzci_eprintf("error: %s\n", nmz_last_error());
        free(path);
        return 1;
    }
    if (path && nmz_net_save(net, path) != NMZ_OK) { /* a named model exists from the start, as on a server */
        char *why = nmzci_aprintf("%s: %s", path, nmz_last_error()); /* (whole: it was why[600]) */
        int rc = nmzci_fail("cannot write %s", why ? why : path);
        free(why);
        free(path);
        nmz_net_free(net);
        return rc;
    }
    nmzci_replace_net(st, net, path);
    nmzci_print_net_summary(net);
    if (path) {
        nmzci_printf("Saved to %s (`save` writes it again)\n", path);
        nmzci_json_file(path);
    } else if (st->oneshot && !st->output) {
        nmzci_printf("(not saved: add -o FILE or --name NAME to keep it)\n");
    }
    free(path);
    return 0;
}

/* ------------------------------------------------------- for programs (the preset command's own steps) */

/* what the step said went into the failure (its first "error: " line), and nothing was written */
static int quietly_done(int rc) {
    char *out = NULL, *err = NULL;
    nmzci_capture_end(&out, &err);
    free(out);
    free(err);
    if (rc && !CX->failure.failed) nmzci_failure_message(CX, "out of memory", 13);
    return rc ? -1 : 0;
}

static int by_preset_name(const void *a, const void *b) {
    return strcmp(((const nmzc_preset *)a)->name, ((const nmzc_preset *)b)->name);
}

int nmzc_preset_list(nmzc_ctx *ctx, nmzc_preset **out, size_t *count) {
    NMZC_ENTER(ctx);
    char *dir = NULL, *pattern = NULL, **files = NULL, *summary = NULL;
    int nf = 0, i, rc;
    *out = NULL;
    *count = 0;
    nmzci_failure_clear(ctx);
    nmzci_capture_begin(1);
    rc = presets_ready();
    if (!rc) {
        if ((dir = presets_dir()) != NULL) pattern = nmzci_aprintf("%s%c*.preset", dir, PRESET_SEP);
        if (!pattern || nmzci_glob(pattern, &files, &nf)) nf = 0;
        free(dir);
        free(pattern);
        *out = calloc((size_t)nf + 1, sizeof **out);
        rc = !*out;
        for (i = 0; i < nf; i++) {
            const char *b = strrchr(files[i], PRESET_SEP) ? strrchr(files[i], PRESET_SEP) + 1 : files[i];
            nmzc_preset *p = *out ? &(*out)[*count] : NULL;
            char **v;
            int n = 0;
            if (p && !(p->name = nmzci_strndup(b, strlen(b) > 7 ? strlen(b) - 7 : 0))) rc = 1; /* (whole: name[80]) */
            if (p && p->name) {
                v = preset_read(p->name, &n, &summary);
                if (v) { /* (the summary whole: it was summary[300], cut there) */
                    p->summary = summary ? summary : nmzci_strdup("");
                    summary = NULL;
                    if (!p->summary) rc = 1;
                    p->newer_shipped = newer_shipped(p->name);
                    ++*count;
                } else {
                    free(p->name);
                    p->name = NULL;
                }
                preset_free(v, n);
                free(summary);
                summary = NULL;
            }
            free(files[i]);
        }
        free(files);
        if (*count) qsort(*out, *count, sizeof **out, by_preset_name);
    }
    rc = quietly_done(rc);
    NMZC_LEAVE();
    return rc;
}

int nmzc_preset_args(nmzc_ctx *ctx, const char *name, char ***args, int *count, char **summary) {
    NMZC_ENTER(ctx);
    char *own = NULL;
    int rc = 0;
    *count = 0;
    if (summary) *summary = NULL;
    nmzci_failure_clear(ctx);
    nmzci_capture_begin(1);
    *args = preset_name_ok(name) ? preset_read(name, count, &own) : NULL;
    if (summary && *args) { /* (whole, the caller's: it was written into the caller's room) */
        *summary = own ? own : nmzci_strdup("");
        own = NULL;
    }
    free(own);
    if (!*args && !preset_name_ok(name)) { /* (why, as `new --preset NAME` says it) */
        rc = nmzci_fail("'%s' is not a preset name (letters, digits, . _ -)", NMZCI_S(name));
    } else if (!*args) {
        char *dir = presets_dir(), *msg = nmzci_aprintf("no preset named '%s' in %s", name, NMZCI_S(dir));
        rc = nmzci_fail("%s", msg ? msg : "out of memory");
        free(msg);
        free(dir);
    }
    rc = quietly_done(rc);
    NMZC_LEAVE();
    return rc;
}

void nmzc_preset_args_free(char **args, int count) { preset_free(args, count); }

void nmzc_preset_list_free(nmzc_preset *all, size_t count) {
    size_t i;
    for (i = 0; all && i < count; i++) {
        free(all[i].name);
        free(all[i].summary);
    }
    free(all);
}

int nmzc_preset_save(nmzc_ctx *ctx, const char *name, int argc, const char *const *argv) {
    NMZC_ENTER(ctx);
    char *path = NULL;
    FILE *f = NULL;
    int k, rc = 0;
    nmzci_failure_clear(ctx);
    nmzci_capture_begin(1);
    if (!preset_name_ok(name)) rc = nmzci_fail("'%s' is not a preset name (letters, digits, . _ -)", name);
    for (k = 0; !rc && k < argc; k++)
        if (!strcmp(argv[k], "--preset")) rc = nmzci_fail("a preset is made of `new`'s own arguments, not another --preset%s", "");
    if (!rc && !(path = preset_path(name))) rc = nmzci_fail("out of memory%s", "");
    if (!rc && (presets_ready() || presets_mkdir() || !(f = nmzci_fopen(path, "wb")))) rc = nmzci_fail("cannot write %s", path);
    for (k = 0; f && k < argc; k++) fprintf(f, "%s\n", argv[k]);
    if (f && fclose(f)) rc = nmzci_fail("cannot write %s", path);
    free(path);
    rc = quietly_done(rc);
    NMZC_LEAVE();
    return rc;
}

int nmzc_preset_delete(nmzc_ctx *ctx, const char *name) {
    NMZC_ENTER(ctx);
    char *path = NULL;
    int rc;
    nmzci_failure_clear(ctx);
    nmzci_capture_begin(1);
    rc = presets_ready();
    if (!rc && !preset_name_ok(name)) rc = nmzci_fail("'%s' is not a preset name (letters, digits, . _ -)", name);
    if (!rc && !(path = preset_path(name))) rc = nmzci_fail("out of memory%s", "");
    if (!rc && nmzci_remove_file(path)) rc = nmzci_fail("no preset named '%s' (`preset list`)", name);
    free(path);
    rc = quietly_done(rc);
    NMZC_LEAVE();
    return rc;
}

int nmzc_preset_restore(nmzc_ctx *ctx, const char *name, int *count) {
    NMZC_ENTER(ctx);
    const char *only = name && *name ? name : NULL;
    int rc = 0;
    *count = 0;
    nmzci_failure_clear(ctx);
    nmzci_capture_begin(1);
    if (only && shipped_index(only) < 0)
        rc = nmzci_fail("'%s' is not a preset shipped with the program (`preset list`)", only);
    if (!rc) rc = presets_sync(1, only, count);
    rc = quietly_done(rc);
    NMZC_LEAVE();
    return rc;
}

const char *nmzc_shipped_preset(size_t i) {
    size_t k;
    for (k = 0; k < i && nmzci_shipped_presets[k].name; k++) {
    }
    return nmzci_shipped_presets[k].name;
}
