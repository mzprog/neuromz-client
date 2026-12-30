/* platform.c — everything the `neuromz` program needs from the operating
 * system, in one file, so the rest of the CLI (and the whole library) is
 * plain C11:
 *
 *   terminal detection   isatty (POSIX)           _isatty (Windows CRT)
 *   terminal width       ioctl(TIOCGWINSZ)        GetConsoleScreenBufferInfo
 *   UTF-8 console        (the terminal's own)     SetConsoleOutputCP(CP_UTF8)
 *   UTF-8 argv           (already UTF-8)          GetCommandLineW → UTF-8
 *   file names           fopen                    _wfopen on the UTF-16 name
 *   absolute paths       realpath                 _wfullpath
 *   monotonic time       clock_gettime            QueryPerformanceCounter
 *   a shell command      system (sh -c)           _wsystem (cmd.exe /c) on the UTF-16 line
 *   a context's lock     pthread_mutex (recursive) CRITICAL_SECTION
 *
 * Anything else is the C standard library. */
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <io.h>
#include <shellapi.h>
#include <signal.h>
#include <sys/stat.h>
#elif defined(__unix__) || defined(__APPLE__)
#define _XOPEN_SOURCE 700 /* realpath */
#define _DARWIN_C_SOURCE /* TIOCGWINSZ on macOS */
#include <glob.h>
#include <limits.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <signal.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>
#include <pthread.h>
#define NMZ_POSIX 1
#endif

#include "client.h"
#include "ctx.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(_WIN32)
/* UTF-8 → UTF-16 (malloc'd), NULL on failure */
static wchar_t *widen(const char *s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, NULL, 0);
    wchar_t *w;
    if (n <= 0 || !(w = malloc((size_t)n * sizeof *w))) return NULL;
    MultiByteToWideChar(CP_UTF8, 0, s, -1, w, n);
    return w;
}

static char *narrow(const wchar_t *w) {
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, NULL, 0, NULL, NULL);
    char *s;
    if (n <= 0 || !(s = malloc((size_t)n))) return NULL;
    WideCharToMultiByte(CP_UTF8, 0, w, -1, s, n, NULL, NULL);
    return s;
}
#endif

double nmzci_now(void) {
#if defined(_WIN32)
    LARGE_INTEGER f, c;
    if (QueryPerformanceFrequency(&f) && QueryPerformanceCounter(&c)) return (double)c.QuadPart / (double)f.QuadPart;
#elif defined(NMZ_POSIX)
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) == 0) return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
#endif
    return (double)clock() / CLOCKS_PER_SEC;
}

/* the home folder: HOME, on Windows USERPROFILE (UTF-8), malloc'd; NULL = not known */
char *nmzci_home_text(void) {
#if defined(_WIN32)
    return nmzci_env_text("USERPROFILE");
#else
    return nmzci_env_text("HOME");
#endif
}

int nmzci_is_dir(const char *path) {
#if defined(_WIN32)
    wchar_t *wp = widen(path);
    DWORD a = wp ? GetFileAttributesW(wp) : INVALID_FILE_ATTRIBUTES;
    free(wp);
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY);
#else
    struct stat st;
    return !stat(path, &st) && S_ISDIR(st.st_mode);
#endif
}

/* a directory (the user's only on POSIX); 0 = made or there already */
int nmzci_mkdir(const char *path) {
#if defined(_WIN32)
    wchar_t *wp = widen(path);
    int ok = wp && (CreateDirectoryW(wp, NULL) || GetLastError() == ERROR_ALREADY_EXISTS);
    free(wp);
    return ok ? 0 : -1;
#else
    struct stat st;
    if (!stat(path, &st)) return S_ISDIR(st.st_mode) ? 0 : -1;
    return mkdir(path, 0700) ? -1 : 0;
#endif
}

FILE *nmzci_fopen(const char *path, const char *mode) {
#if defined(_WIN32)
    wchar_t *wp = widen(path), *wm = widen(mode);
    FILE *f = wp && wm ? _wfopen(wp, wm) : NULL;
    free(wp);
    free(wm);
    return f;
#else
    return fopen(path, mode);
#endif
}

/* a file of the user's (client.state, client.hashes, a downloaded model on its way): only the user may read
 * it. POSIX: 0600, also when it existed with a wider mode; Windows: the file inherits its folder's
 * access (%APPDATA% and %TEMP% are the user's own) */
FILE *nmzci_fopen_private(const char *path, const char *mode) {
    FILE *f = nmzci_fopen(path, mode);
#if !defined(_WIN32)
    if (f) (void)fchmod(fileno(f), 0600);
#endif
    return f;
}

/* 1 when users other than the owner may read or write path (POSIX: group or other bits; *mode = the
 * permission bits), 0 otherwise and on Windows */
int nmzci_open_to_others(const char *path, unsigned *mode) {
#if defined(_WIN32)
    (void)path;
    *mode = 0;
    return 0;
#else
    struct stat st;
    *mode = 0;
    if (stat(path, &st)) return 0;
    *mode = (unsigned)(st.st_mode & 0777);
    return (st.st_mode & 077) != 0;
#endif
}

/* tmp replaces path (both UTF-8, the same directory): in one step where the
 * system can (MoveFileExW on Windows, which rename() is not: it fails when
 * the target exists, and the CRT's reads the path in the ANSI code page).
 * 0 = ok */
int nmzci_replace_file(const char *tmp, const char *path) {
#if defined(_WIN32)
    wchar_t *wt = widen(tmp), *wp = widen(path);
    int ok = wt && wp && MoveFileExW(wt, wp, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH);
    free(wt);
    free(wp);
    return ok ? 0 : -1;
#else
    return rename(tmp, path) == 0 ? 0 : -1;
#endif
}

int nmzci_fseek64(FILE *f, long long offset) { /* from the start; past 2 GiB too */
#if defined(_WIN32)
    return _fseeki64(f, offset, SEEK_SET) == 0 ? 0 : -1;
#else
    return fseeko(f, (off_t)offset, SEEK_SET) == 0 ? 0 : -1;
#endif
}

long long nmzci_file_size(const char *path) { /* -1 when it is not a file */
#if defined(_WIN32)
    struct _stati64 st = {0}; /* set when ok (MSVC C4701 cannot see that) */
    wchar_t *wp = widen(path);
    int ok = wp && _wstati64(wp, &st) == 0 && (st.st_mode & _S_IFREG);
    free(wp);
    return ok ? (long long)st.st_size : -1;
#elif defined(NMZ_POSIX)
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode) ? (long long)st.st_size : -1;
#else
    FILE *f = fopen(path, "rb");
    long n;
    if (!f) return -1;
    n = fseek(f, 0, SEEK_END) == 0 ? ftell(f) : -1;
    fclose(f);
    return n;
#endif
}

int nmzci_remove_file(const char *path) { /* UTF-8; 0 = removed */
#if defined(_WIN32)
    wchar_t *wp = widen(path);
    int ok = wp && _wremove(wp) == 0;
    free(wp);
    return ok ? 0 : -1;
#else
    return remove(path) == 0 ? 0 : -1;
#endif
}

int nmzci_file_exists(const char *path) {
#if defined(_WIN32)
    struct _stati64 st; /* (64-bit: _wstat's 32-bit size fails, EOVERFLOW, for a file of 2 GiB or more) */
    wchar_t *wp = widen(path);
    int ok = wp && _wstati64(wp, &st) == 0 && (st.st_mode & _S_IFREG);
    free(wp);
    return ok;
#elif defined(NMZ_POSIX)
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode);
#else
    FILE *f = fopen(path, "rb");
    if (f) fclose(f);
    return f != NULL;
#endif
}

char *nmzci_abspath(const char *path) {
#if defined(_WIN32)
    wchar_t *wp = widen(path), *full = wp ? _wfullpath(NULL, wp, 0) : NULL;
    char *s = full ? narrow(full) : NULL;
    free(wp);
    free(full);
    return s ? s : nmzci_strdup(path);
#elif defined(NMZ_POSIX)
    char *r = realpath(path, NULL), *cwd, *j;
    size_t n;
    if (r) return r;
    /* a path that does not resolve (for a "no such file" message): the current folder joined to it (as long as it
     * is: getcwd(NULL, 0) mallocs it; it was cwd[4096]) */
    if (path[0] == '/' || !(cwd = getcwd(NULL, 0))) return nmzci_strdup(path);
    if (path[0] == '.' && path[1] == '/') path += 2;
    n = strlen(cwd) + strlen(path) + 2;
    if (!(j = malloc(n))) {
        free(cwd);
        return nmzci_strdup(path);
    }
    snprintf(j, n, "%s/%s", strcmp(cwd, "/") ? cwd : "", path);
    free(cwd);
    return j;
#else
    return nmzci_strdup(path);
#endif
}

/* client.conf's place when NEUROMZ_CLIENT_CONFIG is not set:
 * %APPDATA%\NeuroMZ\client.conf, $XDG_CONFIG_HOME/neuromz/client.conf or
 * ~/.config/neuromz/client.conf */
char *nmzci_client_config_path(void) {
#if defined(_WIN32)
    const char *appdata = nmzci_getenv("APPDATA");
    return nmzci_aprintf("%s\\NeuroMZ\\client.conf", appdata ? appdata : ".");
#else
    const char *xdg = nmzci_getenv("XDG_CONFIG_HOME"), *home = nmzci_getenv("HOME");
    if (xdg && *xdg) return nmzci_aprintf("%s/neuromz/client.conf", xdg);
    return nmzci_aprintf("%s/.config/neuromz/client.conf", home ? home : ".");
#endif
}


char *nmzci_env_process_text(const char *name) {
#if defined(_WIN32)
    /* getenv gives the ANSI code page's bytes (1256, 1252, ...): a password's UTF-8 is in the wide value */
    wchar_t *wn = widen(name), *wv = wn ? _wgetenv(wn) : NULL;
    int k = wv && *wv ? WideCharToMultiByte(CP_UTF8, 0, wv, -1, NULL, 0, NULL, NULL) : 0;
    char *out = k > 1 ? malloc((size_t)k) : NULL;
    if (out && WideCharToMultiByte(CP_UTF8, 0, wv, -1, out, k, NULL, NULL) != k) {
        free(out);
        out = NULL;
    }
    free(wn);
    return out;
#else
    const char *v = getenv(name);
    return v && *v ? nmzci_strdup(v) : NULL;
#endif
}

int nmzci_env_process(const char *name, char *out, size_t n) {
#if defined(_WIN32)
    /* getenv gives the ANSI code page's bytes (1256, 1252, ...): a password's UTF-8 is in the wide value */
    wchar_t *wn = widen(name), *wv = wn ? _wgetenv(wn) : NULL;
    int k = wv && *wv ? WideCharToMultiByte(CP_UTF8, 0, wv, -1, out, (int)n, NULL, NULL) : 0;
    free(wn);
    if (k <= 0) out[0] = '\0';
    return k > 1 ? 0 : -1;
#else
    const char *v = getenv(name);
    if (!v || !*v) {
        out[0] = '\0';
        return -1;
    }
    snprintf(out, n, "%s", v);
    return 0;
#endif
}

/* CMD through the system's shell (sh -c; on Windows cmd.exe /c), on this machine. Its standard output is the
 * command's output (to_err: its messages, both of its streams, as --json keeps the output to itself): straight
 * to the caller's terminal when the output is one (the command sees the terminal, as when typed), else read
 * through a pipe and written as the layer's own output. Returns its exit code (128 + N when signal N ended it),
 * or -1 when no shell could run it. */
int nmzci_shell_run(const char *cmd, int out_to_err) {
    int rc;
    size_t l = strlen(cmd);
    char *q;
    FILE *p;
    nmzci_flush(NMZC_OUT);
    nmzci_flush(NMZC_ERR);
    if (!out_to_err && nmzci_stdout_is_tty()) { /* the terminal's own */
#if defined(_WIN32)
        wchar_t *w;
        if (!(q = malloc(l + 3))) return -1;
        q[0] = '"'; /* cmd.exe drops the first and the last quote of a line with more than two */
        memcpy(q + 1, cmd, l);
        q[l + 1] = '"';
        q[l + 2] = '\0';
        w = widen(q);
        rc = w ? (int)_wsystem(w) : -1;
        free(q);
        free(w);
        return rc;
#elif defined(NMZ_POSIX)
        int status = system(cmd);
        if (status == -1) return -1;
        if (WIFEXITED(status)) return WEXITSTATUS(status);
        if (WIFSIGNALED(status)) return 128 + WTERMSIG(status);
        return -1;
#else
        return -1;
#endif
    }
    if (!(q = malloc(l + 16))) return -1;
#if defined(_WIN32)
    /* one more pair of quotes, which cmd drops; (CMD) 2>&1 for both streams */
    if (out_to_err) snprintf(q, l + 16, "\"(%s) 2>&1\"", cmd);
    else snprintf(q, l + 16, "\"%s\"", cmd);
    {
        wchar_t *w = widen(q);
        p = w ? _wpopen(w, L"rb") : NULL;
        free(w);
    }
#elif defined(NMZ_POSIX)
    if (out_to_err) snprintf(q, l + 16, "{ %s\n} 2>&1", cmd); /* a group: the whole line's both streams */
    else snprintf(q, l + 16, "%s", cmd);
    p = popen(q, "r");
#else
    p = NULL;
#endif
    free(q);
    if (!p) return -1;
    {
        char buf[4096];
        size_t n;
        while ((n = fread(buf, 1, sizeof buf, p)) > 0) {
            nmzci_write(out_to_err ? NMZC_ERR : NMZC_OUT, buf, n);
            nmzci_flush(out_to_err ? NMZC_ERR : NMZC_OUT);
        }
    }
#if defined(_WIN32)
    rc = _pclose(p);
#elif defined(NMZ_POSIX)
    {
        int status = pclose(p);
        if (status == -1) rc = -1;
        else if (WIFEXITED(status)) rc = WEXITSTATUS(status);
        else if (WIFSIGNALED(status)) rc = 128 + WTERMSIG(status);
        else rc = -1;
    }
#else
    rc = -1;
#endif
    return rc;
}

/* the folders a file's path names, made where missing (as `mkdir -p` on its folder); 0 = they are there */
int nmzci_make_parents(const char *file) {
    char *p = nmzci_strdup(file), *s;
    int rc = 0;
    if (!p) return -1;
    for (s = p + 1; *s && !rc; s++) {
        char c = *s;
        if (c != '/' && c != '\\') continue;
#if !defined(_WIN32)
        if (c == '\\') continue;
#endif
        if (s[-1] == ':' || s[-1] == '/' || s[-1] == '\\') continue; /* C:\, // */
        *s = '\0';
#if defined(_WIN32)
        {
            wchar_t *wp = widen(p);
            rc = wp && (CreateDirectoryW(wp, NULL) || GetLastError() == ERROR_ALREADY_EXISTS) ? 0 : -1;
            free(wp);
        }
#else
        {
            struct stat st;
            rc = !stat(p, &st) ? (S_ISDIR(st.st_mode) ? 0 : -1) : mkdir(p, 0777) ? -1 : 0; /* the umask decides */
        }
#endif
        *s = c;
    }
    free(p);
    return rc;
}

/* the first line a command prints (password_command): 0 = it ran and exited 0 */
/* the command's standard error while the output is JSON: kept in the command's error text (the caller's
 * standard error is never written then); copied in after the command */
static void command_err_keep(FILE *errf) {
    char buf[4096];
    size_t k;
    if (!errf) return;
    fflush(errf);
    rewind(errf);
    while ((k = fread(buf, 1, sizeof buf, errf)) > 0) nmzci_write(NMZC_ERR, buf, k);
    fclose(errf);
}

char *nmzci_command_line(const char *cmd, int *ok) {
    FILE *p, *errf = CX->capturing ? tmpfile() : NULL;
    int rc;
    char *out = NULL;
    *ok = 0;
#if defined(_WIN32)
    {
        /* _popen runs `cmd.exe /c CMD`, and cmd drops the first and the last quote of a line with
         * more than two ("C:\Program Files\x.exe" "an argument" would lose both ends): one more
         * pair around it, which cmd drops, passes the command as written */
        size_t l = strlen(cmd);
        char *q = malloc(l + 3);
        int saved;
        if (!q) {
            if (errf) fclose(errf);
            return NULL;
        }
        q[0] = '"';
        memcpy(q + 1, cmd, l);
        q[l + 1] = '"';
        q[l + 2] = '\0';
        saved = errf ? _dup(2) : -1; /* its standard error into errf: the process's while it runs */
        if (saved >= 0) _dup2(_fileno(errf), 2);
        p = _popen(q, "r");
        free(q);
        if (p) {
            out = nmzci_read_line(p); /* its first line, whole */
            while (fgetc(p) != EOF) { /* the rest is not ours, but the command must finish */
            }
            rc = _pclose(p);
        }
        if (saved >= 0) {
            _dup2(saved, 2);
            _close(saved);
        }
        if (!p) {
            if (errf) fclose(errf);
            return NULL;
        }
    }
#elif defined(NMZ_POSIX)
    { /* its standard error into errf, through the file's descriptor (inherited) */
        char *wrapped = NULL;
        if (errf) {
            size_t l = strlen(cmd) + 32;
            if ((wrapped = malloc(l)) != NULL) snprintf(wrapped, l, "{ %s\n} 2>&%d", cmd, fileno(errf));
        }
        p = popen(wrapped ? wrapped : cmd, "r");
        free(wrapped);
    }
    if (!p) {
        if (errf) fclose(errf);
        return NULL;
    }
    out = nmzci_read_line(p); /* its first line, whole */
    while (fgetc(p) != EOF) { /* the rest is not ours, but the command must finish */
    }
    rc = pclose(p);
#else
    p = NULL;
    (void)p;
    if (errf) fclose(errf);
    return NULL;
#endif
    command_err_keep(errf);
    *ok = rc == 0;
    return out;
}

/* --------------------------------------------------------------- globs */

static int cmp_str(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

#if defined(_WIN32)
/* one UTF-8 character: its code point and its length (a stray byte is a character of its own) */
static unsigned long u8_char(const char *s, int *len) {
    const unsigned char *u = (const unsigned char *)s;
    int n = u[0] < 0x80 ? 1 : (u[0] & 0xE0) == 0xC0 ? 2 : (u[0] & 0xF0) == 0xE0 ? 3 : (u[0] & 0xF8) == 0xF0 ? 4 : 1, k;
    unsigned long c = n == 1 ? u[0] : n == 2 ? (u[0] & 0x1Fu) : n == 3 ? (u[0] & 0x0Fu) : (u[0] & 0x07u);
    for (k = 1; k < n; k++) {
        if ((u[k] & 0xC0) != 0x80) {
            *len = 1;
            return u[0];
        }
        c = c << 6 | (u[k] & 0x3Fu);
    }
    *len = n;
    return c;
}

static unsigned long fold(unsigned long c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; }

/* a file name against the last part of a pattern, as POSIX glob(3) matches: `*`, `?` (one character), `[set]`
 * and `[!set]` with ranges; letters in either case, as Windows' names are. FindFirstFileW's own matching is not
 * used for this: it takes "*.csv" to mean every extension that starts with csv (x.csv1 too), and matches the
 * short 8.3 names as well */
static int wild_match(const char *p, const char *s) {
    while (*p) {
        int pl, sl;
        unsigned long sc, pc;
        if (*p == '*') {
            while (*p == '*') p++;
            if (!*p) return 1;
            for (; *s; s += sl) {
                if (wild_match(p, s)) return 1;
                u8_char(s, &sl);
            }
            return 0;
        }
        if (!*s) return 0;
        sc = u8_char(s, &sl);
        if (*p == '[') {
            const char *q = p + 1;
            int neg = 0, hit = 0, first = 1;
            if (*q == '!' || *q == '^') neg = 1, q++;
            while (*q && (first || *q != ']')) {
                unsigned long lo = u8_char(q, &pl), hi;
                first = 0;
                q += pl;
                hi = lo;
                if (q[0] == '-' && q[1] && q[1] != ']') {
                    hi = u8_char(q + 1, &pl);
                    q += 1 + pl;
                }
                if (fold(sc) >= fold(lo) && fold(sc) <= fold(hi)) hit = 1;
            }
            if (*q == ']') { /* a set */
                if (hit == neg) return 0;
                p = q + 1;
                s += sl;
                continue;
            } /* no closing bracket: the '[' is itself */
        }
        if (*p == '?') {
            p++;
            s += sl;
            continue;
        }
        pc = u8_char(p, &pl);
        if (fold(pc) != fold(sc)) return 0;
        p += pl;
        s += sl;
    }
    return !*s;
}
#endif

int nmzci_has_wildcard(const char *s) { return strpbrk(s, "*?[") != NULL; }

/* the files a pattern matches, sorted (malloc'd strings); 0 = ok (none is ok too); dirs: folders too (for Tab) */
static int glob_ex(const char *pattern, char ***out, int *n, int dirs) {
    char **list = NULL;
    int cnt = 0;
    *out = NULL;
    *n = 0;
#if defined(_WIN32)
    {
        /* wildcards in the last component, matched as POSIX glob(3) does (wild_match): every name of the folder
         * is listed and matched here; names starting with '.' only for a pattern that does too, never "." and "..";
         * the directory part is kept */
        wchar_t *wp;
        WIN32_FIND_DATAW fd;
        HANDLE h;
        const char *slash = NULL, *p, *last;
        size_t dir_len;
        int cap = 0, wild;
        for (p = pattern; *p; p++)
            if (*p == '/' || *p == '\\') slash = p;
        dir_len = slash ? (size_t)(slash - pattern) + 1 : 0;
        last = pattern + dir_len;
        wild = strpbrk(last, "*?[") != NULL;
        if (wild) {
            char *all = malloc(dir_len + 2);
            if (!all) return -1;
            memcpy(all, pattern, dir_len);
            all[dir_len] = '*';
            all[dir_len + 1] = '\0';
            wp = widen(all);
            free(all);
        } else {
            wp = widen(pattern);
        }
        if (!wp) return -1;
        h = FindFirstFileW(wp, &fd);
        free(wp);
        if (h != INVALID_HANDLE_VALUE) {
            do {
                int len;
                char *name;
                if (!dirs && (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) continue;
                len = WideCharToMultiByte(CP_UTF8, 0, fd.cFileName, -1, NULL, 0, NULL, NULL);
                if (len <= 0) continue;
                name = malloc(dir_len + (size_t)len);
                if (!name) break;
                memcpy(name, pattern, dir_len);
                WideCharToMultiByte(CP_UTF8, 0, fd.cFileName, -1, name + dir_len, len, NULL, NULL);
                if (!strcmp(name + dir_len, ".") || !strcmp(name + dir_len, "..") ||
                    (wild && ((name[dir_len] == '.' && last[0] != '.') || !wild_match(last, name + dir_len)))) {
                    free(name);
                    continue;
                }
                if (cnt == cap) {
                    char **q = realloc(list, (size_t)(cap = cap ? cap * 2 : 16) * sizeof *q);
                    if (!q) {
                        free(name);
                        break;
                    }
                    list = q;
                }
                list[cnt++] = name;
            } while (FindNextFileW(h, &fd));
            FindClose(h);
        }
        if (cnt > 1) qsort(list, (size_t)cnt, sizeof *list, cmp_str);
    }
#elif defined(NMZ_POSIX)
    {
        glob_t g;
        size_t i;
        int r = glob(pattern, 0, NULL, &g);
        if (r == 0) {
            list = malloc((g.gl_pathc + 1) * sizeof *list);
            if (!list) {
                globfree(&g);
                return -1;
            }
            for (i = 0; i < g.gl_pathc; i++) {
                struct stat sb;
                if (!dirs && stat(g.gl_pathv[i], &sb) == 0 && S_ISDIR(sb.st_mode)) continue;
                if (!(list[cnt] = nmzci_strdup(g.gl_pathv[i]))) break;
                cnt++;
            }
            globfree(&g); /* glob sorts by the collation: sorted again bytewise, as on Windows */
            if (cnt > 1) qsort(list, (size_t)cnt, sizeof *list, cmp_str);
        } else if (r != GLOB_NOMATCH) {
            return -1;
        }
    }
#else
    (void)cmp_str;
    (void)pattern;
#endif
    *out = list;
    *n = cnt;
    return 0;
}

int nmzci_glob(const char *pattern, char ***out, int *n) { return glob_ex(pattern, out, n, 0); }

int nmzci_glob_all(const char *pattern, char ***out, int *n) { return glob_ex(pattern, out, n, 1); }

void nmzci_sleep_ms(int64_t ms) {
#if defined(_WIN32)
    while (ms > 0) { /* (Sleep takes a DWORD: a longer wait in parts) */
        DWORD part = ms > 86400000 ? 86400000 : (DWORD)ms;
        Sleep(part);
        ms -= part;
    }
#else
    struct timespec ts;
    if (ms <= 0) return;
    ts.tv_sec = (time_t)(ms / 1000);
    ts.tv_nsec = (long)(ms % 1000) * 1000000L; /* (timespec's own type: below 10^9) */
    nanosleep(&ts, NULL);
#endif
}

/* a file's size and modification time (ns), for the client's hash cache; 0 = ok */
int nmzci_file_stamp(const char *path, long long *size, long long *mtime) {
#if defined(_WIN32)
    WIN32_FILE_ATTRIBUTE_DATA a;
    wchar_t *w = widen(path);
    int ok;
    memset(&a, 0, sizeof a); /* set by GetFileAttributesExW when ok (MSVC C4701 cannot see that) */
    ok = w && GetFileAttributesExW(w, GetFileExInfoStandard, &a);
    free(w);
    if (!ok || (a.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) return -1;
    *size = (long long)(((unsigned long long)a.nFileSizeHigh << 32) | a.nFileSizeLow);
    { /* ns since 1970 like the POSIX stamp: a FILETIME counts 100 ns since 1601, and times 100 it passed
       * LLONG_MAX (the stamp came out negative) */
        unsigned long long ft = ((unsigned long long)a.ftLastWriteTime.dwHighDateTime << 32) | a.ftLastWriteTime.dwLowDateTime;
        *mtime = ft >= 116444736000000000ull ? (long long)((ft - 116444736000000000ull) * 100ull) : 0;
    }
    return 0;
#elif defined(NMZ_POSIX)
    struct stat sb;
    if (stat(path, &sb) != 0 || !S_ISREG(sb.st_mode)) return -1;
    *size = (long long)sb.st_size;
#if defined(__APPLE__)
    *mtime = (long long)sb.st_mtimespec.tv_sec * 1000000000LL + sb.st_mtimespec.tv_nsec;
#else
    *mtime = (long long)sb.st_mtim.tv_sec * 1000000000LL + sb.st_mtim.tv_nsec;
#endif
    return 0;
#else
    (void)path;
    *size = *mtime = 0;
    return -1;
#endif
}

/* ------------------------------------------------------------ a context's lock (round 5d) */

struct nmzci_lock {
#if defined(_WIN32)
    CRITICAL_SECTION cs; /* (a thread may enter one again while it holds it) */
#elif defined(NMZ_POSIX)
    pthread_mutex_t m;
#else
    int none;
#endif
};

nmzci_lock *nmzci_lock_new(void) {
    nmzci_lock *k = calloc(1, sizeof *k);
    if (!k) return NULL;
#if defined(_WIN32)
    InitializeCriticalSection(&k->cs);
#elif defined(NMZ_POSIX)
    {
        pthread_mutexattr_t a;
        int bad = pthread_mutexattr_init(&a) != 0;
        bad = bad || pthread_mutexattr_settype(&a, PTHREAD_MUTEX_RECURSIVE) != 0 || pthread_mutex_init(&k->m, &a) != 0;
        pthread_mutexattr_destroy(&a);
        if (bad) {
            free(k);
            return NULL;
        }
    }
#endif
    return k;
}

void nmzci_lock_free(nmzci_lock *k) {
    if (!k) return;
#if defined(_WIN32)
    DeleteCriticalSection(&k->cs);
#elif defined(NMZ_POSIX)
    pthread_mutex_destroy(&k->m);
#endif
    free(k);
}

void nmzci_lock_take(nmzci_lock *k) {
#if defined(_WIN32)
    EnterCriticalSection(&k->cs);
#elif defined(NMZ_POSIX)
    pthread_mutex_lock(&k->m);
#else
    (void)k;
#endif
}

int nmzci_lock_try(nmzci_lock *k) {
#if defined(_WIN32)
    return TryEnterCriticalSection(&k->cs) != 0;
#elif defined(NMZ_POSIX)
    return pthread_mutex_trylock(&k->m) == 0;
#else
    (void)k;
    return 1;
#endif
}

void nmzci_lock_give(nmzci_lock *k) {
#if defined(_WIN32)
    LeaveCriticalSection(&k->cs);
#elif defined(NMZ_POSIX)
    pthread_mutex_unlock(&k->m);
#else
    (void)k;
#endif
}
