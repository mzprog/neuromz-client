/* device.c — where the program's networks compute: --device auto|cpu|cuda,
 * `set device`, `show device` and the device line of `new` and `train`.
 *
 * The library selects one backend for the whole process (a device is a
 * property of the process: one CUDA context). The program asks for the selected one only when a command
 * is about to compute, so `help`, `load` or `show params` never start a GPU,
 * and an "auto" that finds none falls back to the CPU and says why. */
#include "client.h"
#include "ctx.h"
#include "nmzp.h"

#include <stdlib.h>
#include <string.h>

static const char *requested(const nmzci_state *st) { return st->device[0] ? st->device : "auto"; }

int nmzci_device_set(nmzci_state *st, const char *name, int by_user) {
    if (!name || (strcmp(name, "auto") && strcmp(name, "cpu") && strcmp(name, "cuda")))
        return nmzci_fail("--device takes auto, cpu or cuda, got '%s'", name);
    snprintf(st->device, sizeof st->device, "%s", name);
    st->device_set = by_user;
    st->device_ready = 0;
    st->device_here = 0; /* (--device on a server: asked of it; `set device` sets this after) */
    return 0;
}

const char *nmzci_server_device(const nmzci_state *st) {
    return st->device_set && !st->device_here ? st->device : NULL;
}

int nmzci_device_apply(nmzci_state *st) {
    if (st->device_ready) return 0;
    if (nmz_backend_select(requested(st)) != NMZ_OK) {
        nmzci_eprintf("error: --device %s: %s\nhint: --device auto takes the GPU when there is a usable one, else the CPU\n",
                requested(st), nmz_last_error());
        return 1;
    }
    st->device_ready = 1;
    return 0;
}

static double mib(size_t bytes) { return (double)bytes / 1048576.0; }

char *nmzci_device_describe(const nmzci_state *st, char *value, size_t nv, const char **tag) {
    nmz_device_info di;
    const char *note, *dev;
    char *why;
    memset(&di, 0, sizeof di);
    nmz_backend_info(&di);
    snprintf(value, nv, "%s", di.backend); /* (a backend's name: "cpu", "cuda") */
    *tag = st->device_set ? "[yours]" : "[auto]";
    note = di.note ? di.note : "";
    dev = di.device ? di.device : "";
    if (di.mem_total) /* a device */
        why = nmzci_aprintf("%s, %.0f MiB%s", dev, mib(di.mem_total),
                            st->device_set ? "" : ": a usable GPU was found (--device cpu for the CPU)");
    else if (st->device_set)
        why = nmzci_strdup(dev);
    else /* auto fell back: the library's note says why ("auto: no usable CUDA device (…), using the CPU") */
        why = nmzci_strdup(strncmp(note, "auto: ", 6) ? note : note + 6);
    return why; /* (whole: it was cut to the caller's 320 bytes) */
}

void nmzci_device_memory_report(void) {
    nmz_device_info di;
    memset(&di, 0, sizeof di);
    if (nmz_backend_info(&di) != NMZ_OK || !di.mem_total) return;
    nmzci_printf("  GPU memory: %.*f MiB at most so far (of %.0f MiB; the library may use %.0f MiB)\n",
           mib(di.mem_peak) < 10 ? 1 : 0, mib(di.mem_peak), mib(di.mem_total), mib(di.mem_limit));
}

static void backend_line(const char *name) {
    nmz_device_info di;
    memset(&di, 0, sizeof di);
    if (nmz_backend_query(name, &di) != NMZ_OK) {
        nmzci_printf("  %-6s not usable: %s\n", name, di.note);
        return;
    }
    if (di.mem_total)
        nmzci_printf("  %-6s ready: %s, compute capability %d.%d, %.0f MiB\n", name, di.device, di.cc_major, di.cc_minor,
               mib(di.mem_total));
    else
        nmzci_printf("  %-6s ready: %s\n", name, di.device);
}

int nmzci_show_device(nmzci_state *st) {
    nmz_device_info di;
    char value[16], *why = NULL;
    const char *tag;
    if (nmzci_device_apply(st)) {
        nmzci_printf("Device: %s, not usable (above)\n", requested(st));
        nmzci_json_str("device", requested(st));
        nmzci_json_bool("ready", 0);
        nmzci_json_str("machine", "local");
        if (!nmzci_full()) return 0;
    } else if (!nmzci_full()) { /* the device and whether it is ready; the rest with --full */
        why = nmzci_device_describe(st, value, sizeof value, &tag);
        nmzci_printf("Device: %s, ready (%s%s)\n", value, st->device_set ? "" : "auto: ", NMZCI_S(why));
        free(why);
        nmzci_json_str("device", value);
        nmzci_json_bool("ready", 1);
        nmzci_json_str("requested", requested(st));
        nmzci_json_str("machine", "local");
        return 0;
    } else {
        why = nmzci_device_describe(st, value, sizeof value, &tag);
        nmzci_printf("Device: %s %s %s\n", value, tag, NMZCI_S(why));
        free(why);
        nmzci_json_str("device", value);
        nmzci_json_bool("ready", 1);
        nmzci_json_str("requested", requested(st));
        nmzci_json_str("machine", "local");
        memset(&di, 0, sizeof di);
        nmz_backend_info(&di);
        if (di.mem_total) {
            nmzci_printf("  compute capability %d.%d; memory %.0f MiB, %.0f MiB free\n", di.cc_major, di.cc_minor,
                   mib(di.mem_total), mib(di.mem_free));
            nmzci_printf("  held by this program: %.1f MiB now, %.1f MiB at most; it may hold %.0f MiB (NMZ_CUDA_MEMORY)\n",
                   mib(di.mem_used), mib(di.mem_peak), mib(di.mem_limit));
        }
        nmzci_printf("  requested: %s%s; how it was chosen: %s\n", requested(st), st->device_set ? "" : " (the default)",
               di.note);
    }
    { /* which CPU code runs: the fast kernels or the reference */
        int fast = nmz_cpu_kernels_get() == NMZ_CPU_FAST, t = nmz_threads();
        nmzci_printf("CPU kernels: %s (%s, %d thread%s)%s\n", fast ? "fast" : "reference",
               fast ? nmz_cpu_fast_isa() : "the reference loops, bit for bit", t, t == 1 ? "" : "s",
               fast ? "; --cpu-kernels reference for the reference loops (trace, step, gradcheck and compare always use them)" : "");
        nmzci_json_str("cpu_kernels", fast ? "fast" : "reference");
        nmzci_json_str("cpu_isa", fast ? nmz_cpu_fast_isa() : "reference");
    }
    { /* the GPU driver (native or cuDNN), where there is a GPU */
        nmz_device_info gi;
        memset(&gi, 0, sizeof gi);
        if (nmz_backend_query("cuda", &gi) == NMZ_OK) {
            int dnn = nmz_gpu_driver_get() == NMZ_GPU_CUDNN;
            if (gi.cudnn[0])
                nmzci_printf("GPU driver: %s (cuDNN %s %s)\n", dnn ? "cudnn" : "native", gi.cudnn,
                       dnn ? "computes the convolutions" : "is installed: --gpu-driver cudnn uses it for the convolutions");
            else
                nmzci_printf("GPU driver: %s%s (cuDNN: %s)\n", dnn ? "cudnn" : "native",
                       dnn ? ", but cuDNN is not available, so the native code runs" : "", gi.cudnn_reason);
            nmzci_json_str("gpu_driver", dnn ? "cudnn" : "native");
            nmzci_json_str("cudnn", gi.cudnn[0] ? gi.cudnn : NULL);
        }
    }
    nmzci_printf("Devices:\n");
    backend_line("cpu");
    backend_line("cuda");
    /* this program's own versions; with a server, `show device --full` names the protocol both sides speak */
    nmzci_printf("Program: %s %s, protocol %s, library %s\n", nmzci_program_name(), nmzci_program_version(), NMZP_PROTOCOL,
               NMZ_VERSION_STRING);
    nmzci_json_str("protocol", NMZP_PROTOCOL);
    if (nmzci_explain())
        nmzci_printf("Change it with --device auto|cpu|cuda (for one command, or when starting the shell) or `set device D`.\n"
               "Model files are the same on every device: train on one, load on the other.\n");
    return 0;
}

/* ------------------------------------------------------- for programs */

static double mb_of(size_t bytes) { return (double)bytes / 1048576.0; }

void nmzc_devices_get(nmzc_ctx *ctx, nmzc_devices *out) {
    NMZC_ENTER(ctx); /* (its settings: the profile's cpu_kernels and gpu_driver) */
    static const char *const names[] = {"cpu", "cuda"};
    nmz_device_info di;
    size_t i;
    memset(out, 0, sizeof *out);
    out->chosen = out->cpu_isa = out->cudnn = out->cudnn_reason = "";
    for (i = 0; i < sizeof names / sizeof names[0]; i++) { /* as backend_line */
        nmzc_device *d = &out->all[out->count++];
        memset(&di, 0, sizeof di);
        d->name = names[i];
        d->ready = nmz_backend_query(names[i], &di) == NMZ_OK;
        d->device = d->ready && di.device ? di.device : ""; /* (the library's, whole, to the program's end: they were cut) */
        d->note = !d->ready && di.note ? di.note : "";
        d->cc_major = di.cc_major;
        d->cc_minor = di.cc_minor;
        d->total_mb = mb_of(di.mem_total);
        d->free_mb = mb_of(di.mem_free);
    }
    memset(&di, 0, sizeof di);
    if (nmz_backend_select("auto") == NMZ_OK && nmz_backend_info(&di) == NMZ_OK)
        out->chosen = di.backend ? di.backend : "";
    out->fast_kernels = nmz_cpu_kernels_get() == NMZ_CPU_FAST;
    out->cpu_isa = out->fast_kernels ? nmz_cpu_fast_isa() : "reference";
    out->threads = nmz_threads();
    memset(&di, 0, sizeof di);
    if (nmz_backend_query("cuda", &di) == NMZ_OK) { /* as `show device --full`'s GPU driver line */
        out->has_gpu = 1;
        out->cudnn_driver = nmz_gpu_driver_get() == NMZ_GPU_CUDNN;
        out->cudnn = di.cudnn ? di.cudnn : "";
        out->cudnn_reason = di.cudnn_reason ? di.cudnn_reason : "";
        out->used_mb = mb_of(di.mem_used);
        out->peak_mb = mb_of(di.mem_peak);
        out->limit_mb = mb_of(di.mem_limit);
    }
    NMZC_LEAVE();
}
