# neuromz-client

The NeuroMZ command layer: every command of the `neuromz` program as a C library, so that every
client makes the same decisions from one copy of the logic. The `neuromz` program
([neuromz-cli](https://github.com/mzprog/neuromz-cli)) is its terminal; NeuroMZ Lab and other
programs use it the same way.

The layer holds:

- profiles, `client.conf` and `client.state` (`NEUROMZ_CLIENT_CONFIG` first), connecting and signing
  in, local or a server;
- reading and checking every command and its options: the same command text gives the same result
  as in the `neuromz` shell;
- running each command: the local library or the server, uploads (each file once, resumed), plans and
  stages, jobs, models, datasets, projects, users;
- what each command says, as text and as a JSON result (the objects of the program's `--json`).

It never prints and never reads a terminal. What a command writes goes to a callback; a password or
a line of input comes from one; long work reports progress through events and stops when asked.

```c
#include "neuromz_client.h"

static void on_write(void *user, int stream, const char *text, size_t n) {
    fwrite(text, 1, n, stream == NMZC_OUT ? stdout : stderr);
}

int main(void) {
    nmzc_callbacks cb = {0};
    cb.write = on_write;
    nmzc_ctx *ctx = nmzc_create(&cb, NULL);
    nmzc_run_line(ctx, "new 2 4 1 --seed 1", NULL);
    nmzc_run_line(ctx, "train xor.csv --lr 0.5", NULL);
    puts(nmzc_result(ctx)); /* {"step": "train", "ok": true, ...} */
    nmzc_destroy(ctx);
}
```

## Building

```
cmake -S . -B build -DNMZ_LOCAL_PATH=../neuromz -DNMZP_LOCAL_PATH=../neuromz-protocol
cmake --build build
ctest --test-dir build                      # -DNMZ_SERVER=PATH/neuromz-server: against a server too
cmake --build build --target sanitize       # ASan + UBSan in build-san/
```

Without the local paths the library and the protocol are fetched at the commits pinned in
`CMakeLists.txt`. A project that has the targets `neuromz::neuromz` and `nmzp::nmzp` already (as
neuromz-cli does) adds this directory and links `neuromz_client::neuromz_client`.

- [docs/DESIGN.md](docs/DESIGN.md): the layer's principles
- [docs/REFERENCE.md](docs/REFERENCE.md): the interface

MIT licence (`LICENSE`).
