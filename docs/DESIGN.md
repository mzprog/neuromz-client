# neuromz-client: design

- **One copy of the command logic.** Every decision a client makes about a command lives here: which
  options it takes and what they mean, local or a server, which requests it sends, what it says.
  A client gives the layer command text and shows what comes back; it decides nothing about the
  command itself.
- **Command text is the request.** The interface takes the same command lines as the `neuromz`
  program and its shell (`nmzc_start`, `nmzc_run_line`). A program builds that text and gets the
  result the program would get: there is no second, parallel set of calls to drift from it.
- **Results are data.** Each command leaves its result as the JSON object of the program's `--json`
  (`nmzc_result`), in text mode too; its text goes to the write callback as it is made. Under
  `--json` the text is kept, not written, and is part of the result.
- **No terminal, no printing.** The layer writes only through the write callback and reads only
  through the input callbacks (a line, a password) and the caller's environment callback. What a
  terminal knows (is the output a terminal, should progress be shown) the caller says in the options.
- **No hidden global state.** Everything a session has (its model, its server connection, its
  settings, its JSON, its configuration) is in the context the caller creates. Internally the
  context running a call is a thread-local pointer set for the call and restored after it.
- **One context per thread.** A context is used by one thread at a time; any number of threads use
  one context each. `nmzc_request_stop` is the one call that may come from another thread or a
  signal handler. The library's process-wide settings (`--cpu-kernels`, `--gpu-driver`, the cuDNN
  path, the CUDA module) are the library's: set the same in every context of a process.
- **Long work reports and stops.** Training, generation, importance and following a server's job
  send progress events (when the caller asks for them) and say when they can be stopped and what a
  stop does; they stop at the next safe point when the caller asks, keeping what is done.
- **Plain C, a small surface.** The interface is C11 with opaque contexts, plain structs and
  callbacks, so other languages can bind it. Every exported symbol is `nmzc_` (the interface) or
  `nmzci_` (internal), so the layer never meets a name of the program that links it.
- **Configuration, not constants.** Paths, servers, limits and defaults come from `client.conf`,
  the environment the caller gives, or the command's options, as in the program.
- **Sizes are 64-bit.** Every size the layer keeps, reads, computes or prints (a dimension, a count of
  rows, samples or elements, an index) is an `int64_t`, a byte size a `size_t` (never a `long`: it is
  32-bit on Windows); options that take one are bounded only where the protocol, a format or the
  library says so. A size past 2^31 − 1 goes only to a server that reads it whole (the protocol's
  `wide-sizes`); to an older one the request is not sent, and the command says why as the
  protocol words it (`payload_too_large`). Everything within 32 bits works with every 2.x server.
- **The program's tests are the layer's contract.** The `neuromz` program's output, text and JSON,
  locally and against a server, is the layer's output; the program's test suite runs on it unchanged.
