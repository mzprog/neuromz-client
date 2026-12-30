# neuromz-client: the interface

`include/neuromz_client.h`, C11. Every function takes the context it acts on; none keeps state
outside it. Strings are UTF-8.

## Contexts

| | |
|---|---|
| `nmzc_ctx *nmzc_create(const nmzc_callbacks *cb, const nmzc_options *o)` | a context; `cb` and `o` are copied (either may be NULL); NULL when out of memory |
| `void nmzc_destroy(nmzc_ctx *ctx)` | frees it, its model and its server connection |
| `const char *nmzc_version(void)`, `nmzc_build(void)` | the layer's version (`2.0.0-dev`) and build (`SHA DATE`) |

### Callbacks (`nmzc_callbacks`, each may be NULL)

| | |
|---|---|
| `void *user` | given back to every callback |
| `write(user, stream, text, n)` | what a command prints, as it prints it: `NMZC_OUT` (its output), `NMZC_ERR` (`error:`, `hint:`, `note:`, `warning:` lines), `NMZC_TRACE` (`NEUROMZ_TIMING` lines, never in a result). Without it the text goes nowhere; the result still has it |
| `flush(user, stream)` | a piece of output that belongs together has ended (a terminal flushes) |
| `event(user, ev)` | progress, stoppable work, a command's result (below) |
| `stop(user)` | polled by long work between its pieces (epochs, tokens, a file's parts): non-zero asks it to stop, as `nmzc_request_stop`; a wait for the server (a job followed or waited for) is broken off only by `nmzc_request_stop`, from another thread |
| `read_line(user)` | the next line of input (`chat`, `predict --rows -`): malloc'd, no newline; NULL at its end |
| `read_password(user, prompt)` | a password (signing in on a terminal, `--password-stdin`, `user passwd`), whole: malloc'd, the layer wipes and frees it; NULL = none. Used before `read_secret` when set |
| `read_secret(user, prompt, out, n)` | the same into a buffer of 512 bytes (programs of before `read_password`): 0 when `out` has it |
| `getenv(user, name)` | the environment the commands see (`NEUROMZ_CLIENT_CONFIG`, `HOME`, a profile's `password_env`, ...); NULL = not set. Without it: the process's environment |
| `connect(user, host, port)` | asked before every connection to a server (the profile's, or `--host`'s): 0 lets it be made; else the command fails with "the connection is refused by PROGRAM". A program's tests refuse every server they did not start |

### Options (`nmzc_options`)

| | |
|---|---|
| `program`, `program_version`, `program_build` | the program as `version` and the server's handshake name it (NULL: the layer's own) |
| `stdout_terminal` | the output is a terminal: `generate --run` lets its command write there itself |
| `stdin_terminal` | the input is a terminal: a password may be asked (`read_secret`), the shell is interactive |
| `progress` | send progress events while the output is text (a terminal's line) |
| `stop_name` | what stops the work, in the message a stop ends with: `Stopped (Ctrl-C) ...` (NULL: `Ctrl-C`; `""`: `Stopped ...` alone) |
| `reply_timeout_ms` | how long a server's answer is waited for when `client.conf` sets no `reply_timeout_ms` (0: the program's 600000) |
| `no_run_object` | the run's object (`nmzc_run_json`) is never wanted: the steps are not kept, so a context that runs commands for long does not grow |

A profile's `password = ...` is always taken (NeuroMZ Lab saves it there when its user asks); `--user` and `--token`
on the command line come before it. Each context has its own CPU kernels, GPU driver and CUDA module (`cpu_kernels`,
`gpu_driver`, `cuda_module`, `--cpu-kernels`, `--gpu-driver`): two contexts in one program do not change each other's.
(The library loads the CUDA module once per process: the first context that uses the GPU decides which one.)
`settings set ... --system` asks the server for the system level, which a server keeps to its configuration file:
its refusal is the command's error, in its own words.

`void nmzc_set_password(ctx, password)`: the profile user's password for the commands that follow, before
its `password_command` and the environment (as a program's dialog took it): copied, wiped with the context.

## Commands

| | |
|---|---|
| `int nmzc_start(ctx, argc, argv, &shell)` | a whole command line as the program takes it (`argv[0]` skipped): the global options (`--json`, `--profile`, `-m FILE`, `-o FILE`, ...), the configuration and the server, then the command. Without a command `*shell` is 1 and commands follow with `nmzc_run_line`. Once a session; returns the exit code so far (2: the command line or the configuration is wrong). Since 2.0.0's round 5c a failure here (a wrong option, client.conf, the profile, `--device`, a second start) is in `nmzc_failure_get` as a command's failure is |
| `int nmzc_run_line(ctx, line, &ran)` | a line of the shell, split as the shell splits it (`help quoting`, `~` expanded); `*ran` says whether a command ran. 0 = it succeeded; a line that cannot be split (an open quote) is in `nmzc_failure_get` too (round 5c) |
| `int nmzc_run(ctx, argc, argv)` | one command already split (`argv[0]` is its name). Without `nmzc_start` a session starts as `neuromz` alone would (the configuration's default) |
| `int nmzc_split_line(ctx, line, &words, &err)` / `nmzc_free_words(words, n)` | the words of a line: their number, 0 for an empty line, -1 with `*err` |
| `int nmzc_finish(ctx, rc)` | the session's end: with `--json` the run's object is written to `NMZC_OUT`; the model and the connection are let go. The context can start a new session |
| `void nmzc_request_stop(ctx)` | asks the long work running in `ctx` to stop: safe from any thread and from a signal handler |
| `int nmzc_args_json(argc, argv)` | what a command line for `nmzc_start` asks for, before it runs: 0 text, 1 `--json`, 2 `--jsonl` (the last one wins) |
| `char *nmzc_stopped_json(ctx, lines, message)` | the object a program writes when Ctrl-C ends a run under `--json` (`lines` 0): the run so far with `"ok": false, "stopped": true` and `error.message`; under `--jsonl` (`lines` 1) one line `{"ok": false, "stopped": true, "error": {...}}`. Malloc'd; built beforehand (also before `nmzc_start`) so that a signal handler only writes it |

Exit codes are the program's: 0 ok, 1 the command failed, 2 the command line or the configuration is
wrong, 130 stopped while following a server's job (the job goes on).

## Results

| | |
|---|---|
| `const char *nmzc_result(ctx)` | the last command's result, the JSON object of the program's `--json` step (`{"step": "train", "ok": true, ...}`, `error`, `notes`); in text mode too. Valid until the next command |
| `const char *nmzc_result_text(ctx, stream)` | under `--json`/`--jsonl`, the last command's text, which is kept and not written |
| `void nmzc_failure_get(ctx, &f)` | why the last command failed, in parts: `failed`, `message` (its first error, without `error: `), and when a server answered (`reached`) its `code`, `name`, `server_message`, the `job` it is about and `retry_after_s` (a locked login; an `int64_t` since round 5c, it was a `long`). `message` and `server_message` are whole texts of the context's (never NULL), valid until its next command |
| `char *nmzc_run_json(ctx, rc)` | the run's whole object so far, as `--json` writes it at the end (malloc'd) |
| `void nmzc_session_get(ctx, &s)` | the session: `remote`, `host`, `port`, `model` (on the server), `file`, `has_model`, `unsaved` (local), `json`, `interactive`, `echo`, `marker`, `quit`, `server_line` |

## Events (`nmzc_event`)

| `kind` | |
|---|---|
| `NMZC_EVENT_PROGRESS` | `progress` (below); only with `nmzc_options.progress` and text output |
| `NMZC_EVENT_STOPPABLE` | stoppable work begins (`on` = 1) or ends (0); `stop` says what a stop does; with `NMZC_STOP_DETACH`, `message` is the line to show when the program stops there |
| `NMZC_EVENT_STEP` | a command ended: `step_json` is its result |
| `NMZC_EVENT_TURN` | a chat's answer begins (`on` = 1), after the agent's prefix, or ends (0; `stop` = 1: it failed, an error follows) |
| `NMZC_EVENT_JOB` | a server's job that the command follows or waits for is in another state: `job`, `state`, `waiting` (below) |

What a stop does (`stop`): `NMZC_STOP_TRAIN` training ends after its mini-batch with the model as it
is; `NMZC_STOP_GENERATE` a generation ends with what it made; `NMZC_STOP_REPEATS` importance ends
with the groups it finished; `NMZC_STOP_DETACH` following a server's job ends (the command writes
`message` and returns 130), the job goes on there. A stop asked before stoppable work begins is
forgotten when it begins.

`nmzc_progress`: `what` (`NMZC_PROGRESS_LINE` where the run is, `NMZC_PROGRESS_TEXT` a line of text,
`NMZC_PROGRESS_CLEAR` the line is done with), `now` (worth showing at once), `epoch` (an `int64_t` since 2.0.0's round 5c; it was a `long`, 32-bit on Windows), `max_epochs`,
`fraction` (0..1, never back), `phase` (`training 45%`, `validating 45%`, ...), `lead` (a plan's
`stage 6/87  `), `text` and `timed` (TEXT), `loss`, `val` (NaN: none), `elapsed`, `left` (-1: not
known), `after` (a plan's stages after this one, -1: none). The pointers are valid during the call. Work that
is not by epochs (`show importance`) has `epoch` 0 and its phase as `pass 3 of 81`.

`NMZC_PROGRESS_BYTES` is a file on its way, whatever `nmzc_options.progress` says: `transfer`
(`NMZC_TRANSFER_READING` read for its SHA-256, `SENDING`, `RECEIVING`), `done` and `size` (its bytes so far, from
where a resumed transfer began, and in all; 0: not known), `file`, `elapsed`. A `stop` callback that says stop
during a sending or a receiving breaks it off (the command fails with `the upload of FILE was stopped`, and the
same command goes on from what arrived, where the server can: an upload is broken off by closing the connection, so
that the server keeps what it received, where an ABORT would tell it the upload is given up); `nmzc_request_stop` does not, as a terminal's Ctrl-C ends the program.

`NMZC_EVENT_JOB` is a server's job that the command follows (`train`, a job's `predict` or `test`, `jobs wait`) or
waits for (`--detach`, a plan's stages) in another state than the last one told: `job` (its id), `state` and `waiting`
(why it waits, the server's words or `after ID`; NULL when it does not say). It comes once for each state, whatever
`nmzc_options.progress` says and while the command's own output is quiet, so a program can say in its own words that
a job waits for its turn.

## Helpers

| | |
|---|---|
| `nmzc_client_config_path(ctx, out, n)` | the `client.conf` the context reads (`NEUROMZ_CLIENT_CONFIG` first) |
| `nmzc_glob(pattern, dirs, &list, &n)` | files a pattern matches, as FILE arguments are read (`dirs`: folders too) |
| `nmzc_is_dir(path)` | 1 for a folder |
| `nmzc_format_duration(s, buf, n)`, `nmzc_parse_duration(text)` | durations as the commands print and read them |

## For a program that shows the server itself

What a program such as NeuroMZ Lab needs to make the commands' decisions with its own windows. Each says
what went wrong in `nmzc_failure_get`, as a command says it, and writes nothing.

| | |
|---|---|
| `nmzc_profile_read(ctx, name, &p, message, n, &line)` | a profile as `--profile NAME` reads it (NULL: the default), with its mistake and its line |
| `nmzc_profile_read_text(ctx, path, text, name, ...)`, `nmzc_profile_password(ctx, &p, ...)` | the same of a text not yet saved; a profile's password, from where the commands take it |
| `nmzc_conf_line_next(&l)` | `client.conf`'s next line, whole, as the commands read it: a key, a section, other, or a broken one with its problem; `nmzc_conf_line_free(&l)` for a reader that stops before the end |
| `nmzc_ask(ctx, request, n, &answer)` | a request on the session's connection (connected, greeted and signed in as a command is); 1 = the server refused it (`nmzc_failure`'s `code` and `server_message`, its own words) |
| `nmzc_ask_download(ctx, request, n, &head, write, user)` | the same of a download: `*head` (the first map) is there before the first `write`; free it, also after a failure |
| `nmzc_has(ctx, capability)`, `nmzc_disconnect(ctx)`, `nmzc_link_get(ctx, &l)` | a capability of the server (-1: it cannot be reached, and since round 5c `nmzc_failure_get` says why); the connection closed (the next request makes it anew); the connection's state. A server with `no-fixed-limits` (2.3 from round 5c) takes names, tags and counts of any length and number; to one without it a program's own requests keep to the protocol's old limits (names of 64 characters, a label of 24, 4 tags of 24, 64 validations, 16 import files), as the commands do |
| `nmzc_size_fits(ctx, what, v)` | before a request of `nmzc_ask` that carries a size of data (a dimension, a count of rows or elements, an index): 1 = it may go (within 32 bits, or the server reads sizes whole: `wide-sizes`); 0 = not to this server, and `nmzc_failure` says why as a command would (`payload_too_large`, the protocol's message, `what` naming the size); -1 = no server. Within 32 bits it is 1 without connecting (2.3.0) |
| `nmzc_plan(ctx, project, model, batch_in, batch, n, &jobs)` | the jobs of a model's plan, as `train` and `jobs` choose it (NULL project: the session's), in the plan's order |
| `nmzc_queue_order(jobs, n)` | jobs in the queue's order, as `jobs queue` sorts them (an `order` that is NaN counts as 0) |
| `nmzc_preset_list`, `nmzc_preset_args`, `nmzc_preset_save`, `nmzc_preset_delete`, `nmzc_preset_restore`, `nmzc_shipped_preset` | the presets, as the `preset` command keeps them (the shipped ones written first); `nmzc_preset_args`'s -1 (no such preset, not a preset name) is in `nmzc_failure_get` since round 5c |
| `nmzc_devices_get(ctx, &d)` | what `show device --full` tells, with the context's own settings |

The commands that read a server's list (`projects list`, `jobs queue`, `status`, `jobs wait`, `batch list`,
`show progress-status`, `user list`) read every page it sends, with no cap.

## Threads

One context per thread; a context is never used by two threads at once. Callbacks run on the thread
that called into the context. `nmzc_request_stop` may come from anywhere.
