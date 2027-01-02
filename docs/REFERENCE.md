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
| `confirm(user, question)` | (2.0.0's round 5e) a yes or no before a delete (`models delete`, `datasets delete`, `datasets truncate`) deletes what it listed: the question ("Delete these 3? [y/N] "), 1 = yes, 0 = no, -1 = no one to ask. Asked only while the output is text and never with the command's `--yes`; without it (or -1) the command deletes nothing without `--yes` and says so. A program with a dialog of its own leaves it out: it runs the command with `--dry-run --json` (the list as data: neuromz-cli's docs/JSON.md), asks, then runs it with `--yes` |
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
| `char *nmzc_result(ctx)` | the last command's result, the JSON object of the program's `--json` step (`{"step": "train", "ok": true, ...}`, `error`, `notes`); in text mode too. Malloc'd, the caller's to free (since round 5d: it was the context's text, valid until the next command); it waits for another thread's call |
| `char *nmzc_result_text(ctx, stream)` | under `--json`/`--jsonl`, the last command's text, which is kept and not written; malloc'd, as `nmzc_result`'s |
| `void nmzc_failure_get(ctx, &f)` | why the last command failed, in parts: `failed`, `message` (its first error, without `error: `; since round 6a a server's error is `on server HOST:PORT: ` and the server's own words, without its error's name), and when a server answered (`reached`) its `code`, `name` (also the `code` of the step's `error` object in `--json`, round 6a), `server_message`, the `job` it is about and `retry_after_s` (a locked login; an `int64_t` since round 5c, it was a `long`). `message`, `server_message` and `job` are whole (never NULL) and the caller's copies since round 5d: `nmzc_failure_free(&f)` frees them (they were the context's, valid until its next command; `job` was `job[32]`). It does not wait for another thread's call: then the failure of the last call that ended |
| `char *nmzc_run_json(ctx, rc)` | the run's whole object so far, as `--json` writes it at the end (malloc'd) |
| `void nmzc_session_get(ctx, &s)` | the session: `remote`, `host`, `port`, `user`, `model` (on the server), `file`, `has_model`, `unsaved` (local), `json`, `interactive`, `echo`, `marker`, `quit`, `server_line`; its texts are the caller's copies since round 5d: `nmzc_session_free(&s)` frees them. `user` (round 6a) is the name the server knows the user by (its WELCOME's, else a password login's profile user), "" when not known yet and locally; never a token. The CLI's shell prompt is `USER@HOST>` and `USER@HOST[MODEL]>` from it (no port) |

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
`message` and returns 130), the job goes on there; `NMZC_STOP_CHOICE` (round 6b) the command waits for the
user's choice (`generate TEXT --top N` reads a number with `read_line`): a stop ends the choosing with the text
built so far. A terminal's program lets Ctrl-C break off that read (the CLI: its SIGINT handler without
`SA_RESTART`, so `read_line` returns; what it read is not used). A stop asked before stoppable work begins is
forgotten when it begins.

`nmzc_progress`: `what` (`NMZC_PROGRESS_LINE` where the run is, `NMZC_PROGRESS_TEXT` a line of text,
`NMZC_PROGRESS_CLEAR` the line is done with), `now` (worth showing at once), `epoch` (an `int64_t` since 2.0.0's round 5c; it was a `long`, 32-bit on Windows), `max_epochs`,
`fraction` (0..1, never back), `phase` (`training 45%`, `validating 45%`, ...), `lead` (a plan's
`stage 6/87  `), `text` and `timed` (TEXT), `loss`, `val` (NaN: none), `elapsed`, `left` (-1: not
known), `after` (a plan's stages after this one, -1: none). The pointers are valid during the call. Work that
is not by epochs (`show importance`) has `epoch` 0 and its phase as `pass 3 of 81`.

`NMZC_PROGRESS_BYTES` is a file on its way, whatever `nmzc_options.progress` says: `transfer`
(`NMZC_TRANSFER_READING` read for its SHA-256, `SENDING`, `RECEIVING`), `done` and `size` (its bytes so far, from
where a resumed transfer began, and in all; 0: not known), `file`, `elapsed`, and since round 6a `fraction`
(`done`/`size`, 0..1) and `left` (the seconds left at the pace of this transfer so far, from its first second on;
-1 before, 0 at the end). The CLI draws them on the terminal's line: `uploading FILE  3.1 MiB of 12 MiB (26%)
40 s left`. A `stop` callback that says stop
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
| `char *nmzc_client_config_path(ctx)` | the `client.conf` the context reads (`NEUROMZ_CLIENT_CONFIG` first): malloc'd, whole (round 5d: it was written into the caller's buffer, cut to fit) |
| `nmzc_glob(pattern, dirs, &list, &n)` | files a pattern matches, as FILE arguments are read (`dirs`: folders too) |
| `nmzc_is_dir(path)` | 1 for a folder |
| `nmzc_format_duration(s, buf, n)`, `nmzc_parse_duration(text)` | durations as the commands print and read them |

## For a program that shows the server itself

What a program such as NeuroMZ Lab needs to make the commands' decisions with its own windows. Each says
what went wrong in `nmzc_failure_get`, as a command says it, and writes nothing.

| | |
|---|---|
| `nmzc_profile_read(ctx, name, &p, &message, &line)` | a profile as `--profile NAME` reads it (NULL: the default), with its mistake (`*message`, malloc'd) and its line (`int64_t`); its texts are whole and malloc'd (`nmzc_profile_free`). Round 5d: the profile's fields were fixed arrays (a profile with a longer text could not be used), `message` a buffer |
| `nmzc_profile_read_text(ctx, path, text, name, ...)`, `nmzc_profile_password(ctx, &p, &message)`, `nmzc_profile_free(&p)` | the same of a text not yet saved; a profile's password, whole, from where the commands take it; its texts freed |
| `nmzc_conf_line_next(&l)` | `client.conf`'s next line, whole, as the commands read it: a key, a section, other, or a broken one with its problem; `nmzc_conf_line_free(&l)` for a reader that stops before the end. Round 5d: `l.profile` (the profile's name, whole) replaces `section[64]`, and the line is always in the reader's memory (`line[1024]` is gone) |
| `nmzc_ask(ctx, request, n, &answer)` | a request on the session's connection (connected, greeted and signed in as a command is); 1 = the server refused it (`nmzc_failure`'s `code` and `server_message`, its own words) |
| `nmzc_ask_download(ctx, request, n, &head, write, user)` | the same of a download: `*head` (the first map) is there before the first `write`; free it, also after a failure |
| `nmzc_has(ctx, capability)`, `nmzc_disconnect(ctx)`, `nmzc_link_get(ctx, &l)` and `nmzc_link_free(&l)` (its texts: the caller's copies, since round 5d) | a capability of the server (-1: it cannot be reached, and since round 5c `nmzc_failure_get` says why); the connection closed (the next request makes it anew); the connection's state. A server with `no-fixed-limits` (2.3 from round 5c) takes names, tags and counts of any length and number; to one without it a program's own requests keep to the protocol's old limits (names of 64 characters, a label of 24, 4 tags of 24, 64 validations, 16 import files), as the commands do |
| `nmzc_size_fits(ctx, what, v)` | before a request of `nmzc_ask` that carries a size of data (a dimension, a count of rows or elements, an index): 1 = it may go (within 32 bits, or the server reads sizes whole: `wide-sizes`); 0 = not to this server, and `nmzc_failure` says why as a command would (`payload_too_large`, the protocol's message, `what` naming the size); -1 = no server. Within 32 bits it is 1 without connecting (2.3.0) |
| `nmzc_plan(ctx, project, model, batch_in, &batch, &jobs)` (round 5d: `*batch` malloc'd, whole; it was a buffer of n bytes) | the jobs of a model's plan, as `train` and `jobs` choose it (NULL project: the session's), in the plan's order |
| `nmzc_queue_order(jobs, n)` | jobs in the queue's order, as `jobs queue` sorts them (an `order` that is NaN counts as 0) |
| `nmzc_preset_list`, `nmzc_preset_args`, `nmzc_preset_save`, `nmzc_preset_delete`, `nmzc_preset_restore`, `nmzc_shipped_preset` | the presets, as the `preset` command keeps them (the shipped ones written first); `nmzc_preset_args`'s -1 (no such preset, not a preset name) is in `nmzc_failure_get` since round 5c. Round 5d: a preset's `name` and `summary` are whole and malloc'd (`nmzc_preset_list_free`), `nmzc_preset_args` gives the summary as `char **` (malloc'd), and a preset's name is of any length (it was at most 64 characters) |
| `nmzc_devices_get(ctx, &d)` | what `show device --full` tells, with the context's own settings (its texts whole and the library's, readable to the program's end, since 2.3.0) |

### A text built one unit at a time (round 6b)

What `generate TEXT --top N` does, a call per choice, for a program that shows the list itself (NeuroMZ Lab's
list to click): the N most likely next units of a text model (characters or BPE tokens), here on the session's
model and device (the library's `nmz_net_next_units`) or on a server (`models.predict` with the ids, capability
`predict-ids`; an older server is refused, saying so). The text is kept as unit ids: the prime is cut once, as
`tokenize` cuts it, and each chosen id is appended. An empty prime begins after the model's end of a text, as
`generate` begins (that unit is not part of the text).

| | |
|---|---|
| `nmzc_steps_start(ctx, prime, top, &s)` | begin with `prime` (NULL or "": none) and `top` candidates a list (1 or more; no bound but the vocabulary); `*s` the object |
| `nmzc_steps_choose(s, id)` | the candidate `id` added; the next list made. An id that is not in the list is refused |
| `nmzc_steps_top(s, top)` | the list made again with another count (the text as it is) |
| `nmzc_steps_text(s, &n)` | the text so far: the prime and the chosen units' bytes (NUL-terminated; `n` bytes; a byte-level token may end it inside a character) |
| `nmzc_steps_candidates(s, &n)` | the list, the likeliest first: `nmzc_unit` `id`, `label` (as `tokenize` shows it: `␣` a space, `⏎` a line break, `\xNN`), `bytes` and `n_bytes` (what it adds to the text), `p` (0..1, at temperature 1) |
| `nmzc_steps_ids(s, &n)`, `nmzc_steps_count(s)`, `nmzc_steps_tokens(s)` | the text's ids (the prime's, then the chosen), the units chosen, 1 for tokens (0 characters) |
| `nmzc_steps_is_stale(s)` | 1 once a `choose` or `top` was refused because the model changed since `start` (either side); every later call is refused so: begin again. 0 otherwise: a failure then (a timeout) can be tried again |
| `nmzc_steps_end(s)` | freed (before `nmzc_destroy`) |

`start`, `choose` and `top` return 0, or 1 when refused or failed: `nmzc_failure_get` says why as the command
says it (a server's own words in `server_message`), and the text and the list stay as they were. They take the
context's lock as a command does; the getters read the object's memory, good until its next `start`, `choose`,
`top` or `end`. One thread uses an object at a time. A change of the model since `start`, on either side (here
`load`, `new`, `clear`, `vocab remove`; on a server `load NAME`, also of the same name, `new`, `train`, `vocab
remove`, a rename or a delete through this context, another server or profile), is refused on the next `choose`
or `top`: "the session's model is no longer the one this text began with: begin it again". On a server nothing
is downloaded (an empty prime: the server begins after the model's end of a text, as here).

### A walk through the network (round 6c)

What NeuroMZ Lab's network explorer draws, and the CLI's `show stages`, `show weights --stage S` and `show
values` print: a model in **stages** (the library's `nmz_stage`: a layer, or a part of one; a Transformer block's
layer norms, attention q, k, v, its output and ffn layers), each a column of neurons reading another stage (its
`source`, -1 the input) through its lines (`links`: `NMZC_LINKS_NONE`, `DENSE`, `ONE_TO_ONE`, `KERNEL`,
`TABLE`, the library's `nmz_links`). Only the slice asked for is read: here from the session's model in memory or
from a model file at its place (a model bigger than memory), on a server through `models.stages`,
`models.stage_weights` and `models.stage_values` (capability `explore`; an older server is refused, saying so).
Numbers here count from 0 (the CLI's stages and neurons from 1).

| | |
|---|---|
| `nmzc_explore_open(ctx, &e)` | the session's model (here, or on its server) |
| `nmzc_explore_open_file(ctx, path, &e)` | a model file here, read slice by slice without loading it (its first values call loads it whole, the memory check refusing what does not fit) |
| `nmzc_explore_stage_count(e)`, `nmzc_explore_stage(e, s, &st)` | the stages, fixed at open: `nmzc_stage` `name`, `layer`, `source`, `units`, `inputs`, `links`, `kernel`, `has_bias`, `has_values`, `activation` (NULL when A = Z); the strings are `e`'s until close. No lock, any thread |
| `nmzc_explore_weights(e, s, from, count, in_from, in_count, w, bias)` | neurons [from, from + count) of stage s by its inputs [in_from, in_from + in_count): `w` count × in_count × kernel floats (neuron, then input, then the kernel's numbers; NULL: none), `bias` count floats (zeros for a stage without one; NULL: none). A one-to-one stage takes in_from = from, in_count = count and gives count numbers; a table's inputs are token ids |
| `nmzc_explore_values(e, text, n, pos, asks, n_asks)` | one pass over the text's n bytes (`nmzc_text_unescape` reads a typed one as the CLI does: `\n` a line break; an empty text begins after the model's end of a text); for each `nmzc_stage_ask` (`stage`, `from`, `count`, and `input`, `z`, `a`: count floats each, any NULL) its neurons' Input, Z and A at token `pos` (from 0, -1 the last) |
| `nmzc_explore_values_inputs(e, x, n, pos, asks, n_asks)` | the same for a model of numbers: one sample of n numbers |
| `nmzc_explore_labels(e, &n)`, `nmzc_explore_pos(e)` | after a values call: the text's tokens as `tokenize` shows them, and the position read |
| `nmzc_explore_keep(e, max_bytes)` | a model file's net, loaded for a values pass, is kept for the next pass only while its weights take at most max_bytes (-1, the default: until close; 0: freed after each pass) |
| `nmzc_explore_is_stale(e)` | 1 once a call was refused because the model changed since open (here loaded again, trained, its vocabulary edited; on a server a new revision; a file written again); every later call is refused so: open it again |
| `nmzc_explore_close(e)` | freed (before `nmzc_destroy`) |
| `nmzc_text_unescape(typed, &n)`, `nmzc_free(p)` | a typed text read as the CLI reads one (`\n` a line break, `\\` a backslash, any other backslash kept), malloc'd, its length in `n`; `nmzc_free` frees what the layer gave |

`open`, `weights` and `values` return 0, or 1 with `nmzc_failure_get` saying why (a server's own words in
`server_message`); they take the context's lock as a command does. Nothing is kept of a slice: the caller's
buffers hold it. There is no fixed limit on a slice; the memory check (the library's, the server's) is the guard.

### Collections and retrieval (round 6d)

No new calls: a program runs the commands (`nmzc_run`) and reads their steps' JSON, as the CLI's `--json` gives it
(the keys: the CLI's docs/JSON.md). `embed`, `collections create|list|show|add|remove|delete`, `search` and
`generate`/`chat` `--collection NAME [--k N]` (round 6e; `--context NAME` in round 6d) work on the session's server (capability `collections`:
`nmzc_has(ctx, "collections")`; an older server is refused in a sentence, "SERVER runs BUILD, which is older than
collections: WHAT needs a newer server") and here, on files NAME.nmzc of the library's store (and NAME.nmzc.hnsw,
their index). `generate QUESTION --collection NAME --prompt-only` gives the prompt the layout makes and the items it
used without generating ("prompt", "context"), for a program that builds the text itself (`nmzc_steps_start`).

- Progress of `collections add NAME --file FILE...` (run with `progress` set and without `--json`): here
  `NMZC_PROGRESS_LINE` events (fraction of the file, phase "embedding N chunks"); on a server the hash and the
  upload as a dataset's (`NMZC_PROGRESS_BYTES`, READING then SENDING; an upload cut off resumes), then the collect
  job as train's (`NMZC_EVENT_JOB`, `NMZC_PROGRESS_TEXT` lines). `nmzc_request_stop` stops an add here after the
  chunk running (what was added stays), stops an upload (resumable), or leaves the job running (detached).
- The defaults here are `client.conf`'s `collections.chunk_tokens` (256), `chunk_overlap` (32),
  `hnsw_min_items` (20000), `hnsw_m` (16), `hnsw_ef_construction` (200), `hnsw_ef_search` (100),
  `hnsw_rebuild_removed` (20), `compact_removed` (30), `search_k` (10) and `context_k` (4): the server's settings of
  the same names, and `nmzc_profile`'s `coll_*` fields.
- A local collection records its model's file (absolute) and fingerprint: `search` and `add` read that file when
  the session has no model, and refuse another model in the library's sentence; `generate --collection` and `chat
  --collection` search with the collection's own model, which may be another than the one that generates (it is kept
  for the context's next search while its file is unchanged). On a server the collection's own model embeds; a
  current model (`-m NAME`) that is another is refused the same way for `add` and `search` (one
  `collections.describe` first), while `--collection` may generate with another model.
- `search` answers `search_ms`: the search alone (here measured around `nmz_coll_search`, there the server's).
- The layout: the model's `context-layout` (default `{context}{question}`) and `context-item` (default
  `{text}\n\n`, with `{n}`, `{text}` (the item's text without its trailing line ends), `{source}`, `{line}`, `{id}`,
  `{score}`) and `context-k` (`set`, saved with the model; on a server `models.set`'s `context_layout`,
  `context_item`, `context_k`). The items that do not fit the window with the question and the answer's room (the
  length, at most a third of the window) are dropped, the farthest first; the window is the model's, or generate's
  smaller one (`--context N`, a whole number as in 2.2.0, beside `--collection NAME`; round 6d's `--window N`
  synonym is gone). A collection's name may be a plain number (round 6e; round 6d refused one).
- The explorer's `nmzc_explore_pos` of a model of numbers is the position read (0 for a vector stage), not -1:
  the library's `nmz_net_stage_values_at` here, the server's answer (2.3.0 round 6d) or the model's structure
  (an older server).
- `show` of a text model has a `context` line (round 6e) and, in its JSON, `context_settings`: `layout`, `item`
  (`""`: the default) and `k` (0: the default, client.conf's `collections.context_k`); a server's model from its
  structure, as the other settings.

### A server's system settings (round 6e)

No new calls: the `system` command's steps (`nmzc_run`), capability `system-config` (`nmzc_has(ctx,
"system-config")`; an older server is refused in a sentence, "SERVER runs BUILD, which is older than system
settings"). The settings are the keys of the server's config file; an admin's (anyone else: the server's
refusal as it wrote it, `forbidden`).

- `system list [SECTION] [--changed]`: JSON `editable` (bool: the file's `admin.remote_system_settings`), `file`
  (the config file's name, null without one), `file_error`? (the server's sentence when the file as it is now would
  not load) and `settings`: each `{section, key, type, value (absent for a
  secret), default, source (default|file|env|flag), file_value?, restart_pending, applies (now|restart), remote,
  choices?, min?, max?, help, secret?}` as the server sends it (`server.config`). `--changed`: the keys not at
  their default, or whose file differs from what runs.
- `system show SECTION.KEY`: `editable`, `file` and `setting` (one SETTING).
- `system set SECTION.KEY VALUE [...]` / `system unset SECTION.KEY...` (`server.config_set`): the values as
  typed (strings: the server's config parser reads them; unset sends nil); all or none. JSON `settings` (each
  changed key), `restart` (bool: some change waits for the server's restart) and `file`. Refused with the server's
  sentence when the file does not allow changes from a client, for `admin.remote_system_settings` itself, for a
  server without a config file, and for an unknown key or a bad value.
- Locally `system` is refused: system settings are a server's (here the preferences are client.conf's).

The commands that read a server's list (`projects list`, `jobs queue`, `status`, `jobs wait`, `batch list`,
`show progress-status`, `user list`) read every page it sends, with no cap.

## Threads

Two threads may call into one context (round 5d: NeuroMZ Lab does): a call waits while another
thread's call runs in it, so calls into a context run one at a time. `nmzc_link_get` and
`nmzc_session_get` do not wait: while another thread's call runs they give the connection and the
session as the last call left them, and `nmzc_failure_get` the failure of the last call that ended.
What these three and `nmzc_result`/`nmzc_result_text` give is the caller's own copy, made under the
context's lock (`nmzc_link_free`, `nmzc_session_free`, `nmzc_failure_free`, `free`), so nothing of the
context's is read after the lock is given back, and nothing piles up in a context kept for a whole run.
Callbacks run on the thread that called into the context, and may call into it again.
`nmzc_request_stop` may come from anywhere. (Before round 5d these read the context without its lock,
and could read texts another thread's request was freeing.)
