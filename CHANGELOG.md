# Changelog

Notable changes to Echo, Hydro and the OpenJarvis base are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [Unreleased]

### Added

**Structured web reading: the `web_fetch` tool.** Search snippets are
signposts, not sources — agents now have a dedicated tool to read the page
behind a result. Extraction prefers schema.org JSON-LD (`Recipe`, `HowTo`,
`ItemList`, `Article`, `FAQPage`) rendered as clean field data — ingredients
and steps instead of navigation noise — with a readability fallback that
drops ads, cookie banners and boilerplate; the same machinery upgrades the
`web_search` URL-fetch mode. Security posture: the download is streamed
with a hard byte cap, every redirect hop is SSRF-checked, output is always
wrapped in untrusted-content markers (page text is a prompt-injection
surface), the tool is inventoried as `network:fetch` and added to the
taint sink policy alongside `web_search` and `http_request`.

**Search results fenced as untrusted data.** `web_search` output — snippets
and the URL-fetch mode alike — is now deterministically wrapped in
untrusted-content markers, the same fence `web_fetch` applies. Snippets are
attacker-influenced text (SEO injection) exactly like page content, and the
guarantee no longer depends on the heuristic injection scanner firing.
Fixed internal strings ("No results found.") and errors stay unwrapped.

**Spoken measurements in full.** `speakable_text` now expands English
measurement abbreviations when they follow a quantity — "2 tbsp" is read
"2 tablespoons", "350°F" "350 degrees Fahrenheit", ounces, grams,
milliliters and distances likewise. Matching is lowercase-only and
number-adjacent, so "5G" and plain prose survive untouched.

**Human-sounding speech rhythm: spoken lists and dead-air fillers.** Markdown
lists no longer reach the synthesizer as markup — runs of list lines are
rewritten as one punctuated enumeration ("alpha, beta, gamma."), so commas
breathe and ordered-list markers ("1.") are never read aloud as "one point".
The interactive chat voice output (`jarvis chat`) now shares the same
speakable-text pipeline instead of its own drifting copy. While a tool call
runs, the turn no longer freezes in silence: after
`channel.voice.tool_filler_seconds` (default 2.0, 0 disables) one filler
beat plays — "One moment, sir." — at most once per turn, never over speech
already playing or just finished. `channel.voice.tool_fillers` customizes
the phrase pool (string verbatim, TOML array for random picks, `[]` to
silence fillers entirely).

**Semantic end-of-turn detection (Smart Turn v3.2).** Fixed silence budgets
cut speakers off mid-thought — or make them wait through dead air. When a
pause reaches `channel.voice.eot_trigger_seconds` (default 1.0 s), a small
Whisper-encoder ONNX classifier (pipecat-ai/smart-turn-v3, BSD-2, ~8.7 MB,
downloaded into `~/.openjarvis/models/` on first use) judges the trailing
eight seconds of audio — grammar, intonation, pace — in tens of milliseconds
on CPU. In the default `eot_mode = "hold"` the model can only *delay* a
commit: pauses it judges incomplete stay open, re-evaluated as they grow
(`eot_reeval_seconds`) and capped by `eot_max_seconds` (default 4 s), while
the historical `silence_seconds` budget remains the floor — behavior is
never worse than plain silence endpointing. `eot_mode = "commit"`
additionally lets a "complete" verdict end the turn early, but never on a
single verdict: it must persist across one re-evaluation, because speakers
pause after clauses that merely sound finished. Two measurement fixes
compound the gain — frames in the 0.6×–1× `silence_threshold` hysteresis
band (trailing syllables, unvoiced consonants) no longer count as pause
time, and the conservative trigger floor accounts for the model's
English-prosody training misreading French accentual-group pitch drops as
end-of-turn. Set `eot_enabled = false` to fall back to the fixed silence
budget, which also applies automatically when the model is unavailable or
fails mid-turn.

**Coder voice queue and task controls.** Hydro stores approved voice Coder
requests individually in a persistent FIFO queue and returns to conversation
after dispatch. One explicit confirmation normally covers preparation and
the linked bypass-mode Agent Devin launch; preparation-only requests do not
launch it. Voice and the tasks overlay can list, cancel and delete Coder
tasks. Cancellation is cooperative; deletion preserves files and worktrees.
Interrupted work or an uncertain launch is not retried automatically: after
the user verifies all associated work has stopped, **Resolve** records an
unknown outcome as failed and unblocks the queue. The overlay's read-only
loopback endpoints remain accessible to local processes; task mutations
require a per-instance token and a trusted overlay origin.

**Agent names.** Voice requests can refer to Agent Coder, Agent Wolf, Agent
Sherlock and Agent Devin. Explicit requests to list Agent Coder's tasks use a
read-only queue path; speech recognition can still mishear names, especially
with Sherpa/Parakeet, which does not use vocabulary hints.

**Projet Echo — Hydro voice assistant.** This tree supports a hands-free
voice assistant with locally configured speech: `jarvis hydro` runs a
wake-word listener ("Hydro", livekit-wakeword ONNX) feeding
Faster-Whisper or sherpa-onnx STT and Kokoro/Pocket
TTS, with barge-in, a follow-up window and VAD filtering. Voice turns route
through `channel.default_agent` (orchestrator), so the assistant can use the
full `[tools] enabled` whitelist — and a new `managed_agent` tool lets it
delegate tasks to persistent agents in `agents.db` (`run` in a background
thread, `status` for findings). Managed-agent ticks now receive whitelisted
`config_json` tuning (model, `max_turns`, `temperature`, digest
persona/sections/timezone/TTS settings) and `morning_digest` agents get the
same `[digest]` wiring as `jarvis digest`; `MorningDigestAgent` filters
kwargs to its parent's strict signature so executor tool wiring is no longer
dropped by the bare-constructor fallback. Setting
`security.enforce_tool_confirmation = false` auto-approves
confirmation-gated tools (`shell_exec`, `git_commit`, …) on turns without a
confirmation callback and on delegated ticks.

**Devin CLI delegation pipeline.** The `devin_launch` tool starts prepared
Devin coding sessions (`devin -p --permission-mode dangerous`) from a task
id staged by `devin-task prepare` — typically produced by the Coder managed
agent, with DevinWatch polling `~/.openjarvis/devin-tasks/` for outcomes. The tool
sets `requires_confirmation` and is meant to sit in
`[security] confirm_tools`. Direct launches require interactive confirmation;
the Coder dispatcher can use an earlier explicit voice approval for its one
linked task, while other background launches fail closed. It refuses task ids
that are unknown, malformed, or no longer in `prepared` state, and speaks a
custom confirmation prompt naming the target repo.

**Hydro overlays.** `jarvis hydro` now starts a compact always-on-top overlay
showing the voice state, independent of OpenJarvis Desktop (`--no-overlay`
disables it). Delegated tasks appear as pop-ups when they start, need spoken
confirmation, finish or fail; separate windows list all tasks
(`--tasks-overlay`) and live transcripts (`--debug-overlay`). They read an
unauthenticated loopback endpoint (`[channel.voice] ui_port`, default 8010).
The executable is built from `frontend/hydro-overlay`. The voice overlay has a
bottom-right grip toggling between a compact size and an expanded dashboard
with non-sensitive telemetry and overlay shortcuts, while keeping conversation
text in the separate debug overlay. Coder task mutations use a token and trusted
origin rather than the unauthenticated read endpoints.

**Delegated-session hardening.** In the original deployment, the external
`devin-task` wrapper starts dangerous-mode Devin sessions in a GitButler
linked worktree on a dedicated `devin/<id>` branch, separating its working
tree from uncommitted changes in the main checkout (`but commit -b` is
refused inside worktrees). The session
environment carries `DEVIN_TASK_ID`/`DEVIN_TASK_WORKTREE`, which activates
the `devin-task-guard` PreToolUse hook — it blocks pushes, plain-git writes,
destructive GitButler commands and out-of-worktree file writes for delegated
sessions only (interactive sessions unaffected) and logs every decision to
`<task>/guard.log`. Briefs get a mandatory guardrails block injected at
`prepare` time, covered by the sha256 the user confirms at launch. New
wrapper controls: a per-repo concurrency cap (`DEVIN_MAX_PER_REPO`), refs
snapshots at launch with `devin-task verify <id>` to detect any branch
moved or deleted outside the task's own, and `devin-task collect <id>` which
removes the worktree only after surfacing uncommitted residue
(`but worktree remove` refuses to drop it silently). This wrapper and its
guard hook are not included in this repository; their presence and behavior
depend on the local installation and are not an OS sandbox.

**Proactive voice announcements.** `jarvis hydro` now serves a localhost-only
HTTP endpoint (`announce_port`, default 8377) that speaks POSTed text
verbatim through TTS — no LLM round-trip: scripts, timers and task watchers
can make the assistant announce events as they happen instead of polling an
agent on an interval. Playback is serialized with the voice loop and
barge-in applies as usual; `GET /health` reports channel state, and an
optional `announce_token` requires a bearer token on multi-user machines.
The `devin-task` wrapper uses it for event-driven completion notices: its
runner POSTs the outcome the moment a Devin session exits, and the new
`devin-task watch` loop announces what the runner missed (crashed sessions,
tasks finished while Hydro was down) with file-stats polling only.

**Self-echo trigger suppression.** Hydro no longer shuts down or interrupts
itself when its own voice mentions a trigger phrase — reading the
documentation aloud, quoting the user, or speaking verbatim announcements
that contain "hydro out" or the barge-in phrase. Since the assistant knows
exactly what it is saying, every spoken item is remembered from the moment
it hits the speakers until `echo_memory_seconds` (6 s) after playback ends,
and a barge-in or exit match is refused when the phrase appears verbatim in
that memory (`self_echo_suppression`, on by default). Utterances that are
entirely a contiguous echo slice — a phantom turn opened by the echo tail
after playback — are dropped before reaching the agent, so Hydro also stops
answering its own voice. The accepted trade-off: repeating a trigger within
a few seconds of the assistant saying it is ignored once.

**Hydro speaks replies sentence by sentence as they stream.** Voice turns no
longer wait for the full generation before the first TTS chunk: the engine
streams tokens through a sync `stream_full` bridge, completed sentences are
handed to TTS as they arrive (`on_sentence` → `sentence_callback`), barge-in
cancels mid-stream, and `send()` skips re-speaking audio that already
played. The sync bridge falls back to `generate()` on error. First spoken
words now land with the first generated sentence (~0.16 s warm, measured
against a local Ollama model).

**Hydro stays warm while it listens.** During idle wake-word listening the
chat LLM is preloaded and refreshed against Ollama's 5-minute keep-alive
eviction, and the STT/TTS models warm up in the background — the first reply
no longer pays whisper + torch/Kokoro load time (~4 s measured). Barge-in is
acknowledged with a spoken `barge_in_ack` (a random "yes, sir"-style
variant by default, interruptible by a second wake word, `[]` disables),
and the post-barge-in
follow-up window gets its own short `barge_in_timeout_seconds` (2 s) since an
acknowledgement expects an immediate answer.

**Kyutai Pocket TTS backend.** `pocket_tts` joins the `TTSRegistry` with CPU
streaming synthesis, French-first voices and voice cloning; one lazily-loaded
model per language is inferred from the catalog voice ID, with cached voice
conditioning states. Kokoro stays the default and automatic fallback, and the
voice channel streams playback when the backend supports it. `output_device`
is now honored for both TTS playback and the wake beep. The `pocket-tts`
package joins the `voice` extra.

**Ordered model fallback chains.** `[intelligence] fallback_model` plus the
new `fallback_models` list form an ordered chain tried when the configured
model is unavailable — resolution is availability-aware and wired through
startup config, engine preload, `serve`, `ask`, the SDK and `jarvis config`,
so Hydro keeps answering on a servable model instead of failing on a missing
pull.

**Hydro knows where it lives and what it is looking at.** System prompts now
carry a **Working Directory** section — the launch directory, so relative
file-tool paths land where the user started `jarvis hydro` — and a **Project**
section: a compact snapshot of that directory (full top-level listing plus
one-line contents of the important folders, with virtualenvs, `node_modules`
and build output filtered out) and the first lines of the project README.
Both are dynamic suffix sections gated by `system_prompt.include_working_dir`
and `system_prompt.include_project_context` (default `true`), so the cached
prompt prefix stays stable.

**Code turns get a real token budget.** `[intelligence] code_max_tokens`
(default `0` = keep `max_tokens`) gives turns the complexity scorer flags as
code tasks (`has_code`) a larger generation budget, so `file_write` payloads
no longer truncate at the chat-sized limit. An explicit per-call `max_tokens`
always wins.

**Voice-driven file writes ask for a destination.** With
`security.require_write_dir = true`, `file_write` and `apply_patch` refuse
paths that name a file but no folder — a bare `name.py` would silently land
in the working directory. The refusal tells the model to ask the user which
folder to use, so Hydro requests a destination (offered as numbered choices
a spoken answer can pick with a single word) instead of guessing. `~` and
absolute paths always qualify, the persona prompt maps spoken folder names
onto the real project layout, and the file tools now expand `~` so "my
Documents folder" resolves to the home directory.

**Apple Foundation Models (AFM 3)** — a new in-process `afm` engine drives
Apple's `apple-fm-sdk` directly, with no HTTP hop and no second process whose
CPU draw would land inside the same energy measurement window. Install with
`DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer uv sync --extra afm`
(the SDK compiles Swift bindings, so a full Xcode is required), then
`jarvis ask --engine afm --model afm-3-core "..."`. Requires an Apple Silicon
Mac on macOS 26+ with Apple Intelligence enabled.

Token counts are real, via `SystemLanguageModel.token_count` (added in SDK
0.2.1, hence the floor). Because `token_count` rejects a value and
instructions together, both ends are measured against the session transcript:
`prompt_tokens = <transcript before> + <prompt alone>` and
`completion_tokens = <transcript after> - prompt_tokens`.

Two caveats worth reading before comparing AFM numbers to other backends:
`stream_response` yields cumulative snapshots batching roughly 8-10 tokens, so
`ttft` is time-to-first-*chunk* (~450 ms on an M1 Pro) and derived
inter-token latencies are inter-chunk; and the SDK exposes no variant
selector, so `afm-3` / `afm-3-core` / `afm-3-core-advanced` are run labels
only — the framework's dynamic profile chooses what actually executes.
Bench results record `metadata["engine_info"]` (SDK version, context size,
host chip) so a run can be attributed after the fact.

**Eval results record which rail did the work.** Result rows and summaries
previously carried only `energy_joules` and `power_watts`, so nothing in an
eval artifact distinguished a Neural Engine run from an idle GPU, or a
hardware measurement from a modelled estimate. Rows now include the per-rail
breakdown (`cpu`/`gpu`/`dram`/`ane`/`soc`), `energy_basis`, and
`energy_method`; summaries add `energy_joules_by_rail` alongside both. On a
ToolCall-15 run against AFM the ANE rail is the largest single component —
91.7 J of 223.7 J, against 3.0 J on the GPU — which is now visible in the
file rather than only through live instrumentation.

**ANE and whole-SoC energy** — `EnergySample.ane_energy_joules` existed but
died at the monitor boundary. Apple Neural Engine and a whole-SoC total now
flow through `TelemetryRecord`, the SQLite schema (with an `ADD COLUMN`
migration), the aggregator, `TelemetrySession`, eval `TurnTrace`/`QueryTrace`,
and bench metadata, alongside an `energy_basis` marker (`"soc"` on Apple
Silicon, `"gpu"` elsewhere) so downstream repeats the monitor's choice instead
of guessing. This matters because AFM runs predominantly on the ANE: measured
on an M1 Pro, one generation drew 0.98 J on the ANE against 0.014 J on the
GPU rail — 70x — where an MLX matmul on the same machine drew 8.99 J on the
GPU and nothing on the ANE.

**Vision input for `jarvis ask`** — attach images to a query with
`-i`/`--image` (repeatable) or capture the current screen with
`-S`/`--screen`, for vision-capable models such as `gemma3:4b`. Images flow
through `Message.images` into Ollama's `/api/chat` `images` field; text-only
requests are unaffected. A privacy guard warns before any image is sent to a
non-local engine, and the security guardrail now preserves images when it
sanitizes a flagged prompt. Screen capture uses the built-in Windows .NET
stack with `mss`/`Pillow` fallbacks on other platforms. Adds the
`JARVIS_NUM_CTX` environment variable to tune the Ollama context window
(default `16384`).

**sherpa-onnx speech-to-text backend.** `backend = "sherpa-onnx"` runs
NVIDIA Parakeet TDT 0.6B v3 int8 fully on CPU through ONNX Runtime — zero
VRAM, roughly 0.3 s for 5 s of audio — with automatic language detection
across its 25 languages (the `language` hint is ignored). `model` names a
directory under `~/.openjarvis/models/`; the default
`parakeet-tdt-0.6b-v3` comes from
`csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8` on Hugging Face.
Faster-Whisper remains available as `backend = "faster-whisper"`; `beam_size`
and `hotwords` are Whisper-only knobs.

**Pocket TTS tuning surface, and Kokoro leaves the extras.** The `speech.tts_*`
knobs now expose the Pocket TTS generation parameters (temperature, decode
steps, quantize, EOS threshold, noise clamp, frames-after-EOS),
`tts_chunk_tokens` caps upstream segment size for smoother prosody, and
`voice_speed != 1.0` time-stretches through WSOLA with a fade-out tail —
playback is primed against the model's start pop. Kokoro is no longer
installed by the `voice` extra (`uv.lock` shed ~645 locked lines), so
Pocket TTS is the practical local default; `kokoro` stays an optional
backend via `pip install kokoro`.

**Pocket TTS onset cleaning.** Generations opened with a variable head —
~200 ms of digital silence before the first phoneme, or an abrupt
full-level onset at higher sampling temperatures that made the first word
sound clipped. Synthesis now trims bounded leading dead air (20 ms
pre-roll kept, 0.4 s search cap), fades the head in over ~8 ms, and does so
per generation — so every `split_for_speech` chunk boundary benefits, not
just reply starts. Time-to-first-phoneme drops by roughly the trimmed
silence.

**Hydro's voice pipeline is now producer/consumer.** One thread synthesizes
reply sentences ahead into a step queue while a single playback worker drains
them over one persistent audio stream, so lookahead hides TTS generation
latency at phrase boundaries — the stutter between sentences is gone. A
barge-in discards queued synthesis in microseconds. Anti-self-hearing gates
anchor to real playback ends (including the "Yes, sir?" ack tail and tool
confirmations), and `post_playback_gate_seconds` makes the post-playback
mute window configurable.

**Barge-in by phrase, not just by name.** `barge_in_phrase` accepts a string
or a TOML array of trigger phrases (`["ok stop", "wait a minute"]`); each is
matched as whole words on burst-gated STT checks of the playback window —
the listener transcribes only when your voice stands out from the speaker
bleed, drops to a slow safety-net cadence on pure TTS audio, and logs every
transcript at debug level for trigger tuning. `barge_in_ack_semitones`
pitch-shifts the spoken acknowledgement (negative = deeper), and
`barge_in_ack_delay_seconds` (0.6 s) inserts a human beat between cutting
the reply and the ack so it doesn't land on the interrupted tail.
`barge_in_ack` itself takes the same string-or-array form: unset picks one
of eight built-in "yes, sir"-style variants at random, a string is spoken
verbatim, an array is your own pool, `[]` plays nothing.

**Startup greeting and always-listening idle.** `startup_greeting` (default
`true`) answers the session's first wake-word detection with one randomly
picked greeting ("Hello Sir. How can I help you?", "Good day, sir. …")
before listening for the command — barge-in capable, no follow-up window. With
`always_listening`, the wake word only activates the session: the first
detection flips idle into speech detection, and every return to idle
listens for ~0.4 s of sustained speech (threshold tunable via
`idle_speech_threshold`) instead of the wake word — "hydro" is needed once
per `connect()`.

**Voice exit command.** `exit_phrase` (e.g. `"hydro out"`, string or array)
is matched on the raw transcript before the wake word is stripped, so the
phrase can contain the assistant's name. On a match Hydro speaks a farewell
— a random built-in pool by default, or `exit_reply` (string, array, or
`[]` for silence) — then sets `exit_requested` and `jarvis hydro` shuts
down cleanly. With `barge_in_phrase` configured, the exit command is also
heard mid-reply: the barge-in STT listener checks playback transcripts for
it, cuts the reply and goes straight to the farewell. An optional `on_exit`
callback covers embedded uses.

**Gated tools ask aloud on the voice channel.** Confirmation-gated tools
(`requires_confirmation` or `[security] confirm_tools`) now prompt yes/no
aloud on voice turns instead of failing closed — the channel's real
callback wins even when `security.enforce_tool_confirmation = false`, which
still auto-approves on callback-less turns. On managed-agent ticks,
natively gated tools auto-approve while `confirm_tools` entries keep
failing closed.

**`api_key` in per-engine config sections.** `[engine.<name>]` sections
(e.g. `[engine.vllm]`) now accept `api_key`, so keyed local servers work
without exporting environment variables.

**Hydro can hard-mute the microphone on shutdown.** A new
`channel.voice.mute_mic_on_exit` option makes `jarvis hydro` toggle the OS
default audio source through `wpctl` (`@DEFAULT_AUDIO_SOURCE@`): muted before
the capture stream drains on exit phrase or Ctrl+C, and unmuted again on the
next successful connect since Hydro cannot hear through a muted source.
Best-effort — a missing wpctl or failing call is logged, never fatal.

### Fixed

**`jarvis hydro` is now single-instance.** A second launch while one was
already running started a parallel wake-word listener — both instances heard
the wake word and spoke over each other. Hydro now holds a lockfile at
`~/.openjarvis/hydro.lock`; a second `jarvis hydro` prints the running PID
and exits before loading any models. Stale locks (dead or recycled PID,
verified against `/proc/<pid>/cmdline`) are taken over automatically, and
`--check` diagnostics are unaffected.

**Apple Silicon energy was never measured, only modelled.**
`telemetry/energy_apple.py` imported `AppleSiliconMonitor` from
`zeus.device.soc.apple`; no such class has ever existed there. The import
raised on every machine, so the CPU-time fallback -- `wall_clock x TDP x 0.60`
split by four hardcoded ratios -- was the only path that ever ran. It read no
counters and no utilization, so a ten-second sleep and a ten-second generation
produced identical joules, and every Apple Silicon figure in the telemetry DB,
eval traces and `jarvis bench` came from it. Renaming the import would not
have helped: `zeus.device.soc` landed on zeus master after the last zeus
release, so no published `zeus-ml` contains it, and `zeus-ml` has no `apple`
extra either. `energy-apple` now installs `zeus-apple-silicon`, the IOReport
extension zeus itself wraps, which needs no root. Measured on an M1 Pro:
8.24 W under load against 3.72 W idle, where the previous code could not tell
the two windows apart.

`AppleEnergyMonitor.available()` now reports `False` when nothing is
measurable, instead of `True` on any Apple Silicon host, so the factory falls
through rather than letting a model masquerade as a measurement. The estimate
remains reachable through the new `telemetry.allow_energy_estimates` setting
and still reports `energy_method = "tdp_estimate"`.

`snapshot()` is implemented for the first time, so `TelemetrySession`'s
background sampler -- the path agentic evals use -- records real readings
rather than the ABC's empty default. Relatedly, `TelemetrySample` hardcoded
`cpu_power_w = 0.0`, which zeroed CPU power in every eval trace on every
platform.

**`apple_fm` shim reported zero token counts.** It hardcoded zeros with a note
that the SDK did not expose counts; SDK 0.2.1 added `token_count`. Zeroed
`completion_tokens` zeroes throughput, `energy_per_output_token_joules` and
`tokens_per_joule` for everything served through the shim. Streaming responses
now also carry `usage` on the final chunk. The install hint no longer tells
users to clone from GitHub -- `apple-fm-sdk` is on PyPI. System messages become
the session's `instructions` rather than being prefixed onto the prompt as
`[System] ...`, which discarded a distinction the SDK draws and inflated the
prompt-token count.

**`scripts/setup-energy-monitor.sh` did not exist**, though
`jarvis bench --setup-energy` built a path to it and offered to run it -- so
the offer silently did nothing.

**Voice STT no longer hallucinates phantom subtitles.** faster-whisper runs
with an always-on VAD filter and without cross-segment conditioning, so
silence and noise no longer produce invented subtitle text.

**The CLI leaked torch through the colbert backend.** Colbert imports are now
deferred to backend instantiation, keeping numpy/torch out of plain CLI
paths, and the backend accepts `db_path` for interface consistency.

**`make test` broke under ROS environments.** The target now neutralizes
`PYTHONPATH` pollution from ROS installations so the suite runs the same on
robotics workstations.

**Three smaller engine fixes.** Faster-Whisper degrades to CPU int8 on
CUDA OOM instead of failing the turn outright; explicit DuckDuckGo scraping
now falls back through the keyed engines when scraping fails; and an
unavailable upgrade model logs at DEBUG rather than warning on
single-engine setups where no fallback exists.

**Voice replies no longer reopen the audio stream every turn.** The shared
PortAudio stream was closed each time the channel left SPEAKING, so every
reply paid a fresh device negotiation plus the 50 ms priming silence, and
every barge-in paid it again for the acknowledgement. The stream now stays
negotiated for the session: leaving SPEAKING only `stop()`s it (the
buffered tail still drains), barge-in `abort()` discards the buffer but
keeps the stream, and the next write restarts it in ~0 ms. The stream is
also opened with `latency="low"` (~9 ms vs ~35 ms reported buffer on
ALSA/PipeWire, with a fallback for devices that reject the hint), shaving
the audio-path delay further.

**Markdown tables and over-long sentences no longer break Pocket TTS.** A
reply containing a `| ... |` comparison table reached the synthesizer as
one giant unbreakable chunk — table rows carry no sentence punctuation —
so the upstream text chunker overran its token budget ("generation may
skip words", "maximum generation length reached without EOS") and the
reply was cut off mid-table while raw pipes were read aloud.
`speakable_text` now flattens table rows into speakable lines
("Issue, Le Pen, Attal." — separators dropped) so each row becomes its
own sentence-sized chunk, and `_item_audio_steps` additionally caps any
remaining chunk at ~3.5 chars per configured `tts_chunk_tokens` (200 chars
at the upstream default), splitting at clause boundaries. Pieces of a
split sentence play back-to-back: punctuation-aware pauses still only
fire at real sentence boundaries.

### Security

**Coder prepares Devin tasks without a shell.** Two new tools let managed
agents drop `shell_exec` entirely: `devin_task` wraps the non-destructive
`devin-task` subcommands (`prepare`, `status`, `list` — it has no
code path that can start a session; that stays exclusive to the
confirmation-gated `devin_launch`), and `file_list` provides a bounded,
`allowed_dirs`-scoped directory listing so repo exploration no longer
needs `ls`/`find`. `devin_task` requires `file:write`; `file_list`
requires `file:read`.

**Devin sessions are concurrency-capped in the original deployment.** Its
external `devin-task start` wrapper refuses launches beyond `DEVIN_MAX_RUNNING` (default 2)
concurrent sessions under an `flock` — each session holds a systemd scope
with its own CPUQuota/MemoryMax, so unbounded parallelism could recreate
the memory pressure the caps prevent. Sessions get `TasksMax=512`
(`DEVIN_TASKS_MAX`) against fork bombs, and a per-task `TMPDIR` since
user scopes reject `PrivateTmp`. `DEVIN_SANDBOX=1` can opt sessions into
`devin -p --sandbox`, but it stays off by default: on a real task it
forced autonomous permission mode (confirmable writes rejected) and its
bwrap loopback setup failed (`Failed RTM_NEWADDR`), breaking exec.
DevinWatch lost `shell_exec` from its toolset — monitoring only needs
`file_read` and `git_*`, and background ticks auto-approve
confirmation-gated tools when `enforce_tool_confirmation = false`.

**WebSocket API keys no longer appear in request URLs.** Browser clients now
send a marked, base64url-encoded credential through
`Sec-WebSocket-Protocol`; programmatic clients can continue to use an
`Authorization: Bearer <key>` handshake header. The encoding only makes the
credential safe for WebSocket protocol syntax and does not encrypt it, so use
`wss://` for remote connections.

The former `?token=<key>` WebSocket authentication path is no longer accepted.
Custom browser clients must migrate to the `openjarvis.auth.v1` subprotocol
format documented in the API server guide.

## [1.0.2] - 2026-05-24

A patch release that fixes a packaging bug which broke the v1.0.1
wheel on PyPI, silences a noisy startup warning, restores a working
install path while `openjarvis.ai` is down, improves desktop
first-boot diagnostics on Windows, and ships the RAM-detection fix
for Windows that missed the v1.0.1 cutoff.

### Fixed

**`openjarvis/traces/` missing from the v1.0.1 PyPI wheel** (#372).
The `.gitignore` carried an unanchored `traces/` pattern, which
hatchling honored at wheel-build time and matched the runtime module
`src/openjarvis/traces/` — silently dropping the whole package. Every
fresh `pip install openjarvis==1.0.1` then failed at import with
`ModuleNotFoundError: No module named 'openjarvis.traces'` on the
first `jarvis ask`, learning, or server call. Anchored the pattern to
`/traces/`. Verified: a clean `uv build` now produces a wheel
containing all four `traces/` files.

**`pynvml` deprecation `FutureWarning` on every command** (#389).
Switched the dependency from the legacy `pynvml` package to NVIDIA's
official `nvidia-ml-py` (same `pynvml` module name, no warning shim),
and added defensive `warnings.filterwarnings` at every `import pynvml`
site to suppress the warning even when `pynvml` is pulled in
transitively.

**Windows RAM detection returning `0.0 GB`** (#373). The Windows
branch of `_total_ram_gb()` (via `GlobalMemoryStatusEx`) landed after
the v1.0.1 cutoff, so v1.0.1 users still saw `0.0 GB` from `jarvis
init`. Now shipping in the wheel. A new `windows-latest` CI job runs
the real `GlobalMemoryStatusEx` path on every PR as a regression
guard.

**Desktop first-boot hung on "did not become healthy in time"**
(#331). The Tauri boot path ran `uv sync` with stderr discarded and
the exit code ignored, so a failed dependency install surfaced only
as a generic 600-second health-check timeout. Now captures stderr,
checks the exit status, and surfaces the actual `uv sync` error
(with the diagnostic tail) before the long wait. The error-formatting
logic is covered by unit tests.

### Changed

**Install URL moved to GitHub Pages** (#337, #352). The documented
`openjarvis.ai/install.sh` URL was failing with `sslv3 alert
handshake failure` (the domain is community-operated and had a broken
TLS config). The canonical installer is now served from the
project-controlled GitHub Pages site at
`https://open-jarvis.github.io/OpenJarvis/install.sh`, generated from
the same `scripts/install/install.sh` at docs-build time. The README
also documents the WSL2 path for Windows and the `uv` prerequisite
for the desktop binary, and the installer bails early with a clear
message when run under Git Bash / MSYS2 / Cygwin.

## [1.0.1] - 2026-05-17

A patch release that closes the auto-update gap so the analytics
module added in #351 actually reaches users on the desktop, adds
runtime opt-out for that analytics, fixes the misleading upgrade
hint the CLI was printing, and lands the ACE optimizer alongside
DSPy and GEPA.

### Added

**ACE agent optimizer** (`learning/agents/ace_optimizer.py`). Adds
[ACE](https://github.com/ace-agent/ace) as a third agent-learning
policy alongside DSPy and GEPA. Where DSPy bootstraps few-shot
examples and GEPA evolves prompt populations, ACE evolves a textual
*playbook* of strategies the agent reads at inference time, updated
by a Generator / Reflector / Curator triad. Pick via
`[learning.agent] policy = "ace"`. Setup is manual (ACE isn't on
PyPI and isn't a properly-packaged Python project as of v1.0.1) —
see `docs/learning/ace.md` for the install path and trace-adapter
behavior.

**`jarvis self-update`** subcommand. Detects how OpenJarvis was
installed (pip, uv tool, editable git checkout) by inspecting
`openjarvis.__file__`, then runs the right upgrade command. Supports
`--check` (print the command without running) and `-y` (skip the
confirmation prompt). The post-command "new version available" hint
now points users at this command instead of guessing at the right
flow.

**Desktop auto-update endpoint wired to the rolling
`desktop-latest` GitHub release.** The Tauri updater plugin was
configured on the build side (`createUpdaterArtifacts: true`,
`includeUpdaterJson: true`, signing key in `TAURI_SIGNING_PRIVATE_KEY`)
but inert on the runtime side (`active: false`, `endpoints: []`). The
installed desktop app would never check. Both are now fixed; the app
polls `releases/download/desktop-latest/latest.json` every 30 minutes
and signature-verifies downloads against the minisign pubkey baked
into the app. Full flow, key-rotation runbook, and dev escape hatch
(`OPENJARVIS_NO_UPDATER=1`) documented in `docs/desktop-auto-update.md`.

**Analytics env-var opt-out** (`DO_NOT_TRACK`, `OPENJARVIS_NO_ANALYTICS`).
Tanvir's analytics module (#351) only respected the
`[analytics] enabled` config-file setting. Both env vars are now
honored in `is_analytics_enabled()` and in the install.sh beacon
script. Any truthy value (`1`, `true`, `yes`, `on`) disables for
that process; env opt-out takes precedence over the config file.
Documented under a new "Opting out" section in `docs/telemetry.md`.

### Changed

**Version-check trigger widened.** The "new version available" hint
in `_version_check.py` used to fire only on `{ask, chat, serve}` and
hardcoded the wrong upgrade command (`git pull && uv sync` — only
correct for editable installs). Now fires on every interactive
command (`doctor`, `init`, `quickstart`, `model`, `agents`, `skill`,
`memory`, `bench`, `telemetry`, `config`, `eval`, `optimize`, plus
the original three) and uses install-detection to print the right
upgrade command. Honors `JARVIS_NO_UPDATE_CHECK=1` and `CI=true` to
stay silent in automation.

**Desktop app version bumped 0.1.0 → 1.0.1** across
`tauri.conf.json`, `frontend/package.json`, and
`frontend/src-tauri/Cargo.toml` so the Python and desktop release
streams are aligned and the auto-updater has a real version to
compare against.

### Migration from 1.0.0

- **Importing `is_analytics_enabled`?** Same signature; behavior now
  short-circuits on env opt-out before checking the config. Callers
  that want the raw "is the config flag set" semantic should read
  `cfg.enabled` directly.
- **Editable-git users running `jarvis self-update`** get the
  detected `git pull && uv sync` command pointed at their actual
  checkout, not `~/OpenJarvis`. If you'd come to rely on the
  hardcoded path, update your muscle memory.

## [1.0.0] - 2026-05-15

The five-primitive architecture (Intelligence, Engine, Agents,
Tools & Memory, Learning) is now stable, with efficiency and
on-device learning as first-class capabilities alongside accuracy.
Companion blog post:
[From Minions to OpenJarvis: A Retrospective on Two Years in Local AI](https://hazyresearch.stanford.edu/blog/2026-05-19-minions-to-openjarvis-retrospective).

### Highlights

**Five composable primitives.** Intelligence, Engine, Agents, Tools & Memory,
and Learning each sit behind a single typed interface — any slot is
substitutable without touching the rest. The composition layer is
`JarvisSystem` in `src/openjarvis/system.py`, driven by a TOML config.

**Built-in agents across three execution modes.** Eight agents spanning a
single-turn chat baseline, a deep-research agent with inline citations,
a CodeAct-style coder, and a continuous monitor with memory compression
for long-horizon workflows. Execution modes cover on-demand, scheduled,
and continuous.

**Starter presets.** Eight preset configs installable via
`jarvis init --preset <name>` bundle an agent with a hardware-appropriate
engine, connectors, and tools. Variants cover Apple Silicon, Linux GPU
servers, and CPU-only laptops, plus a quickstart for LLM-guided spec search.

**Inference engines.** Four first-class local engines (Ollama, vLLM, SGLang,
llama.cpp) and five cloud providers (OpenAI, Anthropic, Google Gemini,
OpenRouter, MiniMax) sit behind a single `Engine` interface. Discovery
in `engine/_discovery.py` picks a sensible default per host.

### Added — hybrid local-cloud capabilities

**Per-query routing via a query-complexity analyzer**
(`src/openjarvis/learning/routing/complexity.py`). Produces a 0.0–1.0
complexity score with code/math/reasoning signals and a suggested token
budget, populating `RoutingContext` so easy queries stay local and only
queries that need frontier capability escalate.

**LLM-guided spec search** (`src/openjarvis/learning/spec_search/`).
`SpecSearchOrchestrator` wires diagnose → plan → execute → gate into a
single learning session: a frontier model reads traces, proposes
coordinated edits across all five primitives, and a held-out benchmark
gate (`gate/benchmark_gate.py`, `gate/regression.py`, `gate/cold_start.py`)
accepts only non-regressing edits. Ships with the `spec-search-quickstart`
preset and a runnable tutorial at `examples/openjarvis/spec_search_quickstart.py`.

**Six hybrid coordination paradigms** in `src/openjarvis/agents/hybrid/`.
Each paradigm pairs a local student with a frontier cloud teacher under
a different orchestration shape, as `LocalCloudAgent` subclasses:

- `minions` — reactive single-local + single-cloud loop
- `conductor` — static DAG planner
- `advisors` — executor ↔ advisor loop
- `archon` — generate → rank → fuse
- `skillorchestra` — per-query router across local skills
- `toolorchestra` — RL'd local model with a tool pool

A runner CLI (`python -m openjarvis.agents.hybrid.runner --cell <name>`)
and a 35-cell experiment registry (one TOML per method × benchmark ×
model triple) let researchers run, score, and compare these on equal
footing. Includes a Modal-backed SWE-bench-Verified harness scorer
(`evals/scorers/swebench_harness.py`).

### Added — efficiency as a first-class constraint

**Hardware-agnostic energy telemetry at 50ms resolution** across NVIDIA
(`telemetry/energy_nvidia.py`), AMD (`telemetry/energy_amd.py`), Apple
Silicon (`telemetry/energy_apple.py`), and Intel RAPL
(`telemetry/energy_rapl.py`). Energy, dollar cost, FLOPs, and latency
are treated as evaluation targets alongside accuracy.

**Instrumentation for FLOPs, batch, steady-state, ITL, phase energy, and
vLLM-specific metrics.** Joined per-query by the aggregator
(`telemetry/aggregator.py`) so traces carry accuracy + efficiency together.

### Added — local learning loop

**Closed-loop optimization across the stack** — model weights via SFT
(`learning/intelligence/sft_trainer.py`) and GRPO
(`learning/intelligence/grpo_trainer.py` plus an orchestrator-specific
variant under `learning/intelligence/orchestrator/`), prompts via DSPy
(`learning/agents/dspy_optimizer.py`), agent logic via GEPA
(`learning/agents/gepa_optimizer.py`), and engine + stack configuration
via LLM-guided spec search. `LearningOrchestrator` coordinates triggers
and applies optimizer overlays at discovery time so improvements compound
across primitives.

### Added — cross-framework evaluation

**External agentic-framework evaluation via subprocess.** The
`evals/backends/external/` subpackage wraps Hermes Agent and OpenClaw as
one-shot subprocess backends behind the existing `InferenceBackend` ABC.
The `evals/comparison/` toolkit provides path + commit-pin enforcement
(`third_party.py`), config templating (`make_configs.py`), and LaTeX
table generation (`table_gen.py`).

Ships with a new optional extra `framework-comparison` (depends on
`polars`), a `live_external` pytest marker for integration tests
requiring real foreign-framework installations, and a `ToolOrchestra`
evaluation dataset (`evals/datasets/toolorchestra.py`) alongside the
existing 30+ benchmark suite.

### Added — Skills System (Plans 1, 2A, 2B)

- **Skills core** — every skill is a tool. Skills appear in a system prompt catalog, agents invoke them on demand, content (pipeline results, markdown instructions, or both) gets injected into context.
  - `SkillManifest` + `SkillStep` types with tags, depends, invocation flags, markdown content
  - `SkillManager` — discovery, precedence resolution, catalog XML generation, tool wrapping
  - `SkillTool(BaseTool)` — auto-extracts parameters from step argument templates
  - `SkillExecutor` — sequential pipeline execution with sub-skill delegation
  - Dependency graph with cycle detection, max depth enforcement, capability unions
  - Security: four trust tiers (bundled/indexed/unreviewed/workspace), capability-gated enforcement
  - Skill index module for git-backed registry search

- **agentskills.io spec adoption** — canonical `SKILL.md` format with YAML frontmatter following the [agentskills.io](https://agentskills.io/specification) open standard.
  - `SkillParser` with strict spec validation + tolerant field mapping via `FIELD_MAPPING` table
  - `ToolTranslator` for external tool name translation (Bash -> shell_exec, Read -> file_read, etc.)
  - Source resolvers: `HermesResolver`, `OpenClawResolver`, `GitHubResolver`
  - `SkillImporter` with provenance tracking (`.source` metadata files), optional script import
  - Sourced subdirectory layout (`~/.openjarvis/skills/<source>/<name>/`)

- **Skills learning loop** — trace tagging, pattern discovery, DSPy/GEPA optimization.
  - Trace metadata tagging: `skill`, `skill_source`, `skill_kind` flow through ToolExecutor -> TraceCollector -> TraceStep
  - `SkillDiscovery` wired into `SkillManager.discover_from_traces()` with kebab name normalization
  - `SkillOptimizer` — per-skill DSPy/GEPA wrapper that buckets traces and writes sidecar overlays
  - `SkillOverlay` — sidecar storage at `~/.openjarvis/learning/skills/<name>/optimized.toml`
  - `SkillManager._load_overlays()` applies optimized descriptions + few-shot examples at discovery time
  - `LearningOrchestrator._maybe_optimize_skills()` — opt-in auto-trigger

- **Skills benchmark harness** — 4-condition PinchBench evaluation.
  - I3 fix: `skill_few_shot_examples` wired through SystemBuilder -> `_run_agent` -> `ToolUsingAgent` -> `native_react.REACT_SYSTEM_PROMPT`
  - `SkillBenchmarkRunner` — 4-condition x N-seed x M-task sweep with markdown report
  - `JarvisAgentBackend` accepts `skills_enabled` and `overlay_dir` kwargs
  - Conditions: `no_skills`, `skills_on`, `skills_optimized_dspy`, `skills_optimized_gepa`

- **CLI commands:**
  - `jarvis skill list` / `info` / `run` / `install` / `sync` / `sources` / `update` / `remove` / `search`
  - `jarvis skill discover` — mine traces for recurring tool patterns
  - `jarvis skill show-overlay` — inspect optimization output
  - `jarvis optimize skills` — run DSPy/GEPA per-skill optimization
  - `jarvis bench skills` — run the PinchBench skills benchmark

- **Agent prompt improvement:**
  - `native_react.REACT_SYSTEM_PROMPT` now includes "Using Skills" guidance that teaches agents to distinguish executable vs. instructional skill responses
  - `{skill_examples}` placeholder for optimized few-shot example injection

- **Configuration:**
  - `[skills]` section: `enabled`, `skills_dir`, `active`, `auto_discover`, `auto_sync`, `max_depth`, `sandbox_dangerous`
  - `[[skills.sources]]` section: `source`, `url`, `filter`, `auto_update`
  - `[learning.skills]` section: `auto_optimize`, `optimizer`, `min_traces_per_skill`, `optimization_interval_seconds`, `overlay_dir`
  - `SkillSourceConfig` and `SkillsLearningConfig` dataclasses

- **Documentation:**
  - `docs/user-guide/skills.md` — comprehensive user guide
  - `docs/architecture/skills.md` — technical deep-dive
  - `docs/tutorials/skills-workflow.md` — end-to-end tutorial
  - `docs/getting-started/configuration.md` — expanded with skills config sections
  - `CLAUDE.md` — updated architecture section

### Examples & Tutorials

- `examples/openjarvis/spec_search_quickstart.py` — runnable end-to-end
  LLM-guided spec search session.
- `docs/user-guide/llm-guided-spec-search.md` — paper-aligned user guide.
- `docs/architecture/learning.md` — Learning primitive deep-dive covering
  routing, spec search, optimizers, and the orchestrator.
- `docs/tutorials/` — code-companion, deep-research, messaging-hub,
  scheduled-ops, and skills-workflow walkthroughs.
- `src/openjarvis/agents/hybrid/registry/*.toml` — 35-cell registry of
  paradigm × benchmark × model experiments.

### Migration from 0.x

- **`learning/distillation/` is now `learning/spec_search/`.** The
  subsystem was renamed to match the LLM-guided spec search semantics
  documented in the companion paper. Update any imports
  (`from openjarvis.learning.distillation.*` →
  `from openjarvis.learning.spec_search.*`). The `jarvis distillation`
  CLI command is removed; use `spec_search`-prefixed config keys instead.
- **`_third_party.toml` no longer ships default paths.** Set
  `HERMES_AGENT_PATH` and `OPENCLAW_PATH` env vars to point at your
  local checkouts before running the framework-comparison harness;
  missing or empty paths now raise `ThirdPartyNotFoundError` with an
  actionable hint.
- **Engine `generate_full` return shape extended.**
  `JarvisAgentBackend.generate_full` and `JarvisDirectBackend.generate_full`
  now return the spec §6.2 extended fields (`energy_joules`,
  `peak_power_w`, `tool_calls`, `turn_count`, `framework`,
  `framework_commit`, `error`). Existing callers that didn't read these
  fields are unaffected; new callers can rely on cross-framework parity.

### Fixed

- **Trace metadata flow** — `ToolResult.metadata` now propagates through `TOOL_CALL_END` event to `TraceStep.metadata` (was silently dropped at the event-bus boundary).
- **TaintSet JSON serialization** — `ToolExecutor._json_safe_metadata()` filters non-JSON-serializable values (like `TaintSet`) from event payloads before they reach `TraceStore`.
- **Non-dict YAML frontmatter** — source resolvers handle `yaml.safe_load()` returning a string instead of a dict (discovered on real OpenClaw imports).
- **OpenClaw category/name queries** — `jarvis skill install openclaw:owner/slug` now correctly splits into category + name match.
- **SkillDiscovery trace compatibility** — `_extract_tool_sequence` reads from `step.input["tool"]` (the actual `TraceStep` format), not the nonexistent `step.tool_name` attribute.
- **LearningOrchestrator skill trigger** — `_maybe_optimize_skills` runs BEFORE the SFT-data short-circuit (skills are tagged via trace metadata, not mined as SFT pairs).
- **PinchBenchScorer constructor** — `SkillBenchmarkRunner` constructs `PinchBenchScorer(judge_backend, model)` instead of no-args.
- **EvalRunner results access** — reads per-task data from `eval_runner.results` property, not nonexistent `summary.results`.
