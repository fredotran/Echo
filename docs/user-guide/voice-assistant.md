# Voice Assistant (Hydro)

OpenJarvis can run as an always-on, hands-free voice assistant through the
`voice` channel: the microphone listens for a wake word — or, once
`always_listening` activates the session, for any sustained speech — the
utterance is transcribed locally, the configured agent answers with the
usual session/memory context, and the reply is spoken through the local
TTS backend. The default assistant name is **Hydro**.

```text
microphone (16 kHz)
  → wake word detection (livekit-wakeword, local ONNX)
  → utterance capture with semantic end-of-turn detection (Smart Turn, local ONNX)
  → sherpa-onnx Parakeet / Faster-Whisper transcription (local)
  → JarvisSystem / agent / sessions / memory
  → LLM reply streamed sentence by sentence
  → sentence-split, markup-free speech
  → Pocket TTS synthesis (local; Kokoro optional)
  → speaker
```

The voice channel does not write raw microphone audio to disk: frames live
in a bounded in-memory ring buffer and are discarded as they are processed.
Transcripts and tool results may be retained by other configured components.
STT and TTS can run locally, but the configured language model and tools may
use a network; Devin's model calls run remotely.

## Hydro voice overlay

`jarvis hydro` starts a separate, always-on-top Hydro overlay and closes it
when Hydro stops. It does not start or require OpenJarvis Desktop or
`jarvis serve`. Closing the overlay does not stop Hydro; restart Hydro to
show it again. Use the title bar's minimize button to send it to the taskbar
and restore it from there, or drag the panel to move it. Click the bottom-right
grip to switch between two sizes: the compact panel keeps only the state visual
and label, while the expanded dashboard adds microphone and output levels,
channel, session and uptime details, and shortcuts to the tasks and transcript
overlays. Buttons and scrollbars remain interactive.
A compositor is needed for window transparency.
**Listening** shows a radar with the microphone level, **Thinking** a rounded
panel with shapes turning between cube and circle, and **Speaking** a
constellation with a waveform driven by voice output. **Listening** and
**Speaking** share the same panel shape. An eclipse marks a muted
microphone; a cracked planet marks voice errors and failed tasks.
The compact panel shape and the visual elements transition smoothly between
states; the expanded layout simplifies the outer shape so its telemetry remains
usable. Reduced-motion settings disable these animations.
The voice overlay does not display conversation text. Its **≡** button opens
or closes a separate debug overlay with the live transcript, state and audio
levels; `jarvis hydro --debug-overlay` opens it at startup. It also shows
utterances ignored as echoes of Hydro's own speech. The last 200 entries are
kept in memory until Hydro stops and are never written to disk by this feature.

Delegated tasks appear as pop-ups in the top-right corner of the screen, without
taking keyboard focus: briefly when a task starts and when it finishes or fails,
and for as long as Hydro waits for your spoken confirmation. **×** dismisses a
pop-up until the task's status changes. Pop-ups need the voice overlay to be
open (it can be minimized) and are not shown while the tasks overlay is open.

The **✓** button opens or closes the tasks overlay, also available at startup
with `jarvis hydro --tasks-overlay`. It lists the last 50 spoken requests that
made Hydro use a tool (coding, web search, managed agents and so on) with their
steps, status and short result. Managed agents and Devin sessions are followed
after Hydro has answered. Plain conversation is not listed. Coder tasks persist
across restarts; other entries are cleared when Hydro stops. Coder tasks have
**Cancel**, **Delete** and, when recovery is possible, **Resolve** buttons.
Each action requires confirmation; **Retry cancel** is available while an
earlier cancellation remains pending. These controls require the standalone
native overlay.

Long names and the
status area can be scrolled with the keyboard. The window has a minimum size
to keep controls visible.

Build the standalone executable once. On Ubuntu 24.04+ or Debian 12+,
install the system packages listed in `frontend/requirements-ubuntu.txt`
from the repository root:

```bash
sudo apt-get update
xargs -r sudo apt-get install -y -- < frontend/requirements-ubuntu.txt
cd frontend
npm ci  # only needed when frontend dependencies are not already installed
npm run build:tauri
cd hydro-overlay
cargo build --release
```

Node.js, npm, Rust and `uv` are separate prerequisites; JavaScript and Rust
dependencies are specified in `frontend/package-lock.json` and
`frontend/hydro-overlay/Cargo.lock`. Run `jarvis hydro` from your usual environment;
it finds `frontend/hydro-overlay/target/release/hydro-overlay` in a source checkout
or an executable named `hydro-overlay` on `PATH`. Rebuild the overlay after
changing its frontend or native code. If the executable or graphical display
is unavailable, Hydro warns and continues without the overlay. Use
`jarvis hydro --no-overlay` for a headless session.

Hydro exposes a status endpoint on
`127.0.0.1:8010`; set `[channel.voice] ui_port` or pass `--ui-port` to
choose another port. If busy, Hydro tries the next ten ports and passes the
actual port to its overlay. The endpoint exposes state, audio levels, and
recent transcript text (`/voice/debug` returns the last 200 entries) and
delegated tasks with their results (`/voice/tasks`), not audio. The read-only
endpoints have no authentication: **other local processes can read them**.
Coder task changes require a per-instance token stored in a private local file,
as well as a trusted overlay origin. Do not run Hydro and a voice channel
in `jarvis serve` against the same microphone.

## Requirements

```bash
uv sync --extra speech --extra voice   # or: pip install 'openjarvis[speech,voice]'
sudo apt install libportaudio2         # espeak-ng only if you use the kokoro backend
```

- `speech` provides microphone input and both local STT backends —
  Faster-Whisper and sherpa-onnx (Parakeet TDT, CPU-only).
- `voice` provides Pocket TTS, audio playback, and `livekit-wakeword` for
  wake word inference. Kokoro remains an optional backend but is no longer
  installed by the extras.
- `libportaudio2` is the system library sounddevice needs for microphone and
  playback.
- `espeak-ng` is only needed by the optional Kokoro backend, for
  out-of-dictionary pronunciation.

## Training the wake word model

Wake word detection uses [livekit-wakeword](https://github.com/livekit/livekit-wakeword)
(Apache 2.0). Detection runs fully locally through ONNX Runtime — no account,
no network, no GPU. **Training** the custom model is a one-time step that
generates speech samples through LiveKit Inference TTS, which requires a free
LiveKit Cloud project. Your audio never leaves the machine afterwards; the
generated `.onnx` model is entirely self-contained.

1. Create a free project at [cloud.livekit.io](https://cloud.livekit.io) and
   export the credentials:

   ```bash
   export LIVEKIT_URL=... LIVEKIT_API_KEY=... LIVEKIT_API_SECRET=...
   ```

2. Install the training CLI (Python 3.12+; a CUDA GPU helps — training falls
   back to CPU otherwise):

   ```bash
   uv tool install --python 3.13 "livekit-wakeword[train]"
   ```

3. In an empty directory, generate samples and train. Use `--language fr`
   for French pronunciation:

   ```bash
   mkdir ~/hydro-wake && cd ~/hydro-wake
   livekit-wakeword setup --wakeword "hydro" --language fr --eval
   livekit-wakeword train --wakeword "hydro" --type standard
   livekit-wakeword eval --wakeword "hydro"
   livekit-wakeword export --wakeword "hydro"
   ```

   Training takes roughly 10–20 minutes on a modern GPU. The `eval` step
   reports the false-accept/false-reject trade-off so you can pick
   `wake_threshold` sensibly.

4. Copy the resulting ONNX model and configure OpenJarvis:

   ```bash
   mkdir -p ~/.openjarvis/wake_words
   cp hydro.onnx ~/.openjarvis/wake_words/
   ```

Short wake words trigger more false activations. If "hydro" alone proves too
eager, retrain with a two-word phrase such as "hey hydro" — no code change is
needed, only a different model file.

## Configuration

```toml
[channel]
enabled = true            # only needed for the `jarvis serve` path
default_channel = "voice" # only needed for the `jarvis serve` path
default_agent = "orchestrator"

[channel.voice]
assistant_name = "Hydro"
wake_model_path = "~/.openjarvis/wake_words/hydro.onnx"
wake_threshold = 0.5        # raise toward 0.7 if false activations occur
silence_seconds = 1.2       # trailing silence that ends your turn
eot_enabled = true          # semantic end-of-turn detection (Smart Turn ONNX);
                            # false falls back to the fixed silence budget
eot_mode = "hold"           # "hold": the model only holds incomplete pauses
                            # open — the silence budget still decides;
                            # "commit" also lets a persistent complete
                            # verdict end the turn early
eot_threshold = 0.7         # probability at or above which a pause is
                            # judged end-of-turn
eot_trigger_seconds = 1.0   # pause length before the first evaluation —
                            # effectively the commit floor
eot_max_seconds = 4.0       # hard cap on a pause the model holds open
eot_reeval_seconds = 0.5    # pause growth between re-evaluations
follow_up_seconds = 15.0    # reply window without repeating the wake word
startup_timeout_seconds = 8.0
max_utterance_seconds = 30.0
acknowledgement_beep = true
barge_in = true             # say the wake word mid-reply to interrupt it
barge_in_phrase = ""        # e.g. "ok stop" — STT keyword barge-in instead
                            # of the wake word; a TOML array gives several
                            # triggers: ["ok stop", "attends"] (see notes)
barge_in_ack = ""         # spoken ack after a barge-in: "" picks one of the
                            # 8 built-in variants at random; a string is spoken
                            # verbatim; a TOML array picks from your own list;
                            # [] disables the acknowledgement
barge_in_ack_semitones = 0.0  # pitch shift on the ack only — negative is
                            # deeper (-2 ≈ two semitones down), duration kept
barge_in_ack_delay_seconds = 0.6  # human beat between cutting the reply and
                            # the ack — 0 speaks immediately
startup_greeting = true       # one random greeting on the first wake word;
                            # interruptible like any reply
always_listening = false      # after the first wake, sustained speech opens
                            # a turn — no need to repeat the wake word
idle_speech_threshold = 0     # 0 = reuse silence_threshold; raise in noisy
                            # rooms so background sound can't open turns
exit_phrase = ""             # e.g. "hydro out" — voice command that says
                            # goodbye and shuts the channel down (string or
                            # TOML array like barge_in_phrase)
exit_reply = ""              # spoken before exit: empty = random built-in
                            # farewell, string = exact, array = random pick,
                            # [] = exit silently
barge_in_timeout_seconds = 2.0  # max wait for your answer after the ack
sentence_pause_ms = 0       # pause between spoken sentences ("?"/"…" take 2x)
tool_filler_seconds = 2.0   # dead-air filler while a tool runs: after this
                            # many silent seconds, one short beat ("One
                            # moment, sir.") — at most once per turn; 0 disables
tool_fillers = ""           # filler phrase pool: "" picks a built-in beat at
                            # random; a string is spoken verbatim; a TOML
                            # array picks from your own list; [] silences fillers
post_playback_gate_seconds = 0.4  # mic muted this long after speech ends —
                            # raise on loud speakers, lower for headphones
self_echo_suppression = true   # refuse trigger matches that appear verbatim
                            # in what Hydro itself just spoke — reading a doc
                            # or announcement aloud no longer self-interrupts
echo_memory_seconds = 6.0     # how long spoken text counts as echo after
                            # playback ends (must cover STT lag)
llm_warm = true             # preload the chat LLM while idle, keep it resident
llm_keep_alive = "30m"      # Ollama unload delay; "-1" = never unload
announce_port = 8377        # localhost HTTP endpoint that speaks POSTed text
                            # verbatim (no LLM) — scripts/watchers use it for
                            # proactive announcements; 0 disables
announce_token = ""         # optional bearer token for the announce endpoint;
                            # empty = any local process may use it

[speech]
backend = "sherpa-onnx"     # or "faster-whisper"
model = "parakeet-tdt-0.6b-v3"  # sherpa-onnx: model dir under
                               # ~/.openjarvis/models/ — required, the config
                               # default "base" is a Whisper size;
                               # faster-whisper: "small", "large-v3-turbo", …
tts_backend = "pocket_tts"
voice_speed = 1.0           # pocket_tts time-stretches via WSOLA when != 1.0
beam_size = 5               # whisper decode width; 1 = greedy, ~2-3x faster
                            # (ignored by sherpa-onnx)
hotwords = ""               # comma-separated terms biased in transcription
                            # (e.g. "Hydro, Ollama, ROS") — faster-whisper only
```

Then pick **one** language variant — with faster-whisper the voice and the
Whisper language must match each other (sherpa-onnx auto-detects instead);
everything else in the file is identical:

```toml
# ── French version ─────────────────────────────────────────────
language = "fr"
voice_id = "estelle"        # French female catalog voice
```

```toml
# ── English version ────────────────────────────────────────────
language = "en"
voice_id = "george"         # English male catalog voice
```

Both are Pocket TTS catalog voices; the catalog also has `alba`, `anna`,
`charles`, `eve`, `marius`… (English) and one voice per other language
(`giovanni`, `lola`, `juergen`, `rafael`).

## Choosing the STT backend

Two local backends are available; `backend` selects one:

- **`sherpa-onnx`** — NVIDIA Parakeet TDT 0.6B v3 int8 on CPU via ONNX
  Runtime: zero VRAM, roughly 0.3 s for 5 s of audio, and automatic
  language detection across 25 languages (the `language` hint is ignored).
  `model` names a directory under `~/.openjarvis/models/` — download
  `csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8` from Hugging Face
  into it. `beam_size` and `hotwords` are Whisper-only and are ignored.
- **`faster-whisper`** — the original backend; `model` takes a Whisper size
  (`small`, `large-v3-turbo`, …). Honors `language`, `beam_size` and
  `hotwords`, and uses a CUDA GPU when available (falls back to CPU int8 on
  CUDA OOM).

## Choosing the TTS backend

Two local backends are available; `tts_backend` selects one and the other
remains the automatic fallback when installed:

- **`pocket_tts`** (recommended) — Kyutai's Pocket TTS, streaming synthesis on
  CPU: playback starts ~100 ms into generation instead of after the full
  sentence, which noticeably lowers the perceived latency. French and English
  are first-class languages. You can also clone a voice: pass the path of a
  clean ~10 s wav sample as `voice_id`, or pre-compute it once with
  `pocket-tts export-voice` and use the resulting `.safetensors` file, which
  loads much faster. `voice_speed` other than `1.0` switches synthesis to a
  buffered whole-utterance pass followed by a WSOLA time-stretch — correct,
  but the first audio of each sentence arrives only after the full stretch,
  so the speech pipeline prefetches the next sentence during playback to
  keep boundaries smooth.
- **`kokoro`** — the original default, no longer installed by the `voice`
  extra (`pip install kokoro` to use it). `ff_siwis` is its French voice,
  `bm_george` a British male one. It needs `espeak-ng` for out-of-dictionary
  words, and honors `voice_speed`.

## Running

Foreground, dedicated command:

```bash
jarvis hydro --check   # diagnose wake word / STT / TTS / microphone
jarvis hydro           # run the assistant — "hydro out" (if configured) or Ctrl+C to stop
```

Only one Hydro instance can run at a time: a second `jarvis hydro` exits
immediately, reporting the running PID (`~/.openjarvis/hydro.lock`).
`--check` still works while Hydro is running.

Or embedded in the server with the other channels, when
`channel.default_channel = "voice"`:

```bash
jarvis serve
```

Both paths route voice turns through `JarvisSystem.wire_channel`, so sessions,
memory injection, personas, and the configured agent behave exactly as on the
text channels.

## Behavior notes

- **Startup greeting.** With `startup_greeting = true` (the default), the
  first wake-word detection of the session is answered with one randomly
  picked greeting ("Hello Sir. How can I help you?", "Good day, sir. What
  can I do for you?", …) before listening for the command — say "Hydro"
  and Hydro greets you back, then waits for what you need. The greeting
  goes through the normal TTS voice and can be cut short like any reply;
  there is no follow-up window or "Yes, sir?" ack after it — the loop just
  returns to listening for the command.
- **End-of-turn detection.** Energy endpointing cannot tell a mid-sentence
  pause from a finished turn — it either cuts you off mid-thought or makes
  you wait through a fixed silence budget. With `eot_enabled` (the default),
  once a pause reaches `eot_trigger_seconds` the Smart Turn v3.2 classifier
  (pipecat-ai, BSD-2 — a small Whisper-encoder ONNX model, ~8.7 MB,
  downloaded into `~/.openjarvis/models/` on first use and warmed up in the
  background at startup) judges the trailing eight seconds of audio —
  grammar, intonation, pace — in tens of milliseconds on CPU. In the default
  `eot_mode = "hold"` the fixed `silence_seconds` budget still decides when
  a pause can end the turn, but a pause the model judges *incomplete* is
  held open and re-evaluated as it grows (every `eot_reeval_seconds`) until
  `eot_max_seconds` caps the wait — so the worst case is never worse than
  plain silence endpointing. `eot_mode = "commit"` additionally lets a
  "complete" verdict end the turn early; because speakers pause after
  clauses that merely sound finished and the model cannot read intent, a
  single verdict never commits — it must persist across one re-evaluation.
  The model was trained mostly on English prosody: in languages like French
  every accentual group ends with a pitch drop it confidently mistakes for
  end-of-turn, so keep `eot_trigger_seconds` at or above the silence budget
  you would otherwise have used. When the model is disabled, unavailable or
  fails mid-turn, the historical fixed budget applies. The silence
  measurement itself uses a hysteresis band: frames between 0.6× and 1×
  `silence_threshold` — trailing syllables and unvoiced consonants — neither
  reset nor grow the pause counter, so measured pauses track perceptual
  ones instead of starting early.
- **No self-triggering.** While Hydro speaks, the microphone is owned by the
  barge-in listener and frames captured during playback are discarded by
  timestamp, so the assistant cannot answer its own voice. The same gating
  covers the spoken barge-in acknowledgement: after "Yes, sir?" the mic
  stays muted for `post_playback_gate_seconds` so the ack itself cannot be
  transcribed into your follow-up command.
- **Echo-aware triggers.** Timing gates cannot cover one case: the barge-in
  listener *deliberately* transcribes playback audio, so a reply that merely
  mentions a trigger — reading this document aloud, quoting you, announcing
  verbatim text — transcribes back into an exact match. Since Hydro knows
  exactly what it is saying, every spoken sentence is remembered for
  `echo_memory_seconds` after playback, and a barge-in or exit match is
  refused when the phrase appears verbatim in that memory
  (`self_echo_suppression`). Whole utterances that are nothing but a
  contiguous echo slice (a phantom turn opened by the echo tail) are dropped
  before they reach the agent. The accepted trade-off: if you repeat a
  trigger within a few seconds of Hydro saying it, it is ignored once — say
  it again. Set `self_echo_suppression = false` to restore naive matching.
- **Interrupting (barge-in).** Two trigger modes, selected by
  `barge_in_phrase`:
  - *Wake word (default, `barge_in_phrase = ""`)* — say the assistant's name
    while Hydro is speaking to cut the reply short. Because there is no
    acoustic echo cancellation, a reply that itself contains the name (or a
    voice the detector confuses with yours) can cut playback early — this is
    the mode to avoid when replies routinely say "Hydro".
  - *Phrase (`barge_in_phrase = "ok stop"`)* — the barge-in listener
    transcribes playback-period audio with the STT backend and interrupts
    only when the phrase is heard as whole words ("OK, stop." and "okay
    stop" both match). The knob takes a string for one trigger or a TOML
    array for several — `barge_in_phrase = ["ok stop", "attends"]` fires on
    any entry, each still matched as a whole phrase. Prefer multi-word
    triggers: a bare "stop" also fires whenever Hydro's own reply says the
    word. Checks run at a fast cadence while your voice stands
    out from the speaker bleed (a burst gate tracks the bleed level), drop
    to a slow safety-net cadence on pure TTS audio, and fire immediately
    when a burst ends — so the CPU cost stays low and the cut lands about a
    second after you stop talking.

  In both modes playback stops within a few hundred milliseconds, Hydro
  pauses for `barge_in_ack_delay_seconds` (0.6 s by default — a human beat
  so the ack doesn't land on the interrupted sentence's tail), answers
  with a short acknowledgement picked at random from the built-in
  "yes, sir"-style variants (`barge_in_ack`; a string speaks that exact
  phrase, a TOML array your own pool), and the follow-up window opens for
  your next command, like a real conversation. Since the ack expects an
  immediate answer, `barge_in_timeout_seconds` (2 s by default) caps how
  long Hydro waits for you to start speaking before returning to the wake
  word — set it to 0 to reuse `follow_up_seconds` instead. Set
  `barge_in = false` to disable interruptions entirely, or
  `barge_in_ack = []` to cut playback without the spoken
  acknowledgement.
- **Follow-ups.** After a reply you have `follow_up_seconds` to answer back
  without repeating the wake word.
- **Always listening.** With `always_listening = true`, the wake word only
  activates the session: the first wake detection flips idle into speech
  detection, and every return to idle — after a reply, a timeout, or an
  empty transcript — listens for sustained speech (~0.4 s above
  `idle_speech_threshold`, or `silence_threshold` when unset) instead of
  the wake word. The wake word is only needed once per `connect()`. Each
  false trigger costs one STT transcription, so raise
  `idle_speech_threshold` (e.g. `1000`–`1500`) in noisy rooms.
- **Exit command.** `exit_phrase` (e.g. `"hydro out"`, string or array like
  `barge_in_phrase`) is matched on the raw transcript — before the wake word
  is stripped — so the phrase can contain the assistant's name. On a match
  Hydro speaks a farewell — a random built-in one, or your `exit_reply`
  (string, array, or `[]` for silence) — and shuts down; the `jarvis hydro`
  process then exits. With `barge_in_phrase` configured, the exit command
  also works mid-reply: the barge-in STT listener checks every playback
  transcript for it, cuts the reply and goes straight to the farewell — no
  acknowledgement, no follow-up window. (In wake-word barge mode there is
  no STT during playback, so exit stays listening-only.) Empty
  `exit_phrase` disables.
- **Acknowledgement.** A short beep confirms the wake word was heard; set
  `acknowledgement_beep = false` to disable it.
- **Speech pipeline.** Replies are split into sentences that queue on a
  dedicated playback worker; while one sentence plays, the next is already
  being synthesized (lookahead prefetch), and all sentences share a single
  audio stream — so phrase boundaries no longer stall for a full TTS
  generation, which is what used to sound like stuttering. Set
  `sentence_pause_ms` (e.g. `150`) if you want a more human rhythm between
  sentences.
- **Spoken lists.** Markdown lists never reach the synthesizer as markup:
  runs of list lines are rewritten as one punctuated enumeration
  ("alpha, beta, gamma.") — the commas breathe and the group ends as a
  sentence — and ordered-list markers ("1.") are never emitted as
  standalone "sentences" the synthesizer would read as "one point".
- **Dead-air fillers.** While a tool call runs, the turn can go silent for
  seconds — the assistant sounds frozen. After `tool_filler_seconds` of
  silence one filler beat plays ("One moment, sir."), at most once per
  turn, never over speech already playing or just finished, and never for
  pipeline-internal tools. Fast tools never trigger it.
- **Preroll.** The half second of audio just before detection is kept so the
  first syllables of your sentence are not clipped, and a leading wake word
  is stripped from the transcript.

## Delegating to managed agents

Voice turns run through the orchestrator agent, which carries the
`managed_agent` tool. Hydro can therefore hand a task to a persistent
managed agent (stored in `~/.openjarvis/agents.db`) instead of doing all the
work in a single voice turn:

- `action="run"` sends the task and launches the agent's tick in a
  background thread — the voice reply returns immediately, and the agent
  keeps working.
- `action="status"` reports the agent's state and its latest findings, so a
  later "what did Sherlock find?" picks up where the run left off.

Agents are resolved by exact ID or case-insensitive name. An unambiguous
partial name also works; ambiguous names are rejected. The spoken names
**Agent Coder**, **Agent Wolf**, and **Agent Sherlock** refer to the managed
agents Coder, Wolf, and Sherlock. Devin is a separate coding tool and session,
which can be addressed as **Agent Devin**; it is not an alias for Coder or
DevinWatch. The Echo
roster:

| Agent | Type | Role |
|-------|------|------|
| Sherlock | `deep_research` | Deep research over the knowledge base, with citations |
| Wolf | `monitor_operative` | Standing research monitor on assigned topics |
| Coder | `monitor_operative` | Turns coding requests into Devin CLI session briefs (`devin-task prepare`) |
| DevinWatch | `monitor_operative` | Watches `~/.openjarvis/devin-tasks/` and reports session outcomes |
| Morning | `morning_digest` | On-demand daily briefing (same sources as `[digest]`) |

Example voice requests: *"ask Agent Sherlock to research X"*, *"what is Agent Wolf's
status"*, *"have Morning run the briefing"*. Managed ticks reuse the
system's engine, model, security policy and tool resolution; they
auto-approve natively confirmation-gated tools (`shell_exec`, `git_commit`, …)
when `security.enforce_tool_confirmation = false`, while tools listed in
`security.confirm_tools` still fail closed — a background tick cannot ask
the question aloud. See [Security](#security).

### Coder task queue

Voice requests to Coder require spoken approval and are stored individually
in a persistent FIFO queue. By default, the single confirmation explicitly
authorizes Coder to prepare the request and start its linked Agent Devin session in
**bypass permission mode**, with full autonomy and no further confirmation.
Coder selects the repository during preparation.
For preparation without a launch, say "Ask Agent Coder to prepare the task
only; do not start Agent Devin" and verify that the confirmation says it will
not start Devin. Hydro returns to ordinary conversation after
dispatch; Coder processes one request at a time in the background. Ask Hydro
to list Coder tasks, check a specific task, cancel it, or delete it. Hydro
asks for confirmation before cancellation or deletion; if the task is
ambiguous, identify it first.

For example, say *"list Agent Coder's tasks"* or *"show me the tasks for
Agent Coder"*. These exact read-only requests use the task queue directly;
the list reports up to the 20 most recent tasks and notes when others are
omitted. Other phrasings are interpreted by the orchestrator as usual. On
supported Whisper backends, Hydro adds the agent names and Devin to the
configured speech vocabulary hints, including "Agent Devin". The current
Sherpa/Parakeet backend ignores these hints, so transcription errors can
still occur there.

| English voice request | Effect |
| --- | --- |
| "Ask Agent Coder to fix the login bug in Echo" | Confirm preparation and the linked autonomous Devin launch |
| "Ask Agent Coder to prepare the task only; do not start Agent Devin" | Confirm preparation without starting Devin |
| "List Agent Coder's tasks" | Read recent queue entries |
| "What is the status of Agent Coder task …?" | Inspect the identified task |
| "Cancel Agent Coder task …" | Confirm cancellation of the identified task |
| "Delete Agent Coder task …" | Confirm removal, after any required cancellation |
| "Resolve Agent Coder task …" | After manual verification, confirm recovery of an uncertain task |

Use the task ID returned by the voice list, or select the task by its request
in the overlay. Hydro may need clarification if a spoken request does not
identify a unique task. These phrases are examples, not a guarantee of
speech recognition.

For queued Coder work, enable the `devin_task` tool in Coder's tool
configuration, and enable `managed_agent` and `devin_launch` in the
voice system when automatic launch is wanted. The agents, policy, tools,
Devin CLI and a compatible external `devin-task` wrapper must be configured
separately. The wrapper is **not included in this repository**; its default
path is `~/.local/bin/devin-task` and can be overridden with `DEVIN_TASK_BIN`.
`DEVIN_TASKS_ROOT` overrides the default `~/.openjarvis/devin-tasks` directory.
`jarvis hydro --check` does not validate these prerequisites. Direct
`shell_exec` and `docker_shell_exec` are refused in these ticks so
preparation can be linked to the queue. Once preparation
succeeds, the dispatcher starts only the Devin task linked to that approved
request. Older queued tasks do not acquire this authorization retroactively.
If preparation or launch fails, the task reports the failure; uncertain
launches are not retried automatically. Direct launches outside Hydro are
not managed by the queue.

Cancellation of a running Coder tick is cooperative: it stops at a safe
boundary after any already-running tool has returned. A linked running Devin
session receives a graceful termination request only when its scope and
processes can be verified; Hydro does not force termination. Until the stop is
confirmed the task remains visible as cancelling. Deleting an active task
requests cancellation first. Deletion removes it from the task list, not its
files, worktree, branch or retained execution record.

After an unexpected shutdown, work whose worker cannot be verified is marked
interrupted and is not automatically repeated. Such a task blocks later Coder
work. Before resolving an interrupted task or uncertain launch, inspect its
worker, Devin launcher and scope, and any other external work and artifacts.
Once you have verified that all associated work has stopped, ask Hydro to
resolve that specific Coder task, or use **Resolve** in the tasks overlay, and
confirm the verification. Hydro additionally checks the worker identity and
linked Devin scope where applicable; it cannot verify arbitrary external
effects for you. It records the task as failed with an unknown outcome and
allows the queue to continue, but never repeats the interrupted work.
Deletion already requested takes effect only after this resolution. A
cancellation whose scope cannot be verified remains visible and can be retried.

### Launching Devin CLI sessions

In a configured deployment, **Coder** turns the
request into a brief and runs `devin-task prepare`, which stages a task
directory (`brief.md`, `meta.json`, `status`) under the tasks root; **DevinWatch**
then polls that directory on its interval and reports finished, failed or
stalled sessions back through `managed_agent status`.

The actual launch is the `devin_launch` tool: it starts the prepared session
as `devin -p --permission-mode dangerous` (full autonomy, no in-session
confirmations). Because bypass mode is involved, `devin_launch` sets
`requires_confirmation` *and* belongs in `[security] confirm_tools` — the
voice channel asks aloud before a direct launch. For an approved voice Coder
request, the dispatcher uses the earlier combined approval for exactly its
linked Devin task; other background launches still fail closed. Only tasks
still in `prepared` state can be launched, and their ID must be verified
against the linked task or come from Coder's report, never guessed.

The following describes the external wrapper used in the original Echo
deployment, not functionality provided by this repository. Verify your
installed wrapper and its settings before relying on these controls. In that
setup, each session runs inside a transient `systemd-run --user` scope that caps
the whole process tree (the CLI plus every tool it spawns): `CPUQuota=400%`,
`MemoryMax=8G`, `MemorySwapMax=2G`, `IOWeight=20`, `TasksMax=512`, nice 10
by default — tunable via `DEVIN_CPU_QUOTA`, `DEVIN_MEMORY_MAX`,
`DEVIN_MEMORY_SWAP_MAX`, `DEVIN_IO_WEIGHT`, `DEVIN_NICE`, `DEVIN_TASKS_MAX`.
`devin-task start` refuses to launch when `DEVIN_MAX_RUNNING` (default
2) sessions are already active, since each holds its own CPU/RAM budget,
and also when another session already runs on the same repo
(`DEVIN_MAX_PER_REPO`, default 1) — two sessions share one GitButler
workspace, so their rebases would interleave.
`DEVIN_SANDBOX=1` can pass `--sandbox` (bubblewrap) to `devin -p`, but it
is disabled by default: it silently forces autonomous permission mode —
so confirmable tools like file writes get rejected — and its bwrap
network setup failed loopback init on this host (`Failed RTM_NEWADDR`),
killing all exec calls.
Devin's own model calls are cloud-side, so these limits only constrain
local load; inspect a live session with
`systemctl --user status devin-task-<id>.scope`.

#### Worktree isolation and the guard hook

In the original deployment, the external wrapper's `devin-task start`
creates a **GitButler linked worktree** on a dedicated branch `devin/<id>`
(`but worktree new`) and starts the session there:

- Uncommitted work in the main checkout is not part of the linked worktree's
  working tree, reducing accidental inclusion in its commits.
- `but commit -b` is *refused* inside a linked worktree, so commits
  mechanically land on `devin/<id>` — no branch-targeting mistakes.
- Concurrent sessions use separate working directories, but still share
  repository metadata and can conflict through shared resources.
- Cleanup is a forcing function: `devin-task collect <id>` shows the
  branch's commits and any uncommitted residue, then runs
  `but worktree remove` — which itself *refuses* while residue exists,
  so leftover work surfaces instead of vanishing. The `devin/<id>`
  branch is kept for you to review, merge, or delete.

The original runner exports `DEVIN_TASK_ID` and `DEVIN_TASK_WORKTREE` into the
session environment, which activates the **`devin-task-guard` PreToolUse
hook** (registered in `~/.config/devin/config.json`). The hook is a
pass-through for interactive sessions — it only bites delegated ones,
blocking pushes (including `gh pr create`), plain-git writes
(`git commit`/`add`/`reset`/`checkout`…), destructive GitButler commands
(`discard`, `unapply`, `worktree remove`…), and file writes outside the
worktree. Every decision is logged to `<task>/guard.log`. A guardrails
block restating these rules is injected into each brief at `prepare`
time — *before* hashing — so the sha256 you confirm at launch covers it.
After a session ends, `devin-task verify <id>` compares the refs snapshot
taken at launch against the current state and flags any branch outside
`devin/<id>` that was deleted, moved, or unexpectedly created. These
worktree and hook measures are not an OS sandbox or a guarantee against
filesystem, network or Git access outside the worktree.

For end-to-end debugging, run Hydro with `jarvis --verbose hydro` — DEBUG
logs (tool dispatch, `devin_launch` gate decisions, managed-agent tick
boundaries) land in `~/.openjarvis/cli.log`. `devin-task chain` prints a
one-shot view of task states plus Coder/DevinWatch status and their latest
messages including the tool calls each tick ran.

### Proactive announcements

`jarvis hydro` also serves a tiny localhost HTTP endpoint that speaks
POSTed text verbatim through TTS — no LLM round-trip, no wake word:

```bash
curl -X POST http://127.0.0.1:8377/announce -d 'Build finished, Sir.'
# or JSON: curl -X POST ... -H 'Content-Type: application/json' -d '{"text": "..."}'
```

Timers, cron jobs, `systemd.path` units and task watchers can therefore
make the assistant speak **event-driven** — e.g. *"Devin task add version
flag is finished, Sir."* the moment a session ends — instead of polling an
agent on an interval. Playback is serialized with the voice loop: an
announcement never truncates a reply mid-sentence, and you can barge in on
it like any speech. `GET /health` reports whether the voice channel is
connected. The endpoint binds `127.0.0.1` only; on a multi-user machine,
set `announce_token` and pass `-H "Authorization: Bearer <token>"`. Set
`announce_port = 0` to disable it entirely.

The external wrapper used in the original deployment can use it: its runner POSTs the
outcome the instant the Devin process exits (`DEVIN_ANNOUNCE_URL`,
default `http://127.0.0.1:8377/announce`, empty disables), and
`devin-task watch` is a cheap foreground loop — file stats only, no LLM —
that announces what the runner missed: crashed sessions, or tasks that
finished while Hydro was down. Run it as a `systemd --user` service for
hands-free completion notices.

## Security

Voice is not authentication. Anyone within earshot can trigger the assistant,
and transcription errors are inevitable. Review which tools the voice agent
may use: avoid giving it mutation-capable tools (`file_write`,
`code_interpreter`, shell access) unless you accept that a misheard command
can act on your machine. A read-only tool set (`knowledge_search`, `llm`,
memory tools) is the safe default for a first deployment.

!!! warning "Echo deployment note"
    The shipped Echo configuration takes the opposite trade-off on purpose:
    `channel.default_agent = "orchestrator"` with a broad `[tools] enabled`
    whitelist. The voice channel now asks for spoken confirmation before any
    gated tool runs — tools marked `requires_confirmation`
    (`shell_exec`, `git_commit`, `agent_kill`) plus anything listed in
    `[security] confirm_tools`. Answer *yes* to approve, anything else (or
    silence past the timeout) refuses. To widen the gated set, add tool names
    to `confirm_tools`; to remove the prompts entirely, trim `[tools]
    enabled` instead — `enforce_tool_confirmation = false` no longer
    auto-approves on voice because the channel supplies a real callback.

!!! warning "Delegated agents auto-approve gated tools"
    With `enforce_tool_confirmation = false`, confirmation-gated tools are
    auto-approved on background ticks — no voice callback exists there.
    Keep dangerous tools out of managed-agent `config_json` toolsets:
    DevinWatch monitors with `file_read` + `git_*` only. Queued voice
    tasks for Coder refuse `shell_exec` and use `devin_task` for preparation;
    other managed ticks retain their configured tools. Treat any agent with
    shell access as able to run arbitrary commands on this machine.

## Troubleshooting

| Symptom | Likely cause |
| --- | --- |
| `PortAudio library not found` | `sudo apt install libportaudio2` |
| Wake word never fires | Threshold too high, wrong input device, or model trained for different phrasing — test with `livekit-wakeword listen` |
| Fires constantly | Threshold too low / short wake word — raise `wake_threshold` or retrain a two-word phrase |
| No reply spoken | `jarvis hydro --check` — usually a missing TTS package (or espeak-ng for kokoro) |
| Hydro hears itself | Raise `post_playback_gate_seconds`, check `self_echo_suppression`, lower speaker volume or use headphones; suppression cannot eliminate every acoustic echo |
| Agent name misheard | Speak "Agent Coder", "Agent Wolf", "Agent Sherlock" or "Agent Devin" clearly; Sherpa/Parakeet ignores vocabulary hints |
| Coder task is interrupted or launch is uncertain | Verify the worker, launcher, scope and external work have stopped, then confirm **Resolve**; the result remains unknown |
| Devin preparation or launch unavailable | Check that `devin-task`, Devin, the required tools and permissions are configured; `--check` does not test them |
| Barge-in phrase never fires | Speaker bleed too loud for the voice to stand out — lower volume, move closer to the mic, or pick a shorter phrase |
| Reply sounds choppy between sentences | `voice_speed != 1.0` forces whole-utterance WSOLA synthesis — the pipeline prefetches, but `voice_speed = 1.0` is the smoothest option |
