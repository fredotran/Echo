# Voice Assistant (Hydro)

OpenJarvis can run as an always-on, hands-free voice assistant through the
`voice` channel: the microphone listens continuously for a wake word, the
utterance that follows is transcribed locally, the configured agent answers
with the usual session/memory context, and the reply is spoken through the
local TTS backend. The default assistant name is **Hydro**.

```text
microphone (16 kHz)
  → wake word detection (livekit-wakeword, local ONNX)
  → utterance capture until silence
  → Faster-Whisper transcription (local)
  → JarvisSystem / agent / sessions / memory
  → LLM reply streamed sentence by sentence
  → sentence-split, markup-free speech
  → Pocket TTS / Kokoro synthesis (local)
  → speaker
```

No audio is ever written to disk: frames live in a bounded in-memory ring
buffer and are discarded as soon as they are processed.

## Requirements

```bash
uv sync --extra speech --extra voice   # or: pip install 'openjarvis[speech,voice]'
sudo apt install libportaudio2 espeak-ng
```

- `speech` provides Faster-Whisper STT and microphone input.
- `voice` provides Pocket TTS and Kokoro TTS, audio playback, and
  `livekit-wakeword` for wake word inference.
- `libportaudio2` is the system library sounddevice needs for microphone and
  playback.
- `espeak-ng` is used by Kokoro for out-of-dictionary pronunciation.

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
follow_up_seconds = 15.0    # reply window without repeating the wake word
startup_timeout_seconds = 8.0
max_utterance_seconds = 30.0
acknowledgement_beep = true
barge_in = true             # say the wake word mid-reply to interrupt it
barge_in_ack = "Yes, sir?"  # spoken ack after a barge-in; "" to disable
barge_in_timeout_seconds = 2.0  # max wait for your answer after the ack
llm_warm = true             # preload the chat LLM while idle, keep it resident
llm_keep_alive = "30m"      # Ollama unload delay; "-1" = never unload

[speech]
backend = "faster-whisper"
model = "small"
tts_backend = "pocket_tts"
voice_speed = 1.0           # ignored by pocket_tts (no speed control)
beam_size = 5               # whisper decode width; 1 = greedy, ~2-3x faster
hotwords = ""               # comma-separated terms biased in transcription
                            # (e.g. "Hydro, Ollama, ROS") — faster-whisper only
```

Then pick **one** language variant — the voice and the Whisper language must
match each other, everything else in the file is identical:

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

## Choosing the TTS backend

Two local backends are available; `tts_backend` selects one and the other
remains the automatic fallback:

- **`pocket_tts`** (recommended) — Kyutai's Pocket TTS, streaming synthesis on
  CPU: playback starts ~100 ms into generation instead of after the full
  sentence, which noticeably lowers the perceived latency. French and English
  are first-class languages. You can also clone a voice: pass the path of a
  clean ~10 s wav sample as `voice_id`, or pre-compute it once with
  `pocket-tts export-voice` and use the resulting `.safetensors` file, which
  loads much faster. Note: `voice_speed` has no effect with this backend.
- **`kokoro`** — the original default; `ff_siwis` is its French voice,
  `bm_george` a British male one. It needs `espeak-ng` for out-of-dictionary
  words, and honors `voice_speed`.

## Running

Foreground, dedicated command:

```bash
jarvis hydro --check   # diagnose wake word / STT / TTS / microphone
jarvis hydro           # run the assistant (Ctrl+C to stop)
```

Or embedded in the server with the other channels, when
`channel.default_channel = "voice"`:

```bash
jarvis serve
```

Both paths route voice turns through `JarvisSystem.wire_channel`, so sessions,
memory injection, personas, and the configured agent behave exactly as on the
text channels.

## Behavior notes

- **No self-triggering.** While Hydro speaks, incoming audio is ignored and
  frames captured during playback are discarded by timestamp, so the
  assistant cannot answer its own voice.
- **Interrupting (barge-in).** Say the wake word while Hydro is speaking to
  cut the reply short — playback stops within a few hundred milliseconds,
  Hydro answers with a short acknowledgement (`barge_in_ack`, "Yes, sir?" by
  default), and the follow-up window opens for your next command, like a
  real conversation. Since the ack expects an immediate answer,
  `barge_in_timeout_seconds` (2 s by default) caps how long Hydro waits for
  you to start speaking before returning to the wake word — set it to 0 to
  reuse `follow_up_seconds` instead. Set `barge_in = false` to disable
  interruptions entirely, or `barge_in_ack = ""` to cut playback without the
  spoken acknowledgement.
  Because there is no acoustic echo cancellation, a reply that itself
  contains the wake word (or a voice the detector confuses with yours) can
  cut playback early — disable barge-in or raise `wake_threshold` if that
  happens.
- **Follow-ups.** After a reply you have `follow_up_seconds` to answer back
  without repeating the wake word.
- **Acknowledgement.** A short beep confirms the wake word was heard; set
  `acknowledgement_beep = false` to disable it.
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

Agents are resolved by name or ID prefix, case-insensitively. The Echo
roster:

| Agent | Type | Role |
|-------|------|------|
| Sherlock | `deep_research` | Deep research over the knowledge base, with citations |
| Wolf | `monitor_operative` | Standing research monitor on assigned topics |
| Coder | `monitor_operative` | Code review / repository monitoring |
| Morning | `morning_digest` | On-demand daily briefing (same sources as `[digest]`) |

Example voice requests: *"ask Sherlock to research X"*, *"what is Wolf's
status"*, *"have Morning run the briefing"*. Managed ticks reuse the
system's engine, model, security policy and tool resolution; they
auto-approve confirmation-gated tools (`shell_exec`, `git_commit`, …) only
when `security.enforce_tool_confirmation = false` **and**
`security.confirm_tools` is empty — otherwise gated tools fail closed,
because a background tick cannot ask the question aloud. See
[Security](#security).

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

## Troubleshooting

| Symptom | Likely cause |
| --- | --- |
| `PortAudio library not found` | `sudo apt install libportaudio2` |
| Wake word never fires | Threshold too high, wrong input device, or model trained for different phrasing — test with `livekit-wakeword listen` |
| Fires constantly | Threshold too low / short wake word — raise `wake_threshold` or retrain a two-word phrase |
| No reply spoken | `jarvis hydro --check` — usually a missing TTS package (or espeak-ng for kokoro) |
| Hydro hears itself | Fixed by design (timestamp gating); if it recurs, lower speaker volume or use headphones |
