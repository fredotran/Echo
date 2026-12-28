---
title: Projet Echo
description: OpenJarvis plus Hydro — a fully local, hands-free voice assistant
---

# Projet Echo

**Projet Echo** is the name of this OpenJarvis derivative: the upstream
framework plus **Hydro**, a fully local, hands-free voice assistant. Where
OpenJarvis (the upstream project, kept here as the *legacy* base) gives you
agents, tools, memory and channels, Echo adds a wake-word listener that turns
your machine into something you can simply *talk to*.

Everything runs on-device: wake word detection, speech-to-text, the language
model and text-to-speech are all local. No audio ever leaves the machine.

```text
microphone (16 kHz)
  → wake word "Hydro" (livekit-wakeword, local ONNX) — once per session
  → utterance capture until silence (+ preroll, VAD)
  → Parakeet TDT transcription, sherpa-onnx (local, CPU)
  → JarvisSystem / orchestrator agent / tools / memory
  → LLM reply streamed sentence by sentence
  → Pocket TTS synthesis (local, lookahead pipeline)
  → speaker   (barge-in phrases cut playback; "hydro out" exits)
```

## Quickstart

```bash
jarvis hydro            # start the assistant — say "hydro" once, "hydro out" to quit
jarvis hydro --check    # verify mic / wake word / STT / TTS health
```

Voice turns are handled by the configured channel agent — `orchestrator` in
the Echo setup — so Hydro can use the same tools as `jarvis ask`: shell
commands, file I/O, web search, memory, knowledge base, and more. Full setup
and tuning details live in the
[Voice Assistant](../user-guide/voice-assistant.md) user guide.

## What Hydro can do

- **Answer out loud** — persona-driven replies (see
  `~/.openjarvis/personas/hydro/SOUL.md`), streamed sentence by sentence so
  speech starts before the reply is complete.
- **Act, not just talk** — the voice agent runs the tool-calling loop, so
  "Hydro, what's in ~/Downloads" or "run the tests" actually executes.
- **Delegate to managed agents** — the `managed_agent` tool lets Hydro hand a
  task to a persistent agent in `agents.db` and report back its findings.
- **Greet, then just talk** — say "Hydro" and `startup_greeting` answers
  with a random greeting ("Hello Sir. How can I help you?", …) before
  listening for the command, and `always_listening` means the wake word is
  only needed once per session: after the first detection, any sustained
  speech opens a turn.
- **Interrupt naturally** — barge-in trigger phrases (`barge_in_phrase`,
  e.g. `["ok stop", "wait a minute"]`) cut a reply short, a spoken
  acknowledgement opens the follow-up window, and `exit_phrase` ("hydro
  out") ends the session with a random farewell.

## Managed agents

Persistent agents live in `~/.openjarvis/agents.db` and are driven by ticks —
by the scheduler, `jarvis agents`, the HTTP API, or by voice through
`managed_agent`. The Echo roster:

| Agent | Type | Role |
|-------|------|------|
| **Sherlock** | `deep_research` | Deep research over the personal knowledge base, with citations |
| **Wolf** | `monitor_operative` | Standing research monitor (news, papers) on assigned topics |
| **Coder** | `monitor_operative` | Code review / repository monitoring agent |
| **Morning** | `morning_digest` | On-demand daily briefing (world news, weather — same sources as `[digest]`) |

Ask Hydro e.g. *"ask Sherlock to look into …"*, *"what's Wolf's status"*,
or *"Morning, run the briefing"*. `managed_agent` supports `run` (send a
task, tick in background) and `status` (state + latest findings). See the
[Voice Assistant](../user-guide/voice-assistant.md#delegating-to-managed-agents)
user guide for details.

## Configuration map

Everything Echo-specific lives under `~/.openjarvis/` (honors
`$OPENJARVIS_HOME` / `$XDG_DATA_HOME`):

| Path | Role |
|------|------|
| `config.toml` | `[channel]` voice settings, `[tools] enabled` whitelist, `[digest]` briefing sources, `[intelligence]` models |
| `personas/hydro/SOUL.md` | Hydro's personality and voice-style rules |
| `prompts/personas/hydro.md` | Persona used by the Morning briefing agent |
| `wake_words/hydro.onnx` | Trained wake-word model (livekit-wakeword) |
| `agents.db` | Managed agents (Sherlock, Wolf, Coder, Morning, …) |
| `digest.db` / `digests/` | Generated briefings and their audio |

`jarvis hydro --check` diagnoses the whole chain (wake word backend, STT
model, TTS backend, microphone).

## Echo vs OpenJarvis (legacy)

The codebase remains OpenJarvis: engines, agents, tools, memory, scheduler,
channels and the evaluation stack are upstream. Echo's additions are layered
on top — the `voice` channel (`jarvis hydro`), the `managed_agent` tool,
managed-agent constructor wiring for digest settings, and the documentation
on this site. When a page below does not mention Hydro, it documents the
OpenJarvis base that Echo inherits unchanged.
