---
title: Projet Echo
description: OpenJarvis plus Hydro — a configurable, hands-free voice assistant
---

# Projet Echo

**Projet Echo** is the name of this OpenJarvis derivative: the upstream
framework plus **Hydro**, a hands-free voice assistant. Where
OpenJarvis (the upstream project, kept here as the *legacy* base) gives you
agents, tools, memory and channels, Echo adds a wake-word listener that turns
your machine into something you can simply *talk to*.

Wake word detection, speech-to-text, the language model and text-to-speech
can all run locally. This depends on the configured backends: tools such as
web search can access the network, and Devin's model calls run remotely.
The voice channel does not persist raw microphone audio.

```text
microphone (16 kHz)
  → wake word "Hydro" (livekit-wakeword, local ONNX)
  → utterance capture with semantic end-of-turn detection (+ preroll, VAD)
  → configured local STT (for example Parakeet TDT with sherpa-onnx)
  → JarvisSystem / orchestrator agent / tools / memory
  → LLM reply streamed sentence by sentence
  → Pocket TTS synthesis (local, lookahead pipeline)
  → speaker   (optional barge-in and voice exit)
```

## Quickstart

```bash
uv sync --extra speech --extra voice
uv run jarvis hydro --check    # verify mic / wake word / STT / TTS health
uv run jarvis hydro            # Ctrl+C to quit; voice exit is configurable
```

Configure a wake-word model, STT, TTS, an inference engine and
`channel.default_agent`. An `orchestrator` with enabled tools can use file
I/O, web search, memory and other permitted tools. Review the tool whitelist
and security policy before allowing write or shell access. Full setup
and tuning details live in the
[Voice Assistant](../user-guide/voice-assistant.md) user guide.

## What Hydro can do

- **Answer out loud** — persona-driven replies (see
  `~/.openjarvis/personas/hydro/SOUL.md`), streamed sentence by sentence so
  speech starts before the reply is complete.
- **Act, not just talk** — a tool-using voice agent can inspect files or
  perform other actions when the necessary tools and permissions are enabled.
- **Delegate to managed agents** — the `managed_agent` tool lets Hydro hand a
  task to a persistent agent in `agents.db` and report back its findings.
- **Greet, then just talk** — say "Hydro" and `startup_greeting` answers
  with a random greeting ("Hello Sir. How can I help you?", …) before
  listening for the command, and `always_listening` means the wake word is
  only needed once per session: after the first detection, any sustained
  speech opens a turn.
- **Let you finish your sentence** — semantic end-of-turn detection
  (Smart Turn, a small local ONNX classifier) judges whether a pause really
  ends your turn, so mid-sentence pauses are held open instead of cutting
  you off; a fixed silence budget remains the fallback.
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
| **Coder** | `monitor_operative` | Prepares coding tasks; approved voice requests can start their linked Devin session |
| **DevinWatch** | `monitor_operative` | Reports on Devin task state, when configured |
| **Morning** | `morning_digest` | On-demand daily briefing (world news, weather — same sources as `[digest]`) |

Ask Hydro e.g. *"Ask Agent Sherlock to look into …"* or *"What's Agent Wolf's
status?"* These named agents must exist in the local configuration.
`managed_agent` supports `run` and `status`; voice Coder tasks additionally
support `list`, `cancel`, `delete` and `resolve`. A persistent FIFO queue
tracks Coder requests, while Hydro returns to conversation. By default, one
spoken confirmation approves both preparation and an autonomous bypass-mode
Agent Devin launch; explicitly request preparation only to prevent launch.
Cancellation is cooperative, and deletion preserves files and worktrees.
See the
[Voice Assistant](../user-guide/voice-assistant.md#delegating-to-managed-agents)
user guide for details.

## Configuration map

The usual local configuration and data locations under `~/.openjarvis/`
include:

| Path | Role |
|------|------|
| `config.toml` | `[channel]` voice settings, `[tools] enabled` whitelist, `[digest]` briefing sources, `[intelligence]` models |
| `personas/hydro/SOUL.md` | Hydro's personality and voice-style rules |
| `prompts/personas/hydro.md` | Persona used by the Morning briefing agent |
| `wake_words/hydro.onnx` | Trained wake-word model (livekit-wakeword) |
| `agents.db` | Managed agents (Sherlock, Wolf, Coder, Morning, …) |
| `hydro-ui.json` / `hydro-ui-token-<port>` | Overlay discovery and per-instance mutation token |
| `devin-tasks/` | Default task directory used by the external Devin wrapper |
| `digest.db` / `digests/` | Generated briefings and their audio |

The Coder queue is stored in the managed-agent database. The `devin-task`
wrapper is external to this repository; its path can be set with
`DEVIN_TASK_BIN`, and `DEVIN_TASKS_ROOT` selects the task directory.
`jarvis hydro --check` checks the wake word backend, STT, TTS and microphone;
it does not verify Devin, tool permissions or a complete coding session.

## Echo vs OpenJarvis (legacy)

The codebase remains OpenJarvis: engines, agents, tools, memory, scheduler,
channels and the evaluation stack are upstream. Echo's additions are layered
on top — the `voice` channel (`jarvis hydro`), the `managed_agent` tool,
managed-agent constructor wiring for digest settings, and the documentation
on this site. When a page below does not mention Hydro, it documents the
OpenJarvis base on which Echo builds.
