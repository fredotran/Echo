# Projet Echo — Hydro Voice Assistant

OpenJarvis plus a fully local, hands-free voice assistant. Say **"Hydro"**
once and it greets you, then stays in conversation — say **"hydro out"**
when you're done and it says farewell and exits. Voice turns run through
the tool-calling orchestrator, so Hydro can also *act*: read files and git
state, search the web, query the knowledge base, remember things — and
delegate whole tasks to managed agents, including bypass-mode Devin CLI
coding sessions.

- [Quick start](#quick-start)
- [What you can say](#what-you-can-say)
- [How it works](#how-it-works)
- [Delegating code work to Devin CLI](#delegating-code-work-to-devin-cli)
- [Security posture](#security-posture)
- [Configuration](#configuration)

## Quick start

```bash
jarvis hydro            # start the assistant — say "hydro out" or Ctrl+C to stop
jarvis hydro --check    # verify mic / wake word / STT / TTS health first
```

The first wake-word detection of a session is answered with a random
greeting. With `always_listening` you only need the name once — after
that, any sustained speech opens a turn.

## What you can say

| You say | What happens |
|---|---|
| *"Hydro"* | Random greeting, then conversation stays open |
| *"what does this project do?"* | Answers from the repo layout and README already in its context — no tool calls needed |
| *"write a Python function that sorts a list of dictionaries"* | Asks where to put it — answer *"the tools folder"* or *"two"* and the file lands in `src/openjarvis/tools/` |
| *"ask Coder to fix the date parsing bug in Echo"* | Coder explores the repo, prepares a Devin task and reports its id |
| *"launch it"* → *"yes"* | `devin_launch` names the repo and task aloud; your *yes* starts the session |
| *"ok stop"* / *"wait a minute"* | Barge-in cuts the current reply short, acknowledged with a quick *"yes, sir?"* |
| *"hydro out"* | Random farewell, microphone muted, clean shutdown |

## How it works

| Stage | Implementation |
|---|---|
| **Wake word** | `Hydro`, detected locally with livekit-wakeword (ONNX) |
| **Ears** | sherpa-onnx Parakeet TDT transcription on CPU (Faster-Whisper as alternative) |
| **Brain** | Local models only, no cloud calls — ordered `fallback_models` chains and idle preloading so the first reply doesn't pay model-load time. Code-looking requests escalate to `model_code` with a larger token budget |
| **Voice** | Kyutai Pocket TTS on CPU, per-sentence streaming with lookahead — the next sentence is synthesized while the current one plays |
| **Hands** | Whitelisted tools (file/git reads, web search, memory, knowledge, PDF, speech) plus voice-confirmed delegation gates — see below |

Two context behaviors worth knowing:

- **Code-aware** — every prompt carries the working directory, a compact
  project snapshot and the local time, so Hydro knows what it's looking at
  before spending tool calls.
- **Writes with a destination** — when you don't name a folder, Hydro asks
  which one as numbered choices. With `security.require_write_dir = true`,
  bare filenames are refused outright so nothing lands silently in the
  launch directory.

## Delegating code work to Devin CLI

```
you ── "hydro, ask coder to fix the login bug in Echo"
  │
  ▼
Hydro ── delegates to Coder (managed_agent — voice-confirmed)
  │
  ▼
Coder ── explores the repo, writes the brief, runs devin_task prepare
  │        (no shell access — it can only prepare, never launch)
  ▼
you ── "launch it" ── devin_launch repeats repo + task aloud ── "yes"
  │
  ▼
devin -p ── runs in a systemd scope capped in CPU/RAM/processes (max 2)
  │
  ▼
DevinWatch ── polls the task state and reports the outcome
```

The managed agents behind the pipeline:

| Agent | Job |
|---|---|
| **Coder** | Explores repos and prepares Devin task briefs through `devin_task` (`prepare`/`status`/`list` — no shell, no way to launch) |
| **DevinWatch** | Polls task state and reports finished, failed or stalled sessions |
| **Sherlock** | Research over the indexed knowledge base |
| **Wolf** | Web monitoring and data collection |
| **Morning** | Spoken daily briefing |

## Security posture

- **Confirmation gates** — `managed_agent` and `devin_launch` ask aloud
  before acting; background agent ticks fail closed and can never trigger
  them.
- **No shell for agents** — Coder and DevinWatch do their whole job
  through purpose-built tools, so a prompt-injected tick can't run
  arbitrary commands or self-launch sessions.
- **RBAC** — a deny-by-default capability policy confines every agent to
  exactly its own tools.
- **Bounded sessions** — each Devin session runs in a `systemd-run --user`
  scope capped in CPU, memory, swap, IO weight and process count, at most
  two concurrent.
- **Protected control plane** — task state lives in
  `~/.openjarvis/devin-tasks`, outside the paths agents may write, and the
  brief's SHA-256 is verified again at launch.
- **Single instance** — a second `jarvis hydro` exits cleanly instead of
  doubling the audio.

## Configuration

Persona and voice tuning live in `~/.openjarvis/` (`config.toml`,
`personas/hydro/SOUL.md`, `wake_words/hydro.onnx`). Full details:
[docs/echo/index.md](docs/echo/index.md) and
[docs/user-guide/voice-assistant.md](docs/user-guide/voice-assistant.md).

---

> Everything below documents the **OpenJarvis** upstream base (legacy) that
> Echo builds on — logo, badges, installation, presets and the eval stack are
> upstream material, unchanged.

<div align="center">
  <img alt="OpenJarvis" src="assets/OpenJarvis_Horizontal_Logo.png" width="400">

  <p><i>Personal AI, On Personal Devices.</i></p>

  <p>
    <a href="https://arxiv.org/abs/2605.17172"><img src="https://img.shields.io/badge/arXiv-2605.17172-b31b1b.svg" alt="arXiv"></a>
    <a href="https://openjarvis.stanford.edu/"><img src="https://img.shields.io/badge/project-OpenJarvis-blue" alt="Project"></a>
    <a href="https://open-jarvis.github.io/OpenJarvis/"><img src="https://img.shields.io/badge/docs-mkdocs-blue" alt="Docs"></a>
    <img src="https://img.shields.io/badge/python-%3E%3D3.11-blue" alt="Python">
    <img src="https://img.shields.io/badge/license-Apache%202.0-green" alt="License">
    <a href="https://discord.gg/CMVBmDQ5Fj"><img src="https://img.shields.io/badge/discord-join-7289da?logo=discord&logoColor=white" alt="Discord"></a>
    <a href="https://x.com/OpenJarvisAI"><img src="https://img.shields.io/badge/X-@OpenJarvisAI-black?logo=x&logoColor=white" alt="X / Twitter"></a>
  </p>
</div>

---

<div align="center">
  <img alt="OpenJarvis demo reel" src="assets/openjarvis_demo_reel.webp" width="75%">
</div>

---

> **[Documentation](https://open-jarvis.github.io/OpenJarvis/)**
>
> **[Project Site](https://openjarvis.stanford.edu/)**
>
> **[Paper](https://arxiv.org/abs/2605.17172)**
>
> **[Leaderboard](https://open-jarvis.github.io/OpenJarvis/leaderboard/)**
>
> **[Roadmap](https://open-jarvis.github.io/OpenJarvis/development/roadmap/)**

---

## Why OpenJarvis?

Personal AI agents are exploding in popularity, but nearly all of them still route intelligence through cloud APIs. Your "personal" AI continues to depend on someone else's server. At the same time, our [Intelligence Per Watt](https://www.intelligence-per-watt.ai/) research showed that local language models already handle 88.7% of single-turn chat and reasoning queries, with intelligence efficiency improving 5.3× from 2023 to 2025. The models and hardware are increasingly ready. What has been missing is the software stack to make local-first personal AI practical.

OpenJarvis is that stack. It is a framework for local-first personal AI, built around three core ideas: shared primitives for building on-device agents; evaluations that treat energy, FLOPs, latency, and dollar cost as first-class constraints alongside accuracy; and a learning loop that improves models using local trace data. The goal is simple: make it possible to build personal AI agents that run locally by default, calling the cloud only when truly necessary. OpenJarvis aims to be both a research platform and a production foundation for local AI, in the spirit of PyTorch.

## Installation

Pick your platform and run one command. Each installer handles [uv](https://docs.astral.sh/uv/), the Python venv, Ollama, and a starter model — about 3 minutes on broadband.

| Platform | One-liner |
|---|---|
| **macOS · Linux · WSL2** | `curl -fsSL https://open-jarvis.github.io/OpenJarvis/install.sh \| bash` |
| **Native Windows** | `irm https://open-jarvis.github.io/OpenJarvis/install.ps1 \| iex` |
| **Desktop GUI** | Download `.exe` / `.dmg` / `.deb` / `.rpm` / `.AppImage` from the [latest release](https://github.com/open-jarvis/OpenJarvis/releases/latest) |

See our [Code signing policy](docs/code-signing.md) for Windows signing status,
release approval, and privacy information.

Then `jarvis` to start. The Rust extension and larger models continue downloading in the background; `jarvis doctor` shows status.

Prefer to read the installer before it runs? See [Review before you run](https://open-jarvis.github.io/OpenJarvis/getting-started/install/#review-before-you-run).

Platform-specific notes (WSL2 setup, native-Windows scheduled-task service, desktop prerequisites, manual / contributor install): see the [installation docs](https://open-jarvis.github.io/OpenJarvis/getting-started/install/).

## Quick Start

```bash
jarvis                          # start chatting (default: chat-simple)
jarvis gui                      # start the graphical browser interface
jarvis init --preset <name> --force  # replace config with a starter preset
```

`jarvis gui` starts the local API server and frontend, then opens the graphical
chat interface in your default browser. It requires Node.js 22+ and is
available from a source checkout; packaged desktop installers are available
from the [latest release](https://github.com/open-jarvis/OpenJarvis/releases/latest).

> Prefix `jarvis ...` with `uv run`, or `source .venv/bin/activate` first.

| Preset | What it does |
|---|---|
| `morning-digest-mac` / `morning-digest-linux` / `morning-digest-minimal` | Spoken daily briefing from email, calendar, health, news |
| `deep-research` | Multi-hop research across indexed docs with citations |
| `code-assistant` | Agent with code execution, file I/O, and shell access |
| `scheduled-monitor` | Stateful agent on a schedule with memory |
| `chat-simple` | Lightweight conversation, no tools |

Example:

```bash
jarvis init --preset morning-digest-mac --force
jarvis connect gdrive          # one OAuth covers Gmail / Calendar / Tasks
jarvis digest --fresh          # generate and play your first briefing
```

Per-preset deep dives: [morning digest](https://open-jarvis.github.io/OpenJarvis/user-guide/morning-digest/) · [deep research](https://open-jarvis.github.io/OpenJarvis/user-guide/deep-research/) · [code assistant](https://open-jarvis.github.io/OpenJarvis/user-guide/code-assistant/) · [scheduled monitor](https://open-jarvis.github.io/OpenJarvis/user-guide/scheduled-monitor/) · [chat simple](https://open-jarvis.github.io/OpenJarvis/user-guide/chat-simple/) · or the full [quickstart guide](https://open-jarvis.github.io/OpenJarvis/getting-started/quickstart/).

### Skills

Skills teach agents how to better use tools and improve their reasoning. Every skill is a tool — agents discover them from a catalog and invoke them on demand.

```bash
# Install skills from public sources
jarvis skill install hermes:arxiv
jarvis skill sync hermes --category research

# Use skills with any agent
jarvis ask "Use the code-explainer skill to explain this Python code: for i in range(5): print(i*2)"

# Optimize skills from your trace history
jarvis optimize skills --policy dspy

# Benchmark the impact
jarvis bench skills --max-samples 5 --seeds 42
```

Import from [Hermes Agent](https://github.com/NousResearch/hermes-agent) (~150 skills), [OpenClaw](https://github.com/openclaw/skills) (~13,700 community skills), or any GitHub repo. Skills follow the [agentskills.io](https://agentskills.io/specification) open standard.

See the [Skills User Guide](https://open-jarvis.github.io/OpenJarvis/user-guide/skills/) and [Skills Tutorial](https://open-jarvis.github.io/OpenJarvis/tutorials/skills-workflow/) for details.

### Built-in Agents

OpenJarvis ships with eight built-in agents across three execution modes (on-demand, scheduled, continuous):

| Agent | Type | What it does |
|-------|------|-------------|
| `morning_digest` | Scheduled | Daily briefing from email, calendar, health, news — with TTS audio |
| `deep_research` | On-demand | Multi-hop research with citations across web and local docs |
| `monitor_operative` | Continuous | Long-horizon monitoring with memory, compression, and retrieval |
| `orchestrator` | On-demand | Multi-turn reasoning with automatic tool selection |
| `native_react` | On-demand | ReAct (Thought-Action-Observation) loop agent |
| `operative` | Continuous | Persistent autonomous agent with state management |
| `native_openhands` | On-demand | CodeAct — generates and executes Python code |
| `simple` | On-demand | Single-turn chat, no tools |

See the [User Guide](https://open-jarvis.github.io/OpenJarvis/user-guide/morning-digest/) and [Tutorials](https://open-jarvis.github.io/OpenJarvis/tutorials/) for detailed setup instructions.

Full documentation — including Docker deployment, cloud engines, development setup, and tutorials — at **[open-jarvis.github.io/OpenJarvis](https://open-jarvis.github.io/OpenJarvis/)**.

## Community

- **GitHub:** [github.com/open-jarvis/OpenJarvis](https://github.com/open-jarvis/OpenJarvis)
- **Discord:** [discord.gg/CMVBmDQ5Fj](https://discord.gg/CMVBmDQ5Fj)
- **X / Twitter:** [@OpenJarvisAI](https://x.com/OpenJarvisAI)
- **Docs:** [open-jarvis.github.io/OpenJarvis](https://open-jarvis.github.io/OpenJarvis/)

## Contributing

We welcome contributions! See the [Contributing Guide](CONTRIBUTING.md) for incentives, contribution types, and the PR process.

Quick start for contributors:

```bash
git clone https://github.com/open-jarvis/OpenJarvis.git
cd OpenJarvis
uv sync --extra dev
uv run pre-commit install
uv run pytest tests/ -v
```

Browse the [Roadmap](https://open-jarvis.github.io/OpenJarvis/development/roadmap/) for areas where help is needed. Comment **"take"** on any issue to get auto-assigned.

## About

OpenJarvis is part of [Intelligence Per Watt](https://www.intelligence-per-watt.ai/), a research initiative studying the intelligence efficiency of AI systems. The project is developed at [Hazy Research](https://hazyresearch.stanford.edu/) and the [Scaling Intelligence Lab](https://scalingintelligence.stanford.edu/) at [Stanford SAIL](https://ai.stanford.edu/).

## Sponsors

<p>
  <a href="https://www.laude.org/">Laude Institute</a> &bull;
  <a href="https://datascience.stanford.edu/marlowe">Stanford Marlowe</a> &bull;
  <a href="https://cloud.google.com/">Google Cloud Platform</a> &bull;
  <a href="https://lambda.ai/">Lambda Labs</a> &bull;
  <a href="https://ollama.com/">Ollama</a> &bull;
  <a href="https://research.ibm.com/">IBM Research</a> &bull;
  <a href="https://hai.stanford.edu/">Stanford HAI</a>
</p>

## Citation
```bibtex
@misc{saadfalcon2026openjarvispersonalaipersonal,
      title={OpenJarvis: Personal AI, On Personal Devices}, 
      author={Jon Saad-Falcon and Avanika Narayan and Robby Manihani and Tanvir Bhathal and Herumb Shandilya and Hakki Orhun Akengin and Gabriel Bo and Andrew Park and Matthew Hart and Caia Costello and Chuan Li and Christopher Ré and Azalia Mirhoseini},
      year={2026},
      eprint={2605.17172},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2605.17172}, 
}
```

## License

[Apache 2.0](LICENSE)
