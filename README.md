# Projet Echo — Hydro Voice Assistant

OpenJarvis plus a fully local, hands-free voice assistant. Say **"Hydro"**
once and Hydro greets you, then stays in conversation — say **"hydro
out"** when you're done and it says a farewell and exits.
Because voice turns run through the tool-calling orchestrator agent, Hydro
can also *act*: read files and git state, search the web, query the
knowledge base, remember things — and delegate whole tasks to managed
agents, including bypass-mode Devin CLI coding sessions.

- **Wake word** — `Hydro`, detected locally with livekit-wakeword (ONNX).
  The first detection of a session is answered with a random greeting
  (`startup_greeting`); with `always_listening` the name is only needed
  once: after the first detection, any sustained speech opens a turn.
  Barge-in trigger phrases (`barge_in_phrase = ["ok stop", "wait a minute"]`)
  cut a reply short, answered by a short spoken acknowledgement.
- **Exit command** — `exit_phrase = "hydro out"` ends the session: a random
  farewell is spoken (`exit_reply` overrides) and `jarvis hydro` shuts down.
- **Ears** — sherpa-onnx Parakeet TDT transcription on CPU (Faster-Whisper
  remains an alternative backend).
- **Voice** — Kyutai Pocket TTS on CPU with per-sentence streaming playback
  and a lookahead pipeline: the next sentence is already being synthesized
  while the current one plays, so phrase boundaries no longer stall.
- **Hands** — whitelisted tools: file/git reads, web search, memory,
  knowledge, PDF, speech — plus two voice-confirmed delegation gates:
  `managed_agent` dispatches work to persistent agents (**Sherlock**
  research, **Wolf** monitor, **Coder** Devin-task preparer, **DevinWatch**
  session monitor, **Morning** daily briefing) and `devin_launch` starts a
  prepared coding session. Both ask aloud before acting, and background
  agent ticks cannot use them.
- **Devin CLI delegation** — ask Hydro for a code change and **Coder**
  explores the repo and prepares a task through `devin_task`
  (`prepare`/`status`/`list` only — no shell, no way to launch anything).
  You confirm aloud, `devin_launch` starts the bypass-permission Devin CLI
  session, and **DevinWatch** polls the task state and reports back.
  Sessions run inside `systemd-run --user` scopes capped in CPU, memory,
  swap, IO and process count (at most two concurrent); task state lives in
  `~/.openjarvis/devin-tasks` — outside the paths agents may write — and
  the brief's SHA-256 is verified before launch. A capability policy
  (RBAC) confines every agent to exactly its own tools, and a second
  `jarvis hydro` exits cleanly instead of doubling the audio.
- **Code-aware** — every prompt carries the working directory, a compact
  project snapshot (top-level layout plus a README excerpt, virtualenvs and
  build output filtered out) and the local time, so Hydro knows what it is
  looking at before spending tool calls. Code-looking requests escalate to
  the configured `model_code` model with a larger token budget
  (`code_max_tokens`), so `file_write` payloads are not truncated.
- **Writes with a destination** — ask Hydro to create a file and, when you do
  not name a folder, it asks which one — as numbered choices you can answer
  with a single word ("two", "the tools folder"). With
  `security.require_write_dir = true`, bare filenames are refused outright so
  nothing lands silently in the launch directory; `~` and absolute paths work
  when you name a folder outside the project.
- **Brain** — local Ollama models only; no cloud calls, with ordered
  `fallback_models` chains and idle preloading so the first reply does not
  pay model-load time.

```bash
jarvis hydro            # start the assistant — say "hydro out" or Ctrl+C to stop
jarvis hydro --check    # verify mic / wake word / STT / TTS health
```

Say **"Hydro, write a Python function that sorts a list of dictionaries"** and
Hydro will ask where to put it — answer *"the tools folder"* or *"two"* and
the file lands in `src/openjarvis/tools/`. Ask **"what does this project do?"**
and it answers from the layout and README already in its context.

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
