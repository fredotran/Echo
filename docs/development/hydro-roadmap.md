# Hydro roadmap

This is the actionable roadmap for **Hydro**, the Echo voice assistant. It
complements the [upstream OpenJarvis roadmap](roadmap.md), which covers the
base framework (operators, hardware breadth, secure cloud collaboration).
Everything here is about the voice experience layered on top.

Where the [voice assistant guide](../user-guide/voice-assistant.md)
documents what exists today, this document describes where we are going and
in what order.

## How to use this roadmap

**Priorities:**

| Priority | Meaning |
|----------|---------|
| **P0** | Consolidate what exists. Do these before adding surface area. |
| **P1** | Daily usefulness. What makes Hydro an assistant rather than a demo. |
| **P2** | Differentiating capabilities. High value, higher risk or effort. |

**Sizes** are relative complexity, not time estimates: **S** a focused
change in one subsystem, **M** crosses several modules or needs new UI,
**L** new subsystem or protocol, **XL** multi-phase program.

**Every item has:** the thin slice to build first, implementation pointers,
acceptance criteria, and the metric that proves it worked. Items are
numbered (`P0-1`, …) so conversations, commits and issues can reference
them stably.

## Product principles

1. **Voice-first** — a feature only counts if it can be driven hands-free.
   A capability that requires opening a terminal is upstream infrastructure,
   not a Hydro feature.
2. **Local-first, visibly** — the user can tell what stayed on the machine
   and what touched the network. Privacy is a feature, not just an
   architecture property.
3. **Measurable or not shipped** — no voice-behavior change lands without a
   way to observe its effect. Impressions lie; latency histograms do not.
4. **Safe by default** — voice is not authentication. Irreversible or
   third-party-visible actions need more than a spoken "yes".
5. **Reuse before invention** — the OpenJarvis base already ships
   schedulers, memory backends, approval stores, 20+ messaging channels and
   browser tools. Most roadmap items are *integration*, not new subsystems.

## Success metrics

These are the numbers the roadmap exists to move. P0-1 makes them
observable; everything else is judged by them.

| Metric | Target direction |
|--------|------------------|
| False wake activations per hour | down |
| Estimated missed wake words | down |
| Turns cut off mid-sentence (EOT misfires) | down |
| Dead-air waits after end of speech | down |
| Wake → first spoken audio latency | down |
| User repetition/correction rate ("I said…", "no, …") | down |
| Barge-in success rate | up |
| Coder tasks ending `uncertain` | down |
| Confirmations completed without re-prompt | up |
| Turns answered 100 % locally | up |

---

## Execution order

The first three slices, in order, because everything else depends on them:

1. **P0-1 Voice quality telemetry** — you cannot improve what you cannot see.
2. **P0-4 Confirmation hardening** — safety groundwork before memory writes,
   reminders and proactive actions start asking for approvals.
3. **P1-1 + P1-2 Memory and reminders** — highest value-per-effort in the
   whole roadmap; both reuse existing primitives.

---

## P0 — Consolidate what exists

### P0-1 Voice quality telemetry — size M

**Problem.** Every voice tuning decision today is subjective. There is no
record of false wake-ups, EOT misfires, latency breakdowns or barge-in
failures, so regressions are invisible and improvements unprovable.

**Thin slice.** Emit one structured event per voice turn on the `EventBus`
(or a dedicated local store), with per-stage timings and outcomes — no raw
audio, no transcript content by default.

- Wake: timestamp, model score, whether a turn actually followed
  (false-activation estimate).
- Capture: speech-start latency, utterance duration, EOT decisions
  (pause length, Smart Turn probability, hold/commit outcome).
- STT: backend, duration, empty-transcript flag.
- Agent: time to first token, tool calls (name + duration + whether a
  confirmation fired), total turns.
- TTS: time to first audio, total playback time.
- Outcome: completed / barged / empty / error / echo-dropped.

Surface as: `jarvis hydro report` (aggregate stats over a time window) and
a compact quality section in the debug overlay.

**Implementation pointers.** `src/openjarvis/channels/voice.py` (turn
lifecycle already has hooks at `_handle_utterance`, `_end_of_turn_reached`,
`_request_interrupt`), `src/openjarvis/core/events.py` (extend or reuse
`CHANNEL_MESSAGE_*` / `TRACE_*`), `src/openjarvis/channels/voice_ui.py`
(overlay endpoint).

**Acceptance criteria.**

- After a day of normal use, `jarvis hydro report` shows every metric in
  the success-metrics table with counts and percentiles.
- No audio and no transcript text is persisted by this feature.
- Overhead is invisible: no measurable added latency on the turn path.

**Metric it moves.** All of them — this is the instrumentation layer.

---

### P0-2 `hydro doctor` — environment calibration — size M

**Problem.** Half the tuning knobs in `[channel.voice]` exist to compensate
for the physical environment (mic gain, room noise, speaker bleed,
reverberation), yet nothing helps the user pick them. `jarvis hydro
--check` verifies presence, not fitness.

**Thin slice.** Extend the check into a `doctor` command that measures:

- ambient noise floor (few seconds of idle listening) → recommends
  `silence_threshold` / `idle_speech_threshold`;
- input/output device identity and sample-rate negotiation;
- wake-word model, STT, EOT and TTS model presence and load time;
- optional speaker→mic loopback estimate → recommends
  `post_playback_gate_seconds` and `echo_memory_seconds`;
- a clear pass/warn/fail report with the exact TOML keys to change.

Audio captured during calibration is analyzed in memory and discarded;
nothing is written to disk without an explicit opt-in flag.

**Implementation pointers.** `src/openjarvis/speech/capture.py` (MicCapture
already exposes RMS), `src/openjarvis/core/config.py` (the knobs to
recommend), existing `--check` wiring in the CLI voice command.

**Acceptance criteria.**

- On a misconfigured machine (wrong device, missing model, noisy room),
  doctor names the problem and the fix in plain language.
- Recommendations are conservative: doctor never writes config itself in
  v0, only prints the suggested TOML block.

**Metric it moves.** Missed wake words, EOT misfires, echo incidents.

---

### P0-3 Voice regression harness — size L

**Problem.** Voice behavior is only tested as logic with mocked audio.
Real failure modes — echo tails, noise bursts, French pause prosody, TTS
bleed — are acoustic and currently untestable in CI.

**Thin slice.** A corpus-driven harness:

- small library of synthetic or willingly-recorded clips (licensed for the
  repo) covering: clean commands, hesitant French speech, English speech,
  background TV/music, far-field voice, TTS-playback echo;
- a runner that feeds clips through the capture → wake → EOT → STT path
  with a virtual clock, asserting outcomes (turn opened/ignored, trigger
  matched/refused, commit timing);
- regression scenarios for the critical invariants: no self-wake on TTS
  echo, no self-interrupt when speaking a trigger phrase, French hesitation
  not cut, phantom echo-tail turns dropped.

**Implementation pointers.** `tests/channels/test_voice.py` and
`test_voice_eot.py` already fake most of the pipeline — the harness
generalizes that pattern to real audio bytes.
`src/openjarvis/speech/capture.py` (ring buffer injection point).

**Acceptance criteria.**

- Corpus runs in the standard pytest invocation without a microphone.
- Each of the critical invariants above has at least one failing-then-
  passing clip.
- New acoustic bug fixes come with a reproducing clip.

**Metric it moves.** All quality metrics stop regressing silently.

---

### P0-4 Confirmation and loopback hardening — size M

**Problem.** Voice confirmation is binary yes/no over whatever the model
chose to say. Approvals have no scope or expiry, the loopback read
endpoints expose transcripts to any local process, and there is no local
audit trail of what was approved.

**Thin slice.**

1. **Scoped approvals** — each confirmation carries exactly what is being
   approved (tool, target repo/path/task id, whether it launches an
   external agent), a scope (`once` / `this task` / `this session`) and an
   expiry. The spoken prompt must name the consequential parameters —
   target, action, irreversibility.
2. **Audit log** — every confirmation request and decision (accepted,
   refused, timed out) appended to a local append-only log; surface the
   last decisions in the tasks overlay.
3. **Loopback privacy mode** — config option to require the per-instance
   token on the read endpoints too, or to redact transcript text from
   `/voice/debug` while keeping state/levels public. Default unchanged on
   single-user machines, documented for multi-user ones.
4. **Egress visibility** — turns that touched the network (web tools,
   remote LLM) are marked as such in the overlay: local / network / cloud.

**Implementation pointers.** `src/openjarvis/tools/_stubs.py`
(`ToolExecutor` confirmation path, already voice-aware),
`src/openjarvis/channels/voice.py` (`_ask_confirmation`,
`_listen_confirmation`), `src/openjarvis/channels/voice_ui.py`,
`src/openjarvis/core/config.py` (`security.confirm_tools`).

**Acceptance criteria.**

- A confirmation prompt for a Coder launch names the repo and the fact
  that an autonomous session will start; approving preparation-only never
  launches anything.
- Every approval decision is recoverable from the audit log after a
  restart.
- With privacy mode on, unauthenticated local processes cannot read
  transcript content.

**Metric it moves.** Confirmations completed without re-prompt; zero
approvals misunderstood by the user.

---

## P1 — Daily usefulness

### P1-1 Voice memory commands — size M

**Problem.** Hydro answers questions but does not learn who you are in a
controlled way. The base already ships `memory_manage`,
`user_profile_manage`, `memory_store` and `memory_search` — none of it is
deliberately voice-exposed.

**Thin slice.** Reliable handling of four intents:

- *"remember that…"* → confirm what will be written, then write;
- *"forget what you know about…"* → show matches, confirm, delete;
- *"correct: it's no longer X but Y"* → confirm the edit;
- *"what do you know about…?"* → answer with source and age of each fact.

Rules: writes and deletes always confirm; answers cite whether the fact
came from `MEMORY.md`, `USER.md` or the retrieval backend; nothing is
recorded automatically without the explicit "remember" intent.

**Implementation pointers.** `src/openjarvis/tools/memory_manage.py`,
`user_profile_manage.py`, `storage_tools.py`; persona file semantics in
`docs/user-guide/agents.md`; confirmation path from P0-4.

**Depends on.** P0-4 (writes need scoped confirmation).

**Acceptance criteria.**

- All four intents round-trip correctly in a scripted end-to-end test.
- The user can always inspect exactly what will be written before
  confirming.
- No passive fact extraction happens without the explicit intent.

**Metric it moves.** User correction rate drops over time; repeat-
  explanation rate drops.

---

### P1-2 Voice reminders and scheduled tasks — size M

**Problem.** The scheduler exists upstream; Hydro cannot use it. The most
natural voice request in the world — "remind me in 20 minutes" — has no
answer.

**Thin slice.**

- *"remind me in 20 minutes to…"* / *"every morning at 8, …"* → creates a
  scheduler task whose action is an announcement through the existing
  `voice_announce` endpoint;
- *"what are my reminders?"* / *"cancel the … reminder"* → list/cancel
  through the same scheduler store;
- announcements queue politely: never talk over an ongoing reply, serialize
  with the voice loop (the announce endpoint already does this).

**Implementation pointers.** `src/openjarvis/scheduler/` (TaskScheduler,
store), `src/openjarvis/channels/voice_announce.py`,
`docs/user-guide/scheduler.md`. The orchestrator needs a scheduling tool —
check `tools/` for what exists before writing one.

**Depends on.** Nothing hard; confirmation policy for *destructive* edits
(cancel) reuses P0-4.

**Acceptance criteria.**

- A reminder created by voice fires vocally at the right time, survives a
  Hydro restart (persistent scheduler store), and can be cancelled by
  voice.
- Announcements never interrupt mid-reply; they queue.

**Metric it moves.** First daily-use feature; measured by weekly active
reminder count.

---

### P1-3 Notification center — size M

**Problem.** Proactive announcements, task pop-ups, scheduler reminders and
agent completions are four unrelated mechanisms competing for the same
mouth. Nothing prioritizes, queues or silences them.

**Thin slice.** One announcement queue inside the voice channel:

- priorities (`info` / `action-required` / `urgent`), serialized playback,
  coalescing of duplicates;
- quiet hours config (`[channel.voice] quiet_hours` or per-day): non-urgent
  announcements are held, not lost, and summarized when quiet hours end;
- spoken control: *"what did I miss?"*, *"don't disturb me for an hour"*;
- overlay view of pending and held announcements.

**Implementation pointers.** `src/openjarvis/channels/voice_announce.py`
(endpoint already serializes playback), `voice_tasks.py` (pop-up
mechanism), scheduler integration from P1-2.

**Depends on.** P1-2 (reminders are the first mass source of announcements).

**Acceptance criteria.**

- During quiet hours nothing non-urgent plays; at the end, one summary
  plays instead of N separate items.
- Two simultaneous announcements never overlap audio.

**Metric it moves.** Announcement fatigue: user-initiated "stop"
interruptions of announcements go down.

---

### P1-4 Unified task model — size L

**Problem.** Voice tool tasks, the persistent Coder queue, managed agents,
scheduler entries, Devin sessions and proactive pending actions are five
parallel universes with different state machines, lifetimes and UIs.

**Thin slice.** A shared task vocabulary — not a rewrite, a façade:

```text
Task:
  origin   voice | schedule | channel | proactive | api
  kind     question | action | delegation | reminder | approval
  state    queued | waiting_confirmation | running | blocked |
           done | failed | uncertain
  approval none | once | task | session
```

- the tasks overlay reads every source through this façade;
- one cancellation path, one recovery path, one audit view;
- migration is per-source: Coder queue first, scheduler second, proactive
  actions third.

**Implementation pointers.** `src/openjarvis/agents/coder_queue.py`,
`coder_dispatcher.py`, `src/openjarvis/channels/voice_tasks.py`,
`src/openjarvis/tools/proactive_tools.py` (ApprovalStore).

**Depends on.** P0-4 (shared confirmation semantics), P1-2 (scheduler tasks
exist to be unified).

**Acceptance criteria.**

- The overlay shows Coder tasks and scheduler reminders in one list with
  consistent states.
- "Cancel" means the same thing everywhere.

**Metric it moves.** `uncertain` outcomes decline because recovery is
uniform; user confusion questions ("where is my task?") disappear.

---

### P1-5 Mobile continuity on one channel — size L

**Problem.** Hydro lives in one room. Tasks it starts outlive the user's
presence — but results, questions and approvals do not follow the user.

**Thin slice.** Pick **one** upstream channel (Slack or Telegram are the
best-documented) and implement the minimal loop:

1. a voice-started delegated task (Coder, Sherlock, Wolf) can notify its
   completion/failure to the bound chat;
2. replies `status` / `cancel` / `approve` in that chat map back to the
   unified task model;
3. binding is explicit config, off by default; no audio ever leaves the
   machine — text only.

**Implementation pointers.** `docs/user-guide/channels-and-connectors.md`
(Slack Socket Mode setup), `src/openjarvis/channels/slack.py`,
`telegram.py`; task correlation ids from P1-4.

**Depends on.** P1-4 strongly recommended (task identity must survive
across channels).

**Acceptance criteria.**

- Start a Coder task by voice, leave, receive the result on the phone,
  cancel a second task from the phone.
- The phone channel can never approve something the voice confirmation
  policy would have refused.

**Metric it moves.** Tasks abandoned because the user walked away go to
zero.

---

### P1-6 Adaptive endpointing and noise handling — size L

**Problem.** EOT and VAD thresholds are global constants. Real speakers
have personal pause habits; real rooms have changing noise.

**Thin slice.** With P0-1 data in hand:

- per-install adaptation of `silence_threshold` and EOT parameters from
  observed turn outcomes (misfires, dead-air), bounded and reversible —
  adaptation never exceeds the documented safe ranges;
- noise-adaptive VAD: slow tracking of ambient RMS with hysteresis, so a
  noisy afternoon doesn't open phantom turns and a quiet night doesn't
  miss whispers;
- every adaptation is logged and visible in `hydro report`.

**Implementation pointers.** `src/openjarvis/speech/turn_detector.py`,
`voice.py` (`_end_of_turn_reached`, `_feed_idle_speech`), config bounds in
`core/config.py`.

**Depends on.** P0-1 (hard — no adaptation without measurement), P0-3
(regressions must be caught).

**Acceptance criteria.**

- EOT misfire rate measurably drops on real usage without degrading the
  P0-3 corpus results.
- Adaptation is auditable and can be frozen (`eot_adaptive = false`).

**Metric it moves.** Cut-offs, dead-air, phantom turns.

---

## P2 — Differentiating capabilities

### P2-1 Proactive action inbox — size L

**Vision.** Hydro notices something actionable, prepares it, and waits for
a decision — instead of either doing nothing or acting unilaterally. The
base already has the machinery (`proactive_tools.py`: `queue_action`,
`get_pending_actions`, `record_decision`, `execute_pending_actions`); what
is missing is the voice/overlay product surface and the safety model.

**Thin slice.** Surface the existing ApprovalStore as a first-class inbox:

- voice: *"is there anything waiting for me?"* → reads pending actions
  with their risk level; approve/reject by voice for reversible actions
  only;
- overlay: pending-action cards with the exact diff/impact;
- policy: irreversible or third-party-visible actions (sending messages,
  deleting) require UI confirmation, never voice alone.

**Depends on.** P0-4, P1-4.

**Metric.** Actions completed with zero manual preparation; zero regret
events.

---

### P2-2 Personal context connectors — size L

**Vision.** Calendar/email/drive awareness for questions like *"what do I
have today?"*, *"prepare me for my 2pm meeting"*. Connectors exist
upstream; the missing piece is the data-boundary matrix: which data may
reach which model.

**Thin slice.** One connector (calendar), one use case (daily agenda +
meeting prep in the morning digest), explicit per-source data-boundary
config, redaction before any non-local inference.

**Depends on.** P0-4 (egress visibility), P1-1 (meeting prep benefits from
memory).

---

### P2-3 Voice-oriented multi-model routing — size L

**Vision.** Small fast local model for small talk and commands, larger
local model for reasoning, cloud only after explicit consent with
redaction. Directly attacks wake→first-audio latency, aligned with the
upstream multi-model orchestration and energy-aware routing workstreams.

**Thin slice.** Two-tier routing with a classifier on the transcript:
fast-path model answers in the hot path; escalation is seamless mid-turn
("let me think about that" filler already exists). Measure latency and
quality shift per tier via P0-1.

**Depends on.** P0-1 (measurement), P0-4 (cloud egress marking).

---

### P2-4 Browser automation by voice — size XL

**Vision.** *"Open the PR and summarize the comments"*, *"fill this form
but don't submit"*. Browser tools exist upstream (`browser_navigate`,
`browser_click`, `browser_type`, `browser_extract`, `browser_screenshot`).

**Thin slice.** Read-only first: navigate + extract + summarize. Writes
(form filling, clicking submit) only behind the strictest confirmation
tier, with the page summary read aloud before approval.

**Depends on.** P0-4, P2-1 (approvals infrastructure).

---

### P2-5 Voice feedback and learning loop — size M

**Vision.** Spoken feedback — *"that was useful"*, *"you cut me off"*,
*"too verbose"* — is captured as structured feedback on traces, feeding the
upstream learning stack (and the adaptive tuning of P1-6).

**Thin slice.** Three intents mapped to `feedback` records on the last
trace; weekly local summary of what feedback clustered where. No automatic
self-modification in v1: feedback informs, humans decide.

**Depends on.** P0-1 (traces to attach feedback to).

---

## Feature discovery process

The roadmap is fed by a standing process, not by inspiration.

### Capability matrix (run quarterly or after upstream merges)

Generate the inventory from the actual registries — tools, agents,
channels, engines, memory backends — with the columns:

| Column | Question |
|--------|----------|
| Exists upstream? | is the primitive already shipped |
| Voice-exposed? | can Hydro use it hands-free today |
| Safe by default? | what confirmation tier does it need |
| Documented / tested? | docs and test coverage exist |
| Voice value | does hands-free control add real value |

The gaps — exists but not voice-exposed, with high voice value — are the
cheapest roadmap items. Current known gaps: scheduler, memory management,
proactive approvals, messaging channels, browser tools.

### Local usage mining (continuous)

Use P0-1 telemetry plus the existing `TraceStore` to review, on a regular
cadence: intent clusters, failed requests, repeated rephrasing, never-used
tools, confirmation refusals. No raw audio, no transcript export — local
aggregation only. Four review questions:

1. What did the user try to do that failed?
2. What should have been proactive but was not?
3. What is never used and should be removed or fixed?
4. What does the user not yet trust Hydro to do?

### Scoring

```text
score = 3 × user value
      + 2 × voice fit
      + 2 × reuse of existing primitives
      + 1 × local-first differentiation
      − 2 × implementation cost
      − 3 × security/privacy risk
```

High score + low risk → thin slice now. High score + high risk → design
first. Low value + trivial cost → opportunistic polish. Everything else →
backlog.

### Experiment rules

- one improvement slice + at most one discovery slice in flight at a time;
- every experiment states its metric and rollback before starting;
- voice-behavior changes must pass the P0-3 corpus before real use.

---

## Anti-goals

Things this roadmap deliberately does **not** pursue:

- **Voice authentication.** Speaker verification as a convenience layer is
  conceivable; voice as a security boundary is not.
- **Always-on cloud transcription.** STT stays local; cloud STT would
  break the core promise.
- **Feature parity with Alexa/Siri.** Hydro wins on local-first, privacy
  and deep integration with the user's actual work — not on trivia skills.
- **Passive recording of facts.** Memory writes are always intentional and
  confirmed (P1-1).
- **Autonomy without audit.** Every proactive action is prepared, visible
  and reversible, or it does not happen.

---

## Status tracking

| Item | Title | Status |
|------|-------|--------|
| P0-1 | Voice quality telemetry | proposed |
| P0-2 | `hydro doctor` calibration | proposed |
| P0-3 | Voice regression harness | proposed |
| P0-4 | Confirmation and loopback hardening | proposed |
| P1-1 | Voice memory commands | proposed |
| P1-2 | Voice reminders and scheduler | proposed |
| P1-3 | Notification center | proposed |
| P1-4 | Unified task model | proposed |
| P1-5 | Mobile continuity on one channel | proposed |
| P1-6 | Adaptive endpointing | proposed |
| P2-1 | Proactive action inbox | proposed |
| P2-2 | Personal context connectors | proposed |
| P2-3 | Voice-oriented multi-model routing | proposed |
| P2-4 | Browser automation by voice | proposed |
| P2-5 | Voice feedback and learning loop | proposed |

Status values: `proposed` → `accepted` → `in progress` → `thin slice done`
→ `iterated`. Update this table in the same commit that changes a status.
