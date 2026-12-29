# Agent rules — Echo

## Public-repository hygiene (MANDATORY before every push)

`origin` (`github.com:fredotran/Echo`) is a **public** repository.
`upstream` (`open-jarvis/OpenJarvis`) is public too — never push to it.

Before **every** push to `origin`, run this checklist:

1. **Review what ships.** List every commit and file going out —
   `git log origin/develop..HEAD --name-only` (or `but status -fv` /
   `but diff` under GitButler) — and read the diff of anything you did
   not write yourself. Other agents may have left uncommitted work in
   the tree; do not sweep it into your commits or pushes.

2. **Secret scan.** Grep the outgoing diff for credentials:

   ```bash
   git diff origin/develop...HEAD | rg -in \
     "api[_-]?key|secret|token|password|bearer|sk-[a-z0-9]|ghp_|hf_[a-z0-9]"
   ```

   The llama-server key in `~/.openjarvis/config.toml` must never appear
   in this repo — `~/.openjarvis/**` stays outside the source tree.

3. **Personal-data scan.** No real-name identifiers, no absolute home
   paths (`/home/<user>`), nothing copied from `~/.openjarvis` (SOUL.md,
   MEMORY.md, personas, digests, sessions, `agents.db`), no voice
   recordings or model weights, no personal notes or documents.

4. **Never commit runtime/personal artifacts.** `.env*`, `*.db*`,
   `*.log`, sessions, caches, `node_modules`, anything under the user's
   home outside this repo. `.gitignore` already covers the known cases —
   extend it rather than bypassing it.

5. **Stage deliberately.** No blind `git add -A` / `git add .` before a
   push; name the files. Check `git status` / `but status` first.

6. **When in doubt, stop.** If a file might contain personal data or a
   secret, do NOT commit or push it — flag it to the user instead.

## If a leak already happened

Say so immediately and plainly. Do not quietly rewrite history or force
— the user decides between history rewrite, credential rotation, or
making the repository private.

## Local voice testing

`jarvis hydro` captures the microphone and runs until stopped. When you
launch it for local testing, stop it when you are done (Ctrl+C, the
`hydro out` exit phrase, or `pkill -f "jarvis.*hydro"`). On machines where
the `hydro` systemd user service exists, prefer
`systemctl --user start|stop|status hydro` over bare launches — it handles
the process lifecycle and the single-instance lock for you.

## Running the test suite

The machine's shell exports a ROS Jazzy `PYTHONPATH`, which crashes
pytest plugin loading (`launch_testing` → missing `lark`). Run tests
with a clean environment:

```bash
env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest tests/ -q
```

`tests/channels/test_voice.py` collides with a live `hydro` service
(single-instance PID lock): stop the service first, or expect
`test_echo_tail_phantom_turn_is_dropped` to fail spuriously.
