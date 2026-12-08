# vaya-cli

A minimal, single-binary Rust coding agent harness focused on low token usage, extreme output brevity, and multi-repo workflows.

## Features

- **Minimal 2-tool surface:** `bash` (with ANSI stripping, consecutive line deduplication, and head/tail truncation) and `edit` (create or unique string replacement).
- **Token-efficient by design:**
  - Dynamic Anthropic prompt-cache breakpoints on the latest conversation turn.
  - Periodic batch pruning of old `ToolResult` and `edit` payloads.
  - Compact `-U1` git diffs with automatic lockfile exclusions for `/review`.
  - Model routing via `--fast-model` (for `/compact`) and `--review-model` (for `/review`).
- **Repo-agnostic / multi-repo ready:** Works inside a single git repo or a parent folder containing multiple sibling git repositories.
- **Safety & review workflows:**
  - `/undo` — git tree-object checkpoints across all discovered repos without touching `.git/index` or `HEAD`.
  - `/review [ref]` and `vaya --review [ref]` — fresh-context, tool-less code review.
  - `/hook pre-push [ask|auto|off]` and `/hook install [ask|auto]` — intercept `git push` to run `/review`.
  - `--worktree` — run isolated inside temporary detached git worktree(s).

## Build & Test

```bash
cargo test
cargo build --release
```

The optimized binary is written to `target/release/vaya`.

## Usage

```bash
# Interactive REPL (Anthropic)
export ANTHROPIC_API_KEY=sk-ant-...
vaya

# Interactive REPL with model routing
vaya --model claude-sonnet-4-5 \
     --fast-model claude-haiku-4-5 \
     --review-model claude-opus-4-5

# OpenAI-compatible endpoint (e.g., local vLLM / Ollama / GLM)
vaya --provider openai --base-url http://localhost:8000/v1 --model glm-4

# One-shot task inside isolated worktree(s)
vaya --worktree "Fix the failing unit test"

# Standalone code review (exits 0 on LGTM, 1 on findings)
vaya --review
vaya --review main..HEAD
```

## REPL Commands

- `/review [ref]` — Fresh-context diff review
- `/hook [pre-push [ask|auto|off] | install [ask|auto] | uninstall]` — Manage pre-push review hooks
- `/undo` — Restore working tree(s) and conversation to previous turn
- `/compact` — Summarize conversation history using `--fast-model`
- `/confirm [on|off]` — Toggle confirmation prompt for mutating commands
- `/model <name>` — Switch primary model mid-session
- `/clear` — Clear conversation history
- `/help`, `/exit`

## License

MIT — see [LICENSE](LICENSE).
