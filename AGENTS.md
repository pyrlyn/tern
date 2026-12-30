# AGENTS.md

Before changes, read the current
[Pyrlyn organization policy](https://github.com/pyrlyn/.github/blob/main/docs/Home.md),
including the Markdown filename rule. Apply only
[engineering profiles](https://github.com/pyrlyn/.github/blob/main/docs/profiles/index.md)
relevant to this repository.

Follow more-specific project and nested agent instructions without silently waiving
mandatory organization safety or owner-approval rules. If applicable instructions conflict
or the canonical policy is unavailable for a policy-sensitive change, ask the maintainer.

If an AGENTS.md or CLAUDE.md exists higher in the tree, follow it too; on conflict, ask the creator.

## What this repo is

tern is an inference runtime for ternary LLMs on Apple Silicon, written in Zig with Metal compute
kernels. It runs Ternary Bonsai 27B from its own `.tern` weight file and is checked against the
greedy tokens of MLX-LM. The repository also holds the model converter and the benchmark harness
that compares tern with llama.cpp and MLX-LM.

| Path | Role |
| --- | --- |
| `src/` | The engine, the Metal kernels and the command line |
| `tools/convert.py` | MLX safetensors to `.tern` |
| `bench/` | Prompts, rendered token ids, bench scripts, results |
| `plan/` | Goals, decisions, findings and the task folders |
| `docs/` | Documentation vault, starting at `docs/Home.md` |

## Documentation

The repository root is the Obsidian vault (`.obsidian/`); notes live in `docs/` and start
from `docs/Home.md`. This vault uses internal wiki-links and embeds; use
Markdown links for external URLs and source files.
Follow the [organization Markdown vault rules](https://github.com/pyrlyn/.github/blob/main/docs/markdown-vault.md).

## CI workflows

The project-specific CUE definitions are in `ci/cue` and use [pyrlyn/ci](https://github.com/pyrlyn/ci).
Follow the [CUE-generated CI profile](https://github.com/pyrlyn/.github/blob/main/docs/profiles/ci-cue.md).
Use these actual generator commands:

```bash
bash ci/cue/gen.sh         # write the workflows
bash ci/cue/gen.sh check   # fail when they differ
bash ci/cue/gen.sh update  # take the newest pyrlyn/ci, then write them
```
