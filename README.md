# SuResearch

Clean, self-contained research code releases accompanying our papers.

Each subdirectory corresponds to one paper and contains minimal, standalone code, prompts, and reproduction notes (without heavy model weights or raw datasets).

## Projects

| Project | Paper | Venue | Links |
|---|---|---|---|
| **Arbiter** | *Arbiter: Preventing Destructive Escalation in Visual Grounding via Preservation-First Selection* | Preprint 2026 | [`Arbiter/`](./Arbiter) · [arXiv](https://arxiv.org/abs/2612.34290) |

## Structure & Conventions

- Every paper lives in its own top-level folder (`<project_name>/`) with a self-contained `README.md`, minimal core implementation, and BibTeX entry.
- Large binaries (model checkpoints, raw datasets, uncompressed videos/PDFs) are hosted externally so this repository stays lightweight and fast to clone.

## License

Unless otherwise specified inside an individual project directory, code in this repository is released under the [MIT + NO CLAUDE License (MITNC-1.0)](./LICENSE) (`LicenseRef-MITNC-1.0`).
