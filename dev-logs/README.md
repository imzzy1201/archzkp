# Development Logs

Record repository maintenance, architectural decisions, C++20/CUDA implementation milestones, security audits, and H100 cluster validation results by date so that every change remains traceable.

## Conventions

- Use Asia/Shanghai dates (UTC+8) and name daily documents `YYYY-MM-DD.md`.
- Append tasks to the existing document on the same day. For a new date, create a document and add its link to the index below.
- Record goals, changes, validation commands and actual results, decisions or open questions, and next steps. Update the log before committing and include it with the related changes.
- Distinguish completed work, hypotheses, and plans. Record failed checks or checks not run. Preserve existing entries and append corrections when needed.
- Write logs in English. Link to large outputs, checkpoints, and benchmark artifacts from the log.
- Keep each index line at most 250 characters: one sentence naming the day's theme and its headline result. The daily document carries the detail; rewrite the index line when the day's headline changes rather than appending to it. Keep the index one contiguous list, with no blank lines between entries.

## Date Index

- [2026-12-13](2026-12-13.md): Completed M0 on H100 (`F_P[v]/(v^3-2)` `dot3`, RFC 7693 BLAKE2b/Merkle, 28b PoW `7.82 ms` median, 8-coset Four-Step CUDA NTT `97.3 ms` @ `2^26`, SHA-256-verified LUTs & 8-GPU Slurm CI); Wave 1 M1–M3 active.

## Template for a New Date

```markdown
# YYYY-MM-DD Development Log

## Task: Short Title

### Goal
### Changes and Decisions
### Validation
### Open Questions and Next Steps
```
