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

- [2026-12-13](2026-12-13.md): Completed M0–M4 on H100 (`7.8ms` PoW, `97.3ms` `2^26` NTT, `111.1 tok/s` `IMMA`, `1.00x` G8 witness, `0.52 GiB` streaming PCS, `1.25 MiB` `setup`, `0.96 MiB` `link`), M0 & M1 re-audits `PASS`, closed M2/M3 audit, M5–M6 active.

## Template for a New Date

```markdown
# YYYY-MM-DD Development Log

## Task: Short Title

### Goal
### Changes and Decisions
### Validation
### Open Questions and Next Steps
```
