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

- [2026-12-13](2026-12-13.md): Built & independently audited M0–M4 to `PASS` (`7.8ms` PoW, `97.3ms` `2^26` NTT, `111.1 tok/s` `IMMA`, `1.00x` G8, `0.52 GiB` PCS, `1.24 MiB` setup, `0.97 MiB` link); M5–M6 benchmarks & red-team audit active.
- [2026-12-14](2026-12-14.md): Completed M5–M6, 3 `Codex` `gpt-6.2-sol` (`max`) audit rounds (`0 CRITICAL/HIGH`), and H200 long-seq benchmarks (`SMALL` `T<=512` `1.99 MiB`/`125ms` ver; `1B` `T<=4096` gen & `T<=64` ZK; `8B` `T<=2048`).
- [2026-12-15](2026-12-15.md): Landed `ARCHZKP-PROD-V2`, `0.5B..8B` presets & 3-audit zero-proto-change H100 loop (`8B` SU `72.6s`, Link `24.8s`, T64 `28.3s`, T128 `65.6s`; `3B` SU `34.7s`/T128 `32.6s`; Verify `78–133ms`).
- [2026-12-16](2026-12-16.md): Ran 5-wave zero-proto-change Codex gpt-6.2-sol H100 optimization & audit loop (8B SU 93.2->53.9s/-166G RSS, Link 33.2->16.6s, T16/64/128 12.5/30.6/66.8->7.5/18.9/42.6s; 3B SU 47.0->22.5s; 1.5B T256 42.2->23.3s).
- [2026-12-17](2026-12-17.md): Added concise 6-preset hyperparameter (`TierConfig`/`RegimeParams`) and 5-stage (`Setup`/`Link`/`Infer`/`Prove`/`Verify`) solo-H100 benchmark tables to `README.md` and `docs/PRESETS_AND_BENCHMARKS.md`.
- [2026-12-18](2026-12-18.md): Built & 6-round audited ARCHZKP-PROD-V3 (0 CRIT/HIGH/MED: coset blinding, 1/4 online RS, Half-Merkle/arena, AZKPBT03 Batch=B, IMMA Jagged) on solo H100 (8B SU 46.9s, LK 12.1s, T128 23.2s/-60G RSS, T1024 302.6s, B32).
- [2026-12-19](2026-12-19.md): Shipped V3.1 two-wave IMMA/idle-skip/Batch-VM loop (409/409 0-spill, 0 CRIT/HIGH/MED, 10/10 frozen v3.0 verifier PASS): 8B T128 11.55s (11.1 t/s), B32 11.8 t/s (2.47x, 78.5G RSS), 3B 17.7 t/s, 0.5B 34.9 t/s.

## Template for a New Date

```markdown
# YYYY-MM-DD Development Log

## Task: Short Title

### Goal
### Changes and Decisions
### Validation
### Open Questions and Next Steps
```
