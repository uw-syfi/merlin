## Summary
- Addresses #<issue> *(use `Closes #<issue>` only if this PR completely resolves the issue)*
- Target package: `merlin/...`
- Hardware tier verified: `hw-req:cpu-only` / `hw-req:1-chip` / `hw-req:full-node`

## Checklist
- [ ] Rebased cleanly onto latest `main` (no merge conflicts; GitHub Actions Tier-1 CPU CI is green)
- [ ] `python3 scripts/check_boundaries.py` and `ruff check merlin scripts` pass
- [ ] Tier-1 CPU tests pass **without** Neuron/NKI SDK installed (SDK imports are lazy or guarded with `pytest.importorskip`)
- [ ] If touching `bench/results/*.json`: regenerated `docs/LEADERBOARD.md` via `python3 scripts/render_leaderboard.py`
- [ ] If touching a default device path: opt-in env flag added OR real Trainium2 device parity across served bucket shapes attached (`run-device-gate`)
- [ ] **No raw benchmark/sweep JSONs**, traces, `.ntff` profiles, agent logs, private paths, credentials, weights, `.vibesys-state/`, or binary dumps committed (only validated `bench/results/*.json` scorecards)
- [ ] Checked open/recent PRs and `docs/KNOWN_DEAD_ENDS.md` to avoid duplicated work; documented any ruled-out experiments in `docs/KNOWN_DEAD_ENDS.md`

## Verification Results
```text
Paste local CPU / NKI-sim test summary, 1-chip device parity & latency (with --skew real for MoE), and projected 16-chip impact if applicable.
```
