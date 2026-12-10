## What this changes

<!-- One paragraph. Say why, not only what. -->

## Verification

- [ ] `python -m pytest tests -q`
- [ ] `ctest --test-dir build` (native)
- [ ] `python scripts/audit_numerics.py` when numerics changed
- [ ] `npm test && npm run build` in `studio/frontend` when the UI changed
- [ ] benchmarks re-run when speed is claimed, with numbers in the description

## Notes

<!-- Correctness risks, API changes, anything left undone. -->
