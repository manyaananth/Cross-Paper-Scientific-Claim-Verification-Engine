## Summary

- What changed:
- Owner / Role (`S1` / `S2` / `S3` / `S4` / `S5`):

## Verification

- Command run: `pytest -q`
- Output summary:

## Checklist

- [ ] Matches shared contracts in `src/common/contracts.md` and `src/common/schemas.py`
- [ ] `pytest -q` passes on CPU-only environment (no unconditional `.cuda()` calls)
- [ ] No large files (`*.npy`, `*.pt`, weights, `data/raw/`, `data/processed/*`) or secrets/tokens committed
- [ ] No `claims_dev` leakage into training, graph building, or threshold tuning
- [ ] `use_stubs` flags / `configs/default.yaml` settings respected
