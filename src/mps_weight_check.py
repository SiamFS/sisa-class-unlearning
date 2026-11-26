"""Weight-level exactness on MPS (C3, F21/F36): scratch S3 store vs the S3 store that served the deletion.

The store is content-addressed by lineage hash, so a component the scratch build trained and the component the unlearned
system deploys share one file name. For every scratch_S3_seed{s}_del{c}_rep{r} store, compare each checkpoint's state
with the same-named checkpoint in S3cap875nat_seed{s}. CPU only, seconds. Writes results/mps_weight_check.md.

Usage: .venv/bin/python -m src.mps_weight_check
"""
import re

import torch

from src import common as C


def main():
    rows = []
    for sd in sorted(C.CKPT_DIR.glob("scratch_S3_seed*_del*_rep*")):
        s, c, r = map(int, re.match(r"scratch_S3_seed(\d+)_del(\d+)_rep(\d+)", sd.name).groups())
        od = C.CKPT_DIR / f"S3cap875nat_seed{s}"
        files = sorted(sd.glob("*.pt"))
        if not any(f.name.startswith("gate-") for f in files):  # gate is trained last: build still running
            continue
        missing, mx, nv, nd = [], 0.0, 0, 0
        for f in files:
            if not (od / f.name).exists():
                missing.append(f.name); continue
            sa = torch.load(f, map_location="cpu", weights_only=False)["state"]
            sb = torch.load(od / f.name, map_location="cpu", weights_only=False)["state"]
            assert sa.keys() == sb.keys(), f.name
            for k in sa:
                if torch.is_tensor(sa[k]) and sa[k].numel():
                    d = (sa[k].double() - sb[k].double()).abs()
                    mx = max(mx, d.max().item()); nv += sa[k].numel(); nd += int((d > 0).sum().item())
        rows.append((s, C.CIFAR10_CLASSES[c], r, len(files), len(missing), nv, nd, mx))
    out = ["# MPS weight-level check: scratch S3 vs unlearned S3 (by `src/mps_weight_check.py`)", "",
           "| seed | deleted | rep | components | missing in S3 store | values compared | values differing | max abs Δ |",
           "|---|---|---|---|---|---|---|---|"]
    out += [f"| {s} | {n} | {r} | {k} | {m} | {nv:,} | {nd} | {mx:g} |" for s, n, r, k, m, nv, nd, mx in rows]
    (C.ROOT / "results" / "mps_weight_check.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
