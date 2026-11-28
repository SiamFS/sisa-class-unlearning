"""S0 under a time budget on the measured request SEQUENCES (self-review O1, follow-up to F50/F51): does S3's slice reuse
across five requests beat a monolithic retrain stopped early? For each sequence run of S3 (same seed and request
order, read from results/raw/cifar10__seqS3__*), after request k the monolith is retrained on the classes still
present and its best-val checkpoint is evaluated on test after BUDGETS epochs. Same recipe/trajectory as src.s0_budget.
Usage: .venv/bin/python -m src.s0_budget_seq --seed 0
"""
import argparse
import copy
import json
import time

from src import common as C
from src.run_s0 import Mono, train_mono
from src.system import Pool, Recipe

BUDGETS = (10, 15, 20)  # 20 epochs ~ S3's mean cost per request in the sequences (197 s)


def main():
    from src.run_s3 import evaluate
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    pool = Pool(C.load_split("repo")); log = lambda s: print(s, flush=True)
    r = Recipe(max_epochs=max(BUDGETS), min_epochs=max(BUDGETS))
    for f in sorted(C.RESULTS_RAW.glob(f"cifar10__seqS3__*__s{a.seed}.json")):
        seq = json.loads(f.read_text())
        _, _, cfg, dele, _ = f.stem.split("__")
        eid = C.exp_id("cifar10", "S0budgetseq", cfg, dele.replace("del-", ""), a.seed)
        if C.result_exists(eid):
            continue
        steps = []
        for k, step in enumerate(seq["steps"], 1):
            gone = step["deleted"]; keep = [c for c in range(10) if c not in gone]
            st = {"best": -1.0, "state": None, "epoch": 0, "overhead": 0.0, "t0": None, "points": []}

            def hook(model, acc):
                C.sync(); t_in = time.perf_counter()
                st["epoch"] += 1
                if acc > st["best"] + r.min_delta:
                    st["best"] = acc; st["state"] = {k_: v.detach().clone() for k_, v in model.state_dict().items()}
                if st["epoch"] in BUDGETS:
                    m = copy.deepcopy(model); m.load_state_dict(st["state"]); m.eval()
                    ev = evaluate(Mono(m, keep), pool, deleted=gone, modes=("gate",))["gate"]
                    st["points"].append({"epochs": st["epoch"], "ttc_seconds": t_in - st["t0"] - st["overhead"],
                                         "retain_acc": ev["retain_acc"],
                                         "forget_acc_max": max(ev[f"forget_acc_{c}"] for c in gone)})
                C.sync(); st["overhead"] += time.perf_counter() - t_in

            C.sync(); st["t0"] = time.perf_counter()
            train_mono(pool, keep, a.seed, r, log, hook=hook)
            steps.append({"step": k, "deleted": gone, "points": st["points"]})
            log(f"  {cfg} step {k}: " + ", ".join(f"E={p['epochs']} {p['ttc_seconds']:.0f}s {p['retain_acc']:.4f}"
                                                   for p in st["points"]))
        C.write_result(eid, {"recipe": r.__dict__, "source_sequence": f.name, "budgets_epochs": list(BUDGETS),
                             "steps": steps})
        log(f"wrote {eid}")


if __name__ == "__main__":
    try:
        main()
    except C.PauseRequested as e:
        print("PAUSED:", e)
