"""S0 under a time budget (self-review objection O1): how accurate is a monolithic retrain given only the time a
class-aware deletion takes? Same recipe and seeding as S0 (src.run_s0), but early stopping is disabled and the run
stops after max(BUDGETS) epochs; after each budget epoch E the best-so-far checkpoint (the same best-val rule as
_fit) is evaluated on the test set. TTC at E = training + validation time of epochs 1..E (test-eval time excluded).
The training trajectory is the same as the first epochs of the S0 retrain (deterministic), so this is S0 stopped
early at a time budget, not a re-tuned schedule (a schedule tuned for the budget could only do better).
Exact: trained on D \\ D_c only.
Usage: .venv/bin/python -m src.s0_budget --seed 0 [--classes all] [--budgets 1,2,3,4]  (non-default budgets: own exp id)
"""
import argparse
import copy
import time

from src import common as C
from src.run_s0 import Mono, train_mono
from src.system import Pool, Recipe

BUDGETS = (5, 7, 10, 15, 20, 24, 30, 35)  # epochs; ~9.4 s/epoch: 7 ~ S3 K=5 (61 s), 24 ~ cap 0.5 (223 s), 35 ~ cap 0.875 (326 s)


def main():
    from src.run_s3 import evaluate
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--classes", default="all")
    ap.add_argument("--budgets", default=None, help="comma-separated epoch budgets (default BUDGETS)")
    a = ap.parse_args()
    budgets = tuple(int(x) for x in a.budgets.split(",")) if a.budgets else BUDGETS
    cfg = "resnet20mono_plateau_trunc" + ("" if budgets == BUDGETS else "_E" + "-".join(map(str, budgets)))
    pool = Pool(C.load_split("repo")); log = lambda s: print(s, flush=True)
    r = Recipe(max_epochs=max(budgets), min_epochs=max(budgets))  # no early stop before the largest budget
    for c in (range(C.NUM_CLASSES) if a.classes == "all" else [int(x) for x in a.classes.split(",")]):
        eid = C.exp_id(C.DATASET, "S0budget", cfg, C.CLASSES[c], a.seed)
        if C.result_exists(eid):
            continue
        keep = [k for k in range(C.NUM_CLASSES) if k != c]
        st = {"best": -1.0, "state": None, "epoch": 0, "overhead": 0.0, "t0": None, "points": []}

        def hook(model, acc):
            C.sync(); t_in = time.perf_counter()
            st["epoch"] += 1
            if acc > st["best"] + r.min_delta:  # same rule as _fit
                st["best"] = acc; st["state"] = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if st["epoch"] in budgets:
                m = copy.deepcopy(model); m.load_state_dict(st["state"]); m.eval()
                ev = evaluate(Mono(m, keep), pool, deleted=[c], modes=("gate",))["gate"]
                ttc = t_in - st["t0"] - st["overhead"]
                st["points"].append({"epochs": st["epoch"], "ttc_seconds": ttc, "best_val_acc": st["best"],
                                     "retain_acc": ev["retain_acc"], "forget_acc": ev[f"forget_acc_{c}"],
                                     "pred": ev["pred"]})
                log(f"  {C.CLASSES[c]} E={st['epoch']} TTC {ttc:.0f}s val {st['best']:.4f} retain {ev['retain_acc']:.4f}")
            C.sync(); st["overhead"] += time.perf_counter() - t_in

        C.sync(); st["t0"] = time.perf_counter()
        _, fit = train_mono(pool, keep, a.seed, r, log, hook=hook)
        C.write_result(eid, {"recipe": r.__dict__, "deleted": [c], "budgets_epochs": list(budgets),
                             "points": st["points"], "val_history": fit["history"], "seconds_incl_eval": fit["seconds"]})
        log(f"wrote {eid}")


if __name__ == "__main__":
    try:
        main()
    except C.PauseRequested as e:
        print("PAUSED:", e)
