"""P1A Model 1 (the paper's baseline CNN + full retrain), reimplemented: it is in no commit of the original repo.
Same network as the original shard model (src.common.SISANet, 621k params), paper split (42k/6k/12k), the original
config.py hyperparameters (Adam lr 8e-4, wd 5e-4, batch 64, max 80 epochs, early stopping patience 7 / min delta
5e-4 on val loss, label smoothing 0.15). Augmentation: crop+flip (the original used flip + colour jitter).
Trains on all classes, then retrains from scratch without the deleted class (the honest TTC baseline for audit d).
Usage: .venv/bin/python -m src.p1a_model1 dog
"""
import sys

import numpy as np

from src import common as C


def main(cls="dog"):
    eid = f"p1a__model1__sisanet__del-{cls}__s0"
    if C.result_exists(eid):
        return
    c = C.CIFAR10_CLASSES.index(cls)
    s = C.load_split("paper")
    cfg = C.TrainConfig(epochs=80, batch_size=64, lr=8e-4, weight_decay=5e-4, optimizer="adam", schedule="none",
                        label_smoothing=0.15, patience=7, min_delta=5e-4)
    te = C.DeviceData(s.x_test, s.y_test)
    out = {"config": cfg.__dict__, "split": "paper"}
    for tag, keep in (("full", np.ones(len(s.y_train), bool)), ("retrain_without", s.y_train != c)):
        C.set_seed(0)
        tr = C.DeviceData(s.x_train[keep], s.y_train[keep])
        vk = s.y_val != c if tag != "full" else np.ones(len(s.y_val), bool)
        va = C.DeviceData(s.x_val[vk], s.y_val[vk])
        model, cost, hist = C.train(C.SISANet(10), tr, va, cfg, seed=0)
        p = C.predict_proba(model, te).argmax(1).cpu().numpy()
        out[tag] = {"cost": cost, "epochs": len(hist), "test_acc_all": float((p == s.y_test).mean()),
                    "retain_acc": float((p[s.y_test != c] == s.y_test[s.y_test != c]).mean()),
                    "deleted_class_acc": float((p[s.y_test == c] == c).mean())}
        print(tag, out[tag], flush=True)
    C.write_result(eid, out)


if __name__ == "__main__":
    main(*sys.argv[1:2])
