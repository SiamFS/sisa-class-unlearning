"""Training FLOPs per sample (forward + backward, counted by torch.utils.flop_counter on CPU) for each component type.
Used by summarize.py to turn samples processed into training FLOPs per deletion, a hardware-independent cost that,
unlike the sample count, weights the gate's cheap 16x16 samples correctly (self-review O1). Validation excluded.
Usage: ERASE_DEVICE=cpu .venv/bin/python -m src.bench_flops
"""
import torch
from torch.utils.flop_counter import FlopCounterMode

from src import common as C
from src.arcane import OneClassNet
from src.system import Gate, Specialist


def train_flops_per_sample(m, size=32, batch=64):
    x = torch.randn(batch, 3, size, size)
    with FlopCounterMode(display=False) as fc:
        out = m(x)
        (out if torch.is_tensor(out) else out[0]).sum().backward()
    return fc.get_total_flops() / batch


def main():
    eid = "bench__flops"
    if C.result_exists(eid):
        return
    sp = Specialist(0, 0)
    for c in range(10):
        sp.head.add_class(c, 0)
    out = {"specialist": train_flops_per_sample(sp),  # ResNet-20 trunk; also S0, S1 shard models and S6
           "gate": train_flops_per_sample(Gate(2, 0, "flops")),  # input resized to 16x16 inside forward
           "one_class": train_flops_per_sample(OneClassNet(0, 0))}
    print({k: f"{v / 1e6:.1f} MFLOP" for k, v in out.items()})
    C.write_result(eid, {"train_flops_per_sample": out, "note": "forward+backward, batch 64, 32x32 input; validation excluded"})


if __name__ == "__main__":
    main()
