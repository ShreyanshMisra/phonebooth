"""CPU-only TabPFN v2 worker with isolated sklearn 1.5.2."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from tabpfn import TabPFNRegressor


def main():
    torch.set_num_threads(2)
    file = Path("data/tabpfn-v2-regressor.ckpt")
    if (
        hashlib.sha256(file.read_bytes()).hexdigest()
        != "2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736"
    ):
        raise ValueError("Unexpected TabPFN weights")
    preds = {}
    with np.load(sys.argv[1]) as f:
        for key in f.files:
            if not key.endswith("_0"):
                continue
            name = key[:-2]
            x, y, rates = [f[f"{name}_{i}"] for i in range(3)]
            model = TabPFNRegressor(
                model_path=str(file),
                device="cpu",
                n_jobs=1,
                n_estimators=8,
                random_state=2027,
            )
            preds[name] = model.fit(x, rates).predict(y)
    np.savez(sys.argv[2], **preds)


if __name__ == "__main__":
    main()
