"""Prepare the pinned CPU model without changing the main sklearn installation."""

import hashlib
import subprocess
import tempfile
from pathlib import Path
from urllib.request import urlopen

EXPECTED = "2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736"
URL = "https://huggingface.co/Prior-Labs/TabPFN-v2-reg/resolve/main/tabpfn-v2-regressor.ckpt"


def main():
    path = Path("data/tabpfn-v2-regressor.ckpt")
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        with urlopen(URL, timeout=90) as response:
            weights = response.read()
        if hashlib.sha256(weights).hexdigest() != EXPECTED:
            raise ValueError("Checkpoint mismatch")
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            f.write(weights)
        Path(f.name).replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("Unexpected checkpoint")
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--target",
            "data/pfn_deps",
            "--no-deps",
            "scikit-learn==1.5.2",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
