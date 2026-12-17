"""Fail closed on partial runs, including an interrupted retry of an existing stage."""

import fcntl
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

ROOT = Path("artifacts/metrics")
STATE = ROOT / "run.json"


def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def payload(data):
    return hashlib.sha256(
        json.dumps(
            data, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def inputs():
    files = {
        Path(line[66:])
        for line in Path("docs/distributed_inputs.sha256").read_text().splitlines()
    }
    for pattern in (
        "uv.lock",
        "pyproject.toml",
        "src/bdb/**/*.py",
        "experiments/*.py",
        "configs/*",
        "artifacts/tables/predraft_gm_board.csv",
        "artifacts/metrics/0*.json",
    ):
        files.update(p for p in Path().glob(pattern) if p.is_file())
    return {str(p): digest(p) for p in sorted(files)}


def artifact(i):
    (p,) = ROOT.glob(f"{i}_draft3_*.json")
    return p


def read(i):
    data = json.loads(artifact(i).read_bytes())
    data.pop("_run")
    return data


def board():
    return read(11)["fresh_board"]


def atomic(path, data):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(data, allow_nan=False))
    os.replace(temp, path)


def verify(state, stop):
    if state["status"] != "ok" or len(state["outputs"]) != stop - 11:
        raise RuntimeError("Failed or incomplete run")
    prior = {}
    for j in range(11, stop):
        p = artifact(j)
        x = json.loads(p.read_bytes())
        meta = x.pop("_run")
        if (
            meta["run_id"] != state["run_id"]
            or meta["stage"] != j
            or meta["inputs"] != state["inputs"]
            or meta["previous"] != prior
            or meta["payload_sha256"] != payload(x)
            or state["outputs"][str(j)] != digest(p)
        ):
            raise RuntimeError(f"Stale result {j}")
        prior[str(j)] = digest(p)


def stage(i, func):
    with (ROOT / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = (
            {"run_id": uuid4().hex, "outputs": {}, "status": "ok"}
            if i == 11
            else json.loads(STATE.read_bytes())
        )
        atomic(STATE, dict(state, status="running", stage=i))
        try:
            if i == 11:
                state["inputs"] = inputs()
            else:
                state["outputs"] = {
                    k: v for k, v in state["outputs"].items() if int(k) < i
                }
                verify(state, i)
                if inputs() != state["inputs"]:
                    raise RuntimeError("Input drift since experiment 11")
            func()
            p = artifact(i)
            x = json.loads(p.read_bytes())
            if i == 17:
                verify(state, 17)
            x["_run"] = {
                "stage": i,
                "run_id": state["run_id"],
                "timestamp": datetime.now(UTC).isoformat(),
                "inputs": state["inputs"],
                "previous": state["outputs"],
                "payload_sha256": payload(x),
            }
            atomic(p, x)
            state["outputs"][str(i)] = digest(p)
            atomic(STATE, state)
        except BaseException:
            atomic(STATE, dict(state, status="failed", stage=i))
            raise
