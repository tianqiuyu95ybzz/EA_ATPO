"""Validate two complete ATPO SFT smoke checkpoints using non-sensitive receipts."""
import argparse
import json
import math
from pathlib import Path
import zipfile


def get(logpath):
    markers = []
    for line in logpath.read_text(encoding="utf-8").splitlines():
        # Distributed rank stdout can concatenate otherwise complete lines.
        parts = line.split("ATPO_RECEIPT ")[1:]
        for part in parts:
            markers.append(json.JSONDecoder().raw_decode(part)[0])
    return markers


def one(events, label, rank):
    selected = [record for record in events if record["event"] == label and record["rank"] == rank]
    if len(selected) != 1:
        raise ValueError(f"expected one {label} for rank {rank}")
    return selected[0]


def verify(checkpoint, log):
    first, second = (get(log / f"{phase}.log") for phase in ("save", "resume"))
    exits = [(log / f"{phase}.status").read_text().strip() for phase in ("save", "resume")]
    if exits[0] != "0" or exits[1] not in {"0", "124"}:
        raise ValueError("save or resume process failed")
    # A post-checkpoint timeout is distinct from an interrupted write. All receipts and files below are required.
    result = {"phase_exit_codes": [int(code) for code in exits]}
    for rank in (0, 1):
        a, b = one(first, "checkpoint_complete", rank), one(second, "checkpoint_complete", rank)
        restored = one(second, "resume_restored", rank)
        step1, step2 = one(first, "update", rank), one(second, "update", rank)
        if a["step"] != 1 or b["step"] != 2 or restored["global_step"] != 1:
            raise ValueError("invalid global steps")
        if any(event["scheduler_epoch"] != expected for event, expected in
               ((step1, 1), (a, 1), (restored, 1), (step2, 2), (b, 2))):
            raise ValueError("invalid scheduler progression")
        if a["optimizer"] != restored["optimizer"] or not restored["rng_match"]:
            raise ValueError("Adam moments or RNG state did not restore")
        if step1["optimizer"]["steps"] != [1] or step2["optimizer"]["steps"] != [2]:
            raise ValueError("optimizer counters did not progress")
        if step1["optimizer"]["moments"] == step2["optimizer"]["moments"]:
            raise ValueError("optimizer moments did not update")
        if not (step1["lr_used"] > a["lr"] > 0 and
                math.isclose(step1["lr_next"], a["lr"]) and
                math.isclose(a["lr"], restored["lr"]) and
                math.isclose(restored["lr"], step2["lr_used"]) and
                math.isclose(step2["lr_next"], b["lr"])):
            raise ValueError("learning rates do not resume the same schedule")
        p1, p2 = one(first, "batch_match", rank), one(second, "batch_match", rank)
        if (p1["position"], p2["position"]) != (0, 1) or p1["fingerprint"] == p2["fingerprint"]:
            raise ValueError("dataloader replayed the first batch")
        result[str(rank)] = {"save": a, "resume": restored, "continued": b, "updates": [step1, step2],
                             "gradient_norms": [one(first,"gradient",rank)["norm"],
                                                one(second,"gradient",rank)["norm"]]}
    names = [f"{kind}_world_size_2_rank_{rank}.pt" for rank in (0, 1)
             for kind in ("model", "optim", "extra_state")] + ["data.pt"]
    for step, receipts in ((1, first), (2, second)):
        root = checkpoint / f"global_step_{step}"
        file_receipts = {x["name"]:x for x in receipts if x["event"] == "payload_saved"}
        for name in names:
            path = root / name
            with zipfile.ZipFile(path) as archive:
                if not any(member.endswith("/data.pkl") for member in archive.namelist()):
                    raise ValueError("incomplete serialization")
            if path.stat().st_size != file_receipts[name]["bytes"]:
                raise ValueError("checkpoint size differs from native save receipt")
    if (checkpoint / "latest_checkpointed_iteration.txt").read_text().strip() != "2":
        raise ValueError("checkpoint tracker does not point to step 2")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("log", type=Path)
    a = p.parse_args()
    print(json.dumps(verify(a.checkpoint, a.log), indent=2, sort_keys=True))
