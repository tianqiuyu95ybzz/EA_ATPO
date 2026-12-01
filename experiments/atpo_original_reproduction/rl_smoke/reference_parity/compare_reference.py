"""Independent frozen-Reference parity check. Inputs and token scores stay private."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener


def layout(ids, attention, response, loss_mask, positions):
    width = len(response)
    if not (0 < width < len(ids) and len(loss_mask) == width
            and len(attention) == len(positions) == len(ids) and ids[-width:] == response):
        raise ValueError("Unexpected input/response layout")
    if set(attention + loss_mask) - {0, 1}:
        raise ValueError("Expected binary masks")
    active = [i for i, flag in enumerate(attention) if flag]
    if not active or active != list(range(active[0], active[-1] + 1)):
        raise ValueError("Expected contiguous attended tokens")
    if [positions[i] for i in active] != list(range(len(active))):
        raise ValueError("Unsupported position IDs after removing padding")
    selected = [(len(ids) - width + j, j) for j, flag in enumerate(loss_mask) if flag]
    if not selected or any(i <= active[0] or i > active[-1] for i, _ in selected):
        raise ValueError("Missing attended response or preceding context")
    return active[0], active[-1] + 1, selected


def sglang_scores(opener, url, headers, ids, start):
    body = {
        "input_ids": ids,
        "return_logprob": True,
        "logprob_start_len": start,
        "sampling_params": {"max_new_tokens": 0, "temperature": 1.0},
    }
    request = Request(url, json.dumps(body).encode(), headers=headers)
    with opener.open(request, timeout=180) as reply:
        scores = json.load(reply)["meta_info"]["input_token_logprobs"]
    if len(scores) != len(ids) - start or [entry[1] for entry in scores] != ids[start:]:
        raise ValueError("SGLang returned misaligned prompt log-probabilities")
    return [entry[0] for entry in scores]


def read_fixture(path, torch):
    fixture = torch.load(path, map_location="cpu", weights_only=True)
    keys = ("input_ids", "attention_mask", "responses", "response_mask", "position_ids")
    tensors = [fixture[k] for k in keys]
    size = tensors[0].shape[0]
    if any(t.ndim != 2 or t.shape[0] != size for t in tensors) or not size:
        raise ValueError("Expected nonempty rank-2 token tensors")
    for index in range(size):
        row = {key: tensor[index].tolist() for key, tensor in zip(keys, tensors, strict=True)}
        start, end, selected = layout(*(row[key] for key in keys))
        yield row, start, end, selected


def difference(reference, actual):
    if len(reference) != len(actual) or not reference:
        raise ValueError("Empty or mismatched score arrays")
    if not all(isinstance(x, (float, int)) and math.isfinite(x) for x in reference + actual):
        raise ValueError("Non-finite or missing selected token log-probability")
    return [abs(a - b) for a, b in zip(reference, actual, strict=True)]


def private_write(path, value):
    # Never overwrite a run or publish per-token scores.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as output:
        json.dump(value, output, allow_nan=False)
        output.write("\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=("torch", "sglang"))
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--port", type=int)
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--torch-scores", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if config["temperature"] != 1.0 or config["forward_dtype"] != "bfloat16":
        parser.error("Probe only supports the verified BF16 / T=1 configuration")
    import torch

    rows = list(read_fixture(args.fixture, torch))
    fixture_sha = hashlib.sha256(args.fixture.read_bytes()).hexdigest()
    if args.backend == "torch":
        if not args.model:
            parser.error("--model is required for PyTorch")
        from transformers import AutoModelForCausalLM
        from verl.utils.torch_functional import logprobs_from_logits

        model = AutoModelForCausalLM.from_pretrained(
            args.model, local_files_only=True, dtype=torch.bfloat16,
            attn_implementation="sdpa", device_map={"": "cuda:0"},
        ).eval()
        def cuda_row(name, row):
            return torch.tensor([row[name]], dtype=torch.long, device="cuda")
        values = []
        with torch.inference_mode():
            for row, _, _, selected in rows:
                out = model(**{name: cuda_row(name, row) for name in (
                    "input_ids", "attention_mask", "position_ids")}, use_cache=False)
                width = len(row["responses"])
                logits = out.logits[:, -width - 1:-1, :]
                scores = logprobs_from_logits(logits, cuda_row("responses", row))
                values.append(scores[0, [j for _, j in selected]].float().cpu().tolist())
                del out, logits, scores
        private_write(args.torch_scores, {"fixture_sha256": fixture_sha, "scores": values})
        return

    if args.port is None or args.summary is None:
        parser.error("--port and --summary are required for SGLang")
    reference = json.loads(args.torch_scores.read_text())
    if reference["fixture_sha256"] != fixture_sha or len(reference["scores"]) != len(rows):
        raise ValueError("PyTorch results are for a different fixture")
    opener = build_opener(ProxyHandler({}))
    headers = {"Content-Type": "application/json"}
    if args.key_file:
        headers["Authorization"] = "Bearer " + args.key_file.read_text().strip()
    errors = []
    for (row, start, end, selected), expected in zip(rows, reference["scores"], strict=True):
        ids = row["input_ids"][start:end]
        first = selected[0][0]
        scores = sglang_scores(opener, f"http://127.0.0.1:{args.port}/generate",
                               headers, ids, first - start)
        errors.extend(difference(expected, [scores[i - first] for i, _ in selected]))
    errors.sort()
    metrics = {
        "mean_absolute": sum(errors) / len(errors),
        "p99_absolute": errors[math.ceil(0.99 * len(errors)) - 1],
        "max_absolute": errors[-1],
    }
    passed = all(metrics[key] <= limit for key, limit in config["thresholds_nats"].items())
    result = dict(rows=len(rows), tokens=len(errors), errors_nats=metrics,
                  tolerance_nats=config["thresholds_nats"], passed=passed)
    private_write(args.summary, result)
    print(json.dumps(result))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
