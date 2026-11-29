"""Read-only Validate audit and controlled Train information-use comparison."""
import argparse
import ast
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
from types import SimpleNamespace
import zipfile


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()


def render(evidence, ontology, labels, ddx):
    return ddx.format_initial({"observed": evidence}, ontology, labels)


def verify_context(tokenizer, model_config, prompt, settings):
    messages = [{"role": "user", "content": prompt}]
    kwargs = {"add_generation_prompt": True, "enable_thinking": settings["enable_thinking"]}
    tokens = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True, **kwargs)["input_ids"]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, **kwargs)
    if prompt not in rendered:
        raise ValueError("chat template omitted the user prompt")
    limit = model_config["max_position_embeddings"]
    if len(tokens) + settings["max_new_tokens"] > limit:
        raise ValueError("context budget exceeded")
    return len(tokens)


def unmatched_kind(raw, labels, ddx):
    # These read-only probes never replace a prediction or consult the case label.
    unwrapped = re.sub(r"^(?:final answer|answer|diagnosis)\s*:\s*", "", raw.strip(), flags=re.I)
    unwrapped = unwrapped.strip(" \"'\x60*").rstrip(".").strip(" \"'\x60*").strip()
    match, _ = ddx.parse(unwrapped, labels)
    if match:
        return "wrapper_or_punctuation", match
    initials = defaultdict(list)
    for label in labels:
        words = re.findall(r"[A-Za-z]+", label)
        if len(words) >= 2:
            initials["".join(w[0] for w in words).casefold()].append(label)
    if re.fullmatch(r"[A-Za-z]{2,10}", unwrapped):
        possibles = initials.get(unwrapped.casefold(), [])
        if possibles:
            return "abbreviation_candidate_unscored", None
    hits = [label for label in labels if re.search(r"(?<!\w)" + re.escape(label) + r"(?!\w)", raw, re.I)]
    if len(hits) == 1:
        return "one_menu_label_embedded_unscored", hits[0]
    if hits:
        return "multiple_menu_labels_embedded", None
    if not unwrapped:
        return "empty_or_whitespace", None
    return "no_exact_label_sentence_or_off_menu", None


def audit(args, cfg, settings, ddx, pilot, smoke):
    from transformers import AutoTokenizer

    smoke.verify_hashes(args.data, smoke.DATA_HASHES)
    evidence, labels = ddx.load_meta(args.data / "release_evidences.json", args.data / "release_conditions.json")
    model_config = pilot.read_json(args.model / "config.json")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    saved = read_jsonl(args.saved)
    pilot.require(len(saved) == 100 and len({r["row_index"] for r in saved}) == 100, "wrong stored Validate cohort")
    indices = {r["row_index"] for r in saved}
    archive = args.data / "release_validate_patients.zip"
    originals = {i: r for i, (_, r) in enumerate(ddx.validation_rows(archive)) if i in indices}

    totals = {name: Counter() for name in ("initial", "fixed_ask", "public_ask")}
    categories = {name: Counter() for name in totals}
    token_counts = {name: [] for name in totals}
    impact, failures = set(), set()
    for case in saved:
        source = originals[case["row_index"]]
        gold = source["PATHOLOGY"]
        pilot.require(gold == case["gold_pathology"] and gold in labels, "recorded official Gold mismatch")
        direct = case["fixed"]["state_initial"]
        direct_output = case["fixed"]["private_outputs"]["ANSWER"]
        if direct != case["new"]["state_initial"] or direct_output != case["new"]["private_outputs"]["ANSWER"]:
            failures.add(case["case_id"])
        expected_initial = {"observed_evidence": {source["INITIAL_EVIDENCE"]: "present"}}
        for key, branch, view, output in (
            ("initial", case["fixed"], direct, direct_output),
            ("fixed_ask", case["fixed"], case["fixed"]["state_after_ask"], case["fixed"]["private_outputs"]["AFTER_ASK"]),
            ("public_ask", case["new"], case["new"]["state_after_ask"], case["new"]["private_outputs"]["AFTER_ASK"]),
        ):
            totals[key]["rows"] += 1
            stats = totals[key]
            previous = stats.copy()
            parsed, status = ddx.parse(output["raw"], labels)
            stats["parser_or_score_mismatch"] += parsed != output["prediction"] or status != output["status"]
            quality = branch["quality"]["ANSWER" if key == "initial" else "ASK"]
            stats["parser_or_score_mismatch"] += (parsed == gold) != bool(quality)
            stats["exact_correct"] += parsed == gold
            stats["strict_parse_failures"] += parsed is None
            if parsed is None:
                category, probe_prediction = unmatched_kind(output["raw"], labels, ddx)
                categories[key][category] += 1
                if probe_prediction == gold:
                    stats[category + "_potentially_correct"] += 1
                    impact.add(case["case_id"])
            if key == "initial":
                expected = expected_initial
            else:
                ask = branch["ask"]
                raw_codes = {entry.partition("_@_")[0] for entry in ast.literal_eval(source["EVIDENCES"])}
                feedback = "present" if ask["target"] in raw_codes else "absent"
                stats["feedback_" + feedback] += 1
                if ask["feedback"] != feedback or ask["target"] in expected_initial["observed_evidence"]:
                    stats["feedback_mismatch"] += 1
                expected = {"observed_evidence": {**expected_initial["observed_evidence"], ask["target"]: feedback}}
            if view != expected:
                stats["state_mismatch"] += 1
            facts = {k: "Yes" if status == "present" else "No"
                     for k, status in sorted(expected["observed_evidence"].items())}
            prompt = render(facts, evidence, labels, ddx)
            stats["prompt_hash_mismatch"] += fingerprint(prompt) != output["prompt_sha256"]
            try:
                token_counts[key].append(verify_context(tokenizer, model_config, prompt, settings))
            except ValueError:
                stats["context_or_render_failure"] += 1
            if any(stats[k] != previous[k] for k in ("parser_or_score_mismatch", "feedback_mismatch", "state_mismatch",
                                      "prompt_hash_mismatch", "context_or_render_failure")):
                failures.add(case["case_id"])
    labels_casefold_unique = len({label.casefold() for label in labels}) == len(labels)
    pilot.require(labels_casefold_unique, "ambiguous official label menu")
    result = {
        "cases": len(saved), "conditions": {key: dict(value) for key, value in totals.items()},
        "invalid_output_categories": {key: dict(value) for key, value in categories.items()},
        "max_prompt_tokens": {key: max(value, default=0) for key, value in token_counts.items()},
        "context_limit": model_config["max_position_embeddings"],
        "unique_official_labels": len(labels),
        "verified_pipeline_error_cases": len(failures),
        "generic_wrapper_probe_affected_cases": len(impact),
        "decodes": 0,
    }
    pilot.write_json(args.publish / "validate_audit.json", result)
    print(json.dumps(result, sort_keys=True), flush=True)
    pilot.require(not failures, "existing inference pipeline audit failed")

def clinical_signature(row, pilot):
    return pilot.digest([row["AGE"], row["SEX"], row["INITIAL_EVIDENCE"],
                         sorted(ast.literal_eval(row["EVIDENCES"]))])


def sample_train(args, cfg, ddx, pilot, smoke):
    smoke.verify_hashes(args.train.parent, {args.train.name: cfg["train_sha256"]})
    pilot.require(args.train.stat().st_size == cfg["train_bytes"], "wrong Train archive size")
    indices = random.Random(cfg["seed"]).sample(range(cfg["train_rows"]), cfg["train_cases"])
    selected = {}
    wanted = set(indices)
    with zipfile.ZipFile(args.train) as archive:
        pilot.require(archive.namelist() == [cfg["train_zip_member"]], "unexpected Train ZIP member")
        with archive.open(cfg["train_zip_member"]) as raw:
            reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8"))
            for index, row in enumerate(reader):
                if index in wanted:
                    selected[index] = row
                if len(selected) == len(wanted):
                    break
    pilot.require(len(selected) == len(indices) == 30, "frozen Train rows missing")
    prior = {r["row_index"] for r in read_jsonl(args.saved)}
    prior |= {int(r["validate_row_index"]) for r in pilot.read_json(args.earlier_cohort)}
    prior |= set(range(50))
    references = {clinical_signature(row, pilot) for i, (_, row) in enumerate(
        ddx.validation_rows(args.data / "release_validate_patients.zip")) if i in prior}
    signatures = [clinical_signature(selected[i], pilot) for i in indices]
    pilot.require(len(set(signatures)) == len(indices) and not set(signatures) & references,
                  "historical or within-cohort clinical fingerprint overlap")
    # Official BASD accepts CSV and uses local positions. Preserve the original rows verbatim.
    subset = args.private / "sampled_train_rows.csv"
    with subset.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selected[indices[0]]))
        writer.writeheader()
        writer.writerows(selected[i] for i in indices)
    pilot.write_json(args.private / "cohort.json", {"ordered_train_indices": indices, "seed": cfg["seed"]})
    return subset, [(i, selected[i]) for i in indices], len(prior)


def make_train_env(args, settings, data_path, pilot, smoke, ddx, tree):
    smoke.verify_hashes(args.data, smoke.DATA_HASHES)
    smoke.verify_hashes(args.basd, smoke.SOURCE_HASHES)
    sys.path.insert(0, str(args.basd))
    import env as basd
    helper = sys.modules["sim_utils"]
    pilot.require(Path(basd.__file__).resolve() == args.basd / "env.py"
                  and Path(helper.__file__).resolve() == args.basd / "sim_utils.py", "wrong BASD code")
    # Bind the existing adapter to the official CSV sample, reusing its state transitions.
    adapter = tree.Environment.__new__(tree.Environment)
    adapter.basd, adapter.pilot, adapter.seed = basd, pilot, settings["seed"]
    adapter.clean = helper.clean
    evidence, adapter.labels = ddx.load_meta(
        args.data / "release_evidences.json", args.data / "release_conditions.json")
    adapter.env = basd.environment(SimpleNamespace(
        no_initial_evidence=False, interaction_length=30, include_turns_in_state=False,
        no_differential=False, evi_meta_path=str(args.data / "release_evidences.json"),
        patho_meta_path=str(args.data / "release_conditions.json"), train=False,
    ), str(data_path), train=False)
    adapter.actions = adapter.env.symptom_name_2_index
    children = set(adapter.env.all_linked_reverse_symptom_indices)
    parents = set(adapter.env.all_linked_symptom_indices)
    adapter.eligible = {name for name, idx in adapter.actions.items()
                        if evidence[name]["data_type"] == "B" and idx not in children | parents}
    pilot.require(adapter.env.sample_size == 30 and len(adapter.eligible) == 205, "sample changed BASD schema or row count")
    return adapter, evidence


def complete_evidence(encoded, evidence, pilot):
    entries = defaultdict(list)
    raw = ast.literal_eval(encoded)
    pilot.require(isinstance(raw, list) and len(raw) == len(set(raw)), "invalid Train evidence list")
    for item in raw:
        key, sep, value = item.partition("_@_")
        info = evidence[key]
        if info["data_type"] == "B":
            pilot.require(not sep, "value suffix on a binary evidence")
            entries[key].append("Yes")
        else:
            pilot.require(info["data_type"] in ("C", "M") and sep
                          and value in {str(v) for v in info["possible-values"]},
                          "non-binary evidence value missing from official schema")
            entries[key].append(value)
    facts = {}
    for key, values in sorted(entries.items()):
        is_multi = evidence[key]["data_type"] == "M"
        pilot.require(is_multi or len(values) == 1, "multiple values in a single-valued evidence")
        facts[key] = tuple(sorted(values)) if is_multi else values[0]
    return facts


def predict_prompt(model, tokenizer, model_config, prompt, settings, labels, ddx):
    length = verify_context(tokenizer, model_config, prompt, settings)
    encoded = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True,
        enable_thinking=settings["enable_thinking"], return_dict=True, return_tensors="pt",
    ).to("cuda")
    torch = model.torch
    with torch.inference_mode():
        result = model.model.generate(**encoded, max_new_tokens=settings["max_new_tokens"],
                                      do_sample=settings["do_sample"])
    raw = tokenizer.decode(result[0, encoded.input_ids.shape[1]:], skip_special_tokens=True)
    prediction, status = ddx.parse(raw, labels)
    return {"prediction": prediction, "parse_status": status, "prompt_sha256": fingerprint(prompt),
            "prompt_tokens": length, "raw": raw}


def paired_stats(records, conditions):
    summary = {}
    n = len(records)
    for name in conditions:
        counts = Counter({"correct": 0, "changes": 0, "corrections": 0, "breaks": 0,
                          "both_correct": 0, "both_wrong": 0, "parse_failures": 0})
        for record in records:
            baseline = record["predictions"]["initial"]
            output = record["predictions"][name]
            a, b = baseline["correct"], output["correct"]
            counts["correct"] += b
            counts["changes"] += baseline["prediction"] != output["prediction"]
            counts["corrections"] += not a and b
            counts["breaks"] += a and not b
            counts["both_correct"] += a and b
            counts["both_wrong"] += not a and not b
            counts["parse_failures"] += output["prediction"] is None
        n_discordant = counts["corrections"] + counts["breaks"]
        smaller = min(counts["corrections"], counts["breaks"])
        p = min(1.0, 2 * sum(math.comb(n_discordant, k) for k in range(smaller + 1)) / 2**n_discordant)
        summary[name] = {**dict(counts), "accuracy": counts["correct"] / n,
                         "accuracy_delta_from_initial": (counts["corrections"] - counts["breaks"]) / n,
                         "exact_mcnemar_two_sided_p": p}
    return summary


def write_paired_csv(records, directory, full):
    keys = ("initial", "one_ask", full)
    columns = ["train_row_index", "gold_pathology"]
    for name in keys:
        columns += [f"{name}_prediction", f"{name}_correct", f"{name}_relative_to_initial"]
    with (directory / "paired_changes.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for entry in records:
            baseline = entry["predictions"]["initial"]["correct"]
            row = {key: entry[key] for key in ("train_row_index", "gold_pathology")}
            for name in keys:
                out = entry["predictions"][name]
                row[f"{name}_prediction"] = out["prediction"]
                row[f"{name}_correct"] = out["correct"]
                row[f"{name}_relative_to_initial"] = {
                    (False, False): "both_wrong", (False, True): "corrected",
                    (True, False): "broken", (True, True): "both_correct",
                }[baseline, out["correct"]]
            writer.writerow(row)


def train(args, cfg, settings, ddx, pilot, smoke):
    import numpy as np
    from ask_policy import MembershipBalance
    import run_tree as tree

    audit_summary = pilot.read_json(args.publish / "validate_audit.json")
    pilot.require(audit_summary["verified_pipeline_error_cases"] == 0, "Validate audit did not pass")
    path, cases, compared = sample_train(args, cfg, ddx, pilot, smoke)
    env, evidence = make_train_env(args, settings, path, pilot, smoke, ddx, tree)
    public_meta = pilot.read_json(args.data / "release_evidences.json")
    conditions = pilot.read_json(args.data / "release_conditions.json")
    policy = MembershipBalance(public_meta, conditions, env.eligible, settings["seed"])
    model = tree.BaseModel(args.model, settings, args.project, ddx, pilot, smoke)
    model_config = pilot.read_json(args.model / "config.json")

    full = cfg["full_condition"]
    names = ("initial", "one_ask", full)
    records = []
    per_condition_tokens = defaultdict(list)
    evidence_counts = Counter()
    full_counts = []
    feedback_count = Counter()
    with (args.private / "train_diagnoses.jsonl").open("x", encoding="utf-8") as handle:
        for local, (train_index, row) in enumerate(cases):
            # The pre-existing policy receives only this public observation and its static metadata.
            vector, patho, *_ = env.reset(local, env.seed)
            initial = env.initial(vector, row["INITIAL_EVIDENCE"])
            decision = policy.select(initial)
            target = decision.target if decision.target is not None else env.target(initial)
            same_vector, same_pathology, *_ = env.reset(local, env.seed + 1)
            pilot.require(np.array_equal(vector, same_vector) and np.array_equal(patho, same_pathology),
                          "ASK reset did not preserve initial state")
            ask = env.ask(same_vector, initial, target)
            feedback = ask["observed_evidence"][target]
            feedback_count[feedback] += 1
            legal = complete_evidence(row["EVIDENCES"], evidence, pilot)
            pilot.require(legal.get(row["INITIAL_EVIDENCE"]) == "Yes"
                          and ((target in legal) == (feedback == "present")), "archive and BASD feedback differ")
            full_counts.append(len(legal))
            evidence_counts.update(evidence[key]["data_type"] for key in legal)
            inputs = {
                "initial": {k: "Yes" if v == "present" else "No"
                            for k, v in sorted(initial["observed_evidence"].items())},
                "one_ask": {k: "Yes" if v == "present" else "No"
                            for k, v in sorted(ask["observed_evidence"].items())},
                full: legal,
            }
            prompts = {key: render(facts, evidence, env.labels, ddx) for key, facts in inputs.items()}
            pilot.require(len({prompt.partition("\nObserved evidence: ")[0] for prompt in prompts.values()}) == 1,
                          "three diagnosis menus/templates differ")
            order = names[local % 3:] + names[:local % 3]
            predictions = {}
            for name in order:
                predictions[name] = predict_prompt(model, model.tokenizer, model_config, prompts[name],
                                                   settings, env.labels, ddx)
                per_condition_tokens[name].append(predictions[name]["prompt_tokens"])

            # Score only after all three decodes. No evaluator field is an input to the renderer.
            gold = row["PATHOLOGY"]
            encoded_gold = env.env.pathology_data[env.env.pathology_index_2_key[int(patho[0])]]["condition_name"]
            pilot.require(gold in env.labels and env.clean(gold) == encoded_gold, "wrong official Train label mapping")
            for output in predictions.values():
                output["correct"] = bool(ddx.paired(output["prediction"], gold, env.labels)["base_correct"])
            record = {"train_row_index": train_index, "gold_pathology": gold, "inputs": inputs,
                      "prompts": prompts, "predictions": predictions,
                      "ask": {"target": target, "feedback": feedback}}
            records.append(record)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            if len(records) % 5 == 0:
                print(f"Train paired cases: {len(records)}/30", flush=True)
    write_paired_csv(records, args.private, full)
    result = {
        "cases": len(records), "previous_validate_rows_clinical_fingerprint_checked": compared,
        "sample_matches_in_known_prior_rows": 0, "pairs": paired_stats(records, names),
        "full_condition": full, "full_recorded_evidence_type_counts": dict(evidence_counts),
        "full_recorded_evidence_counts": {"min": min(full_counts), "max": max(full_counts),
                                          "mean": sum(full_counts) / len(full_counts)},
        "ask_feedback": dict(feedback_count),
        "max_prompt_tokens": {key: max(lengths) for key, lengths in per_condition_tokens.items()},
        "runtime": {**model.runtime, "cuda_peak_memory_mib": model.torch.cuda.max_memory_allocated() // 2**20,
                    "python": sys.version.split()[0]},
        "official_train_sha256": cfg["train_sha256"], "model_revision": settings["model_revision"],
        "paired_alpha": cfg["paired_alpha"], "full_is_excluded_from_router_q_and_ask": True,
    }
    pilot.write_json(args.publish / "train_comparison.json", result)
    print(json.dumps(result, sort_keys=True), flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["audit", "train"])
    for name in ("project", "data", "model", "publish", "config", "saved", "basd", "train", "private", "earlier_cohort"):
        p.add_argument("--" + name, required=name in {"project", "data", "model", "publish", "config"},
                       type=lambda path: Path(path).resolve())
    args = p.parse_args()
    os.umask(0o077)
    for path in (args.publish, args.private):
        if path is not None and (not path.is_dir() or path.is_relative_to(args.project) or path.stat().st_mode & 0o077):
            raise ValueError("output directories must be controlled and outside the checkout")
    if args.private is not None and args.private == args.publish:
        raise ValueError("aggregate and private output directories must differ")
    cfg = json.loads(args.config.read_text())
    head = subprocess.check_output(["git", "-C", str(args.project), "rev-parse", "HEAD"], text=True).strip()
    if head != cfg["base_commit"]:
        raise ValueError("wrong project commit")
    exp = args.project / "experiments/ea_atpo_v3"
    sys.path[:0] = [str(exp / folder) for folder in (
        "ddxplus_public_state_ask_20261129", "ddxplus_atpo_tree_integration_20261129",
        "ddxplus_three_action_pilot_20261129", "ddx_phase3_20261121", "ddxplus_basd_smoke_test_20261128")]
    import ddx
    import ddxplus_basd_smoke_test as smoke
    import run_pilot as pilot
    settings = pilot.read_json(exp / "ddxplus_three_action_pilot_20261129/config.yaml")
    if args.phase == "audit":
        if args.saved is None:
            p.error("audit needs --saved")
        audit(args, cfg, settings, ddx, pilot, smoke)
    else:
        if any(path is None for path in (args.saved, args.private, args.basd, args.train, args.earlier_cohort)):
            p.error("train needs --saved, --private, --basd, --train and --earlier-cohort")
        train(args, cfg, settings, ddx, pilot, smoke)
