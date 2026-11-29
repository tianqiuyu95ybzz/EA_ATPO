"""Official BASD pairing with separate preparation, Base inference and evaluation."""
import argparse
import ast
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter
from types import SimpleNamespace


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.write("\n")


def project(state, allowed, frame, basd):
    observed = {}
    for name in sorted(allowed):
        start, end = frame(name)
        value = state[0, start]
        require(end - start == 1 and value in (basd.PRES_VAL, basd.ABS_VAL), "invalid binary observation")
        observed[name] = "present" if value == basd.PRES_VAL else "absent"
    return {"observed_evidence": observed}


def sample_cases(archive, ontology, cfg, ddx):
    buckets = defaultdict(dict)
    skipped_types = Counter()
    for case_index, (_, row) in enumerate(ddx.validation_rows(archive)):
        initial = row["INITIAL_EVIDENCE"]
        kind = ontology.get(initial, {}).get("data_type", "missing")
        if kind != "B":
            skipped_types[kind] += 1
            continue
        gold = row["PATHOLOGY"]
        rank = digest([cfg["seed"], "case", case_index])
        prior = buckets[gold].get(initial)
        if prior is None or rank < prior[0]:
            buckets[gold][initial] = (rank, case_index, row)
    conditions = sorted(buckets, key=lambda gold: (digest([cfg["seed"], "stratum", gold]), gold))
    require(len(conditions) >= cfg["cases"], "too few eligible diagnosis strata")
    used = set()
    selected = []
    for gold in conditions[:cfg["cases"]]:
        initial = min(buckets[gold], key=lambda name: (name in used, buckets[gold][name][0], name))
        used.add(initial)
        _, case_index, row = buckets[gold][initial]
        selected.append((case_index, row))
    return selected, dict(skipped_types), len(buckets)


def prepare(a, cfg, ddx, smoke):
    import numpy as np
    smoke.verify_hashes(a.data, smoke.DATA_HASHES)
    smoke.verify_hashes(a.upstream, smoke.SOURCE_HASHES)
    sys.path.insert(0, str(a.upstream))
    import env as basd
    helper = sys.modules["sim_utils"]
    require(Path(basd.__file__).resolve() == a.upstream / "env.py", "wrong BASD env module")
    require(Path(helper.__file__).resolve() == a.upstream / "sim_utils.py", "wrong BASD helper")
    data = a.data
    archive = data / "release_validate_patients.zip"
    ontology, labels = ddx.load_meta(data / "release_evidences.json", data / "release_conditions.json")
    selected, skipped_types, strata = sample_cases(archive, ontology, cfg, ddx)
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    env = basd.environment(SimpleNamespace(
        no_initial_evidence=False, interaction_length=30, include_turns_in_state=False,
        no_differential=False, evi_meta_path=str(data / "release_evidences.json"),
        patho_meta_path=str(data / "release_conditions.json"), train=False,
    ), str(archive), train=False)

    actions = env.symptom_name_2_index
    child = set(env.all_linked_reverse_symptom_indices)
    parent = set(env.all_linked_symptom_indices)
    excluded_actions = Counter()
    eligible = {}
    for name, index in actions.items():
        kind = ontology[name]["data_type"]
        if kind != "B":
            excluded_actions[kind] += 1
        elif index in child or index in parent:
            excluded_actions["linked_binary"] += 1
        else:
            eligible[name] = index

    def frame(name):
        return env.symptom_to_obs_mapping[actions[name]]

    def reset(case_index, seed):
        random.seed(seed)
        np.random.seed(seed)
        env.reset()
        result = env.initialize_state(indices=[case_index])
        require(len(result) == 5 and env.batch_index == [case_index], "incorrect case Reset")
        return result

    evidence_public = {name: {"question_en": info["question_en"]} for name, info in ontology.items()}
    model_cases, evaluation, checks = [], [], []
    target_counts = Counter()
    feedback_counts = Counter()
    initials = set()
    for ordinal, (case_index, row) in enumerate(selected, 1):
        initial = row["INITIAL_EVIDENCE"]
        case_id = f"pilot-{ordinal:02}"
        first = reset(case_index, seed)
        second = reset(case_index, seed + 1)
        before = project(first[0], {initial}, frame, basd)
        same = project(second[0], {initial}, frame, basd)
        require(before == same and np.array_equal(first[0], second[0]), "paired Reset mismatch")
        state, pathology, differential, probabilities, severity = second
        lo, hi = frame(initial)
        observed = np.flatnonzero(state[0, env.context_size:] != basd.NONE_VAL) + env.context_size
        require(observed.tolist() == list(range(lo, hi)), "unintended initial evidence")
        require(before["observed_evidence"][initial] == "present", "initial evidence is not positive")

        # The question policy accepts the public state and public action catalog only.
        known = before["observed_evidence"]
        candidates = eligible.keys() - known.keys()
        require(bool(candidates), "no eligible unknown binary action")
        target = min(candidates, key=lambda name: (digest([seed, "ask", before, name]), name))
        index = eligible[target]
        start, end = frame(target)
        require(end - start == 1 and state[0, start] == basd.NONE_VAL, "ASK is not a fresh binary action")
        updated, _, done = env.step(state.copy(), np.array([index]), np.array([False]))
        require(np.flatnonzero(updated[0] != state[0]).tolist() == [start] and not bool(done[0]),
                "official ASK changed more than one coordinate or terminated")
        after = project(updated, {initial, target}, frame, basd)
        feedback = after["observed_evidence"][target]
        require(after == {"observed_evidence": {**known, target: feedback}}, "ASK public projection is not append-only")

        # Evaluation-only cross-checks occur after question selection.
        raw = ast.literal_eval(row["EVIDENCES"])
        raw_codes = {value.partition("_@_")[0] for value in raw}
        cached = env.cached_patients[case_index]
        require(cached["age"] == int(row["AGE"]) and cached["sex"] == row["SEX"] and
                cached["initial_symptom"] == actions[initial] and initial in raw_codes, "row locator mismatch")
        raw_present = set()
        for item in raw:
            name, sep, value = item.partition("_@_")
            if not sep or str(ontology[name]["default_value"]) != value:
                raw_present.add(actions[name])
        require(raw_present == set(cached["pres_evi"]), "raw and official hidden evidence disagree")
        require((feedback == "present") == (target in raw_codes), "BASD feedback differs from archive")
        require(set(after["observed_evidence"]) & (raw_codes - {initial, target}) == set(), "hidden evidence in projection")
        gold = row["PATHOLOGY"]
        encoded_gold = env.pathology_data[env.pathology_index_2_key[int(pathology[0])]]["condition_name"]
        require(gold in labels and helper.clean(gold) == encoded_gold and np.array_equal(first[1], pathology),
                "same-case Standard Oracle mismatch")
        for view, allowed in [(before, {initial}), (after, {initial, target})]:
            decoded = json.loads(json.dumps(view))
            require(set(decoded) == {"observed_evidence"} and set(decoded["observed_evidence"]) == allowed,
                    "serialized public allowlist mismatch")
        model_cases.append({"case_id": case_id, "answer": before, "ask": after})
        evaluation.append({
            "case_id": case_id, "validate_row_index": case_index, "gold_pathology": gold,
            "ask_target": target, "ask_feedback": feedback,
            "public_initial_state_hash": digest(before), "ask_updated_state_hash": digest(after),
            "evaluation_metadata": {
                "official_pathology_index": int(pathology[0]), "severity": int(severity[0]),
                "differential_indices": differential[0].tolist(), "differential_probabilities": probabilities[0].tolist(),
                "hidden_recorded_evidence": sorted(raw_codes - {initial}),
                "raw_recorded_evidence": raw,
            },
            "official_before": state[0].tolist(), "official_after": updated[0].tolist(),
        })
        checks.append(case_id)
        initials.add(initial)
        target_counts[target] += 1
        feedback_counts[feedback] += 1

    write_json(a.private / "model_inputs.json", {"cases": model_cases, "ontology": evidence_public, "labels": labels})
    write_json(a.private / "evaluation_only.json", evaluation)
    write_json(a.publish / "state_isolation_checks.json", {
        "cases_selected": len(selected), "cases_passed": len(checks), "same_reset_passed": len(checks),
        "full_vector_single_coordinate_passed": len(checks), "append_only_public_projection_passed": len(checks),
        "feedback_matches_archive_passed": len(checks), "independent_gold_mapping_passed": len(checks),
        "case_evidence_allowlist_passed": len(checks), "reset_seeds": [seed, seed + 1],
        "distinct_gold_strata": len(selected), "distinct_initial_evidence": len(initials),
        "distinct_ask_targets": len(target_counts), "feedback_counts": dict(feedback_counts),
        "eligible_standalone_binary_actions": len(eligible), "excluded_actions_by_type": dict(excluded_actions),
        "archive_rows_with_non_binary_or_missing_initial": skipped_types, "available_gold_strata": strata,
        "ask_target_inputs": ["initial_public_state", "public_standalone_binary_action_catalog", "fixed_seed"],
        "public_observation_root_keys": ["observed_evidence"], "official_basd_revision": smoke.REVISION,
    })
    print(f"BASD preflight: {len(checks)}/{len(selected)} passed", flush=True)


def infer(a, cfg, ddx, smoke):
    import torch
    import accelerate
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    lock = a.project / "experiments/ea_atpo_v3/atpo_checkpoint_audit_20261121/MODEL_SHA256SUMS"
    weights = {}
    for line in lock.read_text(encoding="utf-8").splitlines():
        token, location = line.split(maxsplit=1)
        if "/Qwen3-8B/" in location:
            weights[Path(location).name] = token
    require(len(weights) == 10, "unexpected pinned model file count")
    smoke.verify_hashes(a.model, weights)
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (12, 0)
            and torch.cuda.is_bf16_supported(), "GPU compatibility gate")
    free, total = torch.cuda.mem_get_info()
    require(free >= 28 * 2**30, "insufficient GPU memory for safe sharing")
    torch.cuda.set_per_process_memory_fraction(24 * 2**30 / total)
    torch.manual_seed(cfg["seed"])

    bundle = read_json(a.private / "model_inputs.json")
    require(set(bundle) == {"cases", "ontology", "labels"}, "unexpected model-input fields")
    labels, ontology = bundle["labels"], bundle["ontology"]
    require(len(labels) == len(set(labels)) and all(set(meta) == {"question_en"} for meta in ontology.values()),
            "unexpected public ontology fields")
    menus = set()
    cases = bundle["cases"]
    require(len(cases) == cfg["cases"], "incomplete public cohort")
    for case in cases:
        require(set(case) == {"case_id", "answer", "ask"}, "unexpected model case fields")
        for branch in ("answer", "ask"):
            view = case[branch]
            require(set(view) == {"observed_evidence"}, "evaluation field in Base inputs")
            observed = view["observed_evidence"]
            require(len(observed) == (1 if branch == "answer" else 2)
                    and set(observed) <= ontology.keys()
                    and set(observed.values()) <= {"present", "absent"}, "invalid observation payload")
            prompt = ddx.format_initial(
                {"observed": {key: "Yes" if status == "present" else "No" for key, status in observed.items()}},
                ontology, labels,
            )
            prefix, sep, evidence = prompt.partition("\nObserved evidence: ")
            require(sep and bool(evidence), "unexpected fixed prompt format")
            menus.add(prefix)
            case[branch] = {"prompt": prompt, "state_hash": digest(view)}
    require(len(menus) == 1, "ANSWER/ASK template or public class menu varied")

    start = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16,
        device_map={"": 0}, attn_implementation="eager",
    ).eval()
    torch.cuda.synchronize()
    load_s = perf_counter() - start
    require(next(model.parameters()).dtype == torch.bfloat16, "model not BF16")
    with (a.private / "base_outputs.jsonl").open("x", encoding="utf-8") as output:
        for pos, case in enumerate(cases):
            result = {"case_id": case["case_id"]}
            order = ("answer", "ask") if pos % 2 == 0 else ("ask", "answer")
            for branch in order:
                item = case[branch]
                encoded = tokenizer.apply_chat_template(
                    [{"role": "user", "content": item["prompt"]}], tokenize=True,
                    add_generation_prompt=True, enable_thinking=cfg["enable_thinking"],
                    return_tensors="pt", return_dict=True,
                ).to("cuda")
                torch.cuda.synchronize()
                start = perf_counter()
                with torch.inference_mode():
                    generated = model.generate(**encoded, max_new_tokens=cfg["max_new_tokens"],
                                               do_sample=cfg["do_sample"])
                torch.cuda.synchronize()
                seconds = perf_counter() - start
                suffix = generated[0, encoded.input_ids.shape[1]:]
                raw = tokenizer.decode(suffix, skip_special_tokens=True)
                prediction, status = ddx.parse(raw, labels)
                result[branch] = {**item, "prediction": prediction, "parse_status": status,
                                  "raw_output": raw, "seconds": seconds, "tokens": suffix.numel()}
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()
            print(f"Base pairs complete: {pos + 1}/{len(cases)}", flush=True)
    write_json(a.publish / "inference_runtime.json", {
        "python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
        "transformers": transformers.__version__, "accelerate": accelerate.__version__,
        "gpu": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
        "free_before_mib": free // 2**20, "peak_allocated_mib": torch.cuda.max_memory_allocated() // 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() // 2**20, "load_seconds": load_s,
        "model_files_verified": len(weights), "fixed_prompt_template_and_label_menu": True,
        "same_generation_settings": True, "embedding_calls": 0, "base_pairs_completed": len(cases),
    })


def score(a, cfg, ddx, smoke):
    public = read_json(a.private / "model_inputs.json")
    evaluation = read_json(a.private / "evaluation_only.json")
    outputs = [json.loads(line) for line in (a.private / "base_outputs.jsonl").read_text(encoding="utf-8").splitlines()]
    checks = read_json(a.publish / "state_isolation_checks.json")
    runtime = read_json(a.publish / "inference_runtime.json")
    require(len(public["cases"]) == len(evaluation) == len(outputs) == checks["cases_passed"] == cfg["cases"],
            "incomplete result cohort")
    labels, ontology = public["labels"], public["ontology"]
    transitions = Counter()
    rows = []
    invalid = Counter()
    seconds = defaultdict(list)
    for eval_row, observable, output in zip(evaluation, public["cases"], outputs, strict=True):
        require(eval_row["case_id"] == output["case_id"] == observable["case_id"], "mismatched paired case ID")
        gold = smoke.standard_oracle(SimpleNamespace(pathology=eval_row["gold_pathology"]))
        answer, ask = output["answer"], output["ask"]
        for branch, result, state_hash in [
            ("answer", answer, eval_row["public_initial_state_hash"]),
            ("ask", ask, eval_row["ask_updated_state_hash"]),
        ]:
            view = observable[branch]
            expected = ddx.format_initial(
                {"observed": {k: "Yes" if v == "present" else "No" for k, v in view["observed_evidence"].items()}},
                ontology, labels,
            )
            require(result["prompt"] == expected and result["state_hash"] == digest(view) == state_hash,
                    "Base prompt did not match the branch allowlist and shared label menu")
            require(result["prediction"] is None or result["prediction"] in labels, "unexpected normalized prediction")
            seconds[branch].append(result["seconds"])
            invalid[branch] += result["parse_status"] == "invalid"
        ac = ddx.paired(answer["prediction"], gold, labels)["base_correct"]
        qc = ddx.paired(ask["prediction"], gold, labels)["base_correct"]
        defer_correct = gold == eval_row["gold_pathology"]
        transitions[(ac, qc)] += 1
        rows.append({
            **{key: eval_row[key] for key in ("case_id", "validate_row_index", "public_initial_state_hash",
                "ask_target", "ask_feedback", "ask_updated_state_hash", "gold_pathology")},
            "answer_prediction": answer["prediction"], "ask_prediction": ask["prediction"],
            "defer_prediction": gold, "answer_correct": ac, "ask_correct": qc, "defer_correct": defer_correct,
            "ask_cost": cfg["ask_cost"], "defer_cost": cfg["defer_cost"],
            "utility_answer": int(ac), "utility_ask": round(int(qc) - cfg["ask_cost"], 6),
            "utility_defer": round(int(defer_correct) - cfg["defer_cost"], 6),
            "answer_inference_seconds": answer["seconds"], "ask_inference_seconds": ask["seconds"],
        })
    with (a.private / "paired_analysis.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    n = len(rows)
    actions = {}
    for branch, cost in [("answer", 0), ("ask", cfg["ask_cost"]), ("defer", cfg["defer_cost"])]:
        correct = sum(row[f"{branch}_correct"] for row in rows)
        actions[branch] = {"correct": correct, "accuracy": correct / n, "cost": cost,
                           "average_utility": round(correct / n - cost, 8)}
        if branch != "defer":
            actions[branch].update(invalid_outputs=invalid[branch],
                                   mean_inference_seconds=sum(seconds[branch]) / n)
    counts = {"wrong_to_correct": transitions[False, True], "correct_to_wrong": transitions[True, False],
              "both_correct": transitions[True, True], "both_wrong": transitions[False, False]}
    write_json(a.publish / "metrics_summary.json", {
        "total_cases": n, "actions": actions, "transitions": counts,
        "accuracy_delta_ask_minus_answer": (counts["wrong_to_correct"] - counts["correct_to_wrong"]) / n,
        "model_revision": cfg["model_revision"], "inference_runtime": runtime,
    })
    with (a.publish / "paired_analysis.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["transition", "cases", "fraction"])
        writer.writerows((name, count, count / n) for name, count in counts.items())
    published_checks = {**checks, "prompt_reconstructed_from_public_evidence_pairs": n,
                        "inference_input_shared_prefix_and_parameters": True,
                        "embedding_calls": 0, "case_specific_gold_field_in_model_input": False}
    write_json(a.publish / "verified_state_isolation_checks.json", published_checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["prepare", "infer", "score"])
    for option in ("project", "data", "upstream", "model", "private", "publish", "config"):
        p.add_argument("--" + option, required=True, type=lambda path: Path(path).resolve())
    args = p.parse_args()
    os.umask(0o077)
    for folder in (args.private, args.publish):
        require(folder.is_dir() and not folder.is_relative_to(args.project) and folder.stat().st_mode & 0o077 == 0,
                "run outputs need separate controlled directories outside the repository")
    require(args.private != args.publish, "private and aggregate outputs must be separate")
    cfg = read_json(args.config)  # JSON syntax is a YAML 1.2 subset.
    exp = args.project / "experiments/ea_atpo_v3"
    sys.path[:0] = [str(exp / "ddx_phase3_20261121"), str(exp / "ddxplus_basd_smoke_test_20261128")]
    import ddx
    import ddxplus_basd_smoke_test as smoke
    {"prepare": prepare, "infer": infer, "score": score}[args.phase](args, cfg, ddx, smoke)
