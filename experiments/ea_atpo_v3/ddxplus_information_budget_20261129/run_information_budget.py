"""Fixed-prefix BASD ASK information budgets with a frozen Base classifier."""
import argparse
import ast
from collections import Counter
import csv
import io
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import zipfile

import numpy as np


def profile(row):
    return row["INITIAL_EVIDENCE"], frozenset(ast.literal_eval(row["EVIDENCES"]))


def freeze_sample(a, cfg, prior, pilot, smoke):
    smoke.verify_hashes(a.train.parent, {a.train.name: cfg["train_sha256"]})
    old = set(pilot.read_json(a.prior_cohort)["ordered_train_indices"])
    pilot.require(len(old) == 30, "old Train indices were not available")
    population = random.Random(cfg["sample_seed"]).sample(range(cfg["train_rows"]), cfg["candidate_pool"])
    required = set(population) | old
    found = {}
    with zipfile.ZipFile(a.train) as archive:
        pilot.require(archive.namelist() == [cfg["train_member"]], "wrong Train archive member")
        with archive.open(cfg["train_member"]) as raw:
            reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8"))
            for i, row in enumerate(reader):
                if i in required:
                    found[i] = row
                if len(found) == len(required):
                    break
    pilot.require(found.keys() == required, "missing frozen Train row")
    accepted, rejected = [], Counter()
    profiles = [profile(found[i]) for i in sorted(old)]
    fingerprints = {prior.clinical_signature(found[i], pilot) for i in old}
    for index in population:
        if index in old:
            rejected["prior_index"] += 1
            continue
        row = found[index]
        digest = prior.clinical_signature(row, pilot)
        if digest in fingerprints:
            rejected["exact_clinical_signature"] += 1
            continue
        start, facts = profile(row)
        if any(start == other_start and len(facts & other) >=
               cfg["same_initial_jaccard_cutoff"] * len(facts | other) for other_start, other in profiles):
            rejected["same_initial_high_jaccard"] += 1
            continue
        accepted.append((index, row))
        fingerprints.add(digest)
        profiles.append((start, facts))
        if len(accepted) == cfg["sample_cases"]:
            break
    pilot.require(len(accepted) == 60 and not any(index in old for index, _ in accepted), "cohort admission failed")
    pilot.write_json(a.private / "cohort.json", {
        "train_indices": [index for index, _ in accepted], "seed": cfg["sample_seed"],
        "prior_indices_excluded": len(old), "rejected_counts": dict(rejected),
    })
    return accepted, dict(rejected)


def make_batches(a, cases, prior, settings, ddx, pilot, smoke, tree):
    result = []
    # Reuse the audited 30-row BASD initialization unchanged on two controlled CSV slices.
    for offset in range(0, len(cases), 30):
        chunk = cases[offset:offset + 30]
        path = a.private / f"official_rows_{offset:02}.csv"
        with path.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(chunk[0][1]))
            writer.writeheader()
            writer.writerows(row for _, row in chunk)
        env, evidence = prior.make_train_env(a, settings, path, pilot, smoke, ddx, tree)
        result.append((chunk, env, evidence))
    return result


def public_step(env, policy, vector, view, pilot):
    decision = policy.select(view)
    fallback = decision.target is None
    target = env.target(view) if fallback else decision.target
    known = view["observed_evidence"]
    pilot.require(set(view) == {"observed_evidence"} and target in env.eligible - known.keys(),
                  "illegal or repeated ASK")
    start, end = env.frame(target)
    pilot.require(end - start == 1 and vector[0, start] == env.basd.NONE_VAL, "invalid intended coordinate")
    updated, _, done = env.env.step(vector.copy(), np.array([env.actions[target]]), np.array([False]))
    pilot.require(not bool(done[0]) and np.flatnonzero(updated[0] != vector[0]).tolist() == [start],
                  "official transition changed unrelated coordinates")
    next_view = pilot.project(updated, set(known) | {target}, env.frame, env.basd)
    feedback = next_view["observed_evidence"][target]
    pilot.require(next_view == {"observed_evidence": {**known, target: feedback}}, "projection not append-only")
    return updated, next_view, {"target": target, "feedback": feedback, "fallback": fallback}


def diagnose_case(index, row, local, env, evidence, policy, model, model_cfg, settings, cfg, prior, ddx, pilot):
    vector, patho, *_ = env.reset(local, env.seed)
    first = env.initial(vector, row["INITIAL_EVIDENCE"])
    states = [first]
    trajectory = []
    for _ in range(8):
        vector, next_view, reply = public_step(env, policy, vector, states[-1], pilot)
        states.append(next_view)
        trajectory.append(reply)
    # The private archive is checked only after all eight inquiry targets are fixed.
    legal = prior.complete_evidence(row["EVIDENCES"], evidence, pilot)
    pilot.require(legal.get(row["INITIAL_EVIDENCE"]) == "Yes", "missing official initial evidence")
    for reply in trajectory:
        pilot.require((reply["target"] in legal) == (reply["feedback"] == "present"), "BASD feedback differs from archive")
    full = cfg["full_condition"]
    facts = {
        str(i): {key: "Yes" if value == "present" else "No"
                 for key, value in sorted(view["observed_evidence"].items())}
        for i, view in enumerate(states)
    }
    facts[full] = legal
    predictions = {}
    prompts = {}
    menu = None
    for condition, public in facts.items():
        prompt = prior.render(public, evidence, env.labels, ddx)
        header, sep, _ = prompt.partition("\nObserved evidence: ")
        pilot.require(bool(sep) and (menu is None or header == menu), "prompt or label menu drift")
        menu = header
        prompts[condition] = prompt
        predictions[condition] = prior.predict_prompt(
            model, model.tokenizer, model_cfg, prompt, settings, env.labels, ddx)
    # Gold has no input path to the policy or decoder. It is read here for score computation.
    gold = row["PATHOLOGY"]
    env_label = env.env.pathology_data[env.env.pathology_index_2_key[int(patho[0])]]["condition_name"]
    pilot.require(env.clean(gold) == env_label and gold in env.labels, "case locator/label mismatch")
    for value in predictions.values():
        value["correct"] = bool(ddx.paired(value["prediction"], gold, env.labels)["base_correct"])
    return {"index": index, "gold": gold, "states": states, "trajectory": trajectory,
            "predictions": predictions, "prompts": prompts, "full_evidence": legal}


def comparison(rows, before, after):
    totals = Counter({"corrections": 0, "breaks": 0, "both_correct": 0, "both_wrong": 0, "prediction_changes": 0})
    for row in rows:
        start, finish = (row["predictions"][key] for key in (before, after))
        a, b = start["correct"], finish["correct"]
        totals["corrections"] += not a and b
        totals["breaks"] += a and not b
        totals["both_correct"] += a and b
        totals["both_wrong"] += not a and not b
        totals["prediction_changes"] += start["prediction"] != finish["prediction"]
    totals["net_correct"] = totals["corrections"] - totals["breaks"]
    return dict(totals)


def tally(rows, cfg):
    full = cfg["full_condition"]
    keys = [str(i) for i in range(9)] + [full]
    primary = {str(i) for i in cfg["primary_budgets"]}
    tol = cfg["value_tolerance"]
    oracle = 1 - cfg["defer_cost"]
    output, relative, steps = [], {}, {}
    for key in keys:
        outputs = [row["predictions"][key] for row in rows]
        correct = sum(out["correct"] for out in outputs)
        delta = comparison(rows, "0", key)
        relative[key] = delta
        if key != full:
            budget = int(key)
            replies = [reply for row in rows for reply in row["trajectory"][:budget]]
            cost = budget * cfg["ask_cost"]
            classifications = Counter()
            beats_defer = ties_defer = 0
            for row, out in zip(rows, outputs, strict=True):
                q = out["correct"] - cost
                baseline = int(row["predictions"]["0"]["correct"])
                if budget:
                    values = {"ANSWER": baseline, "ASK": q, "DEFER": oracle}
                else:
                    values = {"ANSWER": baseline, "DEFER": oracle}
                winners = "+".join(name for name, val in values.items()
                                   if math.isclose(val, max(values.values()), abs_tol=tol))
                classifications[winners] += 1
                beats_defer += q > oracle + tol
                ties_defer += math.isclose(q, oracle, abs_tol=tol)
            pos = sum(reply["feedback"] == "present" for reply in replies)
            decision = {
                "executed_queries": len(replies), "positive_feedback": pos, "negative_feedback": len(replies)-pos,
                "new_revealed_features": len(replies), "new_positive_evidence": pos,
                "total_ask_cost": round(cost * len(rows), 8), "ask_cost_per_case": round(cost, 8),
                "mean_utility": round(correct / len(rows) - cost, 8), "beats_defer": beats_defer,
                "ties_defer": ties_defer, "ask_unique_best": classifications["ASK"],
                "answer_unique_best": classifications["ANSWER"], "defer_unique_best": classifications["DEFER"],
                "ask_defer_top_ties": classifications["ASK+DEFER"],
            }
            if budget:
                one = [row["trajectory"][budget - 1] for row in rows]
                steps[key] = {**comparison(rows, str(budget - 1), key),
                              "positive_feedback": sum(item["feedback"] == "present" for item in one),
                              "fallback_choices": sum(item["fallback"] for item in one)}
        else:
            decision = {}
        output.append({"budget": key, "role": "upper_bound" if key == full else ("primary" if key in primary else "step_diagnostic"),
                       "cases": len(rows), "correct": correct, "accuracy": round(correct / len(rows), 8),
                       "parse_failures": sum(out["prediction"] is None for out in outputs), **delta, **decision})
    totals = Counter()
    first_correction = Counter()
    for row in rows:
        initial = int(row["predictions"]["0"]["correct"])
        values = {"ANSWER": initial,
                  **{f"ASK_{i}": int(row["predictions"][str(i)]["correct"])-i*cfg["ask_cost"] for i in range(1, 9)},
                  "DEFER": oracle}
        top = [name for name, q in values.items() if math.isclose(q, max(values.values()), abs_tol=tol)]
        totals["+".join(top)] += 1
        if not initial:
            later = next((i for i in range(1, 9) if row["predictions"][str(i)]["correct"]), None)
            first_correction[str(later) if later is not None else "never"] += 1
    return output, {"relative_to_initial": relative, "adjacent_steps": steps,
                    "joint_optimum_all_budgets_with_oracle": dict(totals),
                    "first_correction_on_initially_wrong_cases": dict(first_correction),
                    "standard_oracle_accuracy": 1.0, "standard_oracle_utility": oracle}


def run(a, cfg, pilot, smoke, ddx, prior, tree, MembershipBalance):
    settings = pilot.read_json(a.project / "experiments/ea_atpo_v3/ddxplus_three_action_pilot_20261129/config.yaml")
    pilot.require(cfg["ask_cost"] == settings["ask_cost"] and cfg["defer_cost"] == settings["defer_cost"],
                  "changed costs")
    cases, rejected = freeze_sample(a, cfg, prior, pilot, smoke)
    batches = make_batches(a, cases, prior, settings, ddx, pilot, smoke, tree)
    public_meta = pilot.read_json(a.data / "release_evidences.json")
    conditions = pilot.read_json(a.data / "release_conditions.json")
    model = tree.BaseModel(a.model, settings, a.project, ddx, pilot, smoke)
    model_cfg = pilot.read_json(a.model / "config.json")
    rows = []
    type_counts = Counter()
    with (a.private / "case_results.jsonl").open("x", encoding="utf-8") as handle:
        for chunk, env, evidence in batches:
            policy = MembershipBalance(public_meta, conditions, env.eligible, settings["seed"])
            for local, (index, row) in enumerate(chunk):
                result = diagnose_case(index, row, local, env, evidence, policy, model, model_cfg,
                                       settings, cfg, prior, ddx, pilot)
                rows.append(result)
                for event in result["trajectory"]:
                    name = event["target"]
                    type_counts["binary_antecedent" if name in policy.antecedents else "binary_symptom"] += 1
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()
                if len(rows) % 5 == 0:
                    print(f"Prefix cases completed: {len(rows)}/60", flush=True)

    values, transitions = tally(rows, cfg)
    columns = list(values[0])
    with (a.publish / "budget_accuracy_utility.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(values)
    pilot.write_json(a.publish / "paired_transition_summary.json", transitions)
    pilot.write_json(a.publish / "state_isolation_checks.json", {
        "cases": len(rows), "prior_train_indices_excluded": 30, "sample_rejections": rejected,
        "within_cohort_and_prior_similarity_check_passed": len(rows),
        "prefixes_per_case": 9, "legal_single_coordinate_basd_steps": 8 * len(rows),
        "append_only_public_state_trajectories": len(rows),
        "gold_and_hidden_fields_allowed_in_ask_policy": False,
        "non_public_fields_in_operational_prompt": False,
        "official_feedback_against_archive_checked": 8 * len(rows),
        "full_evidence_offline_only": True,
        "model_decodes": sum(len(row["predictions"]) for row in rows),
        "model_revision": settings["model_revision"],
        "binary_question_types": dict(type_counts),
        "max_context_tokens": max(out["prompt_tokens"] for row in rows for out in row["predictions"].values()),
        "runtime": {**model.runtime, "gpu_peak_allocated_mib": model.torch.cuda.max_memory_allocated() // 2**20},
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "data", "model", "basd", "train", "prior_cohort", "config", "private", "publish"):
        p.add_argument("--" + name.replace("_", "-"), required=True, type=lambda s: Path(s).resolve())
    a = p.parse_args()
    os.umask(0o077)
    for path in (a.private, a.publish):
        if not path.is_dir() or path.is_relative_to(a.project) or path.stat().st_mode & 0o077:
            raise ValueError("outputs require controlled directories outside checkout")
    if a.publish == a.private:
        raise ValueError("separate private and publish directories required")
    cfg = json.loads(a.config.read_text())
    head = subprocess.check_output(["git", "-C", str(a.project), "rev-parse", "HEAD"], text=True).strip()
    if head != cfg["base_commit"]:
        raise ValueError("project source revision mismatch")
    exp = a.project / "experiments/ea_atpo_v3"
    sys.path[:0] = [str(exp / name) for name in (
        "base_information_diagnosis_20261129", "ddxplus_public_state_ask_20261129",
        "ddxplus_atpo_tree_integration_20261129", "ddxplus_three_action_pilot_20261129",
        "ddx_phase3_20261121", "ddxplus_basd_smoke_test_20261128")]
    import ddx
    import ddxplus_basd_smoke_test as smoke
    import run_diagnosis as prior
    import run_pilot as pilot
    import run_tree as tree
    from ask_policy import MembershipBalance
    run(a, cfg, pilot, smoke, ddx, prior, tree, MembershipBalance)
