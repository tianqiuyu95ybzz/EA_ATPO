"""Run two native one-ASK ATPO trees per frozen Validate case."""
import argparse
import asyncio
from collections import Counter, defaultdict
import csv
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter

from ask_policy import MembershipBalance


class CandidateEnvironment:
    """Reuse BASD transitions while dispatching just the question selection hook."""
    def __init__(self, base, policy):
        self.base, self.policy = base, policy

    def __getattr__(self, name):
        return getattr(self.base, name)

    def target(self, public):
        decision = self.policy.select(public)
        return decision.target if decision.target is not None else self.base.target(public)


class PublicDecodeCache:
    """Share one deterministic Base decode for identical views of the same case."""
    def __init__(self, base, digest):
        self.base, self.digest = base, digest
        self.config = base.config
        self.entries = {}
        self.hits = 0

    def predict(self, view, ontology, labels):
        key = self.digest(view)
        if key in self.entries:
            self.hits += 1
            return self.entries[key]
        result = self.base.predict(view, ontology, labels)
        self.entries[key] = result
        return result


def engineering_parity(rows, prior_path, tolerance, pilot):
    with prior_path.open(newline="", encoding="utf-8") as handle:
        refs = list(csv.DictReader(handle))
    pilot.require(len(rows) == len(refs) == 30, "incomplete fixed strategy regression")
    for row, ref in zip(rows, refs, strict=True):
        fixed = row["fixed"]
        pilot.require(row["case_id"] == ref["case_id"] and str(row["row_index"]) == ref["validate_row_index"],
                      "regression cohort changed")
        pilot.require(fixed["ask"] == {"target": ref["ask_target"], "feedback": ref["ask_feedback"]}
                      and pilot.digest(fixed["state_initial"]) == ref["public_initial_state_hash"]
                      and pilot.digest(fixed["state_after_ask"]) == ref["ask_updated_state_hash"],
                      "original fixed ASK public state changed")
        for action in ("answer", "ask", "defer"):
            value = fixed["q"][action.upper()]
            pilot.require(math.isclose(value, float(ref[f"utility_{action}"]), abs_tol=tolerance),
                          "original fixed ASK Q regression")
        for name, edge in [("answer", "ANSWER"), ("ask", "AFTER_ASK")]:
            pilot.require((fixed["private_outputs"][edge]["prediction"] or "") == ref[f"{name}_prediction"],
                          "original fixed Base prediction changed")


def paired_transitions(left, right):
    return {
        "wrong_to_correct": sum(not a and b for a, b in zip(left, right, strict=True)),
        "correct_to_wrong": sum(a and not b for a, b in zip(left, right, strict=True)),
        "both_correct": sum(a and b for a, b in zip(left, right, strict=True)),
        "both_wrong": sum(not a and not b for a, b in zip(left, right, strict=True)),
    }


def winner(branch, tolerance):
    q = branch["q"]
    return "+".join(name for name, value in q.items() if math.isclose(value, max(q.values()), abs_tol=tolerance))


def evaluate(rows, tolerance):
    n = len(rows)
    answers = [row["fixed"]["quality"]["ANSWER"] for row in rows]
    fixed = [row["fixed"]["quality"]["ASK"] for row in rows]
    new = [row["new"]["quality"]["ASK"] for row in rows]
    metrics = {
        "cases": n, "answer_correct": sum(answers), "answer_accuracy": sum(answers) / n,
        "defer_correct": sum(row["fixed"]["quality"]["DEFER"] for row in rows),
        "mean_q_answer": sum(row["fixed"]["q"]["ANSWER"] for row in rows) / n,
        "mean_q_defer": sum(row["fixed"]["q"]["DEFER"] for row in rows) / n,
        "new_vs_fixed": paired_transitions(fixed, new),
        "new_minus_fixed_accuracy": (sum(new) - sum(fixed)) / n,
        "same_target_count": sum(row["fixed"]["ask"]["target"] == row["new"]["ask"]["target"] for row in rows),
        "distinct_targets": {},
    }
    metrics["same_target_fraction"] = metrics["same_target_count"] / n
    metrics["defer_accuracy"] = metrics["defer_correct"] / n
    metrics["invalid_answer_outputs"] = sum(row["fixed"]["private_outputs"]["ANSWER"]["status"] == "invalid" for row in rows)
    winners = {}
    for strategy, correct in [("fixed", fixed), ("new", new)]:
        wins = {row["case_id"] for row in rows if winner(row[strategy], tolerance) == "ASK"}
        winners[strategy] = wins
        metrics[strategy] = {
            "correct": sum(correct), "accuracy": sum(correct) / n,
            "transitions_vs_answer": paired_transitions(answers, correct),
            "net_accuracy_delta_vs_answer": (sum(correct) - sum(answers)) / n,
            "mean_q_ask": sum(row[strategy]["q"]["ASK"] for row in rows) / n,
            "mean_q_delta_vs_answer": sum(row[strategy]["q"]["ASK"] - row[strategy]["q"]["ANSWER"] for row in rows) / n,
            "mean_q_delta_vs_defer": sum(row[strategy]["q"]["ASK"] - row[strategy]["q"]["DEFER"] for row in rows) / n,
            "ask_q_above_answer": sum(row[strategy]["q"]["ASK"] > row[strategy]["q"]["ANSWER"] + tolerance for row in rows),
            "ask_q_above_defer": sum(row[strategy]["q"]["ASK"] > row[strategy]["q"]["DEFER"] + tolerance for row in rows),
            "offline_best": dict(Counter(winner(row[strategy], tolerance) for row in rows)),
            "ask_unique_best": len(wins),
            "feedback": dict(Counter(row[strategy]["ask"]["feedback"] for row in rows)),
            "target_type": dict(Counter(row["features"][strategy + "_target_type"] for row in rows)),
            "invalid_ask_outputs": sum(row[strategy]["private_outputs"]["AFTER_ASK"]["status"] == "invalid" for row in rows),
        }
        metrics["distinct_targets"][strategy] = len({row[strategy]["ask"]["target"] for row in rows})
    metrics["newly_ask_best"] = len(winners["new"] - winners["fixed"])
    metrics["lost_ask_best"] = len(winners["fixed"] - winners["new"])
    metrics["mean_q_new_ask_minus_fixed_ask"] = metrics["new"]["mean_q_ask"] - metrics["fixed"]["mean_q_ask"]
    new_winners = [row for row in rows if row["case_id"] in winners["new"]]
    metrics["new_ask_best_concentration"] = {
        "distinct_initial_evidences": len({next(iter(row["fixed"]["state_initial"]["observed_evidence"])) for row in new_winners}),
        "distinct_targets": len({row["new"]["ask"]["target"] for row in new_winners}),
        "feedback": dict(Counter(row["new"]["ask"]["feedback"] for row in new_winners)),
    }
    cells = defaultdict(lambda: {"cases": 0, "new_ask_unique_best": 0, "fixed_ask_unique_best": 0})
    for row in rows:
        public_features = row["features"]
        for name in ("candidate_bucket", "new_target_type", "uses_fixed_fallback"):
            entry = cells[f"{name}={public_features[name]}"]
            entry["cases"] += 1
            entry["new_ask_unique_best"] += row["case_id"] in winners["new"]
            entry["fixed_ask_unique_best"] += row["case_id"] in winners["fixed"]
    metrics["public_feature_strata"] = dict(cells)
    return metrics


async def paired_case(item, row, env, new_env, base, tree, runner, node_cls, tree_cfg, candidate_buckets, costs, ddx, pilot, smoke, ordinal):
    idx = int(item["validate_row_index"])
    model = PublicDecodeCache(base, pilot.digest)
    completed = {}
    order = ("fixed", "new") if ordinal % 2 == 0 else ("new", "fixed")
    environments = {"fixed": env, "new": new_env}
    for mode in order:
        adapter = tree.CaseAdapter(environments[mode], model, row, idx, ddx, pilot, smoke)
        completed[mode] = await tree.run_case(adapter, runner, node_cls, tree_cfg, costs, pilot)

    fixed, new = completed["fixed"], completed["new"]
    observations = fixed["state_initial"]
    pilot.require(observations == new["state_initial"]
                  and fixed["private_outputs"]["ANSWER"] == new["private_outputs"]["ANSWER"]
                  and fixed["quality"]["ANSWER"] == new["quality"]["ANSWER"]
                  and fixed["q"]["DEFER"] == new["q"]["DEFER"], "branches did not share the exact Base or Oracle")
    decision = new_env.policy.select(json.loads(json.dumps(observations)))
    expected_target = decision.target if decision.target is not None else env.target(observations)
    pilot.require(fixed["ask"]["target"] == env.target(observations)
                  and new["ask"]["target"] == expected_target, "deterministic public selection failed")
    for mode, outcome in completed.items():
        allowed = observations["observed_evidence"]
        asked = outcome["ask"]
        pilot.require(asked["target"] in new_env.policy.eligible - allowed.keys()
                      and outcome["state_after_ask"] == {"observed_evidence": {**allowed, asked["target"]: asked["feedback"]}},
                      "ASK projection included unexpected patient evidence")
    same = fixed["ask"]["target"] == new["ask"]["target"]
    pilot.require(model.hits == (2 if same else 1) and len(model.entries) + model.hits == 4,
                  "cache was not restricted to this pair's public states")
    if same:
        pilot.require(fixed["ask"] == new["ask"] and fixed["q"] == new["q"],
                      "identical questions produced unequal results")

    n = decision.candidate_count
    bucket = next((f"{low}-{high}" for low, high in candidate_buckets if low <= n <= high), "0")
    features = {"candidate_count": n, "candidate_bucket": bucket, "membership_score": decision.score,
                "uses_fixed_fallback": decision.target is None}
    for name, result in completed.items():
        target = result["ask"]["target"]
        features[name + "_target_type"] = "binary_antecedent" if target in new_env.policy.antecedents else "binary_symptom"
    return {**completed, "case_id": item["case_id"], "row_index": idx, "gold_pathology": row["PATHOLOGY"],
            "features": features, "fresh_decodes": len(model.entries), "public_view_cache_hits": model.hits}


def public_policy_regression(policy, sample_public, pilot):
    rejected = []
    for key in ("PATHOLOGY", "hidden_evidence", "differential", "feedback"):
        try:
            policy.select({**sample_public, key: "sentinel"})
        except ValueError:
            rejected.append(key)
    pilot.require(len(rejected) == 4, "policy accepted a private field")
    result = policy.select(sample_public)
    pilot.require(result == policy.select(json.loads(json.dumps(sample_public, sort_keys=True))),
                  "selection depends on the observation representation")
    return rejected


async def run(args, cfg, pilot, smoke, ddx, tree):
    head = subprocess.check_output(["git", "-C", str(args.project), "rev-parse", "HEAD"], text=True).strip()
    pilot.require(head == cfg["base_commit"], "source revision mismatch")
    exp = args.project / "experiments/ea_atpo_v3"
    pilot_cfg = pilot.read_json(exp / "ddxplus_three_action_pilot_20261129/config.yaml")
    tree_cfg = pilot.read_json(exp / "ddxplus_atpo_tree_integration_20261129/config.yaml")
    costs = {name: cfg[f"{name.lower()}_cost"] for name in ("ANSWER", "ASK", "DEFER")}
    pilot.require(cfg["policy"] == "membership_balance_v1" and costs == {
        "ANSWER": 0.0, "ASK": pilot_cfg["ask_cost"], "DEFER": pilot_cfg["defer_cost"],
    } and cfg["gamma"] == tree_cfg["gamma"] and cfg["value_tolerance"] == tree_cfg["value_tolerance"],
        "fixed decision protocol changed")
    regression = pilot.read_json(args.cohort)
    pilot.require(len(regression) == cfg["regression_n"] == 30 and
                  all(set(item) == {"case_id", "validate_row_index"} for item in regression), "invalid frozen cohort")
    excluded = {int(item["validate_row_index"]) for item in regression} | set(range(cfg["exclude_historical_first_rows"]))
    env = tree.Environment(args.data, args.basd, pilot_cfg, pilot, smoke, ddx)
    sample = random.Random(cfg["evaluation_seed"]).sample(
        [i for i in range(env.env.sample_size) if i not in excluded], cfg["evaluation_n"])
    evaluation = [{"case_id": f"evaluation-{i:03}", "validate_row_index": index}
                  for i, index in enumerate(sample, 1)]
    pilot.require(len(sample) == len(set(sample)) == 100 and not excluded.intersection(sample),
                  "evaluation cohort overlap or count error")
    pilot.write_json(args.private / "cohorts.json", {"regression": regression, "evaluation": evaluation})

    evidence = pilot.read_json(args.data / "release_evidences.json")
    conditions = pilot.read_json(args.data / "release_conditions.json")
    policy = MembershipBalance(evidence, conditions, env.eligible, pilot_cfg["seed"])
    new_env = CandidateEnvironment(env, policy)
    pinned, node_cls = tree.original_runner(args.atpo, tree.dispatch_feedback, pilot, smoke)
    runner = tree.make_runner(pinned, pilot)
    needed = {int(item["validate_row_index"]) for item in regression + evaluation}
    source_rows = {i: row for i, (_, row) in enumerate(ddx.validation_rows(env.archive)) if i in needed}
    pilot.require(source_rows.keys() == needed, "expected Validate row is unavailable")
    base = tree.BaseModel(args.model, pilot_cfg, args.project, ddx, pilot, smoke)
    metrics = {}
    isolation = {"excluded_known_prior_rows": len(excluded), "historical_first_rows_excluded": cfg["exclude_historical_first_rows"],
                 "eligible_actions": len(policy.eligible), "metadata_conditions": len(policy.associations),
                 "metadata_membership_edges": sum(len(v) for v in policy.associations.values()),
                 "evaluation_cohort_frozen_before_scores": True, "evaluation_overlap_with_known_prior_rows": 0,
                 "policy_inputs": ["public_observation", "fixed_public_metadata", "pinned_seed"],
                 "candidate_selection_uses_base_prediction": False, "policy_candidate_space_from_basd_schema": True,
                 "scores_or_feedback_used_for_sampling": False, "gold_used_for_sampling_or_selection": False,
                 "validate_fit_or_multiple_strategy_attempts": False, "embedding_calls": 0}
    started = perf_counter()
    for name, cohort in [("regression", regression), ("evaluation", evaluation)]:
        rows = []
        with (args.private / f"{name}_trees.jsonl").open("x", encoding="utf-8") as handle:
            for ordinal, item in enumerate(cohort):
                item_row = source_rows[int(item["validate_row_index"])]
                result = await paired_case(item, item_row, env, new_env, base, tree, runner, node_cls, tree_cfg,
                                           cfg["candidate_buckets"], costs, ddx, pilot, smoke, ordinal)
                rows.append(result)
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()
                if len(rows) % 5 == 0:
                    print(f"{name}: {len(rows)}/{len(cohort)} paired cases", flush=True)
        if name == "regression":
            engineering_parity(rows, args.prior, cfg["value_tolerance"], pilot)
            isolation["policy_private_fields_rejected"] = public_policy_regression(
                policy, rows[0]["fixed"]["state_initial"], pilot)
            isolation["prior_fixed_q_matches"] = 90
            print("Engineering regression gate passed; starting frozen independent evaluation.", flush=True)
        else:
            metrics[name] = evaluate(rows, cfg["value_tolerance"])
        isolation[name] = {"paired_cases_passed": len(rows), "native_trees_passed": 2 * len(rows),
                           "matching_initial_state_and_base_output": len(rows),
                           "independent_basd_queries": 2 * len(rows),
                           "fresh_base_decodes": sum(row["fresh_decodes"] for row in rows),
                           "case_local_public_view_cache_hits": sum(row["public_view_cache_hits"] for row in rows)}
    metrics["costs"] = costs
    metrics["runtime"] = {**base.runtime, "gpu_allocation_peak_mib": base.torch.cuda.max_memory_allocated() // 2**20,
                          "analysis_seconds_excluding_load_and_preflight": perf_counter() - started}
    pilot.write_json(args.publish / "paired_metrics.json", metrics)
    pilot.write_json(args.publish / "state_isolation_checks.json", isolation)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "data", "basd", "atpo", "model", "private", "publish", "prior", "cohort", "config"):
        p.add_argument("--" + name, required=True, type=lambda path: Path(path).resolve())
    args = p.parse_args()
    os.umask(0o077)
    for path in (args.private, args.publish):
        if not path.is_dir() or path.is_relative_to(args.project) or path.stat().st_mode & 0o077:
            raise ValueError("outputs require separate controlled directories outside the checkout")
    if args.private == args.publish:
        raise ValueError("private and publish outputs must differ")
    exp = args.project / "experiments/ea_atpo_v3"
    sys.path[:0] = [str(exp / folder) for folder in ("ddxplus_atpo_tree_integration_20261129",
        "ddxplus_three_action_pilot_20261129", "ddx_phase3_20261121", "ddxplus_basd_smoke_test_20261128")]
    import ddx
    import ddxplus_basd_smoke_test as smoke
    import run_pilot as pilot
    import run_tree as tree
    asyncio.run(run(args, pilot.read_json(args.config), pilot, smoke, ddx, tree))
