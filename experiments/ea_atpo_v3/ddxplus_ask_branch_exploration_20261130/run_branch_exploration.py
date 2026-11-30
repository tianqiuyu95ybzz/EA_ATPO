"""Native single-ASK sibling branches with frozen public ranking and offline scoring."""
import argparse
import ast
import asyncio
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
from types import SimpleNamespace
import zipfile

from langchain_core.messages import AIMessage, HumanMessage
import numpy as np


def sample_train(a, cfg, budget_cfg, pilot, smoke, ddx, prior, budget):
    smoke.verify_hashes(a.train.parent, {a.train.name: budget_cfg["train_sha256"]})
    old30 = set(pilot.read_json(a.prior_diagnosis)["ordered_train_indices"])
    old60 = set(pilot.read_json(a.prior_budget)["train_indices"])
    pilot.require(len(old30) == 30 and len(old60) == 60 and not old30 & old60, "invalid earlier Train cohorts")
    previous = old30 | old60
    candidates = random.Random(cfg["sample_seed"]).sample(range(budget_cfg["train_rows"]), cfg["candidate_pool"])
    needed = previous | set(candidates)
    found = {}
    with zipfile.ZipFile(a.train) as archive:
        pilot.require(archive.namelist() == [budget_cfg["train_member"]], "unexpected Train ZIP member")
        with archive.open(budget_cfg["train_member"]) as raw:
            for i, row in enumerate(csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8"))):
                if i in needed:
                    found[i] = row
                if len(found) == len(needed):
                    break
    pilot.require(found.keys() == needed, "requested Train rows missing")
    validate = pilot.read_json(a.prior_validate)
    known_validate = {int(item["validate_row_index"]) for group in validate.values() for item in group} | set(range(50))
    pilot.require(len(known_validate) == 180, "unexpected historical Validate cohort size")
    archive = a.data / "release_validate_patients.zip"
    used_rows = [found[i] for i in sorted(previous)] + [
        row for i, (_, row) in enumerate(ddx.validation_rows(archive)) if i in known_validate]
    pilot.require(len(used_rows) == 270, "historical record verification incomplete")
    signatures = {prior.clinical_signature(row, pilot) for row in used_rows}
    clinical = [budget.profile(row) for row in used_rows]

    selected, rejected = [], Counter()
    for idx in candidates:
        if idx in previous:
            rejected["prior_train_index"] += 1
            continue
        row = found[idx]
        fingerprint = prior.clinical_signature(row, pilot)
        start, evidence = budget.profile(row)
        if fingerprint in signatures:
            rejected["exact_clinical_signature"] += 1
            continue
        if any(start == old_start and len(evidence & old_evidence) >=
               cfg["same_initial_jaccard_cutoff"] * len(evidence | old_evidence)
               for old_start, old_evidence in clinical):
            rejected["same_initial_high_jaccard"] += 1
            continue
        selected.append((idx, row))
        signatures.add(fingerprint)
        clinical.append((start, evidence))
        if len(selected) == cfg["train_cases"]:
            break
    pilot.require(len(selected) == 30, "could not obtain independent 30-case cohort")
    pilot.write_json(a.private / "cohort.json", {
        "train_indices": [i for i, _ in selected], "prior_train_indices_excluded": 90,
        "historical_validate_records_compared": 180, "seed": cfg["sample_seed"],
        "rejected_counts": dict(rejected),
    })
    return selected, dict(rejected)


def rank_candidates(policy, public, env, cap, pilot):
    decision = policy.select(public)
    known = public["observed_evidence"]
    unseen = policy.eligible - known.keys()
    positives = {name for name, status in known.items() if status == "present"}
    candidates = [links for links in policy.associations.values() if positives <= links]
    n = len(candidates)
    memberships = {name: sum(name in links for links in candidates) for name in unseen}
    scores = {name: k * (n - k) for name, k in memberships.items()}
    fallback = decision.target is None
    if fallback:
        order = sorted(unseen, key=lambda name: (pilot.digest([env.seed, "ask", public, name]), name))
    else:
        order = sorted(unseen, key=lambda name: (-scores[name], policy._tie(public, name), name))
    result = [{"rank": j, "target": name, "score": scores[name], "candidate_count": n}
              for j, name in enumerate(order[:cap], 1)]
    original_top = env.target(public) if fallback and unseen else decision.target
    pilot.require(bool(result) and result[0]["target"] == original_top and len(result) == min(cap, len(unseen)),
                  "Top-1 changed or no legal candidate was available")
    return result, fallback


def case_class(tree):
    class BranchCase(tree.CaseAdapter):
        def set_plan(self, plan):
            self.plan = plan
            self.feedback_by_rank = {}
            self.states_by_rank = {}

        async def agenerate(self, messages, n, sampling_params):
            self.calls["generation_expansions"] += 1
            self.pilot.require(len(messages) == 1 and sampling_params == self.model.config,
                               "unexpected generation request")
            trajectory = messages[0]
            if len(trajectory) == 1:
                self.pilot.require(n == len(self.plan) + 2, "incorrect root width")
                public = self.decode(trajectory[0], 1)
                candidates = [self.terminal_message("ANSWER", public)]
                candidates.extend(AIMessage(
                    content=f'Question: {entry["target"]}', additional_kwargs={"action": "ASK", **entry})
                    for entry in self.plan)
                candidates.append(AIMessage(content="Final Answer:", additional_kwargs={"action": "DEFER"}))
            else:
                self.pilot.require(n == 1 and len(trajectory) == 3, "ASK continuation exceeded one diagnosis")
                rank = trajectory[-2].additional_kwargs["rank"]
                public = json.loads(trajectory[-1].content)
                self.pilot.require(trajectory[-1].type == "human" and
                                   public == self.states_by_rank[rank]
                                   and set(public) == {"observed_evidence"}
                                   and len(public["observed_evidence"]) == 2,
                                   "post-ASK projection invalid")
                message = self.terminal_message(f"ASK_{rank}", public)
                message.additional_kwargs["rank"] = rank
                candidates = [message]
            return SimpleNamespace(generations=[[SimpleNamespace(message=msg) for msg in candidates]])

        async def feedback(self, state):
            root, action = state["messages"]
            initial = self.decode(root, 1)
            metadata = action.additional_kwargs
            rank = metadata["rank"]
            target = metadata["target"]
            self.pilot.require(metadata["action"] == "ASK" and self.plan[rank - 1]["target"] == target
                               and rank not in self.states_by_rank, "mutation of frozen plan or duplicate query")
            # There is no await between reset and step. The native gather cannot interleave shared BASD branches.
            vector, pathology, *_ = self.env.reset(self.index, self.env.seed + 1)
            self.pilot.require(np.array_equal(self.first[0], vector) and np.array_equal(self.first[1], pathology)
                               and self.env.initial(vector, self.row["INITIAL_EVIDENCE"]) == initial,
                               "sibling Reset did not return the same initial state")
            after = self.env.ask(vector, initial, target)
            feedback = after["observed_evidence"][target]
            self.pilot.require(after == {"observed_evidence": {**initial["observed_evidence"], target: feedback}},
                               "sibling feedback contains unrelated evidence")
            self.states_by_rank[rank] = after
            self.feedback_by_rank[rank] = feedback
            self.calls["asks"] += 1
            return {"messages": [HumanMessage(content=json.dumps(after, sort_keys=True),
                                               additional_kwargs={"verifier_response": "BASD"})]}

        def terminal_quality(self, node, action):
            if action == "DEFER" or node.level == 1:
                return super().terminal_quality(node, action)
            rank = node.assistant_message.additional_kwargs["rank"]
            prediction = self.records[f"ASK_{rank}"]["prediction"]
            return int(self.ddx.paired(prediction, self.row["PATHOLOGY"], self.env.labels)["base_correct"])

    return BranchCase


async def execute_tree(case, runner_class, node_class, cfg, tree, pilot):
    k = len(case.plan)
    gamma, tol = cfg["gamma"], cfg["value_tolerance"]
    costs = {name: cfg[f"{name.lower()}_cost"] for name in ("ANSWER", "ASK", "DEFER")}
    runner = runner_class(case.public_messages, {
        "M_trajectories": k + 2, "N_candidates": k + 2, "gamma": gamma,
        "pruning_enabled": False, "call_critic_enabled": False,
    }, case, {"configurable": {"max_assistant_turns": 2, "sampling_params": case.model.config,
                                "feedback": case.feedback, "costs": costs}}, {}, {})
    completed = await runner.run()
    root = runner.root
    direct, *asks, defer = root.children
    pilot.require(isinstance(root, node_class) and len(asks) == k and len(completed) == k + 2
                  and root.explore_num == k + 2 and not runner.active_leaves
                  and case.calls == {"generation_expansions": k+1, "base_diagnoses": k+1, "asks": k},
                  "native ATPO branch lifecycle mismatch")
    pilot.require(direct.is_terminal and defer.is_terminal and direct in completed and defer in completed,
                  "terminal root action missing")
    gold = case.row["PATHOLOGY"]
    raw = {x.partition("_@_")[0] for x in ast.literal_eval(case.row["EVIDENCES"])}
    results = []
    for expected, node in zip(case.plan, asks, strict=True):
        rank = expected["rank"]
        feedback = case.feedback_by_rank[rank]
        pilot.require(not node.is_terminal and len(node.children) == 1 and
                      node.assistant_message.additional_kwargs["rank"] == rank,
                      "native ASK sibling did not preserve the intermediate state")
        terminal = node.children[0]
        quality = runner.ledger[terminal]["quality"]
        q = tree.edge_value(node, gamma)
        pilot.require(terminal in completed and terminal.is_terminal and terminal.mdp_state_value == 0
                      and terminal.parent is node and node.parent is root
                      and runner.ledger[node]["quality"] is None and node.action_reward == -costs["ASK"]
                      and math.isclose(q, quality - costs["ASK"], abs_tol=tol)
                      and (expected["target"] in raw) == (feedback == "present"),
                      "ASK backup or official feedback mismatch")
        results.append({**expected, "quality": quality, "q": q, "feedback": feedback,
                        "state": case.states_by_rank[rank]})
    answer_q = tree.edge_value(direct, gamma)
    defer_q = tree.edge_value(defer, gamma)
    pilot.require(answer_q == runner.ledger[direct]["quality"] and runner.ledger[defer]["quality"] == 1
                  and math.isclose(defer_q, 1-costs["DEFER"], abs_tol=tol)
                  and math.isclose(root.mdp_state_value,
                                   (answer_q + defer_q + sum(r["q"] for r in results)) / (k+2), abs_tol=tol),
                  "root action or backup mean mismatch")
    return {"answer_q": answer_q, "defer_q": defer_q, "ask": results, "gold": gold,
            "initial": case.public, "raw_model_outputs": case.records, "tree": tree.serialize(runner, root)}


def summarize(rows, cfg):
    n = len(rows)
    top = [row["ask"][0] for row in rows]
    best = [max(row["ask"], key=lambda out: (out["q"], -out["rank"])) for row in rows]

    def action(outputs):
        wins = Counter()
        for row, out in zip(rows, outputs, strict=True):
            base = row["answer_q"] == 1
            ask = bool(out["quality"])
            wins["correct"] += ask
            wins["corrections"] += not base and ask
            wins["breaks"] += base and not ask
            wins["beats_defer"] += out["q"] > row["defer_q"] + cfg["value_tolerance"]
        return {**{k: wins[k] for k in ("correct","corrections","breaks","beats_defer")},
                "accuracy": wins["correct"]/n,
                "mean_utility": sum(out["q"] for out in outputs)/n,
                "mean_utility_delta_vs_answer": sum(out["q"]-row["answer_q"] for row,out in zip(rows,outputs))/n,
                "mean_utility_delta_vs_defer": sum(out["q"]-row["defer_q"] for row,out in zip(rows,outputs))/n}

    correct_ranks = Counter()
    correcting_ranks = Counter()
    earliest_correcting_rank = Counter()
    rank_feedback = {}
    whole = Counter()
    unique = tied = mixed = distinct_predictions = 0
    for row in rows:
        family = row["ask"]
        correct = [r for r in family if r["quality"]]
        outcomes = {out["feedback"] for out in family}
        mixed += len(outcomes) > 1
        distinct_predictions += len({row["raw_model_outputs"][f'ASK_{r["rank"]}']["prediction"] for r in family}) > 1
        for out in family:
            rank = out["rank"]
            rank_feedback.setdefault(str(rank), Counter())[out["feedback"]] += 1
            whole[out["feedback"]] += 1
        for out in correct:
            correct_ranks[str(out["rank"])] += 1
            if row["answer_q"] == 0:
                correcting_ranks[str(out["rank"])] += 1
        if row["answer_q"] == 0 and correct:
            earliest_correcting_rank[str(correct[0]["rank"])] += 1
            unique += len(correct) == 1
            tied += len(correct) > 1
    return {
        "cases": n,
        "answer_correct": sum(int(r["answer_q"]) for r in rows),
        "answer_accuracy": sum(r["answer_q"] for r in rows)/n,
        "answer_mean_utility": sum(r["answer_q"] for r in rows)/n,
        "defer_accuracy": 1.0,
        "defer_mean_utility": 1-cfg["defer_cost"],
        "deployable_public_rank_1": action(top),
        cfg["hindsight_condition"]: action(best),
        "candidate_count_distribution": dict(Counter(len(r["ask"]) for r in rows)),
        "correct_branch_count_by_rank": dict(correct_ranks),
        "correcting_branch_count_by_rank": dict(correcting_ranks),
        "earliest_correcting_rank": dict(earliest_correcting_rank),
        "cases_with_any_correcting_candidate": unique+tied,
        "fraction_with_any_correcting_candidate": (unique+tied)/n,
        "cases_with_unique_best_ask_branch": unique,
        "cases_with_multiple_tied_best_ask_branches": tied,
        "cases_with_ask_action_class_strictly_best": unique+tied,
        "cases_with_both_feedback_polarities": mixed,
        "cases_with_multiple_prediction_outcomes_across_candidates": distinct_predictions,
        "feedback_counts": dict(whole), "feedback_counts_by_rank": rank_feedback,
        "rank_1_fallback_cases": sum(row["fallback"] for row in rows),
    }


async def execute(a, cfg, pilot, smoke, ddx, prior, budget, tree, MembershipBalance):
    exp = a.project / "experiments/ea_atpo_v3"
    budget_cfg = pilot.read_json(exp / "ddxplus_information_budget_20261129/config.yaml")
    settings = pilot.read_json(exp / "ddxplus_three_action_pilot_20261129/config.yaml")
    pilot.require(cfg["max_ask_candidates"] == 6 and cfg["gamma"] == 1
                  and cfg["ask_cost"] == settings["ask_cost"] and cfg["defer_cost"] == settings["defer_cost"],
                  "branch scope/cost change")
    smoke.verify_hashes(a.data, smoke.DATA_HASHES)
    selected, rejects = sample_train(a, cfg, budget_cfg, pilot, smoke, ddx, prior, budget)
    _, env, evidence = budget.make_batches(a, selected, prior, settings, ddx, pilot, smoke, tree)[0]
    env.ontology = {name: {"question_en": info["question_en"]} for name, info in evidence.items()}
    policy = MembershipBalance(pilot.read_json(a.data / "release_evidences.json"),
                               pilot.read_json(a.data / "release_conditions.json"), env.eligible, settings["seed"])
    native, node_class = tree.original_runner(a.atpo, tree.dispatch_feedback, pilot, smoke)
    runner = tree.make_runner(native, pilot)
    adapter = case_class(tree)
    model = tree.BaseModel(a.model, settings, a.project, ddx, pilot, smoke)
    results = []
    with (a.private / "cases.jsonl").open("x", encoding="utf-8") as handle:
        for i, (index, row) in enumerate(selected):
            case = adapter(env, model, row, i, ddx, pilot, smoke)
            plan, fallback = rank_candidates(policy, case.public, env, cfg["max_ask_candidates"], pilot)
            case.set_plan(plan)
            result = await execute_tree(case, runner, node_class, cfg, tree, pilot)
            result.update(train_index=index, fallback=fallback, public_ranked_plan=plan)
            results.append(result)
            handle.write(json.dumps(result, ensure_ascii=False)+"\n")
            handle.flush()
            if len(results) % 5 == 0:
                print(f"Native sibling trees complete: {len(results)}/30", flush=True)
    pilot.write_json(a.publish / "candidate_branch_summary.json", summarize(results, cfg))
    queries = sum(len(row["ask"]) for row in results)
    pilot.write_json(a.publish / "value_backup_checks.json", {
        "cases": len(results), "prior_train_rows_excluded": 90, "historical_validate_rows_compared": 180,
        "sample_rejections": rejects, "candidate_plan_frozen_before_first_ask": len(results),
        "top_1_matches_original_selector": len(results), "native_trees_completed": len(results),
        "independent_same_initial_resets_and_single_ask_steps": queries, "ask_branch_q_checks": queries,
        "root_backup_mean_checks": len(results), "model_decodes": queries+len(results),
        "native_atpo_revision": tree.ATPO_REVISION, "model_revision": settings["model_revision"],
        "runtime": {**model.runtime, "peak_allocated_mib": model.torch.cuda.max_memory_allocated()//2**20},
        "selection_used_gold_or_hidden_feedback": False, "cached_model_outputs_used": 0,
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("project","data","model","basd","atpo","train","prior_diagnosis","prior_budget","prior_validate",
                 "config","private","publish"):
        p.add_argument("--"+name.replace("_","-"), required=True, type=lambda v: Path(v).resolve())
    a = p.parse_args()
    os.umask(0o077)
    for directory in (a.private,a.publish):
        if not directory.is_dir() or directory.is_relative_to(a.project) or directory.stat().st_mode & 0o077:
            raise ValueError("use controlled directories outside checkout")
    if a.private == a.publish:
        raise ValueError("separate private and published outputs required")
    cfg = json.loads(a.config.read_text())
    head = subprocess.check_output(["git","-C",str(a.project),"rev-parse","HEAD"],text=True).strip()
    if head != cfg["base_commit"]:
        raise ValueError("wrong project revision")
    exp = a.project / "experiments/ea_atpo_v3"
    sys.path[:0] = [str(exp / name) for name in (
        "ddxplus_information_budget_20261129", "base_information_diagnosis_20261129",
        "ddxplus_public_state_ask_20261129", "ddxplus_atpo_tree_integration_20261129",
        "ddxplus_three_action_pilot_20261129", "ddx_phase3_20261121", "ddxplus_basd_smoke_test_20261128")]
    import ddx
    import ddxplus_basd_smoke_test as smoke
    import run_diagnosis as prior
    import run_information_budget as budget
    import run_pilot as pilot
    import run_tree as tree
    from ask_policy import MembershipBalance
    asyncio.run(execute(a, cfg, pilot, smoke, ddx, prior, budget, tree, MembershipBalance))
