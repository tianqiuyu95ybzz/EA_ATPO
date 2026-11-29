"""Pinned ATPO runner with a single DDXPlus ASK edge and terminal continuation."""
import argparse
import ast
import asyncio
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import subprocess
from time import perf_counter
from types import SimpleNamespace
from typing import Dict, List, Literal

import numpy as np
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage


ATPO_FILES = {
    "tree_search_manager.py": "a5eba3a42faef003621b7987dc9807321c6bd0dda2686bfaac46acda52ec76d8",
    "user_assistant_agent_loop.py": "fb27cf63a36a594a5fbd901c31f2f8283ebbc8cd69ea9486cdfbd2a8d73b6afd",
}
ACTIONS = ("ANSWER", "ASK", "DEFER")
ATPO_REVISION = "25af83688c06917f94245a4db06be7d0924c090c"


class MaxTokenExceededError(Exception):
    """Exception type expected by the native expansion interface."""


def original_runner(source, feedback, pilot, smoke):
    smoke.verify_hashes(source, ATPO_FILES)
    spec = importlib.util.spec_from_file_location("pinned_atpo_tree_nodes", source / "tree_search_manager.py")
    nodes = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = nodes
    spec.loader.exec_module(nodes)
    path = source / "user_assistant_agent_loop.py"
    parsed = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    # Compile the original definitions unchanged. The full module imports the RL/API stack.
    names = {"TreeSearchRunner", "should_continue"}
    blocks = [node for node in parsed.body if getattr(node, "name", None) in names]
    pilot.require({node.name for node in blocks} == names, "pinned ATPO definitions missing")
    namespace = {
        "__name__": "pinned_atpo_runner", "TreeNode": nodes.TreeNode,
        "Literal": Literal, "List": List, "Dict": Dict, "BaseMessage": BaseMessage,
        "asyncio": asyncio, "defaultdict": defaultdict, "np": np, "call_api": feedback,
        "MaxTokenExceededError": MaxTokenExceededError,
    }
    exec(compile(ast.Module(body=blocks, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["TreeSearchRunner"], nodes.TreeNode


class BaseModel:
    def __init__(self, model_path, config, project, ddx, pilot, smoke):
        import torch
        import accelerate
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        weights = {}
        lock = project / "experiments/ea_atpo_v3/atpo_checkpoint_audit_20261121/MODEL_SHA256SUMS"
        for line in lock.read_text(encoding="utf-8").splitlines():
            digest, location = line.split(maxsplit=1)
            if "/Qwen3-8B/" in location:
                weights[Path(location).name] = digest
        pilot.require(len(weights) == 10, "wrong model hash list")
        smoke.verify_hashes(model_path, weights)
        self.torch, self.config, self.ddx = torch, config, ddx
        pilot.require(torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (12, 0)
                      and torch.cuda.is_bf16_supported(), "GPU compatibility gate")
        free, total = torch.cuda.mem_get_info()
        pilot.require(free >= 28 * 2**30, "insufficient shared GPU headroom")
        torch.cuda.set_per_process_memory_fraction(24 * 2**30 / total)
        torch.manual_seed(config["seed"])
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16,
            device_map={"": 0}, attn_implementation="eager",
        ).eval()
        pilot.require(next(self.model.parameters()).dtype == torch.bfloat16, "model dtype mismatch")
        self.runtime = {"torch": torch.__version__, "transformers": transformers.__version__,
                        "accelerate": accelerate.__version__, "free_before_mib": free // 2**20,
                        "cuda": torch.version.cuda, "model_files_verified": len(weights)}

    def predict(self, view, ontology, labels):
        torch = self.torch
        observed = view["observed_evidence"]
        prompt = self.ddx.format_initial(
            {"observed": {k: "Yes" if v == "present" else "No" for k, v in sorted(observed.items())}},
            ontology, labels,
        )
        encoded = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True,
            enable_thinking=self.config["enable_thinking"], return_dict=True, return_tensors="pt",
        ).to("cuda")
        torch.cuda.synchronize()
        start = perf_counter()
        with torch.inference_mode():
            result = self.model.generate(**encoded, max_new_tokens=self.config["max_new_tokens"],
                                         do_sample=self.config["do_sample"])
        torch.cuda.synchronize()
        seconds = perf_counter() - start
        raw = self.tokenizer.decode(result[0, encoded.input_ids.shape[1]:], skip_special_tokens=True)
        prediction, status = self.ddx.parse(raw, labels)
        return {"prediction": prediction, "status": status, "raw": raw, "seconds": seconds,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}


class Environment:
    def __init__(self, data, upstream, policy, pilot, smoke, ddx):
        smoke.verify_hashes(data, smoke.DATA_HASHES)
        smoke.verify_hashes(upstream, smoke.SOURCE_HASHES)
        sys.path.insert(0, str(upstream))
        import env as basd
        pilot.require(Path(basd.__file__).resolve() == upstream / "env.py"
                      and Path(sys.modules["sim_utils"].__file__).resolve() == upstream / "sim_utils.py",
                      "wrong BASD imports")
        self.clean = sys.modules["sim_utils"].clean
        self.archive = data / "release_validate_patients.zip"
        meta, self.labels = ddx.load_meta(data / "release_evidences.json", data / "release_conditions.json")
        self.ontology = {name: {"question_en": info["question_en"]} for name, info in meta.items()}
        self.basd, self.pilot, self.seed = basd, pilot, policy["seed"]
        self.env = basd.environment(SimpleNamespace(
            no_initial_evidence=False, interaction_length=30, include_turns_in_state=False,
            no_differential=False, evi_meta_path=str(data / "release_evidences.json"),
            patho_meta_path=str(data / "release_conditions.json"), train=False,
        ), str(self.archive), train=False)
        links = set(self.env.all_linked_reverse_symptom_indices) | set(self.env.all_linked_symptom_indices)
        self.actions = self.env.symptom_name_2_index
        self.eligible = {name for name, idx in self.actions.items()
                         if meta[name]["data_type"] == "B" and idx not in links}

    def frame(self, name):
        return self.env.symptom_to_obs_mapping[self.actions[name]]

    def reset(self, index, seed):
        random.seed(seed)
        np.random.seed(seed)
        self.env.reset()
        result = self.env.initialize_state(indices=[index])
        self.pilot.require(self.env.batch_index == [index] and len(result) == 5, "BASD reset index mismatch")
        return result

    def initial(self, vector, allowed):
        start, end = self.frame(allowed)
        known = np.flatnonzero(vector[0, self.env.context_size:] != self.basd.NONE_VAL) + self.env.context_size
        self.pilot.require(known.tolist() == list(range(start, end)), "extra initial evidence")
        view = self.pilot.project(vector, {allowed}, self.frame, self.basd)
        self.pilot.require(view["observed_evidence"][allowed] == "present", "initial evidence is absent")
        return view

    def target(self, public_view):
        keys = public_view["observed_evidence"].keys()
        return min(self.eligible - keys, key=lambda name: (
            self.pilot.digest([self.seed, "ask", public_view, name]), name,
        ))

    def ask(self, vector, view, target):
        known = view["observed_evidence"]
        start, end = self.frame(target)
        self.pilot.require(target in self.eligible - known.keys() and end - start == 1
                           and vector[0, start] == self.basd.NONE_VAL, "illegal ASK edge")
        updated, _, done = self.env.step(vector.copy(), np.array([self.actions[target]]), np.array([False]))
        self.pilot.require(not bool(done[0]) and np.flatnonzero(updated[0] != vector[0]).tolist() == [start],
                           "ASK altered a non-target coordinate or terminated")
        public = self.pilot.project(updated, set(known) | {target}, self.frame, self.basd)
        self.pilot.require({name: public["observed_evidence"][name] for name in known} == known,
                           "ASK modified an already known fact")
        return public


class CaseAdapter:
    def __init__(self, env, model, row, index, ddx, pilot, smoke):
        self.env, self.model, self.row, self.index = env, model, row, index
        self.ddx, self.pilot, self.smoke = ddx, pilot, smoke
        self.first = env.reset(index, env.seed)
        self.public = env.initial(self.first[0], row["INITIAL_EVIDENCE"])
        self.records, self.path_feedback, self.ask_state = {}, None, None
        self.calls = {"generation_expansions": 0, "base_diagnoses": 0, "asks": 0}
        self.public_messages = [HumanMessage(content=json.dumps(self.public, sort_keys=True))]

    def decode(self, msg, count):
        self.pilot.require(msg.type == "human", "Base requires a public human observation")
        view = json.loads(msg.content)
        self.pilot.require(set(view) == {"observed_evidence"}, "model received non-public fields")
        facts = view["observed_evidence"]
        self.pilot.require(len(facts) == count and set(facts) <= self.env.ontology.keys()
                           and set(facts.values()) <= {"present", "absent"}, "invalid observation allowlist")
        approved = self.public if count == 1 else self.ask_state
        self.pilot.require(view == approved, "model observation differs from the state projection")
        return view

    def terminal_message(self, edge, view):
        result = self.model.predict(view, self.env.ontology, self.env.labels)
        self.calls["base_diagnoses"] += 1
        self.records[edge] = result
        # ATPO's terminal protocol consumes this marker. The raw model text stays in the private record.
        return AIMessage(content="Final Answer:", additional_kwargs={"action": "ANSWER"})

    async def agenerate(self, messages, n, sampling_params):
        self.calls["generation_expansions"] += 1
        self.pilot.require(len(messages) == 1 and sampling_params == self.model.config, "unexpected Base request")
        trajectory = messages[0]
        if len(trajectory) == 1:
            self.pilot.require(n == 3, "root branching budget changed")
            view = self.decode(trajectory[-1], 1)
            target = self.env.target(view)
            candidates = [
                self.terminal_message("ANSWER", view),
                AIMessage(content=f"Question: {target}", additional_kwargs={"action": "ASK", "target": target}),
                AIMessage(content="Final Answer:", additional_kwargs={"action": "DEFER"}),
            ]
        else:
            self.pilot.require(n == 1 and len(trajectory) == 3 and self.calls["asks"] == 1
                               and trajectory[-2].additional_kwargs["action"] == "ASK", "invalid ASK continuation")
            candidates = [self.terminal_message("AFTER_ASK", self.decode(trajectory[-1], 2))]
        return SimpleNamespace(generations=[[SimpleNamespace(message=msg) for msg in candidates]])

    async def feedback(self, state):
        messages = state["messages"]
        self.pilot.require(self.calls["asks"] == 0 and len(messages) == 2
                           and messages[-1].additional_kwargs["action"] == "ASK", "invalid BASD callback")
        before = self.decode(messages[0], 1)
        target = messages[-1].additional_kwargs["target"]
        self.pilot.require(target == self.env.target(before), "ASK target disagreed with public policy")
        vector, pathology, *_ = self.env.reset(self.index, self.env.seed + 1)
        self.pilot.require(np.array_equal(self.first[0], vector) and np.array_equal(self.first[1], pathology)
                           and self.env.initial(vector, self.row["INITIAL_EVIDENCE"]) == before, "Reset parity failure")
        self.ask_state = self.env.ask(vector, before, target)
        self.calls["asks"] += 1
        self.path_feedback = {"target": target, "feedback": self.ask_state["observed_evidence"][target]}
        return {"messages": [HumanMessage(content=json.dumps(self.ask_state, sort_keys=True),
                                          additional_kwargs={"verifier_response": "BASD"})]}

    def terminal_quality(self, node, action):
        gold = self.row["PATHOLOGY"]
        env = self.env.env
        encoded = env.pathology_data[env.pathology_index_2_key[int(self.first[1][0])]]["condition_name"]
        self.pilot.require(gold in self.env.labels and self.env.clean(gold) == encoded, "Oracle row mapping mismatch")
        if action == "DEFER":
            prediction = self.smoke.standard_oracle(SimpleNamespace(pathology=gold))
        else:
            edge = "ANSWER" if node.level == 1 else "AFTER_ASK"
            prediction = self.records[edge]["prediction"]
        return int(self.ddx.paired(prediction, gold, self.env.labels)["base_correct"])


async def dispatch_feedback(state, config):
    return await config["configurable"]["feedback"](state)


def make_runner(native, pilot):
    class DDXPlusRunner(native):
        async def _evaluate_nodes(self, nodes):
            costs = self.config["configurable"]["costs"]
            self.ledger = getattr(self, "ledger", {})
            for node in nodes:
                action = node.assistant_message.additional_kwargs["action"]
                pilot.require(node.is_terminal == (action != "ASK"), "ATPO terminal flag mismatch")
                outcome = self.model.terminal_quality(node, action) if node.is_terminal else None
                self.ledger[node] = {"action": action, "quality": outcome, "action_cost": costs[action]}
                # ATPO receives the immediate net edge reward and propagates future state value itself.
                node.action_reward = (0 if outcome is None else outcome) - costs[action]

        def _calculate_advantage_and_returns_for_all_nodes(self, nodes):
            # The native training advantage path requires a critic on a single-child continuation.
            # This experiment ends at native MDP state-value backup, with no training targets.
            return None

    return DDXPlusRunner


def edge_value(node, gamma):
    return float(node.action_reward + gamma * node.mdp_state_value)


def serialize(runner, node, path="ROOT"):
    return {
        "path": path, "terminal": node.is_terminal, "level": node.level, "visits": node.explore_num,
        "immediate_reward": node.action_reward, "backed_state_value": float(node.mdp_state_value),
        "ledger": runner.ledger.get(node),
        "children": [serialize(runner, child, path + "/" + runner.ledger[child]["action"])
                     for child in node.children],
    }


async def run_case(case, runner_cls, node_cls, cfg, costs, pilot):
    gamma, tol = cfg["gamma"], cfg["value_tolerance"]
    model = case.model
    runner = runner_cls(case.public_messages, {
        "M_trajectories": cfg["trajectories"], "N_candidates": cfg["root_candidates"],
        "gamma": gamma, "pruning_enabled": False, "call_critic_enabled": False,
    }, case, {"configurable": {"max_assistant_turns": cfg["max_assistant_turns"],
                                "sampling_params": model.config, "feedback": case.feedback, "costs": costs}}, {}, {})
    completed = await runner.run()
    root = runner.root
    lookup = {runner.ledger[child]["action"]: child for child in root.children}
    pilot.require(isinstance(root, node_cls) and tuple(lookup) == ACTIONS and len(root.children) == 3,
                  "root action coverage failure")
    ask = lookup["ASK"]
    pilot.require(not ask.is_terminal and len(ask.children) == 1 and len(ask.messages) == 3
                  and json.loads(ask.messages[-1].content) == case.ask_state
                  and len(root.messages) == 1 and json.loads(root.messages[0].content) == case.public,
                  "ASK did not pass via its own public state node")
    follow = ask.children[0]
    terminals = {lookup["ANSWER"], lookup["DEFER"], follow}
    pilot.require(set(completed) == terminals and not runner.active_leaves and root.explore_num == 3
                  and all(t.is_terminal and not t.children and t.mdp_state_value == 0
                          and t.explore_num == 1 for t in terminals)
                  and follow.parent is ask and all(child.parent is root for child in root.children)
                  and case.calls == {"generation_expansions": 2, "base_diagnoses": 2, "asks": 1},
                  "native tree lifecycle invariant failed")
    q = {action: edge_value(node, gamma) for action, node in lookup.items()}
    quality = {"ANSWER": runner.ledger[lookup["ANSWER"]]["quality"], "ASK": runner.ledger[follow]["quality"],
               "DEFER": runner.ledger[lookup["DEFER"]]["quality"]}
    pilot.require(runner.ledger[ask]["quality"] is None and ask.action_reward == -costs["ASK"]
                  and math.isclose(ask.mdp_state_value, follow.action_reward, abs_tol=tol)
                  and all(math.isclose(q[action], quality[action] - costs[action], abs_tol=tol) for action in ACTIONS)
                  and math.isclose(root.mdp_state_value, sum(q.values()) / 3, abs_tol=tol), "native backup invariant failed")
    return {"q": q, "quality": quality, "tree": serialize(runner, root), "state_initial": case.public,
            "state_after_ask": case.ask_state, "ask": case.path_feedback, "private_outputs": case.records,
            "calls": case.calls}


def compare_and_publish(rows, prior_path, cfg, a, pilot):
    # The previous outputs are read only after all native tree searches and backups have completed.
    with prior_path.open(newline="", encoding="utf-8") as handle:
        old = list(csv.DictReader(handle))
    pilot.require(len(old) == len(rows) == 30, "old and new cohort count mismatch")
    deltas, mismatches = [], []
    input_mismatch = 0
    prediction_mismatch = Counter()
    best = Counter()
    distributions = {action: Counter() for action in ACTIONS}
    corrected = dominated = 0
    for row, ref in zip(rows, old, strict=True):
        pilot.require(row["case_id"] == ref["case_id"] and str(row["validate_row_index"]) == ref["validate_row_index"],
                      "reference cohort changed")
        initial_match = pilot.digest(row["state_initial"]) == ref["public_initial_state_hash"]
        ask_match = pilot.digest(row["state_after_ask"]) == ref["ask_updated_state_hash"]
        feedback_match = row["ask"] == {"target": ref["ask_target"], "feedback": ref["ask_feedback"]}
        input_mismatch += not (initial_match and ask_match and feedback_match)
        for name, edge in [("answer", "ANSWER"), ("ask", "AFTER_ASK")]:
            prediction_mismatch[name] += (row["private_outputs"][edge]["prediction"] or "") != ref[f"{name}_prediction"]
        q = row["q"]
        for action, actual in q.items():
            delta = abs(actual - float(ref[f"utility_{action.lower()}"]))
            deltas.append(delta)
            if delta > cfg["value_tolerance"]:
                mismatches.append({"case_id": row["case_id"], "action": action, "abs_delta": delta})
            distributions[action][f"{actual:.2f}"] += 1
        winners = [action for action, value in q.items()
                   if math.isclose(value, max(q.values()), abs_tol=cfg["value_tolerance"])]
        best["+".join(winners)] += 1
        correction = row["quality"]["ANSWER"] == 0 and row["quality"]["ASK"] == 1
        corrected += correction
        dominated += correction and q["DEFER"] > q["ASK"] + cfg["value_tolerance"]
    pilot.write_json(a.private / "reference_mismatches.json", mismatches)
    checks = {"cases": len(rows), "case_state_and_feedback_matches": len(rows) - input_mismatch,
              "three_distinct_root_actions": len(rows), "ask_intermediate_state_checks": len(rows),
              "native_terminal_and_visit_checks": len(rows), "native_backup_equation_checks": len(rows),
              "values_compared": len(deltas), "value_matches": len(deltas) - len(mismatches),
              "max_absolute_utility_delta": max(deltas), "tolerance": cfg["value_tolerance"],
              "prediction_mismatches": dict(prediction_mismatch)}
    pilot.write_json(a.publish / "value_checks.json", checks)
    pilot.write_json(a.publish / "action_distribution.json", {
        "best_action_counts": {key: best[key] for key in ACTIONS},
        "tie_patterns": {key: value for key, value in best.items() if "+" in key},
        "q_histograms": distributions, "ask_corrections": corrected,
        "ask_corrections_strictly_dominated_by_defer": dominated,
        "mean_q": {action: sum(row["q"][action] for row in rows) / len(rows) for action in ACTIONS},
    })
    pilot.require(not mismatches and not input_mismatch, "prior pair parity check failed")


async def main(a, cfg, pilot, smoke, ddx):
    head = subprocess.check_output(["git", "-C", str(a.project), "rev-parse", "HEAD"], text=True).strip()
    pilot.require(head == cfg["pilot_revision"] and cfg["atpo_revision"] == ATPO_REVISION, "source revision mismatch")
    policy = pilot.read_json(a.project / "experiments/ea_atpo_v3/ddxplus_three_action_pilot_20261129/config.yaml")
    costs = {action: cfg[f"{action.lower()}_cost"] for action in ACTIONS}
    pilot.require(costs == {"ANSWER": 0.0, "ASK": policy["ask_cost"], "DEFER": policy["defer_cost"]}
                  and cfg["gamma"] == 1.0, "pilot utility protocol changed")
    cohort = pilot.read_json(a.private / "cohort.json")
    pilot.require(len(cohort) == policy["cases"] == 30 and
                  all(set(item) == {"case_id", "validate_row_index"} for item in cohort), "invalid frozen cohort")
    indices = {int(item["validate_row_index"]) for item in cohort}
    pilot.require(len(indices) == 30, "duplicate case indices")
    native, node_cls = original_runner(a.atpo, dispatch_feedback, pilot, smoke)
    runner_cls = make_runner(native, pilot)
    env = Environment(a.data, a.basd, policy, pilot, smoke, ddx)
    case_rows = {i: row for i, (_, row) in enumerate(ddx.validation_rows(env.archive)) if i in indices}
    pilot.require(case_rows.keys() == indices, "frozen case no longer in Validate")
    model = BaseModel(a.model, policy, a.project, ddx, pilot, smoke)

    rows = []
    with (a.private / "trees.jsonl").open("x", encoding="utf-8") as handle:
        for item in cohort:
            idx = int(item["validate_row_index"])
            case = CaseAdapter(env, model, case_rows[idx], idx, ddx, pilot, smoke)
            result = await run_case(case, runner_cls, node_cls, cfg, costs, pilot)
            row = {"case_id": item["case_id"], "validate_row_index": idx, **result}
            rows.append(row)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"Native ATPO trees completed: {len(rows)}/30", flush=True)
    pilot.write_json(a.publish / "runtime.json", {
        **model.runtime, "peak_allocated_mib": model.torch.cuda.max_memory_allocated() // 2**20,
        "peak_reserved_mib": model.torch.cuda.max_memory_reserved() // 2**20, "python": sys.version.split()[0],
        "native_trees_completed": len(rows), "atpo_source_sha256": ATPO_FILES,
        "base_model_revision": policy["model_revision"], "base_decodes": sum(r["calls"]["base_diagnoses"] for r in rows),
        "patient_queries": sum(r["calls"]["asks"] for r in rows), "cached_model_outputs_used": 0,
    })
    compare_and_publish(rows, a.prior, cfg, a, pilot)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("project", "data", "basd", "atpo", "model", "private", "publish", "prior", "config"):
        parser.add_argument("--" + option, required=True, type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    os.umask(0o077)
    for path in (args.private, args.publish):
        if not path.is_dir() or path.is_relative_to(args.project) or path.stat().st_mode & 0o077:
            raise ValueError("outputs require controlled directories outside the checkout")
    if args.private == args.publish:
        raise ValueError("private and publish outputs must differ")
    exp = args.project / "experiments/ea_atpo_v3"
    sys.path[:0] = [str(exp / name) for name in (
        "ddxplus_three_action_pilot_20261129", "ddx_phase3_20261121", "ddxplus_basd_smoke_test_20261128")]
    import ddx
    import ddxplus_basd_smoke_test as smoke
    import run_pilot as pilot
    asyncio.run(main(args, pilot.read_json(args.config), pilot, smoke, ddx))
