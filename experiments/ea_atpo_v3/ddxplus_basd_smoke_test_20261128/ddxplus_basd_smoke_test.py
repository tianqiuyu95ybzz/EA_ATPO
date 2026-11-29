"""Validate one official DDXPlus BASD case; write protected details only."""
import argparse
import ast
import csv
from dataclasses import asdict, dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import zipfile

REVISION = "69e8cf50a15ebb8979a57bb1f30ba5bb7f587f66"
DATA_HASHES = {
    "release_validate_patients.zip": "625a96855becf0efe5da339fd3d440aa99597d48f784957a97dacc3fceaa7e40",
    "release_evidences.json": "281c78b044ae60514e28ecc9052d08a8225dd3e2db3f00f8788b99c47b05e0c0",
    "release_conditions.json": "56edf4682d8e86a4209fc3a33932e50ce03d1cc1fecc326c26d5ef8fa5c24890",
}
SOURCE_HASHES = {
    "env.py": "6bf2ac6018ea6f4d3af715a033164bc738c1e19b7fbc3bceb2a909919f5e9d46",
    "sim_utils.py": "1eace3f6ba0ed9f7485c4e31efb31a92b210d030e415959cc8a082bc67a2e1dc",
}
CASE_INDEX = 0
SEED = 1000


@dataclass(frozen=True)
class EvaluationMetadata:
    pathology: str
    differential_indices: list
    differential_probabilities: list
    severity: int
    hidden_recorded_evidence: list


def standard_oracle(metadata: EvaluationMetadata) -> str:
    return metadata.pathology


def verify_hashes(directory, hashes):
    for name, expected in hashes.items():
        with (directory / name).open("rb") as fh:
            actual = hashlib.file_digest(fh, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"hash mismatch: {name}")


def first_raw_case(archive):
    with zipfile.ZipFile(archive) as z:
        if z.namelist() != ["release_validate_patients"]:
            raise ValueError("unexpected validation ZIP member")
        with z.open(z.namelist()[0]) as handle:
            return next(csv.DictReader(io.TextIOWrapper(handle, encoding="utf-8")))


def checked(condition, message):
    if not condition:
        raise RuntimeError(message)


def validate(data, upstream, private_output):
    verify_hashes(data, DATA_HASHES)
    verify_hashes(upstream, SOURCE_HASHES)
    sys.path.insert(0, str(upstream))
    import env as basd
    import numpy as np

    checked(Path(basd.__file__).resolve() == upstream / "env.py", "wrong BASD module")
    checked(Path(sys.modules["sim_utils"].__file__).resolve() == upstream / "sim_utils.py",
            "wrong BASD helper module")

    archive = data / "release_validate_patients.zip"
    row = first_raw_case(archive)
    raw_evidences = ast.literal_eval(row["EVIDENCES"])
    raw_by_name = {}
    for item in raw_evidences:
        name, separator, value = item.partition("_@_")
        raw_by_name.setdefault(name, []).append(value if separator else None)

    options = SimpleNamespace(
        no_initial_evidence=False, interaction_length=30, include_turns_in_state=False,
        no_differential=False, evi_meta_path=str(data / "release_evidences.json"),
        patho_meta_path=str(data / "release_conditions.json"), train=False,
    )
    random.seed(SEED)
    np.random.seed(SEED)
    env = basd.environment(options, str(archive), train=False)

    def evidence_meta(name):
        return env.symptom_data[env.symptom_index_2_key[env.symptom_name_2_index[name]]]

    def frame(name):
        return env.symptom_to_obs_mapping[env.symptom_name_2_index[name]]

    cached = env.cached_patients[CASE_INDEX]
    cached_initial = env.symptom_data[env.symptom_index_2_key[cached["initial_symptom"]]]["name"]
    initial = row["INITIAL_EVIDENCE"]
    checked(cached_initial == initial and initial in raw_by_name, "case initial evidence mismatch")
    checked(cached["age"] == int(row["AGE"]) and cached["sex"] == row["SEX"], "case demographics mismatch")
    present = {name for name, values in raw_by_name.items()
               if any(value is None or str(evidence_meta(name)["default_value"]) != value for value in values)}
    checked({env.symptom_name_2_index[name] for name in present} == set(cached["pres_evi"]),
            "case evidence differs from the archive row")

    def observation(array, allowed):
        observed = {}
        for name in sorted(allowed):
            checked(evidence_meta(name)["type-donnes"] == "B", "binary smoke evidence required")
            start, end = frame(name)
            value = array[0, start:end]
            checked(end - start == 1 and value[0] in (basd.PRES_VAL, basd.ABS_VAL),
                    "public evidence has no known binary status")
            observed[name] = "present" if value[0] == basd.PRES_VAL else "absent"
        result = {"observed_evidence": observed}
        serial = json.dumps(result, sort_keys=True, separators=(",", ":"))
        checked(set(json.loads(serial)) == {"observed_evidence"}
                and set(json.loads(serial)["observed_evidence"]) == allowed,
                "projection contains a field outside the allowlist")
        return result, serial

    def reset(seed):
        random.seed(seed)
        np.random.seed(seed)
        env.reset()
        values = env.initialize_state(indices=[CASE_INDEX])
        checked(len(values) == 5 and env.batch_index == [CASE_INDEX], "unexpected initialization result")
        return values

    first = reset(SEED)
    before1, serial1 = observation(first[0], {initial})
    second = reset(SEED + 1)
    before2, serial2 = observation(second[0], {initial})
    checked(np.array_equal(first[0], second[0]) and serial1 == serial2, "public Reset mismatch")
    checked(np.array_equal(first[1], second[1]), "case label changed across Reset")

    state, pathology_indices, differential_indices, differential_probs, severity = second
    path_index = int(pathology_indices[0])
    pathology = env.pathology_data[env.pathology_index_2_key[path_index]]["condition_name"]
    checked(differential_indices is not None and differential_probs is not None,
            "expected evaluation-only differential")
    archive_pathology = row["PATHOLOGY"]
    checked(pathology == sys.modules["sim_utils"].clean(archive_pathology),
            "BASD encoded pathology differs from the archive row")
    metadata = EvaluationMetadata(
        pathology=archive_pathology,
        differential_indices=differential_indices[0].tolist(),
        differential_probabilities=differential_probs[0].tolist(),
        severity=int(severity[0]),
        hidden_recorded_evidence=sorted(set(raw_by_name) - {initial}),
    )

    initial_start, initial_end = frame(initial)
    known = np.flatnonzero(state[0, env.context_size:] != basd.NONE_VAL) + env.context_size
    checked(known.tolist() == list(range(initial_start, initial_end)), "undisclosed evidence is present in s0")
    # Candidate selection uses public ontology only, never the raw case or target values.
    query = min(
        name for name, idx in env.symptom_name_2_index.items()
        if name != initial and evidence_meta(name)["type-donnes"] == "B"
        and idx not in env.all_linked_reverse_symptom_indices
    )
    start, end = frame(query)
    checked(end - start == 1 and state[0, start] == basd.NONE_VAL, "query was already observed")
    action = np.array([env.symptom_name_2_index[query]], dtype=int)
    updated, _, done = env.step(state.copy(), action, np.array([False], dtype=bool))
    delta = np.flatnonzero(updated[0] != state[0]).tolist()
    checked(delta == [start] and not bool(done[0]), "step changed a non-target coordinate or terminated")
    checked(updated[0, start] == (basd.PRES_VAL if query in raw_by_name else basd.ABS_VAL),
            "ASK value differs from the original binary label")

    after, serial_after = observation(updated, {initial, query})
    checked(after["observed_evidence"][initial] == before2["observed_evidence"][initial],
            "initial evidence changed")
    evaluated_label = standard_oracle(metadata)
    checked(evaluated_label == row["PATHOLOGY"], "independent Oracle differs from archive Gold")
    checked(all(evaluated_label not in public for public in (serial1, serial2, serial_after)),
            "pathology text entered serialized public state")
    checked(not (set(after["observed_evidence"]) & (set(metadata.hidden_recorded_evidence) - {query})),
            "another recorded evidence entered the public observation")

    result = {
        "status": "passed", "basd_commit": REVISION,
        "reset_calls": 2, "ask_calls": 1, "case_index": CASE_INDEX,
        "reset_seeds": [SEED, SEED + 1], "visible_evidence_counts": [1, 1, 2],
        "changed_observation_coordinates": len(delta), "changed_non_target_coordinates": 0,
        "withheld_recorded_evidence_before_ask": len(metadata.hidden_recorded_evidence),
        "withheld_recorded_evidence_after_ask": len(set(metadata.hidden_recorded_evidence) - {query}),
        "ask_binary_status": after["observed_evidence"][query],
        "reset_consistent": True, "gold_and_hidden_fields_isolated": True,
        "oracle_matches_archive_pathology": True,
    }
    protected = {
        **result, "archive_row_index": 0,
        "public_observations": [before1, before2, after],
        "evidence_delta": {"evidence_code": query, "before": "unobserved",
                           "after": after["observed_evidence"][query], "frame_coordinates": delta},
        "evaluation_metadata": asdict(metadata),
    }
    with private_output.open("x", encoding="utf-8") as handle:
        json.dump(protected, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--private-output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    checked(not args.private_output.exists(), "use a fresh private output path")
    validate(args.data.resolve(), args.upstream.resolve(), args.private_output)