# Execution environment

- amax (63). Python 3.11.15, LangChain Core 0.3.79, NumPy 1.26.4, pandas 3.0.3, SciPy 1.17.1, tqdm 4.67.3.
- GPU 0, RTX PRO 6000 Blackwell Server Edition, CUDA capability 12.0. The inference process uses BF16 with a 24 GiB allocator cap and requires at least 28 GiB free before loading.
- The runner verifies the two official ATPO files, the two official BASD files, the three Validate artifacts and the ten frozen Qwen3-8B files by SHA-256. Runtime package versions and GPU memory measurements are in `runtime.json`.
- The runner reuses the prior pilot's frozen configuration, evidence projection and label helpers. Its local Transformers adapter maintains the same prompt, single-example eager attention and greedy generation settings. Each diagnosis is evaluated from a new decode.
- Sources are read from existing controlled snapshots or pinned Git blobs. The runner only loads ATPO's tree nodes, termination rule and runner definitions. Remote patient/verifier calls, actor/critic workers and training imports are outside this execution path.

## Reproduction

Set `PROJECT` to a checkout at `32071569475423aaa90eed58919bd54278fdabe5` and `EXPERIMENT` to this delivery directory. Set `ATPO_REPO` to a clone of the official ATPO repository. Set `ATPO_SOURCE`, `PRIVATE` and `PUBLISH` to fresh controlled directories outside the checkout. Use the existing private paired CSV as `PRIOR`. `DDX_DATA`, `BASD_SOURCE` and `BASE_MODEL` point to the verified local data, BASD source and model. `PY` is the verified interpreter.

```bash
umask 077
mkdir -m 700 "$ATPO_SOURCE" "$PRIVATE" "$PUBLISH"
upstream=25af83688c06917f94245a4db06be7d0924c090c
for file in tree_search_manager.py user_assistant_agent_loop.py; do
  git -C "$ATPO_REPO" show "$upstream:codes/recipe/atpo/$file" > "$ATPO_SOURCE/$file" || exit
done
"$PY" -c 'import csv,json,sys; rows=list(csv.DictReader(open(sys.argv[1], encoding="utf-8"))); keys=("case_id","validate_row_index"); json.dump([{k:r[k] for k in keys} for r in rows],open(sys.argv[2],"x",encoding="utf-8"))' "$PRIOR" "$PRIVATE/cohort.json"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
CUDA_VISIBLE_DEVICES=0 timeout 540 "$PY" -u "$EXPERIMENT/run_tree.py" \
  --project "$PROJECT" --data "$DDX_DATA" --basd "$BASD_SOURCE" --atpo "$ATPO_SOURCE" \
  --model "$BASE_MODEL" --private "$PRIVATE" --publish "$PUBLISH" --prior "$PRIOR" \
  --config "$EXPERIMENT/config.yaml"
```

The private cohort file carries only the existing Validate locators. Old output predictions, state hashes and utilities are first compared after all new trees finish native backup. `trees.jsonl` stores private node structures, state projections, separate cost/quality ledgers, inference timing, prompt hashes and raw model outputs. The comparison diagnostics also stay private. Publish only the aggregate JSON files.
