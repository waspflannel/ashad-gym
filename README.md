# ASHAD Gym

Standalone training and evaluation gym for ASHAD's two Agronauts models:

- **Model 1 (Brain + Planner, Qwen3-4B QLoRA)**: takes a goal and game snapshot and returns a task board with stage plans, or `<|escalate|>`.
- **Model 2 (Decision Scorer, Qwen3.5-0.8B + scoring head)**: non-generative per-turn action scorer. Reads a compact game state and the legal bridge candidate actions, scores every candidate in one forward pass, outputs calibrated probabilities + confidence, and escalates low-confidence turns to `d1.3-ultra` and the planner.

## Validate environment and contracts

Use Python 3.11 or later with Pydantic 2.

```sh
python -m pip install -r requirements.txt
python -m gym.check --v3-only
```

`python -m gym.check --v3-only` verifies vendored ASHAD contracts (`vendor/ASHAD_COMMIT`, `df555005` catalog/claims/systems), v3 scenario & Gate 1 checks, and Model 2's checked-in fixture (`datasets/model2/fixture/`).

Refresh the vendor snapshot from a committed ASHAD checkout with its development environment active:

```sh
python scripts/sync_ashad_gym.py /path/to/ashad-gym --build-dir /path/to/build --data-dir /path/to/copied-data
```

Run `python -m gym.check` in the gym after syncing.

---

## Model 1 — Brain + Planner (Qwen3-4B QLoRA)

[GEMINI.md](GEMINI.md) documents the v3 (`df555005`) scenario generator, teacher, Gate 1 repair, independent Gate 2 judge, `gym.audit_v3` quality gate, combined export, and sharded Drive upload workflow. All generated Model 1 datasets live outside Git in Google Drive (`My Drive/ashad-models/model1/dataset/`) using `.jsonl.txt` / `.jsonl.gz` / multi-part `.part*.jsonl.gz` shards (`< 9 MB` each, read directly by all gym scripts and Colab).

### Train on Colab

1. Open `model1_brain_planner_colab.ipynb` in Colab. Add a GitHub token with read-only Contents access to `waspflannel/ashad-gym` to Colab Secrets as `GITHUB_TOKEN` and grant the notebook access.
2. Select an **A100** GPU runtime. The notebook loads `train*` and `val*` directly from `My Drive/ashad-models/model1/dataset/` (including multi-part `train.part*.jsonl.gz` shards) and fails loudly if any row exceeds `MAX_SEQ_LENGTH`.
3. Run the notebook in order. Set `GYM_BRANCH` in the config cell (`feat/df555005-v3-dataset` until merged to `main`).
4. Checkpoints, the LoRA adapter, and the smoke-eval report are written to `My Drive/ashad-models/model1/`.

On a GPU machine with the notebook's training dependencies installed, run `python -m gym.train_model1` from this checkout (writes to `models/model1/` by default; override with `ASHAD_MODEL1_OUTPUT`).

### Export and evaluate

Download the adapter from `My Drive/ashad-models/model1/output/lora_adapter/` into `models/model1/lora_adapter/`, then run `python -m gym.export_model1_gguf` to merge on the 4-bit base, export Q8_0 with llama.cpp, then point ASHAD's `jinference_model_path` at the GGUF (Jinference serves it as `model1-q8_0`).

With Jinference serving the exported GGUF (start it from ASHAD's Local planner) and `httpx==0.28.1` installed:

```sh
python -m gym.eval_model1
python -m gym.judge_plans --plans work/eval/eval_results.jsonl --requests work/eval/judges.jsonl
```

Apply independent judge responses and update the score:

```sh
python -m gym.judge_plans --plans work/eval/eval_results.jsonl --responses work/eval/judge-responses.jsonl --judged work/eval/judged.jsonl
python -m gym.eval_model1 --judged work/eval/judged.jsonl
```

---

## Model 2 — Action-Scoring Decision Model (Qwen3.5-0.8B + Scoring Head)

Model 2 trains strictly on ASHAD's self-contained `model2_turns.jsonl` run logs (one `model2_turn` record per pick from every source — `jev`, `cloud`, `compiler`, `chain`, `stage_cache`, `coordinator`, `model2` — joined to its `model2_outcome` record via `turn_seq == seq`). On Windows, ASHAD Desktop writes runs to `%APPDATA%\ASHAD\controller\runs`. See [docs/model2-integration.md](docs/model2-integration.md) for the exact runtime contract.

### 1. Build dataset from ASHAD run folders

```sh
python -m gym.model2.build_dataset \
  --runs-dir "%APPDATA%\ASHAD\controller\runs" \
  --output-dir work/model2/active_runs \
  --tokenizer Qwen/Qwen3.5-0.8B \
  --write-drive-txt
```

The builder reads only `model2_turns.jsonl`, renders state text via vendored ASHAD `vendor/logger/model2.py` (exact parity with the live engine), trains on `in_world == true` gameplay turns only, filters idle waits, `no_effect` turns, failed/unsettled actions, stuck repeats, and blind-move loops, attaches causal outcome-based negatives to positive turns, records `source` and `plan_source` on every row with a `by_source` stats breakdown in `stats.json`, and splits strictly by `run_id` (zero run overlap between `train.jsonl` and `val.jsonl`).

Validate any built dataset (and the checked-in `model2_turns`-format fixture under `datasets/model2/fixture/`) with:

```sh
python -m gym.model2.check --dataset-dir work/model2/active_runs
```

### 2. Upload dataset to Google Drive

Large Model 2 datasets stay out of Git under `work/model2/` (only the small verification fixture `datasets/model2/fixture/` is committed). Upload the dataset files with `application/octet-stream` (or gzip files over 7 MB as `.jsonl.gz` with `application/gzip`; never `text/plain` or Google conversion):

- `work/model2/active_runs/train.jsonl.txt` -> `My Drive/ashad-models/model2/dataset/train.jsonl.txt`
- `work/model2/active_runs/val.jsonl.txt` -> `My Drive/ashad-models/model2/dataset/val.jsonl.txt`

### 3. Train and calibrate

In Colab, open `model2_decision_colab.ipynb` on a GPU runtime (T4, L4, or A100), set `GITHUB_TOKEN`, and run all cells. Checkpoints, `calibration.json` (temperature + validation-selected escalation threshold), and `eval_report.json` are written to `My Drive/ashad-models/model2/output/`.

Locally (requires PyTorch, `transformers>=5.2.0`, and `peft>=0.14.0`):

```sh
python -m gym.model2.train \
  --dataset-dir work/model2/active_runs \
  --output-dir models/model2/qwen35_08b_scorer \
  --base-model Qwen/Qwen3.5-0.8B
```

For an offline CPU smoke test of the full training + calibration + checkpoint pipeline:

```sh
python -m gym.model2.train \
  --dataset-dir datasets/model2/fixture \
  --output-dir work/model2/smoke_ckpt \
  --tiny-smoke --epochs 2 --batch-size 4 --device cpu
```

### 4. Evaluate and benchmark latency

```sh
python -m gym.model2.eval \
  --val-file work/model2/active_runs/val.jsonl \
  --train-file work/model2/active_runs/train.jsonl \
  --checkpoint models/model2/qwen35_08b_scorer \
  --output-dir work/model2/eval
```

`eval.py` reports top-1 accuracy, top-3 accuracy, MRR, outcome-negative avoidance, NLL / 10-bin ECE / Brier calibration, the escalation-rate vs. selective-accuracy curve, single-decision latency on CPU (and GPU when CUDA is available), and deterministic baselines (`first_candidate`, `most_frequent_verb`, `uniform_random`).

---

## Large files outside Git

Large datasets, model weights, LoRA adapters, GGUF files, llama.cpp, `work/`, `models/`, and `.venv*` live outside Git in `My Drive/ashad-models/`. Keep local copies in ignored paths.
