# ASHAD Gym

Model 1 is a Qwen3 QLoRA planner for Agronauts. It takes a goal and game snapshot and returns a task board with stage plans, or `<|escalate|>`. This repository holds the V2 dataset, its generation and evaluation pipeline, the Colab notebook, and the trainer and GGUF exporter.

## Validate and generate data

Use Python 3.11 or later with Pydantic 2.

```sh
python -m pip install -r requirements.txt
python -m gym.check
```

[GEMINI.md](GEMINI.md) gives the teacher, repair, judge, and export workflow. The dataset used by Colab is under `datasets/model1/v2_colab_ready/`. The gym's catalog, Brain claims, fact definitions, and plan validators are exported from ASHAD. `vendor/ASHAD_COMMIT` records the app commit used to produce them.

Refresh the vendor snapshot from a committed ASHAD checkout with its development environment active. Use the pinned build and a copy of the ASHAD data directory that holds its Brain.

```sh
python scripts/sync_ashad_gym.py /path/to/ashad-gym --build-dir /path/to/build --data-dir /path/to/copied-data
```

Run `python -m gym.check` in the gym after syncing.

## Train on Colab

1. Open `model1_brain_planner_colab.ipynb` in Colab. Add a GitHub token with read-only Contents access to `waspflannel/ashad-gym` to Colab Secrets as `GITHUB_TOKEN` and grant the notebook access.
2. Select a GPU runtime. The 6,144-token configuration targets an A100. An L4 may need a batch size of 1.
3. Run the notebook in order. The config cell clones the gym and reads the committed train and validation splits from that clone. Change `GYM_BRANCH` in the config cell to train on a dataset PR branch.
4. Checkpoints, the LoRA adapter, and the smoke-eval report are written to `My Drive/ashad-models/model1/`.

On a GPU machine with the notebook's training dependencies installed, run `python -m gym.train_model1` from this checkout. It reads the same dataset and writes to `models/model1/` by default. Set `ASHAD_MODEL1_OUTPUT` to choose an output directory.

## Export and evaluate

Download the adapter from `My Drive/ashad-models/model1/output/lora_adapter/` into `models/model1/lora_adapter/`. Use the GPU environment and dependency commands in `gym/export_model1_gguf.py`, then run `python -m gym.export_model1_gguf` with that environment. It merges on the 4-bit base, exports Q8_0 with llama.cpp, and registers `ashad-model1` in Ollama. Use a fresh model directory for a new adapter because the exporter reuses existing derived files.

With Ollama running, install `httpx==0.28.1` alongside the gym requirements and run:

```sh
python -m gym.eval_model1
python -m gym.judge_plans --plans work/eval/eval_results.jsonl --requests work/eval/judges.jsonl
```

Use independent judge subagents with the instructions in [GEMINI.md](GEMINI.md), then apply their responses and update the score.

```sh
python -m gym.judge_plans --plans work/eval/eval_results.jsonl --responses work/eval/judge-responses.jsonl --judged work/eval/judged.jsonl
python -m gym.eval_model1 --judged work/eval/judged.jsonl
```

Large V1 datasets, model weights, LoRA adapters, GGUF files, llama.cpp, and `.venv-export` live outside Git in `My Drive/ashad-models/`. Keep local copies in ignored paths.
