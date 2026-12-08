# Gemini orchestration for Model 1 data

Import the private ashad-gym repository into Gemini and run the commands from the repository root in a Python environment with Pydantic 2. Use the vendored catalog and code for all scenario and gate operations. Create a fresh branch from main and a fresh `work/` batch directory. Choose a seed and record it for the PR. Start with 50 scenarios for a pilot.

```sh
python -m gym.check
python -m gym.build_scenarios --output-dir work/batch --count 50 --seed 42 --escalate-ratio 0.10 --multiplayer-ratio 0.35
python -m gym.fill_plans --scenarios work/batch/scenarios.jsonl --plans work/batch/plans.jsonl --requests work/batch/teacher-1.jsonl
```

## Teacher and Gate 1

Distribute the request rows across teacher subagents. Give each teacher the `system_prompt` and `output_schema` in `teacher-1.instructions.json`, and the request payloads assigned to it. Share only the inputs in the request files. A request contains the snapshot and the scenario-specific catalog facts. The orchestration code keeps expected outcomes and target labels out of the teacher prompt.

Collect exactly one JSONL response per request with the same `id` and `request_key`. Put the subagent's JSON object under `response`. For example, an escalation response has this shape:

```json
{"id":"<request id>","request_key":"<request key>","response":{"escalate":true,"escalation_reason":"<reason grounded in the snapshot>","bundle":null}}
```

Keep each subagent's output separate until you combine the rows into the response file. Apply the first round locally:

```sh
python -m gym.fill_plans --scenarios work/batch/scenarios.jsonl --plans work/batch/plans.jsonl --responses work/batch/teacher-1-responses.jsonl
python -m gym.fill_plans --scenarios work/batch/scenarios.jsonl --plans work/batch/plans.jsonl --requests work/batch/teacher-2.jsonl
```

Gate 1 runs the vendored contract, catalog, task board, and subtree validators. The next request file includes only failed rows that have retries left, with their previous response and validation errors. Send each repair request to a teacher with that round's instructions and ask for the full corrected response. Collect and apply it by substituting the new response filename in the command above. Repeat with `teacher-3.jsonl` for the second and final repair opportunity. Stop generating teacher rounds when there are zero pending requests. Keep `plans.jsonl` throughout the batch and leave exhausted failures in it for the record.

## Independent judge and Gate 2

```sh
python -m gym.judge_plans --plans work/batch/plans.jsonl --requests work/batch/judges.jsonl
```

Dispatch **separate judge subagents** that did no teaching or repairs for this batch. Give each judge the prompt and schema in `judges.instructions.json` and its assigned requests. Judges receive the snapshot, candidate plan, and catalog facts. Keep teacher reasoning, validation feedback, and expected outcomes out of the judge inputs.

The judge must return a verdict and five booleans covering goal fidelity, world state awareness, DAG and math correctness, stage playability, and escalation accuracy. Gate 2 requires a pass verdict, all five checks true, and zero defects. Collect the JSONL responses in the same `id`, `request_key`, `response` envelope and apply them:

```sh
python -m gym.judge_plans --plans work/batch/plans.jsonl --responses work/batch/judge-responses.jsonl --judged work/batch/judged.jsonl
```

## Export and submit

```sh
python -m gym.export_dataset --judged work/batch/judged.jsonl --output-dir datasets/model1/v2_colab_ready --val-ratio 0.15 --seed 42
python -m gym.check
```

Export keeps rows that passed both gates, re-runs Gate 1, deduplicates snapshots, and splits by holdout family. Inspect `stats.json` for split sizes and zero holdout overlap. For a combined dataset, supply all judged batch files to a single export so deduplication and holdout splitting cover the whole dataset.

Commit `train.jsonl`, `val.jsonl`, `val_meta.jsonl`, and `review_accepted.csv` on the dataset branch and open a PR against main. Include the scenario count and seed, vendor commit, Gate 1 and Gate 2 pass counts, and final split sizes. Keep working requests, responses, and stats in the local batch outputs.
