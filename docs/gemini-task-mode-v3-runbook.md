# ASHAD Model 1 v3 (`df555005`) — Strict Data Generation Runbook (Gemini Task Mode)

> **Goal**: Generate clean, genuine LLM-authored + independently LLM-judged training data for **ASHAD Model 1 (`Qwen3-4B` QLoRA)** on the `df555005` Agronauts build (`agronauts-speed100x-fc51d7ff`), scaling from the existing **387** clean rows (`v3-s2000`, already in Drive) up to **`50,000` total accepted clean rows** (`~47,500` train / `~2,500` stratified val).
>
> **Storage rule**: **NEVER commit generated datasets to Git or open PRs with data.** Every batch and every combined training export lives strictly in git-ignored `work/` locally during the run and is uploaded to **Google Drive**.

---

## 1. Non-Negotiable Anti-Shortcut Rules (READ FIRST)

An earlier 100k dataset had to be completely trashed because an agent took shortcuts. **Violating ANY rule below invalidates the entire run:**

1. **NO Python scripts or templates to generate teacher plans, escalation reasons, or judge verdicts.**
   - Every response in `teacher-1-responses.jsonl`, `teacher-2-responses.jsonl`, `teacher-3-responses.jsonl`, and `judge-responses.jsonl` MUST be authored by a real LLM reading each row's exact `snapshot` and `catalog_facts` with the corresponding `*.instructions.json`.
   - Never emit boilerplate escalation strings (e.g. `"Goal cannot be completed under current world state"`). Every escalation MUST name the exact concrete blocker in that row's `snapshot`.
2. **Teacher and Judge MUST be strictly separate, independent LLM passes.**
   - Never reuse a teacher subagent/context to judge its own batch.
   - Never pass `expect_escalate`, teacher reasoning, or Gate 1 error logs to Judge workers (send ONLY what `gym.judge_plans` puts into `judges.jsonl` + `judges.instructions.json`).
   - Never rubber-stamp judge verdicts (`verdict="pass"` without checking every item `[GF-01]..[EA-02]`). `gym.audit_v3` automatically FAILS batches with `>= 99.5%` Gate 2 pass rate (on `>= 200` rows) or `> 15%` repeated judge summaries.
3. **NEVER modify gym code, validators, or vendored files.**
   - Do NOT edit `gym/build_scenarios_v3.py`, `gym/schema.py`, `gym/fill_plans.py`, `gym/judge_plans.py`, `gym/audit_v3.py`, `gym/export_dataset.py`, `gym/pack_upload.py`, `gym/holdout_hashes.json`, or `vendor/`.
   - Do NOT run legacy `gym.build_scenarios` (v2). You MUST use **`python -m gym.build_scenarios_v3`**.
4. **NEVER upload a batch if `python -m gym.audit_v3` exits non-zero.**
   - If `audit_v3` fails, diagnose which check failed from its JSON report and fix your teacher/judge prompting on a fresh batch. Never bypass or weaken `audit_v3`.
5. **NEVER upload raw files over 10 MB or use `text/plain` / `text/csv` MIME types on Google Drive.**
   - Always run `python -m gym.pack_upload --strict` first, and upload ONLY the files listed in `upload_manifest.json` using their exact `upload_name` and `mime_type` (`application/gzip` for `.gz`, `application/octet-stream` for `.jsonl.txt` / `.csv` / `.json`).
   - Never trigger Google Docs / Google Sheets conversion.
6. **NEVER commit generated data to Git.** Keep everything under git-ignored `work/` and upload to Google Drive.

---

## 2. Google Drive Destinations & Existing Baseline

| Purpose | Google Drive Path | Folder ID |
|---|---|---|
| **Per-batch archive (upload every finished batch here)** | `My Drive/ashad-models/model1/gym-batches/v3-df555005-batches` | `1Hpc7DxKS0DSzPavmoVJ-3a9Cy3y8UoJ1` |
| **Baseline Batch 0 (already done — DO NOT overwrite or reuse seed 2000)** | `.../v3-df555005-batches/v3-s2000` | `1pdSyJMgI-wzLOF2SgasdATeHynBclneb` |
| **Active Colab training dataset (combined export across ALL batches)** | `My Drive/ashad-models/model1/dataset` | `1gYQZF5gbj1kBsq9vaSa1ohSny190I5EM` |

**Before generating new scenarios:**
1. List `1Hpc7DxKS0DSzPavmoVJ-3a9Cy3y8UoJ1` to see all existing `v3-s<seed>` batch folders (at minimum `v3-s2000` already exists with **387** clean accepted rows).
2. Download each existing batch's `judged.jsonl*` (and `scenarios.jsonl*`) into `work/prior_batches/v3-s<seed>/` so you:
   - pass them to `--exclude-jsonl` (guaranteeing **0%** cross-batch overlap), AND
   - include them in the final combined `export_dataset` + `audit_v3`!
3. Choose the next unused sequential seed starting at **`2010`** (`2010, 2020, 2030, ...`, stepping by 10). Never reuse `2000` or any seed already present in Drive.

---

## 3. One-Time Environment Check (Run First)

```sh
python -m pip install -r requirements.txt
python -m gym.check --v3-only
```

Expected output (must exit `0`):
- `v3/df555005 check passed: 179 items, 75 recipes, 1554 claims, 60 unique v3 scenarios`
- `Model 2 train: 19/19 passed ...` and `Model 2 val: 9/9 passed ...`

*(Note: `gym/holdout_hashes.json` is built directly into the repo and automatically excludes all 432 held-out snapshots from `pilot_benchmark.jsonl` + `v2_colab_ready/val.jsonl` inside both `gym.build_scenarios_v3` and `gym.audit_v3`.)*

---

## 4. Exact Per-Batch Pipeline (Repeat Until `50,000` Total Accepted Rows)

Recommended batch size: **`1000` or `2500` scenarios per batch** (at ~85% Gate-1+Gate-2 yield, `2500` scenarios yields ~`2,100` clean rows; `1000` scenarios yields ~`850` clean rows and checkpoints to Drive more frequently). Always finish and upload each batch completely before starting the next seed.

### Step 1 — Generate v3 Scenarios (`df555005`, 11 Buckets)

Pass every prior batch's `scenarios.jsonl*` (and `judged.jsonl*`) to `--exclude-jsonl`:

```sh
python -m gym.build_scenarios_v3 \
  --output-dir work/v3_s<SEED> \
  --count 1000 \
  --seed <SEED> \
  --exclude-jsonl work/prior_batches/*/scenarios.jsonl* work/v3_s*/scenarios.jsonl
```

*(If no prior `work/v3_s*` exists yet, pass only the downloaded `work/prior_batches/*/scenarios.jsonl*` files that exist.)*

### Step 2 — Teacher + Gate 1 Repair (`teacher-1` -> `teacher-2` -> `teacher-3`)

1. Generate Round 1 teacher requests:
   ```sh
   python -m gym.fill_plans \
     --scenarios work/v3_s<SEED>/scenarios.jsonl \
     --plans work/v3_s<SEED>/plans.jsonl \
     --max-schema-retries 2 \
     --requests work/v3_s<SEED>/teacher-1.jsonl
   ```
2. Process `work/v3_s<SEED>/teacher-1.jsonl` using **LLM Teacher subagents in waves** (respecting the max-10-subagents-per-turn cap; e.g., shards of 10–20 requests per subagent). Give each teacher subagent ONLY `work/v3_s<SEED>/teacher-1.instructions.json` and its assigned request shard.
   - Each response line MUST be valid JSONL:
     `{"id": "<id>", "request_key": "<request_key>", "response": {"escalate": false, "escalation_reason": "", "bundle": {...}}}`
     or for genuinely impossible scenarios:
     `{"id": "<id>", "request_key": "<request_key>", "response": {"escalate": true, "escalation_reason": "<specific snapshot blocker>", "bundle": null}}`
   - **Teacher coaching notes (critical for high Gate 1 + Gate 2 yield)**:
     - Keep `reason`, `objective`, and `description` terse (2–6 words) so deep 12–25 task chains stay **`<= 14,500` chars** (`<= 30` tasks) and do NOT falsely escalate.
     - Omit `stage_plans` for plain same-island natural gathers (engine handles them directly).
     - Use concrete stations (`bloomery_furnace`, `cowboy_oven`, `industrial_anvil`, `carpentry_bench`, `fillow_loom`, `crafter`, `mill`), NEVER abstract `base_furnace` / `base_oven`.
     - `rocket_ship` UI uses `launchbutton`, NEVER `closebutton`.
     - Onboarding `talk_to_moar` uses `moar_tablet` and does NOT require `close_moar_tablet`.
     - Container withdrawals use `panel=container` (NOT `panel=inventory`).
     - Crafting requires `panel=recipes` followed by `kind=ui control=craftbutton` (+ `wait` for timed crafters), keeping reach / open / click / wait / `exit_menu` in separate subgoals.
     - Player hotbar has **9 slots**; move backpack-only tools/seeds/bridges to hotbar before `select`.
     - Placed bridges are permanent: unbridged crossing needs `item='bridge'`; return trip across an already-bridged crossing needs NO new bridge.
     - Do NOT falsely escalate solvable goals: low `t=0` `resource_map` on an active spawner island (when `spawners_disabled == false`), Meadow clay digging with `worn_hoe`, regrowing berry bushes, locked `0,-1` when `rocket_ship` has `10 wheat_seed`, 12–20 task cooking/crafting chains, or tier-2 upgrades unlocked in `snapshot`.
3. Merge all Round 1 shard responses into `work/v3_s<SEED>/teacher-1-responses.jsonl` and ingest via Gate 1:
   ```sh
   python -m gym.fill_plans \
     --scenarios work/v3_s<SEED>/scenarios.jsonl \
     --plans work/v3_s<SEED>/plans.jsonl \
     --max-schema-retries 2 \
     --responses work/v3_s<SEED>/teacher-1-responses.jsonl
   ```
4. Emit and process repair Round 2 (`teacher-2.jsonl` -> `teacher-2-responses.jsonl`) and Round 3 (`teacher-3.jsonl` -> `teacher-3-responses.jsonl`) until `0 requests` remain:
   ```sh
   python -m gym.fill_plans --scenarios work/v3_s<SEED>/scenarios.jsonl --plans work/v3_s<SEED>/plans.jsonl --max-schema-retries 2 --requests work/v3_s<SEED>/teacher-2.jsonl
   # ... run LLM repair waves -> work/v3_s<SEED>/teacher-2-responses.jsonl ...
   python -m gym.fill_plans --scenarios work/v3_s<SEED>/scenarios.jsonl --plans work/v3_s<SEED>/plans.jsonl --max-schema-retries 2 --responses work/v3_s<SEED>/teacher-2-responses.jsonl

   python -m gym.fill_plans --scenarios work/v3_s<SEED>/scenarios.jsonl --plans work/v3_s<SEED>/plans.jsonl --max-schema-retries 2 --requests work/v3_s<SEED>/teacher-3.jsonl
   # ... run LLM repair waves -> work/v3_s<SEED>/teacher-3-responses.jsonl ...
   python -m gym.fill_plans --scenarios work/v3_s<SEED>/scenarios.jsonl --plans work/v3_s<SEED>/plans.jsonl --max-schema-retries 2 --responses work/v3_s<SEED>/teacher-3-responses.jsonl
   ```

### Step 3 — Independent LLM Judge (Gate 2)

1. Emit judge requests:
   ```sh
   python -m gym.judge_plans \
     --plans work/v3_s<SEED>/plans.jsonl \
     --requests work/v3_s<SEED>/judges.jsonl
   ```
2. Fan out **brand-new independent Judge subagents** (NEVER reuse teacher subagents) in waves of at most 10 per turn. Give each judge ONLY `work/v3_s<SEED>/judges.instructions.json` and its assigned shard (`snapshot`, `candidate_plan`, `catalog_facts`).
   - Every defect in `defects` MUST start with its exact checklist ID `[GF-01]..[EA-02]`.
   - Every `summary` MUST specifically describe that row's plan/goal (never copy-paste generic `"Valid plan"` across rows).
3. Merge into `work/v3_s<SEED>/judge-responses.jsonl` and ingest:
   ```sh
   python -m gym.judge_plans \
     --plans work/v3_s<SEED>/plans.jsonl \
     --responses work/v3_s<SEED>/judge-responses.jsonl \
     --judged work/v3_s<SEED>/judged.jsonl
   ```

### Step 4 — Export & Hard Quality Gate (`gym.audit_v3`) — MANDATORY

```sh
python -m gym.export_dataset \
  --judged work/v3_s<SEED>/judged.jsonl \
  --output-dir work/v3_s<SEED>/export \
  --val-ratio 0.05 \
  --seed 42

python -m gym.audit_v3 \
  --judged work/v3_s<SEED>/judged.jsonl \
  --export-dir work/v3_s<SEED>/export
```

**STOP if `gym.audit_v3` exits non-zero!** Every batch MUST print **`AUDIT PASSED!`** with:
- `escalation_pct` inside **`4.0% – 11.0%`** and `unexpected_esc_pct <= 1.5%`
- `boilerplate_escalations == 0`, `short_escalation_reasons == 0`, `top_escalation_reason.pct <= 30%`
- `bad_judge_meta == 0`, `top_judge_summary.pct <= 15%`, `gate2_pass_pct < 99.5%` (proves genuine judging)
- `empty_unlocked_recipes == 0`, `missing_bridge_b1_b2 == 0`, `rocket_ship_closebutton == 0`, `berry_only_first_quota == 0`
- `holdout_overlap == 0`, `gate1_sample_failures == 0`, `max_bundle_chars <= 14500`, `max_tasks <= 30`
- All 11 buckets (`b1`..`b11`) present, `complex_12plus_pct >= 1.5%`, `team_pct >= 5%`, `non_easy_difficulty_pct >= 20%`, `non_merchant_class_pct >= 20%`, `unique_pct >= 98%`, `top_reason.pct <= 20%`
- `export_check.train_val_snapshot_overlap == 0`

### Step 5 — Pack (`< 9 MB` Shards) & Upload Batch to Google Drive

```sh
python -m gym.pack_upload \
  --batch-dir work/v3_s<SEED> \
  --export-dir work/v3_s<SEED>/export \
  --strict
```

1. Create subfolder `v3-s<SEED>` inside **`My Drive/ashad-models/model1/gym-batches/v3-df555005-batches`** (`1Hpc7DxKS0DSzPavmoVJ-3a9Cy3y8UoJ1`).
2. Upload **every** file listed in `work/v3_s<SEED>/upload/upload_manifest.json` using its exact `upload_name` and `mime_type` (`application/gzip` or `application/octet-stream` — NEVER `text/plain` or `text/csv`).
3. List the new Drive folder and verify every single file exists with exact matching byte size before proceeding to the next seed.

---

## 5. Combined Export -> `My Drive/ashad-models/model1/dataset/` (`1gYQZF5gbj1kBsq9vaSa1ohSny190I5EM`)

After finishing your planned batches (and whenever you hit a major milestone like 5k, 10k, 25k, 50k accepted rows), rebuild ONE clean combined deduplicated export across **ALL** verified batches (`v3-s2000` + `v3-s2010` + `v3-s2020` + ...):

```sh
python -m gym.export_dataset \
  --judged work/prior_batches/*/judged.jsonl* work/v3_s*/judged.jsonl \
  --output-dir work/v3_combined_export \
  --val-ratio 0.05 \
  --seed 42

python -m gym.audit_v3 \
  --judged work/prior_batches/*/judged.jsonl* work/v3_s*/judged.jsonl \
  --export-dir work/v3_combined_export

python -m gym.pack_upload \
  --batch-dir work/v3_combined_export \
  --export-dir work/v3_combined_export \
  --output-dir work/v3_combined_export/upload
```

*(Note: for the combined export directory, `scenarios`/`plans` are intentionally absent — only the 5 export artifacts `train*`, `val*`, `val_meta*`, `review_accepted*`, and `stats.json` are staged and uploaded to `1gYQZF5gbj1kBsq9vaSa1ohSny190I5EM`; check that `over_drive_cap` is empty in `upload_manifest.json`.)*

1. **Clear/trash old files** inside **`My Drive/ashad-models/model1/dataset`** (`1gYQZF5gbj1kBsq9vaSa1ohSny190I5EM`) so stale shards never mix with new shards.
2. Upload ONLY the staged export files (`train*`, `val*`, `val_meta*`, `review_accepted*`, `stats.json` — NOT `judged*`) from `work/v3_combined_export/upload/` using exact `mime_type`s from `upload_manifest.json`.
3. List `1gYQZF5gbj1kBsq9vaSa1ohSny190I5EM` and confirm exact filenames and byte sizes.
4. Report the full `gym.audit_v3` JSON summary, per-batch yield table (scenarios -> Gate 1 -> Gate 2 -> accepted), total train/val counts, and verified Drive file list to the user.
