# Gemini orchestration for ASHAD Gym (Model 1 and Model 2)

Import the private ashad-gym repository into Gemini and run the commands from the repository root in a Python environment with Pydantic 2. Use the vendored catalog and code for all scenario, dataset, and gate operations.

- **Model 1 (Brain + Planner)**: synthetic scenario generation -> Gemini teacher + Gate 1 repair -> independent Gemini judge + Gate 2 -> deduplicated export (`datasets/model1/`).
- **Model 2 (Decision Scorer)**: built directly from real ASHAD `model2_turns.jsonl` run logs — no synthetic teacher/judge loop. See the **Model 2** section at the bottom.

## Model 1 setup

Create a fresh branch from main and a fresh `work/` batch directory. Choose a seed and record it for the PR. Start with 50 scenarios for a pilot.

```sh
python -m gym.check
python -m gym.build_scenarios --output-dir work/batch --count 50 --seed 42 --escalate-ratio 0.10 --multiplayer-ratio 0.35
python -m gym.fill_plans --scenarios work/batch/scenarios.jsonl --plans work/batch/plans.jsonl --requests work/batch/teacher-1.jsonl
```

## Verified Game Facts (ASHAD & Agronauts Source)

- **`plant_id=` selector is valid for crops**: In `context_registry.gd` (`_interactable`), every planted `HarvestablePlantObject` sets `entity.state["plant_id"] = str(plant.id)` (the seed item id, e.g. `wheat_seed`) and `entity.label = plant.name`. In `ashad/actor/picker/options.py` (`goal_terms`, `names`, `focused`), `goal_terms()` extracts every `field=value` target value from `ActionStep.targets`, and `names()` explicitly matches `entity.state["plant_id"]`. `vendor/adapter/agronauts.py` (`arg_values`) and `gym/schema.py` (`_check_action_steps`) validate `plant_id=` against `world.valid_plant_ids` (`_seed` / `_sapling` / `any`). Use `targets="kind=crop plant_id=<seed_id>"` for crop harvesting, and `targets="kind=sapling scene=<sapling_id>"` for saplings (`Sapling` sets `entity.scene`). Never use `recipe_id=` or `island=` in `targets`.
- **`tilled=`, `planted=`, `watered=`, `occupied=` are valid descriptive state on `use_tile` only**: In `vendor/adapter/agronauts.py`, `Capability("use_tile", "world_skill", Inputs, "Use the held item on the nearest reachable valid tile.")` uses `Inputs` (`vendor/adapter/contract.py`, no `target_id` field) rather than `Interact`/`Track`, so `use_tile` ignores `targets` and acts on the nearest valid tile with the held item (`PLANNING_NOTES`). Because the picker extracts only values after `=`, descriptive tile-state keys (`tilled=`, `planted=`, `watered=`, `occupied=`, e.g. `kind=tile tilled=false occupied=false`) are harmless on `use_tile` steps and allowed on `use_tile` only; unknown keys remain rejected on every other control.
- **Exact bridge semantics**:
  - Placing a bridge on an empty water tile consumes **1** `bridge` item from the hotbar (`scripts/player/item_handler.gd` removes 1 item; `vendor/adapter/agronauts.py` claim `item_use`: `"place on empty_water_in_unlocked_island_cell; tile becomes walkable; consumes 1"`).
  - Once placed, the bridge tile (`TileState.Bridge`) **stays permanently** in the island tile map with collision cleared (`scripts/islands/island.gd` `add_bridge_tile`). Crossing lanes in `worker/world_skills.py` only place/consume bridges on `"water"` tiles and walk freely over `"bridge"` and `"land"` tiles.
  - An **already-bridged crossing needs NO bridge item** (`vendor/adapter/agronauts.py` `PLANNING_NOTES`: `"unless already bridged"`; `context_registry.gd` `_islands_connected` / `_add_zone_entities`: when `connected == true`, `kind=zone` advertises `move_to` even when `_holding_bridge == false`).
  - Therefore: an unbridged crossing requires `item='bridge'` and a bridge held or crafted upstream; a return trip (or subsequent crossing) between two islands already bridged earlier in the plan **needs no new bridge** and must **not** craft an extra bridge or select a bridge item no longer held.

## Teacher Rules

1. **Correct bridge rule**: Placing a bridge consumes 1 bridge item, and the placed bridge stays permanently. An unbridged crossing (`move_to` on `kind=zone label='island X,Y'`) requires `item='bridge'` and a bridge held or crafted upstream. Once two islands are bridged earlier in the plan, any return trip across that same crossing is already bridged: do **not** craft a second bridge and do **not** select `item='bridge'` if you no longer hold one.
2. **Valid selectors only**: Use only valid `targets` keys (`kind=`, `scene=`, `panel=`, `item_id=`, `plant_id=`, `node_name=`, `control=`, `name=`, `label=`, `id=`, `npc_name=`, `dropped_by=`, `player_id=`, `zone=`, `role=`). On `use_tile` steps only, `tilled=`, `planted=`, `watered=`, and `occupied=` are also allowed as descriptive tile state (e.g. `kind=tile tilled=false occupied=false`); never use them on any other control. `plant_id=<seed_id>` is valid for `HarvestablePlantObject` crops; `scene=<sapling_id>` is used for saplings. Never invent `recipe_id=` or `island=`.
3. **Every step/subgoal/task completion check MUST be false before it runs**: Never emit a check that is already `true` before the step executes (e.g., never check `item_count(X) >= 1` for a backpack-to-hotbar swap when `X` is already in `inventory`; never check `ui_visible(...) == false` before any step opened that UI; never check `player_on_island(I) == true` when the player starts on `I` with no prior off-island task). For backpack-to-hotbar swaps, close the inventory window (`exit_menu`, checked by `ui_visible(...) == false`) after clicking the item into the hotbar.
4. **Click `control=craftbutton` after selecting a recipe**: Clicking an item in `panel=recipes` only selects the recipe. Always follow it with clicking `kind=ui control=craftbutton` (`ui_click` on `kind=ui control=craftbutton`, `count=<batches>`), plus `wait` (`count=0`) for timed crafters, before `exit_menu`. Never use `kind=ui label=Craft` or `name=craftbutton` — Gate 1 rejects them deterministically.
5. **Cumulative counts across gathers**: When multiple gather/collect tasks or subgoals target the same `item_id` without an intervening consumption task (craft, build, mill, deliver, sell, transfer, plant), each downstream `item_count` threshold must be strictly greater than the upstream guaranteed count.
6. **Correct `panel=container` vs `panel=inventory` for containers**: When withdrawing items from a container (`rocket_ship` or a chest), click the item slot with `panel=container` (never `panel=inventory`, which refers to the player's own inventory panel). Depositing into a container uses `panel=backpack` / `panel=inventory`.
7. **Dependencies before leaving an island**: Wire `depends_on` and `link_transfer_prereqs` so a player completes local work and any handoff (`xfer_<id>_give`) on an island **before** crossing away to another island, and wire return-home crossings after the off-island work that moved the player away.
8. **Respect `resource_map` per island (`[WS-04]`)**: Required gather counts on an island must not exceed the drop yield available in `resource_map` on that island (`node_count * drop_qty` from `catalog_facts.gather_sources`), and the gathering player must already be on an island with that resource or move there first via an upstream crossing task. Escalate if no reachable island has enough.
9. **Count existing stock before buying or gathering (`[WS-01]`)**: Items already in player `inventory`, `hotbar`, `rocket_ship`, or any container in `world.containers` count toward demand before buying or gathering. Withdraw usable stock from containers (`panel=container`) instead of re-buying or re-gathering (unless the goal explicitly asks to buy from a shop or gather).
10. **Close crop and coin math (`[DM-02]`)**: Planted crop yield (`planted_count * average_drop` + existing/bought stock) must cover total crop demand across all recipes, mills, and terminal goals; available seeds (held + container + bought) must cover newly planted crops; and total shop purchase cost across all `panel=stock` buys must not exceed `world.money` plus planned sales revenue.
11. **Never collapse UI subgoals (`[SP-04]`)**: Keep reach (`move_to`), window open (`interact`/`inventory`/`tablet`), shop fill-offer (`panel=stock`, `ui_number(npcworthlabel)`), shop confirm (`control=confirmbutton`), craft+wait (`panel=recipes` + `control=craftbutton` + optional `wait`), `use_tile` placement, and closing (`exit_menu`) in separate subgoals. Never mix `use_tile` with `exit_menu`, `move_to` with `interact`/`ui_click`/`exit_menu`, `interact` with `ui_click`/`wait`/`exit_menu`, `ui_click`/`wait` with `exit_menu`, or `panel=stock` with `confirmbutton` in one subgoal.
12. **Current planner limits and Brain nodes** (vendored `planner.py`): `add_tasks`, `update_tasks`, and `retire_task_ids` each hold up to 300 entries; `depends_on`, `add_depends_on`, and `remove_depends_on` hold up to 64 ids; `link_transfer_prereqs` holds up to 32 links, each with up to 64 `add_depends_on` ids; a task `objective` is at most 240 characters; `stage_plans` may hold one entry per task. Zero-arg goal facts (for example `quota_complete` or `demo_handler`) are `fact:<name>:<op>:<json>` Brain nodes. Besides the existing gates, the catalog carries `gate:first_quota` (first quota at `moar_kiosk`: interact only while holding enough food for the whole 200 cal / 20p / 20c / 20f quota), `gate:demo_vote`, and `gate:given:make_a_friend_<handler>`; use each gate's saved check from `catalog_facts.gate_checks`.

## Subagent Wave Orchestration

Gemini enforces a **10-subagents-per-turn** cap. For every teacher round (`teacher-1`, `teacher-2`, `teacher-3`) and every judge round (`judges.jsonl`):

1. **Dispatch in waves of at most 10 subagents per turn** (partition the pending requests into wave shards of up to 10 subagents each).
2. **Continue automatically across every wave without waiting for the user**: as soon as one wave finishes, immediately report concise wave progress (e.g. `Wave 2/10 complete: 200/1000 requests answered; dispatching Wave 3/10...`) and launch the next wave in the same loop until 0 pending requests remain.
3. **Advance automatically between pipeline stages**: after the final wave of a round completes, merge responses, run `fill_plans` / `judge_plans`, proceed through repair rounds (`teacher-2`, `teacher-3`) -> Gate 2 -> `export_dataset` -> `pack_upload` -> Drive upload verification without pausing for a nudge.

## Teacher and Gate 1

Distribute the request rows across teacher subagents in waves of at most 10 per turn (see **Subagent Wave Orchestration**). Give each teacher the `system_prompt` and `output_schema` in `teacher-1.instructions.json`, and the request payloads assigned to it. Share only the inputs in the request files. A request contains the snapshot and the scenario-specific catalog facts. The orchestration code keeps expected outcomes and target labels out of the teacher prompt.

Collect exactly one JSONL response per request with the same `id` and `request_key`. Put the subagent's JSON object under `response`. For example, an escalation response has this shape:

```json
{"id":"<request id>","request_key":"<request key>","response":{"escalate":true,"escalation_reason":"<reason grounded in the snapshot>","bundle":null}}
```

Keep each subagent's output separate until you combine the rows into the response file. Apply the first round locally:

```sh
python -m gym.fill_plans --scenarios work/batch/scenarios.jsonl --plans work/batch/plans.jsonl --responses work/batch/teacher-1-responses.jsonl
python -m gym.fill_plans --scenarios work/batch/scenarios.jsonl --plans work/batch/plans.jsonl --requests work/batch/teacher-2.jsonl
```

Gate 1 runs the vendored contract, catalog, task board, subtree, and deterministic defect validators (`invalid selectors`, `panel=container`, `missing craftbutton`, `already-true completions`, `non-cumulative counts`, `bridge availability/reuse`, `WS-04 resource_map/island reachability`, `WS-01 existing/container stock reuse`, `DM-02 crop & coin math`, and `SP-04 collapsed UI subgoals`). The next request file includes only failed rows that have retries left, with their previous response and validation errors. Send each repair request to a teacher with that round's instructions and ask for the full corrected response. Collect and apply it by substituting the new response filename in the command above. Repeat with `teacher-3.jsonl` for the second and final repair opportunity. Stop generating teacher rounds when there are zero pending requests. Keep `plans.jsonl` throughout the batch and leave exhausted failures in it for the record.

## Independent judge and Gate 2

```sh
python -m gym.judge_plans --plans work/batch/plans.jsonl --requests work/batch/judges.jsonl
```

Dispatch **separate judge subagents** (in waves of at most 10 per turn, continuing automatically across waves and reporting progress per wave) that did no teaching or repairs for this batch. Give each judge the prompt and schema in `judges.instructions.json` and its assigned requests. Judges receive ONLY the snapshot, candidate plan, and catalog facts. Keep teacher reasoning, validation feedback, and expected outcomes out of the judge inputs.

### Mandatory Judge Defect Checklist

Judges must evaluate all 5 checks and cite the exact checklist ID (`[XX-NN]`) for every defect in `defects`. Gate 2 requires `verdict='pass'`, all five checks `true`, and `defects=[]`.

1. **`goal_fidelity`**:
   - `[GF-01]` Missing, extra, or wrong-quantity terminal predicates in `goal_spec.predicates`, or wrong `scope`/`player`.
   - `[GF-02]` Intermediate consumed ingredients or sub-steps wrongly listed as terminal predicates.
   - `[GF-03]` Missing, reversed, or wrong-quantity `TransferRequirement` (or substituting self-gather for a transfer).
2. **`world_state_awareness`**:
   - `[WS-01]` Redoing already-completed work from `snapshot` (placed stations, held/container items, farm state, unlocked recipes/islands, or `world.gates` already `true`).
   - `[WS-02]` Step, subgoal, or task whose `completion` check is ALREADY true before the step runs (e.g. `item_count` for a backpack-to-hotbar swap when already in `inventory`, `ui_visible(...) == false` before opening UI, or `player_on_island` when already there).
   - `[WS-03]` Missing backpack-to-hotbar move before `select` when a needed tool, seed, sapling, or bridge is in `inventory` but NOT in `hotbar`.
   - `[WS-04]` Ignoring `resource_map` availability/depletion (gathering on a depleted island or failing to reach an island that has the resource).
   - `[WS-05]` Added `gate:<name>` task whose `completion` does not match `catalog_facts.gate_checks[gate]`.
3. **`dag_and_math_correctness`**:
   - `[DM-01]` Non-cumulative counts across gathers: a later gather step/task checks an `item_count` `<=` an upstream step without intervening consumption.
   - `[DM-02]` Wrong recipe, station, crop/seed, sapling, mill ratio, shop cost/NPC, or building ingredients vs `catalog_facts`, or undercounting shared raw-material demands.
   - `[DM-03]` Missing DAG dependencies (crafting before station build/recipe unlock, missing `depends_on`, or missing `link_transfer_prereqs` onto `xfer_<id>_give`).
   - `[DM-04]` Missing handoff/island-stay dependency: a player leaves an island before completing a local handoff (`xfer_<id>_give`) or local prerequisite work on that island.
   - `[DM-05]` Missing bridge for an unbridged crossing OR selecting a bridge item no longer held after spending it on an earlier crossing.
   - `[DM-06]` Wasted/unneeded bridge: crafting an unneeded second bridge or requiring/selecting `item='bridge'` for a return trip across an already-bridged crossing (a placed bridge stays permanently).
4. **`stage_playability`**:
   - `[SP-01]` Invalid control or invalid `targets` selector (e.g. `recipe_id=`, `island=`, missing `panel=` on `ui_click` with `item_id=`, `exit_menu` with `count < 1`, empty `targets` on `interact`). Note: `plant_id=<seed_id>` IS valid for crops; `scene=<sapling_id>` IS valid for saplings; `tilled=`, `planted=`, `watered=`, and `occupied=` ARE valid descriptive tile state on `use_tile` steps only (invalid on other controls).
   - `[SP-02]` Missing or invalid craft button click after selecting a recipe: only `kind=ui control=craftbutton` is valid (reject `kind=ui label=Craft`).
   - `[SP-03]` Wrong panel when withdrawing from containers (`panel=inventory` instead of `panel=container`).
   - `[SP-04]` Collapsed UI subgoals (opening, clicking/filling/crafting, waiting, and `exit_menu` collapsed together, or `use_tile` placement mixed with `exit_menu`).
   - `[SP-05]` Farming/sapling/bush violation (saplings on tilled ground or tilling/watering saplings; wrong till/plant/water/wait/harvest order; chopping bushes/fruit trees; extra `ground_item` pickup after `use_on`/`interact`).
   - `[SP-06]` Broken transfer mechanics (using chests instead of rendezvous + hotbar `drop` + receiver `ground_item` pickup).
   - `[SP-07]` Missing `stage_plans` entry for a non-direct stage, or walking across unbridged water without `item='bridge'`.
5. **`escalation_accuracy`**:
   - `[EA-01]` False escalation: `candidate_plan` is `<|escalate|>` when the goal IS feasible from `snapshot` and `catalog_facts`.
   - `[EA-02]` Missed escalation: `candidate_plan` is a bundle when the goal is genuinely impossible, locked with no unlock path, depleted/stranded with no bridge route, player-count mismatched, unknown item, unaffordable with no sellables, or ambiguous.

Collect the JSONL responses in the same `id`, `request_key`, `response` envelope and apply them:

```sh
python -m gym.judge_plans --plans work/batch/plans.jsonl --responses work/batch/judge-responses.jsonl --judged work/batch/judged.jsonl
```

## Re-judge a batch

To re-judge an existing batch from its `judged.jsonl` (or `judged.jsonl.txt` / `judged.jsonl.gz` from Drive; `.jsonl`, `.jsonl.txt`, and `.jsonl.gz` are accepted directly across all gym readers):

1. Re-run the Gate 1 deterministic checks on the existing `judged.jsonl` (stripping prior judge verdicts) and emit fresh judge requests with the updated checklist for rows that still pass Gate 1:

```sh
python -m gym.judge_plans --rejudge work/old_batch/judged.jsonl --plans work/rejudge/plans.jsonl --requests work/rejudge/judges.jsonl
```

2. Dispatch independent judge subagents in waves of at most 10 per turn using `work/rejudge/judges.instructions.json` and `work/rejudge/judges.jsonl`, collecting responses into `work/rejudge/judge-responses.jsonl` (or `.jsonl.txt` / `.jsonl.gz`), then ingest them into a new judged file:

```sh
python -m gym.judge_plans --plans work/rejudge/plans.jsonl --responses work/rejudge/judge-responses.jsonl --judged work/rejudge/judged.jsonl
```

3. Export and verify the re-judged dataset:

```sh
python -m gym.export_dataset --judged work/rejudge/judged.jsonl --output-dir datasets/model1/v2_colab_ready --val-ratio 0.15 --seed 42
python -m gym.check
```

## Export, Drive upload rules, and submit

```sh
python -m gym.export_dataset --judged work/batch/judged.jsonl --output-dir datasets/model1/v2_colab_ready --val-ratio 0.15 --seed 42
python -m gym.check
```

Export keeps rows that passed both gates, re-runs Gate 1, deduplicates by canonical snapshot+goal hash, compacts training targets (dropping schema-default fields proven round-trip identical against vendored ASHAD schemas), and performs a deterministic 15% row-level validation split (seed 42) stratified by goal family (`category`) and player mode (`solo` vs `team`). Inspect `stats.json` for `split_strategy: "stratified_row"`, split sizes, family/mode coverage, `train_val_snapshot_overlap: 0`, and any dropped Gate 1 or duplicate rows. JSONL outputs over 7 MB (7,000,000 bytes uncompressed) are written as `.jsonl.gz` automatically (with stale `.jsonl` counterparts removed). For a combined dataset, supply all judged batch files to a single export so deduplication and stratified splitting cover the whole dataset:

```sh
python -m gym.export_dataset --judged work/batch1/judged.jsonl work/batch2/judged.jsonl --output-dir datasets/model1/v2_colab_ready --val-ratio 0.15 --seed 42
```

Combined exports automatically qualify row IDs per batch (and per sub-batch segment when an input file already concatenates multiple batches, e.g. `b1_p1_scn_00001`, `s300_scn_00001`, `s400_scn_00001`) so IDs stay unique across seeds, write the combined `judged.jsonl` (or `judged.jsonl.gz`) locally, and always write `review_accepted.csv`.

### Mandatory Drive Upload Rules

Gemini's Drive upload API rejects requests over **10,000,000 bytes**, and uploading with `text/plain` or `text/csv` triggers Google Docs/Sheets conversion that strips extensions and leaves junk copies behind. Always stage uploads first with:

```sh
python -m gym.pack_upload --batch-dir work/batch --export-dir datasets/model1/v2_colab_ready --strict
```

Follow these exact rules for every upload to Google Drive:
- **Files over 7 MB (7,000,000 bytes)**: upload gzipped as `<name>.jsonl.gz` with MIME type **`application/gzip`**.
- **All other JSONL files (<= 7 MB)**: upload as `<name>.jsonl.txt` with MIME type **`application/octet-stream`**.
- **Non-JSONL files (`review_accepted.csv`, `stats.json`)**: keep their exact filename and upload with MIME type **`application/octet-stream`**.
- **NEVER** use `text/plain`, `text/csv`, or Google Docs/Sheets conversion.
- **All gym readers** (`export_dataset`, `judge_plans`, `check`, `review_csv`, `train_model1`, and the Colab notebooks) read `.jsonl`, `.jsonl.txt`, and `.jsonl.gz` directly.

### End-of-Batch Upload Checklist

At the end of every batch, upload all 8 artifacts from `work/batch/upload/` (using `upload_manifest.json` for exact filenames and MIME types), then list the target Drive folder, confirm every file's uploaded size in Drive, and report anything missing:

1. `scenarios` (`scenarios.jsonl.txt` or `scenarios.jsonl.gz`)
2. `plans` (`plans.jsonl.txt` or `plans.jsonl.gz`)
3. `judged` (`judged.jsonl.txt` or `judged.jsonl.gz`)
4. `train` (`train.jsonl.txt` or `train.jsonl.gz`)
5. `val` (`val.jsonl.txt` or `val.jsonl.gz`)
6. `val_meta` (`val_meta.jsonl.txt` or `val_meta.jsonl.gz`)
7. `review_accepted.csv` (`application/octet-stream`)
8. `stats.json` (`application/octet-stream`)

Commit `train.jsonl` (or `train.jsonl.gz`), `val.jsonl`, `val_meta.jsonl`, and `review_accepted.csv` on the dataset branch and open a PR against main. Include the scenario count and seed, vendor commit, Gate 1 and Gate 2 pass counts, and final split sizes. Keep working requests, responses, and stats in the local batch outputs.

## Model 2 (Decision Scorer) workflow

Model 2 is a non-generative **Qwen3.5-0.8B + scoring head** trained strictly from ASHAD's self-contained `model2_turns.jsonl` run logs (joining `model2_turn` and `model2_outcome` via `turn_seq == seq`, keeping `in_world == true` gameplay turns only, recording `source` and `plan_source`, reporting `by_source` stats, and rendering state text via vendored `vendor/logger/model2.py` — no synthetic teacher or judge stage):

```sh
python -m gym.model2.build_dataset --runs-dir "%APPDATA%\ASHAD\controller\runs" --output-dir work/model2/active_runs --tokenizer Qwen/Qwen3.5-0.8B --write-drive-txt
python -m gym.model2.check --dataset-dir work/model2/active_runs
python -m gym.check
```

Upload `work/model2/active_runs/train.jsonl.txt` (or `.jsonl.gz` if > 7 MB) and `val.jsonl.txt` (`application/octet-stream`, or `application/gzip` for `.gz` — never `text/plain`) to Google Drive under `My Drive/ashad-models/model2/dataset/`, train via `model2_decision_colab.ipynb` (or `python -m gym.model2.train`), and evaluate with `python -m gym.model2.eval`. Keep full run exports in ignored `work/model2/` paths; commit only the small verification fixture under `datasets/model2/fixture/`. See [docs/model2-integration.md](docs/model2-integration.md) for the exact runtime contract.
