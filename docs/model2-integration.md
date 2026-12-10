# Model 2 Runtime Integration Contract (`agentic-game-testing`)

This document specifies the exact runtime interface between ASHAD (`waspflannel/agentic-game-testing`) and Model 2 (trained in `waspflannel/ashad-gym`) so the engine integration PR is mechanical and training inputs match runtime inputs byte-for-byte.

## 1. Where Model 2 Sits in the Decision Chain

In `ashad/actor/engine.py` (`Actor._decide`), insert Model 2 ahead of `jev.decide` (`d1.3-ultra`) and `model.decide` (fallback cloud LLM / Model 1):

1. Build `context = self.decision_context(run, player, observation, dag=dag)` and `groups, listings = options.menu(context)`.
2. Call `model2.decide(context)` using the in-process PyTorch scorer loaded once per controller process.
3. If Model 2 returns a non-escalated pick (`escalate == False`) and `resolve_candidate_to_action(chosen_key, context)` resolves to a concrete `(group, action)`:
   - Log `decision_selected` with `engine="model2"`, `model=meta["base_model"]`, `confidence`, `margin`, `latency_ms`, `prompt_sha`, and execute the resolved action directly.
   - Skip screenshot capture (`self.executor.screenshot`) unless Model 2 escalates to `d1.3-ultra`.
4. Otherwise (escalation, empty candidate menu, or unresolved key):
   - Record `tried.append({"source": "model2", "result": f"model2 escalated ({reason})", "confidence": confidence})`.
   - Proceed directly to the existing `jev.decide` (`d1.3-ultra` on `options.focused(groups, context)`) -> `model.decide` fallback chain unchanged.

## 2. Exact Input Contract

`ashad/logger/model2.py` (vendored verbatim at `vendor/logger/model2.py` and re-exported by `gym/model2/state.py`) is the single source of truth for compact state extraction, state text rendering, and candidate canonicalization, so ASHAD's live logger and `ashad-gym` render byte-for-byte identical text and candidate keys. It depends only on `ashad/actor/picker/options.py`, `ashad/actor/picker/situation.py`, `ashad/actor/timescale.py`, `ashad/actor/agenda.py`, `ashad/controls_cache.py`, and `ashad/facts.py`:

### Compact state (`extract_compact_state(context)` -> `render_state_text(state)`)
- `GOAL`: `current_goal.objective` (max 180 chars)
- `CHECK`: compact `fact(arg=val) op value | measured=<val>`
- `STEPS`: up to 6 planned `current_goal.steps` (`control item=... targets xN`)
- `TRANSFER`: active transfer `{giver}->{receiver} {count}x {item_id}` when present
- `PARENT`: immediate parent stage objective + completion check
- `PLAYER`: `id`, `ready`, `can_act`, `island`, `activity`, `held`, `closest`
- `HOTBAR`: `item_id:count` list
- `INV`: top 24 non-zero held counts from `facts.held_counts(observation)`
- `HELD_USE`: `action`, `item`, `placement` when `state.held_use.available` is true
- `WORLD`: `money`, `tokens`, `islands`, non-zero `stations` (`object_count`)
- `FARM`: non-zero `tiles_tilled`, `tiles_watered`, `crops_planted`, `crops_watered`, `crops_harvestable`
- `WINDOWS`, `TEXT_SEQ`, `UI_TEXT`: open window metadata, active dialogue pagination, up to 12 non-actionable UI labels
- `XFER_GIVE`: active `transfer_give` context when giving items
- `TEAM`: teammate location, `in_range`, and held item from `team_context` in multiplayer runs
- `RECENT`: last 5 settled entries from `short_window` (`verb target->status/effect/code`)

Excluded from state: `bindings`, `items` catalog, `viewport`, `facts.definitions` prose, `knowledge_pages`, and pixel rects.

### Candidate list (`build_candidates(context)`)
Derived from `options.action_groups(context)` with unwindowed background HUD UI skipped while `player_can_act == true` and `activity == "idle_or_walking"`. `needs_instructions` is excluded (escalation comes from confidence/margin, never a candidate).

Each candidate is a `CandidateAction`:

| Field | Type | Semantics |
| --- | --- | --- |
| `key` | `str` | Unique deterministic canonical key (no transient entity UUIDs) |
| `verb` | `str` | `use_tile`, `use_on`, `interact`, `move_to`, `ui_click`, `ui_scroll`, `ui_text`, `ui_drag`, `select`, `input`, `wait`, or game-profile verb |
| `target_kind` | `str` | `tile`, `crop`, `resource`, `ground_item`, `npc`, `player`, `zone`, `ui`, `hotbar`, `input`, `wait`, or station/object kind |
| `exact_target` | `bool` | `False` when the engine chooses the nearest valid concrete tile/entity afterwards; `True` for exact targets (NPCs, shop items, recipes, UI controls, specific stations/zones/teammates, hotbar `select`, inputs, waits) |
| `text` | `str` | Compact text rendered into `[OPT] <text>` for scoring |
| `params` | `dict` | Semantic non-UUID parameters (`action`, `item_id`, `plant_id`, `scene`, `panel`, `node`, `label`, `button`, `direction`, `text_source`, `name`, `role`, `seconds`, `destination_kind`, `destination_label`) |
| `blocked` | `list[str]` | Bridge blocker reasons if currently unavailable |
| `count` | `int` | Number of matching visible instances collapsed into this action-level candidate |

Canonicalization rules:
- `use_tile`: `key = use_tile:<action>:<item_id>`, `exact_target = False`.
- `input` on a hotbar slot (`slot_1`..`slot_9` holding `item_id`): canonicalized as `verb = "select"`, `key = select:<item_id>`, `exact_target = True`.
- `input` (non-hotbar): `key = input:<name>[:batch]`, `exact_target = True`.
- `ui_click` / `ui_scroll` / `ui_text` / `ui_drag`: keyed by normalized `situation.node(entity)` (Godot `@Control@123` suffixes stripped) + `panel` + `item_id` + button/direction/`text_source`, `exact_target = True`.
- World targets (`use_on`, `interact`, `move_to`, etc.): keyed by semantic `(verb, target_kind, npc_name/player_id/scene/plant_id/item_id/dropped_by/label/tool_required/destination)`. Generic repeatable targets (`crop`, `resource`, `ground_item`, `bush`, `tree`, `sapling`, `rock`) collapse across instances with `exact_target = False`; NPCs, players, zones, and named stations/containers keep `exact_target = True`.

### Single-pass prompt & span alignment (`render_turn_prompt` + `encode_turn`)
```text
[STATE]
<render_state_text(state)>
[CANDIDATES]
[OPT] <candidates[0].text>
[OPT] <candidates[1].text>
...
```
- Tokenized with `Qwen/Qwen3.5-0.8B` tokenizer (`max_length = 2048`, `return_offsets_mapping=True`).
- If a turn exceeds `max_length`, `[STATE]` is trimmed first so every candidate span fits intact.
- Each candidate `i` maps to its exact token span `[tok_start_i, tok_end_i)`.

## 3. Exact Model & Output Contract

- **Backbone**: Clean `Qwen/Qwen3.5-0.8B` text backbone (`_extract_text_backbone(AutoModel.from_pretrained(...))`, `hidden_size = 1024`), optionally with LoRA adapters (`adapter/`), run in a single non-generative forward pass (`use_cache=False`, zero autoregressive decoding).
- **Scoring head**: Mean-pool `last_hidden_state[tok_start_i:tok_end_i]` -> `LayerNorm(1024) -> Linear(1024, 256) -> GELU -> Linear(256, 1)` -> logit `z_i`.
- **Calibrated probabilities**: `p = softmax(z / T)` using validation-fitted scalar `T = calibration["temperature"]`.
- **Confidence & winner margin**:
  - `p_max = max(p)`, `margin = p_(1) - p_(2)` (or `1.0` if `C == 1`).
  - Chance-normalized confidence: `confidence = max(0.0, (p_max - 1/C) / (1 - 1/C))` for `C > 1` (matches `ashad/actor/picker/jev.py`).
- **Output payload**:
```json
{
  "chosen_index": 4,
  "chosen_key": "use_tile:till:worn_hoe",
  "chosen_verb": "use_tile",
  "probabilities": [0.01, 0.02, 0.01, 0.03, 0.89, 0.04],
  "top_prob": 0.89,
  "margin": 0.85,
  "confidence": 0.868,
  "norm_entropy": 0.241,
  "escalate": false,
  "escalation_reason": ""
}
```
- **Escalation rule**:
  - `escalate = True`, `escalation_reason = "no_options"` if `len(candidates) == 0`.
  - `escalate = True`, `escalation_reason = "low_confidence"` if `confidence < calibration["confidence_threshold"]`.
  - `escalate = True`, `escalation_reason = "no_clear_winner"` if `margin < calibration["min_margin"]`.
  - `escalate = True` if `resolve_candidate_to_action` finds no legal concrete target.

## 4. Concrete Target Resolution

Once Model 2 selects `chosen_key`, `resolve_candidate_to_action(chosen_key, context)` maps it back to a live `(group, action)` from `options.action_groups(context)`:
- Filters out concrete `(verb, target_id)` pairs that failed with `no_path` in `short_window` whenever another valid concrete target matches the same `chosen_key`.
- For `exact_target == False` (`use_tile`, grouped `use_on`, batch `interact`), worker world skills (`worker/world_skills.py`) choose the nearest reachable valid tile or entity at execution time.
- For `exact_target == True` (NPC, shop slot, recipe slot, UI button, station, zone, teammate, hotbar item), the matching concrete `target_id` / `input` is executed directly.

## 5. Checkpoint Layout & Resource Budget (RTX 5070 12 GB)

Checkpoint directory layout (`models/model2/<checkpoint>/`):
- `scorer_config.json`: `base_model`, `max_length`, `hidden_size`, `head_hidden_dim`, `dropout`, `use_lora`, `lora_r`, `lora_alpha`
- `calibration.json`: `temperature`, `confidence_threshold`, `min_margin`, `target_precision`, `val_selective_accuracy`, `val_escalation_rate`
- `scoring_head.pt`: `CandidateScoringHead` weights (`float32`, ~1 MB)
- `adapter/` (LoRA) or `backbone/` (full fine-tune)
- `tokenizer/`: Qwen3.5-0.8B tokenizer files

Resource footprint alongside Agronauts on a 12 GB RTX 5070:
- `Qwen/Qwen3.5-0.8B` text backbone in `bf16`: ~1.6 GB VRAM (weights + buffers); single-pass batch-1 inference at <= 2048 tokens requires < 0.3 GB activation VRAM (~1.9 GB total), leaving > 10 GB for the game and Model 1.

## 6. Run Logging (`model2_turns.jsonl`) & Gym Sync

ASHAD's isolated `ashad/logger/` writes one self-contained `model2_turns.jsonl` per run folder (`docs/run-logs.md` in ASHAD):
- **`model2_turn`**: emitted immediately before execution for every pick from every source (`jev`, `cloud`, `compiler`, `chain`, `stage_cache`, `coordinator`, `model2`) with `seq`, `run_id`, `turn`, `player_id`, `goal_id`, `stage_id`, `observation_id`, `in_world`, `source`, `model`, `plan_source`, `decision_seq`, `state`, `state_text`, `candidates` (matching `CandidateAction`), `chosen_key`, `chosen_index`, `action`, `confidence`, `margin`, `latency_ms`, and optional `chain`.
- **`model2_outcome`**: linked by `turn_seq == seq` as soon as the action or wait settles, with `status`, `effect`, `no_effect`, `error_code`, `world_progressed`, `ui_progressed`, `goal_progressed`, `spatial_progressed`, `progressed`, `latency_ms`, `after_observation_id`, and optional chain results (`completed_steps`, `step_results`).
- `gym/model2/build_dataset.py` reads only `model2_turns.jsonl`, joins each turn to its outcome on `turn_seq == seq`, trains on `in_world == true` only, records `source` and `plan_source` on every `DecisionRow`, reports a `by_source` breakdown in `stats.json`, and keeps the idle wait / `no_effect` / failed / stuck-repeat / blind-move-loop filters and causal outcome-based negatives.
- When Model 2 decides or escalates in `ashad/actor/engine.py`, log `decision_selected` / `decision_routed` (`source="model2"`, `model=base_model`, `confidence`, `margin`, `latency_ms`) and emit `RunLogger.model2_turn` + `RunLogger.model2_outcome` so Model 2 runs feed cleanly back into `model2_turns.jsonl`.
- Re-sync `vendor/logger/model2.py`, `vendor/actor/picker/options.py`, `vendor/actor/picker/situation.py`, `vendor/actor/timescale.py`, `vendor/controls_cache.py`, `vendor/facts.py`, `vendor/adapter/contract.py`, and `vendor/ASHAD_COMMIT` whenever those ASHAD modules change.
