"""Unit and integration tests for Model 1 stratified row-level export and training loaders."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from gym.agronauts_catalog import load_agronauts_world
from gym.check import EXPECTED_GOAL_FAMILIES
from gym.export_dataset import (
    _allocate_val_counts,
    _load_and_qualify_batches,
    _stratified_row_split,
    export_dataset,
)
from gym.review_csv import read_jsonl, resolve_jsonl_path, write_jsonl
from gym.schema import ESCALATE_TOKEN, snapshot_dedup_key

REPO_ROOT = Path(__file__).resolve().parents[1]
V2_DATASET_DIR = REPO_ROOT / "datasets/model1/v2_colab_ready"
NOTEBOOK_PATH = REPO_ROOT / "model1_brain_planner_colab.ipynb"
TRAIN_SCRIPT_PATH = REPO_ROOT / "gym/train_model1.py"


def _sample_snapshot(goal: str, *, mode: str = "solo") -> dict:
    players = [
        {
            "id": "player-1",
            "name": "Player 1",
            "island": "0,0",
            "selected_item": "hatchet",
            "hotbar": ["hatchet", "mattock", "worn_hoe", "watering_plate"],
            "inventory": {"hatchet": 1, "mattock": 1, "worn_hoe": 1, "watering_plate": 1},
            "in_range_players": [],
        }
    ]
    if mode == "team":
        players.append(
            {
                "id": "player-2",
                "name": "Player 2",
                "island": "0,0",
                "selected_item": "hatchet",
                "hotbar": ["hatchet", "mattock", "worn_hoe", "watering_plate"],
                "inventory": {"hatchet": 1, "mattock": 1, "worn_hoe": 1, "watering_plate": 1},
                "in_range_players": [],
            }
        )
    return {
        "goal": goal,
        "player_count": len(players),
        "mode": mode,
        "players": players,
        "world": {
            "money": 0,
            "island_tokens": 0,
            "unlocked_islands": ["0,0"],
            "unlocked_recipes": [],
            "completed_quests": [],
            "placed_stations": {"rocket_ship": 1, "moar_npc": 1, "moar_station": 1},
            "farm": {
                "tiles_tilled": 0,
                "tiles_watered": 0,
                "tiles_dry": {},
                "tiles_unplanted": {},
                "crops_planted": {},
                "crops_watered": {},
                "crops_harvestable": {},
            },
            "containers": {},
            "gates": {},
        },
        "resource_map": {},
    }


def _escalate_row(row_id: str, category: str, goal: str, *, mode: str = "solo", seed: int | None = None) -> dict:
    row = {
        "id": row_id,
        "category": category,
        "family": f"{category}:test",
        "expect_escalate": True,
        "snapshot": _sample_snapshot(goal, mode=mode),
        "plan": ESCALATE_TOKEN,
        "schema_check": {"ok": True, "errors": [], "hallucinated_ids": []},
        "judge_check": {"ok": True, "verdict": "pass", "defects": []},
    }
    if seed is not None:
        row["seed"] = seed
    return row


def _invalid_craft_row(row_id: str) -> dict:
    snap = _sample_snapshot("Craft 1 bridge", mode="solo")
    snap["world"]["placed_stations"]["crafter"] = 1
    snap["players"][0]["inventory"]["twig"] = 4
    snap["resource_map"] = {"fillow_tree": {"0,0": 4}}
    bundle = {
        "goal_spec": {
            "summary": "Craft 1 bridge",
            "predicates": [
                {
                    "id": "p_bridge",
                    "scope": "player",
                    "player": "player-1",
                    "fact": "item_count",
                    "args": [{"name": "item_id", "value": "bridge"}],
                    "op": ">=",
                    "value": 1,
                    "description": "Hold 1 bridge",
                }
            ],
            "transfers": [],
        },
        "task_plan": {
            "mode": "plan",
            "reason": "Craft bridge",
            "add_tasks": [
                {
                    "id": "task_craft_bridge",
                    "objective": "Craft 1 bridge",
                    "station_key": "crafter",
                    "completion": {
                        "fact": "item_count",
                        "args": [{"name": "item_id", "value": "bridge"}],
                        "op": ">=",
                        "value": 1,
                        "description": "1 bridge",
                    },
                }
            ],
        },
        "stage_plans": {
            "task_craft_bridge": {
                "mode": "subgoals",
                "reason": "Use invalid label=Craft selector",
                "subgoals": [
                    {
                        "key": "craft",
                        "parent_key": "",
                        "objective": "Craft bridge",
                        "actionable": True,
                        "route": "",
                        "required": True,
                        "completion": {
                            "fact": "item_count",
                            "args": [{"name": "item_id", "value": "bridge"}],
                            "op": ">=",
                            "value": 1,
                            "description": "1 bridge",
                        },
                        "steps": [
                            {
                                "control": "ui_click",
                                "item": "",
                                "count": 1,
                                "parameters": [{"name": "button", "value": "left"}],
                                "targets": "kind=ui item_id=bridge panel=recipes",
                                "value": "",
                            },
                            {
                                "control": "ui_click",
                                "item": "",
                                "count": 1,
                                "parameters": [{"name": "button", "value": "left"}],
                                "targets": "kind=ui label=Craft",
                                "value": "",
                            },
                        ],
                    }
                ],
            }
        },
    }
    return {
        "id": row_id,
        "category": "craft",
        "family": "craft:bridge",
        "expect_escalate": False,
        "snapshot": snap,
        "plan": bundle,
        "schema_check": {"ok": True, "errors": [], "hallucinated_ids": []},
        "judge_check": {"ok": True, "verdict": "pass", "defects": []},
    }


def test_allocate_val_counts_hits_ratio_and_covers_all_strata() -> None:
    sizes = {
        ("build", "solo"): 100,
        ("build", "team"): 50,
        ("mill", "solo"): 20,
        ("mill", "team"): 10,
        ("shop", "solo"): 1,  # singleton stays in train
    }
    alloc = _allocate_val_counts(sizes, 0.15)
    assert alloc[("shop", "solo")] == 0
    for key, n in sizes.items():
        if n >= 2:
            assert 1 <= alloc[key] <= n - 1
    assert sum(alloc.values()) == round(sum(sizes.values()) * 0.15)


def test_stratified_row_split_is_deterministic_and_covers_families() -> None:
    items = []
    idx = 0
    for cat in sorted(EXPECTED_GOAL_FAMILIES):
        modes = ("team",) if cat == "multiplayer_transfer" else ("solo", "team")
        for mode in modes:
            for k in range(10):
                idx += 1
                row = _escalate_row(f"s42_scn_{idx:05d}", cat, f"Goal {cat} {mode} #{k}", mode=mode)
                items.append((row, {"id": row["id"]}))

    train_a, val_a = _stratified_row_split(items, val_ratio=0.15, seed=42)
    train_b, val_b = _stratified_row_split(items, val_ratio=0.15, seed=42)
    assert [r["id"] for r, _ in train_a] == [r["id"] for r, _ in train_b]
    assert [r["id"] for r, _ in val_a] == [r["id"] for r, _ in val_b]

    assert len(val_a) == round(len(items) * 0.15)
    assert {r["category"] for r, _ in val_a} == EXPECTED_GOAL_FAMILIES
    assert {r["snapshot"]["mode"] for r, _ in val_a} == {"solo", "team"}
    assert not ({r["id"] for r, _ in train_a} & {r["id"] for r, _ in val_a})


def test_load_and_qualify_batches_disambiguates_precombined_and_seeded_files(tmp_path: Path) -> None:
    precombined = tmp_path / "rejudged-judged.jsonl.gz"
    write_jsonl(
        precombined,
        [
            _escalate_row("scn_00001", "gather", "Run1 A"),
            _escalate_row("scn_00002", "craft", "Run1 B"),
            _escalate_row("scn_00001", "farm", "Run2 A"),
            _escalate_row("scn_00001", "shop", "Run3 A"),
        ],
    )
    seed300 = tmp_path / "seed300-judged.jsonl.gz"
    write_jsonl(seed300, [_escalate_row("scn_00001", "mill", "Seed300 A")])
    seed400 = tmp_path / "seed400-judged.jsonl.gz"
    write_jsonl(seed400, [_escalate_row("s400_scn_00001", "build", "Seed400 A", seed=400)])

    loaded = _load_and_qualify_batches([precombined, seed300, seed400])
    ids = [r["id"] for r in loaded]
    assert ids == [
        "b1_p1_scn_00001",
        "b1_p1_scn_00002",
        "b1_p2_scn_00001",
        "b1_p3_scn_00001",
        "s300_scn_00001",
        "s400_scn_00001",
    ]
    assert len(set(ids)) == len(ids)


def test_export_dataset_dedupes_revalidates_and_gzips_large_outputs(tmp_path: Path) -> None:
    world = load_agronauts_world()
    batch1 = tmp_path / "seed100-judged.jsonl"
    batch2 = tmp_path / "seed200-judged.jsonl"

    rows1 = [
        _escalate_row("scn_00001", "gather", "Gather diamond ore", mode="solo"),
        _escalate_row("scn_00002", "gather", "Gather copper ore", mode="team"),
        _escalate_row("scn_00003", "craft", "Craft iron sword", mode="solo"),
        _escalate_row("scn_00004", "craft", "Craft steel axe", mode="team"),
        _invalid_craft_row("scn_00005"),  # fails Gate 1 revalidation
    ]
    # Duplicate snapshot+goal with different whitespace/casing should be dropped
    dup_row = copy.deepcopy(rows1[0])
    dup_row["id"] = "scn_00001"
    dup_row["snapshot"]["goal"] = "  GATHER   diamond ore "
    rows2 = [
        dup_row,
        _escalate_row("scn_00002", "gather", "Gather titanium ore", mode="solo"),
        _escalate_row("scn_00003", "gather", "Gather ruby ore", mode="team"),
        _escalate_row("scn_00004", "craft", "Craft emerald ring", mode="solo"),
        _escalate_row("scn_00005", "craft", "Craft obsidian shield", mode="team"),
    ]
    write_jsonl(batch1, rows1)
    write_jsonl(batch2, rows2)

    out_dir = tmp_path / "export"
    out_dir.mkdir()
    # Create stale uncompressed train.jsonl and train.jsonl.txt to verify cleanup when gzip threshold triggers
    (out_dir / "train.jsonl").write_text('{"stale": true}\n', encoding="utf-8")
    (out_dir / "train.jsonl.txt").write_text('{"stale_txt": true}\n', encoding="utf-8")

    stats = export_dataset(
        [batch1, batch2],
        out_dir,
        world,
        val_ratio=0.25,
        seed=42,
        gzip_threshold_bytes=100,
    )

    assert stats["split_strategy"] == "stratified_row"
    assert stats["train_val_snapshot_overlap"] == 0
    assert stats["skipped"]["duplicate_snapshot"] == 1
    assert stats["skipped"]["failed_final_revalidation"] == 1
    assert len(stats["duplicates_removed"]) == 1
    assert stats["duplicates_removed"][0]["dropped_id"] == "s200_scn_00001"
    assert stats["duplicates_removed"][0]["kept_id"] == "s100_scn_00001"
    assert len(stats["dropped_gate1_rows"]) == 1
    assert stats["dropped_gate1_rows"][0]["id"] == "s100_scn_00005"

    # Large outputs written as .jsonl.gz and stale .jsonl / .jsonl.txt deleted
    assert not (out_dir / "train.jsonl").exists()
    assert not (out_dir / "train.jsonl.txt").exists()
    assert (out_dir / "train.jsonl.gz").is_file()
    assert (out_dir / "val.jsonl.gz").is_file()
    assert (out_dir / "val_meta.jsonl.gz").is_file()
    assert (out_dir / "judged.jsonl.gz").is_file()
    assert resolve_jsonl_path(out_dir / "train.jsonl") == out_dir / "train.jsonl.gz"

    train_loaded = read_jsonl(out_dir / "train.jsonl")
    val_loaded = read_jsonl(out_dir / "val.jsonl")
    assert len(train_loaded) == stats["train"]["rows"]
    assert len(val_loaded) == stats["val"]["rows"]
    assert len(train_loaded) + len(val_loaded) == 8


def _exec_loader_helpers(source: str) -> dict:
    ns: dict = {
        "__builtins__": __builtins__,
        "ESCALATE_TOKEN": ESCALATE_TOKEN,
        "REQUIRED_BUNDLE_KEYS": ("goal_spec", "task_plan", "stage_plans"),
        "REQUIRED_SNAPSHOT_KEYS": ("goal", "player_count", "mode", "players", "world", "resource_map"),
    }
    exec("import gzip, json\nfrom collections import Counter\nfrom pathlib import Path\n", ns)
    exec(source, ns)
    return ns


def test_colab_notebook_and_train_script_load_v2_dataset_cleanly() -> None:
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    cell2_src = "".join(next(c["source"] for c in nb["cells"] if c.get("id") == "cell-2-config"))
    cell3_src = "".join(next(c["source"] for c in nb["cells"] if c.get("id") == "cell-3-inspect"))

    assert "MAX_SEQ_LENGTH = 18432" in cell2_src
    assert "MAX_SEQ_LENGTH = 18432" in TRAIN_SCRIPT_PATH.read_text(encoding="utf-8")

    # Extract resolver + reader + format validator definitions from notebook cells and run against v2_colab_ready
    resolver_src = cell2_src[cell2_src.index("def resolve_jsonl_path"):cell2_src.index("\nTRAIN_PATH =")]
    inspect_src = cell3_src[cell3_src.index("def read_jsonl"):cell3_src.index("\ntrain_rows =")]
    ns = _exec_loader_helpers(resolver_src + "\n\n" + inspect_src)

    train_path = ns["resolve_jsonl_path"](V2_DATASET_DIR / "train.jsonl")
    val_path = ns["resolve_jsonl_path"](V2_DATASET_DIR / "val.jsonl")
    assert train_path.is_file()
    assert val_path.is_file()
    assert train_path.name == "train.jsonl.gz"

    train_rows = ns["read_jsonl"](train_path)
    val_rows = ns["read_jsonl"](val_path)
    train_report = ns["inspect_split"]("train", train_rows)
    val_report = ns["inspect_split"]("val", val_rows)

    assert train_report["invalid"] == 0
    assert val_report["invalid"] == 0
    assert train_report["rows"] > 0 and val_report["rows"] > 0

    train_keys = {snapshot_dedup_key(json.loads(r["messages"][1]["content"])) for r in train_rows}
    val_keys = {snapshot_dedup_key(json.loads(r["messages"][1]["content"])) for r in val_rows}
    assert not (train_keys & val_keys)
