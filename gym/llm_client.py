"""JSONL hand-off to Gemini subagents."""
import hashlib
import json
from pathlib import Path

from .review_csv import read_jsonl, replace_jsonl_suffix, resolve_jsonl_path, write_json, write_jsonl


def rows_by_id(path: Path) -> dict[str, dict]:
    rows = {}
    for row in read_jsonl(path):
        row_id = row["id"]
        if row_id in rows:
            raise ValueError(f"{path}: duplicate ID {row_id!r}")
        rows[row_id] = row
    return rows


def request_key(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_requests(path: Path, prompt: str, schema: dict, requests: dict[str, dict]) -> None:
    write_json(replace_jsonl_suffix(path, ".instructions.json"), {"system_prompt": prompt, "output_schema": schema})
    write_jsonl(path, (
        {"id": row_id, "request_key": request_key(payload), "payload": payload}
        for row_id, payload in requests.items()
    ))
    print(f"{len(requests)} requests -> {path}")


def read_responses(path: Path, requests: dict[str, dict]) -> dict[str, dict]:
    resolved = resolve_jsonl_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(path)
    rows = rows_by_id(resolved)
    missing = requests.keys() - rows.keys()
    extra = rows.keys() - requests.keys()
    if missing or extra:
        raise ValueError(f"{path}: missing IDs {sorted(missing)}, unexpected IDs {sorted(extra)}")
    for row_id, row in rows.items():
        if row.get("request_key") != request_key(requests[row_id]):
            raise ValueError(f"{path}: response for {row_id!r} belongs to a different request")
    return {row_id: row["response"] for row_id, row in rows.items()}
