"""Prepare a Model 1 batch directory for safe Google Drive upload.

Drive upload rules (see GEMINI.md):
  - Every JSONL file over 7 MB (7,000,000 bytes) is gzipped as `<name>.jsonl.gz` (mime `application/gzip`).
  - Every other JSONL file is staged as `<name>.jsonl.txt` (mime `application/octet-stream`).
  - Non-JSONL files (`review_accepted.csv`, `stats.json`) keep their exact filename (mime `application/octet-stream`).
  - Never upload with `text/plain`, `text/csv`, or Google Docs/Sheets conversion.
"""
from __future__ import annotations

import argparse
import gzip
from pathlib import Path
import shutil
from typing import Any

from .review_csv import resolve_jsonl_path, write_json

GZIP_THRESHOLD_BYTES = 7_000_000
SHARD_TARGET_BYTES = 8_500_000
DRIVE_MAX_BYTES = 10_000_000

JSONL_CHECKLIST: tuple[str, ...] = ("scenarios", "plans", "judged", "train", "val", "val_meta")
PLAIN_CHECKLIST: tuple[str, ...] = ("review_accepted.csv", "stats.json")
EXPORT_FIRST_STEMS = frozenset({"train", "val", "val_meta", "review_accepted.csv", "stats.json"})


def _find_jsonl(stem: str, search_dirs: list[Path]) -> Path | None:
    for directory in search_dirs:
        candidate = resolve_jsonl_path(directory / f"{stem}.jsonl")
        if candidate.is_file():
            return candidate
    return None


def _find_plain(filename: str, search_dirs: list[Path]) -> Path | None:
    for directory in search_dirs:
        candidate = directory / filename
        if candidate.is_file():
            return candidate
    return None


def _read_uncompressed_bytes(path: Path) -> bytes:
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as fh:
            return fh.read()
    return path.read_bytes()


def _write_gzip_bytes(dest: Path, raw: bytes) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as raw_fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, compresslevel=9, mtime=0) as gz:
            gz.write(raw)
    return dest.stat().st_size


def _write_sharded_gzip(
    out_dir: Path,
    base_name: str,
    ext: str,
    raw: bytes,
    *,
    preserve_header: bool = False,
    target_bytes: int = SHARD_TARGET_BYTES,
) -> list[tuple[Path, int]]:
    """Split newline-delimited raw bytes into numbered `<base_name>.partNN.<ext>.gz` shards under target_bytes."""
    lines = raw.splitlines(keepends=True)
    header = lines[0] if (preserve_header and lines) else b""
    body = lines[1:] if (preserve_header and lines) else lines
    shards: list[tuple[Path, int]] = []
    # Estimate chunk lines from overall compressed size so we minimize re-compressions
    probe = out_dir / f"{base_name}.part01.{ext}.gz"
    total_gz = _write_gzip_bytes(probe, raw)
    if total_gz <= target_bytes:
        return [(probe, total_gz)]
    n_parts = max(2, (total_gz // (target_bytes - 400_000)) + 1)
    chunk_size = max(1, (len(body) + n_parts - 1) // n_parts)
    probe.unlink(missing_ok=True)
    idx = 0
    part_no = 1
    while idx < len(body):
        take = min(chunk_size, len(body) - idx)
        while True:
            chunk = (header if (preserve_header and part_no == 1) else b"") + b"".join(body[idx : idx + take])
            dest = out_dir / f"{base_name}.part{part_no:02d}.{ext}.gz"
            sz = _write_gzip_bytes(dest, chunk)
            if sz <= target_bytes or take <= 1:
                shards.append((dest, sz))
                break
            take = max(1, int(take * target_bytes / max(sz, 1) * 0.92))
        idx += take
        part_no += 1
    return shards


def pack_batch_for_upload(
    batch_dir: Path,
    *,
    export_dir: Path | None = None,
    output_dir: Path | None = None,
    threshold_bytes: int = GZIP_THRESHOLD_BYTES,
) -> dict[str, Any]:
    """Stage all fixed checklist files into `output_dir` with exact Drive filenames, <9MB sharding, and MIME types."""
    out_dir = output_dir or (batch_dir / "upload")
    out_dir.mkdir(parents=True, exist_ok=True)

    batch_first = [batch_dir] + ([export_dir] if export_dir else [])
    export_first = ([export_dir] if export_dir else []) + [batch_dir]

    files: list[dict[str, Any]] = []
    missing: list[str] = []
    over_cap: list[str] = []

    for stem in JSONL_CHECKLIST:
        dirs = export_first if stem in EXPORT_FIRST_STEMS else batch_first
        src = _find_jsonl(stem, dirs)
        if src is None:
            missing.append(stem)
            continue
        raw = _read_uncompressed_bytes(src)
        raw_size = len(raw)
        if raw_size > threshold_bytes:
            dest = out_dir / f"{stem}.jsonl.gz"
            stale = out_dir / f"{stem}.jsonl.txt"
            packed_size = _write_gzip_bytes(dest, raw)
            if stale.is_file() and stale.resolve() != src.resolve():
                stale.unlink()
            if packed_size > SHARD_TARGET_BYTES:
                dest.unlink(missing_ok=True)
                for shard_path, shard_sz in _write_sharded_gzip(out_dir, stem, "jsonl", raw):
                    exceeds = shard_sz > DRIVE_MAX_BYTES
                    if exceeds:
                        over_cap.append(shard_path.name)
                    files.append({
                        "artifact": stem,
                        "source": str(src),
                        "upload_name": shard_path.name,
                        "output_path": str(shard_path),
                        "raw_bytes": raw_size,
                        "upload_bytes": shard_sz,
                        "mime_type": "application/gzip",
                        "over_drive_cap": exceeds,
                    })
                continue
            mime = "application/gzip"
        else:
            dest = out_dir / f"{stem}.jsonl.txt"
            stale = out_dir / f"{stem}.jsonl.gz"
            dest.write_bytes(raw)
            packed_size = raw_size
            mime = "application/octet-stream"
            if stale.is_file() and stale.resolve() != src.resolve():
                stale.unlink()
        exceeds = packed_size > DRIVE_MAX_BYTES
        if exceeds:
            over_cap.append(dest.name)
        files.append({
            "artifact": stem,
            "source": str(src),
            "upload_name": dest.name,
            "output_path": str(dest),
            "raw_bytes": raw_size,
            "upload_bytes": packed_size,
            "mime_type": mime,
            "over_drive_cap": exceeds,
        })

    for filename in PLAIN_CHECKLIST:
        dirs = export_first if filename in EXPORT_FIRST_STEMS else batch_first
        src = _find_plain(filename, dirs)
        if src is None:
            missing.append(filename)
            continue
        raw = src.read_bytes()
        if len(raw) > DRIVE_MAX_BYTES and filename.endswith(".csv"):
            base_name = filename[:-4]
            for shard_path, shard_sz in _write_sharded_gzip(out_dir, base_name, "csv", raw, preserve_header=True):
                exceeds = shard_sz > DRIVE_MAX_BYTES
                if exceeds:
                    over_cap.append(shard_path.name)
                files.append({
                    "artifact": filename,
                    "source": str(src),
                    "upload_name": shard_path.name,
                    "output_path": str(shard_path),
                    "raw_bytes": len(raw),
                    "upload_bytes": shard_sz,
                    "mime_type": "application/gzip",
                    "over_drive_cap": exceeds,
                })
            continue
        dest = out_dir / filename
        if src.resolve() != dest.resolve():
            shutil.copy2(src, dest)
        packed_size = dest.stat().st_size
        exceeds = packed_size > DRIVE_MAX_BYTES
        if exceeds:
            over_cap.append(dest.name)
        files.append({
            "artifact": filename,
            "source": str(src),
            "upload_name": dest.name,
            "output_path": str(dest),
            "raw_bytes": packed_size,
            "upload_bytes": packed_size,
            "mime_type": "application/octet-stream",
            "over_drive_cap": exceeds,
        })

    manifest = {
        "batch_dir": str(batch_dir),
        "export_dir": str(export_dir) if export_dir else None,
        "output_dir": str(out_dir),
        "threshold_bytes": threshold_bytes,
        "drive_max_bytes": DRIVE_MAX_BYTES,
        "files": files,
        "missing": missing,
        "over_drive_cap": over_cap,
    }
    write_json(out_dir / "upload_manifest.json", manifest)
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch-dir", type=Path, required=True, help="Batch directory containing scenarios/plans/judged (and optionally exports).")
    p.add_argument("--export-dir", type=Path, default=None, help="Optional export directory containing train/val/val_meta/review_accepted.csv/stats.json.")
    p.add_argument("--output-dir", type=Path, default=None, help="Output staging directory (default: <batch-dir>/upload).")
    p.add_argument("--threshold-bytes", type=int, default=GZIP_THRESHOLD_BYTES, help=f"Gzip JSONL files larger than this many bytes (default: {GZIP_THRESHOLD_BYTES}).")
    p.add_argument("--strict", action="store_true", help="Exit non-zero if any checklist file is missing or exceeds 10,000,000 bytes.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    manifest = pack_batch_for_upload(
        args.batch_dir,
        export_dir=args.export_dir,
        output_dir=args.output_dir,
        threshold_bytes=args.threshold_bytes,
    )
    print(f"Drive upload staging -> {manifest['output_dir']}")
    for entry in manifest["files"]:
        status = "OVER_10MB_CAP" if entry["over_drive_cap"] else "READY"
        mb = entry["upload_bytes"] / 1_000_000
        print(
            f"  [{status:13s}] {entry['upload_name']:24s} "
            f"{entry['upload_bytes']:>10,d} B ({mb:5.2f} MB)  mime={entry['mime_type']}"
        )
    for name in manifest["missing"]:
        print(f"  [{'MISSING':13s}] {name}")
    if args.strict and (manifest["missing"] or manifest["over_drive_cap"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
