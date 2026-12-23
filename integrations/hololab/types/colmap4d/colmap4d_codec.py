"""HoloLab Type Pack codec for canonical colmap4d (v2 format, 4-table & 5-table).

As of colmap4d@0.5.0, ``colmap4d`` canonically validates ``colmap4d.v2`` models
including optional 5th table ``sensors`` (physical camera-station identity,
magic ``C4V2SEN\\x00``) and custom safe relative table paths declared in
``manifest.json["tables"]``.

Legacy v1 directories (``sparse/0`` + ``points_t.bin``) are NOT accepted as
canonical v2 models; convert them explicitly via ``col4d/colmap4d-v1-to-v2``
(wrapping ``colmap4d.v2.import_v1_dir_to_v2``).
"""

from __future__ import annotations

import json
import shutil
import struct
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from hololab.typed_values import Colmap4D, RunContext

_FILE_HEADER = struct.Struct("<8sHHIQQQQQQ")
_REQUIRED_TABLES = ("cameras", "images", "points3D", "tracks")
_OPTIONAL_TABLES = ("sensors",)
_TABLE_MAGICS = {
    "cameras": b"C4V2CAM\x00",
    "images": b"C4V2IMG\x00",
    "points3D": b"C4V2P3D\x00",
    "tracks": b"C4V2TRK\x00",
    "sensors": b"C4V2SEN\x00",
}


def _looks_like_legacy_v1(root: Path) -> bool:
    for cand in (root / "sparse" / "0", root / "sparse", root):
        if any(
            (cand / f"{stem}.{ext}").is_file()
            for stem in ("cameras", "images", "points3D")
            for ext in ("bin", "txt")
        ):
            return True
    return False


def _resolve_safe_relpath(root: Path, rel: object, *, label: str) -> tuple[str, Path]:
    if not isinstance(rel, str) or not rel or rel.startswith("/") or "\\" in rel or "\x00" in rel:
        raise ValueError(f"Invalid relative path for {label}: {rel!r}")
    posix = PurePosixPath(rel)
    if posix.is_absolute() or any(part in ("", ".", "..") for part in posix.parts):
        raise ValueError(f"Unsafe relative path for {label}: {rel!r}")
    norm = posix.as_posix()
    if norm == "manifest.json":
        raise ValueError(f"{label} cannot collide with 'manifest.json'")
    cur = root
    for part in posix.parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"Symlink not allowed in {label}: {cur}")
    try:
        cur.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"{label} escapes model directory: {rel!r}") from exc
    return norm, cur


def _resolve_manifest_tables(root: Path, manifest: dict) -> dict[str, Path]:
    tables = manifest.get("tables")
    if not isinstance(tables, dict):
        raise ValueError(f"colmap4d manifest.json missing valid 'tables' object: {root}")
    keys = set(tables.keys())
    required = set(_REQUIRED_TABLES)
    allowed = required | set(_OPTIONAL_TABLES)
    missing = required - keys
    unknown = keys - allowed
    if missing or unknown:
        raise ValueError(
            f"colmap4d manifest.tables must declare required {sorted(required)} and optional "
            f"{sorted(_OPTIONAL_TABLES)} only; missing={sorted(missing)}, unknown={sorted(unknown)}"
        )
    resolved: dict[str, Path] = {}
    seen_norms: set[str] = set()
    for name, rel in tables.items():
        norm, target = _resolve_safe_relpath(root, rel, label=f"manifest.tables[{name!r}]")
        if norm in seen_norms:
            raise ValueError(f"colmap4d manifest.tables has duplicate table path {norm!r}")
        seen_norms.add(norm)
        resolved[name] = target
    return resolved


@dataclass(frozen=True)
class Colmap4DModel(Colmap4D):
    """Canonical ``colmap4d`` (v2) HoloLab typed value."""

    @classmethod
    def read(cls, path: Path, *, spec, io: RunContext) -> Colmap4DModel:
        del spec, io
        return cls(path)

    def validate(self, *, spec) -> None:
        del spec
        root = self.root
        if not root.is_dir():
            raise ValueError(f"colmap4d path is not a directory: {root}")
        manifest_path = root / "manifest.json"
        if manifest_path.is_symlink():
            raise ValueError(f"colmap4d manifest.json cannot be a symlink: {manifest_path}")
        if not manifest_path.is_file():
            if _looks_like_legacy_v1(root):
                raise ValueError(
                    f"Legacy colmap4d v1 directory detected at {root} (missing manifest.json). "
                    "colmap4d@0.5.0 expects canonical colmap4d.v2; convert legacy v1 runs "
                    "explicitly with col4d/colmap4d-v1-to-v2."
                )
            raise ValueError(f"colmap4d directory missing manifest.json: {root}")
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"colmap4d manifest.json must be a JSON object: {manifest_path}")
        if (
            data.get("format") != "colmap4d.v2"
            or type(data.get("format_version")) is not int
            or data.get("format_version") != 2
        ):
            raise ValueError(
                f"Expected colmap4d.v2 format_version=2, got format={data.get('format')!r} "
                f"version={data.get('format_version')!r}"
            )
        resolved_tables = _resolve_manifest_tables(root, data)
        for table_name, table_path in resolved_tables.items():
            expected_magic = _TABLE_MAGICS[table_name]
            if not table_path.is_file():
                raise ValueError(
                    f"colmap4d directory missing declared table {table_name!r} at {table_path}"
                )
            actual_size = table_path.stat().st_size
            with table_path.open("rb") as fh:
                raw = fh.read(_FILE_HEADER.size)
            if len(raw) != _FILE_HEADER.size:
                raise ValueError(f"Truncated colmap4d v2 table header: {table_path}")
            magic, ver, flags, hdr_size, _rec_cnt, _so, _ss, _io, _po, decl_size = (
                _FILE_HEADER.unpack(raw)
            )
            if magic != expected_magic or ver != 2 or flags != 0 or hdr_size != _FILE_HEADER.size:
                raise ValueError(
                    f"Invalid colmap4d v2 header in {table_path}: "
                    f"magic={magic!r}, ver={ver}, flags={flags}, hdr={hdr_size}"
                )
            if decl_size != actual_size:
                raise ValueError(
                    f"colmap4d v2 table size mismatch in {table_path}: "
                    f"actual={actual_size} != header={decl_size}"
                )

    def write(self, path: Path, *, spec, io: RunContext) -> None:
        del io
        self.validate(spec=spec)
        if path.exists():
            raise FileExistsError(f"Destination colmap4d path already exists: {path}")
        shutil.copytree(self.root, path, symlinks=False)
