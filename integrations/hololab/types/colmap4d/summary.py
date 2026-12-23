"""Stdlib-only HoloLab summary hook for canonical colmap4d (v2, 4/5-table) + legacy v1 detection.

Detects canonical ``colmap4d.v2`` via ``manifest.json`` (honoring custom
``manifest.tables`` paths including optional 5th table ``sensors``) + 64-byte
self-describing table headers without external dependencies. Legacy v1
directories (``sparse/0``) are explicitly labeled ``colmap4d.v1_legacy`` rather
than misrepresented as v2.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path, PurePosixPath

_FILE_HEADER = struct.Struct("<8sHHIQQQQQQ")
_U64 = struct.Struct("<Q")
_TABLE_MAGICS = {
    "cameras": b"C4V2CAM\x00",
    "images": b"C4V2IMG\x00",
    "points3D": b"C4V2P3D\x00",
    "tracks": b"C4V2TRK\x00",
    "sensors": b"C4V2SEN\x00",
}
_V2_MAGIC_SET = frozenset(_TABLE_MAGICS.values())


def _safe_relpath(root: Path, rel: object) -> Path | None:
    if not isinstance(rel, str) or not rel or rel.startswith("/") or "\\" in rel or "\x00" in rel:
        return None
    posix = PurePosixPath(rel)
    if posix.is_absolute() or any(part in ("", ".", "..") for part in posix.parts):
        return None
    cur = root
    for part in posix.parts:
        cur = cur / part
        if cur.is_symlink():
            return None
    try:
        cur.resolve().relative_to(root.resolve())
    except (OSError, ValueError):
        return None
    return cur


def _read_v2_table_count(path: Path, expected_magic: bytes) -> int | None:
    if not path.is_file() or path.is_symlink():
        return None
    try:
        actual_size = path.stat().st_size
        with path.open("rb") as fh:
            raw = fh.read(_FILE_HEADER.size)
        if len(raw) != _FILE_HEADER.size:
            return None
        magic, ver, flags, hdr_size, record_count, _so, _ss, _io, _po, decl_size = (
            _FILE_HEADER.unpack(raw)
        )
        if (
            magic != expected_magic
            or ver != 2
            or flags != 0
            or hdr_size != _FILE_HEADER.size
            or decl_size != actual_size
        ):
            return None
        return int(record_count)
    except OSError:
        return None


def _get_meta(manifest: dict, key: str):
    if key in manifest:
        return manifest[key]
    extra = manifest.get("extra")
    if isinstance(extra, dict) and key in extra:
        return extra[key]
    return None


def _read_v1_bin_count(path: Path) -> int | None:
    if not path.is_file():
        return None
    try:
        with path.open("rb") as fh:
            raw = fh.read(8)
        if len(raw) != 8 or raw in _V2_MAGIC_SET:
            return None
        return int(_U64.unpack(raw)[0])
    except OSError:
        return None


def _summary_v2(path: Path, manifest: dict) -> dict:
    raw_tables = manifest.get("tables")
    tables = raw_tables if isinstance(raw_tables, dict) else {}
    counts: dict[str, int] = {}

    for key in ("cameras", "images", "points3D", "tracks"):
        rel = tables.get(key, f"{key}.bin")
        tpath = _safe_relpath(path, rel)
        if tpath is not None:
            cnt = _read_v2_table_count(tpath, _TABLE_MAGICS[key])
            if cnt is not None:
                counts[key] = cnt

    has_sensors = "sensors" in tables
    sensors_count: int | None = None
    if has_sensors:
        spath = _safe_relpath(path, tables["sensors"])
        if spath is not None:
            sensors_count = _read_v2_table_count(spath, _TABLE_MAGICS["sensors"])

    has_point_maps = (path / "point_maps").is_dir() and any((path / "point_maps").iterdir())
    has_ray_grids = (path / "ray_grids").is_dir() and any((path / "ray_grids").iterdir())
    has_dynamic_masks = (path / "dynamic_masks").is_dir() and any(
        (path / "dynamic_masks").iterdir()
    )

    stitch_meta = _get_meta(manifest, "pi4_segment_stitch")
    track_meta = _get_meta(manifest, "pi4_segment_track")
    seg_meta = _get_meta(manifest, "pi4_window_segment")
    mask_dom = _get_meta(manifest, "dynamic_mask_domain")

    pi4_stage = _get_meta(manifest, "pi4_stage")
    if pi4_stage is None:
        if isinstance(stitch_meta, dict):
            pi4_stage = "stage3_segment_stitch"
        elif isinstance(track_meta, dict):
            pi4_stage = "stage2_segment_track"
        elif isinstance(seg_meta, dict):
            pi4_stage = "stage1_window_segment"

    coord_conv = (
        manifest.get("coordinate_convention")
        or manifest.get("coordinate_frame")
        or "colmap_opencv_rdf"
    )

    fields = {
        "format": "colmap4d.v2",
        "format_version": 2,
        "sensors": sensors_count,
        "has_sensors": has_sensors,
        "cameras": counts.get("cameras", 0),
        "images": counts.get("images", 0),
        "points3D": counts.get("points3D", 0),
        "tracks": counts.get("tracks", 0),
        "clock_domain": manifest.get("clock_domain"),
        "time_convention": manifest.get("time_convention"),
        "length_unit": manifest.get("length_unit"),
        "coordinate_convention": coord_conv,
        "has_point_maps": has_point_maps,
        "has_ray_grids": has_ray_grids,
        "has_dynamic_masks": has_dynamic_masks,
    }

    if pi4_stage is not None:
        fields["pi4_stage"] = pi4_stage

    if isinstance(stitch_meta, dict):
        for k in ("continuation_mode", "align_transform", "point_maps_stripped", "segment_count"):
            if k in stitch_meta:
                fields[k] = stitch_meta[k]
    elif isinstance(track_meta, dict):
        sz = track_meta.get("model_image_size")
        if isinstance(sz, list) and len(sz) == 2:
            fields["model_image_size"] = f"{sz[0]}x{sz[1]}"
        tstats = track_meta.get("tracking_stats")
        if isinstance(tstats, dict) and "queries_executed" in tstats:
            fields["queries_executed"] = tstats["queries_executed"]
    elif isinstance(seg_meta, dict):
        if "segment_index" in seg_meta and "segment_count" in seg_meta:
            fields["segment_slot"] = f"{seg_meta['segment_index'] + 1}/{seg_meta['segment_count']}"

    if isinstance(mask_dom, dict):
        masks = mask_dom.get("masks")
        if isinstance(masks, dict) and masks:
            first_dom = next(iter(masks.values()))
            if isinstance(first_dom, dict) and "width" in first_dom and "height" in first_dom:
                fields["dynamic_mask_grid"] = f"{first_dom['width']}x{first_dom['height']}"
                fields["dynamic_mask_count"] = len(masks)

    return {"kind": "colmap4d", "fields": fields}


def _summary_v1_legacy(path: Path) -> dict | None:
    sparse = None
    for cand in (path / "sparse" / "0", path / "sparse", path):
        if any(
            (cand / f"{stem}.{ext}").is_file()
            for stem in ("cameras", "images", "points3D")
            for ext in ("bin", "txt")
        ):
            sparse = cand
            break
    if sparse is None:
        return None
    fields: dict = {
        "format": "colmap4d.v1_legacy",
        "format_version": 1,
        "sensors": None,
        "has_sensors": False,
    }
    for key, filename in (
        ("cameras", "cameras.bin"),
        ("images", "images.bin"),
        ("points3D", "points3D.bin"),
    ):
        cnt = _read_v1_bin_count(sparse / filename)
        if cnt is not None:
            fields[key] = cnt
    meta_path = sparse / "time_meta.json"
    if meta_path.is_file():
        try:
            tmeta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(tmeta, dict):
                if "clock_domain" in tmeta:
                    fields["clock_domain"] = tmeta["clock_domain"]
                if "time_convention" in tmeta:
                    fields["time_convention"] = tmeta["time_convention"]
        except (OSError, ValueError):
            pass
    fields["has_point_maps"] = (sparse / "point_maps.json").is_file() or (
        sparse / "depth_maps.json"
    ).is_file()
    fields["has_ray_grids"] = (sparse / "ray_grids.json").is_file()
    fields["migration_note"] = (
        "Legacy colmap4d v1 artifact; use col4d/colmap4d-v1-to-v2 to convert to canonical v2."
    )
    return {"kind": "colmap4d", "fields": fields}


def summary(path: Path, storage: str):
    if storage != "dir":
        return None
    manifest_path = path / "manifest.json"
    if manifest_path.is_file() and not manifest_path.is_symlink():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if (
            isinstance(manifest, dict)
            and manifest.get("format") == "colmap4d.v2"
            and type(manifest.get("format_version")) is int
            and manifest.get("format_version") == 2
        ):
            return _summary_v2(path, manifest)
        return None
    return _summary_v1_legacy(path)
