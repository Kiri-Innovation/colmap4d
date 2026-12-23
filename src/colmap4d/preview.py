"""Bounded, read-only access to COLMAP/colmap4d components (v2 canonical + legacy v1).

No HTTP, viewer, platform, NumPy or pycolmap dependency. Preview records are
ordered by source row, not ID. Observations and tracks are deliberately omitted.
Partial reads are not full-model validation; use the existing validators for that.
"""

from __future__ import annotations

import json
import math
import random
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from colmap4d.colmap_io import (
    _MODEL_NAME_TO_ID,
    Camera,
    Image,
    Point3D,
    read_cameras_bin,
    read_cameras_txt,
)
from colmap4d.v2.binary import (
    TableRandomAccessReader,
    is_v2_model_dir,
    read_manifest,
    read_table_file,
    read_table_header,
    resolve_table_path,
)

_U64 = struct.Struct("<Q")
_CAMERA_HEAD = struct.Struct("<IIQQ")
_IMAGE = struct.Struct("<IdddddddI")
_POINT = struct.Struct("<QdddBBBdQ")
_TRACK_PREVIEW_MAGIC = b"C4TP0001"
_TRACK_PREVIEW_HEADER = struct.Struct("<8sIIIIQQqII")
_TRACK_RUN_HEAD = struct.Struct("<QIBBBB")
_TRACK_VERTEX = struct.Struct("<fffq")
_MAX_SMALL = 16 * 1024 * 1024
_V2_MAGICS = (
    b"C4V2CAM\x00",
    b"C4V2IMG\x00",
    b"C4V2P3D\x00",
    b"C4V2TRK\x00",
    b"C4V2SEN\x00",
)


@dataclass
class ComponentSizes:
    """Source byte sizes, not decoded-memory estimates; absent components are zero."""

    files: dict[str, int]
    cameras_bytes: int
    points_bytes: int
    images_bytes: int | None
    points_geometry_bytes: int
    points_time_bytes: int
    image_size_error: str | None = None
    format: str = "colmap4d.v1_legacy"
    format_version: int = 1
    cameras_count: int | None = None
    images_count: int | None = None
    posed_image_count: int | None = None
    unposed_image_count: int | None = None
    points3d_count: int | None = None
    tracks_count: int | None = None
    sensors_count: int | None = None
    has_sensors_table: bool = False
    clock_domain: str | None = None
    pi4_stage: str | None = None


@dataclass
class CameraPage:
    cameras: dict[int, Camera]
    images: dict[int, Image]
    times: dict[int, int]
    time_meta: dict
    total: int
    offset: int
    next_offset: int | None


@dataclass
class PointBatch:
    points: list[Point3D]
    times: dict[int, int]
    total: int
    offset: int
    next_offset: int | None


@dataclass
class PreviewFiles:
    """Small ordinary COLMAP files suitable for any existing COLMAP reader.

    Empty tracks/observations and selected time sidecars make this a display
    subset, not an authoritative reconstruction export. Missing point times
    remain absent (temporally unbounded). All integer IDs/ns remain integers.
    """

    files: dict[str, bytes]
    total: int
    shown: int
    image_names: list[str]
    estimated: bool
    camera_bounds: dict | None
    next_offset: int | None


def _v2_root(path: str | Path) -> Path | None:
    """Return the ``colmap4d.v2`` dir if ``path`` points to one (or its legacy sparse/0 alias)."""
    root = Path(path)
    if is_v2_model_dir(root):
        return root
    if not root.exists():
        if (
            root.name == "0"
            and root.parent.name == "sparse"
            and is_v2_model_dir(root.parent.parent)
        ):
            return root.parent.parent
        if root.name == "sparse" and is_v2_model_dir(root.parent):
            return root.parent
    return None


def is_v2_preview_dir(path: str | Path) -> bool:
    """Public helper for adapters to check whether ``path`` resolves to ``colmap4d.v2``."""
    return _v2_root(path) is not None


def _assert_not_v2_table(path: Path) -> None:
    """Guard v1 binary parsers from silently misreading a ``colmap4d.v2`` binary table."""
    if path.suffix != ".bin":
        return
    try:
        with path.open("rb") as fh:
            head = fh.read(8)
    except OSError:
        return
    if head in _V2_MAGICS:
        raise ValueError(
            f"{path} is a colmap4d.v2 binary table (magic {head!r}), not a legacy v1 COLMAP table; "
            "ensure manifest.json is present in the v2 model root"
        )


def _directory(path: str | Path) -> Path:
    v2 = _v2_root(path)
    if v2 is not None:
        return v2
    root = Path(path)
    for candidate in (root / "sparse" / "0", root / "sparse", root):
        if any(
            (candidate / f"{stem}.{ext}").is_file()
            for stem in ("cameras", "images", "points3D")
            for ext in ("bin", "txt")
        ):
            return candidate
    raise FileNotFoundError(f"No COLMAP component tables in {root}")


def _table(root: Path, stem: str, *, optional: bool = False) -> Path | None:
    for ext in ("bin", "txt"):
        path = root / f"{stem}.{ext}"
        if path.is_file():
            return path
    if optional:
        return None
    raise FileNotFoundError(f"Missing {stem} in {root}")


def _v2_pi4_stage(manifest_extra: dict[str, Any]) -> str | None:
    stage = manifest_extra.get("pi4_stage")
    if isinstance(stage, str) and stage:
        return stage
    if isinstance(manifest_extra.get("pi4_segment_stitch"), dict):
        return "stage3_segment_stitch"
    if isinstance(manifest_extra.get("pi4_segment_track"), dict):
        return "stage2_segment_track"
    if isinstance(manifest_extra.get("pi4_window_segment"), dict):
        return "stage1_window_segment"
    return None


def _v2_camera_to_wire(cam: Any) -> Camera:
    """Convert ``CameraV2`` to a standard COLMAP ``Camera`` for 3D wireframe display.

    Parametric models are preserved verbatim. Pure ``ray_grid`` cameras synthesize
    a PINHOLE display frustum proxy ONLY for viewer wireframe rendering (actual
    ``point_map`` unprojection uses the true ``ray_grid``).
    """
    if getattr(cam, "intrinsics_kind", "parametric") == "parametric":
        return Camera(
            cam.camera_id,
            cam.model,
            int(cam.width),
            int(cam.height),
            list(cam.params),
        )
    w = int(cam.width)
    h = int(cam.height)
    f = float(max(w, h)) * 0.85
    return Camera(cam.camera_id, "PINHOLE", w, h, [f, f, w * 0.5, h * 0.5])


def _encode_cameras_bin(cameras: dict[int, Camera]) -> bytes:
    parts = [_U64.pack(len(cameras))]
    for cid in sorted(cameras):
        cam = cameras[cid]
        model_id = _MODEL_NAME_TO_ID[cam.model]
        parts.append(_CAMERA_HEAD.pack(cam.id, model_id, cam.width, cam.height))
        if cam.params:
            parts.append(struct.pack(f"<{len(cam.params)}d", *cam.params))
    return b"".join(parts)


def _stat_pixels_dir(pixels: Path) -> tuple[int | None, str | None]:
    pixel_bytes = 0
    try:
        if pixels.is_symlink():
            raise ValueError("Pixel directory contains a symlink")
        if pixels.exists():
            for child in pixels.rglob("*"):
                if child.is_symlink():
                    raise ValueError("Pixel directory contains a symlink")
                if child.is_file():
                    pixel_bytes += child.stat().st_size
    except (OSError, ValueError) as exc:
        return None, str(exc)
    return pixel_bytes, None


def inspect_components(path: str | Path) -> ComponentSizes:
    """Stat component tables and every pixel file, without parsing table bodies.

    ``path`` can be a ``colmap4d.v2`` model root (4-table or 5-table with custom
    ``manifest.tables`` paths), legacy bundle root, sparse directory, or split
    component root. Pixel symlinks/IO errors yield an unknown size rather than
    an underestimate.
    """
    v2 = _v2_root(path)
    if v2 is not None:
        manifest = read_manifest(v2)
        files: dict[str, int] = {}
        mpath = v2 / "manifest.json"
        if mpath.is_file():
            files["manifest.json"] = mpath.stat().st_size
        counts: dict[str, int] = {}
        table_sizes: dict[str, int] = {}
        has_sensors_table = "sensors" in manifest.tables
        declared_tables = ["cameras", "images", "points3D", "tracks"]
        if has_sensors_table:
            declared_tables.append("sensors")
        for table_name in declared_tables:
            tpath = resolve_table_path(v2, manifest, table_name)
            if tpath.is_file():
                hdr = read_table_header(tpath, table_name)
                rel_key = manifest.tables[table_name]
                files[rel_key] = hdr.file_size
                table_sizes[table_name] = hdr.file_size
                counts[table_name] = hdr.record_count
        cameras_bytes = (
            files.get("manifest.json", 0)
            + table_sizes.get("cameras", 0)
            + table_sizes.get("images", 0)
            + table_sizes.get("sensors", 0)
        )
        geometry_bytes = table_sizes.get("points3D", 0)
        point_times_bytes = 0
        points_bytes = geometry_bytes
        pixel_bytes, pixel_err = _stat_pixels_dir(v2 / "images")
        return ComponentSizes(
            files=files,
            cameras_bytes=cameras_bytes,
            points_bytes=points_bytes,
            images_bytes=pixel_bytes,
            points_geometry_bytes=geometry_bytes,
            points_time_bytes=point_times_bytes,
            image_size_error=pixel_err,
            format="colmap4d.v2",
            format_version=2,
            cameras_count=counts.get("cameras", 0),
            images_count=counts.get("images", 0),
            points3d_count=counts.get("points3D", 0),
            tracks_count=counts.get("tracks", 0),
            sensors_count=counts.get("sensors", 0) if has_sensors_table else None,
            has_sensors_table=has_sensors_table,
            clock_domain=manifest.clock_domain,
            pi4_stage=_v2_pi4_stage(manifest.extra),
        )

    root = Path(path)
    sparse = _directory(root)
    files = {}
    for stem in ("cameras", "images", "times", "points3D", "points_t"):
        table = _table(sparse, stem, optional=True)
        if table is not None:
            files[table.name] = table.stat().st_size
    meta = sparse / "time_meta.json"
    if meta.is_file():
        files[meta.name] = meta.stat().st_size
    cameras = sum(n for name, n in files.items() if not name.startswith(("points3D.", "points_t.")))
    geometry = sum(n for name, n in files.items() if name.startswith("points3D."))
    point_times = sum(n for name, n in files.items() if name.startswith("points_t."))
    points = geometry + point_times
    pixels = root / "images"
    if not pixels.exists() and root.name == "0" and root.parent.name == "sparse":
        pixels = root.parent.parent / "images"
    elif not pixels.exists() and root.name == "sparse":
        pixels = root.parent / "images"
    pixel_bytes, pixel_err = _stat_pixels_dir(pixels)
    return ComponentSizes(
        files,
        cameras,
        points,
        pixel_bytes,
        geometry,
        point_times,
        pixel_err,
        format="colmap4d.v1_legacy",
        format_version=1,
    )


def _read(stream, n: int) -> bytes:
    data = stream.read(n)
    if len(data) != n:
        raise ValueError("Truncated COLMAP table")
    return data


def _image_headers(path: Path):
    _assert_not_v2_table(path)
    if path.suffix == ".txt":
        with path.open(encoding="utf-8") as stream:
            pose = True
            for line in stream:
                if line.lstrip().startswith("#"):
                    continue
                if pose:
                    if not line.strip():
                        continue
                    fields = line.split(maxsplit=9)
                    if len(fields) != 10:
                        raise ValueError("Invalid image header")
                    yield Image(
                        int(fields[0]),
                        fields[9].strip(),
                        int(fields[8]),
                        list(map(float, fields[1:5])),
                        list(map(float, fields[5:8])),
                        None,
                        None,
                    )
                pose = not pose
            if not pose:
                raise ValueError("Missing image observation row")
        return
    size = path.stat().st_size
    with path.open("rb") as stream:
        count = _U64.unpack(_read(stream, 8))[0]
        if count > max(size - 8, 0) // 73:
            raise ValueError("Invalid image count")
        for _ in range(count):
            iid, qw, qx, qy, qz, tx, ty, tz, camera = _IMAGE.unpack(_read(stream, 64))
            name = bytearray()
            while True:
                char = _read(stream, 1)
                if char == b"\0":
                    break
                name += char
                if len(name) > 65536:
                    raise ValueError("Image name exceeds preview budget")
            observations = _U64.unpack(_read(stream, 8))[0]
            end = stream.tell() + observations * 24
            if end > size:
                raise ValueError("Truncated image observations")
            stream.seek(end)
            yield Image(
                iid, name.decode("utf-8"), camera, [qw, qx, qy, qz], [tx, ty, tz], None, None
            )
        if stream.tell() != size:
            raise ValueError("Trailing image bytes")


def _selected_times(path: Path | None, ids: set[int], *, point: bool) -> dict[int, int]:
    if path is None or not ids:
        return {}
    result = {}
    if path.suffix == ".txt":
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                fields = line.split()
                if len(fields) != 2:
                    raise ValueError("Invalid timestamp row")
                key = int(fields[0])
                if key in ids:
                    result[key] = int(fields[1])
        return result
    width = 16 if point else 12
    key = struct.Struct("<Q" if point else "<I")
    size = path.stat().st_size
    if size < 8:
        raise ValueError("Truncated timestamp count")
    with path.open("rb") as stream:
        count = _U64.unpack(_read(stream, 8))[0]
        if size != 8 + count * width:
            raise ValueError("Invalid timestamp table length")
        remaining = count
        while remaining:
            take = min(32768, remaining)
            data = _read(stream, take * width)
            for offset in range(0, len(data), width):
                entity_id = key.unpack_from(data, offset)[0]
                if entity_id in ids:
                    result[entity_id] = struct.unpack_from("<q", data, offset + width - 8)[0]
            remaining -= take
    return result


def _bounds(offset: int, limit: int) -> None:
    if (
        not isinstance(offset, int)
        or not isinstance(limit, int)
        or isinstance(offset, bool)
        or isinstance(limit, bool)
        or offset < 0
        or limit < 1
    ):
        raise ValueError("offset must be a nonnegative integer and limit a positive integer")


def _read_v2_camera_page(v2_root: Path, *, offset: int, limit: int) -> CameraPage:
    manifest = read_manifest(v2_root)
    cam_path = resolve_table_path(v2_root, manifest, "cameras")
    if cam_path.stat().st_size > _MAX_SMALL:
        raise ValueError("Camera table exceeds preview budget")
    _, cams_v2 = read_table_file(cam_path, "cameras")
    cameras = {cid: _v2_camera_to_wire(cam) for cid, cam in cams_v2.items()}

    has_sensors_table = "sensors" in manifest.tables
    sensors_v2: dict[int, Any] = {}
    if has_sensors_table:
        sen_path = resolve_table_path(v2_root, manifest, "sensors")
        if sen_path.stat().st_size > _MAX_SMALL:
            raise ValueError("Sensor table exceeds preview budget")
        _, sensors_v2 = read_table_file(sen_path, "sensors")

    img_path = resolve_table_path(v2_root, manifest, "images")
    p3d_hdr = read_table_header(resolve_table_path(v2_root, manifest, "points3D"), "points3D")
    trk_hdr = read_table_header(resolve_table_path(v2_root, manifest, "tracks"), "tracks")

    images: dict[int, Image] = {}
    times: dict[int, int] = {}
    unposed_entries: list[dict[str, Any]] = []
    observations_entries: list[dict[str, Any]] = []
    posed_count = 0
    unposed_count = 0
    attributed_count = 0
    unattributed_count = 0
    sensor_image_counts: dict[int, int] = {}

    with TableRandomAccessReader(img_path, "images") as reader:
        total = len(reader)
        stop = min(total, offset + limit)
        retained_bytes = 8
        for row in range(offset, stop):
            im_v2 = reader.get_at(row)
            retained_bytes += 73 + len(im_v2.name.encode("utf-8"))
            if retained_bytes > _MAX_SMALL:
                raise ValueError("Camera page exceeds preview byte budget; request a smaller page")
            sid = im_v2.sensor_id
            if sid is not None:
                if not has_sensors_table or sid not in sensors_v2:
                    raise ValueError(f"image {im_v2.image_id} references missing sensor_id {sid}")
                attributed_count += 1
                sensor_image_counts[sid] = sensor_image_counts.get(sid, 0) + 1
                sname = sensors_v2[sid].name
            else:
                unattributed_count += 1
                sname = None

            has_pose = bool(im_v2.has_pose and im_v2.qvec is not None and im_v2.tvec is not None)
            obs_item = {
                "id": int(im_v2.image_id),
                "camera_id": int(im_v2.camera_id),
                "sensor_id": int(sid) if sid is not None else None,
                "sensor_name": sname,
                "name": im_v2.name,
                "has_pose": has_pose,
                "time_ns": im_v2.time_ns,
                "time_ns_str": str(im_v2.time_ns) if im_v2.time_ns is not None else None,
            }
            observations_entries.append(obs_item)

            if has_pose:
                assert im_v2.qvec is not None and im_v2.tvec is not None
                posed_count += 1
                images[im_v2.image_id] = Image(
                    im_v2.image_id,
                    im_v2.name,
                    im_v2.camera_id,
                    list(im_v2.qvec),
                    list(im_v2.tvec),
                    None,
                    None,
                )
                if im_v2.time_ns is not None:
                    times[im_v2.image_id] = im_v2.time_ns
            else:
                unposed_count += 1
                unposed_entries.append(obs_item)

    observations_entries.sort(key=lambda e: (e["time_ns"] is None, e["time_ns"] or 0, e["id"]))
    unposed_entries.sort(key=lambda e: (e["time_ns"] is None, e["time_ns"] or 0, e["id"]))
    all_times = [e["time_ns"] for e in observations_entries if e["time_ns"] is not None]
    time_range_ns = [min(all_times), max(all_times)] if all_times else None
    time_range_ns_str = [str(time_range_ns[0]), str(time_range_ns[1])] if time_range_ns else None
    pi4_stage = _v2_pi4_stage(manifest.extra)

    meta: dict[str, Any] = {
        "format": "colmap4d.v2",
        "format_version": 2,
        "time_unit": "ns",
        "clock_domain": manifest.clock_domain,
        "time_convention": manifest.time_convention,
        "length_unit": manifest.length_unit,
        "has_poses": posed_count > 0,
        "cameras_count": len(cameras),
        "posed_image_count": posed_count,
        "unposed_image_count": unposed_count,
        "points3d_count": p3d_hdr.record_count,
        "tracks_count": trk_hdr.record_count,
        "has_sensors_table": has_sensors_table,
        "sensors_count": len(sensors_v2) if has_sensors_table else None,
        "attributed_image_count": attributed_count,
        "unattributed_image_count": unattributed_count,
        "pi4_stage": pi4_stage,
        "time_range_ns": time_range_ns,
        "time_range_ns_str": time_range_ns_str,
        "observations": observations_entries,
    }
    if has_sensors_table:
        meta["sensors"] = [
            {
                "sensor_id": int(sid),
                "name": sensors_v2[sid].name,
                "image_count": sensor_image_counts.get(sid, 0),
            }
            for sid in sorted(sensors_v2)
        ]
    if unposed_entries:
        meta["unposed_images"] = unposed_entries
    seg_meta = manifest.extra.get("pi4_window_segment")
    if isinstance(seg_meta, dict):
        meta["segment_info"] = {
            k: seg_meta[k]
            for k in ("segment_index", "segment_count", "frame_count", "overlap_frames")
            if k in seg_meta
        }

    return CameraPage(
        cameras=cameras,
        images=images,
        times=times,
        time_meta=meta,
        total=total,
        offset=offset,
        next_offset=offset + limit if offset + limit < total else None,
    )


def read_camera_page(path: str | Path, *, offset: int = 0, limit: int = 100_000) -> CameraPage:
    """Read a page of poses and their times; never open points or pixel bodies.

    Supports ``colmap4d.v2`` (separating posed vs unposed images without ever
    fabricating poses, and exposing physical ``sensors`` independently from
    intrinsic ``cameras``) and legacy v1 COLMAP4D models.
    """
    _bounds(offset, limit)
    v2 = _v2_root(path)
    if v2 is not None:
        return _read_v2_camera_page(v2, offset=offset, limit=limit)

    root = _directory(path)
    camera_path = _table(root, "cameras")
    _assert_not_v2_table(camera_path)
    if camera_path.stat().st_size > _MAX_SMALL:
        raise ValueError("Camera table exceeds preview budget")
    cameras = (read_cameras_bin if camera_path.suffix == ".bin" else read_cameras_txt)(camera_path)
    images = {}
    total = 0
    retained_bytes = 8
    for row, image in enumerate(_image_headers(_table(root, "images"))):
        total = row + 1
        if offset <= row < offset + limit:
            retained_bytes += 73 + len(image.name.encode("utf-8"))
            if retained_bytes > _MAX_SMALL:
                raise ValueError("Camera page exceeds preview byte budget; request a smaller page")
            images[image.id] = image
    meta_path = root / "time_meta.json"
    if meta_path.is_file() and meta_path.stat().st_size > _MAX_SMALL:
        raise ValueError("Metadata exceeds preview budget")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    if not isinstance(meta, dict):
        raise ValueError("Invalid time_meta.json")
    times = _selected_times(_table(root, "times", optional=True), set(images), point=False)
    v1_obs = [
        {
            "id": int(im.id),
            "camera_id": int(im.camera_id),
            "sensor_id": None,
            "sensor_name": None,
            "name": im.name,
            "has_pose": True,
            "time_ns": times.get(im.id),
            "time_ns_str": str(times[im.id]) if im.id in times else None,
        }
        for im in images.values()
    ]
    v1_obs.sort(key=lambda e: (e["time_ns"] is None, e["time_ns"] or 0, e["id"]))
    v1_times = [e["time_ns"] for e in v1_obs if e["time_ns"] is not None]
    v1_meta = dict(meta)
    v1_meta.setdefault("format", "colmap4d.v1_legacy")
    v1_meta.setdefault("format_version", 1)
    v1_meta["cameras_count"] = len(cameras)
    v1_meta["has_poses"] = len(images) > 0
    v1_meta["posed_image_count"] = len(images)
    v1_meta["unposed_image_count"] = 0
    v1_meta["has_sensors_table"] = False
    v1_meta["sensors_count"] = None
    v1_meta["attributed_image_count"] = 0
    v1_meta["unattributed_image_count"] = len(images)
    v1_meta["time_range_ns"] = [min(v1_times), max(v1_times)] if v1_times else None
    v1_meta["time_range_ns_str"] = [str(min(v1_times)), str(max(v1_times))] if v1_times else None
    v1_meta["observations"] = v1_obs
    return CameraPage(
        cameras,
        images,
        times,
        v1_meta,
        total,
        offset,
        offset + limit if offset + limit < total else None,
    )


def _text_rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip() and not line.lstrip().startswith("#"):
                yield line


def _point_count(path: Path) -> int:
    _assert_not_v2_table(path)
    if path.suffix == ".txt":
        return sum(1 for _ in _text_rows(path))
    with path.open("rb") as stream:
        count = _U64.unpack(_read(stream, 8))[0]
    size = path.stat().st_size
    if count > max(size - 8, 0) // 51 or (count == 0 and size != 8):
        raise ValueError("Invalid point count")
    return count


def _points_at(path: Path, indices: list[int]) -> list[Point3D]:
    _assert_not_v2_table(path)
    if not indices:
        return []
    result = []
    wanted = iter(indices)
    target = next(wanted)
    if path.suffix == ".txt":
        for row, line in enumerate(_text_rows(path)):
            if row != target:
                continue
            f = line.split(maxsplit=8)
            if len(f) < 8:
                raise ValueError("Invalid point row")
            result.append(
                Point3D(
                    int(f[0]), list(map(float, f[1:4])), list(map(int, f[4:7])), float(f[7]), None
                )
            )
            target = next(wanted, None)
            if target is None:
                break
        if target is not None:
            raise ValueError("Truncated point table")
        return result
    size = path.stat().st_size
    with path.open("rb") as stream:
        count = _U64.unpack(_read(stream, 8))[0]
        offset = 8
        for row in range(indices[-1] + 1):
            header = _read(stream, 51)
            tracks = _U64.unpack_from(header, 43)[0]
            end = offset + 51 + tracks * 8
            if end > size:
                raise ValueError("Truncated point tracks")
            if row == target:
                pid, x, y, z, r, g, b, error, _ = _POINT.unpack_from(header)
                result.append(Point3D(pid, [x, y, z], [r, g, b], error, None))
                target = next(wanted, None)
            if tracks:
                stream.seek(tracks * 8, 1)
            offset = end
        if indices[-1] == count - 1 and offset != size:
            raise ValueError("Trailing point bytes")
    return result


def iter_v2_point_records(
    path: str | Path,
    indices: list[int],
) -> Iterator[tuple[Point3D, int | None]]:
    """Stream selected ``Point3DV2`` rows via ``O(1)`` disk seeks without loading the full table."""
    v2 = _v2_root(path)
    if v2 is None:
        raise ValueError(f"{path} is not a colmap4d.v2 model directory")
    manifest = read_manifest(v2)
    tpath = resolve_table_path(v2, manifest, "points3D")
    with TableRandomAccessReader(tpath, "points3D") as reader:
        for idx in indices:
            pt = reader.get_at(idx)
            yield (
                Point3D(pt.point3d_id, list(pt.xyz), list(pt.rgb), pt.error, None),
                pt.time_ns,
            )


def v2_point_count(path: str | Path) -> int:
    """O(1) ``points3D`` record count from the 64-byte ``colmap4d.v2`` header."""
    v2 = _v2_root(path)
    if v2 is None:
        raise ValueError(f"{path} is not a colmap4d.v2 model directory")
    manifest = read_manifest(v2)
    tpath = resolve_table_path(v2, manifest, "points3D")
    return read_table_header(tpath, "points3D").record_count


def _point_batch(path: str | Path, offset: int, indices_fn) -> PointBatch:
    v2 = _v2_root(path)
    if v2 is not None:
        manifest = read_manifest(v2)
        tpath = resolve_table_path(v2, manifest, "points3D")
        with TableRandomAccessReader(tpath, "points3D") as reader:
            total = len(reader)
            indices = indices_fn(total)
            points: list[Point3D] = []
            times: dict[int, int] = {}
            for idx in indices:
                pt = reader.get_at(idx)
                points.append(Point3D(pt.point3d_id, list(pt.xyz), list(pt.rgb), pt.error, None))
                if pt.time_ns is not None:
                    times[pt.point3d_id] = pt.time_ns
        next_offset = indices[-1] + 1 if indices and indices[-1] + 1 < total else None
        return PointBatch(points, times, total, offset, next_offset)

    root = _directory(path)
    table = _table(root, "points3D")
    total = _point_count(table)
    indices = indices_fn(total)
    points = _points_at(table, indices)
    times = _selected_times(
        _table(root, "points_t", optional=True), {p.id for p in points}, point=True
    )
    next_offset = indices[-1] + 1 if indices and indices[-1] + 1 < total else None
    return PointBatch(points, times, total, offset, next_offset)


def read_point_page(path: str | Path, *, offset: int = 0, limit: int = 200_000) -> PointBatch:
    """Read consecutive source rows without decoding skipped geometry/tracks.

    For ``colmap4d.v2``, uses true O(1) indexed seeks via ``TableRandomAccessReader``.
    For legacy v1 BIN tables, walks preceding track-count headers.
    """
    _bounds(offset, limit)
    return _point_batch(path, offset, lambda n: list(range(min(offset, n), min(offset + limit, n))))


def sample_points(path: str | Path, *, budget: int = 200_000, seed: int = 0) -> PointBatch:
    """Stratified jitter sample of exactly ``min(total, budget)`` source rows.

    Divide row order into disjoint integer strata and choose one row uniformly
    inside each stratum, independently. This breaks fixed-stride aliasing without
    count fluctuations, duplicate rows, or forced endpoints. Small models keep
    all rows. Unequal stratum widths differ by at most one row; this is stratified
    coverage, not an independent equal-probability Bernoulli sample of all rows.

    A fresh local Random(seed) makes repeated calls reproducible in the same
    Python runtime without touching global RNG state. Only selected geometry is
    decoded; tracks are skipped. Timestamp joining and pagination are unchanged.
    """
    _bounds(0, budget)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")

    def indices(n):
        take = min(n, budget)
        if take == n:
            return list(range(n))
        rng = random.Random(seed)
        return [rng.randrange(i * n // take, (i + 1) * n // take) for i in range(take)]

    batch = _point_batch(path, 0, indices)
    batch.next_offset = None
    return batch


def _time_bytes(times: dict[int, int], *, point: bool) -> bytes:
    record = struct.Struct("<Qq" if point else "<Iq")
    return _U64.pack(len(times)) + b"".join(record.pack(k, v) for k, v in sorted(times.items()))


def _camera_bounds(images: dict[int, Image]) -> dict | None:
    positions = []
    for image in images.values():
        w, x, y, z = image.qvec
        tx, ty, tz = image.tvec
        p = [
            -(
                (1 - 2 * y * y - 2 * z * z) * tx
                + (2 * x * y + 2 * w * z) * ty
                + (2 * x * z - 2 * w * y) * tz
            ),
            -(
                (2 * x * y - 2 * w * z) * tx
                + (1 - 2 * x * x - 2 * z * z) * ty
                + (2 * y * z + 2 * w * x) * tz
            ),
            -(
                (2 * x * z + 2 * w * y) * tx
                + (2 * y * z - 2 * w * x) * ty
                + (1 - 2 * x * x - 2 * y * y) * tz
            ),
        ]
        if all(math.isfinite(v) for v in p):
            positions.append(p)
    if not positions:
        return None
    center = [sum(p[i] for p in positions) / len(positions) for i in range(3)]
    radius = max(math.sqrt(sum((p[i] - center[i]) ** 2 for i in range(3))) for p in positions)
    return {"center": center, "radius": radius}


@dataclass
class TrackPreviewResult:
    """Bounded authoritative track polyline preview derived from ``tracks.bin`` + ``points3D.bin``.

    Tracks are NEVER reconstructed from sampled display points and NEVER linked across
    different ``track_id``s. Missing point references and untimed points are omitted
    honestly; occlusion/large time gaps split a track into contiguous sub-runs.
    """

    files: dict[str, bytes]
    total_tracks: int
    shown_tracks: int
    segment_run_count: int
    total_vertices: int
    shown_vertices: int
    gap_threshold_ns: int
    broken_gap_count: int
    missing_point_refs: int
    untimed_points_skipped: int
    sampled: bool


def _encode_tracks_preview_bin(
    *,
    total_tracks: int,
    shown_tracks: int,
    total_vertices: int,
    shown_vertices: int,
    gap_threshold_ns: int,
    broken_gap_count: int,
    runs: list[tuple[int, tuple[int, int, int], list[tuple[float, float, float, int]]]],
) -> bytes:
    parts = [
        _TRACK_PREVIEW_HEADER.pack(
            _TRACK_PREVIEW_MAGIC,
            0,
            total_tracks,
            shown_tracks,
            len(runs),
            total_vertices,
            shown_vertices,
            gap_threshold_ns,
            broken_gap_count,
            0,
        )
    ]
    for track_id, rgb, verts in runs:
        parts.append(_TRACK_RUN_HEAD.pack(track_id, len(verts), rgb[0], rgb[1], rgb[2], 0))
        for x, y, z, t_ns in verts:
            parts.append(_TRACK_VERTEX.pack(x, y, z, t_ns))
    return b"".join(parts)


def preview_tracks(
    path: str | Path,
    *,
    budget: int = 200_000,
    seed: int = 0,
    gap_multiplier: float = 3.0,
) -> TrackPreviewResult:
    """Build bounded, time-ordered 3D track polylines from ``tracks.bin`` + ``points3D.bin``.

    - Models without ``colmap4d.v2`` tracks (legacy v1 or empty ``tracks.bin``) safely return
      an empty valid ``tracks_preview.bin``.
    - Sampling (when ``total_vertices > budget``) operates at **whole-track** granularity using
      deterministic ``Random(seed)`` so displayed tracks keep intact temporal sequences.
    - Large occlusion time gaps (``dt > gap_multiplier * p95(positive_dt)``) split a track into
      separate contiguous sub-runs rather than drawing fake straight lines across occlusions.
    """
    _bounds(0, budget)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    if (
        not isinstance(gap_multiplier, (int, float))
        or isinstance(gap_multiplier, bool)
        or gap_multiplier <= 0
    ):
        raise ValueError("gap_multiplier must be a positive number")

    v2 = _v2_root(path)
    if v2 is None:
        raw = _encode_tracks_preview_bin(
            total_tracks=0,
            shown_tracks=0,
            total_vertices=0,
            shown_vertices=0,
            gap_threshold_ns=0,
            broken_gap_count=0,
            runs=[],
        )
        return TrackPreviewResult(
            files={"tracks_preview.bin": raw},
            total_tracks=0,
            shown_tracks=0,
            segment_run_count=0,
            total_vertices=0,
            shown_vertices=0,
            gap_threshold_ns=0,
            broken_gap_count=0,
            missing_point_refs=0,
            untimed_points_skipped=0,
            sampled=False,
        )

    manifest = read_manifest(v2)
    tracks_path = resolve_table_path(v2, manifest, "tracks")
    p3d_path = resolve_table_path(v2, manifest, "points3D")
    _, tracks_map = read_table_file(tracks_path, "tracks")

    total_tracks = len(tracks_map)
    total_vertices = sum(len(trk.point3d_ids) for trk in tracks_map.values())
    candidate_ids = [tid for tid in sorted(tracks_map) if len(tracks_map[tid].point3d_ids) >= 2]
    if not candidate_ids:
        raw = _encode_tracks_preview_bin(
            total_tracks=total_tracks,
            shown_tracks=0,
            total_vertices=total_vertices,
            shown_vertices=0,
            gap_threshold_ns=0,
            broken_gap_count=0,
            runs=[],
        )
        return TrackPreviewResult(
            files={"tracks_preview.bin": raw},
            total_tracks=total_tracks,
            shown_tracks=0,
            segment_run_count=0,
            total_vertices=total_vertices,
            shown_vertices=0,
            gap_threshold_ns=0,
            broken_gap_count=0,
            missing_point_refs=0,
            untimed_points_skipped=0,
            sampled=False,
        )

    # Whole-track budget selection (never point-level sampling across tracks!)
    sampled = False
    if total_vertices <= budget:
        selected_tids = candidate_ids
    else:
        sampled = True
        rng = random.Random(seed)
        shuffled = list(candidate_ids)
        rng.shuffle(shuffled)
        selected_tids = []
        used = 0
        for tid in shuffled:
            n = len(tracks_map[tid].point3d_ids)
            if used + n <= budget or not selected_tids:
                selected_tids.append(tid)
                used += n
            if used >= budget:
                break
        selected_tids.sort()

    needed_pids: set[int] = set()
    for tid in selected_tids:
        needed_pids.update(tracks_map[tid].point3d_ids)

    # Stream points3D.bin once, retaining ONLY points referenced by selected tracks.
    pt_lookup: dict[int, tuple[tuple[float, float, float], tuple[int, int, int], int | None]] = {}
    with TableRandomAccessReader(p3d_path, "points3D") as reader:
        for row_idx in range(len(reader)):
            pt = reader.get_at(row_idx)
            if pt.point3d_id in needed_pids:
                pt_lookup[pt.point3d_id] = (
                    (float(pt.xyz[0]), float(pt.xyz[1]), float(pt.xyz[2])),
                    (int(pt.rgb[0]), int(pt.rgb[1]), int(pt.rgb[2])),
                    pt.time_ns,
                )
                if len(pt_lookup) == len(needed_pids):
                    break

    missing_point_refs = 0
    untimed_points_skipped = 0
    resolved_tracks: list[
        tuple[int, tuple[int, int, int], list[tuple[int, int, float, float, float]]]
    ] = []
    pos_dts: list[int] = []

    for tid in selected_tids:
        verts: list[tuple[int, int, float, float, float]] = []
        rgb_sum = [0, 0, 0]
        rgb_cnt = 0
        for pid in tracks_map[tid].point3d_ids:
            rec = pt_lookup.get(pid)
            if rec is None:
                missing_point_refs += 1
                continue
            xyz, rgb, t_ns = rec
            if t_ns is None:
                untimed_points_skipped += 1
                continue
            if not (math.isfinite(xyz[0]) and math.isfinite(xyz[1]) and math.isfinite(xyz[2])):
                continue
            verts.append((t_ns, pid, xyz[0], xyz[1], xyz[2]))
            rgb_sum[0] += rgb[0]
            rgb_sum[1] += rgb[1]
            rgb_sum[2] += rgb[2]
            rgb_cnt += 1
        if len(verts) < 2:
            continue
        verts.sort(key=lambda item: (item[0], item[1]))
        # Guard single ultra-long track exceeding budget without breaking ordering
        if len(verts) > budget:
            verts = verts[:budget]
        avg_rgb = (
            max(0, min(255, rgb_sum[0] // rgb_cnt)),
            max(0, min(255, rgb_sum[1] // rgb_cnt)),
            max(0, min(255, rgb_sum[2] // rgb_cnt)),
        )
        for i in range(len(verts) - 1):
            dt = verts[i + 1][0] - verts[i][0]
            if dt > 0:
                pos_dts.append(dt)
        resolved_tracks.append((int(tid), avg_rgb, verts))

    # Derive adaptive occlusion gap threshold from actual track cadence (p95 * gap_multiplier).
    gap_threshold_ns = 0
    if pos_dts:
        pos_dts.sort()
        p95_idx = min(len(pos_dts) - 1, int(0.95 * (len(pos_dts) - 1)))
        p95_dt = pos_dts[p95_idx]
        gap_threshold_ns = max(1, int(round(p95_dt * float(gap_multiplier))))

    runs: list[tuple[int, tuple[int, int, int], list[tuple[float, float, float, int]]]] = []
    broken_gap_count = 0
    shown_tracks = 0
    shown_vertices = 0

    for tid, avg_rgb, verts in resolved_tracks:
        track_runs: list[list[tuple[float, float, float, int]]] = []
        current_run: list[tuple[float, float, float, int]] = [
            (verts[0][2], verts[0][3], verts[0][4], verts[0][0])
        ]
        for i in range(1, len(verts)):
            dt = verts[i][0] - verts[i - 1][0]
            if gap_threshold_ns > 0 and dt > gap_threshold_ns:
                broken_gap_count += 1
                if len(current_run) >= 2:
                    track_runs.append(current_run)
                current_run = [(verts[i][2], verts[i][3], verts[i][4], verts[i][0])]
            else:
                current_run.append((verts[i][2], verts[i][3], verts[i][4], verts[i][0]))
        if len(current_run) >= 2:
            track_runs.append(current_run)
        if track_runs:
            shown_tracks += 1
            for r in track_runs:
                shown_vertices += len(r)
                runs.append((tid, avg_rgb, r))

    raw = _encode_tracks_preview_bin(
        total_tracks=total_tracks,
        shown_tracks=shown_tracks,
        total_vertices=total_vertices,
        shown_vertices=shown_vertices,
        gap_threshold_ns=gap_threshold_ns,
        broken_gap_count=broken_gap_count,
        runs=runs,
    )
    return TrackPreviewResult(
        files={"tracks_preview.bin": raw},
        total_tracks=total_tracks,
        shown_tracks=shown_tracks,
        segment_run_count=len(runs),
        total_vertices=total_vertices,
        shown_vertices=shown_vertices,
        gap_threshold_ns=gap_threshold_ns,
        broken_gap_count=broken_gap_count,
        missing_point_refs=missing_point_refs,
        untimed_points_skipped=untimed_points_skipped,
        sampled=sampled,
    )


def preview_files(
    path: str | Path,
    *,
    part: Literal["cameras", "points", "tracks"],
    budget: int = 200_000,
    seed: int = 0,
    offset: int = 0,
    limit: int | None = None,
) -> PreviewFiles:
    """Encode only the requested component as a bounded ordinary COLMAP fileset.

    Points default to seeded stratified jitter; supplying ``limit`` selects consecutive
    pagination instead. Cameras default to a 100,000-pose page. Tracks emit authoritative
    ``tracks_preview.bin`` polylines derived from ``tracks.bin`` + ``points3D.bin``.
    No source writes.
    """
    if part == "tracks":
        trk = preview_tracks(path, budget=budget, seed=seed)
        return PreviewFiles(
            trk.files,
            trk.total_tracks,
            trk.shown_tracks,
            [],
            False,
            None,
            None,
        )
    if part == "points":
        batch = (
            sample_points(path, budget=budget, seed=seed)
            if limit is None
            else read_point_page(path, offset=offset, limit=limit)
        )
        points = _U64.pack(len(batch.points)) + b"".join(
            _POINT.pack(p.id, *p.xyz, *p.rgb, p.error, 0) for p in batch.points
        )
        return PreviewFiles(
            {"points3D.bin": points, "points_t.bin": _time_bytes(batch.times, point=True)},
            batch.total,
            len(batch.points),
            [],
            False,
            None,
            batch.next_offset,
        )
    if part != "cameras":
        raise ValueError("part must be cameras or points")
    page = read_camera_page(path, offset=offset, limit=100_000 if limit is None else limit)
    images = _U64.pack(len(page.images)) + b"".join(
        _IMAGE.pack(im.id, *im.qvec, *im.tvec, im.camera_id)
        + im.name.encode("utf-8")
        + b"\0"
        + _U64.pack(0)
        for im in page.images.values()
    )
    conversion = page.time_meta.get("conversion")
    conversion = conversion if isinstance(conversion, dict) else {}
    estimated = conversion.get("estimated") is True or (
        "synthetic" in str(conversion.get("timestamp_mode", ""))
    )

    v2 = _v2_root(path)
    if v2 is not None:
        cam_filename = "cameras.bin"
        cam_bytes = _encode_cameras_bin(page.cameras)
        unposed = page.time_meta.get("unposed_images")
        if page.images:
            image_names = [im.name for im in page.images.values()]
        elif isinstance(unposed, list):
            image_names = [str(e["name"]) for e in unposed if isinstance(e, dict) and "name" in e]
        else:
            image_names = []
    else:
        root = _directory(path)
        table = _table(root, "cameras")
        cam_filename = table.name
        cam_bytes = table.read_bytes()
        image_names = [im.name for im in page.images.values()]

    return PreviewFiles(
        {
            cam_filename: cam_bytes,
            "images.bin": images,
            "points3D.bin": _U64.pack(0),
            "times.bin": _time_bytes(page.times, point=False),
            "time_meta.json": json.dumps(page.time_meta).encode("utf-8"),
        },
        page.total,
        0,
        image_names,
        estimated,
        _camera_bounds(page.images),
        page.next_offset,
    )
