"""Unified per-image dense ``point_map`` sidecar (experimental, unfrozen) & legacy v0 reader.

This module provides two coexisting layers without modifying frozen colmap4d v1.0 Part I rules:

1. **Unified ``point_map`` format (experimental v1 binary ``.c4pm`` / manifest ``version = 2``)** —
   the authoritative format for all new writes (replaces standalone ``depth_map`` writes):

       point_maps.json                    -- manifest (extension="colmap4d.point_map", version=2)
       point_maps/image_<IMAGE_ID>.c4pm   -- little-endian aligned planar binary payload

   - Per-pixel declared fields from canonical order ``("X", "Y", "Z", "R", "G", "B", "D")``:
     supports ``XYZ``, ``XYZRGB``, ``D``, ``RGBD``, ``XYZD``, ``XYZRGBD`` (``XYZ`` as an atomic
     group, ``RGB`` as an atomic group, geometry required).
   - ``D`` is strictly camera-local ``+Z`` depth (``depth_kind="z_depth"``); ``ray_distance`` is
     not supported by default and is rejected explicitly.
   - Explicit ``xyz_depth_consistency`` policy when both ``XYZ`` and ``D`` are present
     (``"strict"``, ``"prefer_xyz"``, ``"prefer_depth"``).
   - Decoupled from ``ray_grid``:
     * ``XYZ`` / ``XYZRGB`` never require a ``ray_grid``.
     * ``D`` / ``RGBD`` can unproject via explicit COLMAP camera intrinsics (``SIMPLE_PINHOLE``,
       ``PINHOLE``, ``SIMPLE_RADIAL``, ``RADIAL``, ``OPENCV``, ``OPENCV_FISHEYE``) OR via an
       explicitly referenced ``ray_grid_id`` (camera-shared or per-image, central or non-central
       with per-pixel ray origins), with strict ``PixelDomain`` matching and zero implicit
       same-domain assumptions or silent fallbacks.

2. **Legacy v0 ``point_maps`` sidecar (``version = 1``, ``point_maps/<IMAGE_ID>.npy``)** —
   preserved for read-only historical compatibility (and v0 tests) via
   :func:`read_point_map_index`, :func:`load_point_map`, and :func:`write_point_map`.
   The unified reader (:func:`load_point_maps_manifest`, :func:`read_point_map`) also
   transparently adapts legacy v0 ``.npy`` point maps and legacy v1 ``z_depth`` ``.c4dep``
   depth maps when ``allow_legacy=True``.

Core ``colmap4d`` stays zero-dependency: manifest, header, and metadata/path validation use
Python's standard library only. NumPy (``colmap4d[arrays]``) is imported lazily only for array
I/O and geometric lifting.
"""

from __future__ import annotations

import ast
import json
import math
import numbers
import os
import struct
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn

from colmap4d import sidecar
from colmap4d.colmap_io import BaseModel, Camera, Image
from colmap4d.ray_depth import (
    COORDINATE_AXES,
    COORDINATE_FRAME,
    DEFAULT_DIRECTION_Z_EPS,
    DEFAULT_LENGTH_UNIT,
    DEPTH_MAPS_JSON,
    RAY_GRIDS_JSON,
    SUPPORTED_DTYPES,
    PixelDomain,
    RayGrid,
    RayGridMeta,
    _align8_pad,
    _check_finite_float,
    _check_uint32,
    _resolve_safe_path,
    _validate_ray_grid_id,
    _validate_relpath,
    load_depth_maps_manifest,
    load_ray_grids_manifest,
    local_xyz_to_world_xyz,
    read_depth_map,
    read_ray_grid,
)
from colmap4d.validate import ERROR, WARNING, Problem

# Legacy v0 constants (preserved for backward compatibility)
POINT_MAPS_INDEX = "point_maps.json"
POINT_MAPS_DIR = "point_maps"
POINT_MAPS_VERSION = 1

# Unified point_map constants (experimental v1 binary / manifest v2)
POINT_MAPS_JSON = POINT_MAPS_INDEX
POINT_MAP_EXT_NAME = "colmap4d.point_map"
POINT_MAP_MANIFEST_VERSION = 2
POINT_MAP_BINARY_VERSION = 1
POINT_MAP_MAGIC = b"C4DPMAP\x00"

POINT_MAP_FIELDS = ("X", "Y", "Z", "R", "G", "B", "D")
POINT_MAP_DEPTH_KINDS = ("z_depth",)
POINT_MAP_COLOR_DTYPES = ("uint8", "float32")
POINT_MAP_COLOR_RANGES = {
    "uint8": "uint8_0_255",
    "float32": "float_0_1",
}
POINT_MAP_COLOR_SPACES = ("srgb", "linear")
POINT_MAP_XYZ_DEPTH_POLICIES = ("strict", "prefer_xyz", "prefer_depth")
POINT_MAP_TIME_SOURCES = ("inherit_image", "explicit", "none")
POINT_MAP_TIME_UNIT = "ns"
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
SUPPORTED_CAMERA_UNPROJECTION_MODELS = (
    "SIMPLE_PINHOLE",
    "PINHOLE",
    "SIMPLE_RADIAL",
    "RADIAL",
    "OPENCV",
    "OPENCV_FISHEYE",
)

# Binary header: 40 bytes little-endian, 8-byte aligned
# magic(8), version(u16), field_mask(u16), flags(u16), dtype_code(u8), color_dtype_code(u8),
# depth_kind_code(u8), xyz_depth_policy_code(u8), ray_id_byte_len(u16),
# width(u32), height(u32), image_id(u32), camera_id(u32), reserved(u32)
_PM_HEADER_STRUCT = struct.Struct("<8sHHHBBBBHIIIII")

_FIELD_BIT = {
    "X": 0x0001,
    "Y": 0x0002,
    "Z": 0x0004,
    "R": 0x0008,
    "G": 0x0010,
    "B": 0x0020,
    "D": 0x0040,
}
_FIELD_MASK_XYZ = 0x0007
_FIELD_MASK_RGB = 0x0038
_FIELD_MASK_D = 0x0040
_FIELD_MASK_KNOWN = _FIELD_MASK_XYZ | _FIELD_MASK_RGB | _FIELD_MASK_D

_PM_FLAG_HAS_VALID_MASK = 0x0001
_PM_FLAG_HAS_CONFIDENCE = 0x0002
_PM_FLAG_HAS_CAMERA_ID = 0x0004
_PM_FLAG_HAS_RAY_GRID_ID = 0x0008
_PM_FLAGS_KNOWN = (
    _PM_FLAG_HAS_VALID_MASK
    | _PM_FLAG_HAS_CONFIDENCE
    | _PM_FLAG_HAS_CAMERA_ID
    | _PM_FLAG_HAS_RAY_GRID_ID
)

_PM_DTYPE_TO_CODE = {"float32": 1, "float64": 2}
_PM_CODE_TO_DTYPE = {1: "float32", 2: "float64"}
_PM_DTYPE_ELEM_SIZE = {"float32": 4, "float64": 8}
_PM_DTYPE_LE_STR = {"float32": "<f4", "float64": "<f8"}

_PM_COLOR_DTYPE_TO_CODE = {None: 0, "uint8": 1, "float32": 2}
_PM_CODE_TO_COLOR_DTYPE = {0: None, 1: "uint8", 2: "float32"}
_PM_COLOR_ELEM_SIZE = {"uint8": 1, "float32": 4}
_PM_COLOR_LE_STR = {"uint8": "|u1", "float32": "<f4"}

_PM_DEPTH_KIND_TO_CODE = {None: 0, "z_depth": 1}
_PM_CODE_TO_DEPTH_KIND = {0: None, 1: "z_depth"}

_PM_POLICY_TO_CODE = {None: 0, "strict": 1, "prefer_xyz": 2, "prefer_depth": 3}
_PM_CODE_TO_POLICY = {0: None, 1: "strict", 2: "prefer_xyz", 3: "prefer_depth"}

_DEFAULT_XYZ_DEPTH_TOL = {"float32": 1e-4, "float64": 1e-7}

_MAX_UINT32 = (1 << 32) - 1
_ALLOWED_MMAP_MODES = frozenset({None, "r", "c"})
_VALIDATE_CHUNK_ROWS = 256
_MAX_NPY_V3_HEADER_BYTES = 1024 * 1024

__all__ = [
    # Legacy v0 API (preserved)
    "POINT_MAPS_DIR",
    "POINT_MAPS_INDEX",
    "POINT_MAPS_VERSION",
    "load_point_map",
    "read_point_map_index",
    "write_point_map",
    # Unified point_map API (experimental v1 binary / manifest v2)
    "POINT_MAPS_JSON",
    "POINT_MAP_BINARY_VERSION",
    "POINT_MAP_COLOR_DTYPES",
    "POINT_MAP_COLOR_RANGES",
    "POINT_MAP_COLOR_SPACES",
    "POINT_MAP_DEPTH_KINDS",
    "POINT_MAP_EXT_NAME",
    "POINT_MAP_FIELDS",
    "POINT_MAP_MAGIC",
    "POINT_MAP_MANIFEST_VERSION",
    "POINT_MAP_TIME_SOURCES",
    "POINT_MAP_TIME_UNIT",
    "POINT_MAP_XYZ_DEPTH_POLICIES",
    "SUPPORTED_CAMERA_UNPROJECTION_MODELS",
    "PointMap",
    "PointMapHeader",
    "PointMapMeta",
    "PointMapsManifest",
    "ResolvedPointMapTime",
    "camera_to_ray_grid",
    "check_point_map_ray_grid_compatibility",
    "group_point_map_times_by_clock_domain",
    "lift_point_map_pixels_local_xyz",
    "lift_point_map_pixels_world_xyz",
    "lift_point_map_to_local_xyz",
    "lift_point_map_to_world_xyz",
    "load_point_maps_manifest",
    "normalize_point_map_fields",
    "point_maps_t0_ns",
    "read_point_map",
    "read_point_map_file",
    "read_point_map_header",
    "read_point_map_with_ray_grid",
    "rebase_point_map_time_seconds_f32",
    "resolve_point_map_time",
    "resolve_point_maps_times",
    "sample_point_map_pixels",
    "unproject_camera_pixels",
    "validate_point_maps",
    "write_point_map_file",
    "write_point_maps_manifest",
    "write_unified_point_map",
]


def _import_numpy():
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "colmap4d.point_map requires NumPy for loading/writing .npy point maps; "
            "install it with `pip install 'colmap4d[arrays]'` or `pip install numpy`."
        ) from exc
    return np


def _is_bool_like(value: object) -> bool:
    return isinstance(value, bool) or type(value).__name__ == "bool_"


def _normalize_image_id(image_id: int | str) -> str:
    """Validate and canonicalize a COLMAP uint32 IMAGE_ID to its decimal string key."""
    if _is_bool_like(image_id):
        raise ValueError(f"invalid image_id: bool is not allowed ({image_id!r})")
    if isinstance(image_id, numbers.Integral):
        val = int(image_id)
        if val < 0 or val > _MAX_UINT32:
            raise ValueError(f"image_id out of uint32 range [0, {_MAX_UINT32}]: {val}")
        return str(val)
    if isinstance(image_id, str):
        if not image_id or not (image_id.isascii() and image_id.isdigit()):
            raise ValueError(f"invalid image_id string: {image_id!r}")
        val = int(image_id)
        if val > _MAX_UINT32 or str(val) != image_id:
            raise ValueError(f"non-canonical or out-of-range image_id string: {image_id!r}")
        return image_id
    raise ValueError(f"invalid image_id type: expected int or str, got {type(image_id).__name__}")


def _validate_positive_int(value: object, context: str) -> int:
    if _is_bool_like(value) or type(value) is not int or value <= 0:
        raise ValueError(f"{context}: expected positive integer, got {value!r}")
    return value


def _validate_meters_per_unit(value: object, context: str = "meters_per_unit") -> float | None:
    if value is None:
        return None
    if _is_bool_like(value):
        raise ValueError(f"{context}: bool is not allowed ({value!r})")
    if not isinstance(value, numbers.Real):
        raise ValueError(
            f"{context}: expected positive finite number or None, got {type(value).__name__}"
        )
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{context}: must be positive and finite, got {value!r}")
    return fval


def _validate_model_dir(model_dir: str | Path) -> Path:
    path = Path(model_dir)
    if path.exists() and not path.is_dir():
        raise ValueError(f"model_dir is not a directory: {path}")
    return path


def _load_json_strict(text: str, path: Path) -> Any:
    def _reject_constant(value: str) -> NoReturn:
        raise ValueError(f"{path}: invalid JSON constant {value!r}")

    def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for key, val in pairs:
            if key in obj:
                raise ValueError(f"{path}: duplicate JSON key {key!r}")
            obj[key] = val
        return obj

    try:
        return json.loads(
            text,
            parse_constant=_reject_constant,
            object_pairs_hook=_no_duplicate_keys,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: malformed JSON: {exc}") from exc


def _validate_index_payload(raw: Any, path: Path) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: root index must be a JSON object")
    if "version" not in raw:
        raise ValueError(f"{path}: missing required field 'version'")
    version = raw["version"]
    if _is_bool_like(version) or type(version) is not int or version != POINT_MAPS_VERSION:
        raise ValueError(
            f"{path}: unsupported 'version' {version!r} (expected integer {POINT_MAPS_VERSION})"
        )
    if "images" not in raw:
        raise ValueError(f"{path}: missing required field 'images'")
    raw_images = raw["images"]
    if not isinstance(raw_images, dict):
        raise ValueError(f"{path}: 'images' must be a JSON object")

    validated_images: dict[str, dict[str, Any]] = {}
    for raw_key, raw_entry in raw_images.items():
        if not isinstance(raw_key, str):
            raise ValueError(f"{path}: image key must be a string, got {type(raw_key).__name__}")
        key = _normalize_image_id(raw_key)
        if not isinstance(raw_entry, dict):
            raise ValueError(f"{path}: entry for image {key!r} must be a JSON object")
        if "width" not in raw_entry or "height" not in raw_entry:
            raise ValueError(f"{path}: entry for image {key!r} must include 'width' and 'height'")
        width = _validate_positive_int(raw_entry["width"], f"{path}: images[{key!r}].width")
        height = _validate_positive_int(raw_entry["height"], f"{path}: images[{key!r}].height")
        meters_per_unit = _validate_meters_per_unit(
            raw_entry.get("meters_per_unit"),
            f"{path}: images[{key!r}].meters_per_unit",
        )
        entry = dict(raw_entry)
        entry["width"] = width
        entry["height"] = height
        entry["meters_per_unit"] = meters_per_unit
        validated_images[key] = entry

    result = dict(raw)
    result["version"] = POINT_MAPS_VERSION
    result["images"] = validated_images
    return result


def read_point_map_index(model_dir: str | Path) -> dict[str, Any]:
    """Read and validate ``point_maps.json`` from a COLMAP model directory.

    Standard-library only (does not import NumPy). When ``point_maps.json`` is absent
    (e.g., plain COLMAP or v1.0 colmap4d models), returns an empty v1 index
    ``{"version": 1, "images": {}}`` without error.
    """
    model_path = _validate_model_dir(model_dir)
    index_path = model_path / POINT_MAPS_INDEX
    if index_path.is_symlink():
        raise ValueError(f"{index_path}: symlink is not allowed")
    if not index_path.exists():
        return {"version": POINT_MAPS_VERSION, "images": {}}
    if not index_path.is_file():
        raise ValueError(f"{index_path}: expected a regular file")
    try:
        text = index_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{index_path}: invalid UTF-8: {exc}") from exc
    raw = _load_json_strict(text, index_path)
    return _validate_index_payload(raw, index_path)


def _read_npy_header(path: Path, np_mod) -> tuple[tuple[int, ...], bool, Any, int]:
    """Inspect a ``.npy`` header strictly without loading payload or unpickling."""
    from numpy.lib import format as npy_format

    with path.open("rb") as f:
        try:
            version = npy_format.read_magic(f)
        except (ValueError, EOFError, OSError) as exc:
            raise ValueError(f"{path}: invalid .npy magic header: {exc}") from exc

        try:
            if version == (1, 0):
                shape, fortran_order, dtype = npy_format.read_array_header_1_0(f)
            elif version == (2, 0):
                shape, fortran_order, dtype = npy_format.read_array_header_2_0(f)
            elif version == (3, 0):
                raw_len = f.read(4)
                if len(raw_len) != 4:
                    raise ValueError("truncated v3.0 header length")
                (header_len,) = struct.unpack("<I", raw_len)
                if header_len > _MAX_NPY_V3_HEADER_BYTES:
                    raise ValueError(f"oversized v3.0 header ({header_len} bytes)")
                raw_header = f.read(header_len)
                if len(raw_header) != header_len:
                    raise ValueError("truncated v3.0 header")
                header = ast.literal_eval(raw_header.decode("utf-8"))
                if not isinstance(header, dict) or set(header) != {
                    "descr",
                    "fortran_order",
                    "shape",
                }:
                    raise ValueError("malformed v3.0 header dict")
                shape = header["shape"]
                fortran_order = header["fortran_order"]
                dtype = npy_format.descr_to_dtype(header["descr"])
            else:
                raise ValueError(f"unsupported .npy format version: {version}")
        except (ValueError, SyntaxError, UnicodeDecodeError, TypeError, KeyError, OSError) as exc:
            raise ValueError(f"{path}: malformed .npy header: {exc}") from exc

        header_end = f.tell()

    if not isinstance(shape, tuple) or not all(type(d) is int and d >= 0 for d in shape):
        raise ValueError(f"{path}: invalid shape in .npy header: {shape!r}")
    if type(fortran_order) is not bool:
        raise ValueError(f"{path}: invalid fortran_order in .npy header: {fortran_order!r}")
    if not isinstance(dtype, np_mod.dtype):
        raise ValueError(f"{path}: invalid dtype in .npy header: {dtype!r}")
    return shape, fortran_order, dtype, header_end


def _validate_xyz_values(arr, np_mod, context: str) -> None:
    """Validate that every pixel is either all-finite or all-NaN (reject +/-inf and partial-NaN)."""
    height = arr.shape[0]
    for start in range(0, height, _VALIDATE_CHUNK_ROWS):
        chunk = arr[start : start + _VALIDATE_CHUNK_ROWS]
        if np_mod.isinf(chunk).any():
            raise ValueError(f"{context}: contains +/-inf values; invalid samples must be all-NaN")
        nan_mask = np_mod.isnan(chunk)
        if np_mod.any(nan_mask.any(axis=-1) != nan_mask.all(axis=-1)):
            raise ValueError(
                f"{context}: contains partial-NaN pixel(s); invalid samples must be all-NaN"
            )


def _close_memmap(arr, np_mod) -> None:
    if isinstance(arr, np_mod.memmap):
        mm = getattr(arr, "_mmap", None)
        if mm is not None:
            mm.close()


def _resolve_point_map_file(model_path: Path, key: str) -> tuple[Path, Path]:
    pm_dir = model_path / POINT_MAPS_DIR
    if pm_dir.is_symlink():
        raise ValueError(f"{pm_dir}: symlink is not allowed")
    npy_path = pm_dir / f"{key}.npy"
    if npy_path.is_symlink():
        raise ValueError(f"{npy_path}: symlink is not allowed")
    return pm_dir, npy_path


def load_point_map(
    model_dir: str | Path,
    image_id: int | str,
    *,
    mmap_mode: str | None = "r",
):
    """Load one image's dense point map ``(H, W, 3)`` little-endian float32 array, or ``None``.

    Returns ``None`` when ``point_maps.json`` is absent or ``image_id`` is not indexed.
    Loads only the requested image's ``point_maps/<IMAGE_ID>.npy`` file (per-image lazy load).
    ``mmap_mode`` must be ``'r'`` (default, read-only memmap), ``'c'`` (copy-on-write memmap),
    or ``None`` (in-memory ndarray). Pickling is unconditionally disabled.
    """
    key = _normalize_image_id(image_id)
    if mmap_mode not in _ALLOWED_MMAP_MODES:
        raise ValueError(f"unsupported mmap_mode {mmap_mode!r}; expected one of 'r', 'c', or None")

    model_path = _validate_model_dir(model_dir)
    index = read_point_map_index(model_path)
    entry = index["images"].get(key)
    if entry is None:
        return None

    np = _import_numpy()

    pm_dir, npy_path = _resolve_point_map_file(model_path, key)
    if not pm_dir.exists():
        raise FileNotFoundError(f"indexed point map directory is missing: {pm_dir}")
    if not pm_dir.is_dir():
        raise ValueError(f"{pm_dir}: expected a directory")
    if not npy_path.exists():
        raise FileNotFoundError(f"indexed point map file is missing: {npy_path}")
    if not npy_path.is_file():
        raise ValueError(f"{npy_path}: expected a regular file")
    if npy_path.parent.resolve() != pm_dir.resolve():
        raise ValueError(f"{npy_path}: resolved path escapes {pm_dir}")

    expected_shape = (entry["height"], entry["width"], 3)
    shape, fortran_order, dtype, header_end = _read_npy_header(npy_path, np)

    if dtype.hasobject:
        raise ValueError(f"{npy_path}: object/pickle arrays are forbidden")
    if dtype.str != "<f4":
        raise ValueError(f"{npy_path}: expected little-endian float32 ('<f4'), got {dtype.str!r}")
    if fortran_order:
        raise ValueError(f"{npy_path}: Fortran-order arrays are not allowed (must be C-order)")
    if shape != expected_shape:
        raise ValueError(
            f"{npy_path}: shape {shape} does not match index dimensions {expected_shape}"
        )

    expected_bytes = header_end + entry["height"] * entry["width"] * 3 * 4
    actual_bytes = npy_path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"{npy_path}: file size {actual_bytes} bytes does not match expected "
            f"{expected_bytes} bytes for shape {expected_shape}"
        )

    try:
        arr = np.load(npy_path, mmap_mode=mmap_mode, allow_pickle=False)
    except Exception as exc:
        raise ValueError(f"{npy_path}: failed to load .npy array: {exc}") from exc

    try:
        if arr.dtype.str != "<f4" or arr.shape != expected_shape or not arr.flags.c_contiguous:
            raise ValueError(
                f"{npy_path}: loaded array does not match C-order '<f4' {expected_shape}"
            )
        _validate_xyz_values(arr, np, str(npy_path))
    except Exception:
        _close_memmap(arr, np)
        raise

    return arr


def _write_temp_file_and_fsync(directory: Path, prefix: str, suffix: str, writer) -> Path:
    fd, raw_path = tempfile.mkstemp(dir=directory, prefix=prefix, suffix=suffix)
    tmp_path = Path(raw_path)
    try:
        with os.fdopen(fd, "wb") as f:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return tmp_path


def write_point_map(
    model_dir: str | Path,
    image_id: int | str,
    xyz,
    *,
    meters_per_unit: float | None = None,
) -> None:
    """Validate and atomically write one image's dense point map and update ``point_maps.json``.

    ``xyz`` must be a NumPy ndarray with little-endian float32 dtype (``<f4``) and shape
    ``(H, W, 3)`` (``H > 0, W > 0``). Valid pixels are all-finite; invalid pixels must be
    all-NaN ``[NaN, NaN, NaN]`` (``+/-inf`` and partial-NaN pixels are rejected). Exact
    float32 bit patterns are preserved without confidence filtering or interpolation.

    Writes both ``point_maps/<IMAGE_ID>.npy`` (C-order ``<f4``, no pickle) and
    ``point_maps.json`` via staged temp files + ``fsync`` + ``os.replace`` so write
    interruptions do not corrupt existing files or leave an index referencing missing data.
    """
    np = _import_numpy()
    from numpy.lib import format as npy_format

    key = _normalize_image_id(image_id)
    scale = _validate_meters_per_unit(meters_per_unit)

    if not isinstance(xyz, np.ndarray):
        raise TypeError(f"xyz must be a numpy.ndarray, got {type(xyz).__name__}")
    if xyz.dtype.hasobject or xyz.dtype.str != "<f4":
        raise ValueError(
            f"xyz must have little-endian float32 dtype ('<f4'), got {xyz.dtype.str!r}"
        )
    if xyz.ndim != 3 or xyz.shape[2] != 3:
        raise ValueError(f"xyz must have shape (H, W, 3), got {xyz.shape}")
    height, width = int(xyz.shape[0]), int(xyz.shape[1])
    if height <= 0 or width <= 0:
        raise ValueError(f"xyz height and width must be positive, got {(height, width)}")

    _validate_xyz_values(xyz, np, f"xyz for image_id={key}")
    arr = np.ascontiguousarray(xyz)

    model_path = _validate_model_dir(model_dir)
    existing_index = read_point_map_index(model_path)

    pm_dir, npy_path = _resolve_point_map_file(model_path, key)
    if pm_dir.exists() and not pm_dir.is_dir():
        raise ValueError(f"{pm_dir}: expected a directory")
    if npy_path.exists() and not npy_path.is_file():
        raise ValueError(f"{npy_path}: expected a regular file")

    was_indexed = key in existing_index["images"]
    updated_images = dict(existing_index["images"])
    updated_images[key] = {
        "width": width,
        "height": height,
        "meters_per_unit": scale,
    }
    sorted_images = {k: updated_images[k] for k in sorted(updated_images, key=int)}
    payload = dict(existing_index)
    payload["version"] = POINT_MAPS_VERSION
    payload["images"] = sorted_images
    index_bytes = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode("utf-8")

    pm_dir.mkdir(parents=True, exist_ok=True)

    tmp_npy: Path | None = None
    tmp_index: Path | None = None
    npy_replaced = False
    try:
        tmp_npy = _write_temp_file_and_fsync(
            pm_dir,
            prefix=f".{key}.",
            suffix=".npy.tmp",
            writer=lambda f: npy_format.write_array(f, arr, version=None, allow_pickle=False),
        )
        tmp_index = _write_temp_file_and_fsync(
            model_path,
            prefix=".point_maps.",
            suffix=".json.tmp",
            writer=lambda f: f.write(index_bytes),
        )
        os.replace(tmp_npy, npy_path)
        tmp_npy = None
        npy_replaced = True
        os.replace(tmp_index, model_path / POINT_MAPS_INDEX)
        tmp_index = None
    except BaseException:
        if tmp_npy is not None:
            tmp_npy.unlink(missing_ok=True)
        if tmp_index is not None:
            tmp_index.unlink(missing_ok=True)
        if npy_replaced and not was_indexed:
            npy_path.unlink(missing_ok=True)
        raise


# =========================================================================== #
# Unified point_map format (experimental v1 binary .c4pm / manifest v2)
# =========================================================================== #


def _align8_up(offset: int) -> int:
    return offset + _align8_pad(offset)


def _field_mask_from_fields(fields: tuple[str, ...]) -> int:
    mask = 0
    for f in fields:
        mask |= _FIELD_BIT[f]
    return mask


def _fields_from_field_mask(field_mask: int) -> tuple[str, ...]:
    if field_mask & ~_FIELD_MASK_KNOWN:
        raise ValueError(f"unknown bits in field_mask 0x{field_mask:04x}")
    fields = tuple(f for f in POINT_MAP_FIELDS if field_mask & _FIELD_BIT[f])
    return normalize_point_map_fields(fields)


def normalize_point_map_fields(fields: str | Sequence[str]) -> tuple[str, ...]:
    """Validate and normalize per-pixel declared fields in canonical ``X,Y,Z,R,G,B,D`` order.

    Rules (normative):
    - Allowed atomic fields: ``X, Y, Z, R, G, B, D`` (no duplicates, no unknown fields).
    - ``X, Y, Z`` MUST be declared together as an atomic group (all three or none).
    - ``R, G, B`` MUST be declared together as an atomic group (all three or none).
    - At least one geometry component (``XYZ`` or ``D``) MUST be present.
    - Fields MUST appear in canonical order ``("X", "Y", "Z", "R", "G", "B", "D")``.

    Supported canonical combinations:
    ``XYZ``, ``XYZRGB``, ``D``, ``RGBD``, ``XYZD``, ``XYZRGBD``.
    """
    if isinstance(fields, str):
        if not fields:
            raise ValueError("fields must not be empty")
        raw = tuple(fields)
    elif isinstance(fields, Sequence):
        raw = tuple(fields)
        if not raw or not all(isinstance(f, str) for f in raw):
            raise ValueError(f"fields must be a non-empty sequence of field names, got {fields!r}")
    else:
        raise ValueError(f"fields must be a string or sequence of field names, got {fields!r}")

    seen: set[str] = set()
    for f in raw:
        if f not in _FIELD_BIT:
            raise ValueError(f"unknown point_map field {f!r}; allowed fields: {POINT_MAP_FIELDS}")
        if f in seen:
            raise ValueError(f"duplicate point_map field {f!r} in {raw!r}")
        seen.add(f)

    xyz_present = seen & {"X", "Y", "Z"}
    if xyz_present and len(xyz_present) != 3:
        raise ValueError(
            f"XYZ must be declared as a complete group ('X', 'Y', 'Z'), got partial {raw!r}"
        )
    rgb_present = seen & {"R", "G", "B"}
    if rgb_present and len(rgb_present) != 3:
        raise ValueError(
            f"RGB must be declared as a complete group ('R', 'G', 'B'), got partial {raw!r}"
        )
    if not xyz_present and "D" not in seen:
        raise ValueError(
            f"point_map must declare geometry ('XYZ' and/or 'D'), got color-only {raw!r}"
        )

    canonical = tuple(f for f in POINT_MAP_FIELDS if f in seen)
    if raw != canonical:
        raise ValueError(
            f"fields {raw!r} must be in canonical order {canonical!r} "
            "(canonical order is X, Y, Z, R, G, B, D)"
        )
    return canonical


def _compute_c4pm_layout(
    *,
    width: int,
    height: int,
    field_mask: int,
    dtype: str,
    color_dtype: str | None,
    has_confidence: bool,
    has_valid_mask: bool,
    data_offset: int,
) -> tuple[int | None, int | None, int | None, int | None, int | None, int]:
    """Compute exact 8-byte aligned byte offsets for all present sections and total file size."""
    pixels = width * height
    geom_item = _PM_DTYPE_ELEM_SIZE[dtype]
    off = data_offset

    xyz_offset = None
    if field_mask & _FIELD_MASK_XYZ:
        off = _align8_up(off)
        xyz_offset = off
        off += pixels * 3 * geom_item

    depth_offset = None
    if field_mask & _FIELD_MASK_D:
        off = _align8_up(off)
        depth_offset = off
        off += pixels * geom_item

    confidence_offset = None
    if has_confidence:
        off = _align8_up(off)
        confidence_offset = off
        off += pixels * geom_item

    rgb_offset = None
    if field_mask & _FIELD_MASK_RGB:
        assert color_dtype is not None
        off = _align8_up(off)
        rgb_offset = off
        off += pixels * 3 * _PM_COLOR_ELEM_SIZE[color_dtype]

    valid_mask_offset = None
    if has_valid_mask:
        off = _align8_up(off)
        valid_mask_offset = off
        off += pixels

    return xyz_offset, depth_offset, confidence_offset, rgb_offset, valid_mask_offset, off


def _validate_depth_kind(depth_kind: str | None, has_depth: bool) -> str | None:
    if has_depth:
        resolved = "z_depth" if depth_kind is None else depth_kind
        if resolved not in POINT_MAP_DEPTH_KINDS:
            raise ValueError(
                f"unified point_map 'D' supports only camera-local 'z_depth', got {resolved!r} "
                "(ray_distance is not implemented in unified point_map by default)"
            )
        return resolved
    if depth_kind is not None:
        raise ValueError(f"depth_kind must be None when 'D' is not in fields, got {depth_kind!r}")
    return None


def _validate_xyz_depth_policy(policy: str | None, has_xyz: bool, has_depth: bool) -> str | None:
    if has_xyz and has_depth:
        resolved = "strict" if policy is None else policy
        if resolved not in POINT_MAP_XYZ_DEPTH_POLICIES:
            raise ValueError(
                f"xyz_depth_consistency must be one of {POINT_MAP_XYZ_DEPTH_POLICIES}, "
                f"got {resolved!r}"
            )
        return resolved
    if policy is not None:
        raise ValueError(
            "xyz_depth_consistency is only valid when both 'XYZ' and 'D' are present, "
            f"got {policy!r}"
        )
    return None


def _validate_color_meta(
    color_dtype: str | None,
    color_range: str | None,
    color_space: str | None,
    has_rgb: bool,
) -> tuple[str | None, str | None, str | None]:
    if not has_rgb:
        if color_dtype is not None or color_range is not None or color_space is not None:
            raise ValueError(
                "color_dtype, color_range, and color_space must be None when 'RGB' is absent"
            )
        return None, None, None
    if color_dtype not in POINT_MAP_COLOR_DTYPES:
        raise ValueError(
            f"color_dtype must be one of {POINT_MAP_COLOR_DTYPES} when 'RGB' is present, "
            f"got {color_dtype!r}"
        )
    expected_range = POINT_MAP_COLOR_RANGES[color_dtype]
    resolved_range = expected_range if color_range is None else color_range
    if resolved_range != expected_range:
        raise ValueError(
            f"color_range {resolved_range!r} does not match color_dtype {color_dtype!r} "
            f"(expected {expected_range!r})"
        )
    resolved_space = "srgb" if color_space is None else color_space
    if resolved_space not in POINT_MAP_COLOR_SPACES:
        raise ValueError(
            f"color_space must be one of {POINT_MAP_COLOR_SPACES}, got {resolved_space!r}"
        )
    return color_dtype, resolved_range, resolved_space


def _validate_int64_ns(value: Any, context: str) -> int:
    if _is_bool_like(value) or not isinstance(value, numbers.Integral):
        raise ValueError(
            f"{context}: expected signed int64 integer nanoseconds, got {type(value).__name__}"
        )
    ival = int(value)
    if ival < _INT64_MIN or ival > _INT64_MAX:
        raise ValueError(
            f"{context}: int64 nanosecond timestamp out of range [{_INT64_MIN}, {_INT64_MAX}]: "
            f"{ival}"
        )
    return ival


def _validate_optional_time_str(value: Any, context: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context}: expected non-empty string or None, got {value!r}")
    return value


def _validate_entry_time_fields(
    time_ns: Any,
    time_source: str | None,
    clock_domain: Any,
    time_convention: Any,
) -> tuple[int | None, str, str | None, str | None]:
    resolved_domain = _validate_optional_time_str(clock_domain, "point_map.clock_domain")
    resolved_conv = _validate_optional_time_str(time_convention, "point_map.time_convention")
    if time_source is None:
        resolved_source = "explicit" if time_ns is not None else "inherit_image"
    else:
        if time_source not in POINT_MAP_TIME_SOURCES:
            raise ValueError(
                f"point_map.time_source must be one of {POINT_MAP_TIME_SOURCES}, "
                f"got {time_source!r}"
            )
        resolved_source = time_source

    if resolved_source == "explicit":
        if time_ns is None:
            raise ValueError("point_map.time_ns is required when time_source='explicit'")
        resolved_ns: int | None = _validate_int64_ns(time_ns, "point_map.time_ns")
        return resolved_ns, resolved_source, resolved_domain, resolved_conv

    if time_ns is not None:
        raise ValueError(
            f"point_map.time_ns must be None when time_source={resolved_source!r} "
            "(use time_source='explicit' for an independent point_map timestamp)"
        )
    if resolved_domain is not None or resolved_conv is not None:
        raise ValueError(
            f"point_map.clock_domain and time_convention must be None when "
            f"time_source={resolved_source!r}"
        )
    return None, resolved_source, None, None


# --------------------------------------------------------------------------- #
# Unified data models (zero-dep)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PointMapHeader:
    """Decoded binary header and aligned section offsets of a ``.c4pm`` file."""

    version: int
    image_id: int
    camera_id: int | None
    ray_grid_id: str | None
    width: int
    height: int
    fields: tuple[str, ...]
    field_mask: int
    dtype: str
    color_dtype: str | None
    depth_kind: str | None
    xyz_depth_consistency: str | None
    has_valid_mask: bool
    has_confidence: bool
    data_offset: int
    xyz_offset: int | None
    depth_offset: int | None
    confidence_offset: int | None
    rgb_offset: int | None
    valid_mask_offset: int | None
    expected_file_size: int


@dataclass(frozen=True)
class PointMapMeta:
    """Manifest metadata for one per-image unified (or adapted legacy) point map."""

    image_id: int
    path: str
    fields: tuple[str, ...]
    pixel_domain: PixelDomain
    dtype: str = "float32"
    camera_id: int | None = None
    color_dtype: str | None = None
    color_range: str | None = None
    color_space: str | None = None
    depth_kind: str | None = None
    xyz_depth_consistency: str | None = None
    ray_grid_id: str | None = None
    meters_per_unit: float | None = None
    has_valid_mask: bool = False
    has_confidence: bool = False
    time_ns: int | None = None
    time_source: str | None = None
    clock_domain: str | None = None
    time_convention: str | None = None
    provenance: str | None = None
    source_format: str = "unified_v2"
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        iid = _check_uint32(self.image_id, "point_map.image_id")
        object.__setattr__(self, "image_id", iid)
        _validate_relpath(self.path)
        norm_fields = normalize_point_map_fields(self.fields)
        object.__setattr__(self, "fields", norm_fields)
        if not isinstance(self.pixel_domain, PixelDomain):
            raise ValueError("pixel_domain must be a PixelDomain instance")
        if self.dtype not in SUPPORTED_DTYPES:
            raise ValueError(f"dtype must be one of {SUPPORTED_DTYPES}, got {self.dtype!r}")
        if self.camera_id is not None:
            cid = _check_uint32(self.camera_id, "point_map.camera_id")
            object.__setattr__(self, "camera_id", cid)
        has_xyz = "X" in norm_fields
        has_rgb = "R" in norm_fields
        has_depth = "D" in norm_fields

        cdtype, crange, cspace = _validate_color_meta(
            self.color_dtype, self.color_range, self.color_space, has_rgb
        )
        object.__setattr__(self, "color_dtype", cdtype)
        object.__setattr__(self, "color_range", crange)
        object.__setattr__(self, "color_space", cspace)

        dkind = _validate_depth_kind(self.depth_kind, has_depth)
        object.__setattr__(self, "depth_kind", dkind)

        policy = _validate_xyz_depth_policy(self.xyz_depth_consistency, has_xyz, has_depth)
        object.__setattr__(self, "xyz_depth_consistency", policy)

        if self.ray_grid_id is not None:
            _validate_ray_grid_id(self.ray_grid_id)
            if not has_depth:
                raise ValueError(
                    "ray_grid_id must not be set on XYZ-only point_maps "
                    "(XYZ does not depend on ray_grid)"
                )
            if self.camera_id is None:
                raise ValueError("camera_id is required when ray_grid_id is set")

        mpu = _validate_meters_per_unit(self.meters_per_unit, "point_map.meters_per_unit")
        object.__setattr__(self, "meters_per_unit", mpu)
        if not isinstance(self.has_valid_mask, bool):
            raise ValueError("has_valid_mask must be a bool")
        if not isinstance(self.has_confidence, bool):
            raise ValueError("has_confidence must be a bool")
        tns, tsrc, tdom, tconv = _validate_entry_time_fields(
            self.time_ns,
            self.time_source,
            self.clock_domain,
            self.time_convention,
        )
        object.__setattr__(self, "time_ns", tns)
        object.__setattr__(self, "time_source", tsrc)
        object.__setattr__(self, "clock_domain", tdom)
        object.__setattr__(self, "time_convention", tconv)

    @property
    def observation_identity(self) -> tuple[int, int | None]:
        """Observation identity ``(image_id, camera_id)`` (camera × instant)."""
        return (self.image_id, self.camera_id)

    @property
    def has_xyz(self) -> bool:
        return "X" in self.fields

    @property
    def has_rgb(self) -> bool:
        return "R" in self.fields

    @property
    def has_depth(self) -> bool:
        return "D" in self.fields

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        out.update(
            {
                "image_id": self.image_id,
                "path": self.path,
                "fields": list(self.fields),
                "dtype": self.dtype,
                "pixel_domain": self.pixel_domain.to_dict(),
                "meters_per_unit": self.meters_per_unit,
                "has_valid_mask": self.has_valid_mask,
                "has_confidence": self.has_confidence,
            }
        )
        if self.camera_id is not None:
            out["camera_id"] = self.camera_id
        if self.color_dtype is not None:
            out["color_dtype"] = self.color_dtype
            out["color_range"] = self.color_range
            out["color_space"] = self.color_space
        if self.depth_kind is not None:
            out["depth_kind"] = self.depth_kind
        if self.xyz_depth_consistency is not None:
            out["xyz_depth_consistency"] = self.xyz_depth_consistency
        if self.ray_grid_id is not None:
            out["ray_grid_id"] = self.ray_grid_id
        out["time_source"] = self.time_source
        if self.time_ns is not None:
            out["time_ns"] = self.time_ns
        if self.clock_domain is not None:
            out["clock_domain"] = self.clock_domain
        if self.time_convention is not None:
            out["time_convention"] = self.time_convention
        if self.provenance is not None:
            out["provenance"] = self.provenance
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PointMapMeta:
        if not isinstance(data, Mapping):
            raise ValueError("point_map manifest entry must be a JSON object")
        known = {
            "image_id",
            "camera_id",
            "path",
            "fields",
            "dtype",
            "color_dtype",
            "color_range",
            "color_space",
            "depth_kind",
            "xyz_depth_consistency",
            "ray_grid_id",
            "pixel_domain",
            "meters_per_unit",
            "has_valid_mask",
            "has_confidence",
            "time_ns",
            "time_source",
            "clock_domain",
            "time_convention",
            "provenance",
        }
        for req in ("image_id", "path", "fields", "dtype", "pixel_domain", "has_valid_mask"):
            if req not in data:
                raise ValueError(f"point_map entry missing required key {req!r}")
        extra = {k: v for k, v in data.items() if k not in known}
        return cls(
            image_id=data["image_id"],
            camera_id=data.get("camera_id"),
            path=data["path"],
            fields=data["fields"],
            dtype=data["dtype"],
            color_dtype=data.get("color_dtype"),
            color_range=data.get("color_range"),
            color_space=data.get("color_space"),
            depth_kind=data.get("depth_kind"),
            xyz_depth_consistency=data.get("xyz_depth_consistency"),
            ray_grid_id=data.get("ray_grid_id"),
            pixel_domain=PixelDomain.from_dict(data["pixel_domain"]),
            meters_per_unit=data.get("meters_per_unit"),
            has_valid_mask=data["has_valid_mask"],
            has_confidence=data.get("has_confidence", False),
            time_ns=data.get("time_ns"),
            time_source=data.get("time_source"),
            clock_domain=data.get("clock_domain"),
            time_convention=data.get("time_convention"),
            provenance=data.get("provenance"),
            source_format="unified_v2",
            extra=extra,
        )


@dataclass
class PointMapsManifest:
    """Loaded ``point_maps.json`` manifest (unified v2, or adapted legacy v0 / v1)."""

    point_maps: dict[int, PointMapMeta] = field(default_factory=dict)
    length_unit: str = DEFAULT_LENGTH_UNIT
    meters_per_unit: float | None = None
    coordinate_frame: str = COORDINATE_FRAME
    time_unit: str = POINT_MAP_TIME_UNIT
    clock_domain: str | None = None
    time_convention: str | None = None
    source_format: str = "unified_v2"
    skipped_legacy_image_ids: dict[int, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ResolvedPointMapTime:
    """Resolved observation identity + time center for one ``point_map`` (reuses COLMAP4D I.B/I.C).

    ``source`` cleanly distinguishes all four cases:
    - ``"explicit"``: independent ``PointMapMeta.time_ns`` (takes precedence over image time).
    - ``"inherited_image"``: inherited from COLMAP4D ``times[image_id]`` + ``time_meta.json``.
    - ``"missing"``: ``time_source="inherit_image"`` but ``times[image_id]`` is absent (``None``).
    - ``"none"``: ``time_source="none"`` (explicitly untimed; never inherits image time or ``0``).
    """

    image_id: int
    camera_id: int | None
    time_ns: int | None
    source: str
    clock_domain: str | None = None
    time_convention: str | None = None
    time_unit: str = POINT_MAP_TIME_UNIT
    image_time_ns: int | None = None
    image_clock_domain: str | None = None
    image_time_convention: str | None = None
    domain_matches_image: bool | None = None
    differs_from_image_time: bool = False

    @property
    def observation_identity(self) -> tuple[int, int | None]:
        return (self.image_id, self.camera_id)


@dataclass
class PointMap:
    """Loaded unified per-image point map container.

    Supports any canonical subset of ``X/Y/Z/R/G/B/D`` (``XYZ``, ``XYZRGB``, ``D``,
    ``RGBD``, ``XYZD``, ``XYZRGBD``). Arrays are ``None`` when the corresponding field
    group is not declared. Call :meth:`close` (or use ``with read_point_map(...) as pm:``)
    when opened with ``mmap_mode="r"`` to release file descriptors deterministically.
    """

    meta: PointMapMeta
    xyz: Any | None = None
    depth: Any | None = None
    rgb: Any | None = None
    valid_mask: Any | None = None
    confidence: Any | None = None
    _memmaps: tuple[Any, ...] = field(default=(), repr=False, compare=False)

    @property
    def fields(self) -> tuple[str, ...]:
        return self.meta.fields

    @property
    def has_xyz(self) -> bool:
        return self.xyz is not None

    @property
    def has_rgb(self) -> bool:
        return self.rgb is not None

    @property
    def has_depth(self) -> bool:
        return self.depth is not None

    @property
    def shape(self) -> tuple[int, int]:
        return (self.meta.pixel_domain.height, self.meta.pixel_domain.width)

    @property
    def observation_identity(self) -> tuple[int, int | None]:
        return self.meta.observation_identity

    @property
    def time_ns(self) -> int | None:
        return self.meta.time_ns

    @property
    def time_source(self) -> str:
        assert self.meta.time_source is not None
        return self.meta.time_source

    @property
    def clock_domain(self) -> str | None:
        return self.meta.clock_domain

    @property
    def time_convention(self) -> str | None:
        return self.meta.time_convention

    def close(self) -> None:
        if not self._memmaps:
            return
        np = _import_numpy()
        for arr in self._memmaps:
            _close_memmap(arr, np)
        self._memmaps = ()

    def __enter__(self) -> PointMap:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def effective_valid_mask(self):
        """Return ``(H, W)`` boolean mask combining explicit ``valid_mask`` and finite checks."""
        np = _import_numpy()
        h, w = self.shape
        valid = (
            np.asarray(self.valid_mask, dtype=bool).copy()
            if self.valid_mask is not None
            else np.ones((h, w), dtype=bool)
        )
        if self.xyz is not None:
            valid &= np.all(np.isfinite(self.xyz), axis=-1)
        if self.depth is not None:
            valid &= np.isfinite(self.depth)
        return valid

    def rgb_float32(self):
        """Return ``(H, W, 3)`` float32 RGB in ``[0.0, 1.0]``, or ``None`` if no RGB."""
        if self.rgb is None:
            return None
        np = _import_numpy()
        if self.meta.color_dtype == "uint8":
            return self.rgb.astype(np.float32) / np.float32(255.0)
        return np.asarray(self.rgb, dtype=np.float32)

    def rgb_uint8(self):
        """Return ``(H, W, 3)`` uint8 RGB in ``[0, 255]``, or ``None`` if no RGB."""
        if self.rgb is None:
            return None
        np = _import_numpy()
        if self.meta.color_dtype == "uint8":
            return np.asarray(self.rgb, dtype=np.uint8)
        arr = np.asarray(self.rgb, dtype=np.float32)
        clipped = np.clip(np.where(np.isfinite(arr), arr, 0.0), 0.0, 1.0)
        return np.rint(clipped * np.float32(255.0)).astype(np.uint8)

    def as_array(self, *, dtype: str | None = None):
        """Materialize ``(H, W, len(fields))`` float array in canonical ``fields`` order.

        If ``RGB`` is stored as ``uint8``, channels ``R, G, B`` are normalized to ``[0.0, 1.0]``.
        """
        np = _import_numpy()
        out_dtype_name = self.meta.dtype if dtype is None else dtype
        if out_dtype_name not in SUPPORTED_DTYPES:
            raise ValueError(f"dtype must be one of {SUPPORTED_DTYPES}, got {out_dtype_name!r}")
        np_dt = np.dtype(_PM_DTYPE_LE_STR[out_dtype_name])
        parts = []
        if self.xyz is not None:
            parts.append(np.asarray(self.xyz, dtype=np_dt))
        if self.rgb is not None:
            if self.meta.color_dtype == "uint8":
                parts.append(self.rgb.astype(np_dt) / np_dt.type(255.0))
            else:
                parts.append(np.asarray(self.rgb, dtype=np_dt))
        if self.depth is not None:
            parts.append(np.asarray(self.depth, dtype=np_dt)[..., None])
        return np.concatenate(parts, axis=-1)


# --------------------------------------------------------------------------- #
# Zero-dependency binary header reader (.c4pm)
# --------------------------------------------------------------------------- #
def read_point_map_header(path: str | Path) -> PointMapHeader:
    """Read and strictly validate the binary header & exact file size of a ``.c4pm`` file."""
    p = Path(path)
    if p.is_symlink():
        raise ValueError(f"{p}: symlink is not allowed")
    file_size = p.stat().st_size
    if file_size < _PM_HEADER_STRUCT.size:
        raise ValueError(f"{p}: truncated .c4pm header ({file_size} bytes)")
    with p.open("rb") as fh:
        raw_head = fh.read(_PM_HEADER_STRUCT.size)
        (
            magic,
            version,
            field_mask,
            flags,
            dtype_code,
            color_dtype_code,
            depth_kind_code,
            policy_code,
            ray_id_len,
            width,
            height,
            image_id,
            camera_id_raw,
            reserved,
        ) = _PM_HEADER_STRUCT.unpack(raw_head)

        if magic != POINT_MAP_MAGIC:
            raise ValueError(f"{p}: invalid .c4pm magic {magic!r}")
        if version != POINT_MAP_BINARY_VERSION:
            raise ValueError(f"{p}: unsupported .c4pm binary version {version}")
        if flags & ~_PM_FLAGS_KNOWN:
            raise ValueError(f"{p}: unknown .c4pm flags 0x{flags:04x}")
        if reserved != 0:
            raise ValueError(f"{p}: non-zero reserved header field {reserved}")
        if width == 0 or height == 0:
            raise ValueError(f"{p}: invalid dimensions {width}x{height}")

        fields = _fields_from_field_mask(field_mask)
        has_xyz = bool(field_mask & _FIELD_MASK_XYZ)
        has_rgb = bool(field_mask & _FIELD_MASK_RGB)
        has_depth = bool(field_mask & _FIELD_MASK_D)

        dtype = _PM_CODE_TO_DTYPE.get(dtype_code)
        if dtype is None:
            raise ValueError(f"{p}: unknown dtype_code {dtype_code}")

        if color_dtype_code not in _PM_CODE_TO_COLOR_DTYPE:
            raise ValueError(f"{p}: unknown color_dtype_code {color_dtype_code}")
        color_dtype = _PM_CODE_TO_COLOR_DTYPE[color_dtype_code]
        _validate_color_meta(color_dtype, None, None, has_rgb)

        if depth_kind_code not in _PM_CODE_TO_DEPTH_KIND:
            raise ValueError(
                f"{p}: unsupported depth_kind_code {depth_kind_code} "
                "(only camera-local z_depth=1 is supported)"
            )
        depth_kind = _PM_CODE_TO_DEPTH_KIND[depth_kind_code]
        if has_depth and depth_kind != "z_depth":
            raise ValueError(f"{p}: 'D' field requires depth_kind_code=1 (z_depth)")
        if not has_depth and depth_kind is not None:
            raise ValueError(f"{p}: non-zero depth_kind_code when 'D' is absent")

        if policy_code not in _PM_CODE_TO_POLICY:
            raise ValueError(f"{p}: unknown xyz_depth_policy_code {policy_code}")
        policy = _PM_CODE_TO_POLICY[policy_code]
        if has_xyz and has_depth and policy is None:
            raise ValueError(f"{p}: XYZ+D file requires non-zero xyz_depth_policy_code")
        if not (has_xyz and has_depth) and policy is not None:
            raise ValueError(f"{p}: xyz_depth_policy_code must be 0 unless both XYZ and D present")

        has_valid_mask = bool(flags & _PM_FLAG_HAS_VALID_MASK)
        has_confidence = bool(flags & _PM_FLAG_HAS_CONFIDENCE)
        has_camera_id = bool(flags & _PM_FLAG_HAS_CAMERA_ID)
        has_ray_grid_id = bool(flags & _PM_FLAG_HAS_RAY_GRID_ID)

        if not has_camera_id:
            if camera_id_raw != 0:
                raise ValueError(f"{p}: camera_id must be 0 when has_camera_id flag is clear")
            camera_id = None
        else:
            camera_id = camera_id_raw

        if has_ray_grid_id:
            if not has_depth:
                raise ValueError(f"{p}: ray_grid_id flag set on point_map without 'D'")
            if not has_camera_id:
                raise ValueError(f"{p}: ray_grid_id requires has_camera_id flag")
            if ray_id_len == 0 or ray_id_len > 128:
                raise ValueError(f"{p}: invalid ray_grid_id byte length {ray_id_len}")
            pad = _align8_pad(ray_id_len)
            data_offset = _PM_HEADER_STRUCT.size + ray_id_len + pad
            if file_size < data_offset:
                raise ValueError(f"{p}: truncated ray_grid_id")
            raw_id = fh.read(ray_id_len)
            raw_pad = fh.read(pad)
            if any(b != 0 for b in raw_pad):
                raise ValueError(f"{p}: non-zero alignment padding after ray_grid_id")
            try:
                ray_grid_id = raw_id.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"{p}: ray_grid_id is not valid UTF-8") from exc
            _validate_ray_grid_id(ray_grid_id)
        else:
            if ray_id_len != 0:
                raise ValueError(f"{p}: ray_id_byte_len must be 0 when has_ray_grid_id is clear")
            ray_grid_id = None
            data_offset = _PM_HEADER_STRUCT.size

        (
            xyz_offset,
            depth_offset,
            confidence_offset,
            rgb_offset,
            valid_mask_offset,
            expected_size,
        ) = _compute_c4pm_layout(
            width=width,
            height=height,
            field_mask=field_mask,
            dtype=dtype,
            color_dtype=color_dtype,
            has_confidence=has_confidence,
            has_valid_mask=has_valid_mask,
            data_offset=data_offset,
        )
        if file_size != expected_size:
            raise ValueError(
                f"{p}: file size mismatch (actual {file_size} != expected {expected_size} bytes)"
            )

        # Verify inter-section alignment padding bytes are strictly zero.
        pixels = width * height
        geom_item = _PM_DTYPE_ELEM_SIZE[dtype]
        sections: list[tuple[int, int]] = []
        if xyz_offset is not None:
            sections.append((xyz_offset, pixels * 3 * geom_item))
        if depth_offset is not None:
            sections.append((depth_offset, pixels * geom_item))
        if confidence_offset is not None:
            sections.append((confidence_offset, pixels * geom_item))
        if rgb_offset is not None:
            assert color_dtype is not None
            sections.append((rgb_offset, pixels * 3 * _PM_COLOR_ELEM_SIZE[color_dtype]))
        if valid_mask_offset is not None:
            sections.append((valid_mask_offset, pixels))
        for idx in range(len(sections) - 1):
            sec_end = sections[idx][0] + sections[idx][1]
            next_start = sections[idx + 1][0]
            if next_start > sec_end:
                fh.seek(sec_end)
                gap = fh.read(next_start - sec_end)
                if any(b != 0 for b in gap):
                    raise ValueError(f"{p}: non-zero alignment padding between binary sections")

    return PointMapHeader(
        version=version,
        image_id=image_id,
        camera_id=camera_id,
        ray_grid_id=ray_grid_id,
        width=width,
        height=height,
        fields=fields,
        field_mask=field_mask,
        dtype=dtype,
        color_dtype=color_dtype,
        depth_kind=depth_kind,
        xyz_depth_consistency=policy,
        has_valid_mask=has_valid_mask,
        has_confidence=has_confidence,
        data_offset=data_offset,
        xyz_offset=xyz_offset,
        depth_offset=depth_offset,
        confidence_offset=confidence_offset,
        rgb_offset=rgb_offset,
        valid_mask_offset=valid_mask_offset,
        expected_file_size=expected_size,
    )


# --------------------------------------------------------------------------- #
# Zero-dependency manifest I/O + legacy v0 / v1 adapters
# --------------------------------------------------------------------------- #
def _is_unified_point_maps_raw(raw: Any) -> bool:
    return isinstance(raw, dict) and raw.get("extension") == POINT_MAP_EXT_NAME


def _is_legacy_v0_point_maps_raw(raw: Any) -> bool:
    return (
        isinstance(raw, dict)
        and "extension" not in raw
        and type(raw.get("version")) is int
        and raw.get("version") == POINT_MAPS_VERSION
        and isinstance(raw.get("images"), dict)
    )


def _read_unified_point_maps_json(path: Path) -> PointMapsManifest:
    if path.is_symlink():
        raise ValueError(f"{path}: symlink is not allowed")
    if not path.is_file():
        raise ValueError(f"{path}: expected a regular file")
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path}: invalid UTF-8: {exc}") from exc
    raw = _load_json_strict(text, path)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: manifest must be a JSON object")
    if raw.get("extension") != POINT_MAP_EXT_NAME:
        raise ValueError(f"{path}: unexpected extension {raw.get('extension')!r}")
    ver = raw.get("version")
    if _is_bool_like(ver) or type(ver) is not int or ver != POINT_MAP_MANIFEST_VERSION:
        raise ValueError(
            f"{path}: unsupported unified point_maps version {ver!r} "
            f"(expected {POINT_MAP_MANIFEST_VERSION})"
        )
    if raw.get("coordinate_frame", COORDINATE_FRAME) != COORDINATE_FRAME:
        raise ValueError(f"{path}: unsupported coordinate_frame {raw.get('coordinate_frame')!r}")
    length_unit = raw.get("length_unit", DEFAULT_LENGTH_UNIT)
    if not isinstance(length_unit, str) or not length_unit:
        raise ValueError(f"{path}: invalid length_unit {length_unit!r}")
    top_mpu = _validate_meters_per_unit(raw.get("meters_per_unit"), f"{path}: meters_per_unit")
    time_unit = raw.get("time_unit", POINT_MAP_TIME_UNIT)
    if time_unit != POINT_MAP_TIME_UNIT:
        raise ValueError(
            f"{path}: unsupported time_unit {time_unit!r} (expected {POINT_MAP_TIME_UNIT!r})"
        )
    top_clock_domain = _validate_optional_time_str(raw.get("clock_domain"), f"{path}: clock_domain")
    top_time_conv = _validate_optional_time_str(
        raw.get("time_convention"), f"{path}: time_convention"
    )
    entries = raw.get("point_maps")
    if not isinstance(entries, dict):
        raise ValueError(f"{path}: 'point_maps' must be a JSON object")
    out: dict[int, PointMapMeta] = {}
    for key, val in entries.items():
        if not isinstance(key, str):
            raise ValueError(f"{path}: point_maps key must be string, got {type(key).__name__}")
        norm_key = _normalize_image_id(key)
        meta = PointMapMeta.from_dict(val)
        if str(meta.image_id) != norm_key:
            raise ValueError(f"{path}: key {key!r} != entry image_id {meta.image_id}")
        out[meta.image_id] = meta
    return PointMapsManifest(
        point_maps=out,
        length_unit=length_unit,
        meters_per_unit=top_mpu,
        coordinate_frame=COORDINATE_FRAME,
        time_unit=POINT_MAP_TIME_UNIT,
        clock_domain=top_clock_domain,
        time_convention=top_time_conv,
        source_format="unified_v2",
    )


def _adapt_legacy_v0_manifest(model_path: Path) -> PointMapsManifest:
    v0 = read_point_map_index(model_path)
    out: dict[int, PointMapMeta] = {}
    mpus: set[float | None] = set()
    for key, entry in v0["images"].items():
        iid = int(key)
        mpu = entry["meters_per_unit"]
        mpus.add(mpu)
        out[iid] = PointMapMeta(
            image_id=iid,
            path=f"{POINT_MAPS_DIR}/{key}.npy",
            fields=("X", "Y", "Z"),
            pixel_domain=PixelDomain.identity(
                entry["width"],
                entry["height"],
                pixel_convention="integer_center",
            ),
            dtype="float32",
            meters_per_unit=mpu,
            has_valid_mask=False,
            has_confidence=False,
            provenance="legacy_point_map_v0",
            source_format="legacy_v0_npy",
            extra={
                k: v for k, v in entry.items() if k not in {"width", "height", "meters_per_unit"}
            },
        )
    common_mpu = next(iter(mpus)) if len(mpus) == 1 else None
    length_unit = "meter" if common_mpu == 1.0 else DEFAULT_LENGTH_UNIT
    return PointMapsManifest(
        point_maps=out,
        length_unit=length_unit,
        meters_per_unit=common_mpu,
        coordinate_frame=COORDINATE_FRAME,
        source_format="legacy_v0_npy",
    )


def _adapt_legacy_v1_depth_manifest(model_path: Path) -> PointMapsManifest:
    dep_path = model_path / DEPTH_MAPS_JSON
    raw_json = json.loads(dep_path.read_text(encoding="utf-8"))
    length_unit = raw_json.get("length_unit", DEFAULT_LENGTH_UNIT)
    dep_maps = load_depth_maps_manifest(model_path)
    mpu = 1.0 if length_unit == "meter" else None
    out: dict[int, PointMapMeta] = {}
    skipped: dict[int, str] = {}
    for iid, dmeta in dep_maps.items():
        if dmeta.depth_kind != "z_depth":
            skipped[iid] = (
                f"legacy depth_map for image {iid} has depth_kind={dmeta.depth_kind!r}; "
                "unified point_map 'D' supports only camera-local 'z_depth' "
                "(use colmap4d.ray_depth.read_image_ray_depth or depth_map_to_z_depth)"
            )
            continue
        out[iid] = PointMapMeta(
            image_id=dmeta.image_id,
            camera_id=dmeta.camera_id,
            path=dmeta.path,
            fields=("D",),
            pixel_domain=dmeta.pixel_domain,
            dtype=dmeta.dtype,
            depth_kind="z_depth",
            ray_grid_id=dmeta.ray_grid_id,
            meters_per_unit=mpu,
            has_valid_mask=dmeta.has_valid_mask,
            has_confidence=dmeta.has_confidence,
            provenance=dmeta.provenance or "legacy_depth_map_v1",
            source_format="legacy_v1_depth_map",
            extra=dict(dmeta.extra),
        )
    return PointMapsManifest(
        point_maps=out,
        length_unit=length_unit,
        meters_per_unit=mpu,
        coordinate_frame=COORDINATE_FRAME,
        source_format="legacy_v1_depth_map",
        skipped_legacy_image_ids=skipped,
    )


def load_point_maps_manifest(
    model_dir: str | Path,
    *,
    include_legacy: bool = True,
) -> PointMapsManifest:
    """Load unified ``point_maps.json`` (v2), optionally adapting legacy v0 ``.npy`` or v1 depth.

    Standard-library only (does not import NumPy). When no point-map/depth-map manifest is
    present, returns an empty :class:`PointMapsManifest`.
    """
    model_path = _validate_model_dir(model_dir)
    pm_path = model_path / POINT_MAPS_JSON
    if pm_path.is_symlink():
        raise ValueError(f"{pm_path}: symlink is not allowed")
    if pm_path.exists():
        if not pm_path.is_file():
            raise ValueError(f"{pm_path}: expected a regular file")
        try:
            text = pm_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{pm_path}: invalid UTF-8: {exc}") from exc
        raw = _load_json_strict(text, pm_path)
        if _is_unified_point_maps_raw(raw):
            return _read_unified_point_maps_json(pm_path)
        if _is_legacy_v0_point_maps_raw(raw):
            if not include_legacy:
                raise ValueError(
                    f"{pm_path}: found legacy v0 point_maps.json (version=1) "
                    "with include_legacy=False"
                )
            return _adapt_legacy_v0_manifest(model_path)
        raise ValueError(f"{pm_path}: unrecognized point_maps.json format")

    dep_path = model_path / DEPTH_MAPS_JSON
    if include_legacy and dep_path.exists():
        return _adapt_legacy_v1_depth_manifest(model_path)

    return PointMapsManifest()


def write_point_maps_manifest(
    model_dir: str | Path,
    point_maps: Mapping[int, PointMapMeta],
    *,
    length_unit: str = DEFAULT_LENGTH_UNIT,
    meters_per_unit: float | None = None,
    clock_domain: str | None = None,
    time_convention: str | None = None,
) -> Path:
    """Atomically write unified ``point_maps.json`` (``colmap4d.point_map``, version 2)."""
    if not isinstance(length_unit, str) or not length_unit:
        raise ValueError(f"invalid length_unit {length_unit!r}")
    top_mpu = _validate_meters_per_unit(meters_per_unit, "meters_per_unit")
    top_domain = _validate_optional_time_str(clock_domain, "clock_domain")
    top_conv = _validate_optional_time_str(time_convention, "time_convention")
    model_path = _validate_model_dir(model_dir)
    out = model_path / POINT_MAPS_JSON
    if out.is_symlink():
        raise ValueError(f"{out}: symlink is not allowed")
    if out.exists():
        if not out.is_file():
            raise ValueError(f"{out}: expected a regular file")
        existing_raw = _load_json_strict(out.read_text(encoding="utf-8"), out)
        if _is_legacy_v0_point_maps_raw(existing_raw):
            raise ValueError(
                f"{out}: refusing to overwrite legacy v0 point_maps.json; "
                "write unified point_maps to a new directory"
            )
    model_path.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "extension": POINT_MAP_EXT_NAME,
        "version": POINT_MAP_MANIFEST_VERSION,
        "coordinate_frame": COORDINATE_FRAME,
        "axes": COORDINATE_AXES,
        "length_unit": length_unit,
        "meters_per_unit": top_mpu,
        "time_unit": POINT_MAP_TIME_UNIT,
        "point_maps": {str(k): point_maps[k].to_dict() for k in sorted(point_maps)},
    }
    if top_domain is not None:
        payload["clock_domain"] = top_domain
    if top_conv is not None:
        payload["time_convention"] = top_conv
    index_bytes = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode("utf-8")
    tmp_path = _write_temp_file_and_fsync(
        model_path,
        prefix=".point_maps.",
        suffix=".json.tmp",
        writer=lambda f: f.write(index_bytes),
    )
    try:
        os.replace(tmp_path, out)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return out


# --------------------------------------------------------------------------- #
# Header <-> Manifest, RayGrid & BaseModel cross-checks (zero-dep)
# --------------------------------------------------------------------------- #
def _check_pm_header_matches_meta(header: PointMapHeader, meta: PointMapMeta) -> None:
    if header.image_id != meta.image_id:
        raise ValueError(f"point_map header image_id {header.image_id} != manifest {meta.image_id}")
    if header.camera_id != meta.camera_id:
        raise ValueError(
            f"point_map header camera_id {header.camera_id} != manifest {meta.camera_id}"
        )
    if header.ray_grid_id != meta.ray_grid_id:
        raise ValueError(
            f"point_map header ray_grid_id {header.ray_grid_id!r} != manifest {meta.ray_grid_id!r}"
        )
    if header.width != meta.pixel_domain.width or header.height != meta.pixel_domain.height:
        raise ValueError(
            f"point_map header shape ({header.height}, {header.width}) != "
            f"pixel_domain ({meta.pixel_domain.height}, {meta.pixel_domain.width})"
        )
    if header.fields != meta.fields:
        raise ValueError(f"point_map header fields {header.fields} != manifest {meta.fields}")
    if header.dtype != meta.dtype:
        raise ValueError(f"point_map header dtype {header.dtype!r} != manifest {meta.dtype!r}")
    if header.color_dtype != meta.color_dtype:
        raise ValueError(
            f"point_map header color_dtype {header.color_dtype!r} != manifest {meta.color_dtype!r}"
        )
    if header.depth_kind != meta.depth_kind:
        raise ValueError(
            f"point_map header depth_kind {header.depth_kind!r} != manifest {meta.depth_kind!r}"
        )
    if header.xyz_depth_consistency != meta.xyz_depth_consistency:
        raise ValueError(
            f"point_map header xyz_depth_consistency {header.xyz_depth_consistency!r} != "
            f"manifest {meta.xyz_depth_consistency!r}"
        )
    if header.has_valid_mask != meta.has_valid_mask:
        raise ValueError(
            f"point_map header has_valid_mask {header.has_valid_mask} != "
            f"manifest {meta.has_valid_mask}"
        )
    if header.has_confidence != meta.has_confidence:
        raise ValueError(
            f"point_map header has_confidence {header.has_confidence} != "
            f"manifest {meta.has_confidence}"
        )


def check_point_map_ray_grid_compatibility(
    point_map_meta: PointMapMeta,
    ray_grid_meta: RayGridMeta,
    *,
    base_model: BaseModel | None = None,
) -> None:
    """Strictly verify explicit ``ray_grid_id``, scope binding, and ``PixelDomain`` equality.

    Matching ``(H, W)`` shape alone NEVER implies same pixel domain.
    """
    if point_map_meta.ray_grid_id is None:
        raise ValueError(
            f"point_map for image {point_map_meta.image_id} does not declare a ray_grid_id "
            "(implicit ray_grid binding is forbidden)"
        )
    if point_map_meta.ray_grid_id != ray_grid_meta.ray_grid_id:
        raise ValueError(
            f"point_map for image {point_map_meta.image_id} references ray_grid_id "
            f"{point_map_meta.ray_grid_id!r}, not {ray_grid_meta.ray_grid_id!r}"
        )
    if point_map_meta.camera_id is None:
        raise ValueError(
            f"point_map for image {point_map_meta.image_id} requires camera_id when referencing "
            f"ray_grid {ray_grid_meta.ray_grid_id!r}"
        )
    if not ray_grid_meta.binding.allows(
        image_id=point_map_meta.image_id, camera_id=point_map_meta.camera_id
    ):
        raise ValueError(
            f"ray_grid {ray_grid_meta.ray_grid_id!r} ({ray_grid_meta.binding}) does not permit "
            f"image_id={point_map_meta.image_id}, camera_id={point_map_meta.camera_id}"
        )
    if not point_map_meta.pixel_domain.matches(ray_grid_meta.pixel_domain):
        raise ValueError(
            f"pixel_domain mismatch between point_map (image {point_map_meta.image_id}) and "
            f"ray_grid {ray_grid_meta.ray_grid_id!r}; matching (H, W) shape alone never implies "
            "the same pixel domain"
        )
    if base_model is not None:
        _check_point_map_against_base_model(point_map_meta, base_model)


def _check_point_map_against_base_model(meta: PointMapMeta, base_model: BaseModel) -> None:
    img = base_model.images.get(meta.image_id)
    if img is None:
        raise ValueError(f"point_map references missing IMAGE_ID {meta.image_id}")
    if meta.camera_id is not None and img.camera_id != meta.camera_id:
        raise ValueError(
            f"point_map for image {meta.image_id} declares camera_id {meta.camera_id} "
            f"!= model image camera_id {img.camera_id}"
        )
    cam_id = meta.camera_id if meta.camera_id is not None else img.camera_id
    cam = base_model.cameras.get(cam_id)
    if cam is None:
        raise ValueError(
            f"point_map for image {meta.image_id} references missing CAMERA_ID {cam_id}"
        )
    if meta.pixel_domain.source_width != cam.width or meta.pixel_domain.source_height != cam.height:
        raise ValueError(
            f"point_map for image {meta.image_id} source dimensions "
            f"({meta.pixel_domain.source_width}x{meta.pixel_domain.source_height}) != "
            f"camera {cam.id} ({cam.width}x{cam.height})"
        )


# --------------------------------------------------------------------------- #
# Array validation, XYZ+D consistency & binary .c4pm I/O (lazy NumPy)
# --------------------------------------------------------------------------- #
def _resolve_xyz_depth_tols(
    dtype_name: str, atol: float | None, rtol: float | None
) -> tuple[float, float]:
    default_tol = _DEFAULT_XYZ_DEPTH_TOL[dtype_name]
    resolved_atol = default_tol if atol is None else _check_finite_float(atol, "xyz_depth_atol")
    resolved_rtol = default_tol if rtol is None else _check_finite_float(rtol, "xyz_depth_rtol")
    if resolved_atol < 0.0 or resolved_rtol < 0.0:
        raise ValueError("xyz_depth_atol and xyz_depth_rtol must be >= 0")
    return resolved_atol, resolved_rtol


def _check_xyz_depth_chunk_consistency(
    xyz_chunk,
    depth_chunk,
    valid_chunk,
    np_mod,
    *,
    atol: float,
    rtol: float,
) -> tuple[int, float]:
    """Return ``(mismatch_count, max_abs_diff)`` between ``XYZ[..., 2]`` and ``D`` on valid px."""
    if not np_mod.any(valid_chunk):
        return 0, 0.0
    z_vals = xyz_chunk[valid_chunk, 2].astype(np_mod.float64)
    d_vals = depth_chunk[valid_chunk].astype(np_mod.float64)
    diff = np_mod.abs(d_vals - z_vals)
    limit = atol + rtol * np_mod.maximum(np_mod.abs(d_vals), np_mod.abs(z_vals))
    bad = diff > limit
    bad_count = int(np_mod.count_nonzero(bad))
    max_diff = float(np_mod.max(diff)) if diff.size else 0.0
    return bad_count, max_diff


def _validate_point_map_arrays_chunked(
    *,
    xyz,
    depth,
    rgb,
    valid_mask,
    confidence,
    dtype_name: str,
    color_dtype: str | None,
    xyz_depth_consistency: str | None,
    xyz_depth_atol: float | None,
    xyz_depth_rtol: float | None,
    context: str,
    np_mod,
) -> tuple[int, float]:
    """Validate point_map array values in bounded 256-row chunks.

    Returns ``(xyz_depth_mismatch_count, xyz_depth_max_diff)`` for callers that record
    warnings under ``prefer_xyz`` / ``prefer_depth``.
    """
    ref = xyz if xyz is not None else depth
    assert ref is not None
    height = int(ref.shape[0])
    atol, rtol = _resolve_xyz_depth_tols(dtype_name, xyz_depth_atol, xyz_depth_rtol)
    total_mismatch = 0
    max_diff = 0.0

    for start in range(0, height, _VALIDATE_CHUNK_ROWS):
        end = min(start + _VALIDATE_CHUNK_ROWS, height)
        vm_c = valid_mask[start:end] if valid_mask is not None else None
        xyz_c = xyz[start:end] if xyz is not None else None
        dep_c = depth[start:end] if depth is not None else None
        rgb_c = rgb[start:end] if rgb is not None else None
        conf_c = confidence[start:end] if confidence is not None else None

        if vm_c is not None:
            active = np_mod.asarray(vm_c, dtype=bool)
            if xyz_c is not None:
                if np_mod.any(active) and not np_mod.all(np_mod.isfinite(xyz_c[active])):
                    raise ValueError(f"{context}: valid XYZ pixels contain non-finite values")
            if dep_c is not None:
                if np_mod.any(active) and not np_mod.all(np_mod.isfinite(dep_c[active])):
                    raise ValueError(f"{context}: valid D pixels contain non-finite values")
        else:
            # Implicit NaN sentinel mode: reject +/-Inf and partial-NaN strictly.
            active_xyz = None
            active_dep = None
            if xyz_c is not None:
                if np_mod.isinf(xyz_c).any():
                    raise ValueError(
                        f"{context}: XYZ contains +/-inf; invalid samples must be all-NaN"
                    )
                nan_xyz = np_mod.isnan(xyz_c)
                if np_mod.any(nan_xyz.any(axis=-1) != nan_xyz.all(axis=-1)):
                    raise ValueError(
                        f"{context}: XYZ contains partial-NaN pixel(s); "
                        "invalid samples must be all-NaN"
                    )
                active_xyz = ~nan_xyz.all(axis=-1)
            if dep_c is not None:
                if np_mod.isinf(dep_c).any():
                    raise ValueError(f"{context}: D contains +/-inf; invalid samples must be NaN")
                active_dep = ~np_mod.isnan(dep_c)
            if active_xyz is not None and active_dep is not None:
                if xyz_depth_consistency == "strict" and np_mod.any(active_xyz != active_dep):
                    raise ValueError(
                        f"{context}: XYZ and D NaN validity masks disagree under "
                        "xyz_depth_consistency='strict'"
                    )
                active = active_xyz & active_dep
            elif active_xyz is not None:
                active = active_xyz
            else:
                assert active_dep is not None
                active = active_dep

        if xyz_c is not None and dep_c is not None:
            bad_c, diff_c = _check_xyz_depth_chunk_consistency(
                xyz_c, dep_c, active, np_mod, atol=atol, rtol=rtol
            )
            total_mismatch += bad_c
            if diff_c > max_diff:
                max_diff = diff_c
            if xyz_depth_consistency == "strict" and bad_c > 0:
                raise ValueError(
                    f"{context}: XYZ Z-coordinate and D (z_depth) disagree on {bad_c} pixel(s) "
                    f"(max |D - Z|={diff_c:.6g}, atol={atol}, rtol={rtol}); "
                    "pass xyz_depth_consistency='prefer_xyz' or 'prefer_depth' if intentional"
                )

        if rgb_c is not None and color_dtype == "float32":
            if np_mod.isinf(rgb_c).any():
                raise ValueError(f"{context}: float32 RGB contains +/-inf values")
            if np_mod.any(active):
                act_rgb = rgb_c[active]
                if not np_mod.all(np_mod.isfinite(act_rgb)):
                    raise ValueError(f"{context}: valid float32 RGB pixels contain NaN/Inf")
                if np_mod.any((act_rgb < 0.0) | (act_rgb > 1.0)):
                    raise ValueError(
                        f"{context}: float32 RGB values must lie within [0.0, 1.0] "
                        f"(got min={float(np_mod.min(act_rgb)):.6g}, "
                        f"max={float(np_mod.max(act_rgb)):.6g})"
                    )

        if conf_c is not None:
            if np_mod.isinf(conf_c).any():
                raise ValueError(f"{context}: confidence contains +/-inf values")
            if np_mod.any(active) and not np_mod.all(np_mod.isfinite(conf_c[active])):
                raise ValueError(f"{context}: valid pixels contain non-finite confidence values")

    return total_mismatch, max_diff


def _prepare_write_arrays(
    *,
    fields: str | Sequence[str] | None,
    xyz: Any | None,
    rgb: Any | None,
    depth: Any | None,
    data: Any | None,
    valid_mask: Any | None,
    confidence: Any | None,
    dtype: str,
    color_dtype: str | None,
    color_space: str | None,
    depth_kind: str | None,
    xyz_depth_consistency: str | None,
    xyz_depth_atol: float | None,
    xyz_depth_rtol: float | None,
    context: str,
) -> tuple[
    tuple[str, ...],
    str | None,
    str | None,
    str | None,
    str | None,
    str | None,
    Any | None,
    Any | None,
    Any | None,
    Any | None,
    Any | None,
    int,
    int,
]:
    np = _import_numpy()
    if dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"dtype must be one of {SUPPORTED_DTYPES}, got {dtype!r}")
    geom_dt = np.dtype(_PM_DTYPE_LE_STR[dtype])

    if data is not None:
        if xyz is not None or rgb is not None or depth is not None:
            raise ValueError(
                "pass either interleaved `data` OR named `xyz`/`rgb`/`depth`, not both"
            )
        if fields is None:
            raise ValueError("`fields` is required when passing interleaved `data`")
        norm_fields = normalize_point_map_fields(fields)
        raw_data = np.asarray(data)
        if raw_data.ndim != 3 or raw_data.shape[2] != len(norm_fields):
            raise ValueError(
                f"data shape {raw_data.shape} does not match fields {norm_fields} "
                f"(expected (H, W, {len(norm_fields)}))"
            )
        h, w = int(raw_data.shape[0]), int(raw_data.shape[1])
        if h <= 0 or w <= 0:
            raise ValueError(f"data must have positive H and W, got {(h, w)}")
        ch = 0
        if "X" in norm_fields:
            xyz = raw_data[..., ch : ch + 3]
            ch += 3
        if "R" in norm_fields:
            rgb = raw_data[..., ch : ch + 3]
            ch += 3
            if color_dtype is None:
                color_dtype = "float32"
        if "D" in norm_fields:
            depth = raw_data[..., ch]
            ch += 1
    else:
        inferred: list[str] = []
        if xyz is not None:
            inferred.extend(("X", "Y", "Z"))
        if rgb is not None:
            inferred.extend(("R", "G", "B"))
        if depth is not None:
            inferred.append("D")
        if not inferred:
            raise ValueError("must provide at least one geometry array (`xyz` and/or `depth`)")
        if fields is None:
            norm_fields = normalize_point_map_fields(tuple(inferred))
        else:
            norm_fields = normalize_point_map_fields(fields)
            if norm_fields != tuple(inferred):
                raise ValueError(
                    f"declared fields {norm_fields} do not match provided arrays {tuple(inferred)}"
                )

    has_xyz = "X" in norm_fields
    has_rgb = "R" in norm_fields
    has_depth = "D" in norm_fields

    dkind = _validate_depth_kind(depth_kind, has_depth)
    policy = _validate_xyz_depth_policy(xyz_depth_consistency, has_xyz, has_depth)

    xyz_arr = None
    depth_arr = None
    rgb_arr = None
    h = w = 0

    if has_xyz:
        raw_xyz = np.asarray(xyz)
        if raw_xyz.dtype.hasobject or not np.issubdtype(raw_xyz.dtype, np.floating):
            raise ValueError(f"xyz must be a floating-point array, got dtype {raw_xyz.dtype!r}")
        if (
            raw_xyz.ndim != 3
            or raw_xyz.shape[2] != 3
            or raw_xyz.shape[0] <= 0
            or raw_xyz.shape[1] <= 0
        ):
            raise ValueError(f"xyz must have non-empty shape (H, W, 3), got {raw_xyz.shape}")
        xyz_arr = np.ascontiguousarray(raw_xyz, dtype=geom_dt)
        h, w = int(xyz_arr.shape[0]), int(xyz_arr.shape[1])

    if has_depth:
        raw_dep = np.asarray(depth)
        if raw_dep.dtype.hasobject or not np.issubdtype(raw_dep.dtype, np.floating):
            raise ValueError(f"depth must be a floating-point array, got dtype {raw_dep.dtype!r}")
        if raw_dep.ndim == 3 and raw_dep.shape[2] == 1:
            raw_dep = raw_dep[..., 0]
        if raw_dep.ndim != 2 or raw_dep.shape[0] <= 0 or raw_dep.shape[1] <= 0:
            raise ValueError(f"depth must have non-empty shape (H, W), got {raw_dep.shape}")
        depth_arr = np.ascontiguousarray(raw_dep, dtype=geom_dt)
        if h == 0:
            h, w = int(depth_arr.shape[0]), int(depth_arr.shape[1])
        elif depth_arr.shape != (h, w):
            raise ValueError(f"depth shape {depth_arr.shape} != expected {(h, w)}")

    resolved_cdtype: str | None = None
    resolved_crange: str | None = None
    resolved_cspace: str | None = None
    if has_rgb:
        raw_rgb = np.asarray(rgb)
        if raw_rgb.dtype.hasobject:
            raise ValueError("rgb object arrays are forbidden")
        if raw_rgb.ndim != 3 or raw_rgb.shape != (h, w, 3):
            raise ValueError(f"rgb must have shape {(h, w, 3)}, got {raw_rgb.shape}")
        if color_dtype is None:
            if raw_rgb.dtype == np.uint8:
                inferred_cdtype = "uint8"
            elif np.issubdtype(raw_rgb.dtype, np.floating):
                inferred_cdtype = "float32"
            else:
                raise ValueError(
                    f"ambiguous rgb dtype {raw_rgb.dtype!r}; pass uint8 [0,255], float [0,1], "
                    "or specify color_dtype explicitly"
                )
        else:
            inferred_cdtype = color_dtype
        resolved_cdtype, resolved_crange, resolved_cspace = _validate_color_meta(
            inferred_cdtype, None, color_space, True
        )
        if resolved_cdtype == "uint8":
            if np.issubdtype(raw_rgb.dtype, np.floating) or raw_rgb.dtype == np.bool_:
                raise ValueError(
                    f"color_dtype='uint8' requires integer RGB in [0, 255], got {raw_rgb.dtype!r}"
                )
            if raw_rgb.dtype != np.uint8:
                if np.any((raw_rgb < 0) | (raw_rgb > 255)):
                    raise ValueError("uint8 RGB values must lie within [0, 255]")
            rgb_arr = np.ascontiguousarray(raw_rgb, dtype=np.uint8)
        else:
            if not np.issubdtype(raw_rgb.dtype, np.floating):
                raise ValueError(
                    "color_dtype='float32' requires floating RGB in [0.0, 1.0], "
                    f"got {raw_rgb.dtype!r}"
                )
            rgb_arr = np.ascontiguousarray(raw_rgb, dtype=np.dtype("<f4"))
    else:
        _validate_color_meta(color_dtype, None, color_space, False)

    mask_arr = None
    if valid_mask is not None:
        raw_mask = np.asarray(valid_mask)
        if raw_mask.dtype.hasobject:
            raise ValueError("valid_mask object arrays are forbidden")
        if raw_mask.shape != (h, w):
            raise ValueError(f"valid_mask shape {raw_mask.shape} != {(h, w)}")
        if raw_mask.dtype != np.bool_ and not np.all((raw_mask == 0) | (raw_mask == 1)):
            raise ValueError("valid_mask values must be bool or 0/1")
        mask_arr = np.ascontiguousarray(raw_mask, dtype=bool)

    conf_arr = None
    if confidence is not None:
        raw_conf = np.asarray(confidence)
        if raw_conf.dtype.hasobject or not np.issubdtype(raw_conf.dtype, np.floating):
            raise ValueError(
                f"confidence must be a floating-point array, got dtype {raw_conf.dtype!r}"
            )
        if raw_conf.shape != (h, w):
            raise ValueError(f"confidence shape {raw_conf.shape} != {(h, w)}")
        conf_arr = np.ascontiguousarray(raw_conf, dtype=geom_dt)

    _validate_point_map_arrays_chunked(
        xyz=xyz_arr,
        depth=depth_arr,
        rgb=rgb_arr,
        valid_mask=mask_arr,
        confidence=conf_arr,
        dtype_name=dtype,
        color_dtype=resolved_cdtype,
        xyz_depth_consistency=policy,
        xyz_depth_atol=xyz_depth_atol,
        xyz_depth_rtol=xyz_depth_rtol,
        context=context,
        np_mod=np,
    )

    return (
        norm_fields,
        resolved_cdtype,
        resolved_crange,
        resolved_cspace,
        dkind,
        policy,
        xyz_arr,
        depth_arr,
        rgb_arr,
        mask_arr,
        conf_arr,
        h,
        w,
    )


def _write_c4pm_to_stream(
    fh,
    *,
    image_id: int,
    camera_id: int | None,
    ray_grid_id: str | None,
    fields: tuple[str, ...],
    dtype: str,
    color_dtype: str | None,
    depth_kind: str | None,
    xyz_depth_consistency: str | None,
    xyz_arr,
    depth_arr,
    rgb_arr,
    mask_arr,
    conf_arr,
    width: int,
    height: int,
    np_mod,
) -> None:
    field_mask = _field_mask_from_fields(fields)
    flags = 0
    if mask_arr is not None:
        flags |= _PM_FLAG_HAS_VALID_MASK
    if conf_arr is not None:
        flags |= _PM_FLAG_HAS_CONFIDENCE
    if camera_id is not None:
        flags |= _PM_FLAG_HAS_CAMERA_ID
    if ray_grid_id is not None:
        flags |= _PM_FLAG_HAS_RAY_GRID_ID
        id_bytes = ray_grid_id.encode("utf-8")
        id_pad = _align8_pad(len(id_bytes))
    else:
        id_bytes = b""
        id_pad = 0

    head = _PM_HEADER_STRUCT.pack(
        POINT_MAP_MAGIC,
        POINT_MAP_BINARY_VERSION,
        field_mask,
        flags,
        _PM_DTYPE_TO_CODE[dtype],
        _PM_COLOR_DTYPE_TO_CODE[color_dtype],
        _PM_DEPTH_KIND_TO_CODE[depth_kind],
        _PM_POLICY_TO_CODE[xyz_depth_consistency],
        len(id_bytes),
        width,
        height,
        image_id,
        0 if camera_id is None else camera_id,
        0,
    )
    fh.write(head)
    pos = len(head)
    if id_bytes:
        fh.write(id_bytes)
        pos += len(id_bytes)
        if id_pad:
            fh.write(b"\x00" * id_pad)
            pos += id_pad

    def _write_section(arr_bytes: bytes) -> None:
        nonlocal pos
        pad = _align8_pad(pos)
        if pad:
            fh.write(b"\x00" * pad)
            pos += pad
        fh.write(arr_bytes)
        pos += len(arr_bytes)

    if xyz_arr is not None:
        _write_section(xyz_arr.tobytes(order="C"))
    if depth_arr is not None:
        _write_section(depth_arr.tobytes(order="C"))
    if conf_arr is not None:
        _write_section(conf_arr.tobytes(order="C"))
    if rgb_arr is not None:
        _write_section(rgb_arr.tobytes(order="C"))
    if mask_arr is not None:
        _write_section(mask_arr.astype(np_mod.uint8, copy=False).tobytes(order="C"))


def write_point_map_file(
    path: str | Path,
    *,
    image_id: int,
    fields: str | Sequence[str] | None = None,
    xyz: Any | None = None,
    rgb: Any | None = None,
    depth: Any | None = None,
    data: Any | None = None,
    valid_mask: Any | None = None,
    confidence: Any | None = None,
    camera_id: int | None = None,
    ray_grid_id: str | None = None,
    dtype: str = "float32",
    color_dtype: str | None = None,
    color_space: str | None = None,
    depth_kind: str | None = None,
    xyz_depth_consistency: str | None = None,
    xyz_depth_atol: float | None = None,
    xyz_depth_rtol: float | None = None,
) -> Path:
    """Atomically write one binary ``.c4pm`` unified point map file."""
    np = _import_numpy()
    iid = _check_uint32(image_id, "image_id")
    cid = None if camera_id is None else _check_uint32(camera_id, "camera_id")
    if ray_grid_id is not None:
        _validate_ray_grid_id(ray_grid_id)
        if cid is None:
            raise ValueError("camera_id is required when ray_grid_id is set")

    (
        norm_fields,
        resolved_cdtype,
        _crange,
        _cspace,
        dkind,
        policy,
        xyz_arr,
        depth_arr,
        rgb_arr,
        mask_arr,
        conf_arr,
        h,
        w,
    ) = _prepare_write_arrays(
        fields=fields,
        xyz=xyz,
        rgb=rgb,
        depth=depth,
        data=data,
        valid_mask=valid_mask,
        confidence=confidence,
        dtype=dtype,
        color_dtype=color_dtype,
        color_space=color_space,
        depth_kind=depth_kind,
        xyz_depth_consistency=xyz_depth_consistency,
        xyz_depth_atol=xyz_depth_atol,
        xyz_depth_rtol=xyz_depth_rtol,
        context=str(path),
    )
    if ray_grid_id is not None and "D" not in norm_fields:
        raise ValueError("ray_grid_id must not be set on XYZ-only point_maps")

    out = Path(path)
    if out.is_symlink():
        raise ValueError(f"{out}: symlink is not allowed")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = _write_temp_file_and_fsync(
        out.parent,
        prefix=f".{out.stem}.",
        suffix=".c4pm.tmp",
        writer=lambda fh: _write_c4pm_to_stream(
            fh,
            image_id=iid,
            camera_id=cid,
            ray_grid_id=ray_grid_id,
            fields=norm_fields,
            dtype=dtype,
            color_dtype=resolved_cdtype,
            depth_kind=dkind,
            xyz_depth_consistency=policy,
            xyz_arr=xyz_arr,
            depth_arr=depth_arr,
            rgb_arr=rgb_arr,
            mask_arr=mask_arr,
            conf_arr=conf_arr,
            width=w,
            height=h,
            np_mod=np,
        ),
    )
    try:
        os.replace(tmp, out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return out


def rewrite_point_map_file_identity(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    image_id: int,
    camera_id: int | None,
    ray_grid_id: str | None,
) -> PointMapHeader:
    """Zero-dep, bit-exact copy of ``.c4pm`` updating header IDs."""
    iid = _check_uint32(image_id, "image_id")
    cid = None if camera_id is None else _check_uint32(camera_id, "camera_id")
    src = Path(src_path)
    dst = Path(dst_path)
    if dst.is_symlink():
        raise ValueError(f"{dst}: symlink is not allowed")

    old = read_point_map_header(src)
    has_depth = bool(old.field_mask & _FIELD_MASK_D)
    if ray_grid_id is not None:
        _validate_ray_grid_id(ray_grid_id)
        if not has_depth:
            raise ValueError("ray_grid_id must not be set on XYZ-only point_maps")
        if cid is None:
            raise ValueError("camera_id is required when ray_grid_id is set")

    flags = 0
    if old.has_valid_mask:
        flags |= _PM_FLAG_HAS_VALID_MASK
    if old.has_confidence:
        flags |= _PM_FLAG_HAS_CONFIDENCE
    if cid is not None:
        flags |= _PM_FLAG_HAS_CAMERA_ID
    if ray_grid_id is not None:
        flags |= _PM_FLAG_HAS_RAY_GRID_ID
        id_bytes = ray_grid_id.encode("utf-8")
        id_pad = _align8_pad(len(id_bytes))
    else:
        id_bytes = b""
        id_pad = 0

    head = _PM_HEADER_STRUCT.pack(
        POINT_MAP_MAGIC,
        POINT_MAP_BINARY_VERSION,
        old.field_mask,
        flags,
        _PM_DTYPE_TO_CODE[old.dtype],
        _PM_COLOR_DTYPE_TO_CODE[old.color_dtype],
        _PM_DEPTH_KIND_TO_CODE[old.depth_kind],
        _PM_POLICY_TO_CODE[old.xyz_depth_consistency],
        len(id_bytes),
        old.width,
        old.height,
        iid,
        0 if cid is None else cid,
        0,
    )

    pixels = old.width * old.height
    geom_item = _PM_DTYPE_ELEM_SIZE[old.dtype]
    sections: list[tuple[int, int]] = []
    if old.xyz_offset is not None:
        sections.append((old.xyz_offset, pixels * 3 * geom_item))
    if old.depth_offset is not None:
        sections.append((old.depth_offset, pixels * geom_item))
    if old.confidence_offset is not None:
        sections.append((old.confidence_offset, pixels * geom_item))
    if old.rgb_offset is not None:
        assert old.color_dtype is not None
        sections.append((old.rgb_offset, pixels * 3 * _PM_COLOR_ELEM_SIZE[old.color_dtype]))
    if old.valid_mask_offset is not None:
        sections.append((old.valid_mask_offset, pixels))

    def _copy_sections(fh) -> None:
        fh.write(head)
        pos = len(head)
        if id_bytes:
            fh.write(id_bytes)
            pos += len(id_bytes)
            if id_pad:
                fh.write(b"\x00" * id_pad)
                pos += id_pad
        with src.open("rb") as src_fh:
            for sec_off, sec_len in sections:
                pad = _align8_pad(pos)
                if pad:
                    fh.write(b"\x00" * pad)
                    pos += pad
                src_fh.seek(sec_off)
                remaining = sec_len
                while remaining > 0:
                    chunk = src_fh.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise ValueError(f"{src}: unexpected EOF while copying .c4pm payload")
                    fh.write(chunk)
                    remaining -= len(chunk)
                pos += sec_len

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = _write_temp_file_and_fsync(
        dst.parent,
        prefix=f".{dst.stem}.",
        suffix=".c4pm.tmp",
        writer=_copy_sections,
    )
    try:
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return read_point_map_header(dst)


def read_point_map_file(
    path: str | Path,
    *,
    validate_values: bool = True,
    mmap_mode: str | None = None,
    xyz_depth_atol: float | None = None,
    xyz_depth_rtol: float | None = None,
) -> tuple[PointMapHeader, dict[str, Any]]:
    """Read one ``.c4pm`` binary file, returning ``(header, arrays_dict)``.

    ``mmap_mode`` may be ``None`` (in-memory copy), ``"r"`` (read-only zero-copy memmap), or
    ``"c"`` (copy-on-write memmap). Validation runs in bounded 256-row chunks.
    """
    if mmap_mode not in _ALLOWED_MMAP_MODES:
        raise ValueError(f"unsupported mmap_mode {mmap_mode!r}; expected 'r', 'c', or None")
    np = _import_numpy()
    p = Path(path)
    header = read_point_map_header(p)
    geom_dt = np.dtype(_PM_DTYPE_LE_STR[header.dtype])
    h, w = header.height, header.width
    pixels = h * w

    memmaps: list[Any] = []
    xyz_arr = depth_arr = conf_arr = rgb_arr = mask_arr = None

    try:
        if mmap_mode is not None:
            if header.xyz_offset is not None:
                xyz_arr = np.memmap(
                    p, dtype=geom_dt, mode=mmap_mode, offset=header.xyz_offset, shape=(h, w, 3)
                )
                memmaps.append(xyz_arr)
            if header.depth_offset is not None:
                depth_arr = np.memmap(
                    p, dtype=geom_dt, mode=mmap_mode, offset=header.depth_offset, shape=(h, w)
                )
                memmaps.append(depth_arr)
            if header.confidence_offset is not None:
                conf_arr = np.memmap(
                    p,
                    dtype=geom_dt,
                    mode=mmap_mode,
                    offset=header.confidence_offset,
                    shape=(h, w),
                )
                memmaps.append(conf_arr)
            if header.rgb_offset is not None:
                assert header.color_dtype is not None
                rgb_dt = np.dtype(_PM_COLOR_LE_STR[header.color_dtype])
                rgb_arr = np.memmap(
                    p, dtype=rgb_dt, mode=mmap_mode, offset=header.rgb_offset, shape=(h, w, 3)
                )
                memmaps.append(rgb_arr)
            if header.valid_mask_offset is not None:
                raw_mask = np.memmap(
                    p,
                    dtype=np.uint8,
                    mode=mmap_mode,
                    offset=header.valid_mask_offset,
                    shape=(h, w),
                )
                memmaps.append(raw_mask)
                for start in range(0, h, _VALIDATE_CHUNK_ROWS):
                    chunk = raw_mask[start : start + _VALIDATE_CHUNK_ROWS]
                    if not np.all((chunk == 0) | (chunk == 1)):
                        raise ValueError(f"{p}: valid_mask bytes must be strictly 0 or 1")
                mask_arr = raw_mask.view(np.bool_)
        else:
            raw = p.read_bytes()
            if len(raw) != header.expected_file_size:
                raise ValueError(
                    f"{p}: file size changed during read "
                    f"({len(raw)} != {header.expected_file_size})"
                )
            if header.xyz_offset is not None:
                xyz_arr = (
                    np.frombuffer(raw, dtype=geom_dt, count=pixels * 3, offset=header.xyz_offset)
                    .reshape(h, w, 3)
                    .copy()
                )
            if header.depth_offset is not None:
                depth_arr = (
                    np.frombuffer(raw, dtype=geom_dt, count=pixels, offset=header.depth_offset)
                    .reshape(h, w)
                    .copy()
                )
            if header.confidence_offset is not None:
                conf_arr = (
                    np.frombuffer(raw, dtype=geom_dt, count=pixels, offset=header.confidence_offset)
                    .reshape(h, w)
                    .copy()
                )
            if header.rgb_offset is not None:
                assert header.color_dtype is not None
                rgb_dt = np.dtype(_PM_COLOR_LE_STR[header.color_dtype])
                rgb_arr = (
                    np.frombuffer(raw, dtype=rgb_dt, count=pixels * 3, offset=header.rgb_offset)
                    .reshape(h, w, 3)
                    .copy()
                )
            if header.valid_mask_offset is not None:
                raw_mask = np.frombuffer(
                    raw, dtype=np.uint8, count=pixels, offset=header.valid_mask_offset
                ).reshape(h, w)
                if not np.all((raw_mask == 0) | (raw_mask == 1)):
                    raise ValueError(f"{p}: valid_mask bytes must be strictly 0 or 1")
                mask_arr = raw_mask.astype(bool)

        if validate_values:
            _validate_point_map_arrays_chunked(
                xyz=xyz_arr,
                depth=depth_arr,
                rgb=rgb_arr,
                valid_mask=mask_arr,
                confidence=conf_arr,
                dtype_name=header.dtype,
                color_dtype=header.color_dtype,
                xyz_depth_consistency=header.xyz_depth_consistency,
                xyz_depth_atol=xyz_depth_atol,
                xyz_depth_rtol=xyz_depth_rtol,
                context=str(p),
                np_mod=np,
            )
    except BaseException:
        for mm in memmaps:
            _close_memmap(mm, np)
        raise

    return header, {
        "xyz": xyz_arr,
        "depth": depth_arr,
        "rgb": rgb_arr,
        "valid_mask": mask_arr,
        "confidence": conf_arr,
        "_memmaps": tuple(memmaps),
    }


# --------------------------------------------------------------------------- #
# Model-directory unified read / write APIs
# --------------------------------------------------------------------------- #
def write_unified_point_map(
    model_dir: str | Path,
    *,
    image_id: int,
    pixel_domain: PixelDomain,
    fields: str | Sequence[str] | None = None,
    xyz: Any | None = None,
    rgb: Any | None = None,
    depth: Any | None = None,
    data: Any | None = None,
    valid_mask: Any | None = None,
    confidence: Any | None = None,
    camera_id: int | None = None,
    ray_grid_id: str | None = None,
    dtype: str = "float32",
    color_dtype: str | None = None,
    color_space: str | None = None,
    depth_kind: str | None = None,
    xyz_depth_consistency: str | None = None,
    xyz_depth_atol: float | None = None,
    xyz_depth_rtol: float | None = None,
    meters_per_unit: float | None = None,
    length_unit: str | None = None,
    time_ns: int | None = None,
    time_source: str | None = None,
    clock_domain: str | None = None,
    time_convention: str | None = None,
    manifest_clock_domain: str | None = None,
    manifest_time_convention: str | None = None,
    relpath: str | None = None,
    provenance: str | None = None,
    extra: Mapping[str, Any] | None = None,
    check_ray_grid: bool = True,
) -> PointMapMeta:
    """Validate and atomically write one unified ``.c4pm`` file and upsert ``point_maps.json``.

    Never emits standalone ``depth_maps.json`` / ``.c4dep`` files and refuses to overwrite an
    existing legacy v0 ``point_maps.json`` (``version = 1``).
    """
    np = _import_numpy()
    iid = _check_uint32(image_id, "image_id")
    cid = None if camera_id is None else _check_uint32(camera_id, "camera_id")
    if not isinstance(pixel_domain, PixelDomain):
        raise ValueError("pixel_domain must be a PixelDomain instance")
    mpu = _validate_meters_per_unit(meters_per_unit, "meters_per_unit")
    resolved_unit = (
        ("meter" if mpu == 1.0 else DEFAULT_LENGTH_UNIT) if length_unit is None else length_unit
    )
    if not isinstance(resolved_unit, str) or not resolved_unit:
        raise ValueError(f"invalid length_unit {resolved_unit!r}")
    req_m_domain = _validate_optional_time_str(manifest_clock_domain, "manifest_clock_domain")
    req_m_conv = _validate_optional_time_str(manifest_time_convention, "manifest_time_convention")

    (
        norm_fields,
        resolved_cdtype,
        resolved_crange,
        resolved_cspace,
        dkind,
        policy,
        xyz_arr,
        depth_arr,
        rgb_arr,
        mask_arr,
        conf_arr,
        h,
        w,
    ) = _prepare_write_arrays(
        fields=fields,
        xyz=xyz,
        rgb=rgb,
        depth=depth,
        data=data,
        valid_mask=valid_mask,
        confidence=confidence,
        dtype=dtype,
        color_dtype=color_dtype,
        color_space=color_space,
        depth_kind=depth_kind,
        xyz_depth_consistency=xyz_depth_consistency,
        xyz_depth_atol=xyz_depth_atol,
        xyz_depth_rtol=xyz_depth_rtol,
        context=f"point_map image_id={iid}",
    )

    if (h, w) != (pixel_domain.height, pixel_domain.width):
        raise ValueError(
            f"array spatial shape {(h, w)} != pixel_domain "
            f"({pixel_domain.height}, {pixel_domain.width})"
        )

    rel = f"{POINT_MAPS_DIR}/image_{iid}.c4pm" if relpath is None else _validate_relpath(relpath)
    meta = PointMapMeta(
        image_id=iid,
        camera_id=cid,
        path=rel,
        fields=norm_fields,
        pixel_domain=pixel_domain,
        dtype=dtype,
        color_dtype=resolved_cdtype,
        color_range=resolved_crange,
        color_space=resolved_cspace,
        depth_kind=dkind,
        xyz_depth_consistency=policy,
        ray_grid_id=ray_grid_id,
        meters_per_unit=mpu,
        has_valid_mask=mask_arr is not None,
        has_confidence=conf_arr is not None,
        time_ns=time_ns,
        time_source=time_source,
        clock_domain=clock_domain,
        time_convention=time_convention,
        provenance=provenance,
        source_format="unified_v2",
        extra=dict(extra) if extra else {},
    )

    model_path = _validate_model_dir(model_dir)
    pm_json = model_path / POINT_MAPS_JSON
    if pm_json.is_symlink():
        raise ValueError(f"{pm_json}: symlink is not allowed")

    existing_map: dict[int, PointMapMeta] = {}
    top_mpu = mpu
    top_clock_domain = req_m_domain
    top_time_conv = req_m_conv
    if pm_json.exists():
        raw_existing = _load_json_strict(pm_json.read_text(encoding="utf-8"), pm_json)
        if _is_legacy_v0_point_maps_raw(raw_existing):
            raise ValueError(
                f"{pm_json}: refusing to overwrite legacy v0 point_maps.json; "
                "write unified point_maps to a new directory"
            )
        existing_manifest = _read_unified_point_maps_json(pm_json)
        if existing_manifest.length_unit != resolved_unit:
            raise ValueError(
                f"length_unit {resolved_unit!r} conflicts with existing {POINT_MAPS_JSON} "
                f"unit {existing_manifest.length_unit!r}"
            )
        if (
            req_m_domain is not None
            and existing_manifest.clock_domain is not None
            and req_m_domain != existing_manifest.clock_domain
        ):
            raise ValueError(
                f"manifest_clock_domain {req_m_domain!r} conflicts with existing "
                f"{POINT_MAPS_JSON} clock_domain {existing_manifest.clock_domain!r}; "
                "never merge distinct clock domains"
            )
        if (
            req_m_conv is not None
            and existing_manifest.time_convention is not None
            and req_m_conv != existing_manifest.time_convention
        ):
            raise ValueError(
                f"manifest_time_convention {req_m_conv!r} conflicts with existing "
                f"{POINT_MAPS_JSON} time_convention {existing_manifest.time_convention!r}"
            )
        existing_map = dict(existing_manifest.point_maps)
        top_mpu = (
            existing_manifest.meters_per_unit
            if existing_manifest.meters_per_unit is not None
            else mpu
        )
        top_clock_domain = (
            existing_manifest.clock_domain
            if existing_manifest.clock_domain is not None
            else req_m_domain
        )
        top_time_conv = (
            existing_manifest.time_convention
            if existing_manifest.time_convention is not None
            else req_m_conv
        )

    if ray_grid_id is not None and check_ray_grid:
        ray_grids = load_ray_grids_manifest(model_path)
        if ray_grid_id not in ray_grids:
            raise ValueError(
                f"referenced ray_grid_id {ray_grid_id!r} not found in {RAY_GRIDS_JSON}; "
                "write the ray_grid first (implicit fallback to COLMAP intrinsics is forbidden)"
            )
        check_point_map_ray_grid_compatibility(meta, ray_grids[ray_grid_id])

    model_path.mkdir(parents=True, exist_ok=True)
    target = _resolve_safe_path(model_path, rel, for_write=True)
    target.parent.mkdir(parents=True, exist_ok=True)

    was_indexed = iid in existing_map
    existing_map[iid] = meta
    manifest_payload: dict[str, Any] = {
        "extension": POINT_MAP_EXT_NAME,
        "version": POINT_MAP_MANIFEST_VERSION,
        "coordinate_frame": COORDINATE_FRAME,
        "axes": COORDINATE_AXES,
        "length_unit": resolved_unit,
        "meters_per_unit": top_mpu,
        "time_unit": POINT_MAP_TIME_UNIT,
        "point_maps": {str(k): existing_map[k].to_dict() for k in sorted(existing_map)},
    }
    if top_clock_domain is not None:
        manifest_payload["clock_domain"] = top_clock_domain
    if top_time_conv is not None:
        manifest_payload["time_convention"] = top_time_conv
    manifest_bytes = (json.dumps(manifest_payload, indent=2, allow_nan=False) + "\n").encode(
        "utf-8"
    )

    tmp_bin: Path | None = None
    tmp_json: Path | None = None
    bin_replaced = False
    try:
        tmp_bin = _write_temp_file_and_fsync(
            target.parent,
            prefix=f".{target.stem}.",
            suffix=".c4pm.tmp",
            writer=lambda fh: _write_c4pm_to_stream(
                fh,
                image_id=iid,
                camera_id=cid,
                ray_grid_id=ray_grid_id,
                fields=norm_fields,
                dtype=dtype,
                color_dtype=resolved_cdtype,
                depth_kind=dkind,
                xyz_depth_consistency=policy,
                xyz_arr=xyz_arr,
                depth_arr=depth_arr,
                rgb_arr=rgb_arr,
                mask_arr=mask_arr,
                conf_arr=conf_arr,
                width=w,
                height=h,
                np_mod=np,
            ),
        )
        tmp_json = _write_temp_file_and_fsync(
            model_path,
            prefix=".point_maps.",
            suffix=".json.tmp",
            writer=lambda fh: fh.write(manifest_bytes),
        )
        os.replace(tmp_bin, target)
        tmp_bin = None
        bin_replaced = True
        os.replace(tmp_json, pm_json)
        tmp_json = None
    except BaseException:
        if tmp_bin is not None:
            tmp_bin.unlink(missing_ok=True)
        if tmp_json is not None:
            tmp_json.unlink(missing_ok=True)
        if bin_replaced and not was_indexed:
            target.unlink(missing_ok=True)
        raise

    return meta


def read_point_map(
    model_dir: str | Path,
    image_id: int,
    *,
    base_model: BaseModel | None = None,
    validate_values: bool = True,
    mmap_mode: str | None = None,
    allow_legacy: bool = True,
    xyz_depth_atol: float | None = None,
    xyz_depth_rtol: float | None = None,
) -> PointMap:
    """Read one per-image point map (unified ``.c4pm``, or legacy v0 ``.npy`` / v1 ``z_depth``).

    Opens ONLY the manifest and the single file for ``image_id`` (bounded per-image access).
    """
    iid = _check_uint32(image_id, "image_id")
    if mmap_mode not in _ALLOWED_MMAP_MODES:
        raise ValueError(f"unsupported mmap_mode {mmap_mode!r}; expected 'r', 'c', or None")
    model_path = _validate_model_dir(model_dir)
    manifest = load_point_maps_manifest(model_path, include_legacy=allow_legacy)

    if iid in manifest.skipped_legacy_image_ids:
        raise ValueError(manifest.skipped_legacy_image_ids[iid])
    if iid not in manifest.point_maps:
        raise KeyError(f"image_id {iid} not found in point_maps manifest under {model_path}")

    meta = manifest.point_maps[iid]
    if base_model is not None:
        _check_point_map_against_base_model(meta, base_model)

    if meta.source_format == "legacy_v0_npy":
        arr = load_point_map(model_path, iid, mmap_mode=mmap_mode)
        if arr is None:
            raise FileNotFoundError(f"legacy v0 point_map for image_id={iid} could not be loaded")
        np = _import_numpy()
        memmaps = (arr,) if isinstance(arr, np.memmap) else ()
        return PointMap(meta=meta, xyz=arr, _memmaps=memmaps)

    if meta.source_format == "legacy_v1_depth_map":
        dep = read_depth_map(
            model_path, iid, base_model=base_model, validate_values=validate_values
        )
        return PointMap(
            meta=meta,
            depth=dep.values,
            valid_mask=dep.valid_mask,
            confidence=dep.confidence,
        )

    target = _resolve_safe_path(model_path, meta.path)
    header, arrays = read_point_map_file(
        target,
        validate_values=validate_values,
        mmap_mode=mmap_mode,
        xyz_depth_atol=xyz_depth_atol,
        xyz_depth_rtol=xyz_depth_rtol,
    )
    try:
        _check_pm_header_matches_meta(header, meta)
    except BaseException:
        np = _import_numpy()
        for mm in arrays["_memmaps"]:
            _close_memmap(mm, np)
        raise
    return PointMap(
        meta=meta,
        xyz=arrays["xyz"],
        depth=arrays["depth"],
        rgb=arrays["rgb"],
        valid_mask=arrays["valid_mask"],
        confidence=arrays["confidence"],
        _memmaps=arrays["_memmaps"],
    )


def read_point_map_with_ray_grid(
    model_dir: str | Path,
    image_id: int,
    *,
    base_model: BaseModel | None = None,
    validate_values: bool = True,
    mmap_mode: str | None = None,
    allow_legacy: bool = True,
) -> tuple[PointMap, RayGrid | None]:
    """Read one ``PointMap`` and, ONLY if ``meta.ray_grid_id`` is explicitly set, its ``RayGrid``.

    Returns ``(point_map, None)`` when ``ray_grid_id`` is ``None`` (e.g. ``XYZ``, ``XYZRGB``,
    or standard-camera ``D``/``RGBD``). Strictly validates binding & ``PixelDomain`` when
    ``ray_grid_id`` is present.
    """
    pm = read_point_map(
        model_dir,
        image_id,
        base_model=base_model,
        validate_values=validate_values,
        mmap_mode=mmap_mode,
        allow_legacy=allow_legacy,
    )
    if pm.meta.ray_grid_id is None:
        return pm, None
    try:
        rg = read_ray_grid(
            model_dir,
            pm.meta.ray_grid_id,
            base_model=base_model,
            validate_values=validate_values,
        )
        check_point_map_ray_grid_compatibility(pm.meta, rg.meta, base_model=base_model)
    except BaseException:
        pm.close()
        raise
    return pm, rg


# --------------------------------------------------------------------------- #
# Standard COLMAP camera unprojection (PINHOLE, SIMPLE_PINHOLE, RADIAL, OPENCV, FISHEYE)
# --------------------------------------------------------------------------- #
def _check_camera_params(camera: Camera) -> tuple[str, list[float]]:
    if not isinstance(camera, Camera):
        raise ValueError(f"expected colmap_io.Camera, got {type(camera).__name__}")
    model_name = camera.model
    if model_name not in SUPPORTED_CAMERA_UNPROJECTION_MODELS:
        raise ValueError(
            f"camera model {model_name!r} is not supported for direct D unprojection; "
            f"supported models: {SUPPORTED_CAMERA_UNPROJECTION_MODELS} "
            "(use an explicit ray_grid for custom/non-parametric cameras)"
        )
    expected_len = {
        "SIMPLE_PINHOLE": 3,
        "PINHOLE": 4,
        "SIMPLE_RADIAL": 4,
        "RADIAL": 5,
        "OPENCV": 8,
        "OPENCV_FISHEYE": 8,
    }[model_name]
    params = [float(p) for p in camera.params]
    if len(params) != expected_len or not all(math.isfinite(p) for p in params):
        raise ValueError(
            f"camera {camera.id} ({model_name}) requires {expected_len} finite params, "
            f"got {camera.params!r}"
        )
    if model_name in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        if params[0] <= 0.0:
            raise ValueError(f"camera {camera.id} ({model_name}) focal length must be > 0")
    else:
        if params[0] <= 0.0 or params[1] <= 0.0:
            raise ValueError(f"camera {camera.id} ({model_name}) focal lengths must be > 0")
    return model_name, params


def _unproject_camera_raw(
    camera: Camera,
    x_colmap: Any,
    y_colmap: Any,
    *,
    max_iters: int = 15,
    tol: float = 1e-10,
) -> tuple[str, Any, Any]:
    """Internal unprojection returning ``(encoding, rays, valid)``.

    - For rectilinear/radial/OPENCV models: ``("z_normalized", (..., 2), valid)``
    - For ``OPENCV_FISHEYE``: ``("unit_xyz", (..., 3), valid)``
    """
    np = _import_numpy()
    model_name, params = _check_camera_params(camera)
    xc = np.asarray(x_colmap, dtype=np.float64)
    yc = np.asarray(y_colmap, dtype=np.float64)
    xc, yc = np.broadcast_arrays(xc, yc)
    shape = xc.shape
    valid = np.isfinite(xc) & np.isfinite(yc)

    if model_name == "SIMPLE_PINHOLE":
        f, cx, cy = params
        out = np.zeros(shape + (2,), dtype=np.float64)
        out[..., 0] = np.where(valid, (xc - cx) / f, 0.0)
        out[..., 1] = np.where(valid, (yc - cy) / f, 0.0)
        return "z_normalized", out, valid

    if model_name == "PINHOLE":
        fx, fy, cx, cy = params
        out = np.zeros(shape + (2,), dtype=np.float64)
        out[..., 0] = np.where(valid, (xc - cx) / fx, 0.0)
        out[..., 1] = np.where(valid, (yc - cy) / fy, 0.0)
        return "z_normalized", out, valid

    if model_name in ("SIMPLE_RADIAL", "RADIAL"):
        if model_name == "SIMPLE_RADIAL":
            f, cx, cy, k1 = params
            k2 = 0.0
        else:
            f, cx, cy, k1, k2 = params
        xd = np.where(valid, (xc - cx) / f, 0.0)
        yd = np.where(valid, (yc - cy) / f, 0.0)
        rd = np.hypot(xd, yd)
        r = rd.copy()
        for _ in range(max_iters):
            r2 = r * r
            g = r * (1.0 + k1 * r2 + k2 * r2 * r2) - rd
            dg = 1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r2 * r2
            safe = np.abs(dg) > 1e-12
            step = np.where(safe, g / np.where(safe, dg, 1.0), 0.0)
            r = r - step
            if np.all(np.abs(g[valid]) <= tol):
                break
        r2 = r * r
        res = np.abs(r * (1.0 + k1 * r2 + k2 * r2 * r2) - rd)
        conv = valid & np.isfinite(r) & (r >= 0.0) & (res <= max(tol * 10.0, 1e-8))
        scale = np.where(rd > 0.0, r / np.where(rd > 0.0, rd, 1.0), 1.0)
        out = np.zeros(shape + (2,), dtype=np.float64)
        out[..., 0] = np.where(conv, xd * scale, 0.0)
        out[..., 1] = np.where(conv, yd * scale, 0.0)
        return "z_normalized", out, conv

    if model_name == "OPENCV":
        fx, fy, cx, cy, k1, k2, p1, p2 = params
        xd = np.where(valid, (xc - cx) / fx, 0.0)
        yd = np.where(valid, (yc - cy) / fy, 0.0)
        xu = xd.copy()
        yu = yd.copy()
        for _ in range(max_iters):
            u2 = xu * xu
            v2 = yu * yu
            uv = xu * yu
            r2 = u2 + v2
            radial = 1.0 + k1 * r2 + k2 * r2 * r2
            fx_d = xu * radial + 2.0 * p1 * uv + p2 * (r2 + 2.0 * u2)
            fy_d = yu * radial + p1 * (r2 + 2.0 * v2) + 2.0 * p2 * uv
            ex = fx_d - xd
            ey = fy_d - yd
            if np.all(np.hypot(ex[valid], ey[valid]) <= tol):
                break
            dr_du = 2.0 * k1 * xu + 4.0 * k2 * r2 * xu
            dr_dv = 2.0 * k1 * yu + 4.0 * k2 * r2 * yu
            j00 = radial + xu * dr_du + 2.0 * p1 * yu + 6.0 * p2 * xu
            j01 = xu * dr_dv + 2.0 * p1 * xu + 2.0 * p2 * yu
            j10 = yu * dr_du + 2.0 * p1 * xu + 2.0 * p2 * yu
            j11 = radial + yu * dr_dv + 6.0 * p1 * yu + 2.0 * p2 * xu
            det = j00 * j11 - j01 * j10
            safe = np.abs(det) > 1e-12
            inv_det = np.where(safe, 1.0 / np.where(safe, det, 1.0), 0.0)
            xu = xu - (j11 * ex - j01 * ey) * inv_det
            yu = yu - (-j10 * ex + j00 * ey) * inv_det
        u2 = xu * xu
        v2 = yu * yu
        uv = xu * yu
        r2 = u2 + v2
        radial = 1.0 + k1 * r2 + k2 * r2 * r2
        ex = (xu * radial + 2.0 * p1 * uv + p2 * (r2 + 2.0 * u2)) - xd
        ey = (yu * radial + p1 * (r2 + 2.0 * v2) + 2.0 * p2 * uv) - yd
        conv = (
            valid & np.isfinite(xu) & np.isfinite(yu) & (np.hypot(ex, ey) <= max(tol * 10.0, 1e-8))
        )
        out = np.zeros(shape + (2,), dtype=np.float64)
        out[..., 0] = np.where(conv, xu, 0.0)
        out[..., 1] = np.where(conv, yu, 0.0)
        return "z_normalized", out, conv

    if model_name == "OPENCV_FISHEYE":
        fx, fy, cx, cy, k1, k2, k3, k4 = params
        xd = np.where(valid, (xc - cx) / fx, 0.0)
        yd = np.where(valid, (yc - cy) / fy, 0.0)
        theta_d = np.hypot(xd, yd)
        theta = theta_d.copy()
        for _ in range(max_iters):
            t2 = theta * theta
            t4 = t2 * t2
            t6 = t4 * t2
            t8 = t4 * t4
            g = theta * (1.0 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8) - theta_d
            dg = 1.0 + 3.0 * k1 * t2 + 5.0 * k2 * t4 + 7.0 * k3 * t6 + 9.0 * k4 * t8
            safe = np.abs(dg) > 1e-12
            theta = theta - np.where(safe, g / np.where(safe, dg, 1.0), 0.0)
            if np.all(np.abs(g[valid]) <= tol):
                break
        t2 = theta * theta
        t4 = t2 * t2
        t6 = t4 * t2
        t8 = t4 * t4
        res = np.abs(theta * (1.0 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8) - theta_d)
        conv = (
            valid
            & np.isfinite(theta)
            & (theta >= 0.0)
            & (theta < math.pi)
            & (res <= max(tol * 10.0, 1e-8))
        )
        sin_t = np.sin(theta)
        cos_t = np.cos(theta)
        scale = np.where(theta_d > 1e-12, sin_t / np.where(theta_d > 1e-12, theta_d, 1.0), 1.0)
        out = np.zeros(shape + (3,), dtype=np.float64)
        out[..., 0] = np.where(conv, xd * scale, 0.0)
        out[..., 1] = np.where(conv, yd * scale, 0.0)
        out[..., 2] = np.where(conv, cos_t, 0.0)
        return "unit_xyz", out, conv

    raise ValueError(f"unsupported camera model {model_name!r}")  # pragma: no cover


def unproject_camera_pixels(
    camera: Camera,
    x_colmap: Any,
    y_colmap: Any,
    *,
    max_iters: int = 15,
    tol: float = 1e-10,
) -> tuple[Any, Any]:
    """Unproject COLMAP half-pixel coordinates ``(x_colmap, y_colmap)`` to camera-local unit rays.

    Returns ``(unit_rays[..., 3] float64, valid[...] bool)`` for supported standard COLMAP
    camera models (``SIMPLE_PINHOLE``, ``PINHOLE``, ``SIMPLE_RADIAL``, ``RADIAL``, ``OPENCV``,
    ``OPENCV_FISHEYE``).
    """
    np = _import_numpy()
    enc, rays, valid = _unproject_camera_raw(
        camera, x_colmap, y_colmap, max_iters=max_iters, tol=tol
    )
    if enc == "unit_xyz":
        return rays, valid
    rx = rays[..., 0]
    ry = rays[..., 1]
    inv_norm = 1.0 / np.sqrt(rx * rx + ry * ry + 1.0)
    unit = np.zeros(rx.shape + (3,), dtype=np.float64)
    unit[..., 0] = np.where(valid, rx * inv_norm, 0.0)
    unit[..., 1] = np.where(valid, ry * inv_norm, 0.0)
    unit[..., 2] = np.where(valid, inv_norm, 0.0)
    return unit, valid


def camera_to_ray_grid(
    camera: Camera,
    pixel_domain: PixelDomain,
    *,
    ray_grid_id: str | None = None,
    dtype: str = "float32",
) -> RayGrid:
    """Materialize an in-memory camera-scoped :class:`RayGrid` from a standard COLMAP camera.

    Strictly checks ``pixel_domain.source_width == camera.width`` and
    ``pixel_domain.source_height == camera.height`` (no implicit rescaling).
    """
    from colmap4d.ray_depth import RayGridBinding

    np = _import_numpy()
    if dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"dtype must be one of {SUPPORTED_DTYPES}, got {dtype!r}")
    if pixel_domain.source_width != camera.width or pixel_domain.source_height != camera.height:
        raise ValueError(
            f"pixel_domain source ({pixel_domain.source_width}x{pixel_domain.source_height}) != "
            f"camera {camera.id} ({camera.width}x{camera.height})"
        )
    h, w = pixel_domain.height, pixel_domain.width
    rows, cols = np.indices((h, w), dtype=np.float64)
    x_src, y_src = pixel_domain.grid_index_to_source_colmap(cols, rows)
    enc, rays_f64, valid = _unproject_camera_raw(camera, x_src, y_src)
    rg_id = f"cam_{camera.id}" if ray_grid_id is None else ray_grid_id
    np_dt = np.dtype(_PM_DTYPE_LE_STR[dtype])
    meta = RayGridMeta(
        ray_grid_id=rg_id,
        path=f"ray_grids/{rg_id}.c4ray",
        binding=RayGridBinding(scope="camera", camera_id=camera.id),
        pixel_domain=pixel_domain,
        ray_encoding=enc,
        origin_mode="zero",
        dtype=dtype,
        has_valid_mask=not bool(np.all(valid)),
        provenance=f"colmap_camera:{camera.model}",
    )
    return RayGrid(
        meta=meta,
        rays=np.ascontiguousarray(rays_f64, dtype=np_dt),
        origins=None,
        valid_mask=None if np.all(valid) else valid,
    )


# --------------------------------------------------------------------------- #
# Unified lifting (XYZ direct, D + explicit RayGrid, or D + standard Camera)
# --------------------------------------------------------------------------- #
def _resolve_lift_source(point_map: PointMap, *, source: str) -> str:
    if source not in ("auto", "xyz", "depth"):
        raise ValueError(f"source must be one of ('auto', 'xyz', 'depth'), got {source!r}")
    if source == "xyz":
        if not point_map.has_xyz:
            raise ValueError("source='xyz' requested but point_map has no XYZ fields")
        return "xyz"
    if source == "depth":
        if not point_map.has_depth:
            raise ValueError("source='depth' requested but point_map has no 'D' field")
        return "depth"

    # source == "auto"
    if point_map.has_xyz:
        if point_map.has_depth and point_map.meta.xyz_depth_consistency == "prefer_depth":
            return "depth"
        return "xyz"
    if point_map.has_depth:
        return "depth"
    raise ValueError("point_map contains neither XYZ nor D")  # pragma: no cover


def _validate_depth_geometry_binding(
    point_map: PointMap,
    *,
    ray_grid: RayGrid | None,
    camera: Camera | None,
) -> str:
    """Validate decoupling rules for unprojecting ``D``; returns ``'ray_grid'`` or ``'camera'``."""
    meta = point_map.meta
    if meta.ray_grid_id is not None:
        if ray_grid is None:
            raise ValueError(
                f"point_map for image {meta.image_id} explicitly references ray_grid_id "
                f"{meta.ray_grid_id!r}; pass that RayGrid (silent fallback to COLMAP camera "
                "intrinsics is forbidden)"
            )
        check_point_map_ray_grid_compatibility(meta, ray_grid.meta)
        return "ray_grid"

    # meta.ray_grid_id is None -> MUST use explicit COLMAP camera (no implicit ray_grid!)
    if ray_grid is not None:
        raise ValueError(
            f"point_map for image {meta.image_id} has ray_grid_id=None; refusing implicit "
            f"binding to ray_grid {ray_grid.meta.ray_grid_id!r}"
        )
    if camera is None:
        raise ValueError(
            f"point_map for image {meta.image_id} has 'D' without ray_grid_id; "
            "pass a matching COLMAP Camera to unproject from camera intrinsics"
        )
    _check_camera_params(camera)
    if meta.camera_id is not None and camera.id != meta.camera_id:
        raise ValueError(
            f"camera.id {camera.id} != point_map camera_id {meta.camera_id} (image {meta.image_id})"
        )
    if (
        meta.pixel_domain.source_width != camera.width
        or meta.pixel_domain.source_height != camera.height
    ):
        raise ValueError(
            f"point_map source dimensions ({meta.pixel_domain.source_width}x"
            f"{meta.pixel_domain.source_height}) != camera {camera.id} "
            f"({camera.width}x{camera.height}); implicit pixel-domain rescaling is forbidden"
        )
    return "camera"


def _lift_point_map_indexed(
    point_map: PointMap,
    rows,
    cols,
    *,
    mode: str,
    geom_kind: str | None,
    ray_grid: RayGrid | None,
    camera: Camera | None,
    direction_z_eps: float,
) -> tuple[Any, Any]:
    """Lift ONLY indexed integer pixels ``(rows, cols)`` to camera-local XYZ (bounded O(N))."""
    np = _import_numpy()
    eps = _check_finite_float(direction_z_eps, "direction_z_eps")
    if eps <= 0.0:
        raise ValueError(f"direction_z_eps must be > 0, got {eps}")

    n = len(rows)
    xyz = np.zeros((n, 3), dtype=np.float64)
    if n == 0:
        return xyz, np.zeros(0, dtype=bool)

    if mode == "xyz":
        assert point_map.xyz is not None
        vals = np.asarray(point_map.xyz[rows, cols], dtype=np.float64)
        valid = np.all(np.isfinite(vals), axis=-1)
        if point_map.valid_mask is not None:
            valid &= np.asarray(point_map.valid_mask[rows, cols], dtype=bool)
        if np.any(valid):
            xyz[valid] = vals[valid]
        return xyz, valid

    # mode == "depth" (strictly camera-local z_depth)
    assert point_map.depth is not None
    d_vals = np.asarray(point_map.depth[rows, cols], dtype=np.float64)
    valid = np.isfinite(d_vals)
    if point_map.valid_mask is not None:
        valid &= np.asarray(point_map.valid_mask[rows, cols], dtype=bool)

    if geom_kind == "ray_grid":
        assert ray_grid is not None
        r_vals = np.asarray(ray_grid.rays[rows, cols], dtype=np.float64)
        valid &= np.all(np.isfinite(r_vals), axis=-1)
        if ray_grid.valid_mask is not None:
            valid &= np.asarray(ray_grid.valid_mask[rows, cols], dtype=bool)
        if ray_grid.origins is not None:
            o_vals = np.asarray(ray_grid.origins[rows, cols], dtype=np.float64)
            valid &= np.all(np.isfinite(o_vals), axis=-1)
        else:
            o_vals = None

        enc = ray_grid.meta.ray_encoding
        if enc == "z_normalized":
            oz = o_vals[:, 2] if o_vals is not None else 0.0
            dz = d_vals - oz
            valid &= np.isfinite(dz) & (dz > 0.0)
            if np.any(valid):
                rx = r_vals[valid, 0]
                ry = r_vals[valid, 1]
                dz_v = dz[valid]
                if o_vals is not None:
                    xyz[valid, 0] = o_vals[valid, 0] + dz_v * rx
                    xyz[valid, 1] = o_vals[valid, 1] + dz_v * ry
                    xyz[valid, 2] = d_vals[valid]
                else:
                    xyz[valid, 0] = dz_v * rx
                    xyz[valid, 1] = dz_v * ry
                    xyz[valid, 2] = d_vals[valid]
        elif enc == "unit_xyz":
            dir_z = r_vals[:, 2]
            valid &= np.abs(dir_z) > eps
            if np.any(valid):
                idx = np.flatnonzero(valid)
                oz_v = o_vals[idx, 2] if o_vals is not None else 0.0
                t_cand = (d_vals[idx] - oz_v) / dir_z[idx]
                ok = np.isfinite(t_cand) & (t_cand > 0.0)
                good = idx[ok]
                valid[idx[~ok]] = False
                if good.size:
                    t_g = t_cand[ok, None]
                    if o_vals is not None:
                        xyz[good] = o_vals[good] + t_g * r_vals[good]
                    else:
                        xyz[good] = t_g * r_vals[good]
        else:  # pragma: no cover
            raise ValueError(f"unsupported ray_encoding {enc!r}")
        return xyz, valid

    # geom_kind == "camera" (central standard COLMAP camera at origin (0, 0, 0))
    assert camera is not None
    x_src, y_src = point_map.meta.pixel_domain.grid_index_to_source_colmap(
        cols.astype(np.float64), rows.astype(np.float64)
    )
    enc, rays_f64, cam_ok = _unproject_camera_raw(camera, x_src, y_src)
    valid &= cam_ok
    if enc == "z_normalized":
        valid &= d_vals > 0.0
        if np.any(valid):
            z_v = d_vals[valid]
            xyz[valid, 0] = z_v * rays_f64[valid, 0]
            xyz[valid, 1] = z_v * rays_f64[valid, 1]
            xyz[valid, 2] = z_v
    else:
        dir_z = rays_f64[:, 2]
        valid &= np.abs(dir_z) > eps
        if np.any(valid):
            idx = np.flatnonzero(valid)
            t_cand = d_vals[idx] / dir_z[idx]
            ok = np.isfinite(t_cand) & (t_cand > 0.0)
            good = idx[ok]
            valid[idx[~ok]] = False
            if good.size:
                xyz[good] = t_cand[ok, None] * rays_f64[good]
    return xyz, valid


def lift_point_map_to_local_xyz(
    point_map: PointMap,
    *,
    ray_grid: RayGrid | None = None,
    camera: Camera | None = None,
    source: str = "auto",
    direction_z_eps: float = DEFAULT_DIRECTION_Z_EPS,
) -> tuple[Any, Any]:
    """Return dense camera-local XYZ ``(H, W, 3)`` float64 and ``(H, W)`` bool valid mask.

    - For ``XYZ`` / ``XYZRGB`` (or ``XYZ+D`` unless ``prefer_depth``): returns ``XYZ`` directly
      without requiring any ``ray_grid`` or ``camera``.
    - For ``D`` / ``RGBD`` (or ``source="depth"``): unprojects camera-local ``z_depth`` using
      either the explicitly referenced ``ray_grid`` (supporting per-pixel ray origins) OR the
      matching COLMAP ``camera`` intrinsics (when ``ray_grid_id is None``).
    """
    np = _import_numpy()
    mode = _resolve_lift_source(point_map, source=source)
    geom_kind = None
    if mode == "depth":
        geom_kind = _validate_depth_geometry_binding(point_map, ray_grid=ray_grid, camera=camera)

    h, w = point_map.shape
    if mode == "xyz":
        assert point_map.xyz is not None
        vals = np.asarray(point_map.xyz, dtype=np.float64)
        valid = np.all(np.isfinite(vals), axis=-1)
        if point_map.valid_mask is not None:
            valid &= np.asarray(point_map.valid_mask, dtype=bool)
        out = np.zeros((h, w, 3), dtype=np.float64)
        out[valid] = vals[valid]
        return out, valid

    rows, cols = np.indices((h, w))
    xyz_flat, valid_flat = _lift_point_map_indexed(
        point_map,
        rows.ravel(),
        cols.ravel(),
        mode=mode,
        geom_kind=geom_kind,
        ray_grid=ray_grid,
        camera=camera,
        direction_z_eps=direction_z_eps,
    )
    return xyz_flat.reshape(h, w, 3), valid_flat.reshape(h, w)


def lift_point_map_to_world_xyz(
    point_map: PointMap,
    image: Image,
    *,
    ray_grid: RayGrid | None = None,
    camera: Camera | None = None,
    source: str = "auto",
    direction_z_eps: float = DEFAULT_DIRECTION_Z_EPS,
) -> tuple[Any, Any]:
    """Lift a dense :class:`PointMap` to COLMAP world coordinates using ``image`` pose."""
    if image.id != point_map.meta.image_id:
        raise ValueError(f"image.id {image.id} != point_map image_id {point_map.meta.image_id}")
    if point_map.meta.camera_id is not None and image.camera_id != point_map.meta.camera_id:
        raise ValueError(
            f"image.camera_id {image.camera_id} != point_map camera_id {point_map.meta.camera_id}"
        )
    local_xyz, valid = lift_point_map_to_local_xyz(
        point_map,
        ray_grid=ray_grid,
        camera=camera,
        source=source,
        direction_z_eps=direction_z_eps,
    )
    world_xyz = local_xyz_to_world_xyz(local_xyz, image.qvec, image.tvec)
    world_xyz[~valid] = 0.0
    return world_xyz, valid


def sample_point_map_pixels(
    point_map: PointMap,
    uv: Any,
    *,
    ray_grid: RayGrid | None = None,
    camera: Camera | None = None,
    coord_space: str | None = None,
    source: str = "auto",
    include_rgb: bool = True,
    direction_z_eps: float = DEFAULT_DIRECTION_Z_EPS,
) -> tuple[Any, Any, Any | None]:
    """Lift continuous 2D queries ``(N, 2)`` or ``(2,)`` via integer-4-neighbor XYZ then bilinear.

    Never materializes the full ``(H, W, 3)`` array. Returns ``(local_xyz, valid, rgb_or_None)``
    where ``rgb`` is float32 in ``[0.0, 1.0]`` iff ``include_rgb=True`` and ``point_map.has_rgb``.
    """
    np = _import_numpy()
    mode = _resolve_lift_source(point_map, source=source)
    geom_kind = None
    if mode == "depth":
        geom_kind = _validate_depth_geometry_binding(point_map, ray_grid=ray_grid, camera=camera)

    pts = np.asarray(uv, dtype=np.float64)
    single = pts.ndim == 1
    if single:
        if pts.shape != (2,):
            raise ValueError(f"single uv query must have shape (2,), got {pts.shape}")
        pts = pts[None, :]
    elif pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"uv must have shape (N, 2) or (2,), got {pts.shape}")

    n = pts.shape[0]
    want_rgb = bool(include_rgb and point_map.has_rgb)
    out_xyz = np.zeros((n, 3), dtype=np.float64)
    out_valid = np.zeros(n, dtype=bool)
    out_rgb = np.zeros((n, 3), dtype=np.float32) if want_rgb else None

    if n == 0:
        if single:
            return out_xyz[0], bool(out_valid[0]), (out_rgb[0] if out_rgb is not None else None)
        return out_xyz, out_valid, out_rgb

    gx, gy = point_map.meta.pixel_domain.query_to_grid_index(
        pts[:, 0], pts[:, 1], coord_space=coord_space
    )
    h, w = point_map.shape
    in_bounds = (
        np.isfinite(gx)
        & np.isfinite(gy)
        & (gx >= 0.0)
        & (gx <= float(w - 1))
        & (gy >= 0.0)
        & (gy <= float(h - 1))
    )
    if not np.any(in_bounds):
        if single:
            return out_xyz[0], bool(out_valid[0]), (out_rgb[0] if out_rgb is not None else None)
        return out_xyz, out_valid, out_rgb

    idx = np.flatnonzero(in_bounds)
    gx_i = gx[idx]
    gy_i = gy[idx]
    u0 = np.floor(gx_i).astype(np.int64)
    v0 = np.floor(gy_i).astype(np.int64)
    a = gx_i - u0
    b = gy_i - v0
    u1 = np.where(a > 0.0, u0 + 1, u0)
    v1 = np.where(b > 0.0, v0 + 1, v0)

    p00, ok00 = _lift_point_map_indexed(
        point_map,
        v0,
        u0,
        mode=mode,
        geom_kind=geom_kind,
        ray_grid=ray_grid,
        camera=camera,
        direction_z_eps=direction_z_eps,
    )
    p01, ok01 = _lift_point_map_indexed(
        point_map,
        v0,
        u1,
        mode=mode,
        geom_kind=geom_kind,
        ray_grid=ray_grid,
        camera=camera,
        direction_z_eps=direction_z_eps,
    )
    p10, ok10 = _lift_point_map_indexed(
        point_map,
        v1,
        u0,
        mode=mode,
        geom_kind=geom_kind,
        ray_grid=ray_grid,
        camera=camera,
        direction_z_eps=direction_z_eps,
    )
    p11, ok11 = _lift_point_map_indexed(
        point_map,
        v1,
        u1,
        mode=mode,
        geom_kind=geom_kind,
        ray_grid=ray_grid,
        camera=camera,
        direction_z_eps=direction_z_eps,
    )

    ok = ok00 & ok01 & ok10 & ok11
    if np.any(ok):
        w00 = ((1.0 - a[ok]) * (1.0 - b[ok]))[:, None]
        w01 = (a[ok] * (1.0 - b[ok]))[:, None]
        w10 = ((1.0 - a[ok]) * b[ok])[:, None]
        w11 = (a[ok] * b[ok])[:, None]
        out_xyz[idx[ok]] = w00 * p00[ok] + w01 * p01[ok] + w10 * p10[ok] + w11 * p11[ok]
        out_valid[idx[ok]] = True
        if out_rgb is not None:
            assert point_map.rgb is not None
            scale = 1.0 / 255.0 if point_map.meta.color_dtype == "uint8" else 1.0
            c00 = point_map.rgb[v0[ok], u0[ok]].astype(np.float64) * scale
            c01 = point_map.rgb[v0[ok], u1[ok]].astype(np.float64) * scale
            c10 = point_map.rgb[v1[ok], u0[ok]].astype(np.float64) * scale
            c11 = point_map.rgb[v1[ok], u1[ok]].astype(np.float64) * scale
            out_rgb[idx[ok]] = (w00 * c00 + w01 * c01 + w10 * c10 + w11 * c11).astype(np.float32)

    if single:
        return out_xyz[0], bool(out_valid[0]), (out_rgb[0] if out_rgb is not None else None)
    return out_xyz, out_valid, out_rgb


def lift_point_map_pixels_local_xyz(
    point_map: PointMap,
    uv: Any,
    *,
    ray_grid: RayGrid | None = None,
    camera: Camera | None = None,
    coord_space: str | None = None,
    source: str = "auto",
    direction_z_eps: float = DEFAULT_DIRECTION_Z_EPS,
) -> tuple[Any, Any]:
    """Lift continuous 2D queries to camera-local XYZ via integer-grid XYZ then bilinear."""
    xyz, valid, _ = sample_point_map_pixels(
        point_map,
        uv,
        ray_grid=ray_grid,
        camera=camera,
        coord_space=coord_space,
        source=source,
        include_rgb=False,
        direction_z_eps=direction_z_eps,
    )
    return xyz, valid


def lift_point_map_pixels_world_xyz(
    point_map: PointMap,
    image: Image,
    uv: Any,
    *,
    ray_grid: RayGrid | None = None,
    camera: Camera | None = None,
    coord_space: str | None = None,
    source: str = "auto",
    direction_z_eps: float = DEFAULT_DIRECTION_Z_EPS,
) -> tuple[Any, Any]:
    """Lift continuous 2D queries to COLMAP world XYZ via integer-grid XYZ then bilinear."""
    if image.id != point_map.meta.image_id:
        raise ValueError(f"image.id {image.id} != point_map image_id {point_map.meta.image_id}")
    if point_map.meta.camera_id is not None and image.camera_id != point_map.meta.camera_id:
        raise ValueError(
            f"image.camera_id {image.camera_id} != point_map camera_id {point_map.meta.camera_id}"
        )
    local_xyz, valid = lift_point_map_pixels_local_xyz(
        point_map,
        uv,
        ray_grid=ray_grid,
        camera=camera,
        coord_space=coord_space,
        source=source,
        direction_z_eps=direction_z_eps,
    )
    if local_xyz.ndim == 1:
        if not valid:
            return local_xyz, False
        return local_xyz_to_world_xyz(local_xyz, image.qvec, image.tvec), True
    world_xyz = local_xyz_to_world_xyz(local_xyz, image.qvec, image.tvec)
    world_xyz[~valid] = 0.0
    return world_xyz, valid


# --------------------------------------------------------------------------- #
# Per-point_map time resolution & clock-domain-safe rebasing (zero-dep)
# --------------------------------------------------------------------------- #
def _load_model_time_sidecars(model_dir: str | Path) -> sidecar.Sidecars:
    """Load model image timestamps & clock metadata from either colmap4d.v2 or v1 sidecars.

    If ``model_dir`` is a ``colmap4d.v2`` directory (``manifest.json`` declares
    ``format == "colmap4d.v2"``), errors reading ``manifest.json`` or ``images.bin`` are
    propagated loudly rather than swallowed as missing timestamps.
    """
    d = Path(model_dir)
    from colmap4d.v2.binary import (
        is_v2_model_dir,
        read_manifest,
        read_table_file,
        resolve_table_path,
    )

    if is_v2_model_dir(d):
        manifest = read_manifest(d)
        _, images = read_table_file(resolve_table_path(d, manifest, "images"), "images")
        times = {iid: img.time_ns for iid, img in images.items() if img.time_ns is not None}
        tmeta: dict[str, Any] = {"time_unit": manifest.time_unit}
        if manifest.clock_domain is not None:
            tmeta["clock_domain"] = manifest.clock_domain
        if manifest.time_convention is not None:
            tmeta["time_convention"] = manifest.time_convention
        return sidecar.Sidecars(times=times, points_t={}, time_meta=tmeta)
    return sidecar.load_sidecars(d)


def resolve_point_map_time(
    meta: PointMapMeta,
    *,
    manifest: PointMapsManifest | None = None,
    sidecars: sidecar.Sidecars | None = None,
    model_dir: str | Path | None = None,
    camera_id: int | None = None,
) -> ResolvedPointMapTime:
    """Resolve one point_map's effective time center (explicit > inherited image > missing/none).

    Rules (reusing COLMAP4D Part I.B/I.C):
    - ``time_source == "explicit"`` ALWAYS takes precedence over ``times[image_id]``.
      Its ``clock_domain`` / ``time_convention`` come from ``meta`` (or ``manifest`` default)
      and NEVER silently copy ``time_meta.json`` when undeclared.
    - ``time_source == "inherit_image"`` inherits ``times[image_id]`` + ``time_meta.json`` when
      present (or native ``colmap4d.v2`` ``images.bin`` + ``manifest.json``); otherwise resolves
      to ``time_ns=None, source="missing"`` (NEVER ``0``).
    - ``time_source == "none"`` explicitly resolves to ``time_ns=None, source="none"`` even
      when ``times[image_id]`` exists.
    """
    sc = sidecars
    if sc is None and model_dir is not None:
        sc = _load_model_time_sidecars(model_dir)
    resolved_cam_id = meta.camera_id if meta.camera_id is not None else camera_id

    img_t_ns = sc.times.get(meta.image_id) if sc is not None else None
    tmeta = sc.time_meta if (sc is not None and isinstance(sc.time_meta, dict)) else None
    img_domain = (
        tmeta.get("clock_domain")
        if (tmeta is not None and isinstance(tmeta.get("clock_domain"), str))
        else None
    )
    img_conv = (
        tmeta.get("time_convention")
        if (tmeta is not None and isinstance(tmeta.get("time_convention"), str))
        else None
    )

    if meta.time_source == "explicit":
        assert meta.time_ns is not None
        eff_domain = (
            meta.clock_domain
            if meta.clock_domain is not None
            else (manifest.clock_domain if manifest is not None else None)
        )
        eff_conv = (
            meta.time_convention
            if meta.time_convention is not None
            else (manifest.time_convention if manifest is not None else None)
        )
        domain_matches: bool | None = None
        if eff_domain is not None and img_domain is not None:
            domain_matches = eff_domain == img_domain
        differs = bool(
            img_t_ns is not None and (meta.time_ns != img_t_ns or domain_matches is False)
        )
        return ResolvedPointMapTime(
            image_id=meta.image_id,
            camera_id=resolved_cam_id,
            time_ns=meta.time_ns,
            source="explicit",
            clock_domain=eff_domain,
            time_convention=eff_conv,
            time_unit=POINT_MAP_TIME_UNIT,
            image_time_ns=img_t_ns,
            image_clock_domain=img_domain,
            image_time_convention=img_conv,
            domain_matches_image=domain_matches,
            differs_from_image_time=differs,
        )

    if meta.time_source == "none":
        return ResolvedPointMapTime(
            image_id=meta.image_id,
            camera_id=resolved_cam_id,
            time_ns=None,
            source="none",
            clock_domain=None,
            time_convention=None,
            time_unit=POINT_MAP_TIME_UNIT,
            image_time_ns=img_t_ns,
            image_clock_domain=img_domain,
            image_time_convention=img_conv,
            domain_matches_image=None,
            differs_from_image_time=False,
        )

    # time_source == "inherit_image"
    if img_t_ns is not None:
        return ResolvedPointMapTime(
            image_id=meta.image_id,
            camera_id=resolved_cam_id,
            time_ns=img_t_ns,
            source="inherited_image",
            clock_domain=img_domain,
            time_convention=img_conv,
            time_unit=POINT_MAP_TIME_UNIT,
            image_time_ns=img_t_ns,
            image_clock_domain=img_domain,
            image_time_convention=img_conv,
            domain_matches_image=True if img_domain is not None else None,
            differs_from_image_time=False,
        )

    return ResolvedPointMapTime(
        image_id=meta.image_id,
        camera_id=resolved_cam_id,
        time_ns=None,
        source="missing",
        clock_domain=None,
        time_convention=None,
        time_unit=POINT_MAP_TIME_UNIT,
        image_time_ns=None,
        image_clock_domain=img_domain,
        image_time_convention=img_conv,
        domain_matches_image=None,
        differs_from_image_time=False,
    )


def resolve_point_maps_times(
    model_dir: str | Path,
    *,
    base_model: BaseModel | None = None,
    sidecars: sidecar.Sidecars | None = None,
    include_legacy: bool = True,
) -> dict[int, ResolvedPointMapTime]:
    """Resolve effective timestamps for all point_maps in ``model_dir`` (zero-dep).

    When ``base_model`` is provided, dangling ``IMAGE_ID`` entries absent from
    ``base_model.images`` are dropped (matching COLMAP4D Part I.B / I.D).
    """
    model_path = _validate_model_dir(model_dir)
    manifest = load_point_maps_manifest(model_path, include_legacy=include_legacy)
    sc = sidecars if sidecars is not None else _load_model_time_sidecars(model_path)
    out: dict[int, ResolvedPointMapTime] = {}
    for iid, meta in manifest.point_maps.items():
        if base_model is not None and iid not in base_model.images:
            continue
        cam_id = base_model.images[iid].camera_id if base_model is not None else None
        out[iid] = resolve_point_map_time(meta, manifest=manifest, sidecars=sc, camera_id=cam_id)
    return out


def group_point_map_times_by_clock_domain(
    resolved_times: Mapping[int, ResolvedPointMapTime],
) -> dict[str | None, dict[int, ResolvedPointMapTime]]:
    """Partition timed point_maps strictly by ``clock_domain`` (never merges distinct domains)."""
    grouped: dict[str | None, dict[int, ResolvedPointMapTime]] = {}
    for iid, rt in resolved_times.items():
        if rt.time_ns is None:
            continue
        grouped.setdefault(rt.clock_domain, {})[iid] = rt
    return grouped


def point_maps_t0_ns(
    resolved_times: Mapping[int, ResolvedPointMapTime],
    *,
    clock_domain: str | None = None,
    require_single_clock_domain: bool = True,
) -> int | None:
    """Derive minimum int64 ns origin ``t0_ns`` without ever merging distinct clock domains.

    - Returns ``None`` when no timed point_maps exist (NEVER ``0``).
    - When ``clock_domain`` is given, considers ONLY entries matching that exact ``clock_domain``.
    - When ``clock_domain`` is ``None`` and timed entries span multiple distinct ``clock_domain``
      values (including mixing a declared domain with undeclared ``None``), raises ``ValueError``
      if ``require_single_clock_domain=True`` (default).
    """
    if clock_domain is not None:
        vals = [
            rt.time_ns
            for rt in resolved_times.values()
            if rt.time_ns is not None and rt.clock_domain == clock_domain
        ]
        return min(vals) if vals else None

    timed = [rt for rt in resolved_times.values() if rt.time_ns is not None]
    if not timed:
        return None
    domains = {rt.clock_domain for rt in timed}
    if require_single_clock_domain and len(domains) > 1:
        domain_labels = sorted("<undeclared>" if d is None else repr(d) for d in domains)
        raise ValueError(
            "cannot derive a single t0_ns across distinct clock domains "
            f"{domain_labels}; partition with group_point_map_times_by_clock_domain() "
            "or pass an explicit clock_domain"
        )
    return min(rt.time_ns for rt in timed if rt.time_ns is not None)


def rebase_point_map_time_seconds_f32(
    resolved: ResolvedPointMapTime,
    t0_ns: int,
    *,
    expected_clock_domain: str | None = None,
) -> float | None:
    """Rebase one resolved point_map time to float seconds ``(t_ns - t0_ns) / 1e9``.

    Returns ``None`` when ``resolved.time_ns is None`` (never ``0.0``). If
    ``expected_clock_domain`` is provided and does not match ``resolved.clock_domain``, raises
    ``ValueError`` to prevent cross-domain subtraction.
    """
    t0 = _validate_int64_ns(t0_ns, "t0_ns")
    if resolved.time_ns is None:
        return None
    if expected_clock_domain is not None and resolved.clock_domain != expected_clock_domain:
        raise ValueError(
            f"point_map image {resolved.image_id} clock_domain {resolved.clock_domain!r} != "
            f"expected_clock_domain {expected_clock_domain!r}; refusing cross-domain rebase"
        )
    return sidecar.rebase_to_seconds_f32(resolved.time_ns, t0)


# --------------------------------------------------------------------------- #
# Validation suite (zero-dep by default; check_arrays=True uses optional NumPy)
# --------------------------------------------------------------------------- #
def validate_point_maps(
    model_dir: str | Path,
    *,
    base_model: BaseModel | None = None,
    sidecars: sidecar.Sidecars | None = None,
    check_arrays: bool = False,
    include_legacy: bool = False,
    xyz_depth_atol: float | None = None,
    xyz_depth_rtol: float | None = None,
) -> list[Problem]:
    """Validate unified ``point_maps.json`` + ``.c4pm`` sidecars (and optionally legacy v0/v1).

    Returns ``[]`` immediately when ``point_maps.json`` is absent (zero impact on v1.0 models).
    Never falls back to COLMAP intrinsics when ``ray_grid_id`` is declared, and never infers
    pixel-domain equality from ``(H, W)`` alone.
    """
    model_path = Path(model_dir)
    pm_json = model_path / POINT_MAPS_JSON
    if not pm_json.exists() and not include_legacy:
        return []
    if not pm_json.exists() and not (model_path / DEPTH_MAPS_JSON).exists():
        return []

    problems: list[Problem] = []
    if pm_json.exists():
        try:
            raw = _load_json_strict(pm_json.read_text(encoding="utf-8"), pm_json)
        except Exception as exc:
            return [Problem(ERROR, "point_map.manifest_invalid", str(exc))]
        if _is_legacy_v0_point_maps_raw(raw) and not include_legacy:
            return []

    try:
        manifest = load_point_maps_manifest(model_path, include_legacy=include_legacy)
    except Exception as exc:
        return [Problem(ERROR, "point_map.manifest_invalid", str(exc))]

    ray_grids: dict[str, RayGridMeta] = {}
    if (model_path / RAY_GRIDS_JSON).exists():
        try:
            ray_grids = load_ray_grids_manifest(model_path)
        except Exception as exc:
            problems.append(Problem(ERROR, "point_map.ray_grids_invalid", str(exc)))

    for _iid, reason in manifest.skipped_legacy_image_ids.items():
        problems.append(Problem(WARNING, "point_map.legacy_skipped", reason))

    sc = sidecars
    if sc is None:
        from colmap4d.v2.binary import is_v2_model_dir

        if is_v2_model_dir(model_path):
            try:
                sc = _load_model_time_sidecars(model_path)
            except Exception as exc:
                problems.append(
                    Problem(
                        ERROR,
                        "point_map.v2_time_source_invalid",
                        f"failed to load colmap4d.v2 image timestamps from {model_path}: {exc}",
                    )
                )
                sc = sidecar.Sidecars()
        else:
            try:
                sc = sidecar.load_sidecars(model_path)
            except Exception:
                sc = sidecar.Sidecars()
    effective_timed_domains: set[str | None] = set()

    for iid, meta in manifest.point_maps.items():
        try:
            target = _resolve_safe_path(model_path, meta.path)
            if not target.exists():
                raise FileNotFoundError(f"missing point_map file {meta.path!r}")
            if meta.source_format == "unified_v2":
                header = read_point_map_header(target)
                _check_pm_header_matches_meta(header, meta)
                if check_arrays:
                    np = _import_numpy()
                    _, arrays = read_point_map_file(
                        target,
                        validate_values=True,
                        mmap_mode="r",
                        xyz_depth_atol=xyz_depth_atol,
                        xyz_depth_rtol=xyz_depth_rtol,
                    )
                    try:
                        if (
                            meta.has_xyz
                            and meta.has_depth
                            and meta.xyz_depth_consistency != "strict"
                        ):
                            bad_c, max_d = _validate_point_map_arrays_chunked(
                                xyz=arrays["xyz"],
                                depth=arrays["depth"],
                                rgb=arrays["rgb"],
                                valid_mask=arrays["valid_mask"],
                                confidence=arrays["confidence"],
                                dtype_name=meta.dtype,
                                color_dtype=meta.color_dtype,
                                xyz_depth_consistency=meta.xyz_depth_consistency,
                                xyz_depth_atol=xyz_depth_atol,
                                xyz_depth_rtol=xyz_depth_rtol,
                                context=f"point_map image {iid}",
                                np_mod=np,
                            )
                            if bad_c > 0:
                                problems.append(
                                    Problem(
                                        WARNING,
                                        "point_map.xyz_depth_mismatch",
                                        f"point_map image {iid} ({meta.xyz_depth_consistency}): "
                                        f"XYZ Z and D disagree on {bad_c} pixel(s) "
                                        f"(max |D - Z|={max_d:.6g}).",
                                    )
                                )
                    finally:
                        for mm in arrays["_memmaps"]:
                            _close_memmap(mm, np)
            elif meta.source_format == "legacy_v0_npy" and check_arrays:
                arr = load_point_map(model_path, iid, mmap_mode="r")
                if arr is not None:
                    _close_memmap(arr, _import_numpy())
        except Exception as exc:
            problems.append(Problem(ERROR, "point_map.invalid", f"point_map image {iid}: {exc}"))
            continue

        if meta.ray_grid_id is not None:
            rg_meta = ray_grids.get(meta.ray_grid_id)
            if rg_meta is None:
                problems.append(
                    Problem(
                        ERROR,
                        "point_map.missing_ray_grid",
                        f"point_map image {iid} references missing ray_grid_id "
                        f"{meta.ray_grid_id!r} (no fallback to COLMAP intrinsics).",
                    )
                )
            else:
                try:
                    check_point_map_ray_grid_compatibility(meta, rg_meta)
                except Exception as exc:
                    problems.append(Problem(ERROR, "point_map.ray_grid_incompatible", str(exc)))

        if base_model is not None:
            img = base_model.images.get(iid)
            if img is None:
                problems.append(
                    Problem(
                        WARNING,
                        "point_map.dangling_image",
                        f"point_map references IMAGE_ID {iid} absent from base model.",
                    )
                )
            else:
                if meta.camera_id is not None and img.camera_id != meta.camera_id:
                    problems.append(
                        Problem(
                            ERROR,
                            "point_map.camera_id_mismatch",
                            f"point_map image {iid} declares camera_id {meta.camera_id} "
                            f"!= model image camera_id {img.camera_id}.",
                        )
                    )
                cam = base_model.cameras.get(img.camera_id)
                if cam is not None and (
                    meta.pixel_domain.source_width != cam.width
                    or meta.pixel_domain.source_height != cam.height
                ):
                    problems.append(
                        Problem(
                            ERROR,
                            "point_map.source_size_mismatch",
                            f"point_map image {iid} source size "
                            f"({meta.pixel_domain.source_width}x"
                            f"{meta.pixel_domain.source_height}) != camera {cam.id} "
                            f"({cam.width}x{cam.height}).",
                        )
                    )

        # Time provenance & clock-domain checks (skip dangling images when base_model present).
        if base_model is None or iid in base_model.images:
            resolved_t = resolve_point_map_time(meta, manifest=manifest, sidecars=sc)
            if resolved_t.time_ns is not None:
                effective_timed_domains.add(resolved_t.clock_domain)
            if resolved_t.source == "explicit":
                if resolved_t.clock_domain is None:
                    problems.append(
                        Problem(
                            WARNING,
                            "point_map.time_clock_domain_absent",
                            f"point_map image {iid} declares explicit time_ns={resolved_t.time_ns} "
                            "without a clock_domain (treated as undeclared relative time; "
                            "cannot be merged across clock domains).",
                        )
                    )
                elif resolved_t.domain_matches_image is False:
                    problems.append(
                        Problem(
                            WARNING,
                            "point_map.clock_domain_differs_from_model",
                            f"point_map image {iid} clock_domain {resolved_t.clock_domain!r} "
                            f"differs from time_meta.json clock_domain "
                            f"{resolved_t.image_clock_domain!r}; do not merge into one axis.",
                        )
                    )
            elif resolved_t.source == "missing" and sc.times:
                problems.append(
                    Problem(
                        WARNING,
                        "point_map.inherited_image_time_missing",
                        f"point_map image {iid} uses time_source='inherit_image' but IMAGE_ID "
                        f"{iid} has no entry in times sidecar (time resolves to None).",
                    )
                )

    if len(effective_timed_domains) > 1:
        domain_labels = sorted(
            "<undeclared>" if d is None else repr(d) for d in effective_timed_domains
        )
        problems.append(
            Problem(
                WARNING,
                "point_map.mixed_clock_domains",
                f"point_maps span multiple distinct clock domains {domain_labels}; "
                "consumers must partition by clock_domain and must not merge them.",
            )
        )

    return problems
