"""Experimental v0 opt-in per-image dense point map sidecar (NOT YET FROZEN).

This module implements an opt-in, per-image dense XYZ point-map extension placed
alongside a standard COLMAP sparse model directory:

    point_maps.json             -- root index (version = 1), keyed by IMAGE_ID string
    point_maps/<IMAGE_ID>.npy   -- C-order little-endian float32 (H, W, 3), mmap-able

Storage and geometric conventions (experimental v0; see ``docs/experimental/point-maps-v0.md``):

- Camera-local coordinates: ``+X`` right, ``+Y`` down, ``+Z`` forward.
- Pixel grid: top-left pixel center at ``(0, 0)``, matching the exact spatial dimensions
  ``(height, width)`` of the corresponding COLMAP model image version (identity grid only;
  no implicit crop/resize guessing).
- Invalid samples are stored as all-NaN ``[NaN, NaN, NaN]``; no implicit confidence
  thresholding or interpolation is performed. ``+/-inf`` and partial-NaN pixels are rejected.
- Scale factor ``meters_per_unit`` is a positive finite float, or ``None`` (``null``) when unknown.
- Point maps are independent of ``points3D``: they do not register ``POINT3D_ID``s/tracks,
  do not duplicate into ``points3D``, and do not require a ``ray_map``.

Core ``colmap4d`` stays zero-dependency. NumPy is an optional, lazily imported dependency
used only by :func:`load_point_map` and :func:`write_point_map`; :func:`read_point_map_index`
uses the Python standard library only.
"""

from __future__ import annotations

import ast
import json
import math
import numbers
import os
import struct
import tempfile
from pathlib import Path
from typing import Any, NoReturn

POINT_MAPS_INDEX = "point_maps.json"
POINT_MAPS_DIR = "point_maps"
POINT_MAPS_VERSION = 1

_MAX_UINT32 = (1 << 32) - 1
_ALLOWED_MMAP_MODES = frozenset({None, "r", "c"})
_VALIDATE_CHUNK_ROWS = 256
_MAX_NPY_V3_HEADER_BYTES = 1024 * 1024

__all__ = [
    "POINT_MAPS_DIR",
    "POINT_MAPS_INDEX",
    "POINT_MAPS_VERSION",
    "load_point_map",
    "read_point_map_index",
    "write_point_map",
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
