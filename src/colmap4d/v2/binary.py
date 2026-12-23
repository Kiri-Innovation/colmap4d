"""Self-describing, random-access binary table codec for ``colmap4d.v2``.

Every native ``colmap4d.v2`` binary table (``cameras.bin``, ``images.bin``,
``points3D.bin``, ``tracks.bin``) shares one self-describing little-endian framing:

1. **64-byte fixed header** (``<8sHHIQQQQQQ``):
   ``magic(8) | format_version(u16=2) | flags(u16=0) | header_size(u32=64) |
     record_count(u64) | schema_offset(u64=64) | schema_size(u64) |
     index_offset(u64, 8B aligned) | payload_offset(u64, 8B aligned) |
     file_size(u64, exact file size)``
2. **UTF-8 JSON table schema** (``[schema_offset .. schema_offset + schema_size]``,
   zero-padded to 8-byte alignment): declares table name, ID type, core encoding, and
   every embedded extension column ``(field_id, name, type)``.
3. **Sorted random-access index** (``record_count × 24 bytes`` = ``<QQQ``:
   ``record_id, byte_offset, byte_length``), strictly ascending by ``record_id`` —
   enabling true ``O(log N)`` single-record disk random access via binary search + ``seek``
   without decoding other records, while preserving arbitrary non-contiguous IDs.
4. **Record payload** (``[payload_offset .. file_size]``): exact-bounded per-record core
   fields followed by an embedded extension block ``(ext_count: u16, [field_id: u16,
   value_len: u32, bytes[value_len]]*)``.

Zero external dependencies (Python standard library only).
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import struct
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from colmap4d.colmap_io import _MODEL_ID_TO_NAME, _MODEL_NAME_TO_ID, _gc_paused
from colmap4d.ray_depth import _align8_pad, _resolve_safe_path
from colmap4d.v2.registry import (
    ExtensionTypeMismatchError,
    FieldRegistry,
    FieldSpec,
    _trusted_decode_context,
    decode_extension,
    load_field_registry,
    validate_and_encode_extension,
)
from colmap4d.v2.schema import (
    FORMAT_NAME,
    FORMAT_VERSION,
    INVALID_POINT3D_ID,
    CameraV2,
    FormatMismatchError,
    ImageV2,
    LegacyDirectoryOverwriteError,
    ManifestV2,
    ObservationRef,
    Point2DV2,
    Point3DV2,
    SensorV2,
    TrackV2,
    check_uint32,
    check_uint64,
)

MANIFEST_JSON = "manifest.json"
DEFAULT_SENSORS_TABLE_PATH = "sensors.bin"

TABLE_MAGICS: dict[str, bytes] = {
    "cameras": b"C4V2CAM\x00",
    "images": b"C4V2IMG\x00",
    "points3D": b"C4V2P3D\x00",
    "tracks": b"C4V2TRK\x00",
    "sensors": b"C4V2SEN\x00",
}

_FILE_HEADER = struct.Struct("<8sHHIQQQQQQ")  # 64 bytes
_INDEX_ENTRY = struct.Struct("<QQQ")  # 24 bytes: (record_id, byte_offset, byte_length)
_MAX_SCHEMA_BYTES = 16 * 1024 * 1024

# Per-record core binary structs
_CAM_CORE = struct.Struct(
    "<IBBHIIH"
)  # cam_id(u32), kind(u8), model_id(u8), num_params(u16), w(u32), h(u32), rg_len(u16)
_IMG_CORE = struct.Struct(
    "<IIBBH"
)  # img_id(u32), cam_id(u32), flags(u8), reserved(u8), name_len(u16)
_IMG_FLAG_REGISTERED = 0x01
_IMG_FLAG_HAS_POSE = 0x02
_IMG_FLAG_HAS_TIME = 0x04
_IMG_FLAG_HAS_POINT_MAP = 0x08
_IMG_FLAG_HAS_RAY_GRID = 0x10
_IMG_FLAG_HAS_SENSOR = 0x20
_IMG_FLAGS_KNOWN = (
    _IMG_FLAG_REGISTERED
    | _IMG_FLAG_HAS_POSE
    | _IMG_FLAG_HAS_TIME
    | _IMG_FLAG_HAS_POINT_MAP
    | _IMG_FLAG_HAS_RAY_GRID
    | _IMG_FLAG_HAS_SENSOR
)
_POSE_STRUCT = struct.Struct("<ddddddd")  # qw qx qy qz tx ty tz
_P2D_STRUCT = struct.Struct("<ddQ")  # x, y, point3d_id (or INVALID_POINT3D_ID)

_P3D_CORE = struct.Struct("<QdddBBBdB")  # pid(u64), xyz(3*f64), rgb(3*u8), err(f64), flags(u8)
_P3D_FLAG_HAS_TIME = 0x01
_P3D_FLAG_HAS_TRACK = 0x02
_P3D_FLAGS_KNOWN = _P3D_FLAG_HAS_TIME | _P3D_FLAG_HAS_TRACK
_OBS_STRUCT = struct.Struct("<II")  # image_id(u32), point2d_idx(u32)

_TRK_CORE = struct.Struct("<QI")  # track_id(u64), member_count(u32)
_SEN_CORE = struct.Struct("<IH")  # sensor_id(u32), name_utf8_byte_len(u16)

_U16 = struct.Struct("<H")
_U32 = struct.Struct("<I")
_U64 = struct.Struct("<Q")
_I64 = struct.Struct("<q")
_EXT_ITEM_HEAD = struct.Struct("<HI")  # field_id(u16), value_len(u32)

_LEGACY_MARKERS = (
    "cameras.bin",
    "cameras.txt",
    "images.bin",
    "images.txt",
    "points3D.bin",
    "points3D.txt",
    "times.bin",
    "times.txt",
    "points_t.bin",
    "points_t.txt",
    "time_meta.json",
    "point_maps.json",
    "depth_maps.json",
    "ray_grids.json",
    "rigs.bin",
    "rigs.txt",
    "frames.bin",
    "frames.txt",
    "groups.bin",
    "groups.txt",
)


@dataclass(frozen=True)
class FileExtensionColumn:
    field_id: int
    name: str
    type_name: str
    registered_spec: FieldSpec | None  # None when unregistered (skipped on read)


@dataclass(frozen=True)
class TableFileHeader:
    """Validated self-describing binary header of one ``colmap4d.v2`` table file."""

    table: str
    magic: bytes
    format_version: int
    flags: int
    record_count: int
    schema_offset: int
    schema_size: int
    index_offset: int
    payload_offset: int
    file_size: int
    extensions: tuple[FileExtensionColumn, ...]
    skipped_unregistered_fields: tuple[str, ...]


def _fsync_dir(path: Path) -> None:
    """Best-effort POSIX directory fsync for rename durability."""
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _atomic_write_bytes(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError(f"{path}: symlink is not allowed")
    fd, raw_tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(raw_tmp)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def _atomic_write_chunks(path: Path, chunks: list[bytes | bytearray | memoryview]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError(f"{path}: symlink is not allowed")
    fd, raw_tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(raw_tmp)
    try:
        with os.fdopen(fd, "wb") as fh:
            for chunk in chunks:
                if chunk:
                    fh.write(chunk)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


@contextmanager
def staged_v2_directory(model_dir: str | Path, *, overwrite: bool = False):
    """Stage a complete ``colmap4d.v2`` directory in a sibling temp dir, then commit.

    Durability / atomicity semantics (honest POSIX behavior):
    - All tables, ``manifest.json``, and any sidecars are written completely inside a
      sibling staging directory on the same filesystem first. If ANY write or validation
      fails inside the ``with`` block, the staging directory is deleted and ``model_dir``
      is untouched (never torn, never poisoned on retry).
    - **Fresh target** (``not d.exists()``): committed via a single ``os.rename(stage, d)``,
      which is atomic on POSIX.
    - **Existing target** (empty dir or existing v2 dir with ``overwrite=True``): POSIX
      ``rename()`` cannot atomically replace a non-empty directory in one syscall. Commit
      moves ``d`` -> sibling backup dir, moves ``stage`` -> ``d``, rolls back ``backup`` ->
      ``d`` if the second rename fails, and deletes the backup after commit.
    """
    d = guard_directory_for_v2_write(model_dir, overwrite=overwrite)
    d.parent.mkdir(parents=True, exist_ok=True)
    cwd_path: Path | None = None
    try:
        cwd_path = Path(os.getcwd())
    except OSError:
        cwd_path = None
    if d.exists() and cwd_path is not None:
        if d in cwd_path.parents:
            raise ValueError(
                f"{d}: refusing to replace an ancestor of the current working directory "
                f"({cwd_path})"
            )
    was_cwd = d.exists() and cwd_path is not None and cwd_path == d
    stage_dir = Path(tempfile.mkdtemp(dir=d.parent, prefix=f".{d.name}.v2stage."))
    committed = False
    try:
        yield stage_dir
        _fsync_dir(stage_dir)
        if not d.exists():
            os.rename(stage_dir, d)
            committed = True
            _fsync_dir(d.parent)
        else:
            backup_dir = d.parent / f".{d.name}.v2backup.{secrets.token_hex(6)}"
            os.rename(d, backup_dir)
            try:
                os.rename(stage_dir, d)
                committed = True
            except BaseException:
                # Roll back original directory before propagating the failure.
                try:
                    os.rename(backup_dir, d)
                except OSError:
                    pass
                raise
            if was_cwd:
                # Re-anchor process CWD to the live replacement inode before unlinking backup.
                os.chdir(d)
            _fsync_dir(d.parent)
            shutil.rmtree(backup_dir, ignore_errors=True)
    finally:
        if not committed:
            shutil.rmtree(stage_dir, ignore_errors=True)


def _load_json_strict(text: str, path: Path) -> Any:
    def _reject_const(val: str):
        raise ValueError(f"{path}: invalid JSON constant {val!r}")

    def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f"{path}: duplicate JSON key {k!r}")
            obj[k] = v
        return obj

    try:
        return json.loads(text, parse_constant=_reject_const, object_pairs_hook=_no_dups)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: malformed JSON: {exc}") from exc


def is_v2_model_dir(model_dir: str | Path) -> bool:
    """Return ``True`` iff ``model_dir/manifest.json`` declares ``colmap4d.v2`` v2."""
    p = Path(model_dir) / MANIFEST_JSON
    if not p.is_file() or p.is_symlink():
        return False
    try:
        raw = _load_json_strict(p.read_text(encoding="utf-8"), p)
    except Exception:
        return False
    return (
        isinstance(raw, dict)
        and raw.get("format") == FORMAT_NAME
        and type(raw.get("format_version")) is int
        and raw.get("format_version") == FORMAT_VERSION
    )


def guard_directory_for_v2_write(model_dir: str | Path, *, overwrite: bool = False) -> Path:
    """Ensure writing a v2 model will NEVER overwrite a legacy COLMAP/v1, unknown, or future dir."""
    raw_d = Path(model_dir)
    if raw_d.is_symlink():
        raise ValueError(f"{raw_d}: symlink target directory is not allowed")
    d = Path(os.path.abspath(os.fspath(raw_d)))
    if d.is_symlink():
        raise ValueError(f"{d}: symlink target directory is not allowed")
    if d == d.parent:
        raise ValueError(f"{d}: refusing to write colmap4d.v2 model directly to filesystem root")
    if d.exists() and not d.is_dir():
        raise ValueError(f"{d}: target path is not a directory")
    if not d.exists():
        return d

    manifest_path = d / MANIFEST_JSON
    if manifest_path.exists() or manifest_path.is_symlink():
        if not is_v2_model_dir(d):
            raise LegacyDirectoryOverwriteError(
                f"{d}: existing manifest.json is not colmap4d.v2 format_version={FORMAT_VERSION}; "
                "refusing to overwrite"
            )
        if not overwrite:
            raise FileExistsError(
                f"{d}: existing colmap4d.v2 model found; pass overwrite=True to replace"
            )
        return d

    legacy_found = [
        name for name in _LEGACY_MARKERS if (d / name).exists() or (d / name).is_symlink()
    ]
    if legacy_found:
        raise LegacyDirectoryOverwriteError(
            f"{d}: refuses to overwrite legacy COLMAP/colmap4d v1 directory "
            f"(found {legacy_found[:4]}); write colmap4d.v2 to a new directory"
        )
    if any(d.iterdir()):
        raise FileExistsError(
            f"{d}: target directory is non-empty and not a colmap4d.v2 model; "
            "write colmap4d.v2 to a new or empty directory"
        )
    return d


def read_manifest(model_dir: str | Path) -> ManifestV2:
    """Read and strictly validate ``manifest.json`` (rejects legacy v1/COLMAP directories)."""
    d = Path(model_dir)
    if not d.is_dir():
        raise FileNotFoundError(f"{d}: model directory does not exist")
    mpath = d / MANIFEST_JSON
    if mpath.is_symlink():
        raise ValueError(f"{mpath}: symlink is not allowed")
    if not mpath.is_file():
        legacy_found = [name for name in _LEGACY_MARKERS if (d / name).exists()]
        if legacy_found:
            raise FormatMismatchError(
                f"{d}: missing manifest.json but found legacy COLMAP/v1 files {legacy_found[:4]}; "
                "use import_from_v1() or import_from_colmap() instead of reading as colmap4d.v2"
            )
        raise FormatMismatchError(f"{d}: missing colmap4d.v2 manifest.json")
    raw = _load_json_strict(mpath.read_text(encoding="utf-8"), mpath)
    return ManifestV2.from_dict(raw)


def write_manifest(model_dir: str | Path, manifest: ManifestV2) -> Path:
    mpath = Path(model_dir) / MANIFEST_JSON
    payload = (json.dumps(manifest.to_dict(), indent=2, allow_nan=False) + "\n").encode("utf-8")
    return _atomic_write_bytes(mpath, payload)


# --------------------------------------------------------------------------- #
# Table header parsing & self-describing extension schema validation
# --------------------------------------------------------------------------- #
def read_table_header(
    path: str | Path,
    expected_table: str,
    *,
    registry: FieldRegistry | None = None,
) -> TableFileHeader:
    """Read and strictly validate one ``colmap4d.v2`` binary table header & extension schema."""
    if expected_table not in TABLE_MAGICS:
        raise ValueError(f"unknown v2 table {expected_table!r}")
    reg = load_field_registry() if registry is None else registry
    p = Path(path)
    if p.is_symlink():
        raise ValueError(f"{p}: symlink is not allowed")
    actual_size = p.stat().st_size
    if actual_size < _FILE_HEADER.size:
        raise FormatMismatchError(f"{p}: truncated colmap4d.v2 table header ({actual_size} bytes)")

    with p.open("rb") as fh:
        raw_head = fh.read(_FILE_HEADER.size)
        (
            magic,
            ver,
            flags,
            header_size,
            record_count,
            schema_offset,
            schema_size,
            index_offset,
            payload_offset,
            declared_size,
        ) = _FILE_HEADER.unpack(raw_head)

        if magic != TABLE_MAGICS[expected_table]:
            raise FormatMismatchError(
                f"{p}: invalid magic {magic!r} for colmap4d.v2 {expected_table} table "
                f"(expected {TABLE_MAGICS[expected_table]!r}; legacy COLMAP binary files are "
                "not valid v2 tables)"
            )
        if ver != FORMAT_VERSION:
            raise FormatMismatchError(f"{p}: unsupported v2 table format_version {ver}")
        if flags != 0:
            raise ValueError(f"{p}: unknown non-zero table header flags 0x{flags:04x}")
        if header_size != _FILE_HEADER.size:
            raise ValueError(
                f"{p}: invalid header_size {header_size} (expected {_FILE_HEADER.size})"
            )
        if declared_size != actual_size:
            raise ValueError(
                f"{p}: file size mismatch (actual {actual_size} != header {declared_size})"
            )
        if schema_offset != _FILE_HEADER.size:
            raise ValueError(f"{p}: invalid schema_offset {schema_offset}")
        if schema_size == 0 or schema_size > _MAX_SCHEMA_BYTES:
            raise ValueError(f"{p}: invalid schema_size {schema_size}")
        expected_index_off = schema_offset + schema_size + _align8_pad(schema_offset + schema_size)
        if index_offset != expected_index_off:
            raise ValueError(
                f"{p}: index_offset {index_offset} != expected aligned {expected_index_off}"
            )
        index_bytes = record_count * _INDEX_ENTRY.size
        expected_payload_off = index_offset + index_bytes
        if payload_offset != expected_payload_off:
            raise ValueError(
                f"{p}: payload_offset {payload_offset} != expected {expected_payload_off}"
            )
        if payload_offset > actual_size:
            raise ValueError(f"{p}: index extends past EOF ({payload_offset} > {actual_size})")

        raw_schema = fh.read(schema_size)
        pad_len = index_offset - (schema_offset + schema_size)
        raw_pad = fh.read(pad_len) if pad_len else b""

    if any(b != 0 for b in raw_pad):
        raise ValueError(f"{p}: non-zero alignment padding after table schema")
    try:
        schema_obj = _load_json_strict(raw_schema.decode("utf-8"), p)
    except UnicodeDecodeError as exc:
        raise ValueError(f"{p}: table schema is not valid UTF-8") from exc
    if not isinstance(schema_obj, dict):
        raise ValueError(f"{p}: table schema must be a JSON object")
    if (
        schema_obj.get("format") != FORMAT_NAME
        or schema_obj.get("format_version") != FORMAT_VERSION
    ):
        raise FormatMismatchError(f"{p}: table schema format mismatch")
    if schema_obj.get("table") != expected_table:
        raise FormatMismatchError(
            f"{p}: table schema declares {schema_obj.get('table')!r}, expected {expected_table!r}"
        )

    raw_exts = schema_obj.get("extensions", [])
    if not isinstance(raw_exts, list):
        raise ValueError(f"{p}: table schema 'extensions' must be a list")

    ext_cols: list[FileExtensionColumn] = []
    skipped_unreg: list[str] = []
    seen_fids: set[int] = set()
    seen_names: set[str] = set()
    for entry in raw_exts:
        if not isinstance(entry, dict):
            raise ValueError(f"{p}: extension schema entry must be an object")
        fid = entry.get("field_id")
        name = entry.get("name")
        type_name = entry.get("type")
        if isinstance(fid, bool) or type(fid) is not int or fid < 0 or fid > 0xFFFF:
            raise ValueError(f"{p}: invalid extension field_id {fid!r}")
        if not isinstance(name, str) or not name:
            raise ValueError(f"{p}: invalid extension name {name!r}")
        if not isinstance(type_name, str) or not type_name:
            raise ValueError(f"{p}: invalid extension type {type_name!r}")
        if fid in seen_fids or name in seen_names:
            raise ValueError(f"{p}: duplicate extension field_id/name ({fid}, {name!r})")
        seen_fids.add(fid)
        seen_names.add(name)

        reg_spec = reg.get(expected_table, name)
        if reg_spec is not None:
            if reg_spec.type_name != type_name:
                raise ExtensionTypeMismatchError(
                    f"{p}: registered field {expected_table}.{name} has schema type "
                    f"{type_name!r}, expected {reg_spec.type_name!r}"
                )
        else:
            skipped_unreg.append(name)
        ext_cols.append(
            FileExtensionColumn(
                field_id=fid,
                name=name,
                type_name=type_name,
                registered_spec=reg_spec,
            )
        )

    return TableFileHeader(
        table=expected_table,
        magic=magic,
        format_version=ver,
        flags=flags,
        record_count=record_count,
        schema_offset=schema_offset,
        schema_size=schema_size,
        index_offset=index_offset,
        payload_offset=payload_offset,
        file_size=actual_size,
        extensions=tuple(ext_cols),
        skipped_unregistered_fields=tuple(skipped_unreg),
    )


# --------------------------------------------------------------------------- #
# Embedded extension block encode / decode (per record)
# --------------------------------------------------------------------------- #
def _encode_ext_block(
    extensions: dict[str, Any],
    name_to_fid: dict[str, tuple[int, FieldSpec]],
) -> bytes:
    if not extensions:
        return _U16.pack(0)
    buf = bytearray(_U16.pack(len(extensions)))
    for name in sorted(extensions):
        fid, spec = name_to_fid[name]
        val_bytes = validate_and_encode_extension(spec, extensions[name])
        buf += _EXT_ITEM_HEAD.pack(fid, len(val_bytes))
        buf += val_bytes
    return bytes(buf)


def _decode_ext_block(
    data: bytes,
    off: int,
    end: int,
    fid_map: dict[int, FileExtensionColumn],
    context: str,
) -> tuple[dict[str, Any], int]:
    if off + 2 > end:
        raise ValueError(f"{context}: truncated extension count")
    (ext_count,) = _U16.unpack_from(data, off)
    off += 2
    out: dict[str, Any] = {}
    seen_fids: set[int] = set()
    for _ in range(ext_count):
        if off + _EXT_ITEM_HEAD.size > end:
            raise ValueError(f"{context}: truncated extension item header")
        fid, vlen = _EXT_ITEM_HEAD.unpack_from(data, off)
        off += _EXT_ITEM_HEAD.size
        if off + vlen > end:
            raise ValueError(f"{context}: extension field_id={fid} payload exceeds record bounds")
        if fid in seen_fids:
            raise ValueError(f"{context}: duplicate extension field_id={fid} in record")
        seen_fids.add(fid)
        col = fid_map.get(fid)
        if col is None:
            raise ValueError(f"{context}: record references undeclared extension field_id={fid}")
        raw_val = data[off : off + vlen]
        off += vlen
        if col.registered_spec is not None:
            # Registered & present -> decode with strict type/size check.
            out[col.name] = decode_extension(col.registered_spec, raw_val)
        # Else: unregistered -> skip safely (dropped on rewrite).
    return out, off


# --------------------------------------------------------------------------- #
# Per-table record encoders / decoders
# --------------------------------------------------------------------------- #
def _encode_camera_record(cam: CameraV2, name_to_fid: dict[str, tuple[int, FieldSpec]]) -> bytes:
    if cam.intrinsics_kind == "parametric":
        kind_code = 1
        model_id = _MODEL_NAME_TO_ID[cam.model]
        rg_bytes = b""
        params_bytes = struct.pack(f"<{len(cam.params)}d", *cam.params)
    else:
        kind_code = 2
        model_id = 0
        assert cam.ray_grid_id is not None
        rg_bytes = cam.ray_grid_id.encode("utf-8")
        params_bytes = b""
    head = _CAM_CORE.pack(
        cam.camera_id,
        kind_code,
        model_id,
        len(cam.params),
        cam.width,
        cam.height,
        len(rg_bytes),
    )
    return head + params_bytes + rg_bytes + _encode_ext_block(cam.extensions, name_to_fid)


def _decode_camera_record(
    data: bytes, expected_id: int, fid_map: dict[int, FileExtensionColumn], context: str
) -> CameraV2:
    end = len(data)
    if _CAM_CORE.size > end:
        raise ValueError(f"{context}: truncated camera record")
    cid, kind_code, model_id, nparams, w, h, rg_len = _CAM_CORE.unpack_from(data, 0)
    if cid != expected_id:
        raise ValueError(f"{context}: record camera_id {cid} != index id {expected_id}")
    off = _CAM_CORE.size
    params_nbytes = nparams * 8
    if off + params_nbytes + rg_len > end:
        raise ValueError(f"{context}: truncated camera params/ray_grid_id")
    params = struct.unpack_from(f"<{nparams}d", data, off) if nparams else ()
    off += params_nbytes
    raw_rg = data[off : off + rg_len]
    off += rg_len
    exts, off = _decode_ext_block(data, off, end, fid_map, context)
    if off != end:
        raise ValueError(f"{context}: trailing bytes in camera record ({end - off} bytes)")

    if kind_code == 1:
        if model_id not in _MODEL_ID_TO_NAME:
            raise ValueError(f"{context}: unknown COLMAP camera model_id {model_id}")
        if rg_len != 0:
            raise ValueError(f"{context}: parametric camera has non-empty ray_grid_id")
        return CameraV2(
            camera_id=cid,
            width=w,
            height=h,
            intrinsics_kind="parametric",
            model=_MODEL_ID_TO_NAME[model_id],
            params=params,
            ray_grid_id=None,
            extensions=exts,
        )
    if kind_code == 2:
        try:
            rg_id = raw_rg.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{context}: invalid UTF-8 ray_grid_id") from exc
        return CameraV2(
            camera_id=cid,
            width=w,
            height=h,
            intrinsics_kind="ray_grid",
            model="RAY_GRID",
            params=params,
            ray_grid_id=rg_id,
            extensions=exts,
        )
    raise ValueError(f"{context}: unknown camera intrinsics kind code {kind_code}")


def _encode_image_record(img: ImageV2, name_to_fid: dict[str, tuple[int, FieldSpec]]) -> bytes:
    name_bytes = img.name.encode("utf-8")
    if len(name_bytes) > 0xFFFF:
        raise ValueError(f"image {img.image_id}: name too long ({len(name_bytes)} bytes)")
    flags = 0
    if img.registered:
        flags |= _IMG_FLAG_REGISTERED
    if img.has_pose:
        flags |= _IMG_FLAG_HAS_POSE
    if img.time_ns is not None:
        flags |= _IMG_FLAG_HAS_TIME
    if img.point_map_id is not None:
        flags |= _IMG_FLAG_HAS_POINT_MAP
    if img.ray_grid_id is not None:
        flags |= _IMG_FLAG_HAS_RAY_GRID
    if img.sensor_id is not None:
        flags |= _IMG_FLAG_HAS_SENSOR

    buf = bytearray(_IMG_CORE.pack(img.image_id, img.camera_id, flags, 0, len(name_bytes)))
    buf += name_bytes
    if img.has_pose:
        assert img.qvec is not None and img.tvec is not None
        buf += _POSE_STRUCT.pack(*img.qvec, *img.tvec)
    if img.time_ns is not None:
        buf += _I64.pack(img.time_ns)
    if img.point_map_id is not None:
        buf += _U32.pack(img.point_map_id)
    if img.ray_grid_id is not None:
        rg_bytes = img.ray_grid_id.encode("utf-8")
        buf += _U16.pack(len(rg_bytes))
        buf += rg_bytes
    if img.sensor_id is not None:
        buf += _U32.pack(img.sensor_id)

    buf += _U32.pack(len(img.points2D))
    for pt in img.points2D:
        buf += _P2D_STRUCT.pack(
            pt.x, pt.y, INVALID_POINT3D_ID if pt.point3d_id is None else pt.point3d_id
        )
    buf += _encode_ext_block(img.extensions, name_to_fid)
    return bytes(buf)


def _decode_image_record(
    data: bytes, expected_id: int, fid_map: dict[int, FileExtensionColumn], context: str
) -> ImageV2:
    end = len(data)
    if _IMG_CORE.size > end:
        raise ValueError(f"{context}: truncated image record")
    iid, cid, flags, reserved, name_len = _IMG_CORE.unpack_from(data, 0)
    if iid != expected_id:
        raise ValueError(f"{context}: record image_id {iid} != index id {expected_id}")
    if reserved != 0 or (flags & ~_IMG_FLAGS_KNOWN):
        raise ValueError(f"{context}: invalid image flags 0x{flags:02x} / reserved {reserved}")
    off = _IMG_CORE.size
    if off + name_len > end:
        raise ValueError(f"{context}: truncated image name")
    try:
        name = data[off : off + name_len].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{context}: invalid UTF-8 image name") from exc
    off += name_len

    qvec = tvec = None
    if flags & _IMG_FLAG_HAS_POSE:
        if off + _POSE_STRUCT.size > end:
            raise ValueError(f"{context}: truncated image pose")
        qw, qx, qy, qz, tx, ty, tz = _POSE_STRUCT.unpack_from(data, off)
        qvec = (qw, qx, qy, qz)
        tvec = (tx, ty, tz)
        off += _POSE_STRUCT.size

    time_ns = None
    if flags & _IMG_FLAG_HAS_TIME:
        if off + 8 > end:
            raise ValueError(f"{context}: truncated image time_ns")
        (time_ns,) = _I64.unpack_from(data, off)
        off += 8

    point_map_id = None
    if flags & _IMG_FLAG_HAS_POINT_MAP:
        if off + 4 > end:
            raise ValueError(f"{context}: truncated image point_map_id")
        (point_map_id,) = _U32.unpack_from(data, off)
        off += 4

    ray_grid_id = None
    if flags & _IMG_FLAG_HAS_RAY_GRID:
        if off + 2 > end:
            raise ValueError(f"{context}: truncated image ray_grid_id len")
        (rg_len,) = _U16.unpack_from(data, off)
        off += 2
        if off + rg_len > end:
            raise ValueError(f"{context}: truncated image ray_grid_id")
        try:
            ray_grid_id = data[off : off + rg_len].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{context}: invalid UTF-8 image ray_grid_id") from exc
        off += rg_len

    sensor_id = None
    if flags & _IMG_FLAG_HAS_SENSOR:
        if off + 4 > end:
            raise ValueError(f"{context}: truncated image sensor_id")
        (sensor_id,) = _U32.unpack_from(data, off)
        off += 4

    if off + 4 > end:
        raise ValueError(f"{context}: truncated image points2D count")
    (n2d,) = _U32.unpack_from(data, off)
    off += 4
    p2d_bytes = n2d * _P2D_STRUCT.size
    if off + p2d_bytes > end:
        raise ValueError(f"{context}: truncated image points2D array")
    points2d: list[Point2DV2] = []
    for _ in range(n2d):
        x, y, pid_raw = _P2D_STRUCT.unpack_from(data, off)
        off += _P2D_STRUCT.size
        points2d.append(
            Point2DV2(x=x, y=y, point3d_id=None if pid_raw == INVALID_POINT3D_ID else pid_raw)
        )

    exts, off = _decode_ext_block(data, off, end, fid_map, context)
    if off != end:
        raise ValueError(f"{context}: trailing bytes in image record ({end - off} bytes)")

    return ImageV2(
        image_id=iid,
        camera_id=cid,
        name=name,
        registered=bool(flags & _IMG_FLAG_REGISTERED),
        qvec=qvec,
        tvec=tvec,
        time_ns=time_ns,
        points2D=points2d,
        point_map_id=point_map_id,
        ray_grid_id=ray_grid_id,
        extensions=exts,
        sensor_id=sensor_id,
    )


def _encode_point3d_record(pt: Point3DV2, name_to_fid: dict[str, tuple[int, FieldSpec]]) -> bytes:
    flags = 0
    if pt.time_ns is not None:
        flags |= _P3D_FLAG_HAS_TIME
    if pt.track_id is not None:
        flags |= _P3D_FLAG_HAS_TRACK

    buf = bytearray(
        _P3D_CORE.pack(
            pt.point3d_id,
            pt.xyz[0],
            pt.xyz[1],
            pt.xyz[2],
            pt.rgb[0],
            pt.rgb[1],
            pt.rgb[2],
            pt.error,
            flags,
        )
    )
    if pt.time_ns is not None:
        buf += _I64.pack(pt.time_ns)
    if pt.track_id is not None:
        buf += _U64.pack(pt.track_id)
    buf += _U32.pack(len(pt.observations))
    for obs in pt.observations:
        buf += _OBS_STRUCT.pack(obs.image_id, obs.point2d_idx)
    buf += _encode_ext_block(pt.extensions, name_to_fid)
    return bytes(buf)


def _decode_point3d_record(
    data: bytes, expected_id: int, fid_map: dict[int, FileExtensionColumn], context: str
) -> Point3DV2:
    end = len(data)
    if _P3D_CORE.size > end:
        raise ValueError(f"{context}: truncated point3D record")
    pid, x, y, z, r, g, b, err, flags = _P3D_CORE.unpack_from(data, 0)
    if pid != expected_id:
        raise ValueError(f"{context}: record point3d_id {pid} != index id {expected_id}")
    if flags & ~_P3D_FLAGS_KNOWN:
        raise ValueError(f"{context}: unknown point3D flags 0x{flags:02x}")
    off = _P3D_CORE.size

    time_ns = None
    if flags & _P3D_FLAG_HAS_TIME:
        if off + 8 > end:
            raise ValueError(f"{context}: truncated point3D time_ns")
        (time_ns,) = _I64.unpack_from(data, off)
        off += 8

    track_id = None
    if flags & _P3D_FLAG_HAS_TRACK:
        if off + 8 > end:
            raise ValueError(f"{context}: truncated point3D track_id")
        (track_id,) = _U64.unpack_from(data, off)
        off += 8

    if off + 4 > end:
        raise ValueError(f"{context}: truncated point3D observation count")
    (nobs,) = _U32.unpack_from(data, off)
    off += 4
    obs_bytes = nobs * _OBS_STRUCT.size
    if off + obs_bytes > end:
        raise ValueError(f"{context}: truncated point3D observations")
    observations: list[ObservationRef] = []
    for _ in range(nobs):
        img_id, p2d_idx = _OBS_STRUCT.unpack_from(data, off)
        off += _OBS_STRUCT.size
        observations.append(ObservationRef(image_id=img_id, point2d_idx=p2d_idx))

    exts, off = _decode_ext_block(data, off, end, fid_map, context)
    if off != end:
        raise ValueError(f"{context}: trailing bytes in point3D record ({end - off} bytes)")

    return Point3DV2(
        point3d_id=pid,
        xyz=(x, y, z),
        rgb=(r, g, b),
        error=err,
        time_ns=time_ns,
        track_id=track_id,
        observations=observations,
        extensions=exts,
    )


def _encode_track_record(trk: TrackV2, name_to_fid: dict[str, tuple[int, FieldSpec]]) -> bytes:
    buf = bytearray(_TRK_CORE.pack(trk.track_id, len(trk.point3d_ids)))
    if trk.point3d_ids:
        buf += struct.pack(f"<{len(trk.point3d_ids)}Q", *trk.point3d_ids)
    buf += _encode_ext_block(trk.extensions, name_to_fid)
    return bytes(buf)


def _decode_track_record(
    data: bytes, expected_id: int, fid_map: dict[int, FileExtensionColumn], context: str
) -> TrackV2:
    end = len(data)
    if _TRK_CORE.size > end:
        raise ValueError(f"{context}: truncated track record")
    tid, count = _TRK_CORE.unpack_from(data, 0)
    if tid != expected_id:
        raise ValueError(f"{context}: record track_id {tid} != index id {expected_id}")
    off = _TRK_CORE.size
    mem_bytes = count * 8
    if off + mem_bytes > end:
        raise ValueError(f"{context}: truncated track member list")
    pids = list(struct.unpack_from(f"<{count}Q", data, off)) if count else []
    off += mem_bytes
    exts, off = _decode_ext_block(data, off, end, fid_map, context)
    if off != end:
        raise ValueError(f"{context}: trailing bytes in track record ({end - off} bytes)")
    return TrackV2(track_id=tid, point3d_ids=pids, extensions=exts)


def _encode_sensor_record(sen: SensorV2, name_to_fid: dict[str, tuple[int, FieldSpec]]) -> bytes:
    if sen.name is None:
        name_bytes = b""
    else:
        name_bytes = sen.name.encode("utf-8")
        if len(name_bytes) > 0xFFFF:
            raise ValueError(f"sensor {sen.sensor_id}: name too long ({len(name_bytes)} bytes)")
    head = _SEN_CORE.pack(sen.sensor_id, len(name_bytes))
    return head + name_bytes + _encode_ext_block(sen.extensions, name_to_fid)


def _decode_sensor_record(
    data: bytes, expected_id: int, fid_map: dict[int, FileExtensionColumn], context: str
) -> SensorV2:
    end = len(data)
    if _SEN_CORE.size > end:
        raise ValueError(f"{context}: truncated sensor record")
    sid, name_len = _SEN_CORE.unpack_from(data, 0)
    if sid != expected_id:
        raise ValueError(f"{context}: record sensor_id {sid} != index id {expected_id}")
    off = _SEN_CORE.size
    if off + name_len > end:
        raise ValueError(f"{context}: truncated sensor name")
    if name_len == 0:
        name: str | None = None
    else:
        try:
            name = data[off : off + name_len].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{context}: invalid UTF-8 sensor name") from exc
    off += name_len
    exts, off = _decode_ext_block(data, off, end, fid_map, context)
    if off != end:
        raise ValueError(f"{context}: trailing bytes in sensor record ({end - off} bytes)")
    return SensorV2(sensor_id=sid, name=name, extensions=exts)


_ENCODERS = {
    "cameras": _encode_camera_record,
    "images": _encode_image_record,
    "points3D": _encode_point3d_record,
    "tracks": _encode_track_record,
    "sensors": _encode_sensor_record,
}
_DECODERS = {
    "cameras": _decode_camera_record,
    "images": _decode_image_record,
    "points3D": _decode_point3d_record,
    "tracks": _decode_track_record,
    "sensors": _decode_sensor_record,
}
_ID_TYPES = {
    "cameras": "uint32",
    "images": "uint32",
    "points3D": "uint64",
    "tracks": "uint64",
    "sensors": "uint32",
}


# --------------------------------------------------------------------------- #
# Full table writer, full table reader, and O(log N) disk random-access reader
# --------------------------------------------------------------------------- #
def write_table_file(
    path: str | Path,
    table: str,
    records: dict[int, Any],
    *,
    registry: FieldRegistry | None = None,
) -> TableFileHeader:
    """Atomically write one self-describing ``colmap4d.v2`` binary table with sorted index."""
    if table not in TABLE_MAGICS:
        raise ValueError(f"unknown v2 table {table!r}")
    reg = load_field_registry() if registry is None else registry
    encoder = _ENCODERS[table]

    # Collect all registered extension fields actually present across records.
    used_ext_names: set[str] = set()
    for rec in records.values():
        for name in rec.extensions:
            reg.require(table, name)
            used_ext_names.add(name)

    sorted_ext_names = sorted(used_ext_names)
    name_to_fid: dict[str, tuple[int, FieldSpec]] = {}
    ext_schema_list: list[dict[str, Any]] = []
    for fid, name in enumerate(sorted_ext_names):
        spec = reg.require(table, name)
        name_to_fid[name] = (fid, spec)
        ext_schema_list.append({"field_id": fid, "name": name, "type": spec.type_name})

    schema_obj = {
        "format": FORMAT_NAME,
        "format_version": FORMAT_VERSION,
        "table": table,
        "id_type": _ID_TYPES[table],
        "index_entry_bytes": _INDEX_ENTRY.size,
        "extensions": ext_schema_list,
    }
    schema_bytes = json.dumps(schema_obj, separators=(",", ":"), allow_nan=False).encode("utf-8")
    schema_offset = _FILE_HEADER.size
    schema_pad = _align8_pad(schema_offset + len(schema_bytes))
    index_offset = schema_offset + len(schema_bytes) + schema_pad
    sorted_ids = sorted(records.keys())
    payload_offset = index_offset + len(sorted_ids) * _INDEX_ENTRY.size

    # Encode all records and build sorted random-access index.
    index_buf = bytearray()
    payload_buf = bytearray()
    cur_off = payload_offset
    for rid in sorted_ids:
        rec_bytes = encoder(records[rid], name_to_fid)
        index_buf += _INDEX_ENTRY.pack(rid, cur_off, len(rec_bytes))
        payload_buf += rec_bytes
        cur_off += len(rec_bytes)

    total_size = cur_off
    file_head = _FILE_HEADER.pack(
        TABLE_MAGICS[table],
        FORMAT_VERSION,
        0,
        _FILE_HEADER.size,
        len(sorted_ids),
        schema_offset,
        len(schema_bytes),
        index_offset,
        payload_offset,
        total_size,
    )
    out_path = _atomic_write_chunks(
        Path(path),
        [file_head, schema_bytes, b"\x00" * schema_pad, index_buf, payload_buf],
    )
    return read_table_header(out_path, table, registry=reg)


def read_table_file(
    path: str | Path,
    table: str,
    *,
    registry: FieldRegistry | None = None,
) -> tuple[TableFileHeader, dict[int, Any]]:
    """Read and validate all records of one ``colmap4d.v2`` binary table."""
    reg = load_field_registry() if registry is None else registry
    p = Path(path)
    header = read_table_header(p, table, registry=reg)
    decoder = _DECODERS[table]
    fid_map = {col.field_id: col for col in header.extensions}

    raw = p.read_bytes()
    if len(raw) != header.file_size:
        raise ValueError(f"{p}: file size changed during read ({len(raw)} != {header.file_size})")

    records: dict[int, Any] = {}
    prev_id: int | None = None
    prev_end = header.payload_offset
    idx_off = header.index_offset
    with _gc_paused(), _trusted_decode_context(reg):
        for i in range(header.record_count):
            rid, rec_off, rec_len = _INDEX_ENTRY.unpack_from(raw, idx_off)
            idx_off += _INDEX_ENTRY.size
            if prev_id is not None and rid <= prev_id:
                raise ValueError(
                    f"{p}: index record IDs must be strictly ascending (got {rid} after {prev_id})"
                )
            if rec_off < header.payload_offset or rec_off + rec_len > header.file_size:
                raise ValueError(
                    f"{p}: index entry {i} (id={rid}) out of payload bounds "
                    f"({rec_off}..{rec_off + rec_len}, file_size={header.file_size})"
                )
            if rec_off < prev_end:
                raise ValueError(f"{p}: overlapping payload entry {i} (id={rid})")
            rec_bytes = raw[rec_off : rec_off + rec_len]
            records[rid] = decoder(rec_bytes, rid, fid_map, f"{p}[id={rid}]")
            prev_id = rid
            prev_end = rec_off + rec_len

    if prev_end != header.file_size:
        raise ValueError(
            f"{p}: unindexed trailing payload bytes ({header.file_size - prev_end} bytes)"
        )
    return header, records


class TableRandomAccessReader:
    """True ``O(log N)`` random-access reader for one ``colmap4d.v2`` binary table.

    Binary-searches the on-disk sorted index via ``seek`` and reads ONLY the requested
    record's exact byte slice (never loads the entire table into memory).
    """

    def __init__(
        self,
        path: str | Path,
        table: str,
        *,
        registry: FieldRegistry | None = None,
    ) -> None:
        self.path = Path(path)
        self.table = table
        self._registry = load_field_registry() if registry is None else registry
        self.header = read_table_header(self.path, table, registry=self._registry)
        self._decoder = _DECODERS[table]
        self._fid_map = {col.field_id: col for col in self.header.extensions}
        self._fh = self.path.open("rb")

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> TableRandomAccessReader:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __len__(self) -> int:
        return self.header.record_count

    def _read_index_at(self, idx: int) -> tuple[int, int, int]:
        self._fh.seek(self.header.index_offset + idx * _INDEX_ENTRY.size)
        raw = self._fh.read(_INDEX_ENTRY.size)
        if len(raw) != _INDEX_ENTRY.size:
            raise ValueError(f"{self.path}: truncated index entry {idx}")
        return _INDEX_ENTRY.unpack(raw)

    def _validate_id(self, record_id: int) -> int:
        if _ID_TYPES[self.table] == "uint32":
            return check_uint32(record_id, f"{self.table}.record_id")
        return check_uint64(record_id, f"{self.table}.record_id")

    def _locate(self, record_id: int) -> tuple[int, int] | None:
        rid_key = self._validate_id(record_id)
        lo = 0
        hi = self.header.record_count - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            rid, rec_off, rec_len = self._read_index_at(mid)
            if rid == rid_key:
                if (
                    rec_off < self.header.payload_offset
                    or rec_off + rec_len > self.header.file_size
                ):
                    raise ValueError(
                        f"{self.path}: index entry for id={rid_key} out of payload bounds"
                    )
                return rec_off, rec_len
            if rid < rid_key:
                lo = mid + 1
            else:
                hi = mid - 1
        return None

    def contains(self, record_id: int) -> bool:
        return self._locate(record_id) is not None

    def get(self, record_id: int) -> Any | None:
        """Read ONE record by ID via ``O(log N)`` disk binary search + single ``seek``."""
        rid_key = self._validate_id(record_id)
        loc = self._locate(rid_key)
        if loc is None:
            return None
        rec_off, rec_len = loc
        self._fh.seek(rec_off)
        rec_bytes = self._fh.read(rec_len)
        if len(rec_bytes) != rec_len:
            raise ValueError(f"{self.path}: truncated payload for id={rid_key}")
        with _trusted_decode_context(self._registry):
            return self._decoder(rec_bytes, rid_key, self._fid_map, f"{self.path}[id={rid_key}]")

    def get_at(self, index: int) -> Any:
        """Read ONE record by 0-based sorted-index position via ``O(1)`` disk ``seek``."""
        if (
            isinstance(index, bool)
            or type(index) is not int
            or index < 0
            or index >= self.header.record_count
        ):
            raise IndexError(
                f"{self.path}: index {index} out of range [0, {self.header.record_count})"
            )
        rid, rec_off, rec_len = self._read_index_at(index)
        if rec_off < self.header.payload_offset or rec_off + rec_len > self.header.file_size:
            raise ValueError(f"{self.path}: index entry {index} (id={rid}) out of payload bounds")
        self._fh.seek(rec_off)
        rec_bytes = self._fh.read(rec_len)
        if len(rec_bytes) != rec_len:
            raise ValueError(f"{self.path}: truncated payload for index {index} (id={rid})")
        with _trusted_decode_context(self._registry):
            return self._decoder(rec_bytes, rid, self._fid_map, f"{self.path}[id={rid}]")

    def read_ids(self) -> list[int]:
        """Read only the sorted record IDs from the index without touching record payloads."""
        self._fh.seek(self.header.index_offset)
        raw = self._fh.read(self.header.record_count * _INDEX_ENTRY.size)
        if len(raw) != self.header.record_count * _INDEX_ENTRY.size:
            raise ValueError(f"{self.path}: truncated index block")
        return [
            _INDEX_ENTRY.unpack_from(raw, i * _INDEX_ENTRY.size)[0]
            for i in range(self.header.record_count)
        ]


def resolve_table_path(model_dir: str | Path, manifest: ManifestV2, table: str) -> Path:
    return _resolve_safe_path(model_dir, manifest.tables[table])
