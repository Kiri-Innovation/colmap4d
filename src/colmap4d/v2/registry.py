"""Built-in single extension field registry for ``colmap4d.v2``.

The authoritative registry lives in ``colmap4d/v2/fields.json`` and is packaged inside
the wheel. Extension values are embedded directly in their owning table's binary records:

- Registered + present in file & record  -> decoded and exposed in ``record.extensions``.
- Registered + absent in file or record  -> omitted (NEVER filled with a default value).
- Registered + mismatched type on disk   -> raises :class:`ExtensionTypeMismatchError`.
- Unregistered in ``fields.json``        -> skipped safely on read and dropped on rewrite.
"""

from __future__ import annotations

import json
import math
import numbers
import re
import struct
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Any

REGISTRY_FORMAT = "colmap4d.v2.fields"
REGISTRY_VERSION = 1
V2_TABLE_NAMES = ("cameras", "images", "points3D", "tracks", "sensors")

_VEC_TYPE_RE = re.compile(r"^(float32|float64)\[([1-9][0-9]*)\]$")
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_UINT64_MAX = (1 << 64) - 1

_ACTIVE_REGISTRY: ContextVar[FieldRegistry | None] = ContextVar(
    "colmap4d_v2_active_registry", default=None
)
_TRUSTED_DECODE: ContextVar[bool] = ContextVar("colmap4d_v2_trusted_decode", default=False)


class ExtensionFieldError(ValueError):
    """Base error for ``colmap4d.v2`` extension registry / encoding violations."""


class UnregisteredFieldError(ExtensionFieldError):
    """Raised when writing an extension field not registered in built-in ``fields.json``."""


class ExtensionTypeMismatchError(ExtensionFieldError):
    """Raised when a registered field's wire type or value does not match ``fields.json``."""


@dataclass(frozen=True)
class FieldSpec:
    """One registered extension field definition from built-in ``fields.json``."""

    table: str
    name: str
    type_name: str
    description: str = ""
    path_kind: str | None = None
    frame: str | None = None
    unit: str | None = None
    non_empty: bool = False

    @property
    def fixed_byte_size(self) -> int | None:
        return fixed_wire_size(self.type_name)


def fixed_wire_size(type_name: str) -> int | None:
    """Return fixed wire byte size for scalar/vector types, or ``None`` for variable-length."""
    if type_name in ("string", "bytes"):
        return None
    if type_name == "bool":
        return 1
    if type_name == "float32":
        return 4
    if type_name in ("int64", "uint64", "float64"):
        return 8
    m = _VEC_TYPE_RE.match(type_name)
    if m:
        elem = 4 if m.group(1) == "float32" else 8
        return elem * int(m.group(2))
    raise ExtensionTypeMismatchError(f"unsupported extension type {type_name!r}")


def _validate_relative_posix_path(value: str, context: str) -> str:
    if not value:
        raise ExtensionTypeMismatchError(f"{context}: path must be non-empty")
    if "\x00" in value or "\\" in value or value.startswith("/") or ":" in value:
        raise ExtensionTypeMismatchError(f"{context}: unsafe relative POSIX path {value!r}")
    parts = value.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise ExtensionTypeMismatchError(
            f"{context}: relative POSIX path contains invalid segment {value!r}"
        )
    return value


def _is_bool_like(v: Any) -> bool:
    return isinstance(v, bool) or type(v).__name__ == "bool_"


def validate_and_encode_extension(spec: FieldSpec, value: Any) -> bytes:
    """Validate a Python value against ``spec`` and encode it to little-endian wire bytes."""
    t = spec.type_name
    ctx = f"{spec.table}.{spec.name} ({t})"

    if t == "string":
        if not isinstance(value, str):
            raise ExtensionTypeMismatchError(f"{ctx}: expected str, got {type(value).__name__}")
        if spec.non_empty and not value.strip():
            raise ExtensionTypeMismatchError(f"{ctx}: string must be non-empty")
        if spec.path_kind == "relative_posix":
            _validate_relative_posix_path(value, ctx)
        return value.encode("utf-8")

    if t == "bytes":
        if not isinstance(value, (bytes, bytearray)):
            raise ExtensionTypeMismatchError(f"{ctx}: expected bytes, got {type(value).__name__}")
        return bytes(value)

    if t == "bool":
        if not isinstance(value, bool):
            raise ExtensionTypeMismatchError(f"{ctx}: expected bool, got {type(value).__name__}")
        return struct.pack("<B", 1 if value else 0)

    if t == "int64":
        if _is_bool_like(value) or not isinstance(value, numbers.Integral):
            raise ExtensionTypeMismatchError(f"{ctx}: expected int64, got {type(value).__name__}")
        ival = int(value)
        if ival < _INT64_MIN or ival > _INT64_MAX:
            raise ExtensionTypeMismatchError(f"{ctx}: int64 out of range: {ival}")
        return struct.pack("<q", ival)

    if t == "uint64":
        if _is_bool_like(value) or not isinstance(value, numbers.Integral):
            raise ExtensionTypeMismatchError(f"{ctx}: expected uint64, got {type(value).__name__}")
        ival = int(value)
        if ival < 0 or ival > _UINT64_MAX:
            raise ExtensionTypeMismatchError(f"{ctx}: uint64 out of range: {ival}")
        return struct.pack("<Q", ival)

    if t in ("float32", "float64"):
        if _is_bool_like(value) or not isinstance(value, numbers.Real):
            raise ExtensionTypeMismatchError(f"{ctx}: expected float, got {type(value).__name__}")
        fval = float(value)
        if not math.isfinite(fval):
            raise ExtensionTypeMismatchError(f"{ctx}: value must be finite, got {value!r}")
        fmt = "<f" if t == "float32" else "<d"
        raw = struct.pack(fmt, fval)
        (rt,) = struct.unpack(fmt, raw)
        if not math.isfinite(rt):
            raise ExtensionTypeMismatchError(f"{ctx}: overflow converting {value!r} to {t}")
        return raw

    m = _VEC_TYPE_RE.match(t)
    if m:
        base_t, count_s = m.group(1), m.group(2)
        count = int(count_s)
        if isinstance(value, (str, bytes, bytearray)):
            raise ExtensionTypeMismatchError(f"{ctx}: expected length-{count} float sequence")
        try:
            seq = list(value)
        except TypeError as exc:
            raise ExtensionTypeMismatchError(
                f"{ctx}: expected length-{count} float sequence, got {type(value).__name__}"
            ) from exc
        if len(seq) != count:
            raise ExtensionTypeMismatchError(f"{ctx}: expected length {count}, got {len(seq)}")
        vals: list[float] = []
        for idx, item in enumerate(seq):
            if _is_bool_like(item) or not isinstance(item, numbers.Real):
                raise ExtensionTypeMismatchError(
                    f"{ctx}[{idx}]: expected finite float, got {type(item).__name__}"
                )
            fval = float(item)
            if not math.isfinite(fval):
                raise ExtensionTypeMismatchError(f"{ctx}[{idx}]: must be finite, got {item!r}")
            vals.append(fval)
        fmt = f"<{count}{'f' if base_t == 'float32' else 'd'}"
        raw = struct.pack(fmt, *vals)
        unpacked = struct.unpack(fmt, raw)
        if not all(math.isfinite(v) for v in unpacked):
            raise ExtensionTypeMismatchError(f"{ctx}: overflow converting {vals!r} to {t}")
        return raw

    raise ExtensionTypeMismatchError(f"{ctx}: unsupported type {t!r}")


def decode_extension(spec: FieldSpec, raw: bytes) -> Any:
    """Decode little-endian wire bytes according to ``spec``, strictly verifying length & values."""
    t = spec.type_name
    ctx = f"{spec.table}.{spec.name} ({t})"
    expected = spec.fixed_byte_size
    if expected is not None and len(raw) != expected:
        raise ExtensionTypeMismatchError(
            f"{ctx}: wire payload length {len(raw)} != expected {expected} bytes"
        )

    if t == "string":
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ExtensionTypeMismatchError(f"{ctx}: invalid UTF-8 payload") from exc
        if spec.non_empty and not text.strip():
            raise ExtensionTypeMismatchError(f"{ctx}: string must be non-empty")
        if spec.path_kind == "relative_posix":
            _validate_relative_posix_path(text, ctx)
        return text

    if t == "bytes":
        return bytes(raw)

    if t == "bool":
        b = raw[0]
        if b not in (0, 1):
            raise ExtensionTypeMismatchError(f"{ctx}: invalid bool byte {b}")
        return bool(b)

    if t == "int64":
        return struct.unpack("<q", raw)[0]

    if t == "uint64":
        return struct.unpack("<Q", raw)[0]

    if t in ("float32", "float64"):
        fmt = "<f" if t == "float32" else "<d"
        (val,) = struct.unpack(fmt, raw)
        if not math.isfinite(val):
            raise ExtensionTypeMismatchError(f"{ctx}: decoded non-finite float {val!r}")
        return val

    m = _VEC_TYPE_RE.match(t)
    if m:
        base_t, count_s = m.group(1), m.group(2)
        count = int(count_s)
        fmt = f"<{count}{'f' if base_t == 'float32' else 'd'}"
        vals = struct.unpack(fmt, raw)
        if not all(math.isfinite(v) for v in vals):
            raise ExtensionTypeMismatchError(f"{ctx}: decoded non-finite vector {vals!r}")
        return tuple(vals)

    raise ExtensionTypeMismatchError(f"{ctx}: unsupported type {t!r}")


def normalize_extension_value(spec: FieldSpec, value: Any) -> Any:
    """Validate and canonicalize an in-memory extension value (preserving exact wire semantics)."""
    return decode_extension(spec, validate_and_encode_extension(spec, value))


class FieldRegistry:
    """Immutable built-in extension field registry loaded from ``colmap4d/v2/fields.json``."""

    def __init__(self, tables: dict[str, dict[str, FieldSpec]]) -> None:
        self._tables = tables

    def table_fields(self, table: str) -> dict[str, FieldSpec]:
        if table not in self._tables:
            raise ValueError(f"unknown colmap4d.v2 table {table!r}")
        return dict(self._tables[table])

    def get(self, table: str, name: str) -> FieldSpec | None:
        if table not in self._tables:
            raise ValueError(f"unknown colmap4d.v2 table {table!r}")
        return self._tables[table].get(name)

    def require(self, table: str, name: str) -> FieldSpec:
        spec = self.get(table, name)
        if spec is None:
            raise UnregisteredFieldError(
                f"extension field {name!r} is not registered for table {table!r} "
                "in built-in colmap4d/v2/fields.json"
            )
        return spec

    def validate_extensions_dict(self, table: str, extensions: dict[str, Any]) -> dict[str, Any]:
        """Validate & normalize all keys/values of ``extensions`` against the built-in registry."""
        if not isinstance(extensions, dict):
            raise ExtensionTypeMismatchError(
                f"{table}.extensions must be a dict, got {type(extensions).__name__}"
            )
        out: dict[str, Any] = {}
        for name, val in extensions.items():
            if not isinstance(name, str):
                raise ExtensionFieldError(f"{table}: extension field name must be str")
            spec = self.require(table, name)
            out[name] = normalize_extension_value(spec, val)
        return out


@lru_cache(maxsize=1)
def load_field_registry() -> FieldRegistry:
    """Load the single built-in ``fields.json`` registry bundled in ``colmap4d.v2``."""
    raw_text = resources.files("colmap4d.v2").joinpath("fields.json").read_text(encoding="utf-8")
    raw = json.loads(raw_text)
    if not isinstance(raw, dict):
        raise ValueError("built-in fields.json must be a JSON object")
    if raw.get("registry_format") != REGISTRY_FORMAT:
        raise ValueError(f"unexpected fields.json registry_format {raw.get('registry_format')!r}")
    if raw.get("registry_version") != REGISTRY_VERSION:
        raise ValueError(
            f"unsupported fields.json registry_version {raw.get('registry_version')!r}"
        )
    raw_tables = raw.get("tables")
    if not isinstance(raw_tables, dict):
        raise ValueError("built-in fields.json missing 'tables' object")

    parsed: dict[str, dict[str, FieldSpec]] = {}
    for table in V2_TABLE_NAMES:
        t_raw = raw_tables.get(table, {})
        if not isinstance(t_raw, dict):
            raise ValueError(f"built-in fields.json tables.{table} must be an object")
        t_specs: dict[str, FieldSpec] = {}
        for name, cfg in t_raw.items():
            if not isinstance(cfg, dict) or "type" not in cfg:
                raise ValueError(f"built-in fields.json {table}.{name} missing 'type'")
            type_name = cfg["type"]
            fixed_wire_size(type_name)  # validate supported type
            t_specs[name] = FieldSpec(
                table=table,
                name=name,
                type_name=type_name,
                description=str(cfg.get("description", "")),
                path_kind=cfg.get("path_kind"),
                frame=cfg.get("frame"),
                unit=cfg.get("unit"),
                non_empty=bool(cfg.get("non_empty", False)),
            )
        parsed[table] = t_specs
    return FieldRegistry(parsed)


def active_field_registry() -> FieldRegistry:
    """Return the active context ``FieldRegistry``, defaulting to built-in ``fields.json``."""
    reg = _ACTIVE_REGISTRY.get()
    return load_field_registry() if reg is None else reg


@contextmanager
def use_field_registry(registry: FieldRegistry | None):
    """Temporarily bind ``registry`` as active for record construction/decoding in this context."""
    if registry is None:
        yield active_field_registry()
        return
    token = _ACTIVE_REGISTRY.set(registry)
    try:
        yield registry
    finally:
        _ACTIVE_REGISTRY.reset(token)


@contextmanager
def _trusted_decode_context(registry: FieldRegistry | None = None):
    reg_token = _ACTIVE_REGISTRY.set(registry) if registry is not None else None
    dec_token = _TRUSTED_DECODE.set(True)
    try:
        yield
    finally:
        _TRUSTED_DECODE.reset(dec_token)
        if reg_token is not None:
            _ACTIVE_REGISTRY.reset(reg_token)


def _is_trusted_decode() -> bool:
    return _TRUSTED_DECODE.get()
