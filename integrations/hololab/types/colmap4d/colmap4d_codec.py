"""HoloLab Type Pack codec for canonical colmap4d (v2 format).

As of colmap4d@0.4.0, ``colmap4d`` canonically refers to the ``colmap4d.v2``
format (``manifest.json`` + self-describing 64-byte-header binary tables:
``cameras.bin``, ``images.bin``, ``points3D.bin``, ``tracks.bin``).

Legacy v1 directories (``sparse/0`` + ``points_t.bin``) are NOT accepted as
canonical v2 models; convert them explicitly via ``col4d/colmap4d-v1-to-v2``
(wrapping ``colmap4d.v2.import_v1_dir_to_v2``).
"""

from __future__ import annotations

import json
import shutil
import struct
from dataclasses import dataclass
from pathlib import Path

from hololab.typed_values import Colmap4D, RunContext

_FILE_HEADER = struct.Struct("<8sHHIQQQQQQ")
_TABLE_MAGICS = {
    "cameras.bin": b"C4V2CAM\x00",
    "images.bin": b"C4V2IMG\x00",
    "points3D.bin": b"C4V2P3D\x00",
    "tracks.bin": b"C4V2TRK\x00",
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
        if not manifest_path.is_file():
            if _looks_like_legacy_v1(root):
                raise ValueError(
                    f"Legacy colmap4d v1 directory detected at {root} (missing manifest.json). "
                    "colmap4d@0.4.0 expects canonical colmap4d.v2; convert legacy v1 runs "
                    "explicitly with col4d/colmap4d-v1-to-v2."
                )
            raise ValueError(f"colmap4d directory missing manifest.json: {root}")
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"colmap4d manifest.json must be a JSON object: {manifest_path}")
        if data.get("format") != "colmap4d.v2" or data.get("format_version") != 2:
            raise ValueError(
                f"Expected colmap4d.v2 format_version=2, got format={data.get('format')!r} "
                f"version={data.get('format_version')!r}"
            )
        for filename, expected_magic in _TABLE_MAGICS.items():
            table_path = root / filename
            if not table_path.is_file():
                raise ValueError(f"colmap4d directory missing required table {filename}: {root}")
            with table_path.open("rb") as fh:
                raw = fh.read(_FILE_HEADER.size)
            if len(raw) != _FILE_HEADER.size:
                raise ValueError(f"Truncated colmap4d v2 table header: {table_path}")
            magic, ver, _flags, hdr_size = _FILE_HEADER.unpack(raw)[:4]
            if magic != expected_magic or ver != 2 or hdr_size != _FILE_HEADER.size:
                raise ValueError(
                    f"Invalid colmap4d v2 header in {table_path}: "
                    f"magic={magic!r}, ver={ver}, hdr={hdr_size}"
                )

    def write(self, path: Path, *, spec, io: RunContext) -> None:
        del io
        self.validate(spec=spec)
        if path.exists():
            raise FileExistsError(f"Destination colmap4d path already exists: {path}")
        shutil.copytree(self.root, path, symlinks=False)
