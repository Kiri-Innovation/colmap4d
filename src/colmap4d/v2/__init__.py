"""``colmap4d.v2`` — native 4D sparse model SDK (cameras, images, points3D, tracks).

Independent from frozen ``colmap4d`` v1.0 (which remains intact at top-level ``colmap4d``).
Core v2 I/O, random-access binary tables, built-in ``fields.json`` extension registry,
bidirectional reciprocity maintenance, structural crop/renumber/merge, validation, and
v1/COLMAP import require the Python standard library only.
"""

from __future__ import annotations

from colmap4d.v2.binary import (
    MANIFEST_JSON,
    TABLE_MAGICS,
    FileExtensionColumn,
    TableFileHeader,
    TableRandomAccessReader,
    is_v2_model_dir,
    read_manifest,
    read_table_file,
    read_table_header,
    write_manifest,
    write_table_file,
)
from colmap4d.v2.convert import (
    import_from_colmap,
    import_from_v1,
    strip_point_maps,
)
from colmap4d.v2.model import (
    ModelV2,
    open_v2_table,
    read_v2_model,
    read_v2_track_points,
    write_v2_model,
)
from colmap4d.v2.ops import (
    IdRemap,
    crop_v2_model,
    merge_v2_models,
    renumber_v2_model,
)
from colmap4d.v2.registry import (
    REGISTRY_FORMAT,
    REGISTRY_VERSION,
    V2_TABLE_NAMES,
    ExtensionFieldError,
    ExtensionTypeMismatchError,
    FieldRegistry,
    FieldSpec,
    UnregisteredFieldError,
    load_field_registry,
)
from colmap4d.v2.schema import (
    CAMERA_INTRINSICS_KINDS,
    DEFAULT_LENGTH_UNIT,
    FORMAT_NAME,
    FORMAT_VERSION,
    INVALID_POINT3D_ID,
    TIME_UNIT,
    CameraV2,
    FormatMismatchError,
    ImageV2,
    LegacyDirectoryOverwriteError,
    ManifestV2,
    ObservationRef,
    Point2DV2,
    Point3DV2,
    TrackV2,
)
from colmap4d.v2.validate import (
    validate_v2_dir,
    validate_v2_model,
)

__all__ = [
    "CAMERA_INTRINSICS_KINDS",
    "DEFAULT_LENGTH_UNIT",
    "FORMAT_NAME",
    "FORMAT_VERSION",
    "INVALID_POINT3D_ID",
    "MANIFEST_JSON",
    "REGISTRY_FORMAT",
    "REGISTRY_VERSION",
    "TABLE_MAGICS",
    "TIME_UNIT",
    "V2_TABLE_NAMES",
    "CameraV2",
    "ExtensionFieldError",
    "ExtensionTypeMismatchError",
    "FieldRegistry",
    "FieldSpec",
    "FileExtensionColumn",
    "FormatMismatchError",
    "IdRemap",
    "ImageV2",
    "LegacyDirectoryOverwriteError",
    "ManifestV2",
    "ModelV2",
    "ObservationRef",
    "Point2DV2",
    "Point3DV2",
    "TableFileHeader",
    "TableRandomAccessReader",
    "TrackV2",
    "UnregisteredFieldError",
    "crop_v2_model",
    "import_from_colmap",
    "import_from_v1",
    "is_v2_model_dir",
    "load_field_registry",
    "merge_v2_models",
    "open_v2_table",
    "read_manifest",
    "read_table_file",
    "read_table_header",
    "read_v2_model",
    "read_v2_track_points",
    "renumber_v2_model",
    "strip_point_maps",
    "validate_v2_dir",
    "validate_v2_model",
    "write_manifest",
    "write_table_file",
    "write_v2_model",
]
