# colmap4d format specification — v2.0 (Draft)

> Status: **v2.0-draft — experimental / not yet frozen.**
>
> This specification defines **`colmap4d.v2`**, an independent native 4D sparse model format
> (`manifest.json` + native self-describing `cameras.bin`, `images.bin`, `points3D.bin`,
> `tracks.bin`, plus optional `PointMap` and `RayGrid` sidecars).
>
> **Frozen [colmap4d v1.0](colmap4d-v1.0.md) and `conformance/golden/**` are completely
> untouched.** A v2 directory is explicitly identified by `manifest.json` (`format =
> "colmap4d.v2"`) and v2 binary magics so v1/COLMAP directories are never misread or overwritten.

The key words MUST, MUST NOT, REQUIRED, SHOULD, SHOULD NOT, RECOMMENDED, MAY, and OPTIONAL
in this document are to be interpreted as described in [RFC 2119](https://www.rfc-editor.org/rfc/rfc2119).

---

## 1. Directory Layout & Coexistence Guards

A `colmap4d.v2` model directory contains:

| File | Required | Role |
|------|----------|------|
| `manifest.json` | YES | Authoritative v2 marker, time/length units, clock domain, table map |
| `cameras.bin` | YES | Native v2 camera table (magic `C4V2CAM\x00`) |
| `images.bin` | YES | Native v2 image & Point2D table (magic `C4V2IMG\x00`) |
| `points3D.bin` | YES | Native v2 spacetime 3D point table (magic `C4V2P3D\x00`) |
| `tracks.bin` | YES | Native v2 trajectory table (magic `C4V2TRK\x00`) |
| `ray_grids.json` + `ray_grids/*.c4ray` | OPTIONAL | Reused explicit per-camera / per-image ray grids (`colmap4d.ray_depth`) |
| `point_maps.json` + `point_maps/*.c4pm` | OPTIONAL | Reused unified per-image point maps (`colmap4d.point_map`, strippable) |

**Anti-misread & anti-overwrite rules (normative):**
- Readers MUST require `manifest.json` with `"format": "colmap4d.v2"` and `"format_version": 2`,
  and MUST verify every table's 8-byte v2 magic before decoding. Legacy COLMAP / v1 directories
  MUST be rejected with `FormatMismatchError` (use `import_from_v1` / `import_from_colmap`).
- Writers MUST refuse to overwrite any existing symlink target, non-empty non-v2 directory,
  or directory containing legacy COLMAP or v1 sidecar files (`cameras.*`, `images.*`,
  `points3D.*`, `times.*`, `points_t.*`, `time_meta.json`, `rigs.*`, `frames.*`, `groups.*`,
  `ray_grids.json`, legacy `point_maps.json` / `depth_maps.json`) without a `colmap4d.v2`
  `manifest.json` (`LegacyDirectoryOverwriteError` / `FileExistsError`).
- **Directory commit & durability semantics (honest POSIX behavior):**
  Writers stage all 4 binary tables, `manifest.json`, and any directory-level sidecars inside
  a sibling temporary staging directory on the same filesystem with per-file `fsync` before
  commit:
  - *Fresh target directory*: committed via a single `os.rename(stage, target)` (atomic on
    POSIX; any failure before rename cleans up the stage and leaves no partial/poisoned target).
  - *Overwriting an existing v2 directory (`overwrite=True`)*: POSIX `rename()` cannot
    atomically replace a non-empty directory in a single syscall; the SDK moves `target` to a
    sibling backup directory, renames `stage` to `target` (rolling back `backup -> target` on
    rename failure), and deletes the backup after commit. Sudden power loss between the two
    renames can leave the prior state recoverable in the sibling `.v2backup.*` directory.
- Optional `PointMap` sidecars supply dense geometry and cross-segment alignment only and MAY
  be stripped cleanly (`strip_point_maps`), leaving `Point3D` + `Track` self-contained.
- Directory-level structural operations (`crop_v2_dir`, `renumber_v2_dir`, `merge_v2_dirs`)
  synchronize `.c4pm` / `.c4ray` binary headers, manifests, and on-disk `dynamic_mask_path`
  files with remapped IDs inside the same staged commit.

---

## 2. `manifest.json`

Strict RFC 8259 UTF-8 JSON (no `NaN`/`Infinity`, no duplicate keys):

```json
{
  "format": "colmap4d.v2",
  "format_version": 2,
  "time_unit": "ns",
  "clock_domain": "utc_ntp",
  "time_convention": "mid_exposure",
  "length_unit": "meter",
  "meters_per_unit": 1.0,
  "tables": {
    "cameras": "cameras.bin",
    "images": "images.bin",
    "points3D": "points3D.bin",
    "tracks": "tracks.bin"
  }
}
```

- `time_unit` MUST be `"ns"`.
- `clock_domain` and `time_convention` follow colmap4d v1.0 Part I.B/I.C semantics: `null`
  denotes undeclared relative time within the single model. Merging two or more timed models
  requires identical declared `clock_domain`, `time_convention`, `length_unit`, and
  `meters_per_unit` (undeclared `clock_domain = null` timed models MUST NOT be merged across
  models).
- `tables` MUST define all four keys (`cameras`, `images`, `points3D`, `tracks`) with distinct
  safe relative POSIX paths not colliding with `manifest.json`.
- `t0_ns` is **derived, never stored**: `min` over all non-`None` timestamps in `images` and
  `points3D` (`None` when no record carries a timestamp; NEVER defaults to `0`).

---

## 3. Self-Describing Random-Access Binary Table Container

All four native tables (`cameras.bin`, `images.bin`, `points3D.bin`, `tracks.bin`) share one
little-endian binary container:

### 3.1 Fixed File Header (64 bytes, `struct.Struct("<8sHHIQQQQQQ")`)

| Offset | Size | Type | Field |
|--------|------|------|-------|
| 0 | 8 | `8s` | `magic`: `C4V2CAM\x00` / `C4V2IMG\x00` / `C4V2P3D\x00` / `C4V2TRK\x00` |
| 8 | 2 | `<u2` | `format_version` = `2` |
| 10 | 2 | `<u2` | `flags` = `0` (non-zero reserved bits rejected) |
| 12 | 4 | `<u4` | `header_size` = `64` |
| 16 | 8 | `<u8` | `record_count` |
| 24 | 8 | `<u8` | `schema_offset` = `64` |
| 32 | 8 | `<u8` | `schema_size` (`1 .. 16 MiB`) |
| 40 | 8 | `<u8` | `index_offset` = `align8(schema_offset + schema_size)` |
| 48 | 8 | `<u8` | `payload_offset` = `index_offset + record_count * 24` |
| 56 | 8 | `<u8` | `file_size` (MUST equal actual byte size on disk) |

### 3.2 Table Schema JSON (`[schema_offset .. schema_offset + schema_size]`)

UTF-8 JSON padded with `0x00` bytes to `index_offset`, declaring `format`, `format_version`,
`table`, `id_type`, `index_entry_bytes` (`24`), and `extensions`:
`[{"field_id": <u16>, "name": "<str>", "type": "<type_name>"}, ...]`.

### 3.3 Random-Access Index (`[index_offset .. payload_offset]`)

`record_count` fixed 24-byte entries (`<QQQ`: `record_id`, `byte_offset`, `byte_length`),
sorted strictly ascending by `record_id`.
- Preserves arbitrary non-contiguous IDs (`uint32` for `cameras`/`images`, `uint64` for
  `points3D`/`tracks`).
- Enables true `O(log N)` disk random access by ID via binary search + single `seek`.
- Readers MUST reject out-of-bounds, overlapping, non-ascending, or unindexed trailing bytes.

### 3.4 Record Payload & Embedded Extension Block

Each record at `[byte_offset .. byte_offset + byte_length]` encodes its core fields followed
by an embedded extension block:

```
ext_count : u16
repeat ext_count times:
  field_id  : u16   (unique within record, must exist in table schema)
  value_len : u32   (bounds-checked against record end)
  value     : byte[value_len]
```

---

## 4. Built-In Single Extension Registry (`colmap4d/v2/fields.json`)

The SDK ships one authoritative built-in registry `colmap4d/v2/fields.json` (packaged inside
the wheel). Extension semantics (normative):

1. **Registered + present** → decoded with strict wire type/size validation into `record.extensions`.
2. **Registered + absent** → omitted from `record.extensions` (**never** filled with a default).
3. **Registered + mismatched type** (in table schema or record payload) → **ERROR**
   (`ExtensionTypeMismatchError`).
4. **Unregistered field** → skipped safely on read (bounds still validated) and **dropped on
   rewrite**. Writing an unregistered field raises `UnregisteredFieldError`.

Initial built-in registered fields:
- `images.source_observation_id` (`string`): stable cross-segment observation identity.
- `images.dynamic_mask_path` (`string`, safe relative POSIX path): path to continuous
  dynamic-object probability map for that image.
- `points3D.velocity` (`float32[3]`, `colmap_world`, `m/s`): instantaneous world velocity.

---

## 5. Core Entity Semantics & Bidirectional Invariants

### 5.1 `Camera` (`cameras.bin`, `uint32 camera_id`)
- `intrinsics_kind = "parametric"`: standard COLMAP model (`PINHOLE`, `OPENCV`, etc.) with
  exact finite `float64` parameter vector (`ray_grid_id = None`).
- `intrinsics_kind = "ray_grid"`: non-parametric camera (`model = "RAY_GRID"`, `params = ()`)
  with REQUIRED explicit `ray_grid_id` referencing `ray_grids.json`.

### 5.2 `Image` (`images.bin`, `uint32 image_id`)
- Supports unreconstructed/unregistered images (`registered = False`) with optional pose
  (`qvec`, `tvec` both present or both `None`; `registered = True` requires finite unit `qvec`
  and finite `tvec`).
- Exposure center timestamp `time_ns`: optional signed `int64` ns (explicit `has_time` flag;
  missing is `None`, NEVER `0`).
- Sub-pixel `points2D`: list of `(x: f64, y: f64, point3d_id: u64 | None)` in COLMAP
  half-pixel convention.
- Optional `point_map_id: uint32 | None` and per-image `ray_grid_id: str | None` references
  reusing existing `colmap4d.point_map` and `colmap4d.ray_depth` independent time/pixel domains.

### 5.3 `Point3D` (`points3D.bin`, `uint64 point3d_id`)
- Independent spacetime 3D point: `xyz: f64[3]` (world), `rgb: u8[3]`, `error: f64 >= 0`,
  optional independent `time_ns: int64 | None` (originally inherited from target image when
  created via `create_point3d_from_image`), nullable `track_id: uint64 | None`.
- `observations: (image_id: u32, point2d_idx: u32)[]`: **MAY be empty** (e.g., occluded or
  lifted points).
- **Binary visibility only:** accepted visibility is represented solely by valid bidirectional
  `Point2D <-> Point3D` links; no per-point continuous confidence is stored.

### 5.4 `Track` (`tracks.bin`, `uint64 track_id`)
- Materializes `point3d_ids: uint64[]` on disk.
- **No query source** (`query_image_id`) and **no per-point continuous confidence** are stored.
- Default occlusion retains track identity with absent samples (temporal gaps allowed).
- **Non-decreasing member time order:** timed members MUST satisfy `t_i <= t_{i+1}` (equal
  timestamps `t_i == t_{i+1}` and temporal gaps are allowed); untimed (`time_ns is None`)
  members MUST appear only after timed members.

### 5.5 Strict Materialized Bidirectional Reciprocity (SDK-Maintained & Validated)
Both inverse relations are persisted on disk and MUST be strictly reciprocal:
1. **`Point2D <-> Point3D`**:
   `images[i].points2D[k].point3d_id == p` ⟺ `(i, k) ∈ points3D[p].observations` (no duplicates).
2. **`Point3D <-> Track`**:
   `points3D[p].track_id == t` ⟺ `p ∈ tracks[t].point3d_ids` (unique across all tracks).

All SDK mutations (`add_*`, `remove_*`, `link_*`, `assign_*`, `set_point3d_time`,
`crop_v2_model`, `renumber_v2_model`, `merge_v2_models`) maintain both invariants and preserve
non-contiguous IDs by default.
