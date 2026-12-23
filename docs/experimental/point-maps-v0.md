# Per-Image Dense Point Maps — Experimental Extension (v0)

> [!WARNING]
> **Status: Experimental v0 — NOT YET FROZEN.**
> This document describes an opt-in experimental sidecar extension implemented in
> `colmap4d.point_map`. It is **not** part of the frozen
> [`spec/colmap4d-v1.0.md`](../../spec/colmap4d-v1.0.md) normative protocol, and its on-disk
> schema or Python API may still change before any future spec promotion.

## Scope & Backward Compatibility

- **Opt-in sidecar only:** Places `point_maps.json` and `point_maps/<IMAGE_ID>.npy` inside an
  existing COLMAP / colmap4d sparse model directory (the directory containing `cameras.*`,
  `images.*`, `points3D.*`).
- **No modification to standard COLMAP files or v1.0 time semantics:** `cameras.*`, `images.*`,
  `points3D.*`, `times.*`, `points_t.*`, and `time_meta.json` are never modified.
- **Plain COLMAP & v1.0 models remain valid:** When `point_maps.json` is absent,
  `read_point_map_index(model_dir)` returns `{"version": 1, "images": {}}` and
  `load_point_map(model_dir, image_id)` returns `None`.
- **Decoupled from sparse points and ray maps:**
  - Point maps do **not** register `POINT3D_ID`s or 2D observation tracks.
  - Point maps are **not** duplicated into `points3D.txt` or `points3D.bin`.
  - Point maps do **not** require a `ray_map` camera model; they work alongside any standard
    COLMAP camera model.

---

## On-Disk Format (v0 Draft)

### 1. Root Index: `point_maps.json`

Located at `<model_dir>/point_maps.json` (UTF-8, strict RFC 8259 JSON — no `NaN`/`Infinity`
literals, no duplicate keys):

```json
{
  "version": 1,
  "images": {
    "1": {
      "width": 640,
      "height": 480,
      "meters_per_unit": 1.0
    },
    "42": {
      "width": 640,
      "height": 480,
      "meters_per_unit": null
    }
  }
}
```

| Field | Required | Type | Semantics |
|-------|----------|------|-----------|
| `version` | yes | `int` | Must be exact integer `1` (not boolean, float, or string). |
| `images` | yes | `object` | Map of canonical uint32 `IMAGE_ID` decimal string (`"0"`..`"4294967295"`, no leading zeros except `"0"`) to per-image metadata object. |
| `images[id].width` | yes | `int` | Positive image/grid width `W > 0`. |
| `images[id].height` | yes | `int` | Positive image/grid height `H > 0`. |
| `images[id].meters_per_unit` | optional / nullable | `float \| null` | Positive finite scale factor converting stored XYZ units to meters; `null` (or omitted) means metric scale is unknown. Writer always emits this key explicitly. |

Readers tolerate unknown top-level and per-image keys for forward compatibility, while strictly
validating all known fields. `point_maps.json` is authoritative: unindexed `.npy` files in
`point_maps/` are ignored (`load_point_map` returns `None`).

### 2. Per-Image Array: `point_maps/<IMAGE_ID>.npy`

The XYZ payload path is derived strictly by convention from the canonical `IMAGE_ID` key:

```
<model_dir>/point_maps/<IMAGE_ID>.npy
```

Wire-level array requirements:

- **Container:** Standard NumPy `.npy` file (v1.0 / v2.0 / v3.0 header), **`allow_pickle=False`**
  (object/pickle dtypes are rejected before loading).
- **Layout:** C-order (`fortran_order: False`), **little-endian float32** (`descr: '<f4'`),
  shape `(H, W, 3)` where `(H, W)` MUST exactly match `(height, width)` in `point_maps.json`.
- **Memory-mappable:** Uncompressed C-contiguous `<f4` payload supports direct read-only `mmap`
  (`mmap_mode='r'`).
- **Exact byte size:** File size MUST equal `header_bytes + H * W * 3 * 4` (truncated files and
  trailing bytes are rejected).

---

## Geometric, Grid & Validity Conventions

- **Coordinate frame (camera-local):** Right-handed COLMAP camera coordinates:
  `+X` right, `+Y` down, `+Z` forward.
- **Pixel grid:** Array index `[row, col]` addresses pixel `(y=row, x=col)`, with the top-left
  pixel center at `(0, 0)`.
- **Exact model image version correspondence (v0 restriction):**
  - Point maps share the lifecycle of the COLMAP model directory (same as v1.0 sidecars; see
    `OPEN-4` in `docs/open-questions.md`). Each `IMAGE_ID` binds to the **exact** image version
    registered in that model.
  - **v0 supports only identical spatial dimensions `(height, width)` and the identity pixel
    grid.** Readers and writers MUST NOT guess implicit crops, padding, aspect-ratio changes,
    or downsampled/resized grids. Any multi-resolution or affine-grid metadata is out of scope
    for v0.
- **Invalid samples:**
  - Missing/invalid pixels MUST be encoded as **all-NaN** `[NaN, NaN, NaN]`.
  - `+/-Inf` anywhere and partial-NaN pixels (e.g. `[NaN, 1.0, 2.0]` or `[0.0, NaN, NaN]`) are
    corrupt and rejected on both write and read.
  - Writers and readers MUST NOT silently apply confidence thresholds, depth cutoffs, or hole
    interpolation. Exact IEEE-754 float32 bit patterns (including `-0.0`, subnormals, and NaN
    payloads) are preserved verbatim.

---

## Python Reference API (`colmap4d.point_map`)

Core `colmap4d` remains zero-dependency. NumPy is an **optional, lazy dependency** used only by
`load_point_map` and `write_point_map` (install via `pip install 'colmap4d[arrays]'` or
`pip install numpy`). `read_point_map_index` uses only the Python standard library.

```python
from colmap4d.point_map import (
    read_point_map_index,
    load_point_map,
    write_point_map,
)

# 1. Read index (stdlib only; returns {"version": 1, "images": {}} on old models)
index = read_point_map_index("sparse/0")

# 2. Write one image's (H, W, 3) <f4 camera-local point map (atomic staged write)
write_point_map("sparse/0", image_id=1, xyz=xyz_f32, meters_per_unit=1.0)

# 3. Lazy per-image read (default read-only mmap; returns None if unindexed)
pm = load_point_map("sparse/0", image_id=1, mmap_mode="r")
```

### API Notes & Safety Guarantees

- **`read_point_map_index(model_dir) -> dict`**: Reads and validates `point_maps.json` without
  opening any `.npy` files and without importing NumPy.
- **`load_point_map(model_dir, image_id, *, mmap_mode='r') -> np.ndarray | None`**:
  - Validates `image_id` (uint32 `int` or canonical decimal `str`) and `mmap_mode` (`'r'`, `'c'`,
    or `None`; mutating modes `'r+'`/`'w+'` are rejected).
  - Opens **only** `point_maps/<IMAGE_ID>.npy` (never touches other images' files).
  - Rejects symlinks on `point_maps.json`, `point_maps/`, and `point_maps/<IMAGE_ID>.npy`.
  - Inspects the `.npy` header and exact byte size before `np.load(..., allow_pickle=False)`,
    then validates values in bounded row chunks to reject `+/-Inf` and partial-NaN.
- **`write_point_map(model_dir, image_id, xyz, *, meters_per_unit=None) -> None`**:
  - Validates all arguments, array dtype (`<f4`), shape `(H, W, 3)`, pixel values, and existing
    `point_maps.json` **before** modifying the filesystem.
  - Preserves exact float32 bits (normalizing non-contiguous `<f4` views to C-order without
    casting) and stages both `point_maps/<IMAGE_ID>.npy` and `point_maps.json` via temporary
    files + `fsync` + `os.replace` so write interruptions do not corrupt existing files or leave
    `point_maps.json` pointing to a missing/partial `.npy`.
