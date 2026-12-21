# colmap4d Extension Specification — `ray_grid` + `depth_map` (v1)

> Status: **Additive optional extension** to frozen [colmap4d v1.0](../colmap4d-v1.0.md).
>
> This document defines **optional sidecar files** for per-camera or per-image dense ray grids
> (`ray_grid`) and per-image depth maps (`depth_map`). It makes **no changes** to frozen
> colmap4d v1.0 Part I rules, standard COLMAP files, or `conformance/golden/**`. A v1.0
> reader that ignores these sidecars continues to read the host model unchanged.

The key words MUST, MUST NOT, REQUIRED, SHOULD, SHOULD NOT, RECOMMENDED, MAY, and OPTIONAL
in this document are to be interpreted as described in [RFC 2119](https://www.rfc-editor.org/rfc/rfc2119).

---

## 1. Design goals & non-goals

1. **No new XYZ `point_map` emission.** Dense per-image 3D geometry is represented as an explicit
   **`ray_grid`** (geometry of viewing rays) plus a per-image **`depth_map`** (scalar depth
   values), rather than duplicating XYZ point maps on disk or forcing full-frame XYZ
   materialization during per-image reads or sparse 2D→3D lifting.
2. **Per-image random access.** Each ray grid is stored in its own binary `.c4ray` file and each
   depth map in its own binary `.c4dep` file, indexed by lightweight JSON manifests
   (`ray_grids.json`, `depth_maps.json`). Reading one `IMAGE_ID` opens only its `.c4dep` file
   and its explicitly referenced `.c4ray` file.
3. **Explicit ray encodings (no needless normalization, no formula mixing).**
   - **`z_normalized`** (2 channels `(rx, ry)`, implicit `rz = 1`): preferred for forward-hemisphere
     models such as π⁴ that natively regress per-pixel `(rx, ry, 1)` + camera `+Z` depth.
     At float32, 2 ray channels (8 B/px) + 1 depth channel (4 B/px) = **12 B/px** dense float
     payload (matching raw float32 XYZ, before optional mask/confidence/header metadata; this
     representation does **not** promise storage compression).
   - **`unit_xyz`** (3 channels `(dx, dy, dz)` with `‖d‖₂ = 1`): general 3D unit ray encoding
     supporting wide-FOV ≥ 180°, fisheye, panoramic, and non-forward rays. At float32,
     3 ray channels (12 B/px) + 1 depth channel (4 B/px) = **16 B/px** dense float payload
     (before optional mask/confidence/header metadata).
4. **Explicit identity & pixel-domain binding.** Every `depth_map` MUST explicitly reference its
   `ray_grid_id` and declare its `pixel_domain`. Readers MUST NOT silently fall back to classic
   COLMAP camera intrinsics (`cameras.bin`/`cameras.txt`) and MUST NOT infer matching pixel
   domains solely from array `(height, width)`.
5. **Zero-dependency core preserved.** Parsing manifests, reading binary headers, checking
   path/identity/domain validity, and loading the rest of `colmap4d` require Python's standard
   library only. Array decoding, encoding, and vectorized geometry require the optional
   `colmap4d[arrays]` (`numpy>=1.23`) dependency.

---

## 2. Coordinate frame, units, and pixel conventions

### 2.1 Camera-local coordinate frame & units

All ray vectors, ray origins, depth values, and lifted local 3D points live in the **COLMAP
camera-local coordinate frame** (`coordinate_frame = "colmap_camera_local"`):

- **`+X`**: right (increasing pixel column `u`)
- **`+Y`**: down (increasing pixel row `v`)
- **`+Z`**: forward (into the scene, optical viewing direction)

World-to-camera pose follows standard COLMAP convention (`qvec = [qw, qx, qy, qz]`,
`tvec = [tx, ty, tz]`):

```
p_cam   = R(qvec) @ p_world + tvec
p_world = R(qvec)^T @ (p_cam - tvec)
```

Length units for `origins`, `ray_distance`, `z_depth`, and lifted XYZ MUST match the host
COLMAP model's scene units (declared in manifests via `length_unit`, e.g. `"meter"` for metric
models such as π⁴, or `"colmap_scene"` for arbitrary-scale SfM reconstructions). Ray direction
components are dimensionless. Under a uniform scene scale `s > 0`, `origins`, `ray_distance`,
`z_depth`, and lifted XYZ scale by `s`, while ray directions remain invariant.

### 2.2 Pixel center conventions & OpenCV ↔ COLMAP half-pixel conversion

Array memory layout is C-contiguous row-major `(H, W)` with integer indices:
- column `u ∈ {0, 1, ..., W - 1}` (`+X`)
- row `v ∈ {0, 1, ..., H - 1}` (`+Y`)

Two pixel-coordinate conventions are defined:

| `pixel_convention` | Center of pixel `(u, v)` | Image extent | Notes |
|--------------------|--------------------------|--------------|-------|
| `"integer_center"` | `(u, v)` | `[-0.5, W - 0.5] × [-0.5, H - 0.5]` | OpenCV / array-index / π⁴ convention |
| `"colmap_half_pixel"` | `(u + 0.5, v + 0.5)` | `[0.0, W] × [0.0, H]` | Native COLMAP 2D observation & `cameras.*` convention |

Exact conversion between OpenCV integer-center coordinates `(x_int, y_int)` and COLMAP
half-pixel coordinates `(x_colmap, y_colmap)`:

```
x_colmap = x_int + 0.5,    y_colmap = y_int + 0.5
x_int    = x_colmap - 0.5, y_int    = y_colmap - 0.5
```

### 2.3 Explicit `pixel_domain` & affine mapping to source COLMAP image

Every `ray_grid` and every `depth_map` MUST carry a `pixel_domain` object:

```json
{
  "width": 518,
  "height": 392,
  "source_width": 1920,
  "source_height": 1080,
  "pixel_convention": "integer_center",
  "mapping_to_source": {
    "scale_x": 3.7065637065637066,
    "scale_y": 2.7551020408163267,
    "offset_x": 0.0,
    "offset_y": 0.0
  },
  "domain_id": null
}
```

- `width`, `height`: stored grid dimensions (`> 0`), which MUST match the binary header.
- `source_width`, `source_height`: host COLMAP camera dimensions (`> 0`). When the host COLMAP
  base model is provided, these MUST match `cameras[camera_id].width` and
  `cameras[camera_id].height`.
- `pixel_convention`: MUST be `"integer_center"` or `"colmap_half_pixel"`.
- `mapping_to_source`: affine transform from grid pixel index `(u, v)` to continuous source
  COLMAP half-pixel coordinates `(x_src_colmap, y_src_colmap)`:

  ```
  x_src_colmap = scale_x * (u + 0.5) + offset_x
  y_src_colmap = scale_y * (v + 0.5) + offset_y
  ```

  with finite `scale_x > 0`, `scale_y > 0`, and finite `offset_x`, `offset_y`.
  - Identity 1:1 grid: `scale_x = 1, scale_y = 1, offset_x = 0, offset_y = 0`.
  - Area / `align_corners=False` resize `(source_w, source_h) → (w, h)`:
    `scale_x = source_w / w`, `scale_y = source_h / h`, `offset_x = 0`, `offset_y = 0`.
  - Crop `(crop_x, crop_y, crop_w, crop_h)` + resize to `(w, h)`:
    `scale_x = crop_w / w`, `scale_y = crop_h / h`, `offset_x = crop_x`, `offset_y = crop_y`.
  - Center-aligned (`align_corners=True`) resize (`w > 1, h > 1`):
    `scale_x = (source_w - 1) / (w - 1)`, `offset_x = 0.5 * (1 - scale_x)` (analogous for `y`).
- `domain_id` (OPTIONAL string or `null`): semantic tag distinguishing pixel domains that happen
  to share identical dimensions and affine parameters (e.g., `"raw"` vs `"undistorted"`).

**Strict domain matching rule.** Two `pixel_domain` objects match iff `width`, `height`,
`source_width`, `source_height`, `pixel_convention`, and `domain_id` are equal and
`mapping_to_source` fields agree within `1e-9`. Readers MUST reject a `depth_map` whose
`pixel_domain` does not match its referenced `ray_grid`'s `pixel_domain`, even when both have
identical `(height, width)`.

---

## 3. Ray encodings, origins, depth kinds, and lifting equations

### 3.1 Ray origins (`origin_mode`)

- **`"zero"`** (central camera, default): every ray starts at `o(v, u) = (0, 0, 0)` in camera
  local coordinates. No `origins` array is stored on disk.
- **`"per_pixel"`** (non-central / generalized camera): an explicit `(H, W, 3)` `origins` array
  stores `o(v, u) = (ox, oy, oz)` in camera local units. All valid pixels MUST have finite
  origins.

### 3.2 Ray encodings (`ray_encoding`)

1. **`"z_normalized"`** — stored shape `(H, W, 2)` of `(rx, ry)` with implicit `rz = 1`:
   - Homogeneous ray direction is `r = (rx, ry, 1)`.
   - Equivalent unit direction (computed on demand when needed) is
     `d = r / sqrt(rx² + ry² + 1)`.
   - Valid pixels MUST have finite `rx, ry`.
2. **`"unit_xyz"`** — stored shape `(H, W, 3)` of `(dx, dy, dz)`:
   - Valid pixels MUST have finite `(dx, dy, dz)` with unit Euclidean norm `‖d‖₂ = 1`
     (validation tolerance: `|‖d‖₂ - 1| ≤ 1e-4` for float32, `≤ 1e-7` for float64).

### 3.3 Depth kinds (`depth_kind`) — MUST NOT be mixed

1. **`"z_depth"`** — camera-local `+Z` coordinate `z = p_z`.
2. **`"ray_distance"`** — strictly positive Euclidean distance `t > 0` along the **unit** ray
   direction `d = r / ‖r‖₂` from the ray origin `o`.

### 3.4 Exact lifting equations (all 4 combinations)

Let `valid_ray` and `valid_depth` be the pixel validity flags (true everywhere when a
`valid_mask` is absent). A lifted pixel is valid ONLY if both `valid_ray` and `valid_depth` are
true, all participating values are finite, and the combination's geometric validity condition holds:

| `ray_encoding` | `depth_kind` | Formula for `p = (X, Y, Z)` | Geometric validity condition |
|----------------|--------------|-----------------------------|------------------------------|
| `"z_normalized"` | `"z_depth"` | `Δz = z - o_z`; `p = (o_x + Δz·rx, o_y + Δz·ry, z)` | `Δz > 0` (forward along `+Z` from origin) |
| `"z_normalized"` | `"ray_distance"` | `d = (rx, ry, 1) / √(rx² + ry² + 1)`; `p = o + t·d` | `t > 0` |
| `"unit_xyz"` | `"ray_distance"` | `p = o + t·d` | `t > 0` |
| `"unit_xyz"` | `"z_depth"` | `t = (z - o_z) / d_z`; `p = o + t·d` | `|d_z| > ε_z` (default `1e-6`), finite `t`, and `t > 0` |

**Parallel / negative-`t` rule for `unit_xyz` + `z_depth`.** Whenever `|d_z| ≤ ε_z` (ray
parallel or nearly parallel to the `Z = const` plane) or `(z - o_z) / d_z ≤ 0` (intersection lies
at or behind the ray origin), the pixel MUST be marked **invalid** (never clamped, never
silently flipped, never divided by zero).

**Non-mixing rule.** Implementations MUST NEVER substitute `z_depth` for `ray_distance` or apply
`t · (rx, ry, 1)` to a `ray_distance` depth map.

---

## 4. Motion / sub-pixel lifting semantics (integer-grid XYZ first, then bilinear)

When querying continuous 2D coordinates `(x, y)` (such as motion tracks or feature coordinates):

1. Convert `(x, y)` from the declared `coord_space` (`"integer_center"`, `"colmap_half_pixel"`,
   `"source_colmap"`, or `"source_integer_center"`) into grid integer-center coordinates `(gx, gy)`.
   - Coordinates outside `[0, W - 1] × [0, H - 1]` are **invalid**.
2. Identify the surrounding integer grid corners `(u0, v0), (u1, v0), (u0, v1), (u1, v1)` where
   `u0 = floor(gx)`, `v0 = floor(gy)`, `a = gx - u0`, `b = gy - v0`, with `u1 = u0` when `a == 0`
   (exact integer column or right boundary `gx == W - 1`) and `v1 = v0` when `b == 0` (exact
   integer row or bottom boundary `gy == H - 1`).
3. **Reconstruct camera-local XYZ at the 4 (or active) integer corners FIRST** using Section 3.4
   (on the fly, without materializing a full `(H, W, 3)` map).
4. **Bilinearly interpolate the reconstructed integer-grid XYZ vectors**:
   ```
   p(gx, gy) = (1-a)(1-b)·p00 + a(1-b)·p01 + (1-a)b·p10 + a·b·p11
   ```
5. A query is valid iff it is in bounds and **every active corner with strictly positive weight**
   is valid.

Rationale: interpolating `rays` and `depth` separately and multiplying afterward disagrees with
original XYZ bilinear interpolation whenever rays or depths vary across the 2×2 cell (especially
off-axis, at wide FOV, across depth discontinuities, or with non-central origins). Reconstructing
integer-grid XYZ first preserves original lift numerical semantics to floating-point precision.

---

## 5. Identity binding & validation rules

### 5.1 Ray grid scoping (`binding`)

Each entry in `ray_grids.json` MUST declare a `binding`:

- **Camera-shared**: `{"scope": "camera", "camera_id": <uint32>}` — may be referenced by any
  `depth_map` whose `camera_id` equals `binding.camera_id`.
- **Image-exclusive**: `{"scope": "image", "camera_id": <uint32>, "image_id": <uint32>}` — may
  ONLY be referenced by the `depth_map` with that exact `image_id` AND `camera_id`. Multiple
  frames sharing one COLMAP `CAMERA_ID` MAY each have their own distinct `"image"`-scoped ray
  grid (e.g., π⁴ per-frame regressed/derived rays).

### 5.2 Mandatory cross-checks

1. Every `depth_map` is keyed by COLMAP `IMAGE_ID` and MUST explicitly specify `image_id`,
   `camera_id`, `ray_grid_id`, `depth_kind`, `pixel_domain`, `dtype`, `has_valid_mask`,
   `has_confidence`, and `path`.
2. `ray_grid_id` MUST exist in `ray_grids.json`. Missing or unknown `ray_grid_id` is an **ERROR**
   (readers MUST NOT fall back to `cameras.bin`/`cameras.txt` intrinsics).
3. `depth_map.camera_id` MUST equal `ray_grid.binding.camera_id`. If
   `ray_grid.binding.scope == "image"`, `depth_map.image_id` MUST equal
   `ray_grid.binding.image_id`.
4. `depth_map.pixel_domain` MUST match `ray_grid.pixel_domain` (Section 2.3).
5. When a host COLMAP `BaseModel` is supplied:
   - `depth_map.image_id` MUST exist in `base_model.images` (dangling `IMAGE_ID` is flagged),
   - `depth_map.camera_id` MUST equal `base_model.images[image_id].camera_id`,
   - `depth_map.camera_id` MUST exist in `base_model.cameras`,
   - `pixel_domain.source_width == cameras[camera_id].width` and
     `pixel_domain.source_height == cameras[camera_id].height`.
6. Manifest metadata MUST match the binary header fields of the referenced `.c4ray` / `.c4dep`
   file (`version`, `ray_grid_id`, `camera_id`, `image_id`, `scope`, `width`, `height`, `dtype`,
   `ray_encoding` / `depth_kind`, `origin_mode`, `has_valid_mask`, `has_confidence`).

---

## 6. On-disk storage layout

### 6.1 Sidecar files & path security

Files sit alongside the host COLMAP sparse model:
- `ray_grids.json` (manifest) + binary files (conventionally under `ray_grids/*.c4ray`)
- `depth_maps.json` (manifest) + binary files (conventionally under `depth_maps/*.c4dep`)

**Path safety (normative):**
- Every `path` in a manifest MUST be a relative POSIX path (no leading `/`, no `\`, no Windows
  drive letter, no NUL byte, no `.` or `..` traversal segments).
- After resolving symlinks, the target file MUST reside strictly inside `model_dir.resolve()`.
  Symlinks escaping `model_dir` MUST be rejected.
- `ray_grid_id` MUST match `^[A-Za-z0-9._:-]{1,128}$`.
- All integer IDs MUST be strict JSON integers (booleans MUST be rejected) in `[0, 2^32 - 1]`.

### 6.2 `.c4ray` binary layout (little-endian)

All multi-byte integers and IEEE-754 floats are **little-endian (`<`)**.

Fixed header (**32 bytes**, `struct.Struct("<8sHHBBHIIII")`):

| Offset | Size | Type | Field |
|--------|------|------|-------|
| 0 | 8 | `8s` | `magic` = `b"C4DRAY\x00\x00"` |
| 8 | 2 | `<u2` | `version` = `1` |
| 10 | 2 | `<u2` | `flags`: bit 0 (`0x0001`) `has_origins`; bit 1 (`0x0002`) `has_valid_mask`; bit 2 (`0x0004`) `scope` (`0` = camera, `1` = image); bits 3..15 MUST be `0` |
| 12 | 1 | `<u1` | `dtype_code`: `1` = float32 (`<f4`), `2` = float64 (`<f8`) |
| 13 | 1 | `<u1` | `ray_encoding_code`: `1` = `"z_normalized"` (2 ch), `2` = `"unit_xyz"` (3 ch) |
| 14 | 2 | `<u2` | `id_byte_len`: UTF-8 byte length of `ray_grid_id` (`1..128`) |
| 16 | 4 | `<u4` | `width` (`W > 0`) |
| 20 | 4 | `<u4` | `height` (`H > 0`) |
| 24 | 4 | `<u4` | `camera_id` (COLMAP `CAMERA_ID`) |
| 28 | 4 | `<u4` | `image_id` (COLMAP `IMAGE_ID`; MUST be `0` when `scope == 0`) |

Payload (immediately after byte 32):
1. `ray_grid_id`: `id_byte_len` UTF-8 bytes + `pad = (-id_byte_len) % 8` zero bytes (`0x00`) so
   array data starts on an **8-byte aligned** offset.
2. `rays`: `H × W × C` floats (`C = 2` for `z_normalized`, `C = 3` for `unit_xyz`), C-order.
3. `origins` (ONLY if `flags & 0x0001`): `H × W × 3` floats, C-order.
4. `valid_mask` (ONLY if `flags & 0x0002`): `H × W` bytes (`|u1`, values MUST be `0` or `1`).

Total file size MUST equal `32 + id_byte_len + pad + rays_bytes + origins_bytes + mask_bytes`.
Readers MUST verify the exact file size before allocating array buffers.

### 6.3 `.c4dep` binary layout (little-endian)

Fixed header (**32 bytes**, `struct.Struct("<8sHHBBHIIII")`):

| Offset | Size | Type | Field |
|--------|------|------|-------|
| 0 | 8 | `8s` | `magic` = `b"C4DDEP\x00\x00"` |
| 8 | 2 | `<u2` | `version` = `1` |
| 10 | 2 | `<u2` | `flags`: bit 0 (`0x0001`) `has_valid_mask`; bit 1 (`0x0002`) `has_confidence`; bits 2..15 MUST be `0` |
| 12 | 1 | `<u1` | `dtype_code`: `1` = float32 (`<f4`), `2` = float64 (`<f8`) |
| 13 | 1 | `<u1` | `depth_kind_code`: `1` = `"z_depth"`, `2` = `"ray_distance"` |
| 14 | 2 | `<u2` | `ray_id_byte_len`: UTF-8 byte length of referenced `ray_grid_id` (`1..128`) |
| 16 | 4 | `<u4` | `width` (`W > 0`) |
| 20 | 4 | `<u4` | `height` (`H > 0`) |
| 24 | 4 | `<u4` | `camera_id` (COLMAP `CAMERA_ID`) |
| 28 | 4 | `<u4` | `image_id` (COLMAP `IMAGE_ID`) |

Payload (immediately after byte 32):
1. `ray_grid_id`: `ray_id_byte_len` UTF-8 bytes + `pad = (-ray_id_byte_len) % 8` zero bytes (`0x00`).
2. `values`: `H × W` floats, C-order.
3. `confidence` (ONLY if `flags & 0x0002`): `H × W` floats (same `dtype` as `values`), C-order.
   Placed before `valid_mask` to preserve alignment.
4. `valid_mask` (ONLY if `flags & 0x0001`): `H × W` bytes (`|u1`, values MUST be `0` or `1`).

Total file size MUST equal `32 + ray_id_byte_len + pad + values_bytes + confidence_bytes + mask_bytes`.

### 6.4 Manifest JSON format

- `ray_grids.json`: top-level object with `extension = "colmap4d.ray_grid"`, `version = 1`,
  `coordinate_frame = "colmap_camera_local"`, `axes = "+X right, +Y down, +Z forward"`,
  `length_unit`, and `ray_grids: { "<ray_grid_id>": { ... } }`.
- `depth_maps.json`: top-level object with `extension = "colmap4d.depth_map"`, `version = 1`,
  `coordinate_frame = "colmap_camera_local"`, `length_unit`, and
  `depth_maps: { "<image_id>": { ... } }`.
- Readers MUST tolerate unknown extra fields in manifests (forward compatibility) while strictly
  validating all normative fields above.

---

## 7. π⁴ provenance & legacy experimental `point_maps` policy

### 7.1 π⁴ per-frame ray grid provenance

π⁴ natively predicts per-image, per-pixel `(rx, ry, 1)` rays that vary measurably from frame to
frame together with camera `+Z` depth in meters. When converting existing per-frame π⁴ local XYZ
predictions `(X, Y, Z)` without re-running inference:

- Compute `rx = (X - ox) / (Z - oz)`, `ry = (Y - oy) / (Z - oz)`, `depth = Z` (`z_normalized` +
  `z_depth`; for central cameras `o = 0`, `rx = X / Z`, `ry = Y / Z`, `depth = Z`).
- Always handle and persist `valid_mask` (rejecting non-finite values and `Z <= 0` / `Z - oz <= 0`).
- Optionally persist `confidence`.
- Always bind each frame with `scope = "image"` (NEVER implicitly shared across frames by
  `camera_id`).
- Mark provenance as `"derived_from_local_xyz"` with explicit derivation metadata noting that the
  rays are derived per frame (not an independent geometric camera calibration) and documenting the
  float division rounding note.

### 7.2 Legacy experimental XYZ `point_maps` deprecation & verified evidence gap

- **New production cancelled:** The SDK MUST NOT emit experimental XYZ `point_map` / `point_maps`
  files.
- **Read-only legacy compatibility & honest gap record:** As of this implementation, an exhaustive
  read-only audit of `Kiri-Innovation/colmap4d` (all local and remote branches/tags) and adjacent
  local repositories found **no real experimental COLMAP4D `point_maps` exporter, schema, or
  on-disk sample** (`hololab-cases/hololab/types/pi4-output-vannila/README.md` explicitly records
  that native π⁴ tensor serialization is not yet defined there, and `pi4-output-beautified` is a
  sampled web point cloud export `pi4_web_scene_v1`).
- Per the no-guessing rule, this specification and SDK **refuse to fabricate a legacy `point_maps`
  wire format**. Instead, the SDK provides:
  - `detect_legacy_point_maps(model_dir)` to flag unstandardized `point_map*` paths with an
    explicit gap report, and
  - `read_legacy_point_map(model_dir, image_id, *, reader=...)` which raises
    `LegacyPointMapLayoutUnavailableError` unless the caller supplies an explicit read-only
    adapter `reader` matching their real legacy files (for direct read-only inspection and
    one-way conversion to `ray_grid` + `depth_map`).
