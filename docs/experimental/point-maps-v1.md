# Unified Per-Image `point_map` Sidecar — Experimental Specification (v1 Binary / Manifest v2)

> [!WARNING]
> **Status: Experimental — NOT YET FROZEN.**
> This document describes the unified, additive, opt-in per-image `point_map` sidecar implemented
> in `colmap4d.point_map` (re-exported lazily from `colmap4d`). It does **not** modify or
> overwrite frozen [`spec/colmap4d-v1.0.md`](../../spec/colmap4d-v1.0.md) Part I rules,
> `conformance/golden/**`, or standard COLMAP files. A frozen v1.0 reader ignoring `point_maps.json`
> continues to read the host model unchanged.

---

## 1. Design Goals & Supersession Policy

1. **One unified format, protocol, and SDK interface:** Replaces separate v0 `.npy` point-map
   writes and standalone v1 `depth_maps.json` / `.c4dep` writes with a single extensible
   `point_map` format (`point_maps.json` manifest v2 + aligned `.c4pm` binary files).
2. **Per-pixel declared fields (`X/Y/Z/R/G/B/D`):** Each image declares an explicit canonical
   subset of `("X", "Y", "Z", "R", "G", "B", "D")`:
   - `XYZ` — `("X", "Y", "Z")`
   - `XYZRGB` — `("X", "Y", "Z", "R", "G", "B")`
   - `D` — `("D",)`
   - `RGBD` — `("R", "G", "B", "D")`
   - `XYZD` — `("X", "Y", "Z", "D")`
   - `XYZRGBD` — `("X", "Y", "Z", "R", "G", "B", "D")`
   - **`XYZ` is atomic:** all three of `X, Y, Z` MUST be present together or omitted together.
   - **`RGB` is atomic:** all three of `R, G, B` MUST be present together or omitted together.
   - **Geometry required:** at least one of `XYZ` or `D` MUST be declared.
3. **`D` is strictly camera-local `+Z` depth (`depth_kind = "z_depth"`):**
   - Whenever `D` is present, `depth_kind` MUST be `"z_depth"` (camera-local `+Z` coordinate in
     `colmap_camera_local`: `+X` right, `+Y` down, `+Z` forward).
   - `ray_distance` is **not implemented by default** in unified `point_map` and is explicitly
     rejected on write and read.
4. **Explicit `XYZ + D` consistency policy (never arbitrarily forbidden):**
   - When both `XYZ` and `D` are declared (`XYZD`, `XYZRGBD`), `xyz_depth_consistency` MUST be one
     of:
     - **`"strict"` (default):** on all valid pixels, `|D - Z| <= atol + rtol * max(|D|, |Z|)`
       (default `1e-4` for `float32`, `1e-7` for `float64`), and NaN validity masks must match when
       `valid_mask` is absent. Violations raise `ValueError`.
     - **`"prefer_xyz"`:** allows intentional discrepancy; `lift_point_map_to_local_xyz(...,
       source="auto")` returns `XYZ`; `validate_point_maps(..., check_arrays=True)` emits a
       `WARNING` (`point_map.xyz_depth_mismatch`) if `D` and `Z` disagree.
     - **`"prefer_depth"`:** allows intentional discrepancy; `lift_point_map_to_local_xyz(...,
       source="auto")` lifts from `D` (requiring explicit `ray_grid` or `camera`);
       `validate_point_maps(..., check_arrays=True)` emits a `WARNING` on mismatch.
5. **Decoupled from `ray_grid`:**
   - The `ray_grid` mechanism (`colmap4d.ray_depth`: `ray_grids.json` + `.c4ray`, `PixelDomain`,
     `RayGridBinding`) is preserved and reused without re-implementation.
   - **`XYZ` / `XYZRGB`** never depend on `ray_grid` (`ray_grid_id` MUST be `None`).
   - **`D` / `RGBD` with standard COLMAP cameras** (`ray_grid_id = None`): unprojects directly
     from explicit COLMAP `Camera` intrinsics (`SIMPLE_PINHOLE`, `PINHOLE`, `SIMPLE_RADIAL`,
     `RADIAL`, `OPENCV`, `OPENCV_FISHEYE`) via `pixel_domain.grid_index_to_source_colmap(u, v)`,
     strictly checking `pixel_domain.source_width == camera.width` and `source_height ==
     camera.height`.
   - **`D` / `RGBD` with per-pixel `ray_grid`** (`ray_grid_id = "<id>"`): explicitly references an
     entry in `ray_grids.json` (camera-shared or image-exclusive per frame), supports non-central
     per-pixel ray origins (`origin_mode = "per_pixel"`, exact intersection `P = o + ((D - o_z) /
     d_z) * d`), strictly enforces `pixel_domain.matches(ray_grid.pixel_domain)` (never infers
     same domain from `(H, W)` alone), and never falls back silently to COLMAP camera intrinsics.
6. **Backward compatibility & historical artifact preservation:**
   - Real legacy v0 `point_maps.json` (`version = 1`, `point_maps/<IMAGE_ID>.npy`) and legacy v1
     `depth_maps.json` (`z_depth` `.c4dep`) remain readable via `load_point_maps_manifest` and
     `read_point_map` (and via their original modules).
   - `write_unified_point_map` refuses to overwrite an existing legacy v0 `point_maps.json`.
   - New writes MUST use unified `point_map`; standalone `write_depth_map` / `write_depth_map_file`
     are deprecated (`DeprecationWarning`).

---

## 2. Manifest Schema (`point_maps.json`, Version 2)

```json
{
  "extension": "colmap4d.point_map",
  "version": 2,
  "coordinate_frame": "colmap_camera_local",
  "axes": "+X right, +Y down, +Z forward",
  "length_unit": "meter",
  "meters_per_unit": 1.0,
  "time_unit": "ns",
  "clock_domain": "utc_ntp",
  "time_convention": "mid_exposure",
  "point_maps": {
    "1": {
      "image_id": 1,
      "camera_id": 1,
      "path": "point_maps/image_1.c4pm",
      "fields": ["R", "G", "B", "D"],
      "dtype": "float32",
      "color_dtype": "uint8",
      "color_range": "uint8_0_255",
      "color_space": "srgb",
      "depth_kind": "z_depth",
      "ray_grid_id": "pi4_image_1",
      "pixel_domain": {
        "width": 512,
        "height": 288,
        "source_width": 512,
        "source_height": 288,
        "pixel_convention": "integer_center",
        "mapping_to_source": {
          "scale_x": 1.0,
          "scale_y": 1.0,
          "offset_x": 0.0,
          "offset_y": 0.0
        }
      },
      "meters_per_unit": 1.0,
      "has_valid_mask": true,
      "has_confidence": false,
      "time_source": "explicit",
      "time_ns": 80000000,
      "clock_domain": "utc_ntp",
      "time_convention": "mid_exposure",
      "provenance": "derived_from_local_xyz"
    }
  }
}
```

- **Observation Identity & Independent Time Center (reuses COLMAP4D Part I.B / I.C):**
  - Each `point_map` records its **observation identity** `(image_id, camera_id)` (camera × instant,
    keyed by COLMAP `IMAGE_ID`).
  - Each `point_map` also records its own **time center** with explicit tri-state `time_source`:
    - `"explicit"`: carries its own signed `int64` nanosecond timestamp `time_ns` (may equal or
      differ from `times[image_id]`). Takes strict precedence over `times[image_id]`. Optional
      `clock_domain` and `time_convention` declare its time axis (falling back to manifest-level
      `clock_domain`/`time_convention`, never silently copying `time_meta.json` when undeclared).
    - `"inherit_image"` (default when omitted, preserving backward compatibility with previously
      written v2, legacy v0 `.npy`, and legacy v1 `.c4dep` data): inherits `times[image_id]` and
      `time_meta.json` when present; if `times[image_id]` is absent, resolves to `time_ns = None`
      with `source = "missing"` (**never** defaults to `0`).
    - `"none"`: explicitly untimed (`time_ns = None`, `source = "none"`), never inherits
      `times[image_id]` and never defaults to `0`.
  - **Clock-domain non-merging rule:** Consumers MUST NOT assume cross-video/cross-model clock
    sharing and MUST NOT merge timestamps from distinct `clock_domain`s (including mixing a
    declared domain with undeclared `None`). `point_maps_t0_ns(...)` rejects mixed domains with
    `ValueError`; use `group_point_map_times_by_clock_domain(...)` to partition first.
  - All new manifest time fields are **additive and optional**; `.c4pm` binary header v1 (40 bytes)
    is unchanged so existing `.c4pm` files remain 100% compatible.

- **Geometry `dtype`:** `"float32"` (`<f4`) or `"float64"` (`<f8`), applied to `X, Y, Z, D` and
  optional `confidence`.
- **Color `color_dtype`, `color_range`, `color_space`:** present iff `RGB` is in `fields`:
  - `"uint8"` → `color_range = "uint8_0_255"` (`[0, 255]`, `|u1`)
  - `"float32"` → `color_range = "float_0_1"` (finite `[0.0, 1.0]`, `<f4`)
  - `color_space`: `"srgb"` (default) or `"linear"`
- **Units:** `length_unit` (e.g. `"meter"`, `"colmap_scene"`) + `meters_per_unit` (positive finite
  float or `null`).
- **Valid mask:** optional explicit `valid_mask` (`(H, W)` `|u1`, strictly `0` or `1`); when
  omitted, invalid pixels are encoded as all-NaN (`[NaN, NaN, NaN]` for `XYZ`, `NaN` for `D`).
  `+/-Inf` and partial-NaN are rejected.

---

## 3. Binary `.c4pm` File Layout (Little-Endian, 8-Byte Aligned)

Fixed header (**40 bytes**, `struct.Struct("<8sHHHBBBBHIIIII")`):

| Offset | Size | Type | Field |
|--------|------|------|-------|
| 0 | 8 | `8s` | `magic` = `b"C4DPMAP\x00"` |
| 8 | 2 | `<u2` | `version` = `1` |
| 10 | 2 | `<u2` | `field_mask`: bits 0..6 = `X, Y, Z, R, G, B, D` (`0x0001..0x0040`); bits 7..15 = `0` |
| 12 | 2 | `<u2` | `flags`: bit 0 `has_valid_mask`, bit 1 `has_confidence`, bit 2 `has_camera_id`, bit 3 `has_ray_grid_id`; bits 4..15 = `0` |
| 14 | 1 | `<u1` | `dtype_code`: `1` = `float32`, `2` = `float64` |
| 15 | 1 | `<u1` | `color_dtype_code`: `0` = none, `1` = `uint8`, `2` = `float32` |
| 16 | 1 | `<u1` | `depth_kind_code`: `0` = none, `1` = `z_depth` |
| 17 | 1 | `<u1` | `xyz_depth_policy_code`: `0` = none, `1` = `strict`, `2` = `prefer_xyz`, `3` = `prefer_depth` |
| 18 | 2 | `<u2` | `ray_id_byte_len`: `0` if `not has_ray_grid_id`, else `1..128` |
| 20 | 4 | `<u4` | `width` (`W > 0`) |
| 24 | 4 | `<u4` | `height` (`H > 0`) |
| 28 | 4 | `<u4` | `image_id` (COLMAP uint32 `IMAGE_ID`) |
| 32 | 4 | `<u4` | `camera_id` (COLMAP uint32 `CAMERA_ID`; `0` when `not has_camera_id`) |
| 36 | 4 | `<u4` | `reserved` (MUST be `0`) |

Variable header block (immediately after byte 40):
- If `ray_id_byte_len > 0`: `ray_grid_id` UTF-8 bytes + `(-ray_id_byte_len) % 8` zero bytes.

Aligned payload sections (each present section begins at an **8-byte aligned** offset; any
inter-section alignment padding bytes `0..7` MUST be `0x00`, enabling zero-copy `mmap`):
1. `xyz` (if `XYZ`): `(H, W, 3)` in `dtype` (`<f4`/`<f8`), C-order.
2. `depth` (if `D`): `(H, W)` in `dtype` (`<f4`/`<f8`), C-order.
3. `confidence` (if `has_confidence`): `(H, W)` in `dtype` (`<f4`/`<f8`), C-order.
4. `rgb` (if `RGB`): `(H, W, 3)` in `color_dtype` (`|u1` or `<f4`), C-order.
5. `valid_mask` (if `has_valid_mask`): `(H, W)` in `|u1` (`0` or `1`), C-order.
