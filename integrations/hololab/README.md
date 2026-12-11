# HoloLab integration

Install algorithms from a registry to resolve their exact Type Pack
dependencies. The COLMAP4D Python distribution (1.0.4 or newer) supplies the
binary format codecs. Logical array operations require a HoloLab node offering
`logical-array-v1` and the same producer installation and type lock on both
devices if a handle crosses devices.

- `colmap4d@0.2.0` exposes positions in increasing nanosecond exposure time.
  Each position contains every image with that exact time and its reciprocal
  single-source point tracks. Index and slice both write standalone COLMAP4D
  directories with original calibration, image bytes, IDs, and point times.
- `colmap4d@0.3.0` exposes positions along the explicit `rig_group` axis using
  `rig_groups.json`. Each position contains all camera observations in that rig
  group with their original exposure times, `clock_domain`, alpha pixels,
  tracks, and per-point `points_t`. Non-rig models without valid
  `rig_groups.json` or `points_t` are explicitly rejected so exposure-group
  indices never silently change meaning. Use `col4d/colmap4d-rig-array-access`
  to bind historical rig models to `colmap4d@0.3.0`.
- `colmap4d-cams@0.2.0` orders camera observations by
  `(timestamp_ns, IMAGE_ID)`. Index writes a
  `colmap4d-single-cam@0.1.0` JSON file. Slice writes a camera component
  with the selected image records and original time metadata.
- `colmap4d-split@0.3.0` emits locked camera components, retaining the
  independent component profile of Split 0.2.1. For an existing model or
  camera-component producer without a Type Pack lock, connect the corresponding
  `colmap4d-array-access` or `colmap4d-cams-array-access` node before
  `builtin/get-index@0.2.0` or `builtin/slice@0.2.0`.
- For per-camera batch consumers, `colmap4d-sample-cameras` explicitly
  emits a physical camera array. Its zero-based `start` and positive
  `interval` apply the same ordering as the camera codec.

Release types in dependency order, then publish the algorithms. The point-cloud
release updates its camera-codec dependency. The image and point-cloud codecs
keep their existing data semantics.

The Type Pack definitions, preview assets and Split source originated in
HoloLab under Apache-2.0. Copyright (c) 2026 The HoloLab Authors. See the
[COLMAP4D license](../../LICENSE).
