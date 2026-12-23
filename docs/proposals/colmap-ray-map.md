# [DRAFT — NOT POSTED] Proposal: Native `MODEL=RAY_MAP` Camera Model with External Per-Pixel Ray Array

> **Status:** Unpublished upstream issue / RFC draft targeting `colmap/colmap`.
> **Do not post without explicit authorization.**

---

## Summary

We propose adding a native central camera model **`MODEL=RAY_MAP`** to COLMAP whose inline
camera record carries **zero numeric parameters** (`num_params = 0`) and references an
**external per-pixel ray array** keyed by `CAMERA_ID`.

- **v1 scope:** Externally calibrated, fixed, **central** cameras (`H × W × 3` camera-local ray
  directions sharing a single optical center at `(0, 0, 0)`). Non-central ray fields
  (`H × W × 6` per-pixel origin + direction) are explicitly deferred.
- **Clean entity boundary:** `CAMERA_ID` owns the shared per-pixel viewing ray map (intrinsics),
  while `IMAGE_ID` continues to own per-image poses, 2D observations/tracks, and any optional
  per-image dense 3D point maps or depth maps.

---

## Motivation & Prior Context

Modern reconstruction and calibration pipelines increasingly produce non-parametric camera
models whose pixel-to-ray mapping is represented directly as a dense lookup table rather than a
low-order radial/tangential polynomial:

- Factory-calibrated wide-angle, fisheye, and custom lens lookup tables (e.g., OEM distortion
  grids or spline/LUT calibrations that do not fit `OPENCV` / `OPENCV_FISHEYE` / `THIN_PRISM_FISHEYE`
  within sub-pixel accuracy).
- Feed-forward / neural camera calibrators and generic calibration toolboxes that output
  per-pixel viewing rays directly.
- Pre-calibrated multi-camera rigs where intrinsic geometry is fixed upstream and only camera
  poses and 3D structure should be estimated or refined in COLMAP.

This builds on long-standing upstream interest in generic / non-parametric camera models:

- **`colmap/colmap#6`**: Early and recurring discussion around supporting generic/custom camera
  models beyond fixed parametric distortion formulas.
- **`colmap/colmap#4433`**: A related upstream proposal, which is currently **unmerged** and
  **does not define an external array-based ray-map format** (leaving dense per-pixel ray arrays
  unaddressed for sparse exports and memory-mapped consumption).

---

## Core Design

### 1. Native `MODEL=RAY_MAP` with Zero Inline Numeric Parameters

In `cameras.txt`, `cameras.bin`, and `database.db`, a `RAY_MAP` camera carries **`num_params = 0`**:

```text
# Camera list with one line of data per camera:
#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]
1 RAY_MAP 1920 1080
```

Why **zero inline numeric parameters** instead of packing `H × W × 3` floats into `params[]`:

1. **Human-readable & bounded `cameras.txt`:** Embedding millions of floats in a single text
   line makes `cameras.txt` effectively unreadable and breaks line-oriented parsers and diffs.
2. **Compact `cameras.bin` & fast metadata scans:** Readers scanning camera headers stay O(1)
   per camera instead of streaming tens of megabytes per camera record.
3. **Zero-copy `mmap` and lazy loading:** External uncompressed C-order arrays can be memory-mapped
   on demand without copying into `std::vector<double>`.
4. **Natural v1 BA semantics:** With `num_params = 0`, bundle adjustment treats intrinsics as
   fixed/externally calibrated without special-casing dense per-pixel parameter blocks in Ceres.

### 2. Strict Separation: `CAMERA_ID` Shared Rays vs `IMAGE_ID` Per-Image Data

A core invariant of COLMAP is separating intrinsic optics (`Camera`, keyed by `CAMERA_ID`) from
per-capture pose and scene observations (`Image`, keyed by `IMAGE_ID`). `MODEL=RAY_MAP` preserves
this boundary strictly:

| Entity | Key | Responsibility | Cardinality |
|--------|-----|----------------|-------------|
| Camera ray map | `CAMERA_ID` | Intrinsic optical mapping `(pixel -> camera-local ray)` | Shared across all images using `CAMERA_ID` |
| Image pose & observations | `IMAGE_ID` | Extrinsics `(R, t)`, 2D keypoints/tracks | One per image |
| Optional dense point maps / depth (external / downstream) | `IMAGE_ID` | Per-image scene 3D observations (e.g., dense `H × W × 3` XYZ) | One per image, independent of `CAMERA_ID` |

Consequences:

- `MODEL=RAY_MAP` does **not** store scene depth or per-image 3D points, and does **not**
  require any per-image point map sidecar.
- Conversely, per-image dense point maps (which belong to `IMAGE_ID` and do not register
  `POINT3D_ID`s or tracks) remain completely orthogonal to `MODEL=RAY_MAP` and work with any
  parametric COLMAP camera model (`PINHOLE`, `OPENCV`, etc.).

---

## External Reference Compatibility Across `.txt`, `.bin`, and `database.db`

Because COLMAP models travel across three representations (`cameras.txt`, `cameras.bin`, and
SQLite `database.db`), how a `RAY_MAP` camera resolves its external array is the central
compatibility decision. Below are the three concrete options and their trade-offs for maintainer
feedback:

| Option | `.txt` / `.bin` Sparse Model | `database.db` (SQLite) | Pros | Cons |
|--------|------------------------------|------------------------|------|------|
| **A. Convention-based sidecar path** | `<model_dir>/ray_maps/<CAMERA_ID>.<ext>` | Sibling directory or explicit CLI/config root (no DB schema change) | Zero wire-format break to `cameras.txt`/`cameras.bin`; zero DB schema migration; direct `mmap` | External directory must travel with the model/DB (similar to `images/`) |
| **B. Manifest / relative external ref** | `<model_dir>/ray_maps.json` mapping `CAMERA_ID -> relative path + metadata` | Optional `camera_ray_maps` table storing relative path/URI + metadata | Supports deduplicated/shared calibration files across cameras/models and explicit metadata (version, grid convention, checksum) | Adds a small manifest/table and requires strict relative-path containment checks |
| **C. Hybrid: DB BLOB + external sparse export** | External array files alongside `cameras.txt`/`cameras.bin` (Option A or B) | Raw ray-array BLOB stored in a `camera_ray_maps` table in `database.db` | Keeps `database.db` single-file and self-contained during feature extraction/matching/SfM while keeping sparse exports clean | Large BLOBs increase SQLite DB size and cannot be directly file-`mmap`'d without extraction |

**Suggested starting point:** For sparse reconstructions (`.txt` / `.bin`), Option **A** (or
**B** with Option A's default path `<model_dir>/ray_maps/<CAMERA_ID>.<ext>`) avoids any breaking
change to `cameras.txt` / `cameras.bin` binary layout (`u32 id, i32 model_id, u64 w, u64 h`,
followed by 0 doubles). For `database.db`, maintainers can choose between Option B (relative ref
table, mirroring `images.name` relative to `image_path`) and Option C (self-contained BLOB table)
depending on whether single-file DB portability outweighs DB size.

**Array binary container note for C++:** An uncompressed C-order little-endian `float32`
`H × W × 3` payload with either a minimal fixed binary header or the standard NumPy `.npy` v1.0
header (~60 lines of dependency-free C++ to parse/write, rejecting `object`/pickle descriptors
and Fortran order) gives zero-dependency C++ support, direct `mmap`, and effortless Python/NumPy
interoperability.

---

## v1 Geometric Specification & Algorithm Boundaries

### 1. Coordinate & Pixel-Grid Conventions

- **Camera-local frame:** Standard COLMAP camera coordinates (`+X` right, `+Y` down, `+Z`
  forward).
- **Central assumption (v1):** Every valid pixel `[row, col]` stores a 3D ray direction
  `d(row, col) ∈ R^3` originating from the single shared optical center `(0, 0, 0)` (normalized to
  unit length on load if not already unit norm).
- **Pixel center alignment (explicit half-pixel contract):** COLMAP's image coordinate convention
  places `(0.0, 0.0)` at the **top-left corner** of pixel `[0, 0]` and `(0.5, 0.5)` at the
  **center** of pixel `[0, 0]`. Accordingly, array element `[row, col]` corresponds to COLMAP
  image coordinate `x = col + 0.5, y = row + 0.5` (equivalently, pixel-center grid `(0, 0)` in
  array index coordinates). Making this explicit prevents systematic 0.5-pixel bias across
  `CamFromImg` and `ImgFromCam`.
- **Invalid / masked pixels:** Pixels outside the valid optical circle (e.g., fisheye corners) are
  encoded as **all-NaN** `[NaN, NaN, NaN]`. `+/-Inf`, partial-NaN, and zero-length `(0, 0, 0)`
  vectors are rejected on load.

### 2. Unprojection Boundary (`CamFromImg`: 2D image point → 3D ray)

- **Operation:** Given continuous image coordinate `(x, y)` in COLMAP coordinates, convert to grid
  coordinates `(gx, gy) = (x - 0.5, y - 0.5)`. If outside `[0, W - 1] × [0, H - 1]` (or if any of
  the 4 bilinear neighbor texels is invalid/NaN), return failure (`std::nullopt`). Otherwise
  bilinearly interpolate the 4 neighboring directions and re-normalize to a unit vector
  `d̂ = (dx, dy, dz)`.
- **Performance:** O(1), deterministic, exact at grid centers, no iteration required.
- **API boundary for `z <= 0` / wide-FOV (`>= 180°`) rays:**
  COLMAP's legacy `Camera::CamFromImg` returns a 2D point `(dx / dz, dy / dz)` on the `z = 1`
  plane, which is undefined for `dz <= 0`. In v1, there are two clean choices:
  1. Require `dz > 0` inside `CamFromImg` (returning `std::nullopt` where `dz <= 0`), while
     exposing full-sphere unit rays directly in 3D ray APIs (`CamRayFromImg` / bearing-vector
     solvers) where COLMAP already supports rays beyond 180°.
  2. Restrict v1 validation to forward-hemisphere ray maps (`dz > 0` on all valid pixels) until
     all downstream geometric estimators consume 3D bearing vectors directly.

### 3. Projection Boundary (`ImgFromCam`: 3D camera point / ray → 2D image point)

Unlike parametric models, a general per-pixel ray table has **no closed-form forward projection**
`ImgFromCam(X_cam) -> (x, y)`.

- **Inverse lookup + local refinement:**
  1. Normalize the query point `X_cam` to unit bearing `r = X_cam / ||X_cam||` (rejecting
     `||X_cam|| == 0`, and enforcing `z > 0` if required by the caller).
  2. Query a lazily built in-memory acceleration structure over valid grid cells (e.g., coarse
     cubemap / spherical hash grid or 3D KD-tree over unit directions) to obtain candidate cell(s).
  3. Run a few iterations of damped 2×2 Gauss-Newton / Newton-Raphson on the bilinear ray patch
     `d̂(gx, gy) = r` (minimizing angular / tangent-plane residual), verifying convergence within a
     strict angular tolerance and verifying the converged `(gx, gy)` lies inside a valid 2×2 cell.
- **Boundary & failure semantics:**
  - Rays outside the calibrated FOV, landing on NaN/masked pixels, or failing convergence MUST
    return `std::nullopt` (no silent clamping to the image border).
  - v1 assumes a locally smooth, piecewise-injective (single-valued) mapping on the valid domain;
    non-injective / folded mirrors are out of scope for v1.
- **Pose-only BA derivatives:**
  - Since `num_params = 0`, bundle adjustment only needs derivatives of `ImgFromCam(X_cam)` with
    respect to `X_cam` (for camera pose and 3D point updates), which can be computed analytically
    via the inverse of the local 2×2 bilinear patch Jacobian (implicit function theorem) or via
    numeric differentiation in Ceres.

### 4. Explicitly Deferred: Non-Central Ray Maps

Non-central / generalized ray maps store both a per-pixel ray origin `o(u, v)` and direction
`d(u, v)` (`H × W × 6`), which arise in rolling-shutter cameras, multi-mirror catadioptric rigs,
underwater flat-port refraction, and light-field cameras.

Supporting non-central cameras impacts far more than `CameraModel`:

- P3P/EPnP absolute pose estimation, essential-matrix two-view geometry, and central triangulation
  all assume rays intersect at a single optical center.
- `CamFromImg` would need to return a 6-DoF Plücker line / `(origin, direction)` pair rather than
  a 2D normalized point or 3D direction.

Therefore, **v1 intentionally restricts `MODEL=RAY_MAP` to central cameras (`H × W × 3`, shared
origin `(0, 0, 0)`)** and defers non-central ray maps to a future generalized-camera / rig-level
effort.

---

## Open Questions for Maintainers

1. **External reference format:** Between Option A (convention path `ray_maps/<CAMERA_ID>.<ext>`),
   Option B (manifest / DB relative-path table), and Option C (SQLite BLOB + external sparse
   export), which aligns best with COLMAP's `Reconstruction` and `Database` design?
2. **Array container format:** Would COLMAP prefer a minimal custom uncompressed binary header
   (`magic + version + H + W + float32[H*W*3]`) or a strict subset of `.npy` (`<f4`, C-order,
   `allow_pickle=False`)?
3. **Wide-FOV (`z <= 0`) boundary in v1:** Should v1 restrict `RAY_MAP` to `z > 0` for uniform
   compatibility with legacy 2D `CamFromImg`, or allow full-sphere rays with `CamFromImg`
   returning `std::nullopt` when `z <= 0`?
4. **BA / `ImgFromCam` precision:** Is an in-memory acceleration grid + bilinear Gauss-Newton
   inversion acceptable for `ImgFromCam` during pose-only BA and triangulation, or should v1
   first land for I/O + unprojection + pose estimation before enabling full Ceres reprojection
   residuals?
