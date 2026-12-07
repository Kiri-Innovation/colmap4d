# col4d/colmap4d-split 0.2.0

The three scalar output ports retain their tags and directory storage. These
are independent components. Frame order is ascending exposure-center ns,
with equal times in physical `images` table order. Point order is ascending
point ns, with equal times in physical `points3D` table order. Sidecar row
order has no meaning. Old IDs only join records within the input.

| Port | Local layout and retained values |
| --- | --- |
| `4d_cams` | `cameras.bin`, `images.bin`, `times.bin`, `time_meta.json`. Each image has its own clone of the intrinsics, its original pose and ns, and one-based local image/camera IDs. The required COLMAP NAME is a local `pose_…` label. POINTS2D is empty. |
| `4d_points` | `points3D.bin`, `points_t.bin`, `time_meta.json`. Local one-based IDs, original float64 XYZ, byte RGB and signed int64 ns. Tracks are empty. The required ERROR field is zero as a structural placeholder and conveys no reprojection result. |
| `4d_images` | `images/f…__cam0.png` in zero-based frame order. The flat naming convention lets the existing image viewer enumerate the sequence. `cam0` is a constant viewer label. The component carries no time table or camera identity. |

Only frame position relates the camera and pixel sequences. The two time
metadata files contain only the format version, unit, convention and original
clock domain. Stored point times remain valid as recorded values. The old
track-derived method declaration is removed because the supporting tracks
are absent. PNG serialization preserves decoded RGB/RGBA samples, including
straight alpha, using one raster at a time. It strips source EXIF, XMP, ICC,
text and other container metadata. Input samples are assumed to already be
SDR sRGB as required by the component profile. EXIF orientation is discarded
without rotating the decoded raster. RGB color-key transparency is rejected.

The split still accepts `sparse/0`, `sparse` and root table layouts, preferring
binary per table. It requires complete `times` and `points_t`, valid
`time_meta.json` and every referenced image. It rejects duplicate or dangling
time IDs, invalid calibration, nonfinite geometry, unsafe image references,
and mismatched raster sizes. Binary record spans are checked. This projection
skips input observation and track payloads and does not certify reciprocity.
An untimed or partially timed base-format model is outside this pack's
scope. Extra source files are ignored. Pixel decoding occurs during staged
serialization, before any component is published by the worker.

The pack opts into its own codecs through `exec.typed.custom_codecs`. It needs
a node build that supports this option. The ordinary full-model Colmap4D codec
continues to retain tracks. No graph or worker deployment is needed for local
source validation.

The independent profile uses the same tags as legacy 0.1.0. Existing
`merge-colmap4d` component assembly requires a NAME join and therefore cannot
reassemble these three outputs as-is. Timed image readers such as
`colmap4d-images-to-images`, `images-add-timestamp` on its timestamps input,
and `colmap4d-trim` on its pixels input require a time sidecar that this
pixels-only output does not carry. Vista4D's cams-plus-points reader needs
neither the original pixels nor a cross-component NAME join.
