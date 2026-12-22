#!/usr/bin/env python3
"""Runnable end-to-end example for ``colmap4d.v2``.

Demonstrates every listed capability truthfully:
1. Building a multi-camera 300-image segment with parametric AND explicit ``RayGrid`` cameras,
   an unregistered image without pose, independent ``Point3D`` timestamps, ``Tracks`` (with
   both same-timestamp ties AND occlusion gaps), and built-in extensions
   (``source_observation_id``, ``dynamic_mask_path``, ``velocity``).
2. Attaching optional unified ``PointMap`` + ``RayGrid`` sidecars, validating with
   ``validate_v2_dir(..., check_optional_sidecars=True)``, resolving ``PointMap`` timestamps
   against native v2 ``images.bin``, and cleanly stripping ``PointMap`` via ``strip_point_maps``
   while keeping ``Point3D`` + ``Track`` + ``RayGrid`` intact.
3. Directory-level overlapping-segment ``merge_v2_dirs`` (auto-offset + sidecar header rewrite +
   track fusion), ``crop_v2_dir`` preserving non-contiguous IDs, ``renumber_v2_dir``, and
   ``O(log N)`` single-track random access on disk (``read_v2_track_points``).
4. Importing a frozen ``colmap4d`` v1.0 golden model via ``import_v1_dir_to_v2``.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np

from colmap4d import point_map, ray_depth, v2


def build_segment_dir(
    out_dir: Path,
    *,
    num_cameras: int = 10,
    num_frames: int = 30,
    frame_start: int = 0,
    dt_ns: int = 33_333_333,
    clock_domain: str = "utc_ntp",
) -> v2.ModelV2:
    """Write a 30-frame x 10-camera (= 300 images) segment + RayGrid + PointMap sidecars."""
    m = v2.ModelV2(
        manifest=v2.ManifestV2(
            clock_domain=clock_domain,
            time_convention="mid_exposure",
            length_unit="meter",
            meters_per_unit=1.0,
        )
    )
    # 9 parametric PINHOLE cameras + 1 explicit non-parametric RayGrid camera (cid=100)
    for c in range(1, num_cameras + 1):
        cid = c * 10
        if c == num_cameras:
            m.add_camera(
                v2.CameraV2(
                    camera_id=cid,
                    width=16,
                    height=12,
                    intrinsics_kind="ray_grid",
                    ray_grid_id=f"rg_cam_{cid}",
                )
            )
        else:
            m.add_camera(
                v2.CameraV2(
                    camera_id=cid,
                    width=16,
                    height=12,
                    intrinsics_kind="parametric",
                    model="PINHOLE",
                    params=(16.0, 16.0, 8.0, 6.0),
                )
            )

    img_counter = 100
    frame_images: dict[int, list[int]] = {}
    for f in range(frame_start, frame_start + num_frames):
        t_ns = f * dt_ns
        frame_images[f] = []
        for c in range(1, num_cameras + 1):
            cid = c * 10
            iid = img_counter
            img_counter += 1
            # Mark the final image of the segment as an unregistered task without pose
            is_unreg = f == frame_start + num_frames - 1 and c == num_cameras
            m.add_image(
                v2.ImageV2(
                    image_id=iid,
                    camera_id=cid,
                    name=f"cam{c:02d}/frame_{f:04d}.png",
                    registered=not is_unreg,
                    qvec=None if is_unreg else (1.0, 0.0, 0.0, 0.0),
                    tvec=None if is_unreg else (float(c) * 0.1, 0.0, 0.0),
                    time_ns=t_ns,
                    point_map_id=iid if (f == frame_start and c == 1) else None,
                    ray_grid_id=f"rg_cam_{cid}" if c == num_cameras else None,
                    extensions={
                        "source_observation_id": f"cam{c:02d}@frame_{f:04d}",
                        "dynamic_mask_path": f"masks/cam{c:02d}_frame_{f:04d}.bin",
                    },
                )
            )
            frame_images[f].append(iid)

    # Add 20 tracks spanning frames with an occlusion gap at midpoint and a same-timestamp tie
    pid = 1000
    gap_frame = frame_start + num_frames // 2
    for trk_idx in range(1, 21):
        tid = trk_idx * 100
        for f in range(frame_start, frame_start + num_frames):
            if f == gap_frame:
                continue  # occlusion: retain track identity with absent sample
            target_iid = frame_images[f][0]
            pt = m.create_point3d_from_image(
                point3d_id=pid,
                xyz=(float(trk_idx) * 0.1, float(f) * 0.01, 2.5),
                rgb=(100, 150, 200),
                target_image_id=target_iid,
                track_id=tid,
                uv=(4.5 + trk_idx * 0.2, 3.5 + f * 0.05),
                extensions={"velocity": (0.0, 0.3, 0.0)},
            )
            m.add_point2d(
                frame_images[f][1], 5.25 + trk_idx * 0.2, 3.5 + f * 0.05, point3d_id=pt.point3d_id
            )
            pid += 1
            # Same-timestamp tie on frame_start for track 100 (e.g. two simultaneous samples)
            if trk_idx == 1 and f == frame_start:
                m.create_point3d_from_image(
                    point3d_id=pid,
                    xyz=(float(trk_idx) * 0.1 + 0.01, float(f) * 0.01, 2.5),
                    rgb=(105, 150, 200),
                    target_image_id=target_iid,
                    track_id=tid,
                )
                pid += 1

    v2.write_v2_model(out_dir, m)

    # Attach camera-scoped RayGrid for cid=100 and a unified XYZ PointMap for first image
    pd = ray_depth.PixelDomain.identity(16, 12)
    rays = np.zeros((12, 16, 2), dtype=np.float32)
    ray_depth.write_ray_grid(
        out_dir,
        ray_grid_id="rg_cam_100",
        binding=ray_depth.RayGridBinding(scope="camera", camera_id=100),
        pixel_domain=pd,
        rays=rays,
        ray_encoding="z_normalized",
        length_unit="meter",
    )
    first_iid = frame_images[frame_start][0]
    xyz = np.full((12, 16, 3), 2.5, dtype=np.float32)
    point_map.write_unified_point_map(
        out_dir,
        image_id=first_iid,
        camera_id=10,
        pixel_domain=pd,
        fields=("X", "Y", "Z"),
        xyz=xyz,
        meters_per_unit=1.0,
        length_unit="meter",
        time_source="inherit_image",
    )
    # Create one sample dynamic_mask file on disk to demonstrate sidecar propagation
    mask_file = out_dir / m.images[first_iid].extensions["dynamic_mask_path"]
    mask_file.parent.mkdir(parents=True, exist_ok=True)
    mask_file.write_bytes(b"\x00\x80\xff")
    return m


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    golden_v1 = repo_root / "conformance" / "golden" / "minimal_scene" / "sparse"

    tmp = Path(tempfile.mkdtemp(prefix="colmap4d_v2_example_"))
    try:
        seg1_dir = tmp / "seg1"
        seg2_dir = tmp / "seg2"
        build_segment_dir(seg1_dir, frame_start=0)
        build_segment_dir(seg2_dir, frame_start=25)  # 5-frame overlap (frames 25..29)

        assert v2.validate_v2_dir(seg1_dir, check_optional_sidecars=True) == []
        assert v2.validate_v2_dir(seg2_dir, check_optional_sidecars=True) == []

        # Resolve PointMap time directly against native v2 images.bin + manifest.json
        pm_times = point_map.resolve_point_maps_times(seg1_dir, include_legacy=False)
        print(
            f"Seg1 PointMap[100] resolved time: {pm_times[100].time_ns} ns "
            f"(source={pm_times[100].source}, clock_domain={pm_times[100].clock_domain})"
        )

        # O(log N) single-track random access on disk without loading full model
        trk, pts = v2.read_v2_track_points(seg1_dir, 100)
        print(
            f"Random-access track {trk.track_id}: {len(pts)} points "
            f"(includes same-t tie + occlusion gap), t=[{pts[0].time_ns}, {pts[-1].time_ns}]"
        )

        # Strip PointMap sidecars while preserving RayGrid & dynamic_mask files
        stripped_dir = tmp / "seg1_stripped"
        v2.strip_point_maps(seg1_dir, stripped_dir)
        assert not (stripped_dir / "point_maps.json").exists()
        assert (stripped_dir / "ray_grids.json").exists()
        assert v2.validate_v2_dir(stripped_dir, check_optional_sidecars=True) == []

        # Directory-level merge of two overlapping segments (rewrites .c4pm/.c4ray headers!)
        merged_dir = tmp / "merged"
        _, remaps = v2.merge_v2_dirs([seg1_dir, seg2_dir], merged_dir, id_conflict="offset")
        seg2_tid100 = remaps[1].tracks[100]
        v2.merge_v2_dirs(
            [seg1_dir, seg2_dir],
            merged_dir,
            id_conflict="offset",
            track_merges=[(100, seg2_tid100)],
            overwrite=True,
        )
        assert v2.validate_v2_dir(merged_dir, check_optional_sidecars=True) == []
        merged = v2.read_v2_model(merged_dir)
        print(
            f"Merged 2 segments on disk: {len(merged.images)} images, "
            f"{len(merged.points3D)} points3D, {len(merged.tracks)} tracks; "
            f"fused track 100 members={len(merged.tracks[100].point3d_ids)}"
        )

        # Directory-level crop (preserving non-contiguous IDs) + compact renumber
        cropped_dir = tmp / "cropped"
        v2.crop_v2_dir(merged_dir, cropped_dir, time_range_ns=(0, 300_000_000))
        assert v2.validate_v2_dir(cropped_dir, check_optional_sidecars=True) == []

        compact_dir = tmp / "compact"
        _, compact_remap = v2.renumber_v2_dir(cropped_dir, compact_dir, compact=True)
        assert v2.validate_v2_dir(compact_dir, check_optional_sidecars=True) == []
        print(f"Cropped & compacted: {len(compact_remap.images)} images on disk")

        # Import frozen colmap4d v1.0 golden scene into v2
        if golden_v1.is_dir():
            imported_dir = tmp / "imported_v1"
            v2.import_v1_dir_to_v2(golden_v1, imported_dir, inherit_point_time_from_image=True)
            assert v2.validate_v2_dir(imported_dir, check_optional_sidecars=True) == []
            imp = v2.read_v2_model(imported_dir)
            print(
                f"Imported v1 golden: {len(imp.images)} images, {len(imp.points3D)} points3D, "
                f"v1_time_meta keys={sorted(imp.manifest.extra.get('v1_time_meta', {}))}"
            )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
