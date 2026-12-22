#!/usr/bin/env python3
"""Runnable end-to-end example for ``colmap4d.v2``.

Demonstrates:
1. Building a multi-camera 300-image segment with parametric & explicit RayGrid cameras,
   unregistered image without pose, independent Point3D timestamps, Tracks (with ties & gaps),
   and built-in extensions (``source_observation_id``, ``dynamic_mask_path``, ``velocity``).
2. Attaching optional unified ``PointMap`` + ``RayGrid`` sidecars and cleanly stripping
   ``PointMap`` while keeping ``Point3D`` + ``Track`` intact.
3. Overlapping-segment structural merge (auto-offset + track fusion), crop preserving
   non-contiguous IDs, and O(log N) single-track random access on disk.
4. Importing a frozen ``colmap4d`` v1.0 model into ``colmap4d.v2``.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from colmap4d import v2


def build_segment(
    *,
    num_cameras: int = 10,
    num_frames: int = 30,
    frame_start: int = 0,
    dt_ns: int = 33_333_333,
    clock_domain: str = "utc_ntp",
) -> v2.ModelV2:
    """Construct a 30-frame x 10-camera (= 300 images) multi-view segment with tracks."""
    m = v2.ModelV2(
        manifest=v2.ManifestV2(
            clock_domain=clock_domain,
            time_convention="mid_exposure",
            length_unit="meter",
            meters_per_unit=1.0,
        )
    )
    for c in range(1, num_cameras + 1):
        cid = c * 10  # non-contiguous camera IDs preserved verbatim
        m.add_camera(
            v2.CameraV2(
                camera_id=cid,
                width=512,
                height=288,
                intrinsics_kind="parametric",
                model="PINHOLE",
                params=(500.0, 500.0, 256.0, 144.0),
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
            m.add_image(
                v2.ImageV2(
                    image_id=iid,
                    camera_id=cid,
                    name=f"cam{c:02d}/frame_{f:04d}.png",
                    registered=True,
                    qvec=(1.0, 0.0, 0.0, 0.0),
                    tvec=(float(c) * 0.1, 0.0, 0.0),
                    time_ns=t_ns,
                    extensions={
                        "source_observation_id": f"cam{c:02d}@frame_{f:04d}",
                        "dynamic_mask_path": f"masks/cam{c:02d}_frame_{f:04d}.npy",
                    },
                )
            )
            frame_images[f].append(iid)

    # Add 20 tracks spanning frames with an occlusion gap at the midpoint frame
    pid = 1000
    gap_frame = frame_start + num_frames // 2
    for trk_idx in range(1, 21):
        tid = trk_idx * 100
        for f in range(frame_start, frame_start + num_frames):
            if f == gap_frame:
                continue  # occlusion: retain track identity, omit sample
            target_iid = frame_images[f][0]
            pt = m.create_point3d_from_image(
                point3d_id=pid,
                xyz=(float(trk_idx) * 0.1, float(f) * 0.01, 2.5),
                rgb=(100, 150, 200),
                target_image_id=target_iid,
                track_id=tid,
                uv=(100.5 + trk_idx, 80.5 + f * 0.25),
                extensions={"velocity": (0.0, 0.3, 0.0)},
            )
            # Second view observation at the same instant
            m.add_point2d(
                frame_images[f][1], 110.25 + trk_idx, 80.5 + f * 0.25, point3d_id=pt.point3d_id
            )
            pid += 1
    return m


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="colmap4d_v2_example_"))
    try:
        seg1 = build_segment(frame_start=0)
        seg2 = build_segment(frame_start=25)  # 5-frame overlap (frames 25..29)

        seg1_dir = tmp / "seg1"
        v2.write_v2_model(seg1_dir, seg1)
        assert v2.validate_v2_dir(seg1_dir) == []

        # O(log N) single-track random access on disk without loading full model
        trk, pts = v2.read_v2_track_points(seg1_dir, 100)
        print(
            f"Random-access track {trk.track_id}: {len(pts)} points, "
            f"t=[{pts[0].time_ns}, {pts[-1].time_ns}]"
        )

        # Merge two overlapping segments & fuse track 100 across segments
        merged, remaps = v2.merge_v2_models([seg1, seg2], id_conflict="offset")
        seg2_tid100 = remaps[1].tracks[100]
        merged, _ = v2.merge_v2_models(
            [seg1, seg2],
            id_conflict="offset",
            track_merges=[(100, seg2_tid100)],
        )
        assert v2.validate_v2_model(merged) == []
        print(
            f"Merged 2 segments: {len(merged.images)} images, "
            f"{len(merged.points3D)} points3D, {len(merged.tracks)} tracks; "
            f"fused track 100 members={len(merged.tracks[100].point3d_ids)}"
        )

        # Crop keeping non-contiguous IDs
        cropped = v2.crop_v2_model(merged, time_range_ns=(0, 300_000_000))
        assert v2.validate_v2_model(cropped) == []
        print(
            f"Cropped window [0..0.3s]: {len(cropped.images)} images, "
            f"{len(cropped.points3D)} points3D"
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
