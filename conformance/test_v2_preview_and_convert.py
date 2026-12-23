"""Tests for colmap4d.preview v2 support, colmap4d@0.4.0/0.5.0 summary/codec, and converter."""

from __future__ import annotations

import importlib.util
import json
import struct
from pathlib import Path

import pytest

from colmap4d import colmap_io as cio
from colmap4d import preview
from colmap4d.v2 import (
    CameraV2,
    ImageV2,
    ManifestV2,
    ModelV2,
    Point3DV2,
    SensorV2,
    TrackV2,
    is_v2_model_dir,
    write_v2_model,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_posed_v2(root: Path) -> Path:
    m = ModelV2(
        manifest=ManifestV2(
            clock_domain="test_domain",
            time_convention="mid_exposure",
            extra={"pi4_stage": "stage3_segment_stitch"},
        )
    )
    m.add_camera(
        CameraV2(
            camera_id=1,
            width=640,
            height=480,
            intrinsics_kind="parametric",
            model="PINHOLE",
            params=(500.0, 500.0, 320.0, 240.0),
        )
    )
    m.add_image(
        ImageV2(
            image_id=10,
            camera_id=1,
            name="frame_000.jpg",
            registered=True,
            qvec=(1.0, 0.0, 0.0, 0.0),
            tvec=(0.0, 0.0, 0.0),
            time_ns=1_000_000_000,
        )
    )
    m.add_image(
        ImageV2(
            image_id=20,
            camera_id=1,
            name="frame_001.jpg",
            registered=True,
            qvec=(1.0, 0.0, 0.0, 0.0),
            tvec=(1.0, 0.0, 0.0),
            time_ns=2_000_000_000,
        )
    )
    m.add_point3d(
        Point3DV2(
            point3d_id=100,
            xyz=(1.0, 2.0, 3.0),
            rgb=(255, 128, 64),
            error=0.5,
            time_ns=1_000_000_000,
            track_id=1,
        )
    )
    m.add_point3d(
        Point3DV2(
            point3d_id=200,
            xyz=(4.0, 5.0, 6.0),
            rgb=(10, 20, 30),
            error=0.25,
            time_ns=None,
            track_id=1,
        )
    )
    write_v2_model(root, m)
    return root


def _make_unposed_v2(root: Path) -> Path:
    m = ModelV2(
        manifest=ManifestV2(
            clock_domain="stage1_domain",
            time_convention="mid_exposure",
            extra={
                "pi4_window_segment": {
                    "segment_index": 0,
                    "segment_count": 3,
                    "frame_count": 2,
                    "overlap_frames": 1,
                }
            },
        )
    )
    m.add_camera(
        CameraV2(
            camera_id=1,
            width=640,
            height=480,
            intrinsics_kind="parametric",
            model="PINHOLE",
            params=(500.0, 500.0, 320.0, 240.0),
        )
    )
    m.add_image(
        ImageV2(
            image_id=2,
            camera_id=1,
            name="cam0/f002.jpg",
            registered=False,
            qvec=None,
            tvec=None,
            time_ns=2_000_000_000,
        )
    )
    m.add_image(
        ImageV2(
            image_id=1,
            camera_id=1,
            name="cam0/f001.jpg",
            registered=False,
            qvec=None,
            tvec=None,
            time_ns=1_000_000_000,
        )
    )
    write_v2_model(root, m)
    return root


def _make_legacy_v1(root: Path) -> Path:
    sparse = root / "sparse" / "0"
    sparse.mkdir(parents=True)
    cams = {1: cio.Camera(1, "PINHOLE", 640, 480, [500.0, 500.0, 320.0, 240.0])}
    imgs = {
        1: cio.Image(1, "a.jpg", 1, [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [], []),
    }
    pts = {
        1: cio.Point3D(1, [0.5, 0.5, 2.0], [100, 150, 200], -1.0, []),
    }
    cio.write_cameras_bin(sparse / "cameras.bin", cams)
    cio.write_images_bin(sparse / "images.bin", imgs)
    cio.write_points3D_bin(sparse / "points3D.bin", pts)
    (sparse / "times.bin").write_bytes(struct.pack("<QIq", 1, 1, 1_500_000_000))
    (sparse / "points_t.bin").write_bytes(struct.pack("<QQq", 1, 1, 1_500_000_000))
    (sparse / "time_meta.json").write_text(
        json.dumps({"time_unit": "ns", "clock_domain": "v1_cam", "time_convention": "mid_exposure"})
    )
    (root / "images").mkdir()
    (root / "images" / "a.jpg").write_bytes(b"fake-jpg-bytes")
    return root


def test_preview_v2_posed_model(tmp_path: Path):
    root = _make_posed_v2(tmp_path / "v2_posed")
    info = preview.inspect_components(root)
    assert info.format == "colmap4d.v2"
    assert info.format_version == 2
    assert info.cameras_count == 1
    assert info.images_count == 2
    assert info.points3d_count == 2
    assert info.tracks_count == 1
    assert info.clock_domain == "test_domain"
    assert info.pi4_stage == "stage3_segment_stitch"

    # Legacy sparse/0 alias resolves cleanly to v2 root without 404.
    assert preview.is_v2_preview_dir(root / "sparse" / "0")
    cams = preview.preview_files(root, part="cameras")
    assert cams.total == 2
    assert cams.camera_bounds is not None
    assert sorted(cams.image_names) == ["frame_000.jpg", "frame_001.jpg"]
    meta = json.loads(cams.files["time_meta.json"].decode("utf-8"))
    assert meta["has_poses"] is True
    assert meta["posed_image_count"] == 2
    assert meta["unposed_image_count"] == 0

    pts = preview.preview_files(root, part="points", budget=10)
    assert pts.total == 2
    assert pts.shown == 2
    # Point 200 has time_ns=None -> must NOT be coerced to 0 in points_t.bin.
    pt_count = struct.unpack_from("<Q", pts.files["points_t.bin"], 0)[0]
    assert pt_count == 1
    pid, t_ns = struct.unpack_from("<Qq", pts.files["points_t.bin"], 8)
    assert pid == 100
    assert t_ns == 1_000_000_000


def test_preview_v2_unposed_stage1_never_fabricates_poses(tmp_path: Path):
    root = _make_unposed_v2(tmp_path / "v2_unposed")
    cams = preview.preview_files(root, part="cameras")
    assert cams.total == 2
    assert cams.camera_bounds is None
    # Wire images.bin must contain 0 posed images (no fake identity poses!).
    assert struct.unpack_from("<Q", cams.files["images.bin"], 0)[0] == 0
    meta = json.loads(cams.files["time_meta.json"].decode("utf-8"))
    assert meta["has_poses"] is False
    assert meta["posed_image_count"] == 0
    assert meta["unposed_image_count"] == 2
    assert [e["name"] for e in meta["unposed_images"]] == ["cam0/f001.jpg", "cam0/f002.jpg"]
    assert meta["segment_info"]["segment_index"] == 0
    assert meta["segment_info"]["segment_count"] == 3


def test_summary_and_v1_to_v2_converter(tmp_path: Path):
    summary_mod = _load_module(
        "colmap4d_summary",
        _REPO_ROOT / "integrations" / "hololab" / "types" / "colmap4d" / "summary.py",
    )
    conv_mod = _load_module(
        "colmap4d_v1_to_v2",
        _REPO_ROOT / "integrations" / "hololab" / "algorithms" / "colmap4d-v1-to-v2" / "convert.py",
    )

    v1 = _make_legacy_v1(tmp_path / "legacy_v1")
    s1 = summary_mod.summary(v1, "dir")
    assert s1["kind"] == "colmap4d"
    assert s1["fields"]["format"] == "colmap4d.v1_legacy"
    assert s1["fields"]["format_version"] == 1

    v2_out = tmp_path / "converted_v2"
    res = conv_mod.convert_v1_to_v2(v1, v2_out)
    assert res["action"] == "converted_v1_to_v2"
    assert res["copied_images"] == 1
    assert is_v2_model_dir(v2_out)
    assert (v2_out / "images" / "a.jpg").read_bytes() == b"fake-jpg-bytes"

    s2 = summary_mod.summary(v2_out, "dir")
    assert s2["kind"] == "colmap4d"
    assert s2["fields"]["format"] == "colmap4d.v2"
    assert s2["fields"]["format_version"] == 2
    assert s2["fields"]["points3D"] == 1

    with pytest.raises(ValueError, match="already a canonical colmap4d.v2"):
        conv_mod.convert_v1_to_v2(v2_out, tmp_path / "dup_v2")


def _make_five_table_custom_v2(root: Path) -> tuple[Path, int, int]:
    m = ModelV2(
        manifest=ManifestV2(
            clock_domain="rig_clock",
            time_convention="mid_exposure",
            tables={
                "cameras": "tables/cam_cal.bin",
                "images": "tables/obs.bin",
                "points3D": "geo/pts.bin",
                "tracks": "geo/trk.bin",
                "sensors": "meta/stations.bin",
            },
        )
    )
    # 3 distinct physical sensors: id=0 (valid!), id=7 (duplicate alias!), id=9 (unnamed)
    m.add_sensor(SensorV2(sensor_id=0, name="front"))
    m.add_sensor(SensorV2(sensor_id=7, name="front"))
    m.add_sensor(SensorV2(sensor_id=9, name=None))
    # 4 distinct intrinsic calibrations (must NEVER be confused with 3 physical sensors!)
    for cid in (1, 2, 3, 4):
        m.add_camera(
            CameraV2(
                camera_id=cid,
                width=640,
                height=480,
                intrinsics_kind="parametric",
                model="PINHOLE",
                params=(500.0 + cid, 500.0 + cid, 320.0, 240.0),
            )
        )
    # 4 unposed images: two from sensor 0 with different camera_ids, one from sensor 7, one unknown
    t_exact_0 = 1796885594299494813
    t_exact_1 = 1796885594299494899
    m.add_image(
        ImageV2(
            image_id=10, camera_id=1, name="a.jpg", registered=False, time_ns=t_exact_0, sensor_id=0
        )
    )
    m.add_image(
        ImageV2(
            image_id=11, camera_id=2, name="b.jpg", registered=False, time_ns=t_exact_1, sensor_id=0
        )
    )
    m.add_image(
        ImageV2(
            image_id=12, camera_id=3, name="c.jpg", registered=False, time_ns=t_exact_1, sensor_id=7
        )
    )
    m.add_image(
        ImageV2(
            image_id=13, camera_id=4, name="d.jpg", registered=False, time_ns=None, sensor_id=None
        )
    )
    write_v2_model(root, m)
    return root, t_exact_0, t_exact_1


def test_five_table_sensors_custom_paths_zero_id_duplicate_alias_and_summary(tmp_path: Path):
    """Verify 5-table v2 with custom manifest.tables paths, sensor_id=0, duplicate aliases,
    unnamed sensor, unattributed image, intrinsics != sensors count, and exact int64 time_ns_str."""
    root, t_exact_0, t_exact_1 = _make_five_table_custom_v2(tmp_path / "v2_five_table_custom")

    # 1. preview.inspect_components respects custom paths & reports sensors_count != cameras_count
    info = preview.inspect_components(root)
    assert info.format == "colmap4d.v2"
    assert info.has_sensors_table is True
    assert info.sensors_count == 3
    assert info.cameras_count == 4
    assert info.images_count == 4
    assert info.cameras_bytes > 0
    assert "meta/stations.bin" in info.files
    assert "tables/cam_cal.bin" in info.files

    # 2. preview_files(part="cameras") preserves sensor_id=0, dup alias, unknown, exact ns strings
    cams = preview.preview_files(root, part="cameras")
    meta = json.loads(cams.files["time_meta.json"].decode("utf-8"))
    assert meta["has_sensors_table"] is True
    assert meta["sensors_count"] == 3
    assert meta["cameras_count"] == 4
    assert meta["attributed_image_count"] == 3
    assert meta["unattributed_image_count"] == 1
    assert meta["sensors"] == [
        {"sensor_id": 0, "name": "front", "image_count": 2},
        {"sensor_id": 7, "name": "front", "image_count": 1},
        {"sensor_id": 9, "name": None, "image_count": 0},
    ]
    assert meta["time_range_ns_str"] == [str(t_exact_0), str(t_exact_1)]
    by_img_id = {e["id"]: e for e in meta["unposed_images"]}
    assert by_img_id[10]["sensor_id"] == 0
    assert by_img_id[10]["sensor_name"] == "front"
    assert by_img_id[10]["time_ns_str"] == str(t_exact_0)
    assert by_img_id[12]["sensor_id"] == 7
    assert by_img_id[12]["sensor_name"] == "front"
    assert by_img_id[13]["sensor_id"] is None
    assert by_img_id[13]["sensor_name"] is None
    assert by_img_id[13]["time_ns_str"] is None

    # 3. Type Pack summary.py supports custom paths + 5 tables + 4 tables
    summary_mod = _load_module(
        "colmap4d_summary_5t",
        _REPO_ROOT / "integrations" / "hololab" / "types" / "colmap4d" / "summary.py",
    )
    s5 = summary_mod.summary(root, "dir")
    assert s5["fields"]["has_sensors"] is True
    assert s5["fields"]["sensors"] == 3
    assert s5["fields"]["cameras"] == 4

    # Verify legacy 4-table v2 reports has_sensors=False, sensors=None (never cameras count!)
    four_table = _make_posed_v2(tmp_path / "v2_four_table")
    info4 = preview.inspect_components(four_table)
    assert info4.has_sensors_table is False
    assert info4.sensors_count is None
    s4 = summary_mod.summary(four_table, "dir")
    assert s4["fields"]["has_sensors"] is False
    assert s4["fields"]["sensors"] is None
    assert s4["fields"]["cameras"] == 1


def test_five_table_sensors_colmap4d_codec(tmp_path: Path):
    """Validate optional HoloLab Colmap4DModel codec on 5-table custom-path and 4-table v2."""
    pytest.importorskip("hololab.typed_values")
    root, _, _ = _make_five_table_custom_v2(tmp_path / "v2_five_table_codec")
    four_table = _make_posed_v2(tmp_path / "v2_four_table_codec")
    codec_mod = _load_module(
        "colmap4d_codec_5t",
        _REPO_ROOT / "integrations" / "hololab" / "types" / "colmap4d" / "colmap4d_codec.py",
    )
    codec_mod.Colmap4DModel(root).validate(spec=None)
    codec_mod.Colmap4DModel(four_table).validate(spec=None)

    # Deleting declared custom sensors table must fail validation
    (root / "meta" / "stations.bin").unlink()
    with pytest.raises(ValueError, match="missing declared table 'sensors'"):
        codec_mod.Colmap4DModel(root).validate(spec=None)


def _parse_tracks_preview_bin(raw: bytes):
    (
        magic,
        flags,
        total_tracks,
        shown_tracks,
        run_count,
        total_vertices,
        shown_vertices,
        gap_threshold_ns,
        broken_gap_count,
        _reserved,
    ) = struct.unpack_from("<8sIIIIQQqII", raw, 0)
    assert magic == b"C4TP0001"
    off = 56
    runs = []
    for _ in range(run_count):
        track_id, count, r, g, b, _pad = struct.unpack_from("<QIBBBB", raw, off)
        off += 16
        verts = []
        for _ in range(count):
            x, y, z, t_ns = struct.unpack_from("<fffq", raw, off)
            off += 20
            verts.append((x, y, z, t_ns))
        runs.append({"track_id": track_id, "rgb": (r, g, b), "verts": verts})
    assert off == len(raw)
    return {
        "flags": flags,
        "total_tracks": total_tracks,
        "shown_tracks": shown_tracks,
        "total_vertices": total_vertices,
        "shown_vertices": shown_vertices,
        "gap_threshold_ns": gap_threshold_ns,
        "broken_gap_count": broken_gap_count,
        "runs": runs,
    }


def test_preview_tracks_real_track_identity_gaps_untimed_and_whole_track_sampling(tmp_path: Path):
    """Verify preview_tracks constructs trajectories strictly per track_id, orders by time_ns,
    omits missing/untimed refs without fabricating t=0, splits large occlusion gaps,
    samples whole tracks under budget, and handles v1 / 0-track models safely."""
    root = tmp_path / "v2_tracks"
    m = ModelV2(manifest=ManifestV2(clock_domain="cam_clock", time_convention="mid_exposure"))
    m.add_camera(
        CameraV2(
            camera_id=1,
            width=640,
            height=480,
            intrinsics_kind="parametric",
            model="PINHOLE",
            params=(500.0, 500.0, 320.0, 240.0),
        )
    )
    m.add_image(
        ImageV2(
            image_id=1,
            camera_id=1,
            name="f0.jpg",
            registered=True,
            qvec=(1.0, 0.0, 0.0, 0.0),
            tvec=(0.0, 0.0, 0.0),
            time_ns=1_000_000_000,
        )
    )
    # Track 10: 4 timed points with a large occlusion gap between t=1.01s and t=2.00s,
    # added deliberately out of chronological order, plus 1 untimed point (must be skipped)
    # and 1 missing point3d_id (9999, must be counted and skipped).
    # Normal step = 10 ms (10_000_000 ns); occlusion jump = 990 ms >> 3 * 10 ms.
    pts_t10 = [
        (102, (0.2, 0.0, 1.0), (200, 100, 50), 1_010_000_000),
        (101, (0.0, 0.0, 1.0), (200, 100, 50), 1_000_000_000),
        (104, (1.2, 0.0, 1.0), (200, 100, 50), 2_010_000_000),
        (103, (1.0, 0.0, 1.0), (200, 100, 50), 2_000_000_000),
        (105, (9.0, 9.0, 9.0), (200, 100, 50), None),
    ]
    for pid, xyz, rgb, t_ns in pts_t10:
        m.add_point3d(
            Point3DV2(point3d_id=pid, xyz=xyz, rgb=rgb, error=0.1, time_ns=t_ns, track_id=10)
        )
    m.tracks[10] = TrackV2(track_id=10, point3d_ids=(102, 101, 104, 103, 105, 9999))

    # Track 20: 4 contiguous points with 10 ms spacing
    for i in range(4):
        pid = 201 + i
        m.add_point3d(
            Point3DV2(
                point3d_id=pid,
                xyz=(0.0, float(i), 2.0),
                rgb=(10, 200, 30),
                error=0.1,
                time_ns=1_000_000_000 + i * 10_000_000,
                track_id=20,
            )
        )
    # Track 30: 4 contiguous points with 10 ms spacing
    for i in range(4):
        pid = 301 + i
        m.add_point3d(
            Point3DV2(
                point3d_id=pid,
                xyz=(2.0, float(i), 2.0),
                rgb=(30, 40, 220),
                error=0.1,
                time_ns=1_000_000_000 + i * 10_000_000,
                track_id=30,
            )
        )
    write_v2_model(root, m, validate=False)

    res = preview.preview_tracks(root, budget=1000)
    assert res.total_tracks == 3
    assert res.shown_tracks == 3
    assert res.sampled is False
    assert res.broken_gap_count == 1
    assert res.missing_point_refs == 1
    assert res.untimed_points_skipped == 1
    assert res.segment_run_count == 4  # Track 10 split into 2 runs, Track 20 (1), Track 30 (1)
    assert res.shown_vertices == 12

    decoded = _parse_tracks_preview_bin(res.files["tracks_preview.bin"])
    assert decoded["broken_gap_count"] == 1
    assert decoded["total_tracks"] == 3
    assert decoded["shown_tracks"] == 3
    assert decoded["shown_vertices"] == 12
    t10_runs = [r for r in decoded["runs"] if r["track_id"] == 10]
    assert len(t10_runs) == 2
    assert [v[3] for v in t10_runs[0]["verts"]] == [1_000_000_000, 1_010_000_000]
    assert [v[3] for v in t10_runs[1]["verts"]] == [2_000_000_000, 2_010_000_000]
    # Verify chronological ordering and no cross-track contamination in every run
    for run in decoded["runs"]:
        ts = [v[3] for v in run["verts"]]
        assert ts == sorted(ts)

    # Whole-track budget sampling: budget=6 can fit at most 1 of the 3 tracks (4 verts each)
    sampled_res = preview.preview_tracks(root, budget=6, seed=7)
    assert sampled_res.sampled is True
    assert sampled_res.shown_tracks == 1
    assert sampled_res.shown_vertices == 4
    # Deterministic with same seed
    sampled_res2 = preview.preview_tracks(root, budget=6, seed=7)
    assert sampled_res2.files["tracks_preview.bin"] == sampled_res.files["tracks_preview.bin"]

    # preview_files(..., part="tracks") delegates cleanly
    pf = preview.preview_files(root, part="tracks", budget=1000)
    assert pf.total == 3
    assert pf.shown == 3
    assert pf.files["tracks_preview.bin"] == res.files["tracks_preview.bin"]

    # Legacy v1 and 0-track unposed v2 must safely return 0 tracks without error
    v1 = _make_legacy_v1(tmp_path / "v1_no_tracks")
    v1_res = preview.preview_tracks(v1)
    assert v1_res.total_tracks == 0
    assert v1_res.segment_run_count == 0
    assert _parse_tracks_preview_bin(v1_res.files["tracks_preview.bin"])["runs"] == []

    unposed = _make_unposed_v2(tmp_path / "v2_no_tracks")
    unposed_res = preview.preview_tracks(unposed)
    assert unposed_res.total_tracks == 0
    assert unposed_res.segment_run_count == 0
