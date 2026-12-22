"""Tests for colmap4d.preview v2 support, canonical colmap4d@0.4.0 summary/codec, and v1->v2 converter."""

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
