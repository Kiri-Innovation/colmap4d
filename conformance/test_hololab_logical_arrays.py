"""The optional HoloLab integration preserves COLMAP4D data across selection."""

import importlib
import json
from pathlib import Path

import pytest

from colmap4d import colmap_io, sidecar


@pytest.fixture
def codecs(monkeypatch):
    pytest.importorskip("hololab.array_values")
    root = Path(__file__).resolve().parents[1] / "integrations/hololab/types"
    for folder in root.iterdir():
        monkeypatch.syspath_prepend(str(folder))
    return (
        importlib.import_module("colmap4d_codec"),
        importlib.import_module("colmap4d_cams_codec"),
    )


def test_exposure_subset_preserves_tracks_pixels_and_identity(tmp_path, codecs):
    from PIL import Image

    model, _ = codecs
    root = tmp_path / "model"
    sparse = root / "sparse/0"
    sparse.mkdir(parents=True)
    (root / "images").mkdir()
    cameras = {i: colmap_io.Camera(i, "PINHOLE", 4, 4, [4, 4, 2, 2]) for i in (1, 2)}
    times = {1: 10**18 + 1, 2: 10**18, 3: 10**18}
    poses, points, point_times = {}, {}, {}
    for iid, time in times.items():
        name = f"{iid}.png"
        poses[iid] = colmap_io.Image(
            iid, name, 1 + iid % 2, [1, 0, 0, 0], [iid, 0, 0], [(1.0, 1.0)], [iid * 10]
        )
        points[iid * 10] = colmap_io.Point3D(iid * 10, [iid, 0, 2], [255, 0, 0], 0, [(iid, 0)])
        point_times[iid * 10] = time
        Image.new("RGBA", (4, 4), (255, 0, 0, iid * 31)).save(root / "images" / name)
    colmap_io.write_cameras_bin(sparse / "cameras.bin", cameras)
    colmap_io.write_images_bin(sparse / "images.bin", poses)
    colmap_io.write_points3D_bin(sparse / "points3D.bin", points)
    sidecar.write_times_bin(sparse / "times.bin", times)
    sidecar.write_points_t_bin(sparse / "points_t.bin", point_times)
    metadata = {
        "colmap4d_spec": "1.0",
        "time_unit": "ns",
        "time_convention": "mid_exposure",
        "clock_domain": "test",
    }
    sidecar.write_time_meta(sparse / "time_meta.json", metadata)

    scene = model.TimedScene.read(root, spec=None, io=None)
    assert len(scene) == 2
    value = scene.at(0)
    assert set(frame.pose.id for frame in value.frames) == {2, 3}
    dst = tmp_path / "first"
    value.write(dst, spec=None, io=None)
    reduced = dst / "sparse/0"
    assert sidecar.read_times_bin(reduced / "times.bin") == {2: times[2], 3: times[3]}
    assert sidecar.read_points_t_bin(reduced / "points_t.bin") == {20: times[2], 30: times[3]}
    assert (reduced / "time_meta.json").read_bytes() == (sparse / "time_meta.json").read_bytes()
    assert (dst / "images/2.png").read_bytes() == (root / "images/2.png").read_bytes()
    receipt = json.loads((dst / ".exposure-groups.json").read_bytes())
    assert receipt["groups"] == [{"position": 0, "timestamp_ns": times[2], "image_ids": [2, 3]}]
    assert len(model.TimedScene.read(dst, spec=None, io=None)) == 1
    with pytest.raises(ValueError, match="empty exposure"):
        scene.select(range(2, 2)).validate(spec=None)


def test_camera_ties_slice_and_standalone_leaf(tmp_path, codecs):
    _, codec = codecs
    camera = colmap_io.Camera(9, "PINHOLE", 4, 4, [4, 4, 2, 2])
    times = {7: 1, 2: 1, 4: 0}
    poses = {i: colmap_io.Image(i, f"{i}.png", 9, [1, 0, 0, 0], [i, 0, 0], [], []) for i in times}
    value = codec.Cameras({9: camera}, poses, times, "test")
    value.validate(spec=None)
    assert value.ordered_ids == (4, 2, 7)
    item = value.at(1)
    item.validate(spec=None)
    dst = tmp_path / "camera.json"
    item.write(dst, spec=None, io=None)
    assert json.loads(dst.read_bytes())["tvec"] == [2, 0, 0]
    subset = value.select(range(0, 3, 2))
    dst = tmp_path / "subset"
    subset.write(dst, spec=None, io=None)
    restored = codec.Cameras.read(dst, spec=None, io=None)
    restored.validate(spec=None)
    assert restored.ordered_ids == (4, 7)
    assert restored.times == {4: 0, 7: 1}
