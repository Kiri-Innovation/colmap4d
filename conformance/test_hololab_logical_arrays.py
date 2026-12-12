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


def _make_rig_model(
    root: Path,
    *,
    tracked: bool = False,
    rgba: bool = False,
    simulation: bool = False,
    include_image_ids: bool = False,
    omit_points_t: bool = False,
    omit_rig_groups: bool = False,
    culled_ranges: bool = False,
):
    from fractions import Fraction

    from PIL import Image

    sparse = root / "sparse/0"
    sparse.mkdir(parents=True)
    (root / "images").mkdir()
    cameras = {
        1: colmap_io.Camera(1, "PINHOLE", 4, 4, [4.0, 4.0, 2.0, 2.0]),
        2: colmap_io.Camera(2, "PINHOLE", 4, 4, [5.0, 5.0, 2.0, 2.0]),
    }
    colmap_io.write_cameras_bin(sparse / "cameras.bin", cameras)
    poses, img_times, points, pt_times = {}, {}, {}, {}
    rig_groups = []
    ext = "png" if rgba else "jpg"
    next_iid = 1
    next_pid = 1
    # 3 rig groups: group 0 (2 points), group 1 (0 points), group 2 (2 points)
    for g in range(3):
        base_t = 1795750274400000000 + g * 33_333_333
        g_iids = []
        g_times = {}
        members = []
        for pos in range(2):
            iid = next_iid
            next_iid += 1
            g_iids.append(iid)
            t = base_t if simulation else base_t + pos * 7_500_000 + g * 111
            g_times[iid] = t
            img_times[iid] = t
            name = f"{g:08d}/cam{pos:04d}.{ext}"
            p = root / "images" / name
            p.parent.mkdir(parents=True, exist_ok=True)
            if rgba:
                color = (10 + g * 40, 20 + pos * 50, 30, 100 + g * 30 + pos * 10)
                Image.new("RGBA", (4, 4), color).save(p)
            else:
                Image.new("RGB", (4, 4), (10 + g * 40, 20 + pos * 50, 30)).save(p)
            members.append(
                {
                    "position": pos,
                    "image_id": pos + 1,
                    "alias": f"cam{pos}",
                    "capId": f"dev-{pos}",
                }
            )
            poses[iid] = colmap_io.Image(
                iid, name, pos + 1, [1.0, 0.0, 0.0, 0.0], [float(g), float(pos), 0.0], [], []
            )
        pt_t = base_t if simulation else round(Fraction(sum(g_times.values()), len(g_times)))
        if g == 1:
            row = {
                "group": g,
                "grid_index": g * 2,
                "first_point_id": None,
                "points": 0,
                "point_time_ns": pt_t,
                "input_observations_checked": tracked,
                "rig_members": members,
            }
            if include_image_ids:
                row["image_ids"] = g_iids
            rig_groups.append(row)
            continue

        orig_start = next_pid
        orig_end = next_pid + (3 if culled_ranges else 2)
        group_pids = [orig_start, orig_start + 2] if culled_ranges else [orig_start, orig_start + 1]
        next_pid = orig_end
        for local_idx, pid in enumerate(group_pids):
            if tracked:
                xys_a = poses[g_iids[0]].xys
                ids_a = poses[g_iids[0]].point3D_ids
                obs_idx_a = len(xys_a)
                xys_a.append((1.0 + local_idx, 1.5))
                ids_a.append(pid)
                xys_b = poses[g_iids[1]].xys
                ids_b = poses[g_iids[1]].point3D_ids
                obs_idx_b = len(xys_b)
                xys_b.append((2.0 + local_idx, 2.5))
                ids_b.append(pid)
                track = [(g_iids[0], obs_idx_a), (g_iids[1], obs_idx_b)]
                err = 0.25
            else:
                track = []
                err = -1.0
            points[pid] = colmap_io.Point3D(
                pid, [float(g), float(local_idx), 3.0], [100, 150, 200], err, track
            )
            pt_times[pid] = pt_t
        if tracked:
            # Also add an unmatched 2D keypoint to verify preservation
            poses[g_iids[0]].xys.append((0.5, 0.5))
            poses[g_iids[0]].point3D_ids.append(colmap_io.INVALID_POINT3D_ID)
        row = {
            "group": g,
            "grid_index": g * 2,
            "first_point_id": group_pids[0],
            "points": len(group_pids),
            "point_time_ns": pt_t,
            "input_observations_checked": tracked,
            "rig_members": members,
        }
        if culled_ranges:
            row["point_id_range"] = [orig_start, orig_end]
        if include_image_ids:
            row["image_ids"] = g_iids
        rig_groups.append(row)

    colmap_io.write_images_bin(sparse / "images.bin", poses)
    colmap_io.write_points3D_bin(sparse / "points3D.bin", points)
    sidecar.write_times_bin(sparse / "times.bin", img_times)
    if not omit_points_t:
        sidecar.write_points_t_bin(sparse / "points_t.bin", pt_times)
    meta = {
        "colmap4d_spec": "1.0",
        "time_unit": "ns",
        "time_convention": "simulation_frame" if simulation else "mid_exposure",
        "clock_domain": (
            "synthetic_deterministic_cfr" if simulation else "hololab_clocksync_server_epoch"
        ),
        "devices": {
            f"dev-{pos}": {
                "alias": f"cam{pos}",
                "position": pos,
                "calibration_image_id": pos + 1,
                "camera_ids": [pos + 1],
            }
            for pos in range(2)
        },
        "initialization_point_time": (
            {"group_provenance": "rig_groups.json", "source": "synchronized_frame_ns"}
            if simulation
            else {
                "group_provenance": "rig_groups.json",
                "source": "group_mean_image_mid_exposure",
                "rounding": "nearest_ns_ties_to_even",
            }
        ),
    }
    sidecar.write_time_meta(sparse / "time_meta.json", meta)
    if not omit_rig_groups:
        (root / "rig_groups.json").write_text(json.dumps(rig_groups, indent=2) + "\n")
    return poses, img_times, points, pt_times, rig_groups


@pytest.mark.parametrize(
    ("tracked", "rgba", "simulation", "culled_ranges"),
    [
        (False, False, False, False),  # physical RoMa RGB
        (False, True, False, False),  # physical RoMa RGBA alpha
        (True, True, False, False),  # physical tracked RGBA
        (False, False, True, False),  # simulation synchronized
        (False, True, False, True),  # alpha-culled disjoint ranges
    ],
)
def test_rig_group_index_slice_chain_preserves_exact_semantics(
    tmp_path, codecs, tracked, rgba, simulation, culled_ranges
):
    model, _ = codecs
    src = tmp_path / "rig"
    poses, img_times, points, pt_times, _ = _make_rig_model(
        src, tracked=tracked, rgba=rgba, simulation=simulation, culled_ranges=culled_ranges
    )
    scene = model.RigGroupScene.read(src, spec=None, io=None)
    assert len(scene) == 3

    # Index first (has points), middle (0 points), last (has points)
    for pos, expected_pts in ((0, 2), (1, 0), (2, 2)):
        item = scene.at(pos)
        assert len(item) == 1
        item.validate(spec=None)
        dst = tmp_path / f"item_{pos}"
        item.write(dst, spec=None, io=None)
        sp = dst / "sparse/0"
        out_cams = colmap_io.read_cameras_bin(sp / "cameras.bin")
        out_imgs = colmap_io.read_images_bin(sp / "images.bin")
        out_times = sidecar.read_times_bin(sp / "times.bin")
        out_pts = colmap_io.read_points3D_bin(sp / "points3D.bin")
        out_pt_t = sidecar.read_points_t_bin(sp / "points_t.bin")
        assert set(out_cams) == {1, 2}
        expected_iids = {pos * 2 + 1, pos * 2 + 2}
        assert set(out_imgs) == expected_iids
        assert out_times == {i: img_times[i] for i in expected_iids}
        if not simulation:
            assert len(set(out_times.values())) == 2  # distinct exposures preserved!
        assert len(out_pts) == expected_pts
        for pid, pt in out_pts.items():
            assert out_pt_t[pid] == pt_times[pid]
            assert pt.track == points[pid].track
        for iid in expected_iids:
            assert out_imgs[iid].xys == poses[iid].xys
            assert out_imgs[iid].point3D_ids == poses[iid].point3D_ids
            assert (dst / "images" / poses[iid].name).read_bytes() == (
                src / "images" / poses[iid].name
            ).read_bytes()
        assert (sp / "time_meta.json").read_bytes() == (
            src / "sparse/0/time_meta.json"
        ).read_bytes()
        # Re-read standalone item and chain array-length / at(0)
        reread = model.RigGroupScene.read(dst, spec=None, io=None)
        assert len(reread) == 1
        reread.at(0).validate(spec=None)

    # Slice with step=2 -> groups 0 and 2, then chain get-index(1) -> group 2
    sliced = scene.select(range(0, 3, 2))
    assert len(sliced) == 2
    sliced.validate(spec=None)
    slice_dst = tmp_path / "sliced"
    sliced.write(slice_dst, spec=None, io=None)
    reread_slice = model.RigGroupScene.read(slice_dst, spec=None, io=None)
    assert len(reread_slice) == 2
    chained = reread_slice.at(1)
    chain_dst = tmp_path / "chained"
    chained.validate(spec=None)
    chained.write(chain_dst, spec=None, io=None)
    assert sidecar.read_times_bin(chain_dst / "sparse/0/times.bin") == {
        5: img_times[5],
        6: img_times[6],
    }
    with pytest.raises(ValueError, match="empty rig group"):
        scene.select(range(3, 3)).validate(spec=None)


def test_rig_group_rejects_missing_grouping_or_points_t(tmp_path, codecs):
    model, _ = codecs
    no_rg = tmp_path / "no_rg"
    _make_rig_model(no_rg, omit_rig_groups=True)
    with pytest.raises(ValueError, match="rig_groups.json"):
        model.RigGroupScene.read(no_rg, spec=None, io=None)

    no_pt = tmp_path / "no_pt"
    _make_rig_model(no_pt, omit_points_t=True)
    with pytest.raises(ValueError, match="points_t.bin"):
        model.RigGroupScene.read(no_pt, spec=None, io=None)
