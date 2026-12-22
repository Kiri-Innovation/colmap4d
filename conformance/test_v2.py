"""Comprehensive conformance tests for ``colmap4d.v2``."""

from __future__ import annotations

import builtins
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

import colmap4d
from colmap4d import point_map, ray_depth, v2, validate
from colmap4d.v2 import (
    FORMAT_NAME,
    FORMAT_VERSION,
    CameraV2,
    ExtensionTypeMismatchError,
    FormatMismatchError,
    ImageV2,
    LegacyDirectoryOverwriteError,
    ManifestV2,
    ModelV2,
    ObservationRef,
    Point2DV2,
    Point3DV2,
    UnregisteredFieldError,
    crop_v2_model,
    import_from_colmap,
    import_from_v1,
    is_v2_model_dir,
    load_field_registry,
    merge_v2_models,
    open_v2_table,
    read_table_file,
    read_table_header,
    read_v2_model,
    read_v2_track_points,
    renumber_v2_model,
    strip_point_maps,
    validate_v2_dir,
    validate_v2_model,
    write_v2_model,
)
from colmap4d.v2.binary import _EXT_ITEM_HEAD, _FILE_HEADER, _INDEX_ENTRY, _U16

GOLDEN = Path(__file__).parent / "golden"
MIN_SCENE = GOLDEN / "minimal_scene" / "sparse"
MIN_SCENE_BIN = GOLDEN / "minimal_scene_bin" / "sparse"
PLAIN_COLMAP = GOLDEN / "plain_colmap" / "sparse"
EXAMPLE_SCRIPT = Path(__file__).parent.parent / "scripts" / "colmap4d_v2_example.py"


def _simple_model(
    *,
    clock_domain: str | None = "utc_ntp",
    time_convention: str | None = "mid_exposure",
) -> ModelV2:
    m = ModelV2(
        manifest=ManifestV2(
            clock_domain=clock_domain,
            time_convention=time_convention,
            length_unit="meter",
            meters_per_unit=1.0,
        )
    )
    m.add_camera(
        CameraV2(
            camera_id=10,
            width=640,
            height=480,
            intrinsics_kind="parametric",
            model="PINHOLE",
            params=(500.0, 500.0, 320.0, 240.0),
        )
    )
    m.add_camera(
        CameraV2(
            camera_id=20,
            width=512,
            height=288,
            intrinsics_kind="ray_grid",
            ray_grid_id="cam_20_rays",
        )
    )
    return m


# --------------------------------------------------------------------------- #
# 1. Version sync, built-in fields.json registry, and zero-dep core
# --------------------------------------------------------------------------- #
def test_version_and_builtin_registry():
    root = Path(__file__).parent.parent
    assert colmap4d.__version__ == "2.0.0.dev0"
    assert 'version = "2.0.0.dev0"' in (root / "pyproject.toml").read_text(encoding="utf-8")
    assert "version: 2.0.0.dev0" in (root / "CITATION.cff").read_text(encoding="utf-8")
    reg = load_field_registry()
    img_fields = reg.table_fields("images")
    p3d_fields = reg.table_fields("points3D")
    assert img_fields["source_observation_id"].type_name == "string"
    assert img_fields["dynamic_mask_path"].type_name == "string"
    assert img_fields["dynamic_mask_path"].path_kind == "relative_posix"
    assert p3d_fields["velocity"].type_name == "float32[3]"
    assert p3d_fields["velocity"].frame == "colmap_world"
    assert p3d_fields["velocity"].unit == "m/s"

    # Writing unregistered field raises UnregisteredFieldError
    with pytest.raises(UnregisteredFieldError):
        Point3DV2(point3d_id=1, xyz=(0.0, 0.0, 1.0), extensions={"unknown_conf": 0.9})

    # Wrong type on registered field raises ExtensionTypeMismatchError
    with pytest.raises(ExtensionTypeMismatchError):
        Point3DV2(point3d_id=1, xyz=(0.0, 0.0, 1.0), extensions={"velocity": (1.0, 2.0)})
    with pytest.raises(ExtensionTypeMismatchError):
        Point3DV2(
            point3d_id=1, xyz=(0.0, 0.0, 1.0), extensions={"velocity": (1.0, float("nan"), 0.0)}
        )
    with pytest.raises(ExtensionTypeMismatchError):
        ImageV2(
            image_id=1,
            camera_id=10,
            name="a.png",
            registered=False,
            extensions={"dynamic_mask_path": "../escape.npy"},
        )


def test_v2_core_runs_without_numpy(tmp_path, monkeypatch):
    m = _simple_model()
    m.add_image(
        ImageV2(
            image_id=100,
            camera_id=10,
            name="f0.png",
            registered=True,
            qvec=(1.0, 0.0, 0.0, 0.0),
            tvec=(0.0, 0.0, 0.0),
            time_ns=0,
            extensions={"source_observation_id": "cam10_f0"},
        )
    )
    m.create_point3d_from_image(
        point3d_id=5000,
        xyz=(1.0, 2.0, 3.0),
        rgb=(10, 20, 30),
        target_image_id=100,
        track_id=700,
        uv=(100.25, 200.75),
        extensions={"velocity": (0.1, -0.2, 0.3)},
    )
    out = tmp_path / "v2_nodep"
    write_v2_model(out, m)

    real_import = builtins.__import__

    def _block_numpy(name, *args, **kwargs):
        if name == "numpy" or name.startswith("numpy."):
            raise ImportError("blocked numpy")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_numpy)
    loaded = read_v2_model(out)
    assert loaded.points3D[5000].time_ns == 0
    assert "dynamic_mask_path" not in loaded.images[100].extensions  # missing NOT filled
    assert validate_v2_dir(out) == []


# --------------------------------------------------------------------------- #
# 2. Anti-misread & anti-overwrite guards against legacy COLMAP / v1 dirs
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("legacy_dir", [MIN_SCENE, MIN_SCENE_BIN, PLAIN_COLMAP])
def test_v2_refuses_to_misread_or_overwrite_legacy_dirs(tmp_path, legacy_dir):
    assert not is_v2_model_dir(legacy_dir)
    with pytest.raises(FormatMismatchError):
        read_v2_model(legacy_dir)
    with pytest.raises(FormatMismatchError):
        open_v2_table(legacy_dir, "cameras")

    dst = tmp_path / "legacy_copy"
    shutil.copytree(legacy_dir, dst)
    before = {p.name: p.read_bytes() for p in dst.iterdir() if p.is_file()}
    m = _simple_model()
    with pytest.raises(LegacyDirectoryOverwriteError):
        write_v2_model(dst, m, overwrite=True)
    after = {p.name: p.read_bytes() for p in dst.iterdir() if p.is_file()}
    assert before == after


def test_v2_overwrite_flag_behavior(tmp_path):
    m = _simple_model()
    out = tmp_path / "model"
    write_v2_model(out, m)
    assert is_v2_model_dir(out)
    with pytest.raises(FileExistsError):
        write_v2_model(out, m, overwrite=False)
    write_v2_model(out, m, overwrite=True)


# --------------------------------------------------------------------------- #
# 3. Unregistered images, extreme int64 times, missing vs 0, ties & gaps
# --------------------------------------------------------------------------- #
def test_unregistered_images_extreme_times_ties_gaps_and_missing_fields(tmp_path):
    m = _simple_model()
    # Unregistered image with NO pose and NO timestamp
    m.add_image(
        ImageV2(
            image_id=5,
            camera_id=10,
            name="unreg.png",
            registered=False,
            qvec=None,
            tvec=None,
            time_ns=None,
            points2D=[Point2DV2(12.5, 34.75, None)],
        )
    )
    # Registered images at extreme int64 boundaries and explicit 0 ns
    t_min = -(1 << 63)
    t_max = (1 << 63) - 1
    m.add_image(
        ImageV2(
            image_id=15,
            camera_id=10,
            name="t_min.png",
            registered=True,
            qvec=(1.0, 0.0, 0.0, 0.0),
            tvec=(0.0, 0.0, 0.0),
            time_ns=t_min,
        )
    )
    m.add_image(
        ImageV2(
            image_id=25,
            camera_id=10,
            name="t_zero.png",
            registered=True,
            qvec=(1.0, 0.0, 0.0, 0.0),
            tvec=(1.0, 0.0, 0.0),
            time_ns=0,
        )
    )
    m.add_image(
        ImageV2(
            image_id=35,
            camera_id=20,
            name="t_max.png",
            registered=True,
            qvec=(1.0, 0.0, 0.0, 0.0),
            tvec=(2.0, 0.0, 0.0),
            time_ns=t_max,
            ray_grid_id="img_35_rays",
        )
    )

    # Track 900: t_min -> 0 -> 0 (equal timestamp tie!) -> [gap] -> t_max -> None (untimed)
    # Include a point with ZERO 2D observations (occluded/lifted point)
    m.create_point3d_from_image(
        point3d_id=101, xyz=(0.0, 0.0, 1.0), target_image_id=15, track_id=900, uv=(10.5, 20.5)
    )
    m.create_point3d_from_image(
        point3d_id=102, xyz=(0.1, 0.0, 1.0), target_image_id=25, track_id=900, uv=(11.5, 20.5)
    )
    # Equal timestamp (t=0) and zero 2D observations!
    m.add_point3d(Point3DV2(point3d_id=103, xyz=(0.2, 0.0, 1.0), time_ns=0, track_id=900))
    m.create_point3d_from_image(
        point3d_id=104, xyz=(0.5, 0.0, 1.0), target_image_id=35, track_id=900
    )
    # Untimed member in track (time_ns=None, MUST NOT become 0!)
    m.add_point3d(Point3DV2(point3d_id=105, xyz=(0.6, 0.0, 1.0), time_ns=None, track_id=900))
    # Standalone point with track_id=None, no observations, no velocity extension
    m.add_point3d(Point3DV2(point3d_id=200, xyz=(9.0, 8.0, 7.0), time_ns=None, track_id=None))

    assert m.tracks[900].point3d_ids == [101, 102, 103, 104, 105]
    assert m.t0_ns() == t_min
    assert m.rebase_time_seconds_f32(None) is None

    out = tmp_path / "extreme"
    write_v2_model(out, m)
    assert validate_v2_dir(out) == []

    loaded = read_v2_model(out)
    assert loaded.images[5].registered is False
    assert loaded.images[5].has_pose is False
    assert loaded.images[5].time_ns is None
    assert loaded.images[15].time_ns == t_min
    assert loaded.images[25].time_ns == 0
    assert loaded.images[35].time_ns == t_max
    assert loaded.points3D[103].observations == []
    assert loaded.points3D[103].time_ns == 0
    assert loaded.points3D[105].time_ns is None
    assert loaded.points3D[200].track_id is None
    assert "velocity" not in loaded.points3D[200].extensions  # missing NOT filled
    assert loaded.tracks[900].point3d_ids == [101, 102, 103, 104, 105]


# --------------------------------------------------------------------------- #
# 4. Bidirectional reciprocity mutations & strict validator checks
# --------------------------------------------------------------------------- #
def test_reciprocity_mutations_and_violation_detection(tmp_path):
    m = _simple_model()
    m.add_image(
        ImageV2(
            image_id=1,
            camera_id=10,
            name="a.png",
            registered=True,
            qvec=(1.0, 0.0, 0.0, 0.0),
            tvec=(0.0, 0.0, 0.0),
            time_ns=100,
        )
    )
    m.add_image(
        ImageV2(
            image_id=2,
            camera_id=10,
            name="b.png",
            registered=True,
            qvec=(1.0, 0.0, 0.0, 0.0),
            tvec=(0.5, 0.0, 0.0),
            time_ns=200,
        )
    )
    p1 = m.create_point3d_from_image(
        point3d_id=10, xyz=(0.0, 0.0, 2.0), target_image_id=1, track_id=1, uv=(5.5, 6.5)
    )
    p2 = m.create_point3d_from_image(
        point3d_id=20, xyz=(0.1, 0.0, 2.0), target_image_id=2, track_id=1, uv=(7.5, 8.5)
    )
    idx_extra = m.add_point2d(2, 9.25, 10.75)
    m.link_observation(2, idx_extra, p1.point3d_id)
    assert ObservationRef(2, idx_extra) in m.points3D[10].observations
    m.unlink_observation(2, idx_extra)
    assert ObservationRef(2, idx_extra) not in m.points3D[10].observations

    # Updating Point3D time automatically re-sorts parent Track!
    m.set_point3d_time(p1.point3d_id, 500)
    assert m.tracks[1].point3d_ids == [20, 10]
    assert validate_v2_model(m) == []

    # Removing image 1 detaches inverse observation on p1 cleanly
    m.remove_image(1)
    assert m.points3D[10].observations == []
    assert validate_v2_model(m) == []

    # Unassign & reassign track
    m.unassign_point_from_track(p2.point3d_id)
    assert m.points3D[20].track_id is None and m.tracks[1].point3d_ids == [10]
    m.assign_point_to_track(p2.point3d_id, 1)
    assert m.tracks[1].point3d_ids == [20, 10]
    assert validate_v2_model(m) == []

    # Inject reciprocity violations and confirm strict validator + writer catch every one
    m.tracks[1].point3d_ids = [10, 20]  # wrong time order (500 before 200)
    assert any(p.code == "v2.track_time_order" for p in validate_v2_model(m))
    with pytest.raises(ValueError, match="invalid colmap4d.v2 model"):
        write_v2_model(tmp_path / "bad_order", m)
    m.tracks[1].point3d_ids = [20, 10]

    # Break Point3D <-> Track reciprocity
    m.points3D[20].track_id = None
    codes = {p.code for p in validate_v2_model(m)}
    assert "v2.track_reciprocity_mismatch" in codes
    m.points3D[20].track_id = 1

    # Break Point2D <-> Point3D reciprocity
    m.images[2].points2D[0].point3d_id = None
    codes = {p.code for p in validate_v2_model(m)}
    assert "v2.obs_reciprocity_missing_forward" in codes


# --------------------------------------------------------------------------- #
# 5. Unknown embedded extensions (skip on read, drop on rewrite) + type mismatch
# --------------------------------------------------------------------------- #
def _build_raw_v2_table_with_custom_extensions(
    path: Path,
    table: str,
    ext_schema: list[dict],
    records_core_and_exts: list[tuple[int, bytes, list[tuple[int, bytes]]]],
) -> None:
    schema_obj = {
        "format": FORMAT_NAME,
        "format_version": FORMAT_VERSION,
        "table": table,
        "id_type": "uint64",
        "index_entry_bytes": _INDEX_ENTRY.size,
        "extensions": ext_schema,
    }
    schema_bytes = json.dumps(schema_obj, separators=(",", ":")).encode("utf-8")
    schema_offset = _FILE_HEADER.size
    schema_pad = (-(schema_offset + len(schema_bytes))) % 8
    index_offset = schema_offset + len(schema_bytes) + schema_pad
    payload_offset = index_offset + len(records_core_and_exts) * _INDEX_ENTRY.size

    idx_buf = bytearray()
    pay_buf = bytearray()
    cur = payload_offset
    for rid, core_bytes, ext_items in records_core_and_exts:
        ext_buf = bytearray(_U16.pack(len(ext_items)))
        for fid, vbytes in ext_items:
            ext_buf += _EXT_ITEM_HEAD.pack(fid, len(vbytes))
            ext_buf += vbytes
        rec = core_bytes + bytes(ext_buf)
        idx_buf += _INDEX_ENTRY.pack(rid, cur, len(rec))
        pay_buf += rec
        cur += len(rec)

    head = _FILE_HEADER.pack(
        v2.TABLE_MAGICS[table],
        FORMAT_VERSION,
        0,
        _FILE_HEADER.size,
        len(records_core_and_exts),
        schema_offset,
        len(schema_bytes),
        index_offset,
        payload_offset,
        cur,
    )
    path.write_bytes(head + schema_bytes + (b"\x00" * schema_pad) + bytes(idx_buf) + bytes(pay_buf))


def test_unknown_extension_skipped_and_dropped_on_rewrite_and_type_mismatch_errors(tmp_path):
    # Craft points3D.bin with BOTH registered 'velocity' (float32[3]) and unregistered 'future_tag'
    core = struct.pack("<QdddBBBdBI", 77, 1.0, 2.0, 3.0, 10, 20, 30, 0.0, 0, 0)
    vel_bytes = struct.pack("<3f", 1.5, -2.5, 3.5)
    unk_bytes = b"hello_future"
    p_unk = tmp_path / "points3D_unk.bin"
    _build_raw_v2_table_with_custom_extensions(
        p_unk,
        "points3D",
        [
            {"field_id": 0, "name": "velocity", "type": "float32[3]"},
            {"field_id": 1, "name": "future_tag", "type": "string"},
        ],
        [(77, core, [(0, vel_bytes), (1, unk_bytes)])],
    )

    hdr, recs = read_table_file(p_unk, "points3D")
    assert hdr.skipped_unregistered_fields == ("future_tag",)
    assert set(recs[77].extensions.keys()) == {"velocity"}
    assert recs[77].extensions["velocity"] == pytest.approx((1.5, -2.5, 3.5))

    # Rewrite into a full v2 model -> unregistered field is dropped cleanly
    m = _simple_model()
    m.add_point3d(recs[77])
    out_dir = tmp_path / "rewritten"
    write_v2_model(out_dir, m)
    hdr_rw = read_table_header(out_dir / "points3D.bin", "points3D")
    assert hdr_rw.skipped_unregistered_fields == ()
    assert [e.name for e in hdr_rw.extensions] == ["velocity"]

    # Craft points3D.bin where registered 'velocity' has WRONG schema type ('float64[3]')
    p_bad_schema = tmp_path / "points3D_bad_schema.bin"
    _build_raw_v2_table_with_custom_extensions(
        p_bad_schema,
        "points3D",
        [{"field_id": 0, "name": "velocity", "type": "float64[3]"}],
        [(77, core, [(0, struct.pack("<3d", 1.0, 2.0, 3.0))])],
    )
    with pytest.raises(ExtensionTypeMismatchError):
        read_table_file(p_bad_schema, "points3D")

    # Craft points3D.bin where registered 'velocity' has right schema type but WRONG byte length
    p_bad_len = tmp_path / "points3D_bad_len.bin"
    _build_raw_v2_table_with_custom_extensions(
        p_bad_len,
        "points3D",
        [{"field_id": 0, "name": "velocity", "type": "float32[3]"}],
        [(77, core, [(0, struct.pack("<2f", 1.0, 2.0))])],
    )
    with pytest.raises(ExtensionTypeMismatchError):
        read_table_file(p_bad_len, "points3D")


# --------------------------------------------------------------------------- #
# 6. Binary corruption & O(log N) random access verification
# --------------------------------------------------------------------------- #
def test_binary_corruptions_and_random_access(tmp_path):
    m = _simple_model()
    for i in range(1, 21):
        m.add_point3d(Point3DV2(point3d_id=i * 100, xyz=(float(i), 0.0, 1.0), time_ns=i * 1000))
    out = tmp_path / "corrupt_src"
    write_v2_model(out, m)

    p3d_path = out / "points3D.bin"
    good = p3d_path.read_bytes()

    # Random access returns exact single record & None for absent ID
    with open_v2_table(out, "points3D") as reader:
        assert len(reader) == 20
        assert reader.read_ids() == [i * 100 for i in range(1, 21)]
        pt = reader.get(1500)
        assert pt is not None and pt.xyz == (15.0, 0.0, 1.0)
        assert reader.get(1501) is None

    # Bad magic
    bad_magic = tmp_path / "bad_magic.bin"
    bad_magic.write_bytes(b"BADMAGIC" + good[8:])
    with pytest.raises(FormatMismatchError):
        read_table_header(bad_magic, "points3D")

    # Non-zero flags
    bad_flags = bytearray(good)
    struct.pack_into("<H", bad_flags, 10, 1)
    p_flags = tmp_path / "bad_flags.bin"
    p_flags.write_bytes(bytes(bad_flags))
    with pytest.raises(ValueError, match="flags"):
        read_table_header(p_flags, "points3D")

    # Truncated & trailing bytes
    p_trunc = tmp_path / "trunc.bin"
    p_trunc.write_bytes(good[:-1])
    with pytest.raises(ValueError, match="file size mismatch"):
        read_table_header(p_trunc, "points3D")

    p_trail = tmp_path / "trail.bin"
    p_trail.write_bytes(good + b"\x00")
    with pytest.raises(ValueError, match="file size mismatch"):
        read_table_header(p_trail, "points3D")

    # Non-ascending index IDs
    hdr = read_table_header(p3d_path, "points3D")
    bad_idx = bytearray(good)
    e0 = _INDEX_ENTRY.unpack_from(good, hdr.index_offset)
    e1 = _INDEX_ENTRY.unpack_from(good, hdr.index_offset + _INDEX_ENTRY.size)
    _INDEX_ENTRY.pack_into(bad_idx, hdr.index_offset, *e1)
    _INDEX_ENTRY.pack_into(bad_idx, hdr.index_offset + _INDEX_ENTRY.size, *e0)
    p_order = tmp_path / "bad_order.bin"
    p_order.write_bytes(bytes(bad_idx))
    with pytest.raises(ValueError, match="strictly ascending"):
        read_table_file(p_order, "points3D")


# --------------------------------------------------------------------------- #
# 7. Cross-segment merge, renumber, crop, and multi-cam 300-image roundtrip
#    with optional PointMap + RayGrid + PointMap stripping
# --------------------------------------------------------------------------- #
def _make_multicam_300_segment(
    *,
    frame_start: int = 0,
    num_frames: int = 30,
    num_cameras: int = 10,
    clock_domain: str = "utc_ntp",
) -> ModelV2:
    m = ModelV2(
        manifest=ManifestV2(
            clock_domain=clock_domain,
            time_convention="mid_exposure",
            length_unit="meter",
            meters_per_unit=1.0,
        )
    )
    for c in range(1, num_cameras + 1):
        cid = c * 100
        if c == num_cameras:
            m.add_camera(
                CameraV2(
                    camera_id=cid,
                    width=16,
                    height=12,
                    intrinsics_kind="ray_grid",
                    ray_grid_id=f"rg_cam_{cid}",
                )
            )
        else:
            m.add_camera(
                CameraV2(
                    camera_id=cid,
                    width=16,
                    height=12,
                    intrinsics_kind="parametric",
                    model="PINHOLE",
                    params=(20.0, 20.0, 8.0, 6.0),
                )
            )

    dt = 40_000_000
    iid = 1000
    frame_to_iids: dict[int, list[int]] = {}
    for f in range(frame_start, frame_start + num_frames):
        frame_to_iids[f] = []
        for c in range(1, num_cameras + 1):
            cid = c * 100
            m.add_image(
                ImageV2(
                    image_id=iid,
                    camera_id=cid,
                    name=f"c{c:02d}/f{f:04d}.png",
                    registered=True,
                    qvec=(1.0, 0.0, 0.0, 0.0),
                    tvec=(float(c) * 0.2, 0.0, 0.0),
                    time_ns=f * dt,
                    point_map_id=iid if (f == frame_start and c == 1) else None,
                    extensions={
                        "source_observation_id": f"c{c:02d}:f{f:04d}",
                        "dynamic_mask_path": f"masks/c{c:02d}_f{f:04d}.npy",
                    },
                )
            )
            frame_to_iids[f].append(iid)
            iid += 1

    pid = 10_000
    for trk_k in range(1, 16):
        tid = trk_k * 10
        for f in range(frame_start, frame_start + num_frames):
            if f == frame_start + 10:
                continue  # occlusion gap
            pt = m.create_point3d_from_image(
                point3d_id=pid,
                xyz=(float(trk_k) * 0.1, float(f) * 0.02, 3.0),
                rgb=(100, 120, 140),
                target_image_id=frame_to_iids[f][0],
                track_id=tid,
                uv=(4.5 + trk_k * 0.25, 5.5),
                extensions={"velocity": (0.0, 0.5, 0.0)},
            )
            m.add_point2d(frame_to_iids[f][1], 5.5 + trk_k * 0.25, 5.5, point3d_id=pt.point3d_id)
            pid += 1
    return m


def test_multicam_300_images_roundtrip_sidecars_strip_and_cross_segment_ops(tmp_path):
    np = pytest.importorskip("numpy")

    seg1 = _make_multicam_300_segment(frame_start=0)
    assert len(seg1.images) == 300
    assert len(seg1.cameras) == 10
    assert len(seg1.tracks) == 15

    seg1_dir = tmp_path / "seg1_v2"
    write_v2_model(seg1_dir, seg1)

    # Attach optional RayGrid (cam 1000) and unified PointMap (img 1000, independent time)
    dom = ray_depth.PixelDomain.identity(16, 12, pixel_convention="integer_center")
    ray_depth.write_ray_grid(
        seg1_dir,
        ray_grid_id="rg_cam_1000",
        binding=ray_depth.RayGridBinding(scope="camera", camera_id=1000),
        pixel_domain=dom,
        rays=np.zeros((12, 16, 2), dtype=np.float32),
        length_unit="meter",
    )
    point_map.write_unified_point_map(
        seg1_dir,
        image_id=1000,
        camera_id=100,
        pixel_domain=dom,
        depth=np.full((12, 16), 3.0, dtype=np.float32),
        rgb=np.full((12, 16, 3), 200, dtype=np.uint8),
        meters_per_unit=1.0,
        time_ns=20_000_000,
        clock_domain="utc_ntp",
        time_convention="window_center",
    )

    assert validate_v2_dir(seg1_dir, check_optional_sidecars=True) == []
    loaded = read_v2_model(seg1_dir)
    assert len(loaded.images) == 300
    assert loaded.images[1000].extensions["source_observation_id"] == "c01:f0000"
    assert loaded.images[1000].extensions["dynamic_mask_path"] == "masks/c01_f0000.npy"

    # Random-access single track directly from disk
    trk, pts = read_v2_track_points(seg1_dir, 10)
    assert len(pts) == 29  # 30 frames minus 1 occlusion gap
    assert all(pts[i].time_ns <= pts[i + 1].time_ns for i in range(len(pts) - 1))

    # Strip PointMap sidecars cleanly while preserving RayGrid & Point3D/Track
    stripped_dir = tmp_path / "seg1_stripped"
    strip_point_maps(seg1_dir, stripped_dir)
    assert not (stripped_dir / "point_maps.json").exists()
    assert (stripped_dir / "ray_grids.json").is_file()
    assert validate_v2_dir(stripped_dir, check_optional_sidecars=True) == []
    stripped_m = read_v2_model(stripped_dir)
    assert stripped_m.images[1000].point_map_id is None
    assert len(stripped_m.points3D) == len(seg1.points3D)

    # Cross-segment merge (5-frame overlap: frames 25..29) + track fusion + crop + renumber
    seg2 = _make_multicam_300_segment(frame_start=25)
    # Conflicting clock_domain merge rejected
    seg_bad_dom = _make_multicam_300_segment(frame_start=25, clock_domain="other_clock")
    with pytest.raises(ValueError, match="conflicting clock_domains"):
        merge_v2_models([seg1, seg_bad_dom])

    _, remaps = merge_v2_models([seg1, seg2], id_conflict="offset")
    seg2_t10 = remaps[1].tracks[10]
    merged, _ = merge_v2_models([seg1, seg2], id_conflict="offset", track_merges=[(10, seg2_t10)])
    assert len(merged.images) == 600
    assert len(merged.tracks) == 29  # 15 + 15 - 1 fused track
    assert validate_v2_model(merged) == []
    # Fused track 10 has equal-timestamp overlap points at frames 25..29 in non-decreasing order
    fused_times = [merged.points3D[pid].time_ns for pid in merged.tracks[10].point3d_ids]
    assert fused_times == sorted(fused_times)
    assert len(fused_times) == 58

    # Crop preserves non-contiguous IDs by default
    cropped = crop_v2_model(merged, time_range_ns=(0, 200_000_000))
    assert validate_v2_model(cropped) == []
    assert min(cropped.cameras) == 100  # non-contiguous ID preserved!
    assert min(cropped.images) == 1000

    # Explicit compact renumber works when requested
    compacted, cremap = renumber_v2_model(cropped, compact=True)
    assert validate_v2_model(compacted) == []
    assert sorted(compacted.cameras) == list(range(1, len(compacted.cameras) + 1))
    assert sorted(compacted.images) == list(range(1, len(compacted.images) + 1))
    assert len(cremap.points3D) == len(cropped.points3D)


# --------------------------------------------------------------------------- #
# 8. Legacy v1 / COLMAP importers & runnable example script
# --------------------------------------------------------------------------- #
def test_import_from_v1_and_plain_colmap(tmp_path):
    m_v1 = import_from_v1(MIN_SCENE)
    assert m_v1.manifest.clock_domain is not None
    assert validate_v2_model(m_v1) == []
    out_v1 = tmp_path / "from_v1"
    write_v2_model(out_v1, m_v1)
    assert validate_v2_dir(out_v1) == []

    m_bin = import_from_v1(MIN_SCENE_BIN, inherit_point_time_from_image=True)
    assert validate_v2_model(m_bin) == []
    assert all(pt.time_ns is not None for pt in m_bin.points3D.values() if pt.observations)

    m_plain = import_from_colmap(PLAIN_COLMAP)
    assert m_plain.t0_ns() is None
    assert validate_v2_model(m_plain) == []
    assert validate.exit_code(validate_v2_model(m_plain)) == 0


def test_v2_example_script_runs():
    proc = subprocess.run(
        [sys.executable, str(EXAMPLE_SCRIPT)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Merged 2 segments: 600 images" in proc.stdout
