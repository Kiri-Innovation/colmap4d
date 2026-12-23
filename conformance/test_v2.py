"""Comprehensive conformance tests for ``colmap4d.v2``."""

from __future__ import annotations

import builtins
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

import colmap4d
from colmap4d import point_map, preview, ray_depth, v2, validate
from colmap4d.v2 import (
    DEFAULT_SENSORS_TABLE_PATH,
    FORMAT_NAME,
    FORMAT_VERSION,
    TABLE_MAGICS,
    CameraV2,
    ExtensionTypeMismatchError,
    FieldRegistry,
    FieldSpec,
    FormatMismatchError,
    ImageV2,
    LegacyDirectoryOverwriteError,
    ManifestV2,
    ModelV2,
    ObservationRef,
    Point2DV2,
    Point3DV2,
    SensorV2,
    TrackV2,
    UnregisteredFieldError,
    crop_v2_dir,
    crop_v2_model,
    import_from_colmap,
    import_from_v1,
    import_v1_dir_to_v2,
    is_v2_model_dir,
    load_field_registry,
    merge_v2_dirs,
    merge_v2_models,
    open_v2_table,
    read_table_file,
    read_table_header,
    read_v2_model,
    read_v2_track_points,
    renumber_v2_dir,
    renumber_v2_model,
    strip_point_maps,
    use_field_registry,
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
# Real-data paths are provided via environment variables (matching test_real_per_frame.py)
# so CI and other machines skip cleanly without hard-coded local paths.
_REAL_V1_300F_ENV = os.environ.get("COLMAP4D_REAL_V1_300F_DIR")
REAL_V1_300F_DIR = Path(_REAL_V1_300F_ENV) if _REAL_V1_300F_ENV else None
_REAL_V4_RAY_ENV = os.environ.get("COLMAP4D_REAL_V4_RAY_DIR")
REAL_V4_RAY_DIR = Path(_REAL_V4_RAY_ENV) if _REAL_V4_RAY_ENV else None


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
    assert colmap4d.__version__ == "2.0.0.dev1"
    assert 'version = "2.0.0.dev1"' in (root / "pyproject.toml").read_text(encoding="utf-8")
    assert "version: 2.0.0.dev1" in (root / "CITATION.cff").read_text(encoding="utf-8")
    reg = load_field_registry()
    img_fields = reg.table_fields("images")
    p3d_fields = reg.table_fields("points3D")
    assert reg.table_fields("sensors") == {}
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
    """Synthetic multi-camera 300-image (10 cams x 30 frames, 16x12) roundtrip & merge test."""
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
    pytest.importorskip("numpy")
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env = os.environ.copy()
    env["PYTHONPATH"] = (
        f"{src_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir
    )
    proc = subprocess.run(
        [sys.executable, str(EXAMPLE_SCRIPT)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Merged 2 segments on disk: 600 images" in proc.stdout
    assert "Seg1 PointMap[100] resolved time: 0 ns (source=inherited_image" in proc.stdout
    assert "Imported v1 golden:" in proc.stdout


# --------------------------------------------------------------------------- #
# 9. Acceptance review blocker & P1 regressions (B1-B5, P1)
# --------------------------------------------------------------------------- #
def _build_sidecar_rich_v2_dir(
    out_dir: Path,
    *,
    t_offset_ns: int = 0,
    xyz_fill: float = 2.0,
    mask_bytes: bytes = b"\x11\x22\x33",
) -> ModelV2:
    np = pytest.importorskip("numpy")
    m = ModelV2(
        manifest=ManifestV2(
            clock_domain="utc_ntp",
            time_convention="mid_exposure",
            length_unit="meter",
            meters_per_unit=1.0,
        )
    )
    m.add_camera(
        CameraV2(
            camera_id=10,
            width=16,
            height=12,
            intrinsics_kind="parametric",
            model="PINHOLE",
            params=(16.0, 16.0, 8.0, 6.0),
        )
    )
    m.add_camera(
        CameraV2(
            camera_id=20,
            width=16,
            height=12,
            intrinsics_kind="ray_grid",
            ray_grid_id="rg_cam_20",
        )
    )
    m.add_image(
        ImageV2(
            image_id=100,
            camera_id=10,
            name="cam10/f0.png",
            registered=True,
            qvec=(1.0, 0.0, 0.0, 0.0),
            tvec=(0.0, 0.0, 0.0),
            time_ns=t_offset_ns + 10_000_000,
            point_map_id=100,
            extensions={
                "source_observation_id": f"cam10@{t_offset_ns}",
                "dynamic_mask_path": "masks/cam10_f0.bin",
            },
        )
    )
    m.add_image(
        ImageV2(
            image_id=101,
            camera_id=20,
            name="cam20/f0.png",
            registered=True,
            qvec=(1.0, 0.0, 0.0, 0.0),
            tvec=(0.1, 0.0, 0.0),
            time_ns=t_offset_ns + 20_000_000,
            point_map_id=101,
            ray_grid_id="rg_img_101",
            extensions={
                "source_observation_id": f"cam20@{t_offset_ns}",
                "dynamic_mask_path": "masks/cam20_f0.bin",
            },
        )
    )
    m.create_point3d_from_image(
        point3d_id=500,
        xyz=(1.0, 2.0, xyz_fill),
        rgb=(10, 20, 30),
        target_image_id=100,
        track_id=70,
        uv=(4.5, 3.5),
    )
    write_v2_model(out_dir, m)

    pd = ray_depth.PixelDomain.identity(16, 12)
    rays_cam = np.zeros((12, 16, 2), dtype=np.float32)
    rays_img = np.full((12, 16, 2), 0.05, dtype=np.float32)
    ray_depth.write_ray_grid(
        out_dir,
        ray_grid_id="rg_cam_20",
        binding=ray_depth.RayGridBinding(scope="camera", camera_id=20),
        pixel_domain=pd,
        rays=rays_cam,
        ray_encoding="z_normalized",
        length_unit="meter",
    )
    ray_depth.write_ray_grid(
        out_dir,
        ray_grid_id="rg_img_101",
        binding=ray_depth.RayGridBinding(scope="image", camera_id=20, image_id=101),
        pixel_domain=pd,
        rays=rays_img,
        ray_encoding="z_normalized",
        length_unit="meter",
    )
    point_map.write_unified_point_map(
        out_dir,
        image_id=100,
        camera_id=10,
        pixel_domain=pd,
        fields=("X", "Y", "Z"),
        xyz=np.full((12, 16, 3), xyz_fill, dtype=np.float32),
        meters_per_unit=1.0,
        length_unit="meter",
        time_source="inherit_image",
    )
    point_map.write_unified_point_map(
        out_dir,
        image_id=101,
        camera_id=20,
        ray_grid_id="rg_img_101",
        pixel_domain=pd,
        fields=("R", "G", "B", "D"),
        depth=np.full((12, 16), xyz_fill + 1.0, dtype=np.float32),
        rgb=np.full((12, 16, 3), 120, dtype=np.uint8),
        meters_per_unit=1.0,
        length_unit="meter",
        time_source="inherit_image",
    )
    for rel in ("masks/cam10_f0.bin", "masks/cam20_f0.bin"):
        p = out_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(mask_bytes)
    return m


def test_b1_renumber_point_map_id_no_collision():
    m = ModelV2()
    m.add_camera(CameraV2(10, 16, 12, "parametric", "PINHOLE", (16.0, 16.0, 8.0, 6.0)))
    m.add_image(
        ImageV2(5, 10, "a.png", True, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), point_map_id=5)
    )
    m.add_image(
        ImageV2(10, 10, "b.png", True, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), point_map_id=1)
    )
    compacted, remap = renumber_v2_model(m, compact=True)
    pm_ids = [img.point_map_id for img in compacted.images.values()]
    assert len(set(pm_ids)) == 2
    assert None not in pm_ids
    assert validate_v2_model(compacted) == []
    assert remap.point_maps[5] != remap.point_maps[1]


def test_b1_dir_merge_renumber_crop_rewrites_binary_headers_and_sidecars(tmp_path):
    np = pytest.importorskip("numpy")
    seg1 = tmp_path / "seg1"
    seg2 = tmp_path / "seg2"
    _build_sidecar_rich_v2_dir(seg1, t_offset_ns=0, xyz_fill=2.0, mask_bytes=b"SEG1")
    _build_sidecar_rich_v2_dir(seg2, t_offset_ns=100_000_000, xyz_fill=5.0, mask_bytes=b"SEG2")
    assert validate_v2_dir(seg1, check_optional_sidecars=True, check_sidecar_arrays=True) == []
    assert validate_v2_dir(seg2, check_optional_sidecars=True, check_sidecar_arrays=True) == []

    # 1. Merge colliding segments on disk (colliding cam/img/ray_grid_id/point_map/mask paths!)
    merged_dir = tmp_path / "merged"
    _, remaps = merge_v2_dirs([seg1, seg2], merged_dir, id_conflict="offset")
    assert (
        validate_v2_dir(merged_dir, check_optional_sidecars=True, check_sidecar_arrays=True) == []
    )
    merged = read_v2_model(merged_dir)
    assert len(merged.images) == 4
    assert remaps[1].ray_grids["rg_cam_20"] != "rg_cam_20"
    assert remaps[1].ray_grids["rg_img_101"] != "rg_img_101"

    # Verify ACTUAL .c4ray and .c4pm binary headers match remapped IDs!
    seg2_new_cam20 = remaps[1].cameras[20]
    seg2_new_img101 = remaps[1].images[101]
    seg2_new_rg_img = remaps[1].ray_grids["rg_img_101"]
    rg_head = ray_depth.read_ray_grid_header(merged_dir / "ray_grids" / f"{seg2_new_rg_img}.c4ray")
    assert rg_head.ray_grid_id == seg2_new_rg_img
    assert rg_head.binding == ray_depth.RayGridBinding(
        scope="image", camera_id=seg2_new_cam20, image_id=seg2_new_img101
    )
    pm_head = point_map.read_point_map_header(
        merged_dir / "point_maps" / f"image_{seg2_new_img101}.c4pm"
    )
    assert pm_head.image_id == seg2_new_img101
    assert pm_head.camera_id == seg2_new_cam20
    assert pm_head.ray_grid_id == seg2_new_rg_img
    pm_loaded = point_map.read_point_map(merged_dir, seg2_new_img101, allow_legacy=False)
    assert np.allclose(pm_loaded.depth, 6.0)
    # Dynamic masks from both segments preserved without clobbering
    assert (merged_dir / merged.images[100].extensions["dynamic_mask_path"]).read_bytes() == b"SEG1"
    seg2_new_img100 = remaps[1].images[100]
    assert (
        merged_dir / merged.images[seg2_new_img100].extensions["dynamic_mask_path"]
    ).read_bytes() == b"SEG2"

    # 2. Compact renumber on disk -> binary headers & manifests updated cleanly
    compact_dir = tmp_path / "compact"
    _, cremap = renumber_v2_dir(merged_dir, compact_dir, compact=True)
    assert (
        validate_v2_dir(compact_dir, check_optional_sidecars=True, check_sidecar_arrays=True) == []
    )
    comp = read_v2_model(compact_dir)
    assert sorted(comp.images) == [1, 2, 3, 4]
    for iid, img in comp.images.items():
        h = point_map.read_point_map_header(compact_dir / "point_maps" / f"image_{iid}.c4pm")
        assert h.image_id == iid
        assert h.camera_id == img.camera_id

    # 3. Crop on disk -> orphaned .c4pm & .c4ray removed, surviving files valid
    cropped_dir = tmp_path / "cropped"
    crop_v2_dir(compact_dir, cropped_dir, image_ids=[1], drop_unused_cameras=True)
    assert (
        validate_v2_dir(cropped_dir, check_optional_sidecars=True, check_sidecar_arrays=True) == []
    )
    assert sorted(p.name for p in (cropped_dir / "point_maps").glob("*.c4pm")) == ["image_1.c4pm"]
    assert not (cropped_dir / "ray_grids.json").exists()  # camera 1 is parametric PINHOLE


def test_b1_strip_point_maps_overwrite_cleans_stale_and_fails_on_missing_c4ray(tmp_path):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    _build_sidecar_rich_v2_dir(src)
    # Pre-populate dst as an existing v2 dir WITH point_maps
    _build_sidecar_rich_v2_dir(dst)
    assert (dst / "point_maps.json").is_file()
    assert list((dst / "point_maps").glob("*.c4pm"))

    # Overwriting dst with strip_point_maps MUST delete stale point_maps.json & .c4pm
    strip_point_maps(src, dst, overwrite=True)
    assert not (dst / "point_maps.json").exists()
    assert not (dst / "point_maps").exists()
    assert (dst / "ray_grids.json").is_file()
    assert validate_v2_dir(dst, check_optional_sidecars=True, check_sidecar_arrays=True) == []

    # Missing .c4ray in src MUST fail loudly instead of silently producing corrupt dst
    (src / "ray_grids" / "rg_cam_20.c4ray").unlink()
    bad_dst = tmp_path / "bad_dst"
    with pytest.raises(FileNotFoundError, match="rg_cam_20"):
        strip_point_maps(src, bad_dst)
    assert not bad_dst.exists()


def test_b2_validate_v2_sidecar_binding_size_missing_pm_and_v2_time(tmp_path):
    np = pytest.importorskip("numpy")
    d = tmp_path / "v2_sidecar_checks"
    _build_sidecar_rich_v2_dir(d, t_offset_ns=50_000_000)

    # 1. PointMap(time_source="inherit_image") resolves directly from v2 images.bin + manifest.json!
    resolved = point_map.resolve_point_maps_times(d, include_legacy=False)
    assert resolved[100].source == "inherited_image"
    assert resolved[100].time_ns == 60_000_000
    assert resolved[100].clock_domain == "utc_ntp"
    assert resolved[100].time_convention == "mid_exposure"

    # 2. Explicit PointMap with conflicting clock_domain triggers warning in validate_v2_dir
    d_dom = tmp_path / "v2_domain_warn"
    _build_sidecar_rich_v2_dir(d_dom)
    point_map.write_unified_point_map(
        d_dom,
        image_id=100,
        camera_id=10,
        pixel_domain=ray_depth.PixelDomain.identity(16, 12),
        fields=("X", "Y", "Z"),
        xyz=np.ones((12, 16, 3), dtype=np.float32),
        meters_per_unit=1.0,
        length_unit="meter",
        time_ns=99_000_000,
        time_source="explicit",
        clock_domain="foreign_clock",
    )
    probs = validate_v2_dir(d_dom, check_optional_sidecars=True)
    codes = {p.code for p in probs}
    assert "point_map.clock_domain_differs_from_model" in codes

    # 3. Missing ImageV2.point_map_id in point_maps.json -> ERROR
    d_miss_pm = tmp_path / "v2_miss_pm"
    _build_sidecar_rich_v2_dir(d_miss_pm)
    (d_miss_pm / "point_maps.json").unlink()
    codes = {p.code for p in validate_v2_dir(d_miss_pm, check_optional_sidecars=True)}
    assert "v2.image_missing_point_map" in codes

    # 4. Wrong RayGridBinding & camera source size mismatch -> ERRORs
    d_bad_rg = tmp_path / "v2_bad_rg"
    _build_sidecar_rich_v2_dir(d_bad_rg)
    # Overwrite rg_img_101 to bind to wrong image_id=100 and wrong source size (32x24)
    wrong_pd = ray_depth.PixelDomain.resized(16, 12, 32, 24)
    ray_depth.write_ray_grid(
        d_bad_rg,
        ray_grid_id="rg_img_101",
        binding=ray_depth.RayGridBinding(scope="image", camera_id=20, image_id=100),
        pixel_domain=wrong_pd,
        rays=np.zeros((12, 16, 2), dtype=np.float32),
        ray_encoding="z_normalized",
        length_unit="meter",
    )
    codes = {p.code for p in validate_v2_dir(d_bad_rg, check_optional_sidecars=True)}
    assert "v2.image_ray_grid_binding_mismatch" in codes
    assert "v2.image_ray_grid_size_mismatch" in codes


def test_b3_staged_write_atomicity_rollback_and_guards(tmp_path, monkeypatch):
    import colmap4d.v2.model as v2_model_mod

    m_orig = _simple_model()
    m_new = _simple_model()
    m_new.add_camera(CameraV2(99, 320, 240, "parametric", "PINHOLE", (200.0, 200.0, 160.0, 120.0)))

    # 1. Mid-write failure on fresh target does NOT leave partial/poisoned directory
    orig_write_table = v2_model_mod.write_table_file

    def _boom_on_p3d(path, table, records, **kwargs):
        if table == "points3D":
            raise OSError("simulated disk full on points3D.bin")
        return orig_write_table(path, table, records, **kwargs)

    d_fresh = tmp_path / "fresh_fail"
    monkeypatch.setattr(v2_model_mod, "write_table_file", _boom_on_p3d)
    with pytest.raises(OSError, match="simulated disk full"):
        write_v2_model(d_fresh, m_orig)
    assert not d_fresh.exists()

    # Retry on fresh_fail succeeds cleanly after restoring writer
    monkeypatch.setattr(v2_model_mod, "write_table_file", orig_write_table)
    write_v2_model(d_fresh, m_orig)
    assert validate_v2_dir(d_fresh) == []

    # 2. Mid-write failure on overwrite=True leaves existing valid v2 dir 100% intact
    monkeypatch.setattr(v2_model_mod, "write_table_file", _boom_on_p3d)
    with pytest.raises(OSError, match="simulated disk full"):
        write_v2_model(d_fresh, m_new, overwrite=True)
    monkeypatch.setattr(v2_model_mod, "write_table_file", orig_write_table)
    assert validate_v2_dir(d_fresh) == []
    assert 99 not in read_v2_model(d_fresh).cameras

    # 3. Failure on second os.rename during overwrite backup-swap rolls back original dir
    orig_rename = os.rename
    calls = {"n": 0}

    def _fail_second_rename(src_p, dst_p):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("simulated rename failure")
        return orig_rename(src_p, dst_p)

    monkeypatch.setattr(os, "rename", _fail_second_rename)
    with pytest.raises(OSError, match="simulated rename failure"):
        write_v2_model(d_fresh, m_new, overwrite=True)
    monkeypatch.setattr(os, "rename", orig_rename)
    assert validate_v2_dir(d_fresh) == []
    assert 99 not in read_v2_model(d_fresh).cameras

    # 4. Guards reject symlink dir, expanded legacy markers, and non-empty unrelated dir
    sym = tmp_path / "sym_target"
    sym.symlink_to(d_fresh)
    with pytest.raises(ValueError, match="symlink"):
        write_v2_model(sym, m_orig, overwrite=True)

    for marker in ("ray_grids.json", "rigs.bin", "frames.txt"):
        leg = tmp_path / f"leg_{marker.replace('.', '_')}"
        leg.mkdir()
        (leg / marker).write_text("x", encoding="utf-8")
        with pytest.raises(LegacyDirectoryOverwriteError):
            write_v2_model(leg, m_orig, overwrite=True)

    nonempty = tmp_path / "nonempty_dir"
    nonempty.mkdir()
    (nonempty / "unrelated.txt").write_text("keep me", encoding="utf-8")
    with pytest.raises(FileExistsError):
        write_v2_model(nonempty, m_orig, overwrite=False)
    with pytest.raises(FileExistsError):
        write_v2_model(nonempty, m_orig, overwrite=True)

    # 5. ManifestV2 rejects duplicate, escaping, or manifest.json colliding table paths
    with pytest.raises(ValueError, match="duplicate"):
        ManifestV2(
            tables={
                "cameras": "same.bin",
                "images": "same.bin",
                "points3D": "p.bin",
                "tracks": "t.bin",
            }
        )
    with pytest.raises(ValueError):
        ManifestV2(
            tables={
                "cameras": "../escape.bin",
                "images": "i.bin",
                "points3D": "p.bin",
                "tracks": "t.bin",
            }
        )
    with pytest.raises(ValueError, match="manifest.json"):
        ManifestV2(
            tables={
                "cameras": "manifest.json",
                "images": "i.bin",
                "points3D": "p.bin",
                "tracks": "t.bin",
            }
        )


def _timed_model(
    *,
    clock_domain: str | None = "utc_ntp",
    time_convention: str | None = "mid_exposure",
    meters_per_unit: float | None = 1.0,
) -> ModelV2:
    m = _simple_model(clock_domain=clock_domain, time_convention=time_convention)
    m.manifest.meters_per_unit = meters_per_unit
    m.add_image(
        ImageV2(
            101,
            10,
            "img101.png",
            registered=True,
            qvec=(1.0, 0.0, 0.0, 0.0),
            tvec=(0.0, 0.0, 0.0),
            time_ns=1_000_000,
        )
    )
    m.create_point3d_from_image(
        point3d_id=5001,
        xyz=(0.0, 0.0, 2.0),
        target_image_id=101,
        uv=(10.5, 20.5),
    )
    return m


def test_b4_merge_rejects_undeclared_clock_domain_convention_and_scale_conflicts():
    # Two timed models both with clock_domain=None MUST NOT merge
    m_u1 = _timed_model(clock_domain=None, time_convention=None)
    m_u2 = _timed_model(clock_domain=None, time_convention=None)
    with pytest.raises(ValueError, match="clock_domain is undeclared"):
        merge_v2_models([m_u1, m_u2])

    # Conflicting time_convention MUST NOT merge
    m_mid = _timed_model(clock_domain="utc_ntp", time_convention="mid_exposure")
    m_start = _timed_model(clock_domain="utc_ntp", time_convention="start_exposure")
    m_none_conv = _timed_model(clock_domain="utc_ntp", time_convention=None)
    with pytest.raises(ValueError, match="conflicting time_conventions"):
        merge_v2_models([m_mid, m_start])
    with pytest.raises(ValueError, match="time_convention"):
        merge_v2_models([m_mid, m_none_conv])

    # Conflicting meters_per_unit (or known vs None) MUST NOT merge
    m_s1 = _timed_model(meters_per_unit=1.0)
    m_s2 = _timed_model(meters_per_unit=0.25)
    with pytest.raises(ValueError, match="conflicting meters_per_unit"):
        merge_v2_models([m_s1, m_s2])
    m_s3 = _timed_model(meters_per_unit=None)
    with pytest.raises(ValueError, match="meters_per_unit"):
        merge_v2_models([m_s1, m_s3])


def test_b5_custom_registry_roundtrip_random_access_and_validate(tmp_path):
    base = load_field_registry()
    tables = {t: base.table_fields(t) for t in ("cameras", "images", "points3D", "tracks")}
    tables["cameras"]["sensor_serial"] = FieldSpec("cameras", "sensor_serial", "string")
    tables["points3D"]["custom_tag"] = FieldSpec("points3D", "custom_tag", "int64")
    custom_reg = FieldRegistry(tables)

    with use_field_registry(custom_reg):
        m = ModelV2()
        m.add_camera(
            CameraV2(
                10,
                320,
                240,
                "parametric",
                "PINHOLE",
                (200.0, 200.0, 160.0, 120.0),
                extensions={"sensor_serial": "SN-42"},
            )
        )
        m.add_image(ImageV2(1, 10, "a.png", True, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
        m.add_point3d(Point3DV2(100, (1.0, 2.0, 3.0), (255, 0, 0), extensions={"custom_tag": -777}))

    out = tmp_path / "custom_reg_model"
    write_v2_model(out, m, registry=custom_reg)
    assert validate_v2_dir(out, registry=custom_reg) == []

    loaded = read_v2_model(out, registry=custom_reg)
    assert loaded.cameras[10].extensions["sensor_serial"] == "SN-42"
    assert loaded.points3D[100].extensions["custom_tag"] == -777

    with open_v2_table(out, "points3D", registry=custom_reg) as rdr:
        pt = rdr.get(100)
        assert pt is not None
        assert pt.extensions["custom_tag"] == -777

    # Default built-in registry skips custom fields cleanly on read
    loaded_default = read_v2_model(out)
    assert "sensor_serial" not in loaded_default.cameras[10].extensions
    assert "custom_tag" not in loaded_default.points3D[100].extensions


def test_p1_in_place_mutations_atomic_ops_and_validation(tmp_path):
    m = _timed_model()

    # 1. Atomic create_point3d_from_image on invalid uv leaves ZERO leaked Point3D or Track
    n_pts_before = len(m.points3D)
    n_trks_before = len(m.tracks)
    with pytest.raises(ValueError):
        m.create_point3d_from_image(
            point3d_id=9999,
            xyz=(1.0, 2.0, 3.0),
            target_image_id=101,
            track_id=8888,
            uv=(float("nan"), 1.0),
        )
    assert len(m.points3D) == n_pts_before
    assert len(m.tracks) == n_trks_before
    assert 9999 not in m.points3D
    assert 8888 not in m.tracks

    # 2. add_track(sort_members=False) rejects out-of-order timestamps without mutating state
    m.add_point3d(Point3DV2(701, (0.0, 0.0, 1.0), time_ns=200))
    m.add_point3d(Point3DV2(702, (0.0, 0.0, 1.0), time_ns=100))
    with pytest.raises(ValueError, match="non-monotonic"):
        m.add_track(TrackV2(track_id=700, point3d_ids=[701, 702]), sort_members=False)
    assert 700 not in m.tracks
    assert m.points3D[701].track_id is None
    assert m.points3D[702].track_id is None

    # 3. remove_point2d shifts subsequent Point2D indices cleanly
    p_a = m.create_point3d_from_image(
        point3d_id=801, xyz=(1.0, 0.0, 1.0), target_image_id=101, uv=(10.0, 10.0)
    )
    p_b = m.create_point3d_from_image(
        point3d_id=802, xyz=(2.0, 0.0, 1.0), target_image_id=101, uv=(20.0, 20.0)
    )
    idx_a = p_a.observations[0].point2d_idx
    idx_b = p_b.observations[0].point2d_idx
    assert idx_b == idx_a + 1
    m.remove_point2d(101, idx_a)
    assert p_a.observations == []
    assert p_b.observations == [ObservationRef(101, idx_a)]
    assert validate_v2_model(m) == []

    # 4. rebase_time_seconds_f32 rejects bool
    with pytest.raises(ValueError):
        m.rebase_time_seconds_f32(True)

    # 5. Empty/whitespace source_observation_id rejected
    with pytest.raises(ExtensionTypeMismatchError):
        ImageV2(
            555,
            10,
            "bad.png",
            registered=False,
            extensions={"source_observation_id": "   "},
        )

    # 6. Random-access reader validates record_id strictly (ValueError, never TypeError)
    d = tmp_path / "ra_check"
    write_v2_model(d, m)
    with open_v2_table(d, "images") as rdr:
        for bad_id in (None, -1, True, "101", 1 << 40):
            with pytest.raises(ValueError):
                rdr.get(bad_id)  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                rdr.contains(bad_id)  # type: ignore[arg-type]

    # 7. Post-construction in-place mutation caught by validate_v2_model
    m_mut = _timed_model()
    m_mut.images[101].qvec = None  # half-pose!
    m_mut.points3D[5001].error = -1.0
    m_mut.cameras[10].width = 0
    codes = {p.code for p in validate_v2_model(m_mut)}
    assert "v2.image_invalid" in codes
    assert "v2.point3d_invalid" in codes
    assert "v2.camera_invalid" in codes


def test_p1_v1_import_preserves_time_meta_rejects_bad_unit_and_negative_error(tmp_path):
    # 1. time_meta provenance (devices, points_t_method, colmap4d_spec) preserved
    m_v1 = import_from_v1(MIN_SCENE)
    saved_meta = m_v1.manifest.extra.get("v1_time_meta")
    assert isinstance(saved_meta, dict)
    assert saved_meta.get("colmap4d_spec") == "1.0"
    assert "devices" in saved_meta
    assert "points_t_method" in saved_meta

    # 2. Unsupported time_unit in v1 time_meta.json rejected
    bad_unit_dir = tmp_path / "v1_bad_unit"
    shutil.copytree(MIN_SCENE, bad_unit_dir)
    meta_path = bad_unit_dir / "time_meta.json"
    raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    raw_meta["time_unit"] = "ms"
    meta_path.write_text(json.dumps(raw_meta), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported time_unit"):
        import_from_v1(bad_unit_dir)

    # 3. Negative Point3D.error rejected by default; allowed only with clamp_negative_error=True
    neg_err_dir = tmp_path / "v1_neg_err"
    shutil.copytree(PLAIN_COLMAP, neg_err_dir)
    p3d_txt = neg_err_dir / "points3D.txt"
    lines = p3d_txt.read_text(encoding="utf-8").splitlines()
    new_lines = []
    for line in lines:
        if line and not line.startswith("#"):
            parts = line.split()
            parts[7] = "-1.0"
            new_lines.append(" ".join(parts))
        else:
            new_lines.append(line)
    p3d_txt.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="negative reprojection error"):
        import_from_v1(neg_err_dir)
    m_clamped = import_from_v1(neg_err_dir, clamp_negative_error=True)
    assert all(pt.error == 0.0 for pt in m_clamped.points3D.values())


@pytest.mark.skipif(
    REAL_V1_300F_DIR is None or not REAL_V1_300F_DIR.is_dir(),
    reason=(
        "set COLMAP4D_REAL_V1_300F_DIR to a real monocular 300-frame Pi4 v1 artifact "
        "(e.g. 860bd561 sparse/0)"
    ),
)
def test_real_300_frame_v1_860bd561_import_crop_renumber_validate_strip(tmp_path):
    """End-to-end READ-ONLY test on real monocular 300-frame Pi4 v1 artifact (860bd561).

    Scope note: this real artifact is monocular (300 PINHOLE cameras, 300 images, 300 v0 .npy
    point_maps) with 0 points2D, 0 points3D, 0 tracks, and 0 ray_grids. It validates real v0
    PointMap migration, v2 time inheritance, crop, compact renumber, strip, and source
    immutability — NOT real sparse Point3D/Track reciprocity or multi-camera geometry.
    """
    np = pytest.importorskip("numpy")
    assert REAL_V1_300F_DIR is not None

    def _dir_sig(root: Path) -> list[tuple[str, int, int]]:
        out = []
        for p in sorted(root.rglob("*")):
            st = p.stat()
            out.append((str(p.relative_to(root)), st.st_size, st.st_mtime_ns))
        return out

    sig_before = _dir_sig(REAL_V1_300F_DIR)

    # 1. Import full 300-frame real v1 artifact + 300 legacy v0 .npy point_maps -> v2
    v2_full = tmp_path / "real_860_v2"
    import_v1_dir_to_v2(REAL_V1_300F_DIR, v2_full)
    assert validate_v2_dir(v2_full, check_optional_sidecars=True) == []

    m_full = read_v2_model(v2_full)
    assert len(m_full.cameras) == 300
    assert len(m_full.images) == 300
    assert len(m_full.points3D) == 0
    assert len(m_full.tracks) == 0
    assert m_full.manifest.meters_per_unit == 1.0
    assert m_full.manifest.time_convention == "mid_exposure"
    assert m_full.manifest.clock_domain is not None
    assert m_full.manifest.clock_domain.startswith("video_pts:relative_first_frame:sha256:")
    assert "pi4_metric_scale" in m_full.manifest.extra["v1_time_meta"]
    assert m_full.images[1].time_ns == 0
    assert m_full.images[300].time_ns == 23_920_000_000

    # Verify PointMap time inheritance directly against v2 images.bin + manifest.json
    pm_times = point_map.resolve_point_maps_times(v2_full, include_legacy=False)
    assert len(pm_times) == 300
    assert pm_times[1].source == "inherited_image" and pm_times[1].time_ns == 0
    assert pm_times[150].source == "inherited_image"
    assert pm_times[300].time_ns == 23_920_000_000

    # Bit-exact XYZ check on first / middle / last frames against read-only v0 .npy source
    for sample_iid in (1, 150, 300):
        src_arr = point_map.load_point_map(REAL_V1_300F_DIR, sample_iid, mmap_mode="r")
        assert src_arr is not None
        try:
            with point_map.read_point_map(v2_full, sample_iid, allow_legacy=False) as pm:
                assert pm.xyz is not None
                assert np.array_equal(pm.xyz, src_arr, equal_nan=True)
        finally:
            mm = getattr(src_arr, "_mmap", None)
            if mm is not None:
                mm.close()

    # 2. Crop to 5 non-contiguous keyframes (first, second, middle, penultimate, last)
    v2_crop = tmp_path / "real_860_cropped"
    crop_v2_dir(
        v2_full,
        v2_crop,
        image_ids=[1, 2, 150, 299, 300],
        drop_unused_cameras=True,
    )
    assert validate_v2_dir(v2_crop, check_optional_sidecars=True, check_sidecar_arrays=True) == []
    m_crop = read_v2_model(v2_crop)
    assert sorted(m_crop.images) == [1, 2, 150, 299, 300]
    assert sorted(m_crop.cameras) == [1, 2, 150, 299, 300]
    assert len(list((v2_crop / "point_maps").glob("*.c4pm"))) == 5

    # 3. Compact renumber cropped keyframes (1..5) and verify binary headers + XYZ + time
    v2_compact = tmp_path / "real_860_compact"
    _, remap = renumber_v2_dir(v2_crop, v2_compact, compact=True)
    assert (
        validate_v2_dir(v2_compact, check_optional_sidecars=True, check_sidecar_arrays=True) == []
    )
    assert remap.images == {1: 1, 2: 2, 150: 3, 299: 4, 300: 5}
    pm3_head = point_map.read_point_map_header(v2_compact / "point_maps" / "image_3.c4pm")
    assert pm3_head.image_id == 3 and pm3_head.camera_id == 3
    compact_times = point_map.resolve_point_maps_times(v2_compact, include_legacy=False)
    assert compact_times[3].time_ns == pm_times[150].time_ns
    src_150 = point_map.load_point_map(REAL_V1_300F_DIR, 150, mmap_mode="r")
    assert src_150 is not None
    try:
        with point_map.read_point_map(v2_compact, 3, allow_legacy=False) as pm3:
            assert np.array_equal(pm3.xyz, src_150, equal_nan=True)
    finally:
        mm = getattr(src_150, "_mmap", None)
        if mm is not None:
            mm.close()

    # 4. Strip point_maps cleanly
    v2_stripped = tmp_path / "real_860_stripped"
    strip_point_maps(v2_compact, v2_stripped)
    assert not (v2_stripped / "point_maps.json").exists()
    assert validate_v2_dir(v2_stripped, check_optional_sidecars=True) == []

    # 5. Prove real historical source artifact is 100% untouched
    assert _dir_sig(REAL_V1_300F_DIR) == sig_before


# --------------------------------------------------------------------------- #
# 10. Re-verification regression suite (R1-R5) & real v4 RayGrid+PointMap check
# --------------------------------------------------------------------------- #
def _build_pm_only_ray_grid_dir(
    out_dir: Path,
    *,
    cam_id: int,
    img_id: int,
    rg_id: str = "rg_pm_only",
    depth_val: float = 3.0,
) -> ModelV2:
    np = pytest.importorskip("numpy")
    m = ModelV2(
        manifest=ManifestV2(
            clock_domain="utc_ntp",
            time_convention="mid_exposure",
            length_unit="meter",
            meters_per_unit=1.0,
        )
    )
    # Parametric camera with NO CameraV2.ray_grid_id and NO ImageV2.ray_grid_id:
    # rg_id is referenced ONLY by point_maps.json!
    m.add_camera(
        CameraV2(cam_id, 8, 6, "parametric", "PINHOLE", (8.0, 8.0, 4.0, 3.0), ray_grid_id=None)
    )
    m.add_image(
        ImageV2(
            img_id,
            cam_id,
            f"img_{img_id}.png",
            registered=True,
            qvec=(1.0, 0.0, 0.0, 0.0),
            tvec=(0.0, 0.0, 0.0),
            time_ns=img_id * 1_000_000,
            point_map_id=img_id,
            ray_grid_id=None,
        )
    )
    write_v2_model(out_dir, m)
    pd = ray_depth.PixelDomain.identity(8, 6)
    ray_depth.write_ray_grid(
        out_dir,
        ray_grid_id=rg_id,
        binding=ray_depth.RayGridBinding(scope="image", camera_id=cam_id, image_id=img_id),
        pixel_domain=pd,
        rays=np.zeros((6, 8, 2), dtype=np.float32),
        ray_encoding="z_normalized",
        length_unit="meter",
    )
    point_map.write_unified_point_map(
        out_dir,
        image_id=img_id,
        camera_id=cam_id,
        ray_grid_id=rg_id,
        pixel_domain=pd,
        fields=("D",),
        depth=np.full((6, 8), depth_val, dtype=np.float32),
        meters_per_unit=1.0,
        length_unit="meter",
        time_source="inherit_image",
    )
    return m


def test_r1_point_map_only_ray_grid_preserve_offset_prefix_and_map(tmp_path):
    seg1 = tmp_path / "seg1"
    seg2 = tmp_path / "seg2"
    _build_pm_only_ray_grid_dir(seg1, cam_id=10, img_id=100, rg_id="rg_pm_only", depth_val=2.0)
    _build_pm_only_ray_grid_dir(seg2, cam_id=20, img_id=200, rg_id="rg_pm_only", depth_val=4.0)
    assert validate_v2_dir(seg1, check_optional_sidecars=True, check_sidecar_arrays=True) == []
    assert validate_v2_dir(seg2, check_optional_sidecars=True, check_sidecar_arrays=True) == []

    # A2: id_conflict="preserve" MUST reject colliding point_map-only ray_grid_id
    with pytest.raises(ValueError, match="ray_grid=True"):
        merge_v2_dirs([seg1, seg2], tmp_path / "preserve_fail", id_conflict="preserve")

    # A1: id_conflict="offset" namespaces rg_pm_only AND returns exact IdRemap.ray_grids
    merged = tmp_path / "merged"
    _, remaps = merge_v2_dirs([seg1, seg2], merged, id_conflict="offset")
    assert validate_v2_dir(merged, check_optional_sidecars=True, check_sidecar_arrays=True) == []
    disk_rgs = ray_depth.load_ray_grids_manifest(merged)
    assert remaps[0].ray_grids == {"rg_pm_only": "rg_pm_only"}
    assert remaps[1].ray_grids == {"rg_pm_only": "seg1_rg_pm_only"}
    assert sorted(disk_rgs) == ["rg_pm_only", "seg1_rg_pm_only"]
    pm_m = point_map.load_point_maps_manifest(merged, include_legacy=False)
    assert pm_m.point_maps[200].ray_grid_id == "seg1_rg_pm_only"
    assert (
        point_map.read_point_map_header(merged / "point_maps" / "image_200.c4pm").ray_grid_id
        == "seg1_rg_pm_only"
    )

    # A3a: renumber_v2_dir(ray_grid_prefix=...) applies to point_map-only ray_grid
    pref_dir = tmp_path / "pref"
    _, pref_remap = renumber_v2_dir(seg1, pref_dir, ray_grid_prefix="pref_")
    assert validate_v2_dir(pref_dir, check_optional_sidecars=True, check_sidecar_arrays=True) == []
    assert pref_remap.ray_grids == {"rg_pm_only": "pref_rg_pm_only"}
    assert list(ray_depth.load_ray_grids_manifest(pref_dir)) == ["pref_rg_pm_only"]
    assert (
        point_map.load_point_maps_manifest(pref_dir, include_legacy=False)
        .point_maps[100]
        .ray_grid_id
        == "pref_rg_pm_only"
    )

    # A3b: renumber_v2_dir(ray_grid_id_map=...) applies to point_map-only ray_grid
    mapped_dir = tmp_path / "mapped"
    _, map_remap = renumber_v2_dir(seg1, mapped_dir, ray_grid_id_map={"rg_pm_only": "custom_rg"})
    assert (
        validate_v2_dir(mapped_dir, check_optional_sidecars=True, check_sidecar_arrays=True) == []
    )
    assert map_remap.ray_grids == {"rg_pm_only": "custom_rg"}
    assert list(ray_depth.load_ray_grids_manifest(mapped_dir)) == ["custom_rg"]
    assert (
        point_map.read_point_map_header(mapped_dir / "point_maps" / "image_100.c4pm").ray_grid_id
        == "custom_rg"
    )


def test_r2_dynamic_mask_collision_loop_and_missing_file_isolation(tmp_path):
    def _mk_mask_seg(out: Path, entries: list[tuple[int, str, bytes | None]]) -> None:
        m = ModelV2(
            manifest=ManifestV2(
                clock_domain="utc_ntp",
                time_convention="mid_exposure",
                length_unit="meter",
                meters_per_unit=1.0,
            )
        )
        m.add_camera(CameraV2(1, 8, 6, "parametric", "PINHOLE", (8.0, 8.0, 4.0, 3.0)))
        for iid, rel, _data in entries:
            m.add_image(
                ImageV2(
                    iid,
                    1,
                    f"f{iid}.png",
                    registered=True,
                    qvec=(1.0, 0.0, 0.0, 0.0),
                    tvec=(0.0, 0.0, 0.0),
                    time_ns=iid * 1_000_000,
                    extensions={"dynamic_mask_path": rel},
                )
            )
        write_v2_model(out, m)
        for _iid, rel, data in entries:
            if data is not None:
                p = out / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)

    # A4: seg0 already owns seg1/masks/a.bin -> seg1's colliding masks/a.bin MUST loop-avoid
    s0 = tmp_path / "a4_seg0"
    s1 = tmp_path / "a4_seg1"
    _mk_mask_seg(s0, [(1, "masks/a.bin", b"SEG0_A"), (2, "seg1/masks/a.bin", b"SEG0_NESTED")])
    _mk_mask_seg(s1, [(1, "masks/a.bin", b"SEG1_A")])
    m_a4 = tmp_path / "a4_merged"
    _, remaps = merge_v2_dirs([s0, s1], m_a4)
    mod_a4 = read_v2_model(m_a4)
    p1 = mod_a4.images[1].extensions["dynamic_mask_path"]
    p2 = mod_a4.images[2].extensions["dynamic_mask_path"]
    p3 = mod_a4.images[remaps[1].images[1]].extensions["dynamic_mask_path"]
    assert len({p1, p2, p3}) == 3
    assert (m_a4 / p1).read_bytes() == b"SEG0_A"
    assert (m_a4 / p2).read_bytes() == b"SEG0_NESTED"
    assert (m_a4 / p3).read_bytes() == b"SEG1_A"

    # A5: seg0 declares missing masks/a.bin; seg1 has real masks/a.bin -> MUST NOT cross-link!
    ms0 = tmp_path / "a5_seg0"
    ms1 = tmp_path / "a5_seg1"
    _mk_mask_seg(ms0, [(1, "masks/a.bin", None)])
    _mk_mask_seg(ms1, [(1, "masks/a.bin", b"SEG1_ONLY")])
    m_a5 = tmp_path / "a5_merged"
    _, remaps5 = merge_v2_dirs([ms0, ms1], m_a5)
    mod_a5 = read_v2_model(m_a5)
    q0 = mod_a5.images[1].extensions["dynamic_mask_path"]
    q1 = mod_a5.images[remaps5[1].images[1]].extensions["dynamic_mask_path"]
    assert q0 != q1
    assert not (m_a5 / q0).exists()
    assert (m_a5 / q1).read_bytes() == b"SEG1_ONLY"

    # strict_dynamic_masks=True raises FileNotFoundError on missing mask file
    with pytest.raises(FileNotFoundError, match="masks/a.bin"):
        merge_v2_dirs([ms0, ms1], tmp_path / "a5_strict", strict_dynamic_masks=True)


def test_r3_corrupt_v2_images_bin_raises_not_swallowed(tmp_path):
    d = tmp_path / "corrupt_v2_img"
    _build_sidecar_rich_v2_dir(d)
    (d / "images.bin").write_bytes(b"CORRUPT_DATA")

    with pytest.raises((FormatMismatchError, ValueError)):
        point_map.resolve_point_maps_times(d, include_legacy=False)

    probs = point_map.validate_point_maps(d, include_legacy=False)
    assert "point_map.v2_time_source_invalid" in {p.code for p in probs}


def test_r4_v1_import_multi_ray_grid_dangling_symmetry_and_legacy_depth_maps(tmp_path):
    np = pytest.importorskip("numpy")

    # F1: Two image-scoped ray_grids on image 1; point_map[1] references rg_a_first
    v1_multi = tmp_path / "v1_multi_rg"
    shutil.copytree(MIN_SCENE, v1_multi)
    from colmap4d import model as v1_model

    view = v1_model.load_model_view(v1_multi, include_observations=False, include_tracks=False)
    img1 = view.base.images[1]
    cam1 = view.base.cameras[img1.camera_id]
    pd = ray_depth.PixelDomain.resized(8, 6, cam1.width, cam1.height)
    for rg_name in ("rg_a_first", "rg_z_second"):
        ray_depth.write_ray_grid(
            v1_multi,
            ray_grid_id=rg_name,
            binding=ray_depth.RayGridBinding(scope="image", camera_id=cam1.id, image_id=1),
            pixel_domain=pd,
            rays=np.zeros((6, 8, 2), dtype=np.float32),
            ray_encoding="z_normalized",
        )
    # F2: Also add a dangling ray_grid (missing image 999) + dangling point_map (image 999)
    ray_depth.write_ray_grid(
        v1_multi,
        ray_grid_id="rg_dangling",
        binding=ray_depth.RayGridBinding(scope="image", camera_id=cam1.id, image_id=999),
        pixel_domain=pd,
        rays=np.zeros((6, 8, 2), dtype=np.float32),
        ray_encoding="z_normalized",
    )
    point_map.write_unified_point_map(
        v1_multi,
        image_id=1,
        camera_id=cam1.id,
        ray_grid_id="rg_a_first",
        pixel_domain=pd,
        fields=("D",),
        depth=np.full((6, 8), 2.5, dtype=np.float32),
        time_source="inherit_image",
    )
    point_map.write_unified_point_map(
        v1_multi,
        image_id=999,
        camera_id=cam1.id,
        pixel_domain=pd,
        fields=("X", "Y", "Z"),
        xyz=np.ones((6, 8, 3), dtype=np.float32),
        time_source="inherit_image",
    )

    out_multi = tmp_path / "v2_multi_rg"
    import_v1_dir_to_v2(v1_multi, out_multi)
    assert validate_v2_dir(out_multi, check_optional_sidecars=True, check_sidecar_arrays=True) == []
    m_out = read_v2_model(out_multi)
    assert m_out.images[1].ray_grid_id == "rg_a_first"
    assert m_out.images[1].point_map_id == 1
    out_rgs = ray_depth.load_ray_grids_manifest(out_multi)
    assert "rg_dangling" not in out_rgs
    assert sorted(out_rgs) == ["rg_a_first", "rg_z_second"]
    assert 999 not in point_map.load_point_maps_manifest(out_multi, include_legacy=False).point_maps

    # F3: Legacy v1 z_depth depth_maps.json imports cleanly into unified .c4pm
    v1_dep = tmp_path / "v1_dep_z"
    shutil.copytree(MIN_SCENE, v1_dep)
    ray_depth.write_ray_grid(
        v1_dep,
        ray_grid_id="rg_dep_1",
        binding=ray_depth.RayGridBinding(scope="image", camera_id=cam1.id, image_id=1),
        pixel_domain=pd,
        rays=np.zeros((6, 8, 2), dtype=np.float32),
        ray_encoding="z_normalized",
    )
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        ray_depth.write_depth_map(
            v1_dep,
            image_id=1,
            camera_id=cam1.id,
            ray_grid_id="rg_dep_1",
            depth_kind="z_depth",
            pixel_domain=pd,
            values=np.full((6, 8), 4.0, dtype=np.float32),
        )
    out_dep = tmp_path / "v2_from_dep"
    import_v1_dir_to_v2(v1_dep, out_dep)
    assert validate_v2_dir(out_dep, check_optional_sidecars=True, check_sidecar_arrays=True) == []
    assert read_v2_model(out_dep).images[1].point_map_id == 1
    with point_map.read_point_map(out_dep, 1, allow_legacy=False) as pm_dep:
        assert pm_dep.fields == ("D",)
        assert np.allclose(pm_dep.depth, 4.0)

    # F3b: Legacy ray_distance depth_maps.json is rejected explicitly (never silently dropped)
    v1_rdist = tmp_path / "v1_dep_rdist"
    shutil.copytree(MIN_SCENE, v1_rdist)
    ray_depth.write_ray_grid(
        v1_rdist,
        ray_grid_id="rg_rdist_1",
        binding=ray_depth.RayGridBinding(scope="image", camera_id=cam1.id, image_id=1),
        pixel_domain=pd,
        rays=np.zeros((6, 8, 2), dtype=np.float32),
        ray_encoding="z_normalized",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        ray_depth.write_depth_map(
            v1_rdist,
            image_id=1,
            camera_id=cam1.id,
            ray_grid_id="rg_rdist_1",
            depth_kind="ray_distance",
            pixel_domain=pd,
            values=np.full((6, 8), 4.0, dtype=np.float32),
        )
    with pytest.raises(ValueError, match="ray_distance"):
        import_v1_dir_to_v2(v1_rdist, tmp_path / "v2_rdist_fail")


def test_r5_path_dot_future_version_reverse_pm_binding_and_forced_merge_domain(
    tmp_path, monkeypatch
):
    # C1: Path(".") works cleanly for both fresh empty dir and overwrite=True
    dot_dir = tmp_path / "dot_target"
    dot_dir.mkdir()
    m = _timed_model()
    monkeypatch.chdir(dot_dir)
    write_v2_model(Path("."), m)
    assert validate_v2_dir(dot_dir) == []
    write_v2_model(Path("."), m, overwrite=True)
    assert validate_v2_dir(dot_dir) == []
    monkeypatch.chdir(tmp_path)

    # C2: Future format_version=99 MUST NOT be recognized as v2 or overwritten
    fut_dir = tmp_path / "future_v99"
    fut_dir.mkdir()
    (fut_dir / "manifest.json").write_text(
        json.dumps({"format": FORMAT_NAME, "format_version": 99}), encoding="utf-8"
    )
    assert not is_v2_model_dir(fut_dir)
    with pytest.raises(LegacyDirectoryOverwriteError):
        write_v2_model(fut_dir, m, overwrite=True)

    # B4: Reverse check catches point_maps.json entry unreferenced by ImageV2.point_map_id=None
    rev_dir = tmp_path / "rev_pm"
    _build_sidecar_rich_v2_dir(rev_dir)
    m_rev = read_v2_model(rev_dir)
    m_rev.images[100].point_map_id = None
    # Rewrite only images.bin while leaving point_maps.json with image 100
    from colmap4d.v2.binary import write_table_file

    write_table_file(rev_dir / "images.bin", "images", m_rev.images)
    codes = {p.code for p in validate_v2_dir(rev_dir, check_optional_sidecars=True)}
    assert "v2.point_map_unreferenced_by_image" in codes

    # D2: Forced merge (check_clock_domain=False) clears conflicting domain/convention/scale
    m_a = _timed_model(clock_domain="utc_ntp", time_convention="mid_exposure", meters_per_unit=1.0)
    m_b = _timed_model(
        clock_domain="other_clock", time_convention="start_exposure", meters_per_unit=0.5
    )
    merged_forced, _ = merge_v2_models([m_a, m_b], check_clock_domain=False)
    assert merged_forced.manifest.clock_domain is None
    assert merged_forced.manifest.time_convention is None
    assert merged_forced.manifest.meters_per_unit is None


@pytest.mark.skipif(
    REAL_V4_RAY_DIR is None or not REAL_V4_RAY_DIR.is_dir(),
    reason=(
        "set COLMAP4D_REAL_V4_RAY_DIR to a real Pi4 v4 unified-point_map + ray_grid artifact "
        "(e.g. pi4-300f-unified-pm-v4/sparse/0)"
    ),
)
def test_real_v4_ray_grid_point_map_import_crop_renumber_merge_strip(tmp_path):
    """End-to-end READ-ONLY test on real Pi4 v4 unified-point_map + ray_grid artifact.

    Scope note: this real artifact is monocular (300 PINHOLE cameras, 300 images, 300 unified
    fields=('D',) .c4pm depth maps, 300 image-scoped .c4ray ray_grids pi4_image_1..300) with
    0 points2D, 0 points3D, and 0 tracks. It validates real RayGrid + unified PointMap import,
    50-frame crop, compact renumber + ray_grid_prefix, colliding-segment merge_v2_dirs,
    lift_point_map_to_local_xyz equivalence, strip, and source immutability — NOT real tracks.
    """
    np = pytest.importorskip("numpy")
    assert REAL_V4_RAY_DIR is not None

    def _dir_sig(root: Path) -> list[tuple[str, int, int]]:
        out = []
        for p in sorted(root.rglob("*")):
            st = p.stat()
            out.append((str(p.relative_to(root)), st.st_size, st.st_mtime_ns))
        return out

    sig_before = _dir_sig(REAL_V4_RAY_DIR)

    # 1. Read-only import of full real v4 artifact (300 frames, 300 .c4pm D, 300 .c4ray)
    v2_full = tmp_path / "real_v4_full"
    import_v1_dir_to_v2(REAL_V4_RAY_DIR, v2_full)
    assert validate_v2_dir(v2_full, check_optional_sidecars=True) == []
    m_full = read_v2_model(v2_full)
    assert len(m_full.images) == 300
    assert len(m_full.points3D) == 0
    assert len(m_full.tracks) == 0
    assert m_full.images[1].point_map_id == 1
    assert m_full.images[1].ray_grid_id == "pi4_image_1"
    assert len(ray_depth.load_ray_grids_manifest(v2_full)) == 300

    # 2. Crop to a 50-frame window (frames 1..50) and verify zero orphan sidecars
    v2_50 = tmp_path / "real_v4_50f"
    crop_v2_dir(v2_full, v2_50, image_ids=range(1, 51), drop_unused_cameras=True)
    assert validate_v2_dir(v2_50, check_optional_sidecars=True) == []
    assert len(read_v2_model(v2_50).images) == 50
    assert len(list((v2_50 / "point_maps").glob("*.c4pm"))) == 50
    assert len(list((v2_50 / "ray_grids").glob("*.c4ray"))) == 50

    # 3. Compact renumber with ray_grid_prefix on a 5-frame subset & verify lifted XYZ equality
    v2_sub = tmp_path / "real_v4_sub"
    crop_v2_dir(v2_50, v2_sub, image_ids=[1, 10, 25, 40, 50], drop_unused_cameras=True)
    v2_renum = tmp_path / "real_v4_renum"
    _, remap = renumber_v2_dir(v2_sub, v2_renum, compact=True, ray_grid_prefix="v2_")
    assert validate_v2_dir(v2_renum, check_optional_sidecars=True, check_sidecar_arrays=True) == []
    assert remap.images == {1: 1, 10: 2, 25: 3, 40: 4, 50: 5}
    assert remap.ray_grids["pi4_image_25"] == "v2_pi4_image_25"
    rg_h = ray_depth.read_ray_grid_header(v2_renum / "ray_grids" / "v2_pi4_image_25.c4ray")
    assert rg_h.binding == ray_depth.RayGridBinding(scope="image", camera_id=3, image_id=3)
    pm_h = point_map.read_point_map_header(v2_renum / "point_maps" / "image_3.c4pm")
    assert pm_h.image_id == 3 and pm_h.camera_id == 3 and pm_h.ray_grid_id == "v2_pi4_image_25"

    # Verify lifted local XYZ from renumbered v2 matches original read-only v4 frame 25 bit-exact
    with (
        point_map.read_point_map(REAL_V4_RAY_DIR, 25, allow_legacy=False) as src_pm,
        point_map.read_point_map(v2_renum, 3, allow_legacy=False) as dst_pm,
    ):
        src_rg = ray_depth.read_ray_grid(REAL_V4_RAY_DIR, "pi4_image_25")
        dst_rg = ray_depth.read_ray_grid(v2_renum, "v2_pi4_image_25")
        src_xyz, src_ok = point_map.lift_point_map_to_local_xyz(src_pm, ray_grid=src_rg)
        dst_xyz, dst_ok = point_map.lift_point_map_to_local_xyz(dst_pm, ray_grid=dst_rg)
        assert np.array_equal(src_ok, dst_ok)
        assert np.array_equal(src_xyz, dst_xyz)

    # 4. Colliding-window merge_v2_dirs (two compacted 3-frame windows sharing IDs 1..3)
    w1 = tmp_path / "win1"
    w2 = tmp_path / "win2"
    crop_v2_dir(v2_50, w1, image_ids=[1, 2, 3], drop_unused_cameras=True, compact_ids=True)
    crop_v2_dir(v2_50, w2, image_ids=[48, 49, 50], drop_unused_cameras=True, compact_ids=True)
    merged_v4 = tmp_path / "real_v4_merged"
    _, m_remaps = merge_v2_dirs([w1, w2], merged_v4, id_conflict="offset")
    assert validate_v2_dir(merged_v4, check_optional_sidecars=True, check_sidecar_arrays=True) == []
    assert len(read_v2_model(merged_v4).images) == 6
    assert len(ray_depth.load_ray_grids_manifest(merged_v4)) == 6
    assert set(m_remaps[0].ray_grids.values()).isdisjoint(m_remaps[1].ray_grids.values())

    # 5. Strip point_maps while preserving ray_grids
    stripped_v4 = tmp_path / "real_v4_stripped"
    strip_point_maps(v2_renum, stripped_v4)
    assert not (stripped_v4 / "point_maps.json").exists()
    assert (stripped_v4 / "ray_grids.json").is_file()
    assert validate_v2_dir(stripped_v4, check_optional_sidecars=True) == []

    # 6. Prove real source v4 artifact is 100% untouched
    assert _dir_sig(REAL_V4_RAY_DIR) == sig_before


# --------------------------------------------------------------------------- #
# 11. Optional 5th native standard table: SensorV2 (sensors.bin, C4V2SEN\x00)
# --------------------------------------------------------------------------- #
def test_sensors_zoom_shared_camera_unknown_zero_id_random_access_and_preview(tmp_path):
    """Verify zooming multi-intrinsics on 1 sensor, shared camera across 2 sensors,
    unknown sensor (None), non-contiguous IDs including 0, binary framing, random access,
    custom sensor extensions, and preview compatibility."""
    m = ModelV2(
        manifest=ManifestV2(
            clock_domain="utc_ntp",
            time_convention="mid_exposure",
            length_unit="meter",
            meters_per_unit=1.0,
        )
    )
    assert "sensors" not in m.manifest.tables

    # Non-contiguous sensor IDs including 0, None name, and duplicate alias names
    m.add_sensor(SensorV2(sensor_id=0, name=None))
    assert m.manifest.tables["sensors"] == DEFAULT_SENSORS_TABLE_PATH
    m.add_sensor(SensorV2(sensor_id=7, name="rig_left"))
    m.add_sensor(SensorV2(sensor_id=42, name="rig_left"))  # duplicate alias allowed

    # Per-frame zooming cameras (100, 101) + ray_grid camera (102) + shared camera (200)
    m.add_camera(CameraV2(100, 640, 480, "parametric", "PINHOLE", (500.0, 500.0, 320.0, 240.0)))
    m.add_camera(CameraV2(101, 640, 480, "parametric", "PINHOLE", (850.0, 850.0, 320.0, 240.0)))
    m.add_camera(CameraV2(102, 640, 480, "ray_grid", ray_grid_id="rg_zoom_2"))
    m.add_camera(CameraV2(200, 640, 480, "parametric", "PINHOLE", (600.0, 600.0, 320.0, 240.0)))

    # Sensor 0 zooms across 3 distinct cameras (100, 101, 102)
    m.add_image(
        ImageV2(
            1,
            100,
            "s0/f0.jpg",
            True,
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            time_ns=0,
            points2D=[Point2DV2(10.5, 20.5)],
            sensor_id=0,
        )
    )
    m.add_image(
        ImageV2(
            2,
            101,
            "s0/f1.jpg",
            True,
            (1.0, 0.0, 0.0, 0.0),
            (0.1, 0.0, 0.0),
            time_ns=33_333_333,
            sensor_id=0,
        )
    )
    m.add_image(
        ImageV2(
            3,
            102,
            "s0/f2.jpg",
            registered=False,
            time_ns=66_666_666,
            ray_grid_id="rg_zoom_2",
            sensor_id=0,
        )
    )
    # Different physical sensors (7 and 42) sharing the exact same camera_id=200
    m.add_image(
        ImageV2(
            4,
            200,
            "s7/f0.jpg",
            True,
            (1.0, 0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            time_ns=0,
            sensor_id=7,
        )
    )
    m.add_image(
        ImageV2(
            5,
            200,
            "s42/f0.jpg",
            True,
            (1.0, 0.0, 0.0, 0.0),
            (2.0, 0.0, 0.0),
            time_ns=0,
            sensor_id=42,
        )
    )
    # Unknown physical sensor (sensor_id=None) alongside known sensors
    m.add_image(
        ImageV2(
            6,
            200,
            "unknown/f0.jpg",
            True,
            (1.0, 0.0, 0.0, 0.0),
            (3.0, 0.0, 0.0),
            time_ns=0,
            extensions={"source_observation_id": "cam_unknown@0"},
            sensor_id=None,
        )
    )

    out = tmp_path / "five_table_sensors"
    write_v2_model(out, m)
    assert validate_v2_dir(out) == []

    # Verify exact binary header magic C4V2SEN\x00 and record count
    sen_hdr = read_table_header(out / "sensors.bin", "sensors")
    assert sen_hdr.magic == b"C4V2SEN\x00" == TABLE_MAGICS["sensors"]
    assert sen_hdr.record_count == 3

    # Verify images.bin 0x20 flag & exact wire layout (sensor_id after ray_grid_id, before p2d)
    raw_img = (out / "images.bin").read_bytes()
    img_hdr = read_table_header(out / "images.bin", "images")
    img_recs: dict[int, bytes] = {}
    for i in range(img_hdr.record_count):
        rid, off, length = _INDEX_ENTRY.unpack_from(
            raw_img, img_hdr.index_offset + i * _INDEX_ENTRY.size
        )
        img_recs[rid] = raw_img[off : off + length]
    # Image 3 has ray_grid_id="rg_zoom_2" + sensor_id=0 + 0 points2D
    flags_3 = struct.unpack_from("<IIBBH", img_recs[3], 0)[2]
    assert flags_3 & 0x10  # has_ray_grid
    assert flags_3 & 0x20  # has_sensor (even though sensor_id == 0!)
    # Image 6 has sensor_id=None -> 0x20 flag MUST be clear
    flags_6 = struct.unpack_from("<IIBBH", img_recs[6], 0)[2]
    assert (flags_6 & 0x20) == 0

    # Roundtrip + O(log N) random access on sensors.bin
    loaded = read_v2_model(out)
    assert sorted(loaded.sensors) == [0, 7, 42]
    assert loaded.sensors[0].name is None
    assert loaded.sensors[7].name == "rig_left"
    assert loaded.sensors[42].name == "rig_left"
    assert loaded.images[1].sensor_id == 0
    assert loaded.images[2].sensor_id == 0
    assert loaded.images[3].sensor_id == 0
    assert loaded.images[4].sensor_id == 7
    assert loaded.images[5].sensor_id == 42
    assert loaded.images[6].sensor_id is None

    with open_v2_table(out, "sensors") as srdr:
        assert len(srdr) == 3
        assert srdr.read_ids() == [0, 7, 42]
        assert srdr.get(0) == SensorV2(0, None)
        assert srdr.get(42) == SensorV2(42, "rig_left")
        assert srdr.get(99) is None
        assert srdr.contains(7)
        assert not srdr.contains(99)

    # Low-cost preview check: preview reads 5-table v2 model with sensors cleanly
    pinfo = preview.inspect_components(out)
    assert pinfo.format == "colmap4d.v2"
    assert pinfo.images_count == 6
    cpage = preview.read_camera_page(out)
    assert cpage.total == 6
    assert len(cpage.images) == 5  # 5 posed + 1 unposed
    pfiles = preview.preview_files(out, part="cameras")
    assert pfiles.total == 6

    # Custom extension on sensors table roundtrips with custom registry and skips on default
    base = load_field_registry()
    tables = {
        t: base.table_fields(t) for t in ("cameras", "images", "points3D", "tracks", "sensors")
    }
    tables["sensors"]["mount_slot"] = FieldSpec("sensors", "mount_slot", "string")
    custom_reg = FieldRegistry(tables)
    with use_field_registry(custom_reg):
        mc = ModelV2()
        mc.add_sensor(SensorV2(0, "s0", extensions={"mount_slot": "bay_A"}))
    out_ext = tmp_path / "sensors_custom_ext"
    write_v2_model(out_ext, mc, registry=custom_reg)
    assert read_v2_model(out_ext, registry=custom_reg).sensors[0].extensions == {
        "mount_slot": "bay_A"
    }
    assert read_v2_model(out_ext).sensors[0].extensions == {}


def test_sensors_validation_bad_names_dangling_truncation_and_legacy_four_table(tmp_path):
    # Invalid SensorV2 names rejected
    for bad_name in ("", "   ", "\t\n", "cam\x000", 123):
        with pytest.raises(ValueError):
            SensorV2(0, name=bad_name)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SensorV2(-1)
    with pytest.raises(ValueError):
        SensorV2(True)  # type: ignore[arg-type]

    # Four-table v2 model (no sensors declared): no sensors.bin written, reads with None (no guess)
    m4 = _timed_model()
    m4.images[101].extensions["source_observation_id"] = "cam01@0"
    d4 = tmp_path / "legacy_4table"
    write_v2_model(d4, m4)
    assert not (d4 / "sensors.bin").exists()
    raw_m4 = json.loads((d4 / "manifest.json").read_text(encoding="utf-8"))
    assert "sensors" not in raw_m4["tables"]
    loaded4 = read_v2_model(d4)
    assert loaded4.sensors == {}
    assert loaded4.images[101].sensor_id is None
    with pytest.raises(KeyError):
        open_v2_table(d4, "sensors")

    # remove_sensor guards active image references unless detach_images=True
    m5 = _timed_model()
    m5.add_sensor(SensorV2(0, "camA"))
    m5.images[101].sensor_id = 0
    with pytest.raises(ValueError, match="referenced by 1 image"):
        m5.remove_sensor(0)
    m5.remove_sensor(0, detach_images=True)
    assert m5.sensors == {}
    assert m5.images[101].sensor_id is None

    # Dangling ImageV2.sensor_id caught by add_image and validate_v2_model
    with pytest.raises(ValueError, match="missing sensor_id"):
        m5.add_image(
            ImageV2(102, 10, "x.jpg", True, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), sensor_id=99)
        )
    m5.images[101].sensor_id = 99
    assert "v2.image_missing_sensor" in {p.code for p in validate_v2_model(m5)}

    # Declared manifest.tables['sensors'] missing file or truncated/corrupt -> v2.sensors_invalid
    m_ok = _timed_model()
    m_ok.add_sensor(SensorV2(5, "camB"))
    m_ok.images[101].sensor_id = 5
    d_ok = tmp_path / "bad_sensors_file"
    write_v2_model(d_ok, m_ok)

    # 1) Missing sensors.bin when declared
    d_miss = tmp_path / "missing_sensors_bin"
    shutil.copytree(d_ok, d_miss)
    (d_miss / "sensors.bin").unlink()
    assert "v2.sensors_invalid" in {p.code for p in validate_v2_dir(d_miss)}
    with pytest.raises(FileNotFoundError):
        read_v2_model(d_miss)

    # 2) Truncated sensors.bin
    d_trunc = tmp_path / "trunc_sensors_bin"
    shutil.copytree(d_ok, d_trunc)
    orig = (d_trunc / "sensors.bin").read_bytes()
    (d_trunc / "sensors.bin").write_bytes(orig[:-3])
    assert "v2.sensors_invalid" in {p.code for p in validate_v2_dir(d_trunc)}

    # 3) Wrong magic in sensors.bin
    d_magic = tmp_path / "magic_sensors_bin"
    shutil.copytree(d_ok, d_magic)
    (d_magic / "sensors.bin").write_bytes(b"C4V2CAM\x00" + orig[8:])
    assert "v2.sensors_invalid" in {p.code for p in validate_v2_dir(d_magic)}

    # 4) Whitespace-only name tampered into sensors.bin payload
    d_ws = tmp_path / "ws_sensors_bin"
    shutil.copytree(d_ok, d_ws)
    tampered = bytearray(orig)
    idx_name = tampered.index(b"camB")
    tampered[idx_name : idx_name + 4] = b"    "
    (d_ws / "sensors.bin").write_bytes(bytes(tampered))
    assert "v2.sensors_invalid" in {p.code for p in validate_v2_dir(d_ws)}


def test_sensors_renumber_crop_merge_and_strip_point_maps(tmp_path):
    np = pytest.importorskip("numpy")

    def _make_seg_with_sensors(out_dir: Path, *, t_off: int) -> None:
        m = ModelV2(
            manifest=ManifestV2(
                clock_domain="utc_ntp",
                time_convention="mid_exposure",
                length_unit="meter",
                meters_per_unit=1.0,
            )
        )
        m.add_sensor(SensorV2(0, "shared_alias"))
        m.add_sensor(SensorV2(5, "unused_sensor"))
        m.add_camera(CameraV2(10, 8, 6, "parametric", "PINHOLE", (8.0, 8.0, 4.0, 3.0)))
        m.add_camera(CameraV2(11, 8, 6, "parametric", "PINHOLE", (12.0, 12.0, 4.0, 3.0)))
        m.add_image(
            ImageV2(
                100,
                10,
                "f0.jpg",
                True,
                (1.0, 0.0, 0.0, 0.0),
                (0.0, 0.0, 0.0),
                time_ns=t_off,
                point_map_id=100,
                sensor_id=0,
            )
        )
        m.add_image(
            ImageV2(
                101,
                11,
                "f1.jpg",
                True,
                (1.0, 0.0, 0.0, 0.0),
                (0.1, 0.0, 0.0),
                time_ns=t_off + 10_000_000,
                sensor_id=0,
            )
        )
        m.add_image(
            ImageV2(
                102,
                11,
                "f2.jpg",
                True,
                (1.0, 0.0, 0.0, 0.0),
                (0.2, 0.0, 0.0),
                time_ns=t_off + 20_000_000,
                sensor_id=None,
            )
        )
        write_v2_model(out_dir, m)
        point_map.write_unified_point_map(
            out_dir,
            image_id=100,
            camera_id=10,
            pixel_domain=ray_depth.PixelDomain.identity(8, 6),
            fields=("X", "Y", "Z"),
            xyz=np.ones((6, 8, 3), dtype=np.float32),
            meters_per_unit=1.0,
            length_unit="meter",
            time_source="inherit_image",
        )

    s1 = tmp_path / "seg1"
    s2 = tmp_path / "seg2"
    _make_seg_with_sensors(s1, t_off=0)
    _make_seg_with_sensors(s2, t_off=100_000_000)

    # 1. Merge: cross-source sensors stay independent (NO auto-merge by ID or alias name!)
    with pytest.raises(ValueError, match="sensor=True"):
        # Make cameras/images disjoint so only sensor_id collides under preserve
        m_a = read_v2_model(s1)
        m_b, _ = renumber_v2_model(read_v2_model(s2), camera_offset=100, image_offset=100)
        merge_v2_models([m_a, m_b], id_conflict="preserve")

    merged_dir = tmp_path / "merged"
    _, remaps = merge_v2_dirs([s1, s2], merged_dir, id_conflict="offset")
    assert validate_v2_dir(merged_dir, check_optional_sidecars=True) == []
    m_merged = read_v2_model(merged_dir)
    # 2 sensors per segment -> 4 distinct sensors (same alias "shared_alias" NOT merged!)
    assert len(m_merged.sensors) == 4
    s2_sen0 = remaps[1].sensors[0]
    assert s2_sen0 != 0
    assert m_merged.sensors[0].name == "shared_alias"
    assert m_merged.sensors[s2_sen0].name == "shared_alias"
    assert m_merged.images[100].sensor_id == 0
    assert m_merged.images[remaps[1].images[100]].sensor_id == s2_sen0
    assert m_merged.images[remaps[1].images[102]].sensor_id is None

    # 2. Renumber (explicit sensor_id_map & compact)
    renum_dir = tmp_path / "renum"
    _, rmap = renumber_v2_dir(s1, renum_dir, sensor_id_map={0: 70, 5: 75})
    assert validate_v2_dir(renum_dir, check_optional_sidecars=True) == []
    m_renum = read_v2_model(renum_dir)
    assert rmap.sensors == {0: 70, 5: 75}
    assert sorted(m_renum.sensors) == [70, 75]
    assert m_renum.images[100].sensor_id == 70
    assert m_renum.images[102].sensor_id is None

    # 3. Crop: drop_unused_sensors=False keeps sensor 5; drop_unused_sensors=True drops it
    crop_keep = tmp_path / "crop_keep"
    crop_v2_dir(s1, crop_keep, image_ids=[100], drop_unused_sensors=False)
    assert sorted(read_v2_model(crop_keep).sensors) == [0, 5]

    crop_drop = tmp_path / "crop_drop"
    crop_v2_dir(s1, crop_drop, image_ids=[100], drop_unused_sensors=True)
    assert validate_v2_dir(crop_drop, check_optional_sidecars=True) == []
    assert sorted(read_v2_model(crop_drop).sensors) == [0]

    # Cropping to only sensor_id=None image with drop_unused_sensors=True omits sensors.bin
    crop_none = tmp_path / "crop_none"
    crop_v2_dir(s1, crop_none, image_ids=[102], drop_unused_sensors=True)
    assert not (crop_none / "sensors.bin").exists()
    assert validate_v2_dir(crop_none, check_optional_sidecars=True) == []

    # 4. strip_point_maps preserves sensors.bin and ImageV2.sensor_id
    stripped = tmp_path / "stripped"
    strip_point_maps(s1, stripped)
    assert not (stripped / "point_maps.json").exists()
    assert (stripped / "sensors.bin").is_file()
    assert validate_v2_dir(stripped, check_optional_sidecars=True) == []
    m_str = read_v2_model(stripped)
    assert sorted(m_str.sensors) == [0, 5]
    assert m_str.images[100].sensor_id == 0
    assert m_str.images[102].sensor_id is None
