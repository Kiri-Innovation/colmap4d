"""Tests for the experimental v0 opt-in per-image dense point map extension."""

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

from colmap4d import model, point_map, sidecar, validate

np = pytest.importorskip("numpy")

GOLDEN = Path(__file__).parent / "golden"
PLAIN = GOLDEN / "plain_colmap" / "sparse"
MIN_SCENE = GOLDEN / "minimal_scene" / "sparse"


def _make_valid_xyz(h: int = 3, w: int = 4, offset: float = 0.0) -> np.ndarray:
    arr = np.arange(h * w * 3, dtype=np.dtype("<f4")).reshape(h, w, 3) + np.float32(offset)
    return arr


# --------------------------------------------------------------------------- #
# Old models / backward compatibility / isolation from standard COLMAP & v1.0
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("model_dir", [PLAIN, MIN_SCENE])
def test_old_models_without_point_maps_return_empty_and_none(model_dir):
    idx = point_map.read_point_map_index(model_dir)
    assert idx == {"version": 1, "images": {}}
    assert point_map.load_point_map(model_dir, 1) is None
    assert point_map.load_point_map(model_dir, "1") is None


def test_point_maps_do_not_modify_standard_colmap_or_v1_sidecars(tmp_path):
    dst = tmp_path / "sparse"
    shutil.copytree(MIN_SCENE, dst)
    before = {p.name: p.read_bytes() for p in dst.iterdir() if p.is_file()}

    xyz = _make_valid_xyz(4, 5)
    point_map.write_point_map(dst, 1, xyz, meters_per_unit=1.0)

    for name, content in before.items():
        assert (dst / name).read_bytes() == content

    # v1.0 model loading and validation remain completely unaffected; points3D is untouched.
    mv = model.load_model_view(dst)
    assert mv.image_ids() == {1, 2, 3}
    assert mv.point_ids() == {1, 2, 3, 4, 5, 6}
    assert validate.exit_code(model.validate_full(dst)) == 0
    assert sidecar.load_sidecars(dst).times == sidecar.load_sidecars(MIN_SCENE).times


# --------------------------------------------------------------------------- #
# Round-trip, missing images, scale factor, and byte fidelity
# --------------------------------------------------------------------------- #
def test_roundtrip_multiple_images_and_missing_returns_none(tmp_path):
    xyz1 = _make_valid_xyz(2, 3, offset=1.0)
    xyz10 = _make_valid_xyz(5, 4, offset=100.0)

    point_map.write_point_map(tmp_path, 10, xyz10, meters_per_unit=None)
    point_map.write_point_map(tmp_path, 1, xyz1, meters_per_unit=0.001)

    idx = point_map.read_point_map_index(tmp_path)
    assert idx == {
        "version": 1,
        "images": {
            "1": {"width": 3, "height": 2, "meters_per_unit": 0.001},
            "10": {"width": 4, "height": 5, "meters_per_unit": None},
        },
    }
    # Keys in point_maps.json are deterministically sorted by numeric IMAGE_ID.
    assert list(idx["images"].keys()) == ["1", "10"]

    assert (tmp_path / "point_maps.json").is_file()
    assert (tmp_path / "point_maps" / "1.npy").is_file()
    assert (tmp_path / "point_maps" / "10.npy").is_file()

    loaded1 = point_map.load_point_map(tmp_path, 1)
    loaded10 = point_map.load_point_map(tmp_path, "10")
    assert loaded1 is not None and loaded10 is not None
    np.testing.assert_array_equal(loaded1, xyz1)
    np.testing.assert_array_equal(loaded10, xyz10)

    # Missing image returns None; unindexed orphan file also returns None.
    assert point_map.load_point_map(tmp_path, 2) is None
    np.save(tmp_path / "point_maps" / "99.npy", _make_valid_xyz(2, 2))
    assert point_map.load_point_map(tmp_path, 99) is None


def test_uint32_boundary_and_numpy_int_image_ids(tmp_path):
    xyz = _make_valid_xyz(1, 2)
    point_map.write_point_map(tmp_path, 0, xyz)
    point_map.write_point_map(tmp_path, np.uint32(4294967295), xyz, meters_per_unit=np.float32(2.5))

    idx = point_map.read_point_map_index(tmp_path)
    assert set(idx["images"]) == {"0", "4294967295"}
    assert idx["images"]["4294967295"]["meters_per_unit"] == 2.5
    np.testing.assert_array_equal(point_map.load_point_map(tmp_path, 0), xyz)
    np.testing.assert_array_equal(point_map.load_point_map(tmp_path, np.uint32(4294967295)), xyz)


def test_nan_invalid_samples_and_exact_float32_byte_fidelity(tmp_path):
    # Craft raw uint32 IEEE-754 bit patterns:
    # -0.0, +0.0, smallest subnormal, negative normal, largest finite, custom quiet NaN payload.
    bits = np.array(
        [
            [
                [0x80000000, 0x00000000, 0x00000001],
                [0xBF800000, 0x7F7FFFFF, 0x3E2AAAAB],
                [0x7FC12345, 0x7FC12345, 0x7FC12345],  # all-NaN with custom payload
            ],
            [
                [0xFFC00001, 0x7FC00002, 0x7FC0ABCD],  # all-NaN with distinct payloads
                [0xC2C80000, 0x00800000, 0x80000001],  # negative z, min normal, neg subnormal
                [0x3F800000, 0x40000000, 0x40400000],
            ],
        ],
        dtype=np.dtype("<u4"),
    )
    xyz = bits.view(np.dtype("<f4"))
    # Writing from a non-contiguous Fortran-order float32 view must preserve bits & write C-order.
    f_xyz = np.asfortranarray(xyz)
    assert not f_xyz.flags.c_contiguous

    point_map.write_point_map(tmp_path, 7, f_xyz)

    # Check on-disk .npy header directly: C-order, little-endian float32.
    from numpy.lib import format as npy_format

    with (tmp_path / "point_maps" / "7.npy").open("rb") as f:
        assert npy_format.read_magic(f) == (1, 0)
        shape, fortran_order, dtype = npy_format.read_array_header_1_0(f)
    assert shape == (2, 3, 3)
    assert fortran_order is False
    assert dtype.str == "<f4"

    loaded = point_map.load_point_map(tmp_path, 7, mmap_mode="r")
    assert loaded is not None
    assert loaded.dtype.str == "<f4"
    assert loaded.flags.c_contiguous
    assert np.array_equal(loaded.view(np.dtype("<u4")), bits)

    # An all-NaN point map is valid (no thresholding/interpolation).
    all_nan = np.full((3, 2, 3), np.nan, dtype=np.dtype("<f4"))
    point_map.write_point_map(tmp_path, 8, all_nan)
    loaded_nan = point_map.load_point_map(tmp_path, 8, mmap_mode=None)
    assert loaded_nan is not None
    assert np.isnan(loaded_nan).all()


# --------------------------------------------------------------------------- #
# Per-image lazy loading and mmap behavior
# --------------------------------------------------------------------------- #
def test_per_image_lazy_loading_and_mmap_modes(tmp_path, monkeypatch):
    xyz1 = _make_valid_xyz(3, 4, offset=1.0)
    xyz2 = _make_valid_xyz(3, 4, offset=50.0)
    point_map.write_point_map(tmp_path, 1, xyz1)
    point_map.write_point_map(tmp_path, 2, xyz2)

    # Corrupt image 2's file on disk; reading index and loading image 1 must never touch image 2.
    (tmp_path / "point_maps" / "2.npy").write_bytes(b"corrupt")

    idx = point_map.read_point_map_index(tmp_path)
    assert set(idx["images"]) == {"1", "2"}

    opened_files: list[Path] = []
    orig_load = np.load

    def tracking_load(file, *args, **kwargs):
        opened_files.append(Path(file))
        return orig_load(file, *args, **kwargs)

    monkeypatch.setattr(np, "load", tracking_load)

    arr_r = point_map.load_point_map(tmp_path, 1)  # default mmap_mode='r'
    assert isinstance(arr_r, np.memmap)
    assert arr_r.flags.writeable is False
    np.testing.assert_array_equal(arr_r, xyz1)
    assert opened_files == [tmp_path / "point_maps" / "1.npy"]

    arr_none = point_map.load_point_map(tmp_path, 1, mmap_mode=None)
    assert isinstance(arr_none, np.ndarray)
    assert not isinstance(arr_none, np.memmap)
    np.testing.assert_array_equal(arr_none, xyz1)

    arr_c = point_map.load_point_map(tmp_path, 1, mmap_mode="c")
    assert isinstance(arr_c, np.memmap)
    arr_c[0, 0, 0] = -999.0
    # Copy-on-write must not alter on-disk bytes.
    np.testing.assert_array_equal(point_map.load_point_map(tmp_path, 1), xyz1)

    # Write mmap modes are rejected and do not truncate the file.
    before_bytes = (tmp_path / "point_maps" / "1.npy").read_bytes()
    for bad_mode in ("r+", "w+", "rw", "a", 1):
        with pytest.raises(ValueError, match="mmap_mode"):
            point_map.load_point_map(tmp_path, 1, mmap_mode=bad_mode)
    assert (tmp_path / "point_maps" / "1.npy").read_bytes() == before_bytes


# --------------------------------------------------------------------------- #
# Zero-dependency core and optional NumPy behavior
# --------------------------------------------------------------------------- #
def test_core_import_does_not_import_numpy():
    code = (
        "import sys, colmap4d; "
        "assert 'numpy' not in sys.modules; "
        "assert 'colmap4d.point_map' not in sys.modules"
    )
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env = os.environ.copy()
    env["PYTHONPATH"] = (
        f"{src_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr


def test_read_index_works_without_numpy_and_array_ops_raise_import_error(tmp_path, monkeypatch):
    point_map.write_point_map(tmp_path, 1, _make_valid_xyz(2, 2), meters_per_unit=1.0)

    real_import = builtins.__import__

    def block_numpy(name, *args, **kwargs):
        if name == "numpy" or name.startswith("numpy."):
            raise ImportError("simulated missing numpy")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_numpy)

    # Index reading and unindexed lookup stay stdlib-only.
    idx = point_map.read_point_map_index(tmp_path)
    assert idx["images"]["1"] == {"width": 2, "height": 2, "meters_per_unit": 1.0}
    assert point_map.load_point_map(tmp_path, 999) is None

    with pytest.raises(ImportError, match="NumPy"):
        point_map.load_point_map(tmp_path, 1)
    with pytest.raises(ImportError, match="NumPy"):
        point_map.write_point_map(tmp_path, 2, _make_valid_xyz(2, 2))


# --------------------------------------------------------------------------- #
# Strict write validation (types, dimensions, invalid values, meters_per_unit)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "bad_id",
    [True, False, -1, 1 << 32, 1.5, None, "", "01", " 1", "1 ", "../1", "1/2", "+1", "-1", "abc"],
)
def test_invalid_image_ids_rejected(tmp_path, bad_id):
    xyz = _make_valid_xyz(2, 2)
    with pytest.raises(ValueError):
        point_map.write_point_map(tmp_path, bad_id, xyz)
    with pytest.raises(ValueError):
        point_map.load_point_map(tmp_path, bad_id)
    assert not (tmp_path / "point_maps.json").exists()
    assert not (tmp_path / "point_maps").exists()


@pytest.mark.parametrize(
    "bad_scale",
    [0, 0.0, -0.0, -1.0, float("nan"), float("inf"), float("-inf"), True, False, "1.0"],
)
def test_invalid_meters_per_unit_rejected(tmp_path, bad_scale):
    with pytest.raises(ValueError, match="meters_per_unit"):
        point_map.write_point_map(tmp_path, 1, _make_valid_xyz(2, 2), meters_per_unit=bad_scale)
    assert not (tmp_path / "point_maps.json").exists()


def test_write_rejects_bad_types_shapes_and_values(tmp_path):
    with pytest.raises(TypeError):
        point_map.write_point_map(tmp_path, 1, [[[1.0, 2.0, 3.0]]])

    for bad_arr in (
        np.zeros((2, 2, 3), dtype=np.float64),
        np.zeros((2, 2, 3), dtype=np.float16),
        np.zeros((2, 2, 3), dtype=np.int32),
        np.zeros((2, 2, 3), dtype=np.dtype(">f4")),
        np.empty((2, 2, 3), dtype=object),
        np.zeros((2, 3), dtype=np.float32),
        np.zeros((1, 2, 2, 3), dtype=np.float32),
        np.zeros((2, 2, 2), dtype=np.float32),
        np.zeros((2, 2, 4), dtype=np.float32),
        np.zeros((0, 2, 3), dtype=np.float32),
        np.zeros((2, 0, 3), dtype=np.float32),
    ):
        with pytest.raises(ValueError):
            point_map.write_point_map(tmp_path, 1, bad_arr)

    # +/-inf rejected
    for inf_val in (np.float32(np.inf), np.float32(-np.inf)):
        arr = _make_valid_xyz(2, 2)
        arr[1, 0, 2] = inf_val
        with pytest.raises(ValueError, match="inf"):
            point_map.write_point_map(tmp_path, 1, arr)

    # Partial NaN rejected (1 NaN or 2 NaNs in a pixel)
    for bad_pixel in (
        [np.nan, 1.0, 2.0],
        [1.0, np.nan, 2.0],
        [1.0, 2.0, np.nan],
        [np.nan, np.nan, 2.0],
        [np.nan, np.inf, np.nan],
    ):
        arr = _make_valid_xyz(2, 2)
        arr[0, 1] = np.array(bad_pixel, dtype=np.float32)
        with pytest.raises(ValueError):
            point_map.write_point_map(tmp_path, 1, arr)

    # Nothing created on disk after failed validations.
    assert list(tmp_path.iterdir()) == []


# --------------------------------------------------------------------------- #
# Write interruption and index consistency
# --------------------------------------------------------------------------- #
def test_write_interruption_during_npy_or_index_preserves_consistency(tmp_path, monkeypatch):
    xyz1 = _make_valid_xyz(2, 3, offset=1.0)
    xyz2 = _make_valid_xyz(4, 5, offset=20.0)
    point_map.write_point_map(tmp_path, 1, xyz1, meters_per_unit=1.0)

    # 1. Fail while writing temp index (before any os.replace).
    orig_write_tmp = point_map._write_temp_file_and_fsync
    calls = {"n": 0}

    def fail_second_tmp(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("simulated disk full during index write")
        return orig_write_tmp(*args, **kwargs)

    monkeypatch.setattr(point_map, "_write_temp_file_and_fsync", fail_second_tmp)
    with pytest.raises(OSError, match="disk full"):
        point_map.write_point_map(tmp_path, 2, xyz2)

    assert point_map.read_point_map_index(tmp_path)["images"] == {
        "1": {"width": 3, "height": 2, "meters_per_unit": 1.0}
    }
    assert not (tmp_path / "point_maps" / "2.npy").exists()
    assert not list(tmp_path.glob("*.tmp"))
    assert not list((tmp_path / "point_maps").glob("*.tmp"))

    # 2. Fail on second os.replace (after new 2.npy replaced, before point_maps.json replaced).
    monkeypatch.setattr(point_map, "_write_temp_file_and_fsync", orig_write_tmp)
    orig_replace = os.replace
    replace_calls = {"n": 0}

    def fail_index_replace(src, dst):
        replace_calls["n"] += 1
        if replace_calls["n"] == 2:
            raise OSError("simulated crash replacing point_maps.json")
        return orig_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_index_replace)
    with pytest.raises(OSError, match="replacing point_maps.json"):
        point_map.write_point_map(tmp_path, 2, xyz2)

    # Existing entry 1 intact; new unindexed 2.npy rolled back; no stray tmp files.
    assert point_map.read_point_map_index(tmp_path)["images"] == {
        "1": {"width": 3, "height": 2, "meters_per_unit": 1.0}
    }
    assert not (tmp_path / "point_maps" / "2.npy").exists()
    assert not list(tmp_path.glob("*.tmp"))
    assert not list((tmp_path / "point_maps").glob("*.tmp"))
    np.testing.assert_array_equal(point_map.load_point_map(tmp_path, 1), xyz1)


def test_write_refuses_to_overwrite_corrupt_existing_index(tmp_path):
    (tmp_path / "point_maps.json").write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed JSON"):
        point_map.write_point_map(tmp_path, 1, _make_valid_xyz(2, 2))
    assert not (tmp_path / "point_maps").exists()


# --------------------------------------------------------------------------- #
# Corrupt inputs: index JSON, .npy headers, payload, pickle, symlinks
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "raw_text",
    [
        "{bad json",
        "[]",
        json.dumps({"images": {}}),
        json.dumps({"version": 2, "images": {}}),
        json.dumps({"version": True, "images": {}}),
        json.dumps({"version": 1.0, "images": {}}),
        json.dumps({"version": "1", "images": {}}),
        json.dumps({"version": 1}),
        json.dumps({"version": 1, "images": []}),
        (
            '{"version": 1, "images": '
            '{"1": {"width": 2, "height": 2}, "1": {"width": 3, "height": 3}}}'
        ),
        '{"version": 1, "images": {"1": {"width": 2, "height": 2, "meters_per_unit": NaN}}}',
        '{"version": 1, "images": {"1": {"width": 2, "height": 2, "meters_per_unit": Infinity}}}',
        json.dumps({"version": 1, "images": {"../1": {"width": 2, "height": 2}}}),
        json.dumps({"version": 1, "images": {"01": {"width": 2, "height": 2}}}),
        json.dumps({"version": 1, "images": {"1": "not-an-object"}}),
        json.dumps({"version": 1, "images": {"1": {"width": 2}}}),
        json.dumps({"version": 1, "images": {"1": {"width": 0, "height": 2}}}),
        json.dumps({"version": 1, "images": {"1": {"width": True, "height": 2}}}),
        json.dumps({"version": 1, "images": {"1": {"width": 2.0, "height": 2}}}),
        json.dumps({"version": 1, "images": {"1": {"width": 2, "height": -1}}}),
        json.dumps(
            {"version": 1, "images": {"1": {"width": 2, "height": 2, "meters_per_unit": 0}}}
        ),
        json.dumps(
            {"version": 1, "images": {"1": {"width": 2, "height": 2, "meters_per_unit": -0.5}}}
        ),
        json.dumps(
            {"version": 1, "images": {"1": {"width": 2, "height": 2, "meters_per_unit": True}}}
        ),
        json.dumps(
            {"version": 1, "images": {"1": {"width": 2, "height": 2, "meters_per_unit": "1.0"}}}
        ),
    ],
)
def test_corrupt_index_json_rejected(tmp_path, raw_text):
    (tmp_path / "point_maps.json").write_text(raw_text, encoding="utf-8")
    with pytest.raises(ValueError):
        point_map.read_point_map_index(tmp_path)


def test_corrupt_index_invalid_utf8_and_non_file(tmp_path):
    (tmp_path / "point_maps.json").write_bytes(b"\xff\xfe\xfd")
    with pytest.raises(ValueError, match="UTF-8"):
        point_map.read_point_map_index(tmp_path)

    bad_dir = tmp_path / "dir_index"
    bad_dir.mkdir()
    (bad_dir / "point_maps.json").mkdir()
    with pytest.raises(ValueError, match="regular file"):
        point_map.read_point_map_index(bad_dir)

    not_a_dir = tmp_path / "file_model"
    not_a_dir.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="not a directory"):
        point_map.read_point_map_index(not_a_dir)


def test_load_rejects_corrupt_npy_files_and_pickle(tmp_path):
    point_map.write_point_map(tmp_path, 1, _make_valid_xyz(2, 3))
    npy_path = tmp_path / "point_maps" / "1.npy"
    good_bytes = npy_path.read_bytes()

    # 1. Missing indexed file -> FileNotFoundError
    npy_path.unlink()
    with pytest.raises(FileNotFoundError):
        point_map.load_point_map(tmp_path, 1)

    # 2. Pickled object array -> rejected before unpickling
    obj_arr = np.empty((2, 3, 3), dtype=object)
    obj_arr[...] = None
    np.save(npy_path, obj_arr, allow_pickle=True)
    with pytest.raises(ValueError, match="pickle|object"):
        point_map.load_point_map(tmp_path, 1)

    # 3. Big-endian float32 -> rejected
    np.save(npy_path, _make_valid_xyz(2, 3).astype(np.dtype(">f4")), allow_pickle=False)
    with pytest.raises(ValueError, match="<f4"):
        point_map.load_point_map(tmp_path, 1)

    # 4. float64 -> rejected
    np.save(npy_path, _make_valid_xyz(2, 3).astype(np.float64), allow_pickle=False)
    with pytest.raises(ValueError, match="<f4"):
        point_map.load_point_map(tmp_path, 1)

    # 5. Fortran-order float32 -> rejected
    np.save(npy_path, np.asfortranarray(_make_valid_xyz(2, 3)), allow_pickle=False)
    with pytest.raises(ValueError, match="Fortran"):
        point_map.load_point_map(tmp_path, 1)

    # 6. Shape mismatch with index (swapped H/W) -> rejected
    np.save(npy_path, _make_valid_xyz(3, 2), allow_pickle=False)
    with pytest.raises(ValueError, match="shape"):
        point_map.load_point_map(tmp_path, 1)

    # 7. Truncated file & trailing garbage bytes -> rejected
    npy_path.write_bytes(good_bytes[:-4])
    with pytest.raises(ValueError, match="file size"):
        point_map.load_point_map(tmp_path, 1)

    npy_path.write_bytes(good_bytes + b"\x00\x00\x00\x00")
    with pytest.raises(ValueError, match="file size"):
        point_map.load_point_map(tmp_path, 1)

    # 8. Invalid magic bytes -> rejected
    npy_path.write_bytes(b"not a numpy file at all")
    with pytest.raises(ValueError, match="magic"):
        point_map.load_point_map(tmp_path, 1)

    # 9. Hand-written .npy containing +inf or partial NaN -> rejected on load
    bad_inf = _make_valid_xyz(2, 3)
    bad_inf[0, 0, 1] = np.inf
    np.save(npy_path, bad_inf, allow_pickle=False)
    with pytest.raises(ValueError, match="inf"):
        point_map.load_point_map(tmp_path, 1)

    bad_partial_nan = _make_valid_xyz(2, 3)
    bad_partial_nan[1, 2] = np.array([np.nan, 0.5, 1.0], dtype=np.float32)
    np.save(npy_path, bad_partial_nan, allow_pickle=False)
    with pytest.raises(ValueError, match="partial-NaN"):
        point_map.load_point_map(tmp_path, 1)


def test_load_supports_npy_v3_header_and_rejects_symlinks(tmp_path):
    # Craft a valid .npy v3.0 file manually to verify v3 header parsing.
    arr = _make_valid_xyz(2, 2)
    header_str = "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 2, 3), }\n"
    header_bytes = header_str.encode("utf-8")
    pad = (-len(header_bytes) - 10) % 64
    header_bytes = header_bytes[:-1] + (b" " * pad) + b"\n"
    v3_bytes = (
        b"\x93NUMPY\x03\x00" + struct.pack("<I", len(header_bytes)) + header_bytes + arr.tobytes()
    )

    m = tmp_path / "v3_model"
    (m / "point_maps").mkdir(parents=True)
    (m / "point_maps" / "1.npy").write_bytes(v3_bytes)
    (m / "point_maps.json").write_text(
        json.dumps({"version": 1, "images": {"1": {"width": 2, "height": 2}}}),
        encoding="utf-8",
    )
    loaded = point_map.load_point_map(m, 1)
    assert loaded is not None
    np.testing.assert_array_equal(loaded, arr)

    # Reject symlinked .npy file
    outside = tmp_path / "outside.npy"
    np.save(outside, arr, allow_pickle=False)
    link_model = tmp_path / "sym_npy"
    point_map.write_point_map(link_model, 1, arr)
    (link_model / "point_maps" / "1.npy").unlink()
    (link_model / "point_maps" / "1.npy").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        point_map.load_point_map(link_model, 1)

    # Reject symlinked point_maps directory
    link_dir_model = tmp_path / "sym_dir"
    link_dir_model.mkdir()
    (link_dir_model / "point_maps.json").write_text(
        json.dumps({"version": 1, "images": {"1": {"width": 2, "height": 2}}}),
        encoding="utf-8",
    )
    (link_dir_model / "point_maps").symlink_to(m / "point_maps")
    with pytest.raises(ValueError, match="symlink"):
        point_map.load_point_map(link_dir_model, 1)

    # Reject symlinked point_maps.json
    link_idx_model = tmp_path / "sym_idx"
    link_idx_model.mkdir()
    (link_idx_model / "point_maps.json").symlink_to(m / "point_maps.json")
    with pytest.raises(ValueError, match="symlink"):
        point_map.read_point_map_index(link_idx_model)


def test_overwrite_existing_image_and_multichunk_validation(tmp_path):
    # Overwrite image 1 with a different shape and scale, preserving unknown top-level metadata.
    point_map.write_point_map(tmp_path, 1, _make_valid_xyz(2, 3), meters_per_unit=1.0)
    idx_path = tmp_path / "point_maps.json"
    raw = json.loads(idx_path.read_text(encoding="utf-8"))
    raw["experimental_note"] = "keep-me"
    idx_path.write_text(json.dumps(raw), encoding="utf-8")

    new_xyz = _make_valid_xyz(5, 6, offset=7.0)
    point_map.write_point_map(tmp_path, 1, new_xyz, meters_per_unit=None)
    idx = point_map.read_point_map_index(tmp_path)
    assert idx["experimental_note"] == "keep-me"
    assert idx["images"]["1"] == {"width": 6, "height": 5, "meters_per_unit": None}
    np.testing.assert_array_equal(point_map.load_point_map(tmp_path, 1), new_xyz)

    # Multi-chunk (>256 rows) validation catches partial-NaN in a later chunk.
    tall = np.zeros((300, 2, 3), dtype=np.dtype("<f4"))
    tall[299, 1] = np.array([np.nan, np.nan, np.nan], dtype=np.float32)
    point_map.write_point_map(tmp_path, 2, tall)
    loaded_tall = point_map.load_point_map(tmp_path, 2)
    assert loaded_tall is not None and np.isnan(loaded_tall[299, 1]).all()

    tall_bad = tall.copy()
    tall_bad[299, 1] = np.array([np.nan, 0.0, np.nan], dtype=np.float32)
    with pytest.raises(ValueError, match="partial-NaN"):
        point_map.write_point_map(tmp_path, 3, tall_bad)
