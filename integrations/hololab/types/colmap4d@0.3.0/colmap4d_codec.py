from __future__ import annotations

import hashlib
import json
import math
import shutil
import struct
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property
from pathlib import Path, PurePosixPath

import numpy as np
from colmap4d_cams_codec import (
    check_clock,
    check_pose,
    int64,
    read_cameras,
    read_declared_clock,
    read_image_times,
    read_poses,
    require,
    table,
    uint,
)
from colmap4d_images_codec import inspect_pixels
from colmap4d_point_cloud_codec import Samples
from hololab.array_values import SliceableArrayValue
from hololab.typed_values import Colmap4D, Image
from PIL import Image as Pixels

from colmap4d import colmap_io as cio
from colmap4d.arrays import read_image_headers


@dataclass(frozen=True)
class Frame:
    camera: cio.Camera
    pose: cio.Image
    timestamp: int
    pixels: Image


@dataclass(frozen=True)
class TimedScene(Colmap4D, SliceableArrayValue["TimedScene"]):
    frames: tuple[Frame, ...]
    samples: Samples
    clock_domain: str
    selection: tuple[int, ...] | None = None

    @classmethod
    def read(cls, path, *, spec, io):
        del spec, io
        sparse = next(
            (
                p
                for p in (path / "sparse/0", path / "sparse", path)
                if any((p / f"cameras.{ext}").is_file() for ext in ("bin", "txt"))
            ),
            None,
        )
        require(sparse is not None, "missing COLMAP sparse model")
        clock = read_declared_clock(sparse)
        cameras = read_cameras(table(sparse, "cameras"))
        poses = read_poses(table(sparse, "images"))
        times = read_image_times(table(sparse, "times"))
        require(times.keys() == poses.keys(), "times must exactly cover image IDs")
        require(all(uint(i, 32) for i in cameras), "invalid camera ID")
        pixels = (path / "images").resolve()
        names = set()
        frames = []
        for iid, pose in poses.items():
            rel = PurePosixPath(pose.name)
            require(
                pose.name
                and "\\" not in pose.name
                and "\0" not in pose.name
                and not rel.is_absolute()
                and ".." not in rel.parts
                and rel.as_posix() == pose.name
                and pose.name not in names,
                "unsafe or duplicate image NAME",
            )
            source = pixels / pose.name
            require(
                source.is_file() and not source.is_symlink() and pixels in source.resolve().parents,
                f"missing or external image: {pose.name}",
            )
            require(pose.camera_id in cameras, "image references a missing camera")
            names.add(pose.name)
            frames.append(Frame(cameras[pose.camera_id], pose, times[iid], Image(source)))
        return cls(path, tuple(frames), Samples.read(sparse), clock)

    def validate(self, *, spec):
        del spec
        if self.selection is not None:
            require(bool(self.selection), "cannot select an empty exposure subset")
            return
        check_clock(self.clock_domain)
        require(
            len({frame.pose.id for frame in self.frames}) == len(self.frames), "duplicate image ID"
        )
        for frame in self.frames:
            require(
                uint(frame.pose.id, 32)
                and uint(frame.camera.id, 32)
                and frame.camera.id == frame.pose.camera_id
                and int64(frame.timestamp),
                "invalid timed frame",
            )
            check_pose(frame.camera, frame.pose)
            inspect_pixels(frame.pixels, (frame.camera.width, frame.camera.height))
        self.samples.validate()

    @classmethod
    def element_type(cls):
        return cls

    @cached_property
    def exposure(self):
        return ExposureSource.read(self.root)

    def _positions(self):
        return range(len(self.exposure.groups)) if self.selection is None else self.selection

    def __len__(self):
        return len(self._positions())

    def at(self, position):
        return self.select(range(position, position + 1))

    def select(self, positions):
        source_positions = self._positions()
        chosen = tuple(source_positions[position] for position in positions)
        ids = {iid for position in chosen for iid in self.exposure.groups[position][1]}
        pts = self.exposure.points
        keep = np.isin(pts["image"], sorted(ids))
        samples = Samples(pts["xyz"][keep], pts["rgb"][keep], self.exposure.point_times["t"][keep])
        value = replace(
            self,
            selection=chosen,
            samples=samples,
            frames=tuple(frame for frame in self.frames if frame.pose.id in ids),
        )
        value.__dict__["exposure"] = self.exposure
        return value

    def write(self, path, *, spec, io):
        if self.selection is None:
            super().write(path, spec=spec, io=io)
        else:
            self.exposure.write(path, self.selection)


CHUNK = 262144
POINT = np.dtype(
    dict(
        names=["id", "xyz", "rgb", "error", "n", "image", "index"],
        formats=["<u8", ("<f8", 3), ("u1", 3), "<f8", "<u8", "<u4", "<u4"],
        offsets=[0, 8, 32, 35, 43, 51, 55],
        itemsize=59,
    )
)
PT = np.dtype([("id", "<u8"), ("t", "<i8")])
TM = np.dtype([("id", "<u4"), ("t", "<i8")])
OBS = np.dtype([("x", "<f8"), ("y", "<f8"), ("pid", "<u8")])


def binary_table(path, dtype):
    with path.open("rb") as f:
        raw = f.read(8)
    require(len(raw) == 8, f"truncated {path}")
    n = struct.unpack("<Q", raw)[0]
    require(path.stat().st_size == 8 + n * dtype.itemsize, f"noncanonical/truncated {path.name}")
    return (
        np.memmap(path, mode="r", offset=8, dtype=dtype, shape=(n,))
        if n
        else np.empty(0, dtype=dtype)
    )


def write_table(path, rows):
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(rows)))
        for start in range(0, len(rows), CHUNK):
            f.write(rows[start : start + CHUNK].tobytes())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(4 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


def files_digest(root):
    return {
        p.relative_to(root).as_posix(): sha(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and not any(x.startswith(".") for x in p.relative_to(root).parts)
    }


def images_index(path):
    headers = read_image_headers(path)
    records = {}
    observations = {}
    with path.open("rb") as f:
        require(struct.unpack("<Q", f.read(8))[0] == len(headers), "duplicate images")
        for iid in headers:
            start = f.tell()
            head = f.read(64)
            require(
                len(head) == 64 and struct.unpack_from("<I", head)[0] == iid, "invalid image header"
            )
            while True:
                c = f.read(1)
                require(c, "truncated image name")
                if c == b"\0":
                    break
            raw = f.read(8)
            require(len(raw) == 8, "truncated observations")
            n = struct.unpack("<Q", raw)[0]
            offset = f.tell()
            require(offset + n * 24 <= path.stat().st_size, "truncated observations")
            observations[iid] = (
                np.memmap(path, mode="r", offset=offset, dtype=OBS, shape=(n,))
                if n
                else np.empty(0, dtype=OBS)
            )
            f.seek(n * 24, 1)
            records[iid] = (start, f.tell() - start)
        require(f.tell() == path.stat().st_size, "trailing image bytes")
    return headers, records, observations


def read_exposure_tables(root):
    sparse = root / "sparse/0"
    pts = binary_table(sparse / "points3D.bin", POINT)
    pt = binary_table(sparse / "points_t.bin", PT)
    ts = binary_table(sparse / "times.bin", TM)
    headers, records, obs = images_index(sparse / "images.bin")
    require(headers, "empty image model")
    cameras = cio.read_cameras_bin(sparse / "cameras.bin")
    require(len(ts) == len(headers) and set(map(int, ts["id"])) == set(headers), "times coverage")
    times = {int(row["id"]): int(row["t"]) for row in ts}
    require(len(pt) == len(pts), "points_t coverage")
    previous = 0
    for start in range(0, len(pts), CHUNK):
        a = pts[start : start + CHUNK]
        t = pt[start : start + CHUNK]
        require(
            np.all(a["id"] > 0)
            and (not len(a) or a["id"][0] > previous)
            and np.all(a["id"][1:] > a["id"][:-1]),
            "point IDs must be unique and sorted",
        )
        previous = int(a["id"][-1]) if len(a) else previous
        require(np.all(a["n"] == 1), "exposure_groups requires single-source tracks")
        require(np.array_equal(a["id"], t["id"]), "points_t ID coverage/order")
        require(
            np.isfinite(a["xyz"]).all()
            and np.isfinite(a["error"]).all()
            and np.all(a["error"] >= 0),
            "nonfinite/invalid geometry",
        )
        for iid in np.unique(a["image"]):
            iid = int(iid)
            require(iid in times, "unknown track image")
            mask = a["image"] == iid
            idx = a["index"][mask]
            require(np.all(idx < len(obs[iid])), "track index out of range")
            require(
                np.array_equal(obs[iid]["pid"][idx], a["id"][mask]), "nonreciprocal point track"
            )
            require(np.all(t["t"][mask] == times[iid]), "source-frame time mismatch")
    for c in cameras.values():
        require(c.width > 0 and c.height > 0 and np.isfinite(c.params).all(), "invalid camera")
    names = set()
    references = 0
    for iid, im in headers.items():
        rel = PurePosixPath(im.name)
        require(
            im.name
            and not rel.is_absolute()
            and ".." not in rel.parts
            and "\\" not in im.name
            and rel.as_posix() == im.name
            and im.name not in names,
            "unsafe/duplicate NAME",
        )
        names.add(im.name)
        require(im.camera_id in cameras, "unknown camera")
        pixel = root / "images" / im.name
        require(
            pixel.is_file()
            and not pixel.is_symlink()
            and pixel.resolve().is_relative_to((root / "images").resolve()),
            "missing or external pixels",
        )
        require(
            np.isfinite(im.qvec + im.tvec).all() and abs(sum(q * q for q in im.qvec) - 1) < 1e-5,
            "invalid image pose",
        )
        with Pixels.open(pixel) as pix:
            pix.load()
            camera = cameras[im.camera_id]
            require(
                pix.mode in ("RGB", "RGBA") and pix.size == (camera.width, camera.height),
                "pixel format/resolution mismatch",
            )
        a = obs[iid]
        for start in range(0, len(a), CHUNK):
            chunk = a[start : start + CHUNK]
            require(
                np.isfinite(chunk["x"]).all() and np.isfinite(chunk["y"]).all(),
                "nonfinite observation",
            )
            mask = chunk["pid"] != 2**64 - 1
            pids = chunk["pid"][mask]
            indices = np.searchsorted(pts["id"], pids)
            require(np.all(indices < len(pts)), "unknown observation point")
            rows = pts[indices]
            require(
                np.array_equal(rows["id"], pids)
                and np.all(rows["image"] == iid)
                and np.array_equal(rows["index"], np.arange(start, start + len(chunk))[mask]),
                "nonreciprocal image observation",
            )
            references += len(pids)
    require(
        {
            p.relative_to(root / "images").as_posix()
            for p in (root / "images").rglob("*")
            if p.is_file()
        }
        == names,
        "pixel NAME bijection",
    )
    require(references == len(pts), "observation coverage")
    meta = json.loads((sparse / "time_meta.json").read_text())
    require(
        meta.get("time_unit") == "ns" and meta.get("clock_domain"),
        "explicit ns clock domain required",
    )
    return pts, pt, ts, headers, records, meta


def copy_image_records(path, output, records):
    with path.open("rb") as src, output.open("wb") as dst:
        dst.write(struct.pack("<Q", len(records)))
        for offset, size in records:
            src.seek(offset)
            while size:
                block = src.read(min(size, 4 * 1024 * 1024))
                require(block, "truncated image record")
                dst.write(block)
                size -= len(block)


@dataclass(frozen=True)
class ExposureSource:
    root: Path
    points: np.ndarray
    point_times: np.ndarray
    image_times: np.ndarray
    headers: dict
    records: dict
    groups: tuple
    namespace: str
    original_positions: tuple[int, ...]

    @classmethod
    def read(cls, root):
        pts, pt, ts, headers, records, _ = read_exposure_tables(root)
        by_time = {}
        for row in ts:
            by_time.setdefault(int(row["t"]), []).append(int(row["id"]))
        groups = tuple((time, tuple(sorted(ids))) for time, ids in sorted(by_time.items()))
        hashes = files_digest(root)
        receipt = root / ".exposure-groups.json"
        positions = tuple(range(len(groups)))
        namespace = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
        if receipt.exists():
            evidence = json.loads(receipt.read_bytes())
            require(evidence["files"] == hashes, "modified exposure subset files")
            members = evidence["groups"]
            require(
                tuple((m["timestamp_ns"], tuple(m["image_ids"])) for m in members) == groups,
                "exposure subset membership mismatch",
            )
            positions = tuple(m["position"] for m in members)
            namespace = evidence["namespace"]
        require(
            isinstance(namespace, str)
            and len(namespace) == 64
            and all(c in "0123456789abcdef" for c in namespace)
            and all(type(p) is int and p >= 0 for p in positions)
            and tuple(sorted(set(positions))) == positions,
            "invalid exposure subset provenance",
        )
        return cls(root, pts, pt, ts, headers, records, groups, namespace, positions)

    def write(self, output, positions):
        require(positions, "cannot select an empty exposure subset")
        sparse = output / "sparse/0"
        sparse.mkdir(parents=True, exist_ok=False)
        source = self.root / "sparse/0"
        for name in ("cameras.bin", "time_meta.json"):
            shutil.copyfile(source / name, sparse / name)
        ids = sorted(iid for position in positions for iid in self.groups[position][1])
        copy_image_records(
            source / "images.bin", sparse / "images.bin", [self.records[i] for i in ids]
        )
        time_rows = self.image_times[np.isin(self.image_times["id"], ids)]
        write_table(sparse / "times.bin", np.sort(time_rows, order="id"))
        with (
            (sparse / "points3D.bin").open("wb") as points,
            (sparse / "points_t.bin").open("wb") as times,
        ):
            points.write(bytes(8))
            times.write(bytes(8))
            count = 0
            for start in range(0, len(self.points), CHUNK):
                rows = self.points[start : start + CHUNK]
                keep = np.isin(rows["image"], ids)
                points.write(rows[keep].tobytes())
                times.write(self.point_times[start : start + CHUNK][keep].tobytes())
                count += int(keep.sum())
            for stream in (points, times):
                stream.seek(0)
                stream.write(struct.pack("<Q", count))
        for iid in ids:
            name = self.headers[iid].name
            target = output / "images" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.root / "images" / name, target)
        groups = [
            dict(
                position=self.original_positions[p],
                timestamp_ns=self.groups[p][0],
                image_ids=self.groups[p][1],
            )
            for p in positions
        ]
        (output / ".exposure-groups.json").write_text(
            json.dumps(
                dict(namespace=self.namespace, groups=groups, files=files_digest(output)),
                sort_keys=True,
            )
        )


POINT_UNTRACKED = np.dtype(
    dict(
        names=["id", "xyz", "rgb", "error", "n"],
        formats=["<u8", ("<f8", 3), ("u1", 3), "<f8", "<u8"],
        offsets=[0, 8, 32, 35, 43],
        itemsize=51,
    )
)
POINT_HEADER = struct.Struct("<QdddBBBdQ")
TRACK_PAIR = struct.Struct("<II")


def _all_regular_files(root: Path) -> set[str]:
    found = set()
    stack = [root]
    while stack:
        current = stack.pop()
        for entry in current.iterdir():
            if entry.is_symlink():
                raise ValueError(f"image directory contains symlink: {entry}")
            if entry.is_dir():
                stack.append(entry)
            elif entry.is_file():
                found.add(entry.relative_to(root).as_posix())
            else:
                raise ValueError(f"image directory contains special file: {entry}")
    return found


def _validate_rig_image_file(pixel: Path, camera: cio.Camera) -> None:
    with pixel.open("rb") as stream:
        header = stream.read(29)
    with Pixels.open(pixel) as pix:
        require(
            getattr(pix, "n_frames", 1) == 1 and pix.size == (camera.width, camera.height),
            f"pixel resolution or frame-count mismatch: {pixel.name}",
        )
        if pix.format == "PNG" and len(header) == 29 and header[:8] == b"\x89PNG\r\n\x1a\n":
            bit_depth, color_type = header[24], header[25]
            require(
                bit_depth in (8, 16) and color_type in (2, 6),
                f"expected 8/16-bit RGB/RGBA PNG: {pixel.name}",
            )
        else:
            require(pix.mode in ("RGB", "RGBA"), f"expected RGB/RGBA pixels: {pixel.name}")


@dataclass(frozen=True)
class PointsIndex:
    path: Path
    count: int
    ids: np.ndarray
    times: np.ndarray
    untracked: np.ndarray | None
    offsets: np.ndarray | None
    sizes: np.ndarray | None
    track_images: tuple[frozenset[int], ...] | None


def _read_points_index(sparse: Path, obs: dict) -> PointsIndex:
    points_path = sparse / "points3D.bin"
    require(points_path.is_file(), "missing points3D.bin")
    with points_path.open("rb") as f:
        raw_count = f.read(8)
    require(len(raw_count) == 8, "truncated points3D.bin")
    n_pts = struct.unpack("<Q", raw_count)[0]
    file_size = points_path.stat().st_size

    if n_pts == 0:
        require(file_size == 8, "trailing bytes in empty points3D.bin")
        for iid, arr in obs.items():
            for start in range(0, len(arr), CHUNK):
                chunk = arr[start : start + CHUNK]
                require(
                    np.all(chunk["pid"] == cio.INVALID_POINT3D_ID),
                    f"image {iid} references missing point",
                )
        pt_path = sparse / "points_t.bin"
        if pt_path.is_file():
            pt = binary_table(pt_path, PT)
            require(len(pt) == 0, "points_t.bin count disagrees with empty points3D.bin")
        return PointsIndex(
            path=points_path,
            count=0,
            ids=np.empty(0, dtype="<u8"),
            times=np.empty(0, dtype="<i8"),
            untracked=np.empty(0, dtype=POINT_UNTRACKED),
            offsets=None,
            sizes=None,
            track_images=None,
        )

    pt_path = sparse / "points_t.bin"
    require(pt_path.is_file(), "missing points_t.bin; point timestamps are required")
    pt = binary_table(pt_path, PT)
    require(len(pt) == n_pts, "points_t.bin must cover points3D.bin exactly")

    fast_untracked = False
    untracked = None
    if file_size == 8 + n_pts * POINT_UNTRACKED.itemsize:
        candidate = np.memmap(
            points_path, mode="r", offset=8, dtype=POINT_UNTRACKED, shape=(n_pts,)
        )
        if all(not candidate["n"][start : start + CHUNK].any() for start in range(0, n_pts, CHUNK)):
            fast_untracked = True
            untracked = candidate

    if fast_untracked:
        prev_id = 0
        strictly_sorted = True
        for start in range(0, n_pts, CHUNK):
            a = untracked[start : start + CHUNK]
            require(
                np.all(a["id"] > 0) and np.all(a["id"] < cio.INVALID_POINT3D_ID),
                "invalid POINT3D_ID",
            )
            if strictly_sorted and (
                (len(a) and int(a["id"][0]) <= prev_id) or not np.all(a["id"][1:] > a["id"][:-1])
            ):
                strictly_sorted = False
            prev_id = int(a["id"][-1]) if len(a) else prev_id
            require(
                np.isfinite(a["xyz"]).all()
                and np.isfinite(a["error"]).all()
                and np.all((a["error"] >= 0) | (a["error"] == -1.0)),
                "nonfinite or invalid point geometry/error",
            )
        ids = untracked["id"]
        if not strictly_sorted:
            order = np.argsort(ids, kind="stable")
            sorted_ids = ids[order]
            require(np.all(sorted_ids[1:] > sorted_ids[:-1]), "duplicate POINT3D_ID")
            # Materialize in sorted ID order if unsorted
            untracked = untracked[order]
            ids = untracked["id"]
        for iid, arr in obs.items():
            for start in range(0, len(arr), CHUNK):
                chunk = arr[start : start + CHUNK]
                require(
                    np.isfinite(chunk["x"]).all() and np.isfinite(chunk["y"]).all(),
                    "nonfinite 2D observation",
                )
                require(
                    np.all(chunk["pid"] == cio.INVALID_POINT3D_ID),
                    f"image {iid} has observation for trackless point cloud",
                )
        offsets = None
        sizes = None
        track_images = None
    else:
        raw = np.memmap(points_path, mode="r", dtype="u1")
        buf = memoryview(raw)
        ids = np.empty(n_pts, dtype="<u8")
        offsets = np.empty(n_pts, dtype="<u8")
        sizes = np.empty(n_pts, dtype="<u8")
        track_images_list: list[frozenset[int]] = []
        used_obs: set[tuple[int, int]] = set()
        pos = 8
        total_tracks = 0
        for i in range(n_pts):
            require(pos + POINT_HEADER.size <= file_size, "truncated points3D.bin record")
            pid, x, y, z, _, _, _, err, track_len = POINT_HEADER.unpack_from(buf, pos)
            rec_size = POINT_HEADER.size + 8 * track_len
            require(pos + rec_size <= file_size, "truncated points3D.bin track")
            require(0 < pid < cio.INVALID_POINT3D_ID, "invalid POINT3D_ID")
            require(
                math.isfinite(x)
                and math.isfinite(y)
                and math.isfinite(z)
                and math.isfinite(err)
                and (err >= 0.0 if track_len > 0 else (err >= 0.0 or err == -1.0)),
                "nonfinite or invalid tracked point geometry/error",
            )
            t_pos = pos + POINT_HEADER.size
            seen_iids: set[int] = set()
            for _ in range(track_len):
                iid, obs_idx = TRACK_PAIR.unpack_from(buf, t_pos)
                t_pos += 8
                require(iid in obs, f"track references unknown IMAGE_ID {iid}")
                require(obs_idx < len(obs[iid]), f"track index out of range for IMAGE_ID {iid}")
                require(
                    int(obs[iid]["pid"][obs_idx]) == pid,
                    f"nonreciprocal point track for POINT3D_ID {pid}",
                )
                slot = (iid, obs_idx)
                require(slot not in used_obs, f"duplicate track observation slot {slot}")
                used_obs.add(slot)
                seen_iids.add(iid)
            ids[i] = pid
            offsets[i] = pos
            sizes[i] = rec_size
            track_images_list.append(frozenset(seen_iids))
            total_tracks += track_len
            pos += rec_size
        require(pos == file_size, "trailing bytes in points3D.bin")
        # Verify observation reciprocity from images side
        linked_obs = 0
        for arr in obs.values():
            for start in range(0, len(arr), CHUNK):
                chunk = arr[start : start + CHUNK]
                require(
                    np.isfinite(chunk["x"]).all() and np.isfinite(chunk["y"]).all(),
                    "nonfinite 2D observation",
                )
                linked_obs += int(np.sum(chunk["pid"] != cio.INVALID_POINT3D_ID))
        require(linked_obs == total_tracks, "nonreciprocal image observations")
        order = np.argsort(ids, kind="stable")
        if not np.all(ids[1:] > ids[:-1]):
            ids = ids[order]
            offsets = offsets[order]
            sizes = sizes[order]
            track_images_list = [track_images_list[int(j)] for j in order]
        require(np.all(ids[1:] > ids[:-1]), "duplicate POINT3D_ID")
        track_images = tuple(track_images_list)

    # Align points_t to sorted point IDs
    if np.array_equal(pt["id"], ids):
        aligned_times = np.asarray(pt["t"], dtype="<i8")
    else:
        pt_order = np.argsort(pt["id"], kind="stable")
        pt_ids = pt["id"][pt_order]
        require(np.all(pt_ids[1:] > pt_ids[:-1]), "duplicate points_t ID")
        require(np.array_equal(pt_ids, ids), "points_t IDs do not match points3D IDs")
        aligned_times = np.asarray(pt["t"][pt_order], dtype="<i8")

    return PointsIndex(
        path=points_path,
        count=n_pts,
        ids=ids,
        times=aligned_times,
        untracked=untracked,
        offsets=offsets,
        sizes=sizes,
        track_images=track_images,
    )


@dataclass(frozen=True)
class RigGroupEntry:
    group_id: int
    image_ids: tuple[int, ...]
    point_start_idx: int
    point_end_idx: int
    raw_row: dict


@dataclass(frozen=True)
class RigGroupSource:
    root: Path
    cameras: dict[int, cio.Camera]
    headers: dict[int, cio.Image]
    records: dict[int, tuple[int, int]]
    image_times: dict[int, int]
    points: PointsIndex
    meta: dict
    groups: tuple[RigGroupEntry, ...]

    @classmethod
    def read(cls, root: Path) -> RigGroupSource:
        sparse = root / "sparse/0"
        require(sparse.is_dir(), "missing sparse/0 directory")
        rg_path = root / "rig_groups.json"
        require(
            rg_path.is_file() and not rg_path.is_symlink(),
            "missing rig_groups.json; colmap4d@0.3.0 requires explicit rig group mapping",
        )
        meta_path = sparse / "time_meta.json"
        require(meta_path.is_file(), "missing time_meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        require(
            isinstance(meta, dict)
            and meta.get("time_unit") == "ns"
            and isinstance(meta.get("clock_domain"), str)
            and bool(meta["clock_domain"].strip())
            and isinstance(meta.get("time_convention"), str)
            and bool(meta["time_convention"].strip()),
            "time_meta.json must declare ns time_unit, time_convention, and clock_domain",
        )
        cameras = read_cameras(sparse / "cameras.bin")
        require(all(uint(i, 32) for i in cameras), "invalid camera ID")
        for cam in cameras.values():
            require(
                cam.width > 0
                and cam.height > 0
                and all(math.isfinite(v) for v in cam.params)
                and cam.params[0] > 0,
                f"invalid camera calibration for CAMERA_ID {cam.id}",
            )
        headers, records, obs = images_index(sparse / "images.bin")
        require(headers, "empty image model")
        ts = binary_table(sparse / "times.bin", TM)
        require(
            len(ts) == len(headers) and len(set(map(int, ts["id"]))) == len(headers),
            "times.bin must cover images.bin without duplicates",
        )
        image_times = {int(row["id"]): int(row["t"]) for row in ts}
        require(image_times.keys() == headers.keys(), "times.bin IDs disagree with images.bin")
        require(all(int64(t) for t in image_times.values()), "invalid int64 image timestamp")

        images_root = (root / "images").resolve()
        require(images_root.is_dir(), "missing images directory")
        names: set[str] = set()
        by_folder_stem: dict[str, dict[str, int]] = {}
        for iid, im in headers.items():
            require(uint(iid, 32), f"invalid IMAGE_ID {iid}")
            rel = PurePosixPath(im.name)
            require(
                im.name
                and not rel.is_absolute()
                and ".." not in rel.parts
                and "\\" not in im.name
                and "\0" not in im.name
                and rel.as_posix() == im.name
                and im.name not in names,
                f"unsafe or duplicate image NAME: {im.name}",
            )
            names.add(im.name)
            require(im.camera_id in cameras, f"unknown CAMERA_ID {im.camera_id}")
            check_pose(cameras[im.camera_id], im)
            pixel = root / "images" / im.name
            require(
                pixel.is_file()
                and not pixel.is_symlink()
                and pixel.resolve().is_relative_to(images_root),
                f"missing or external image file: {im.name}",
            )
            if len(rel.parts) == 2:
                folder_map = by_folder_stem.setdefault(rel.parts[0], {})
                stem = rel.stem
                if stem not in folder_map:
                    folder_map[stem] = iid
                else:
                    folder_map[stem] = -1  # mark ambiguous stem within folder
        require(_all_regular_files(images_root) == names, "images directory bijection mismatch")

        points_idx = _read_points_index(sparse, obs)

        raw_groups = json.loads(rg_path.read_text(encoding="utf-8"))
        require(
            isinstance(raw_groups, list) and len(raw_groups) > 0,
            "rig_groups.json must be a non-empty list",
        )

        devices = meta.get("devices") if isinstance(meta.get("devices"), dict) else None
        init_pt_meta = meta.get("initialization_point_time")
        init_pt_source = init_pt_meta.get("source") if isinstance(init_pt_meta, dict) else None

        entries: list[RigGroupEntry] = []
        covered_images: set[int] = set()
        covered_points = 0
        prev_group = -1
        prev_grid: int | None = None
        prev_point_end = 1

        for row in raw_groups:
            require(isinstance(row, dict), "rig_groups.json entries must be objects")
            gid = row.get("group")
            require(
                type(gid) is int and gid > prev_group,
                f"invalid or non-increasing rig group id: {gid}",
            )
            prev_group = gid
            if "grid_index" in row and row["grid_index"] is not None:
                grid = row["grid_index"]
                require(
                    type(grid) is int and grid >= 0 and (prev_grid is None or grid > prev_grid),
                    f"invalid or non-increasing grid_index for rig group {gid}",
                )
                prev_grid = grid

            members = row.get("rig_members")
            if members is not None:
                require(
                    isinstance(members, list) and len(members) > 0,
                    f"invalid rig_members for group {gid}",
                )
                seen_caps, seen_aliases = set(), set()
                for pos, m in enumerate(members):
                    require(
                        isinstance(m, dict)
                        and type(m.get("position")) is int
                        and m["position"] == pos
                        and isinstance(m.get("capId"), str)
                        and bool(m["capId"].strip())
                        and isinstance(m.get("alias"), str)
                        and bool(m["alias"].strip()),
                        f"invalid rig_member entry at group {gid} pos {pos}",
                    )
                    require(
                        m["capId"] not in seen_caps and m["alias"] not in seen_aliases,
                        f"duplicate capId or alias in rig group {gid}",
                    )
                    seen_caps.add(m["capId"])
                    seen_aliases.add(m["alias"])

            if "image_ids" in row and row["image_ids"] is not None:
                raw_iids = row["image_ids"]
                require(
                    isinstance(raw_iids, list)
                    and len(raw_iids) > 0
                    and all(type(i) is int and i in headers for i in raw_iids)
                    and len(set(raw_iids)) == len(raw_iids),
                    f"invalid image_ids for rig group {gid}",
                )
                if members is not None:
                    require(
                        len(raw_iids) == len(members),
                        f"image_ids length disagrees with rig_members for group {gid}",
                    )
                group_iids = tuple(raw_iids)
            else:
                require(
                    members is not None,
                    f"rig group {gid} requires explicit image_ids or rig_members",
                )
                folder = by_folder_stem.get(f"{gid:08d}")
                require(folder is not None, f"missing image folder {gid:08d} for rig group {gid}")
                resolved = []
                for pos in range(len(members)):
                    iid = folder.get(f"cam{pos:04d}")
                    require(
                        iid is not None and iid > 0,
                        f"missing or ambiguous image {gid:08d}/cam{pos:04d} for rig group {gid}",
                    )
                    resolved.append(iid)
                group_iids = tuple(resolved)

            if devices is not None and members is not None:
                for pos, (iid, m) in enumerate(zip(group_iids, members, strict=True)):
                    dev = devices.get(m["capId"])
                    require(
                        isinstance(dev, dict)
                        and dev.get("position") == pos
                        and dev.get("alias") == m["alias"],
                        f"rig group {gid} pos {pos} disagrees with time_meta devices",
                    )
                    allowed_cids = dev.get("camera_ids")
                    if allowed_cids is None and "shared_calibration_camera_id" in dev:
                        allowed_cids = [dev["shared_calibration_camera_id"]]
                    if allowed_cids is not None:
                        require(
                            headers[iid].camera_id in allowed_cids,
                            f"rig group {gid} image {iid} camera_id disagrees with device",
                        )

            overlap = covered_images.intersection(group_iids)
            require(not overlap, f"image IDs assigned to multiple rig groups: {sorted(overlap)}")
            covered_images.update(group_iids)

            pt_count = row.get("points")
            require(
                type(pt_count) is int and pt_count >= 0,
                f"invalid point count for rig group {gid}",
            )
            first_pid = row.get("first_point_id")
            pt_range = row.get("point_id_range")

            if pt_range is not None:
                require(
                    isinstance(pt_range, list)
                    and len(pt_range) == 2
                    and all(type(v) is int for v in pt_range)
                    and 1 <= pt_range[0] <= pt_range[1] <= cio.INVALID_POINT3D_ID
                    and pt_range[0] >= prev_point_end,
                    f"invalid or overlapping point_id_range for rig group {gid}",
                )
                lo, hi = pt_range
                if pt_count == 0:
                    require(first_pid is None, f"non-null first_point_id for empty rig group {gid}")
                    idx_start = int(np.searchsorted(points_idx.ids, lo, side="left"))
                    idx_end = int(np.searchsorted(points_idx.ids, hi, side="left"))
                    require(idx_start == idx_end, f"empty rig group {gid} range contains points")
                else:
                    require(lo < hi, f"empty point_id_range for non-empty rig group {gid}")
                    idx_start = int(np.searchsorted(points_idx.ids, lo, side="left"))
                    idx_end = int(np.searchsorted(points_idx.ids, hi, side="left"))
                    require(
                        idx_end - idx_start == pt_count,
                        f"rig group {gid} point count disagrees with range [{lo}, {hi})",
                    )
                    if first_pid is not None:
                        require(
                            first_pid == int(points_idx.ids[idx_start]),
                            f"rig group {gid} first_point_id disagrees with range start",
                        )
                prev_point_end = hi
            else:
                if pt_count == 0:
                    require(first_pid is None, f"non-null first_point_id for empty rig group {gid}")
                    idx_start = idx_end = 0
                else:
                    require(
                        type(first_pid) is int
                        and first_pid >= prev_point_end
                        and first_pid + pt_count <= cio.INVALID_POINT3D_ID,
                        f"invalid or overlapping first_point_id for rig group {gid}",
                    )
                    idx_start = int(np.searchsorted(points_idx.ids, first_pid, side="left"))
                    idx_end = idx_start + pt_count
                    require(
                        idx_end <= points_idx.count
                        and np.array_equal(
                            points_idx.ids[idx_start:idx_end],
                            np.arange(first_pid, first_pid + pt_count, dtype="<u8"),
                        ),
                        f"rig group {gid} points not contiguous from {first_pid}",
                    )
                    prev_point_end = first_pid + pt_count

            if points_idx.track_images is not None and idx_end > idx_start:
                group_iid_set = set(group_iids)
                for p_idx in range(idx_start, idx_end):
                    require(
                        points_idx.track_images[p_idx].issubset(group_iid_set),
                        f"rig group {gid} point {int(points_idx.ids[p_idx])} tracks outside group",
                    )

            pt_time_ns = row.get("point_time_ns")
            if pt_time_ns is not None:
                require(int64(pt_time_ns), f"invalid point_time_ns for rig group {gid}")
                if idx_end > idx_start:
                    require(
                        np.all(points_idx.times[idx_start:idx_end] == pt_time_ns),
                        f"rig group {gid} points_t disagrees with declared point_time_ns",
                    )
                if init_pt_source == "group_mean_image_mid_exposure":
                    expected_mean = round(
                        Fraction(sum(image_times[i] for i in group_iids), len(group_iids))
                    )
                    require(
                        expected_mean == pt_time_ns,
                        f"rig group {gid} point_time_ns disagrees with group mean image exposure",
                    )
                elif init_pt_source == "synchronized_frame_ns":
                    require(
                        all(image_times[i] == pt_time_ns for i in group_iids),
                        f"rig group {gid} image times disagree with synchronized_frame_ns",
                    )

            covered_points += idx_end - idx_start
            entries.append(
                RigGroupEntry(
                    group_id=gid,
                    image_ids=group_iids,
                    point_start_idx=idx_start,
                    point_end_idx=idx_end,
                    raw_row=dict(row),
                )
            )

        require(
            covered_images == headers.keys(),
            "rig_groups.json must partition every image in images.bin exactly",
        )
        require(
            covered_points == points_idx.count,
            "rig_groups.json must partition every point in points3D.bin exactly",
        )
        return cls(
            root=root,
            cameras=cameras,
            headers=headers,
            records=records,
            image_times=image_times,
            points=points_idx,
            meta=meta,
            groups=tuple(entries),
        )

    def write(self, output: Path, positions: tuple[int, ...]) -> None:
        require(bool(positions), "cannot select an empty rig group subset")
        sparse = output / "sparse/0"
        sparse.mkdir(parents=True, exist_ok=False)
        source = self.root / "sparse/0"
        shutil.copyfile(source / "cameras.bin", sparse / "cameras.bin")
        shutil.copyfile(source / "time_meta.json", sparse / "time_meta.json")

        selected_groups = [self.groups[p] for p in positions]
        selected_iids = sorted(iid for g in selected_groups for iid in g.image_ids)
        copy_image_records(
            source / "images.bin",
            sparse / "images.bin",
            [self.records[iid] for iid in selected_iids],
        )
        time_rows = np.empty(len(selected_iids), dtype=TM)
        time_rows["id"] = selected_iids
        time_rows["t"] = [self.image_times[iid] for iid in selected_iids]
        write_table(sparse / "times.bin", time_rows)

        total_points = sum(g.point_end_idx - g.point_start_idx for g in selected_groups)
        with (
            (sparse / "points3D.bin").open("wb") as pts_out,
            (sparse / "points_t.bin").open("wb") as pt_out,
        ):
            pts_out.write(struct.pack("<Q", total_points))
            pt_out.write(struct.pack("<Q", total_points))
            if total_points > 0:
                if self.points.untracked is not None:
                    for g in selected_groups:
                        for start in range(g.point_start_idx, g.point_end_idx, CHUNK):
                            stop = min(start + CHUNK, g.point_end_idx)
                            pts_out.write(self.points.untracked[start:stop].tobytes())
                            pt_chunk = np.empty(stop - start, dtype=PT)
                            pt_chunk["id"] = self.points.ids[start:stop]
                            pt_chunk["t"] = self.points.times[start:stop]
                            pt_out.write(pt_chunk.tobytes())
                else:
                    assert self.points.offsets is not None and self.points.sizes is not None
                    with self.points.path.open("rb") as pts_in:
                        for g in selected_groups:
                            lo, hi = g.point_start_idx, g.point_end_idx
                            for idx in range(lo, hi):
                                sz = int(self.points.sizes[idx])
                                pts_in.seek(int(self.points.offsets[idx]))
                                data = pts_in.read(sz)
                                require(len(data) == sz, "truncated point read")
                                pts_out.write(data)
                            if hi > lo:
                                pt_chunk = np.empty(hi - lo, dtype=PT)
                                pt_chunk["id"] = self.points.ids[lo:hi]
                                pt_chunk["t"] = self.points.times[lo:hi]
                                pt_out.write(pt_chunk.tobytes())

        for iid in selected_iids:
            name = self.headers[iid].name
            target = output / "images" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.root / "images" / name, target)

        out_rows = []
        for g in selected_groups:
            row = dict(g.raw_row)
            row["image_ids"] = list(g.image_ids)
            out_rows.append(row)
        (output / "rig_groups.json").write_text(
            json.dumps(out_rows, indent=2) + "\n", encoding="utf-8"
        )


@dataclass(frozen=True)
class RigGroupScene(Colmap4D, SliceableArrayValue["RigGroupScene"]):
    rig_source: RigGroupSource
    selection: tuple[int, ...] | None = None

    @classmethod
    def read(cls, path, *, spec, io):
        del spec, io
        source = RigGroupSource.read(path)
        return cls(path, source, None)

    @classmethod
    def element_type(cls):
        return cls

    def _positions(self) -> tuple[int, ...]:
        if self.selection is None:
            return tuple(range(len(self.rig_source.groups)))
        return self.selection

    def __len__(self) -> int:
        return len(self._positions())

    def at(self, position: int) -> RigGroupScene:
        return self.select(range(position, position + 1))

    def select(self, positions: range) -> RigGroupScene:
        source_positions = self._positions()
        chosen = tuple(source_positions[pos] for pos in positions)
        return replace(self, selection=chosen)

    def validate(self, *, spec) -> None:
        del spec
        positions = self._positions()
        require(bool(positions), "cannot select an empty rig group subset")
        for pos in positions:
            group = self.rig_source.groups[pos]
            for iid in group.image_ids:
                im = self.rig_source.headers[iid]
                cam = self.rig_source.cameras[im.camera_id]
                _validate_rig_image_file(self.root / "images" / im.name, cam)

    def write(self, path, *, spec, io) -> None:
        del spec, io
        self.rig_source.write(path, self._positions())
