from __future__ import annotations

import hashlib
import json
import shutil
import struct
from dataclasses import dataclass, replace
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
