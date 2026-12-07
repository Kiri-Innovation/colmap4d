from __future__ import annotations

import struct
from dataclasses import dataclass
from math import isfinite

from hololab.typed_values import HType, require

from colmap4d import colmap_io as cio
from colmap4d import sidecar
from colmap4d.arrays import read_image_headers

COUNT = struct.Struct("<Q")


META = dict(colmap4d_spec="1.0", time_unit="ns", time_convention="mid_exposure")


def table(root, stem):
    for suffix in (".bin", ".txt"):
        path = root / (stem + suffix)
        if path.is_file():
            return path
    raise ValueError(f"missing {stem} in {root}")


def data_lines(path):
    with path.open(encoding="utf-8") as stream:
        yield from (line for line in stream if line.strip() and not line.lstrip().startswith("#"))


def count_header(path):
    with path.open("rb") as stream:
        raw = stream.read(COUNT.size)
    require(len(raw) == COUNT.size, f"truncated count: {path}")
    return COUNT.unpack(raw)[0]


def read_clock(root):
    value = sidecar.read_time_meta(root / "time_meta.json")
    require(
        isinstance(value, dict) and all(value.get(k) == v for k, v in META.items()),
        "time_meta.json must declare spec 1.0, ns and mid_exposure",
    )
    check_clock(value.get("clock_domain"))
    return value["clock_domain"]


def check_clock(clock):
    require(isinstance(clock, str) and bool(clock.strip()), "missing clock_domain")


def write_clock(root, clock):
    sidecar.write_time_meta(root / "time_meta.json", dict(META, clock_domain=clock))


def uint(value, bits):
    return type(value) is int and 0 <= value < 2**bits - 1


def int64(value):
    return type(value) is int and -(2**63) <= value < 2**63


def check_pose(camera, pose):
    model_id = cio._MODEL_NAME_TO_ID.get(camera.model)
    require(
        model_id is not None
        and len(camera.params) == cio._MODEL_NUM_PARAMS[model_id]
        and all(map(isfinite, camera.params))
        and camera.params[0] > 0
        and (
            camera.model.startswith("SIMPLE_")
            or camera.model in {"RADIAL", "RADIAL_FISHEYE"}
            or camera.params[1] > 0
        )
        and uint(camera.width, 64)
        and uint(camera.height, 64)
        and min(camera.width, camera.height) > 0,
        "invalid camera calibration",
    )
    require(
        len(pose.qvec) == 4
        and len(pose.tvec) == 3
        and all(map(isfinite, (*pose.qvec, *pose.tvec)))
        and abs(sum(q * q for q in pose.qvec) - 1) < 1e-4,
        "invalid image pose",
    )


def read_cameras(path):
    if path.suffix == ".txt":
        records = cio.read_cameras_txt(path)
        require(len(records) == sum(1 for _ in data_lines(path)), "duplicate camera ID")
        return records
    try:
        records = cio.read_cameras_bin(path)
    except (struct.error, KeyError) as exc:
        raise ValueError("invalid cameras.bin") from exc
    require(len(records) == count_header(path), "duplicate camera ID")
    require(
        path.stat().st_size == COUNT.size + sum(24 + 8 * len(c.params) for c in records.values()),
        "trailing camera bytes",
    )
    return records


def read_poses(path):
    if path.suffix == ".bin":
        poses = read_image_headers(path)
        require(len(poses) == count_header(path), "duplicate image ID")
        return poses
    # The reference text header reader drops blank lines, but a blank second
    # line is the standard representation of an image with zero observations.
    poses = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            columns = line.split(maxsplit=9)
            require(len(columns) == 10, "invalid images.txt header")
            iid = int(columns[0])
            require(iid not in poses, "duplicate image ID")
            poses[iid] = cio.Image(
                iid,
                columns[9].strip(),
                int(columns[8]),
                list(map(float, columns[1:5])),
                list(map(float, columns[5:8])),
                None,
                None,
            )
            observations = next(stream, None)
            require(observations is not None, "missing images.txt observation row")
            fields = observations.split()
            require(len(fields) % 3 == 0, "invalid images.txt observation row")
            for i in range(0, len(fields), 3):
                x, y, point = float(fields[i]), float(fields[i + 1]), int(fields[i + 2])
                require(
                    isfinite(x) and isfinite(y) and -1 <= point <= cio.INVALID_POINT3D_ID,
                    "invalid images.txt observation",
                )
    return poses


def read_image_times(path):
    if path.suffix == ".bin":
        require(
            path.stat().st_size == COUNT.size + count_header(path) * 12, "invalid times.bin length"
        )
        times = sidecar.read_times_bin(path, strict=True)
    else:
        times = sidecar.read_times_txt(path, strict=True)
    require(all(uint(i, 32) and int64(t) for i, t in times.items()), "invalid image time")
    return times


@dataclass(frozen=True)
class Cameras(HType):
    cameras: dict[int, cio.Camera]
    poses: dict[int, cio.Image]
    times: dict[int, int]
    clock_domain: str

    @classmethod
    def read(cls, path, *, spec, io):
        del spec, io
        return cls(
            cio.read_cameras_bin(path / "cameras.bin"),
            cio.read_images_bin(path / "images.bin"),
            read_image_times(path / "times.bin"),
            read_clock(path),
        )

    def validate(self, *, spec):
        del spec
        check_clock(self.clock_domain)
        require(
            self.cameras.keys() == self.poses.keys() == self.times.keys(),
            "camera coverage mismatch",
        )
        previous = -(2**63)
        for index in range(1, len(self.poses) + 1):
            require(index in self.poses, "noncanonical camera order")
            camera, pose, ns = self.cameras[index], self.poses[index], self.times[index]
            require(
                camera.id == pose.id == pose.camera_id == index
                and pose.name == f"pose_{index:016d}"
                and pose.xys == []
                and pose.point3D_ids == []
                and int64(ns)
                and ns >= previous,
                "invalid independent camera row",
            )
            check_pose(camera, pose)
            previous = ns

    def write(self, path, *, spec, io):
        del spec, io
        path.mkdir()
        cio.write_cameras_bin(path / "cameras.bin", self.cameras)
        cio.write_images_bin(path / "images.bin", self.poses)
        sidecar.write_times_bin(path / "times.bin", self.times)
        write_clock(path, self.clock_domain)
