from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np
from colmap4d_cams_codec import (
    COUNT,
    check_clock,
    count_header,
    data_lines,
    int64,
    read_clock,
    require,
    table,
    uint,
    write_clock,
)
from hololab.typed_values import HType

from colmap4d import colmap_io as cio

POINT = struct.Struct("<QdddBBBdQ")


POINT_FIELDS = [("id", "<u8"), ("xyz", "<f8", (3,)), ("rgb", "u1", (3,))]


POINT_RECORD = np.dtype(POINT_FIELDS + [("error", "<f8"), ("tracks", "<u8")])


POINT_TIME = np.dtype([("id", "<u8"), ("ns", "<i8")])


CHUNK = 262144


def monotonic(values, *, strict=False):
    compare = np.greater if strict else np.greater_equal
    for start in range(0, len(values) - 1, CHUNK):
        stop = min(start + CHUNK, len(values) - 1)
        if not compare(values[start + 1 : stop + 1], values[start:stop]).all():
            return False
    return True


def binary_points(path):
    count = count_header(path)
    size = path.stat().st_size
    payload = size - COUNT.size
    require(count <= payload // POINT.size, "truncated points3D.bin")
    if count == 0:
        require(payload == 0, "trailing point bytes")
        return np.empty(0, dtype=POINT_RECORD)
    stride, remainder = divmod(payload, count)
    raw = np.memmap(path, dtype="u1", mode="r")
    if not remainder and stride >= POINT.size and (stride - POINT.size) % 8 == 0:
        rows = np.ndarray(
            count, dtype=POINT_RECORD, buffer=raw, offset=COUNT.size, strides=(stride,)
        )
        if all(
            np.all(rows["tracks"][i : i + CHUNK] == (stride - POINT.size) // 8)
            for i in range(0, count, CHUNK)
        ):
            return rows
    # Variable-length tracks only affect offsets. Retain compact numeric fields
    # and skip each track without allocating observations or copying raw records.
    rows = np.empty(count, dtype=POINT_FIELDS)
    offset = COUNT.size
    for index in range(count):
        require(offset + POINT.size <= size, "truncated point header")
        pid, x, y, z, r, g, b, _, tracks = POINT.unpack_from(raw, offset)
        rows[index] = pid, (x, y, z), (r, g, b)
        offset += POINT.size + 8 * tracks
    require(offset == size, "invalid point track lengths")
    return rows


def text_points(path):
    def records():
        for line in data_lines(path):
            fields = line.split(maxsplit=8)
            require(len(fields) >= 8, "invalid points3D.txt row")
            pid = int(fields[0])
            rgb = tuple(map(int, fields[4:7]))
            require(uint(pid, 64) and all(0 <= c <= 255 for c in rgb), "invalid point ID or RGB")
            float(fields[7])  # Parse the format field even though the split discards it.
            if len(fields) == 9:
                track = fields[8].split()
                require(
                    len(track) % 2 == 0 and all(0 <= int(v) < 2**32 for v in track),
                    "invalid points3D.txt track",
                )
            yield pid, tuple(map(float, fields[1:4])), rgb

    return np.fromiter(records(), dtype=POINT_FIELDS)


def point_times(path, ids):
    if path.suffix == ".bin":
        count = count_header(path)
        require(
            count == len(ids) and path.stat().st_size == COUNT.size + count * POINT_TIME.itemsize,
            "points_t must exactly cover point IDs",
        )
        rows = (
            np.memmap(path, dtype=POINT_TIME, mode="r", offset=COUNT.size, shape=(count,))
            if count
            else np.empty(0, dtype=POINT_TIME)
        )
    else:

        def records():
            for line in data_lines(path):
                pid, ns = map(int, line.split())
                require(uint(pid, 64) and int64(ns), "invalid point time")
                yield pid, ns

        rows = np.fromiter(records(), dtype=POINT_TIME)
        require(len(rows) == len(ids), "points_t must exactly cover point IDs")

    if not len(ids):
        return rows["ns"]
    keys = rows["id"]
    key_order = None if monotonic(keys, strict=True) else np.argsort(keys, kind="stable")
    sorted_keys = keys if key_order is None else keys[key_order]
    require(monotonic(sorted_keys, strict=True), "duplicate points_t ID")
    if np.array_equal(ids, sorted_keys):
        return rows["ns"] if key_order is None else rows["ns"][key_order]

    # Join by source ID, writing ns back in physical point-table order.
    result = np.empty(len(ids), dtype="<i8")
    seen = np.zeros(len(ids), dtype=bool)
    for start in range(0, len(ids), CHUNK):
        batch = ids[start : start + CHUNK]
        positions = np.searchsorted(sorted_keys, batch)
        require(
            np.all(positions < len(ids)) and np.array_equal(sorted_keys[positions], batch),
            "points_t must exactly cover point IDs",
        )
        seen[positions] = True
        result[start : start + len(batch)] = rows["ns"][
            positions if key_order is None else key_order[positions]
        ]
    require(seen.all(), "duplicate point ID")
    return result


@dataclass(frozen=True)
class Samples:
    xyz: np.ndarray
    rgb: np.ndarray
    times: np.ndarray

    @classmethod
    def read(cls, root):
        path = table(root, "points3D")
        rows = binary_points(path) if path.suffix == ".bin" else text_points(path)
        ids = rows["id"]
        require(
            all(
                (ids[i : i + CHUNK] != cio.INVALID_POINT3D_ID).all()
                for i in range(0, len(ids), CHUNK)
            ),
            "invalid point ID",
        )
        return cls(rows["xyz"], rows["rgb"], point_times(table(root, "points_t"), ids))

    def validate(self):
        count = len(self.times)
        require(
            self.times.shape == (count,)
            and self.times.dtype.kind == "i"
            and self.times.dtype.itemsize == 8
            and self.xyz.shape == self.rgb.shape == (count, 3)
            and self.xyz.dtype.kind == "f"
            and self.xyz.dtype.itemsize == 8
            and self.rgb.dtype == np.dtype("u1"),
            "invalid point arrays",
        )
        require(
            all(np.isfinite(self.xyz[i : i + CHUNK]).all() for i in range(0, count, CHUNK)),
            "nonfinite point geometry",
        )


@dataclass(frozen=True)
class Points(HType):
    samples: Samples
    order: np.ndarray | None
    clock_domain: str

    @classmethod
    def read(cls, path, *, spec, io):
        del spec, io
        point_path = path / "points3D.bin"
        count = count_header(point_path)
        require(
            point_path.stat().st_size == COUNT.size + count * POINT_RECORD.itemsize,
            "independent points must have empty tracks",
        )
        rows = binary_points(point_path)
        for start in range(0, count, CHUNK):
            batch = rows[start : start + CHUNK]
            require(
                "tracks" in batch.dtype.fields
                and np.array_equal(batch["id"], np.arange(start + 1, start + len(batch) + 1))
                and not batch["error"].any()
                and not batch["tracks"].any(),
                "invalid independent point row",
            )
        samples = Samples(rows["xyz"], rows["rgb"], point_times(path / "points_t.bin", rows["id"]))
        return cls(samples, None, read_clock(path))

    def validate(self, *, spec):
        del spec
        check_clock(self.clock_domain)
        self.samples.validate()
        count = len(self.samples.times)
        if self.order is None:
            require(monotonic(self.samples.times), "point order must be chronological")
            return
        require(
            self.order.shape == (count,) and self.order.dtype.kind in "iu", "invalid point order"
        )
        seen = np.zeros(count, dtype=bool)
        previous = -(2**63)
        for start in range(0, count, CHUNK):
            rows = self.order[start : start + CHUNK]
            require(rows.min() >= 0 and rows.max() < count, "point order out of bounds")
            seen[rows] = True
            times = self.samples.times[rows]
            require(
                times[0] >= previous and np.all(times[1:] >= times[:-1]),
                "point order must be chronological",
            )
            previous = times[-1]
        require(seen.all(), "duplicate point position")

    def write(self, path, *, spec, io):
        del spec, io
        path.mkdir()
        count = len(self.samples.times)
        with (
            (path / "points3D.bin").open("wb") as geometry,
            (path / "points_t.bin").open("wb") as timing,
        ):
            geometry.write(COUNT.pack(count))
            timing.write(COUNT.pack(count))
            for start in range(0, count, CHUNK):
                stop = min(start + CHUNK, count)
                selected = slice(start, stop) if self.order is None else self.order[start:stop]
                ids = np.arange(start + 1, stop + 1, dtype="<u8")
                points = np.zeros(len(ids), dtype=POINT_RECORD)
                points["id"], points["xyz"], points["rgb"] = (
                    ids,
                    self.samples.xyz[selected],
                    self.samples.rgb[selected],
                )
                times = np.empty(len(ids), dtype=POINT_TIME)
                times["id"], times["ns"] = ids, self.samples.times[selected]
                points.tofile(geometry)
                times.tofile(timing)
        write_clock(path, self.clock_domain)
