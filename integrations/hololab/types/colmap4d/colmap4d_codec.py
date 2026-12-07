from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath

from colmap4d_cams_codec import (
    check_clock,
    check_pose,
    int64,
    read_cameras,
    read_clock,
    read_image_times,
    read_poses,
    require,
    table,
    uint,
)
from colmap4d_images_codec import inspect_pixels
from colmap4d_point_cloud_codec import Samples
from hololab.typed_values import Colmap4D, Image

from colmap4d import colmap_io as cio


@dataclass(frozen=True)
class Frame:
    camera: cio.Camera
    pose: cio.Image
    timestamp: int
    pixels: Image


@dataclass(frozen=True)
class TimedScene(Colmap4D):
    frames: tuple[Frame, ...]
    samples: Samples
    clock_domain: str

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
        clock = read_clock(sparse)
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
