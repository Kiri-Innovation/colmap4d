"""Split typed values without accessing the filesystem."""

from dataclasses import replace

import numpy as np
from colmap4d_cams_codec import Cameras
from colmap4d_codec import TimedScene
from colmap4d_images_codec import Pixels
from colmap4d_point_cloud_codec import Points, monotonic


def split(*, colmap4d: TimedScene, params, ctx):
    del params, ctx
    frames = sorted(colmap4d.frames, key=lambda frame: frame.timestamp)
    cameras, poses, times, pixels = {}, {}, {}, []
    for index, frame in enumerate(frames, 1):
        cameras[index] = replace(frame.camera, id=index, params=list(frame.camera.params))
        poses[index] = replace(
            frame.pose,
            id=index,
            camera_id=index,
            name=f"pose_{index:016d}",
            qvec=list(frame.pose.qvec),
            tvec=list(frame.pose.tvec),
            xys=[],
            point3D_ids=[],
        )
        times[index] = frame.timestamp
        pixels.append(frame.pixels)

    samples = colmap4d.samples
    order = None if monotonic(samples.times) else np.argsort(samples.times, kind="stable")
    return {
        "4d_cams": Cameras(cameras, poses, times, colmap4d.clock_domain),
        "4d_points": Points(samples, order, colmap4d.clock_domain),
        "4d_images": Pixels(tuple(pixels)),
    }
