"""Timed single-camera JSON, shared by logical camera indexing and typed consumers."""

import json
import math
from dataclasses import dataclass

from hololab.typed_values import HType, require

from colmap4d import colmap_io


@dataclass(frozen=True)
class SingleCamera(HType):
    data: dict

    @classmethod
    def from_pose(cls, camera, pose, timestamp_ns):
        return cls(
            dict(
                model=camera.model,
                width=camera.width,
                height=camera.height,
                params=list(camera.params),
                qvec=list(pose.qvec),
                tvec=list(pose.tvec),
                timestamp_ns=timestamp_ns,
            )
        )

    @classmethod
    def read(cls, path, *, spec, io):
        del spec, io
        return cls(json.loads(path.read_bytes()))

    def validate(self, *, spec):
        del spec
        d = self.data
        require(
            isinstance(d, dict)
            and d.keys() == {"model", "width", "height", "params", "qvec", "tvec", "timestamp_ns"},
            "invalid timed camera fields",
        )
        model = d["model"]
        require(
            isinstance(model, str) and model in colmap_io._MODEL_NAME_TO_ID,
            "unsupported camera model",
        )
        for key in ("width", "height"):
            require(type(d[key]) is int and 0 < d[key] < 2**64, "invalid dimensions")
        ns = d["timestamp_ns"]
        require(type(ns) is int and -(2**63) <= ns < 2**63, "invalid timestamp_ns")
        for key, count in (
            ("params", colmap_io._MODEL_NUM_PARAMS[colmap_io._MODEL_NAME_TO_ID[model]]),
            ("qvec", 4),
            ("tvec", 3),
        ):
            v = d[key]
            require(
                isinstance(v, list)
                and len(v) == count
                and all(type(x) in (int, float) and math.isfinite(x) for x in v),
                "invalid camera vector",
            )
        require(abs(math.hypot(*d["qvec"]) - 1) < 1e-6, "invalid unit quaternion")
        require(d["params"][0] > 0, "invalid focal length")
        if model in (
            "PINHOLE",
            "OPENCV",
            "OPENCV_FISHEYE",
            "FULL_OPENCV",
            "FOV",
            "THIN_PRISM_FISHEYE",
        ):
            require(d["params"][1] > 0, "invalid fy")

    def write(self, path, *, spec, io):
        del spec, io
        path.write_text(json.dumps(self.data, allow_nan=False, sort_keys=True) + "\n")
