"""Write a physical array for workflows that fan out over sampled cameras."""

from dataclasses import dataclass

from colmap4d_single_cam_codec import SingleCamera
from hololab.typed_values import HType


@dataclass(frozen=True)
class CameraFiles(HType):
    members: tuple[tuple[int, SingleCamera], ...]

    @classmethod
    def read(cls, path, *, spec, io):
        return cls(
            tuple(
                (int(file.stem[2:]), SingleCamera.read(file, spec=spec, io=io))
                for file in sorted(path.glob("p_*.json"))
            )
        )

    def validate(self, *, spec):
        for _, camera in self.members:
            camera.validate(spec=spec)

    def write(self, path, *, spec, io):
        path.mkdir()
        for position, camera in self.members:
            camera.write(path / f"p_{position:016d}.json", spec=spec, io=io)


CODECS = {"cameras": CameraFiles}


def sample(*, source, params, ctx):
    del ctx
    positions = range(params["start"], len(source), params["interval"])
    return CameraFiles(tuple((position, source.at(position)) for position in positions))
