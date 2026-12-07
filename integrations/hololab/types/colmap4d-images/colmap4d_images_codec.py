from __future__ import annotations

from dataclasses import dataclass

from hololab.typed_values import HType, Image, require
from PIL import Image as PILImage


def inspect_pixels(value, size=None):
    require(isinstance(value, Image), "expected an encoded Image")
    with value.open_encoded() as stream, PILImage.open(stream) as raster:
        if raster.format == "PNG":
            # Pillow exposes 16-bit RGB PNG as RGB after silently reducing it.
            stream.seek(24)  # PNG IHDR bit-depth field
            require(stream.read(1) == b"\x08", "expected 8-bit RGB/RGBA PNG")
        if raster.format == "TIFF":
            require(
                all(bits == 8 for bits in raster.tag_v2.get(258, (1,))),
                "expected 8-bit RGB/RGBA TIFF",
            )
        require(
            raster.mode in {"RGB", "RGBA"}
            and getattr(raster, "n_frames", 1) == 1
            and "transparency" not in raster.info
            and min(raster.size) > 0
            and (size is None or raster.size == size),
            "expected a single RGB/RGBA image matching camera dimensions",
        )


def pixel_name(index):
    return f"f{index:016d}__cam0.png"


@dataclass(frozen=True)
class Pixels(HType):
    items: tuple[Image, ...]

    @classmethod
    def read(cls, path, *, spec, io):
        del spec, io
        root = path / "images"
        files = sorted(root.iterdir())
        require(
            all(
                p.name == pixel_name(i) and p.is_file() and not p.is_symlink()
                for i, p in enumerate(files)
            ),
            "invalid pixel layout",
        )
        return cls(tuple(Image(p) for p in files))

    def validate(self, *, spec):
        del spec
        for value in self.items:
            inspect_pixels(value)

    def write(self, path, *, spec, io):
        del spec, io
        root = path / "images"
        root.mkdir(parents=True)
        for index, value in enumerate(self.items):
            with value.open_encoded() as stream, PILImage.open(stream) as raster:
                # A fresh image carries only raster samples. PIL save on the
                # original can implicitly inherit ICC or container metadata.
                clean = PILImage.new(raster.mode, raster.size)
                clean.paste(raster)
                clean.save(root / pixel_name(index), format="PNG")
