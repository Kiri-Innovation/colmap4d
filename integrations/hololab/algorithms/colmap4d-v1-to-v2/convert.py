"""Explicit legacy colmap4d v1 -> canonical colmap4d (v2) converter pack."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

from colmap4d.v2.binary import is_v2_model_dir
from colmap4d.v2.convert import import_v1_dir_to_v2
from colmap4d.v2.validate import validate_v2_dir
from colmap4d.validate import exit_code


def _find_v1_sparse_dir(src: Path) -> Path:
    for cand in (src / "sparse" / "0", src / "sparse", src):
        if any(
            (cand / f"{stem}.{ext}").is_file()
            for stem in ("cameras", "images", "points3D")
            for ext in ("bin", "txt")
        ):
            return cand
    raise FileNotFoundError(
        f"No legacy colmap4d v1 tables (cameras/images/points3D) found in {src}"
    )


def _copy_images_tree(src_images: Path, dst_images: Path) -> int:
    if not src_images.exists():
        return 0
    if src_images.is_symlink() or not src_images.is_dir():
        raise ValueError(f"Unsafe or non-directory images path: {src_images}")
    copied = 0
    for child in src_images.rglob("*"):
        if child.is_symlink():
            raise ValueError(f"Refusing to copy symlink inside images/: {child}")
        rel = child.relative_to(src_images)
        target = dst_images / rel
        if child.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif child.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(child, target)
            copied += 1
    return copied


def convert_v1_to_v2(
    source_dir: Path,
    output_dir: Path,
    *,
    import_point_maps: bool = True,
    import_ray_grids: bool = True,
    inherit_point_time_from_image: bool = False,
    clamp_negative_error: bool = True,
    copy_images: bool = True,
    if_already_v2: str = "error",
) -> dict:
    src = Path(source_dir)
    dst = Path(output_dir)
    if not src.is_dir():
        raise FileNotFoundError(f"Input source directory does not exist: {src}")

    if is_v2_model_dir(src):
        if if_already_v2 == "error":
            raise ValueError(
                f"Input {src} is already a canonical colmap4d.v2 directory; "
                "set if_already_v2='copy' to pass through."
            )
        if if_already_v2 != "copy":
            raise ValueError(f"Unsupported if_already_v2={if_already_v2!r}")
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, symlinks=False)
        problems = validate_v2_dir(dst, check_optional_sidecars=True)
        if exit_code(problems) != 0:
            errs = [str(p) for p in problems if p.severity == "ERROR"]
            raise ValueError(f"Copied v2 model failed validation: {errs[:5]}")
        return {"action": "copied_existing_v2", "output": str(dst)}

    v1_sparse = _find_v1_sparse_dir(src)
    import_v1_dir_to_v2(
        v1_sparse,
        dst,
        overwrite=True,
        import_point_maps=import_point_maps,
        import_ray_grids=import_ray_grids,
        inherit_point_time_from_image=inherit_point_time_from_image,
        clamp_negative_error=clamp_negative_error,
    )

    copied_images = 0
    if copy_images:
        img_root = src / "images"
        if not img_root.is_dir() and v1_sparse != src and (v1_sparse / "images").is_dir():
            img_root = v1_sparse / "images"
        if img_root.is_dir():
            copied_images = _copy_images_tree(img_root, dst / "images")

    problems = validate_v2_dir(dst, check_optional_sidecars=True)
    if exit_code(problems) != 0:
        errs = [str(p) for p in problems if p.severity == "ERROR"]
        raise ValueError(f"Converted colmap4d.v2 directory failed validation: {errs[:5]}")

    return {
        "action": "converted_v1_to_v2",
        "source_sparse": str(v1_sparse),
        "output": str(dst),
        "copied_images": copied_images,
    }


def _parse_bool(raw: str) -> bool:
    low = str(raw).strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean flag value: {raw!r}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--import-point-maps", default="true")
    parser.add_argument("--import-ray-grids", default="true")
    parser.add_argument("--inherit-point-time-from-image", default="false")
    parser.add_argument("--clamp-negative-error", default="true")
    parser.add_argument("--copy-images", default="true")
    parser.add_argument("--if-already-v2", default="error")
    args = parser.parse_args()

    result = convert_v1_to_v2(
        args.source,
        args.output,
        import_point_maps=_parse_bool(args.import_point_maps),
        import_ray_grids=_parse_bool(args.import_ray_grids),
        inherit_point_time_from_image=_parse_bool(args.inherit_point_time_from_image),
        clamp_negative_error=_parse_bool(args.clamp_negative_error),
        copy_images=_parse_bool(args.copy_images),
        if_already_v2=str(args.if_already_v2),
    )
    (args.output / ".hololab-done").write_text("ok\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[colmap4d-v1-to-v2] ERROR: {exc}", file=sys.stderr)
        raise
