"""Importers from legacy COLMAP / ``colmap4d`` v1.0 models and PointMap stripping helpers."""

from __future__ import annotations

import shutil
from pathlib import Path

from colmap4d import model as v1_model
from colmap4d.colmap_io import INVALID_POINT3D_ID as V1_INVALID_POINT3D_ID
from colmap4d.ray_depth import RAY_GRIDS_JSON, load_ray_grids_manifest
from colmap4d.v2.model import ModelV2, read_v2_model, write_v2_model
from colmap4d.v2.schema import (
    DEFAULT_LENGTH_UNIT,
    CameraV2,
    ImageV2,
    ManifestV2,
    ObservationRef,
    Point2DV2,
    Point3DV2,
)


def import_from_v1(
    v1_model_dir: str | Path,
    *,
    inherit_point_time_from_image: bool = False,
    clock_domain: str | None = None,
    time_convention: str | None = None,
    length_unit: str | None = None,
    meters_per_unit: float | None = None,
) -> ModelV2:
    """Import a frozen ``colmap4d`` v1.0 (or plain COLMAP) sparse model into ``ModelV2``.

    Preserves non-contiguous ``CAMERA_ID``, ``IMAGE_ID``, ``POINT3D_ID``, sub-pixel ``Point2D``
    observations, ``Point2D <-> Point3D`` bidirectional reciprocity, and v1 timestamps
    (``times.*``, ``points_t.*``, ``time_meta.json``).

    When ``inherit_point_time_from_image=True``, any ``Point3D`` lacking a ``points_t`` entry
    inherits ``time_ns`` from its first timed observing image (otherwise remains ``None``).
    """
    view = v1_model.load_model_view(v1_model_dir, include_observations=True, include_tracks=True)
    base = view.base
    sc = view.sidecars
    tmeta = sc.time_meta if isinstance(sc.time_meta, dict) else {}

    resolved_domain = (
        clock_domain
        if clock_domain is not None
        else (tmeta.get("clock_domain") if isinstance(tmeta.get("clock_domain"), str) else None)
    )
    resolved_conv = (
        time_convention
        if time_convention is not None
        else (
            tmeta.get("time_convention") if isinstance(tmeta.get("time_convention"), str) else None
        )
    )
    resolved_unit = (
        length_unit
        if length_unit is not None
        else (
            tmeta.get("spatial_unit")
            if isinstance(tmeta.get("spatial_unit"), str) and tmeta.get("spatial_unit")
            else DEFAULT_LENGTH_UNIT
        )
    )
    resolved_mpu = (
        meters_per_unit
        if meters_per_unit is not None
        else (
            float(tmeta["meters_per_unit"])
            if isinstance(tmeta.get("meters_per_unit"), (int, float))
            and not isinstance(tmeta.get("meters_per_unit"), bool)
            else None
        )
    )
    if resolved_unit == "m":
        resolved_unit = "meter"

    manifest = ManifestV2(
        clock_domain=resolved_domain,
        time_convention=resolved_conv,
        length_unit=resolved_unit,
        meters_per_unit=resolved_mpu,
    )
    eff_times = view.effective_times()
    eff_points_t = view.effective_points_t()

    cameras: dict[int, CameraV2] = {}
    for cid, cam in base.cameras.items():
        cameras[cid] = CameraV2(
            camera_id=cid,
            width=cam.width,
            height=cam.height,
            intrinsics_kind="parametric",
            model=cam.model,
            params=tuple(cam.params),
        )

    # First collect valid Point3D IDs so we only create reciprocal Point2D <-> Point3D links.
    valid_pids = set(base.points3D.keys())

    images: dict[int, ImageV2] = {}
    # Track canonical forward links to guarantee exact reciprocity even if a legacy COLMAP file
    # had minor track/2D asymmetry.
    forward_obs_by_pid: dict[int, list[ObservationRef]] = {pid: [] for pid in valid_pids}
    for iid, img in base.images.items():
        xys = img.xys or []
        p3d_ids = img.point3D_ids or []
        p2ds: list[Point2DV2] = []
        for idx, ((x, y), raw_pid) in enumerate(zip(xys, p3d_ids)):
            linked_pid = (
                None if (raw_pid == V1_INVALID_POINT3D_ID or raw_pid not in valid_pids) else raw_pid
            )
            p2ds.append(Point2DV2(x=x, y=y, point3d_id=linked_pid))
            if linked_pid is not None:
                forward_obs_by_pid[linked_pid].append(ObservationRef(iid, idx))

        images[iid] = ImageV2(
            image_id=iid,
            camera_id=img.camera_id,
            name=img.name,
            registered=True,
            qvec=(img.qvec[0], img.qvec[1], img.qvec[2], img.qvec[3]),
            tvec=(img.tvec[0], img.tvec[1], img.tvec[2]),
            time_ns=eff_times.get(iid),
            points2D=p2ds,
        )

    points3d: dict[int, Point3DV2] = {}
    for pid, pt in base.points3D.items():
        obs_list = forward_obs_by_pid[pid]
        t_ns = eff_points_t.get(pid)
        if t_ns is None and inherit_point_time_from_image:
            for ref in obs_list:
                cand = eff_times.get(ref.image_id)
                if cand is not None:
                    t_ns = cand
                    break
        points3d[pid] = Point3DV2(
            point3d_id=pid,
            xyz=(pt.xyz[0], pt.xyz[1], pt.xyz[2]),
            rgb=(int(pt.rgb[0]), int(pt.rgb[1]), int(pt.rgb[2])),
            error=max(0.0, float(pt.error)),
            time_ns=t_ns,
            track_id=None,
            observations=obs_list,
        )

    return ModelV2(
        manifest=manifest,
        cameras=cameras,
        images=images,
        points3D=points3d,
        tracks={},
    )


def import_from_colmap(
    colmap_dir: str | Path,
    *,
    inherit_point_time_from_image: bool = False,
    clock_domain: str | None = None,
    time_convention: str | None = None,
    length_unit: str | None = None,
    meters_per_unit: float | None = None,
) -> ModelV2:
    """Import a standard COLMAP sparse model directory into ``ModelV2``."""
    return import_from_v1(
        colmap_dir,
        inherit_point_time_from_image=inherit_point_time_from_image,
        clock_domain=clock_domain,
        time_convention=time_convention,
        length_unit=length_unit,
        meters_per_unit=meters_per_unit,
    )


def strip_point_maps(
    v2_model_dir: str | Path,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
    preserve_ray_grids: bool = True,
) -> Path:
    """Export a clean ``colmap4d.v2`` model with optional ``point_maps`` stripped out.

    ``PointMap`` sidecars serve geometry lifting & segment alignment only and are fully
    strippable; the resulting model keeps all native ``cameras/images/points3D/tracks``
    and clears ``ImageV2.point_map_id``. Referenced ``ray_grids`` are copied when
    ``preserve_ray_grids=True`` and present.
    """
    src = Path(v2_model_dir)
    dst = Path(output_dir)
    if src.resolve() == dst.resolve():
        raise ValueError("strip_point_maps requires output_dir != v2_model_dir")

    m = read_v2_model(src, validate=True)
    for img in m.images.values():
        img.point_map_id = None

    write_v2_model(dst, m, overwrite=overwrite, validate=True)

    if preserve_ray_grids and (src / RAY_GRIDS_JSON).is_file():
        grids = load_ray_grids_manifest(src)
        shutil.copy2(src / RAY_GRIDS_JSON, dst / RAY_GRIDS_JSON)
        for meta in grids.values():
            src_rg = src / meta.path
            dst_rg = dst / meta.path
            if src_rg.is_file():
                dst_rg.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_rg, dst_rg)
    return dst
