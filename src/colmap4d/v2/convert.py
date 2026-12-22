"""Importers from legacy COLMAP / ``colmap4d`` v1.0 models and PointMap stripping helpers."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from colmap4d import model as v1_model
from colmap4d.colmap_io import INVALID_POINT3D_ID as V1_INVALID_POINT3D_ID
from colmap4d.point_map import (
    POINT_MAPS_JSON,
    PointMapMeta,
    load_point_map,
    load_point_maps_manifest,
    rewrite_point_map_file_identity,
    write_point_map_file,
    write_point_maps_manifest,
)
from colmap4d.ray_depth import (
    DEPTH_MAPS_JSON,
    RAY_GRIDS_JSON,
    PixelDomain,
    _resolve_safe_path,
    load_ray_grids_manifest,
    read_depth_map,
    rewrite_ray_grid_file_identity,
    write_ray_grids_manifest,
)
from colmap4d.v2.binary import (
    DEFAULT_SENSORS_TABLE_PATH,
    resolve_table_path,
    staged_v2_directory,
    write_manifest,
    write_table_file,
)
from colmap4d.v2.model import ModelV2, read_v2_model
from colmap4d.v2.registry import FieldRegistry, load_field_registry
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
    clamp_negative_error: bool = False,
) -> ModelV2:
    """Import a frozen ``colmap4d`` v1.0 (or plain COLMAP) sparse model into ``ModelV2``.

    Preserves non-contiguous ``CAMERA_ID``, ``IMAGE_ID``, ``POINT3D_ID``, sub-pixel ``Point2D``
    observations, ``Point2D <-> Point3D`` bidirectional reciprocity, v1 timestamps
    (``times.*``, ``points_t.*``), and full ``time_meta.json`` provenance (stored in
    ``manifest.extra["v1_time_meta"]``).

    When ``inherit_point_time_from_image=True``, any ``Point3D`` lacking a ``points_t`` entry
    deterministically inherits ``time_ns`` from its earliest timed observing image (tie-broken
    by smallest ``image_id``; otherwise remains ``None``).
    """
    view = v1_model.load_model_view(v1_model_dir, include_observations=True, include_tracks=False)
    base = view.base
    sc = view.sidecars
    tmeta = sc.time_meta if isinstance(sc.time_meta, dict) else {}

    if "time_unit" in tmeta and tmeta["time_unit"] != "ns":
        raise ValueError(
            f"{v1_model_dir}: v1 time_meta.json declares unsupported time_unit "
            f"{tmeta['time_unit']!r} (expected 'ns')"
        )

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

    manifest_extra: dict[str, Any] = {}
    if tmeta:
        manifest_extra["v1_time_meta"] = dict(tmeta)

    manifest = ManifestV2(
        clock_domain=resolved_domain,
        time_convention=resolved_conv,
        length_unit=resolved_unit,
        meters_per_unit=resolved_mpu,
        extra=manifest_extra,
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

    valid_pids = set(base.points3D.keys())

    images: dict[int, ImageV2] = {}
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
            timed_cands = [
                (eff_times[ref.image_id], ref.image_id)
                for ref in obs_list
                if eff_times.get(ref.image_id) is not None
            ]
            if timed_cands:
                t_ns = min(timed_cands)[0]
        err = float(pt.error)
        if err < 0.0:
            if clamp_negative_error:
                err = 0.0
            else:
                raise ValueError(
                    f"point3D {pid} has negative reprojection error {err}; pass "
                    "clamp_negative_error=True to clamp negative COLMAP error sentinels to 0.0"
                )
        points3d[pid] = Point3DV2(
            point3d_id=pid,
            xyz=(pt.xyz[0], pt.xyz[1], pt.xyz[2]),
            rgb=(int(pt.rgb[0]), int(pt.rgb[1]), int(pt.rgb[2])),
            error=err,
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
    clamp_negative_error: bool = False,
) -> ModelV2:
    """Import a standard COLMAP sparse model directory into ``ModelV2``."""
    return import_from_v1(
        colmap_dir,
        inherit_point_time_from_image=inherit_point_time_from_image,
        clock_domain=clock_domain,
        time_convention=time_convention,
        length_unit=length_unit,
        meters_per_unit=meters_per_unit,
        clamp_negative_error=clamp_negative_error,
    )


def import_v1_dir_to_v2(
    v1_model_dir: str | Path,
    v2_output_dir: str | Path,
    *,
    overwrite: bool = False,
    import_point_maps: bool = True,
    import_ray_grids: bool = True,
    inherit_point_time_from_image: bool = False,
    clock_domain: str | None = None,
    time_convention: str | None = None,
    length_unit: str | None = None,
    meters_per_unit: float | None = None,
    clamp_negative_error: bool = False,
    registry: FieldRegistry | None = None,
) -> Path:
    """Read-only import of a v1/COLMAP directory + optional sidecars into a staged v2 directory.

    - Never modifies ``v1_model_dir`` (strictly read-only).
    - Preserves ``time_meta.json`` provenance in ``manifest.extra["v1_time_meta"]``.
    - Imports optional ``ray_grids.json`` + ``.c4ray`` (wiring image-scoped ``ray_grid_id``).
    - Imports optional ``point_maps.json``:
      * unified v2 ``.c4pm`` files are copied bit-exact with header verification,
      * legacy v0 ``.npy`` files (e.g. Pi4 300-frame artifacts) are converted into unified
        ``.c4pm`` (``XYZ``) bound to each image's ``(image_id, camera_id)`` with
        ``time_source="inherit_image"`` and ``ImageV2.point_map_id = image_id``.
    - Validates the staged directory with ``validate_v2_dir(..., check_optional_sidecars=True)``
      before committing.
    """
    from colmap4d.v2.validate import validate_v2_dir
    from colmap4d.validate import exit_code

    src = Path(v1_model_dir)
    dst = Path(v2_output_dir)
    if src.resolve() == dst.resolve():
        raise ValueError("import_v1_dir_to_v2 requires v2_output_dir != v1_model_dir")

    reg = load_field_registry() if registry is None else registry
    m = import_from_v1(
        src,
        inherit_point_time_from_image=inherit_point_time_from_image,
        clock_domain=clock_domain,
        time_convention=time_convention,
        length_unit=length_unit,
        meters_per_unit=meters_per_unit,
        clamp_negative_error=clamp_negative_error,
    )

    with staged_v2_directory(dst, overwrite=overwrite) as stage_dir:
        # Pre-load optional point_maps / legacy depth_maps metadata so multi-ray-grid images
        # prioritize the ray_grid_id actually referenced by their point_map.
        pm_manifest = None
        has_pm_source = (src / POINT_MAPS_JSON).is_file() or (src / DEPTH_MAPS_JSON).is_file()
        if import_point_maps and has_pm_source:
            pm_manifest = load_point_maps_manifest(src, include_legacy=True)
            if pm_manifest.skipped_legacy_image_ids:
                sample = next(iter(pm_manifest.skipped_legacy_image_ids.items()))
                raise ValueError(
                    f"{src}: cannot import legacy depth_maps into colmap4d.v2 unified point_map: "
                    f"image {sample[0]} ({sample[1]}). Convert ray_distance to z_depth first "
                    "or pass import_point_maps=False."
                )

        pm_rg_by_img: dict[int, str] = {}
        if pm_manifest is not None:
            for iid, pm_meta in pm_manifest.point_maps.items():
                if iid in m.images and pm_meta.ray_grid_id is not None:
                    pm_rg_by_img[iid] = pm_meta.ray_grid_id

        # 1. Optional ray_grids (drop dangling camera/image bindings symmetrically with point_maps)
        kept_rgs = {}
        if import_ray_grids and (src / RAY_GRIDS_JSON).is_file():
            rgs = load_ray_grids_manifest(src)
            img_scoped_rgs_by_img: dict[int, list[str]] = {}
            for rg_id, rg_meta in rgs.items():
                if rg_meta.binding.camera_id not in m.cameras:
                    continue
                if rg_meta.binding.scope == "image":
                    if rg_meta.binding.image_id is None or rg_meta.binding.image_id not in m.images:
                        continue
                    img_scoped_rgs_by_img.setdefault(rg_meta.binding.image_id, []).append(rg_id)
                src_rg = _resolve_safe_path(src, rg_meta.path)
                if not src_rg.is_file():
                    raise FileNotFoundError(
                        f"{src}: referenced ray_grid file {rg_meta.path!r} is missing"
                    )
                dst_rg = _resolve_safe_path(stage_dir, rg_meta.path, for_write=True)
                rewrite_ray_grid_file_identity(
                    src_rg, dst_rg, ray_grid_id=rg_id, binding=rg_meta.binding
                )
                kept_rgs[rg_id] = rg_meta

            # Assign ImageV2.ray_grid_id deterministically:
            # 1) Prioritize the ray_grid_id explicitly referenced by the image's point_map.
            # 2) Otherwise, assign only when the image has a unique image-scoped ray_grid.
            for iid, img in m.images.items():
                pm_rg = pm_rg_by_img.get(iid)
                if pm_rg is not None:
                    img.ray_grid_id = pm_rg
                else:
                    cands = img_scoped_rgs_by_img.get(iid, [])
                    if len(cands) == 1:
                        img.ray_grid_id = cands[0]

            if kept_rgs:
                write_ray_grids_manifest(stage_dir, kept_rgs, length_unit=m.manifest.length_unit)

        # 2. Optional point_maps (unified v2 .c4pm, legacy v0 .npy, and legacy v1 z_depth .c4dep)
        if pm_manifest is not None:
            out_pms: dict[int, PointMapMeta] = {}
            for iid, pm_meta in sorted(pm_manifest.point_maps.items()):
                if iid not in m.images:
                    continue
                img = m.images[iid]
                cam = m.cameras[img.camera_id]
                new_rel = f"point_maps/image_{iid}.c4pm"
                dst_c4pm = stage_dir / new_rel

                if pm_meta.source_format == "unified_v2":
                    src_c4pm = _resolve_safe_path(src, pm_meta.path)
                    if not src_c4pm.is_file():
                        raise FileNotFoundError(
                            f"{src}: referenced point_map file {pm_meta.path!r} is missing"
                        )
                    cam_id = pm_meta.camera_id if pm_meta.camera_id is not None else img.camera_id
                    rewrite_point_map_file_identity(
                        src_c4pm,
                        dst_c4pm,
                        image_id=iid,
                        camera_id=cam_id,
                        ray_grid_id=pm_meta.ray_grid_id,
                    )
                    out_pms[iid] = PointMapMeta(
                        image_id=iid,
                        camera_id=cam_id,
                        path=new_rel,
                        fields=pm_meta.fields,
                        pixel_domain=pm_meta.pixel_domain,
                        dtype=pm_meta.dtype,
                        color_dtype=pm_meta.color_dtype,
                        color_range=pm_meta.color_range,
                        color_space=pm_meta.color_space,
                        depth_kind=pm_meta.depth_kind,
                        xyz_depth_consistency=pm_meta.xyz_depth_consistency,
                        ray_grid_id=pm_meta.ray_grid_id,
                        meters_per_unit=pm_meta.meters_per_unit,
                        has_valid_mask=pm_meta.has_valid_mask,
                        has_confidence=pm_meta.has_confidence,
                        time_ns=pm_meta.time_ns,
                        time_source=pm_meta.time_source,
                        clock_domain=pm_meta.clock_domain,
                        time_convention=pm_meta.time_convention,
                        provenance=pm_meta.provenance,
                        source_format="unified_v2",
                        extra=dict(pm_meta.extra),
                    )
                elif pm_meta.source_format == "legacy_v0_npy":
                    arr = load_point_map(src, iid, mmap_mode="r")
                    if arr is None:
                        raise FileNotFoundError(
                            f"{src}: legacy v0 point_map for image_id={iid} is missing"
                        )
                    try:
                        h, w = int(arr.shape[0]), int(arr.shape[1])
                        if (w, h) == (cam.width, cam.height):
                            pd = PixelDomain.identity(w, h, pixel_convention="integer_center")
                        else:
                            pd = PixelDomain.resized(
                                w, h, cam.width, cam.height, pixel_convention="integer_center"
                            )
                        write_point_map_file(
                            dst_c4pm,
                            image_id=iid,
                            camera_id=img.camera_id,
                            fields=("X", "Y", "Z"),
                            xyz=arr,
                            dtype="float32",
                        )
                    finally:
                        mm = getattr(arr, "_mmap", None)
                        if mm is not None:
                            mm.close()
                    out_pms[iid] = PointMapMeta(
                        image_id=iid,
                        camera_id=img.camera_id,
                        path=new_rel,
                        fields=("X", "Y", "Z"),
                        pixel_domain=pd,
                        dtype="float32",
                        meters_per_unit=(
                            pm_meta.meters_per_unit
                            if pm_meta.meters_per_unit is not None
                            else m.manifest.meters_per_unit
                        ),
                        has_valid_mask=False,
                        has_confidence=False,
                        time_source="inherit_image",
                        provenance="imported_from_legacy_v0_npy",
                        source_format="unified_v2",
                        extra=dict(pm_meta.extra),
                    )
                elif pm_meta.source_format == "legacy_v1_depth_map":
                    dep = read_depth_map(src, iid, validate_values=True)
                    write_point_map_file(
                        dst_c4pm,
                        image_id=iid,
                        camera_id=dep.meta.camera_id,
                        ray_grid_id=dep.meta.ray_grid_id,
                        fields=("D",),
                        depth=dep.values,
                        valid_mask=dep.valid_mask,
                        confidence=dep.confidence,
                        dtype=dep.meta.dtype,
                        depth_kind="z_depth",
                    )
                    out_pms[iid] = PointMapMeta(
                        image_id=iid,
                        camera_id=dep.meta.camera_id,
                        path=new_rel,
                        fields=("D",),
                        pixel_domain=dep.meta.pixel_domain,
                        dtype=dep.meta.dtype,
                        depth_kind="z_depth",
                        ray_grid_id=dep.meta.ray_grid_id,
                        meters_per_unit=(
                            pm_meta.meters_per_unit
                            if pm_meta.meters_per_unit is not None
                            else m.manifest.meters_per_unit
                        ),
                        has_valid_mask=dep.valid_mask is not None,
                        has_confidence=dep.confidence is not None,
                        time_source="inherit_image",
                        provenance="imported_from_legacy_v1_depth_map",
                        source_format="unified_v2",
                        extra=dict(pm_meta.extra),
                    )
                else:
                    raise ValueError(
                        f"unsupported point_map source_format {pm_meta.source_format!r} "
                        f"for image {iid}"
                    )
                img.point_map_id = iid

            if out_pms:
                write_point_maps_manifest(
                    stage_dir,
                    out_pms,
                    length_unit=m.manifest.length_unit,
                    meters_per_unit=m.manifest.meters_per_unit,
                    clock_domain=pm_manifest.clock_domain,
                    time_convention=pm_manifest.time_convention,
                )

        # 3. Write core tables + manifest into stage_dir & validate before commit
        manifest_to_write = m.manifest
        if m.sensors and "sensors" not in manifest_to_write.tables:
            tables = dict(manifest_to_write.tables)
            tables["sensors"] = DEFAULT_SENSORS_TABLE_PATH
            manifest_to_write = ManifestV2(
                format=manifest_to_write.format,
                format_version=manifest_to_write.format_version,
                time_unit=manifest_to_write.time_unit,
                clock_domain=manifest_to_write.clock_domain,
                time_convention=manifest_to_write.time_convention,
                length_unit=manifest_to_write.length_unit,
                meters_per_unit=manifest_to_write.meters_per_unit,
                tables=tables,
                extra=dict(manifest_to_write.extra),
            )
        table_data = {
            "cameras": m.cameras,
            "images": m.images,
            "points3D": m.points3D,
            "tracks": m.tracks,
        }
        tables_to_write = ["cameras", "images", "points3D", "tracks"]
        if "sensors" in manifest_to_write.tables:
            table_data["sensors"] = m.sensors
            tables_to_write.append("sensors")
        for table in tables_to_write:
            tpath = resolve_table_path(stage_dir, manifest_to_write, table)
            write_table_file(tpath, table, table_data[table], registry=reg)
        write_manifest(stage_dir, manifest_to_write)

        problems = validate_v2_dir(stage_dir, check_optional_sidecars=True, registry=reg)
        if exit_code(problems) != 0:
            errs = [str(p) for p in problems if p.severity == "ERROR"]
            raise ValueError(f"imported v2 directory failed validation: {errs[:5]}")

    return dst


def strip_point_maps(
    v2_model_dir: str | Path,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
    preserve_ray_grids: bool = True,
    preserve_dynamic_masks: bool = True,
    registry: FieldRegistry | None = None,
) -> Path:
    """Export a clean ``colmap4d.v2`` model with optional ``point_maps`` stripped out.

    Staged via :func:`staged_v2_directory`:
    - When ``overwrite=True`` on an existing v2 directory, any stale ``point_maps.json`` or
      ``point_maps/*.c4pm`` files in ``output_dir`` are cleanly removed upon commit.
    - When ``preserve_ray_grids=True`` and ``ray_grids.json`` exists, raises
      ``FileNotFoundError`` if any referenced ``.c4ray`` binary is missing (never emits a
      corrupt directory).
    - Preserves on-disk ``dynamic_mask_path`` files when ``preserve_dynamic_masks=True``.
    """
    from colmap4d.v2.validate import validate_v2_dir
    from colmap4d.validate import exit_code

    src = Path(v2_model_dir)
    dst = Path(output_dir)
    if src.resolve() == dst.resolve():
        raise ValueError("strip_point_maps requires output_dir != v2_model_dir")

    reg = load_field_registry() if registry is None else registry
    m = read_v2_model(src, validate=True, registry=reg)
    for img in m.images.values():
        img.point_map_id = None

    with staged_v2_directory(dst, overwrite=overwrite) as stage_dir:
        if preserve_ray_grids and (src / RAY_GRIDS_JSON).is_file():
            grids = load_ray_grids_manifest(src)
            for meta in grids.values():
                src_rg = _resolve_safe_path(src, meta.path)
                if not src_rg.is_file():
                    raise FileNotFoundError(
                        f"{src}: referenced ray_grid file {meta.path!r} is missing"
                    )
                dst_rg = _resolve_safe_path(stage_dir, meta.path, for_write=True)
                dst_rg.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_rg, dst_rg)
            shutil.copy2(src / RAY_GRIDS_JSON, stage_dir / RAY_GRIDS_JSON)
        elif not preserve_ray_grids:
            for cam in m.cameras.values():
                if cam.intrinsics_kind == "ray_grid":
                    raise ValueError(
                        f"camera {cam.camera_id} uses intrinsics_kind='ray_grid' but "
                        "preserve_ray_grids=False"
                    )
            for img in m.images.values():
                img.ray_grid_id = None

        if preserve_dynamic_masks:
            for img in m.images.values():
                rel_mask = img.extensions.get("dynamic_mask_path")
                if not rel_mask:
                    continue
                src_mask = _resolve_safe_path(src, rel_mask)
                if src_mask.is_file():
                    dst_mask = _resolve_safe_path(stage_dir, rel_mask, for_write=True)
                    dst_mask.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_mask, dst_mask)

        manifest_to_write = m.manifest
        if m.sensors and "sensors" not in manifest_to_write.tables:
            tables = dict(manifest_to_write.tables)
            tables["sensors"] = DEFAULT_SENSORS_TABLE_PATH
            manifest_to_write = ManifestV2(
                format=manifest_to_write.format,
                format_version=manifest_to_write.format_version,
                time_unit=manifest_to_write.time_unit,
                clock_domain=manifest_to_write.clock_domain,
                time_convention=manifest_to_write.time_convention,
                length_unit=manifest_to_write.length_unit,
                meters_per_unit=manifest_to_write.meters_per_unit,
                tables=tables,
                extra=dict(manifest_to_write.extra),
            )
        table_data = {
            "cameras": m.cameras,
            "images": m.images,
            "points3D": m.points3D,
            "tracks": m.tracks,
        }
        tables_to_write = ["cameras", "images", "points3D", "tracks"]
        if "sensors" in manifest_to_write.tables:
            table_data["sensors"] = m.sensors
            tables_to_write.append("sensors")
        for table in tables_to_write:
            tpath = resolve_table_path(stage_dir, manifest_to_write, table)
            write_table_file(tpath, table, table_data[table], registry=reg)
        write_manifest(stage_dir, manifest_to_write)

        problems = validate_v2_dir(stage_dir, check_optional_sidecars=True, registry=reg)
        if exit_code(problems) != 0:
            errs = [str(p) for p in problems if p.severity == "ERROR"]
            raise ValueError(f"stripped v2 directory failed validation: {errs[:5]}")

    return dst
