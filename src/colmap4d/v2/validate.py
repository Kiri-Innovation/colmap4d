"""Strict bidirectional and schema validation suite for ``colmap4d.v2`` (zero-dep)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from colmap4d import sidecar
from colmap4d.colmap_io import BaseModel, Camera, Image
from colmap4d.point_map import (
    POINT_MAPS_JSON,
    PointMapsManifest,
    load_point_maps_manifest,
    validate_point_maps,
)
from colmap4d.ray_depth import (
    RAY_GRIDS_JSON,
    RayGridMeta,
    load_ray_grids_manifest,
    validate_ray_depth,
)
from colmap4d.v2.binary import read_manifest, read_table_file, resolve_table_path
from colmap4d.v2.model import ModelV2
from colmap4d.v2.registry import FieldRegistry, load_field_registry
from colmap4d.v2.schema import ObservationRef
from colmap4d.validate import ERROR, WARNING, Problem


def _adapt_v2_to_base_model(model: ModelV2) -> BaseModel:
    """Build a lightweight ``colmap_io.BaseModel`` adapter from ``ModelV2`` for sidecar checks."""
    cameras = {
        cid: Camera(
            id=cam.camera_id,
            model=cam.model,
            width=cam.width,
            height=cam.height,
            params=list(cam.params),
        )
        for cid, cam in model.cameras.items()
    }
    images = {
        iid: Image(
            id=img.image_id,
            qvec=list(img.qvec) if img.qvec is not None else [1.0, 0.0, 0.0, 0.0],
            tvec=list(img.tvec) if img.tvec is not None else [0.0, 0.0, 0.0],
            camera_id=img.camera_id,
            name=img.name,
        )
        for iid, img in model.images.items()
    }
    return BaseModel(cameras=cameras, images=images, points3D={})


def _adapt_v2_to_sidecars(model: ModelV2) -> sidecar.Sidecars:
    """Build a ``sidecar.Sidecars`` adapter exposing v2 image timestamps & clock metadata."""
    times = {iid: img.time_ns for iid, img in model.images.items() if img.time_ns is not None}
    tmeta: dict[str, Any] = {"time_unit": model.manifest.time_unit}
    if model.manifest.clock_domain is not None:
        tmeta["clock_domain"] = model.manifest.clock_domain
    if model.manifest.time_convention is not None:
        tmeta["time_convention"] = model.manifest.time_convention
    return sidecar.Sidecars(times=times, points_t={}, time_meta=tmeta)


def validate_v2_model(
    model: ModelV2,
    *,
    model_dir: str | Path | None = None,
    check_optional_sidecars: bool = False,
    check_sidecar_arrays: bool = False,
    registry: FieldRegistry | None = None,
) -> list[Problem]:
    """Strictly validate an in-memory ``ModelV2`` (and optional sidecars when ``model_dir`` set).

    Checks:
    - Manifest and per-record field invariants (catches post-construction in-place mutation).
    - Key-vs-record ID consistency across all 4 tables.
    - Camera existence for every image, pose/registered rules, unique ``point_map_id``.
    - Exact ``Point2D <-> Point3D`` bidirectional reciprocity (no dangling/duplicate links).
    - Exact ``Point3D <-> Track`` bidirectional reciprocity (no dangling/duplicate links).
    - Non-decreasing ``time_ns`` order on every ``Track`` (equal timestamps and gaps allowed;
      untimed ``None`` members must follow timed members, never coerced to ``0``).
    - Built-in (or provided) extension registry compliance on every record.
    - Time provenance warnings when timestamps exist without ``clock_domain``.
    - When ``check_optional_sidecars=True`` and ``model_dir`` is given: strict cross-checks of
      ``CameraV2.ray_grid_id``, ``ImageV2.ray_grid_id``, ``ImageV2.point_map_id``, binding
      scope, camera source dimensions, binary headers, and v2 ``PointMap`` time/clock_domain.
    """
    reg = load_field_registry() if registry is None else registry
    problems: list[Problem] = []

    # 0. Manifest field invariants
    try:
        model.manifest.revalidate()
    except Exception as exc:
        problems.append(Problem(ERROR, "v2.manifest_invalid", str(exc)))

    # Optional sidecar manifests if checking external sidecars
    ray_grids: dict[str, RayGridMeta] = {}
    pm_manifest: PointMapsManifest | None = None
    if check_optional_sidecars and model_dir is not None:
        d = Path(model_dir)
        if (d / RAY_GRIDS_JSON).exists():
            try:
                ray_grids = load_ray_grids_manifest(d)
            except Exception as exc:
                problems.append(Problem(ERROR, "v2.ray_grids_invalid", str(exc)))
        if (d / POINT_MAPS_JSON).exists():
            try:
                pm_manifest = load_point_maps_manifest(d, include_legacy=False)
            except Exception as exc:
                problems.append(Problem(ERROR, "v2.point_maps_invalid", str(exc)))

    # 1. Cameras
    for cid, cam in model.cameras.items():
        if cam.camera_id != cid:
            problems.append(
                Problem(
                    ERROR,
                    "v2.camera_id_mismatch",
                    f"cameras key {cid} != cam.camera_id {cam.camera_id}",
                )
            )
        try:
            cam.revalidate(registry=reg)
        except Exception as exc:
            problems.append(Problem(ERROR, "v2.camera_invalid", f"camera {cid}: {exc}"))
            continue

        if cam.intrinsics_kind == "ray_grid" and check_optional_sidecars and model_dir is not None:
            rg_meta = ray_grids.get(cam.ray_grid_id or "")
            if rg_meta is None:
                problems.append(
                    Problem(
                        ERROR,
                        "v2.camera_missing_ray_grid",
                        f"camera {cid} references missing ray_grid_id {cam.ray_grid_id!r}",
                    )
                )
            else:
                if rg_meta.binding.scope != "camera" or rg_meta.binding.camera_id != cid:
                    problems.append(
                        Problem(
                            ERROR,
                            "v2.camera_ray_grid_binding_mismatch",
                            f"camera {cid} references ray_grid {cam.ray_grid_id!r} with "
                            f"incompatible binding {rg_meta.binding}",
                        )
                    )
                if (
                    rg_meta.pixel_domain.source_width != cam.width
                    or rg_meta.pixel_domain.source_height != cam.height
                ):
                    problems.append(
                        Problem(
                            ERROR,
                            "v2.camera_ray_grid_size_mismatch",
                            f"camera {cid} ({cam.width}x{cam.height}) != ray_grid "
                            f"{cam.ray_grid_id!r} source "
                            f"({rg_meta.pixel_domain.source_width}x"
                            f"{rg_meta.pixel_domain.source_height})",
                        )
                    )

    # 1b. Sensors (optional physical camera-position identities; duplicate names allowed)
    for sid, sen in model.sensors.items():
        if sen.sensor_id != sid:
            problems.append(
                Problem(
                    ERROR,
                    "v2.sensor_id_mismatch",
                    f"sensors key {sid} != sen.sensor_id {sen.sensor_id}",
                )
            )
        try:
            sen.revalidate(registry=reg)
        except Exception as exc:
            problems.append(Problem(ERROR, "v2.sensor_invalid", f"sensor {sid}: {exc}"))

    # 2. Images & forward Point2D -> Point3D links
    any_timed = False
    forward_obs: set[tuple[int, int, int]] = set()  # (image_id, point2d_idx, point3d_id)
    seen_pm_ids: dict[int, int] = {}
    for iid, img in model.images.items():
        if img.image_id != iid:
            problems.append(
                Problem(
                    ERROR,
                    "v2.image_id_mismatch",
                    f"images key {iid} != img.image_id {img.image_id}",
                )
            )
        try:
            img.revalidate(registry=reg)
        except Exception as exc:
            problems.append(Problem(ERROR, "v2.image_invalid", f"image {iid}: {exc}"))
            continue

        cam = model.cameras.get(img.camera_id)
        if cam is None:
            problems.append(
                Problem(
                    ERROR,
                    "v2.image_missing_camera",
                    f"image {iid} references missing camera_id {img.camera_id}",
                )
            )
        if img.sensor_id is not None and img.sensor_id not in model.sensors:
            problems.append(
                Problem(
                    ERROR,
                    "v2.image_missing_sensor",
                    f"image {iid} references missing sensor_id {img.sensor_id}",
                )
            )
        if img.time_ns is not None:
            any_timed = True

        if img.point_map_id is not None:
            if img.point_map_id in seen_pm_ids:
                problems.append(
                    Problem(
                        ERROR,
                        "v2.duplicate_point_map_id",
                        f"point_map_id {img.point_map_id} referenced by multiple images "
                        f"({seen_pm_ids[img.point_map_id]}, {iid})",
                    )
                )
            else:
                seen_pm_ids[img.point_map_id] = iid

        if check_optional_sidecars and model_dir is not None:
            if img.ray_grid_id is not None:
                rg_meta = ray_grids.get(img.ray_grid_id)
                if rg_meta is None:
                    problems.append(
                        Problem(
                            ERROR,
                            "v2.image_missing_ray_grid",
                            f"image {iid} references missing ray_grid_id {img.ray_grid_id!r}",
                        )
                    )
                else:
                    if not rg_meta.binding.allows(image_id=iid, camera_id=img.camera_id):
                        problems.append(
                            Problem(
                                ERROR,
                                "v2.image_ray_grid_binding_mismatch",
                                f"image {iid} (camera {img.camera_id}) references ray_grid "
                                f"{img.ray_grid_id!r} with incompatible binding {rg_meta.binding}",
                            )
                        )
                    if cam is not None and (
                        rg_meta.pixel_domain.source_width != cam.width
                        or rg_meta.pixel_domain.source_height != cam.height
                    ):
                        problems.append(
                            Problem(
                                ERROR,
                                "v2.image_ray_grid_size_mismatch",
                                f"image {iid} camera {cam.camera_id} ({cam.width}x{cam.height}) "
                                f"!= ray_grid {img.ray_grid_id!r} source "
                                f"({rg_meta.pixel_domain.source_width}x"
                                f"{rg_meta.pixel_domain.source_height})",
                            )
                        )

            if img.point_map_id is not None:
                if img.point_map_id != iid:
                    problems.append(
                        Problem(
                            ERROR,
                            "v2.image_point_map_id_mismatch",
                            f"image {iid} declares point_map_id={img.point_map_id} != image_id "
                            f"{iid}",
                        )
                    )
                if pm_manifest is None or img.point_map_id not in pm_manifest.point_maps:
                    problems.append(
                        Problem(
                            ERROR,
                            "v2.image_missing_point_map",
                            f"image {iid} references missing point_map_id {img.point_map_id} "
                            f"in {POINT_MAPS_JSON}",
                        )
                    )
                else:
                    pm_meta = pm_manifest.point_maps[img.point_map_id]
                    if pm_meta.camera_id is not None and pm_meta.camera_id != img.camera_id:
                        problems.append(
                            Problem(
                                ERROR,
                                "v2.image_point_map_camera_mismatch",
                                f"image {iid} camera_id {img.camera_id} != point_map "
                                f"camera_id {pm_meta.camera_id}",
                            )
                        )
                    if cam is not None and (
                        pm_meta.pixel_domain.source_width != cam.width
                        or pm_meta.pixel_domain.source_height != cam.height
                    ):
                        problems.append(
                            Problem(
                                ERROR,
                                "v2.image_point_map_size_mismatch",
                                f"image {iid} camera ({cam.width}x{cam.height}) != point_map "
                                f"source ({pm_meta.pixel_domain.source_width}x"
                                f"{pm_meta.pixel_domain.source_height})",
                            )
                        )
                    if (
                        pm_meta.ray_grid_id is not None
                        and img.ray_grid_id is not None
                        and pm_meta.ray_grid_id != img.ray_grid_id
                    ):
                        problems.append(
                            Problem(
                                ERROR,
                                "v2.image_point_map_ray_grid_mismatch",
                                f"image {iid} ray_grid_id {img.ray_grid_id!r} != point_map "
                                f"ray_grid_id {pm_meta.ray_grid_id!r}",
                            )
                        )

        for p2d_idx, p2d in enumerate(img.points2D):
            if p2d.point3d_id is None:
                continue
            pid = p2d.point3d_id
            if pid not in model.points3D:
                problems.append(
                    Problem(
                        ERROR,
                        "v2.point2d_dangling_point3d",
                        f"image {iid} points2D[{p2d_idx}] references missing point3d_id {pid}",
                    )
                )
                continue
            forward_obs.add((iid, p2d_idx, pid))

    # 2b. Reverse PointMap -> Image binding check (point_maps.json entries must be linked back)
    if check_optional_sidecars and model_dir is not None and pm_manifest is not None:
        for pm_iid in sorted(pm_manifest.point_maps):
            img = model.images.get(pm_iid)
            if img is not None and img.point_map_id != pm_iid:
                problems.append(
                    Problem(
                        ERROR,
                        "v2.point_map_unreferenced_by_image",
                        f"{POINT_MAPS_JSON} defines entry for image {pm_iid} but "
                        f"images[{pm_iid}].point_map_id is {img.point_map_id!r}",
                    )
                )

    # 3. Point3D: inverse observations + forward Point3D -> Track links
    inverse_obs: set[tuple[int, int, int]] = set()
    p3d_to_track: dict[int, int] = {}
    for pid, pt in model.points3D.items():
        if pt.point3d_id != pid:
            problems.append(
                Problem(
                    ERROR,
                    "v2.point3d_id_mismatch",
                    f"points3D key {pid} != pt.point3d_id {pt.point3d_id}",
                )
            )
        try:
            pt.revalidate(registry=reg)
        except Exception as exc:
            problems.append(Problem(ERROR, "v2.point3d_invalid", f"point3D {pid}: {exc}"))
            continue
        if pt.time_ns is not None:
            any_timed = True

        seen_refs: set[ObservationRef] = set()
        for ref in pt.observations:
            if ref in seen_refs:
                problems.append(
                    Problem(
                        ERROR,
                        "v2.point3d_duplicate_observation",
                        f"point3D {pid} has duplicate observation "
                        f"({ref.image_id}, {ref.point2d_idx})",
                    )
                )
                continue
            seen_refs.add(ref)
            img = model.images.get(ref.image_id)
            if img is None:
                problems.append(
                    Problem(
                        ERROR,
                        "v2.point3d_dangling_image",
                        f"point3D {pid} observation references missing image_id {ref.image_id}",
                    )
                )
                continue
            if ref.point2d_idx >= len(img.points2D):
                problems.append(
                    Problem(
                        ERROR,
                        "v2.point3d_observation_idx_oob",
                        f"point3D {pid} observation point2d_idx {ref.point2d_idx} out of range "
                        f"for image {ref.image_id} (len={len(img.points2D)})",
                    )
                )
                continue
            inverse_obs.add((ref.image_id, ref.point2d_idx, pid))

        if pt.track_id is not None:
            if pt.track_id not in model.tracks:
                problems.append(
                    Problem(
                        ERROR,
                        "v2.point3d_dangling_track",
                        f"point3D {pid} references missing track_id {pt.track_id}",
                    )
                )
            else:
                p3d_to_track[pid] = pt.track_id

    # Check exact Point2D <-> Point3D reciprocity
    for iid, p2d_idx, pid in sorted(forward_obs - inverse_obs):
        problems.append(
            Problem(
                ERROR,
                "v2.obs_reciprocity_missing_inverse",
                f"image {iid} points2D[{p2d_idx}] -> point3D {pid} missing inverse observation",
            )
        )
    for iid, p2d_idx, pid in sorted(inverse_obs - forward_obs):
        problems.append(
            Problem(
                ERROR,
                "v2.obs_reciprocity_missing_forward",
                f"point3D {pid} -> (image {iid}, point2d_idx {p2d_idx}) "
                "missing matching Point2D link",
            )
        )

    # 4. Tracks: inverse Point3D <-> Track reciprocity + non-decreasing time_ns order
    track_members: dict[int, int] = {}
    for tid, trk in model.tracks.items():
        if trk.track_id != tid:
            problems.append(
                Problem(
                    ERROR,
                    "v2.track_id_mismatch",
                    f"tracks key {tid} != trk.track_id {trk.track_id}",
                )
            )
        try:
            trk.revalidate(registry=reg)
        except Exception as exc:
            problems.append(Problem(ERROR, "v2.track_invalid", f"track {tid}: {exc}"))
            continue
        if not trk.point3d_ids:
            problems.append(
                Problem(WARNING, "v2.track_empty", f"track {tid} has 0 member point3D records")
            )
            continue

        seen_pids: set[int] = set()
        seen_none = False
        prev_t: int | None = None
        for pid in trk.point3d_ids:
            if pid in seen_pids:
                problems.append(
                    Problem(
                        ERROR,
                        "v2.track_duplicate_member",
                        f"track {tid} lists duplicate member point3d_id {pid}",
                    )
                )
                continue
            seen_pids.add(pid)
            pt = model.points3D.get(pid)
            if pt is None:
                problems.append(
                    Problem(
                        ERROR,
                        "v2.track_dangling_point3d",
                        f"track {tid} references missing member point3d_id {pid}",
                    )
                )
                continue
            if pid in track_members and track_members[pid] != tid:
                problems.append(
                    Problem(
                        ERROR,
                        "v2.point3d_multiple_tracks",
                        f"point3D {pid} appears in multiple tracks ({track_members[pid]}, {tid})",
                    )
                )
            track_members[pid] = tid
            if pt.track_id != tid:
                problems.append(
                    Problem(
                        ERROR,
                        "v2.track_reciprocity_mismatch",
                        f"track {tid} lists point3D {pid} whose point.track_id is {pt.track_id}",
                    )
                )
            # Non-decreasing time check (allows equal times and gaps; None only after timed)
            if pt.time_ns is None:
                seen_none = True
            else:
                if seen_none:
                    problems.append(
                        Problem(
                            ERROR,
                            "v2.track_time_order",
                            f"track {tid}: timed point3D {pid} (time_ns={pt.time_ns}) appears "
                            "after an untimed (None) member",
                        )
                    )
                elif prev_t is not None and pt.time_ns < prev_t:
                    problems.append(
                        Problem(
                            ERROR,
                            "v2.track_time_order",
                            f"track {tid}: non-monotonic time_ns ({pt.time_ns} < {prev_t}) "
                            f"at point3D {pid}",
                        )
                    )
                prev_t = pt.time_ns

    for pid, tid in sorted(p3d_to_track.items()):
        if track_members.get(pid) != tid:
            problems.append(
                Problem(
                    ERROR,
                    "v2.track_reciprocity_missing_member",
                    f"point3D {pid} declares track_id {tid} but is absent from tracks[{tid}]",
                )
            )

    # 5. Time provenance warning (mirrors v1 Part I.C)
    if any_timed and model.manifest.clock_domain is None:
        problems.append(
            Problem(
                WARNING,
                "v2.time_clock_domain_absent",
                "model carries int64 ns timestamps without manifest.clock_domain "
                "(valid as relative time within this model; do not merge across models).",
            )
        )

    # 6. Optional sidecar validation (PointMap & RayGrid) with full v2 BaseModel + Sidecars context
    if check_optional_sidecars and model_dir is not None:
        d = Path(model_dir)
        base_adapter = _adapt_v2_to_base_model(model)
        sidecars_adapter = _adapt_v2_to_sidecars(model)
        if (d / RAY_GRIDS_JSON).exists():
            problems.extend(
                validate_ray_depth(
                    d,
                    base_model=base_adapter,
                    check_arrays=check_sidecar_arrays,
                )
            )
        if (d / POINT_MAPS_JSON).exists():
            problems.extend(
                validate_point_maps(
                    d,
                    base_model=base_adapter,
                    sidecars=sidecars_adapter,
                    check_arrays=check_sidecar_arrays,
                    include_legacy=False,
                )
            )

    return problems


def validate_v2_dir(
    model_dir: str | Path,
    *,
    check_optional_sidecars: bool = False,
    check_sidecar_arrays: bool = False,
    registry: FieldRegistry | None = None,
) -> list[Problem]:
    """Validate an on-disk ``colmap4d.v2`` directory (manifest, binary framing, and reciprocity)."""
    d = Path(model_dir)
    reg = load_field_registry() if registry is None else registry
    try:
        manifest = read_manifest(d)
    except Exception as exc:
        return [Problem(ERROR, "v2.manifest_invalid", str(exc))]

    tables_out: dict[str, dict] = {}
    problems: list[Problem] = []
    tables_to_read = ["cameras", "images", "points3D", "tracks"]
    if "sensors" in manifest.tables:
        tables_to_read.append("sensors")
    for table in tables_to_read:
        try:
            tpath = resolve_table_path(d, manifest, table)
            _, recs = read_table_file(tpath, table, registry=reg)
            tables_out[table] = recs
        except Exception as exc:
            problems.append(Problem(ERROR, f"v2.{table}_invalid", str(exc)))

    if problems:
        return problems

    m = ModelV2(
        manifest=manifest,
        cameras=tables_out["cameras"],
        images=tables_out["images"],
        points3D=tables_out["points3D"],
        tracks=tables_out["tracks"],
        sensors=tables_out.get("sensors", {}),
    )
    return validate_v2_model(
        m,
        model_dir=d,
        check_optional_sidecars=check_optional_sidecars,
        check_sidecar_arrays=check_sidecar_arrays,
        registry=reg,
    )
