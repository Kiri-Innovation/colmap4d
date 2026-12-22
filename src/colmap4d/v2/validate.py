"""Strict bidirectional and schema validation suite for ``colmap4d.v2`` (zero-dep)."""

from __future__ import annotations

from pathlib import Path

from colmap4d.point_map import POINT_MAPS_JSON, validate_point_maps
from colmap4d.ray_depth import RAY_GRIDS_JSON, load_ray_grids_manifest, validate_ray_depth
from colmap4d.v2.binary import read_manifest, read_table_file, resolve_table_path
from colmap4d.v2.model import ModelV2
from colmap4d.v2.registry import FieldRegistry, load_field_registry
from colmap4d.v2.schema import ObservationRef
from colmap4d.validate import ERROR, WARNING, Problem


def validate_v2_model(
    model: ModelV2,
    *,
    model_dir: str | Path | None = None,
    check_optional_sidecars: bool = False,
    registry: FieldRegistry | None = None,
) -> list[Problem]:
    """Strictly validate an in-memory ``ModelV2``.

    Checks:
    - Key-vs-record ID consistency across all 4 tables.
    - Camera existence for every image, pose/registered rules, ray_grid references.
    - Exact ``Point2D <-> Point3D`` bidirectional reciprocity (no dangling/duplicate links).
    - Exact ``Point3D <-> Track`` bidirectional reciprocity (no dangling/duplicate links).
    - Non-decreasing ``time_ns`` order on every ``Track`` (equal timestamps and gaps allowed;
      untimed ``None`` members must follow timed members, never coerced to ``0``).
    - Built-in extension registry compliance on every record.
    - Time provenance warnings when timestamps exist without ``clock_domain``.
    """
    reg = load_field_registry() if registry is None else registry
    problems: list[Problem] = []

    # Optional ray_grids manifest if checking external sidecars
    ray_grids: dict = {}
    if check_optional_sidecars and model_dir is not None:
        d = Path(model_dir)
        if (d / RAY_GRIDS_JSON).exists():
            try:
                ray_grids = load_ray_grids_manifest(d)
            except Exception as exc:
                problems.append(Problem(ERROR, "v2.ray_grids_invalid", str(exc)))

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
            reg.validate_extensions_dict("cameras", cam.extensions)
        except Exception as exc:
            problems.append(Problem(ERROR, "v2.extension_invalid", f"camera {cid}: {exc}"))
        if cam.intrinsics_kind == "ray_grid" and check_optional_sidecars and model_dir is not None:
            if cam.ray_grid_id not in ray_grids:
                problems.append(
                    Problem(
                        ERROR,
                        "v2.camera_missing_ray_grid",
                        f"camera {cid} references missing ray_grid_id {cam.ray_grid_id!r}",
                    )
                )

    # 2. Images & forward Point2D -> Point3D links
    any_timed = False
    forward_obs: set[tuple[int, int, int]] = set()  # (image_id, point2d_idx, point3d_id)
    for iid, img in model.images.items():
        if img.image_id != iid:
            problems.append(
                Problem(
                    ERROR,
                    "v2.image_id_mismatch",
                    f"images key {iid} != img.image_id {img.image_id}",
                )
            )
        if img.camera_id not in model.cameras:
            problems.append(
                Problem(
                    ERROR,
                    "v2.image_missing_camera",
                    f"image {iid} references missing camera_id {img.camera_id}",
                )
            )
        if img.registered and not img.has_pose:
            problems.append(
                Problem(
                    ERROR,
                    "v2.image_registered_missing_pose",
                    f"image {iid} is registered=True without pose",
                )
            )
        if img.time_ns is not None:
            any_timed = True
        try:
            reg.validate_extensions_dict("images", img.extensions)
        except Exception as exc:
            problems.append(Problem(ERROR, "v2.extension_invalid", f"image {iid}: {exc}"))

        if img.ray_grid_id is not None and check_optional_sidecars and model_dir is not None:
            if img.ray_grid_id not in ray_grids:
                problems.append(
                    Problem(
                        ERROR,
                        "v2.image_missing_ray_grid",
                        f"image {iid} references missing ray_grid_id {img.ray_grid_id!r}",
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
        if pt.time_ns is not None:
            any_timed = True
        try:
            reg.validate_extensions_dict("points3D", pt.extensions)
        except Exception as exc:
            problems.append(Problem(ERROR, "v2.extension_invalid", f"point3D {pid}: {exc}"))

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
            reg.validate_extensions_dict("tracks", trk.extensions)
        except Exception as exc:
            problems.append(Problem(ERROR, "v2.extension_invalid", f"track {tid}: {exc}"))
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

    # 6. Optional sidecar validation (PointMap & RayGrid)
    if check_optional_sidecars and model_dir is not None:
        d = Path(model_dir)
        if (d / RAY_GRIDS_JSON).exists():
            problems.extend(validate_ray_depth(d, check_arrays=False))
        if (d / POINT_MAPS_JSON).exists():
            problems.extend(validate_point_maps(d, check_arrays=False, include_legacy=False))

    return problems


def validate_v2_dir(
    model_dir: str | Path,
    *,
    check_optional_sidecars: bool = False,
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
    for table in ("cameras", "images", "points3D", "tracks"):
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
    )
    return validate_v2_model(
        m,
        model_dir=d,
        check_optional_sidecars=check_optional_sidecars,
        registry=reg,
    )
