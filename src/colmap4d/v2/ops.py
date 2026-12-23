"""Structural operations on ``ModelV2`` and on-disk ``colmap4d.v2`` directories.

All operations strictly maintain ``Point2D <-> Point3D`` and ``Point3D <-> Track``
reciprocity, preserve non-contiguous IDs by default, enforce strict time/scale merge
boundaries, and (for directory-level operations) keep ``PointMap``/``RayGrid`` binary
headers, manifests, and ``dynamic_mask_path`` sidecars synchronized via staged commit.
"""

from __future__ import annotations

import math
import shutil
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from colmap4d.point_map import (
    POINT_MAPS_JSON,
    PointMapMeta,
    load_point_maps_manifest,
    rewrite_point_map_file_identity,
    write_point_maps_manifest,
)
from colmap4d.ray_depth import (
    RAY_GRIDS_JSON,
    RayGridBinding,
    RayGridMeta,
    _resolve_safe_path,
    _validate_ray_grid_id,
    load_ray_grids_manifest,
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
from colmap4d.v2.model import ModelV2, _track_member_sort_key, read_v2_model
from colmap4d.v2.registry import FieldRegistry, load_field_registry, use_field_registry
from colmap4d.v2.schema import (
    CameraV2,
    ImageV2,
    ManifestV2,
    ObservationRef,
    Point2DV2,
    Point3DV2,
    SensorV2,
    TrackV2,
    check_optional_int64_ns,
    check_uint32,
    check_uint64,
)


@dataclass(frozen=True)
class IdRemap:
    """Old-to-new ID mapping produced by :func:`renumber_v2_model` or :func:`merge_v2_models`."""

    cameras: dict[int, int] = field(default_factory=dict)
    images: dict[int, int] = field(default_factory=dict)
    points3D: dict[int, int] = field(default_factory=dict)
    tracks: dict[int, int] = field(default_factory=dict)
    point_maps: dict[int, int] = field(default_factory=dict)
    ray_grids: dict[str, str] = field(default_factory=dict)
    sensors: dict[int, int] = field(default_factory=dict)


def _clone_manifest(m: ManifestV2) -> ManifestV2:
    return ManifestV2(
        format=m.format,
        format_version=m.format_version,
        time_unit=m.time_unit,
        clock_domain=m.clock_domain,
        time_convention=m.time_convention,
        length_unit=m.length_unit,
        meters_per_unit=m.meters_per_unit,
        tables=dict(m.tables),
        extra=dict(m.extra),
    )


def _collect_model_ray_grid_ids(
    model: ModelV2,
    extra_ray_grid_ids: Iterable[str] | None = None,
) -> set[str]:
    out: set[str] = set()
    for cam in model.cameras.values():
        if cam.ray_grid_id is not None:
            out.add(cam.ray_grid_id)
    for img in model.images.values():
        if img.ray_grid_id is not None:
            out.add(img.ray_grid_id)
    if extra_ray_grid_ids is not None:
        for rg_id in extra_ray_grid_ids:
            _validate_ray_grid_id(rg_id)
            out.add(rg_id)
    return out


def _collect_dir_ray_grid_ids(
    src_dir: Path,
    model: ModelV2,
    *,
    copy_ray_grids: bool,
) -> set[str]:
    """Collect all ray_grid IDs in ``model`` plus surviving on-disk ``ray_grids.json`` entries."""
    out = _collect_model_ray_grid_ids(model)
    if not copy_ray_grids:
        return out
    if (src_dir / RAY_GRIDS_JSON).is_file():
        src_rgs = load_ray_grids_manifest(src_dir)
        for rg_id, rg_meta in src_rgs.items():
            if rg_meta.binding.camera_id not in model.cameras:
                continue
            if rg_meta.binding.scope == "image" and rg_meta.binding.image_id not in model.images:
                continue
            out.add(rg_id)
    if (src_dir / POINT_MAPS_JSON).is_file():
        pm_manifest = load_point_maps_manifest(src_dir, include_legacy=False)
        for iid, pm_meta in pm_manifest.point_maps.items():
            if iid in model.images and pm_meta.ray_grid_id is not None:
                out.add(pm_meta.ray_grid_id)
    return out


def _make_unique_ray_grid_id(base: str, prefix: str, used: set[str]) -> str:
    cand = f"{prefix}{base}"
    if len(cand) > 128:
        cand = f"{prefix}{base[: 128 - len(prefix)]}"
    if cand not in used:
        _validate_ray_grid_id(cand)
        return cand
    for suffix_i in range(1, 10000):
        suf = f"_{suffix_i}"
        max_head = 128 - len(suf)
        cand_i = f"{cand[:max_head]}{suf}"
        if cand_i not in used:
            _validate_ray_grid_id(cand_i)
            return cand_i
    raise ValueError(f"could not allocate unique ray_grid_id for {base!r}")  # pragma: no cover


def _build_id_map(
    existing_ids: Iterable[int],
    *,
    explicit_map: Mapping[int, int] | None,
    offset: int,
    compact: bool,
    kind: str,
    check_fn,
) -> dict[int, int]:
    sorted_ids = sorted(existing_ids)
    if explicit_map is not None and (offset != 0 or compact):
        raise ValueError(f"{kind}: pass either explicit map OR offset/compact, not both")
    if offset != 0 and compact:
        raise ValueError(f"{kind}: cannot combine offset={offset} with compact=True")
    if offset < 0:
        raise ValueError(f"{kind}: offset must be >= 0, got {offset}")

    out: dict[int, int] = {}
    used_new: set[int] = set()
    for idx, old_id in enumerate(sorted_ids, start=1):
        if explicit_map is not None:
            if old_id not in explicit_map:
                raise ValueError(f"{kind}: explicit id map missing existing id {old_id}")
            new_id = check_fn(explicit_map[old_id], f"{kind}_id_map[{old_id}]")
        elif compact:
            new_id = check_fn(idx, f"compact {kind}_id")
        else:
            new_id = check_fn(old_id + offset, f"offset {kind}_id")
        if new_id in used_new:
            raise ValueError(f"{kind}: duplicate target id {new_id} in renumbering map")
        used_new.add(new_id)
        out[old_id] = new_id
    return out


def _build_ray_grid_map(
    existing_ids: set[str],
    *,
    explicit_map: Mapping[str, str] | None,
    prefix: str,
) -> dict[str, str]:
    if explicit_map is not None and prefix:
        raise ValueError("ray_grid: pass either ray_grid_id_map OR ray_grid_prefix, not both")
    out: dict[str, str] = {}
    used: set[str] = set()
    for old_id in sorted(existing_ids):
        if explicit_map is not None:
            if old_id not in explicit_map:
                raise ValueError(f"ray_grid_id_map missing existing ray_grid_id {old_id!r}")
            new_id = explicit_map[old_id]
            _validate_ray_grid_id(new_id)
        elif prefix:
            new_id = _make_unique_ray_grid_id(old_id, prefix, used)
        else:
            new_id = old_id
        if new_id in used:
            raise ValueError(f"ray_grid: duplicate target ray_grid_id {new_id!r} in remap")
        used.add(new_id)
        out[old_id] = new_id
    return out


def renumber_v2_model(
    model: ModelV2,
    *,
    camera_id_map: Mapping[int, int] | None = None,
    image_id_map: Mapping[int, int] | None = None,
    point3d_id_map: Mapping[int, int] | None = None,
    track_id_map: Mapping[int, int] | None = None,
    ray_grid_id_map: Mapping[str, str] | None = None,
    sensor_id_map: Mapping[int, int] | None = None,
    camera_offset: int = 0,
    image_offset: int = 0,
    point3d_offset: int = 0,
    track_offset: int = 0,
    ray_grid_prefix: str = "",
    sensor_offset: int = 0,
    compact: bool = False,
    registry: FieldRegistry | None = None,
    _extra_ray_grid_ids: Iterable[str] | None = None,
) -> tuple[ModelV2, IdRemap]:
    """Return a new ``ModelV2`` with all IDs & cross-references remapped consistently.

    By default (``compact=False`` and zero offsets), preserves non-contiguous IDs verbatim.
    Guarantees collision-free remapping of ``point_map_id``, ``ray_grid_id``, and ``sensor_id``.
    """
    cam_map = _build_id_map(
        model.cameras.keys(),
        explicit_map=camera_id_map,
        offset=camera_offset,
        compact=compact,
        kind="camera",
        check_fn=check_uint32,
    )
    img_map = _build_id_map(
        model.images.keys(),
        explicit_map=image_id_map,
        offset=image_offset,
        compact=compact,
        kind="image",
        check_fn=check_uint32,
    )
    p3d_map = _build_id_map(
        model.points3D.keys(),
        explicit_map=point3d_id_map,
        offset=point3d_offset,
        compact=compact,
        kind="point3d",
        check_fn=check_uint64,
    )
    trk_map = _build_id_map(
        model.tracks.keys(),
        explicit_map=track_id_map,
        offset=track_offset,
        compact=compact,
        kind="track",
        check_fn=check_uint64,
    )
    sen_map = _build_id_map(
        model.sensors.keys(),
        explicit_map=sensor_id_map,
        offset=sensor_offset,
        compact=compact,
        kind="sensor",
        check_fn=check_uint32,
    )
    rg_map = _build_ray_grid_map(
        _collect_model_ray_grid_ids(model, extra_ray_grid_ids=_extra_ray_grid_ids),
        explicit_map=ray_grid_id_map,
        prefix=ray_grid_prefix,
    )

    # Build strictly injective point_map_id mapping (never allows remapped ID collision)
    pm_map: dict[int, int] = {}
    used_new_pm: set[int] = set()
    # First pass: images whose point_map_id == image_id keep 1-to-1 binding with new image_id
    for old_iid in sorted(model.images):
        img = model.images[old_iid]
        if img.point_map_id is not None and img.point_map_id == old_iid:
            niid = img_map[old_iid]
            pm_map[old_iid] = niid
            used_new_pm.add(niid)
    # Second pass: any image whose point_map_id != old_iid gets a collision-free target ID
    for old_iid in sorted(model.images):
        img = model.images[old_iid]
        old_pm = img.point_map_id
        if old_pm is None or old_pm in pm_map:
            continue
        if old_pm in img_map and img_map[old_pm] not in used_new_pm:
            cand = img_map[old_pm]
        elif old_pm not in used_new_pm and img_map[old_iid] not in used_new_pm and compact:
            cand = img_map[old_iid]
        elif old_pm not in used_new_pm and image_offset == 0 and image_id_map is None:
            cand = old_pm
        else:
            cand = img_map[old_iid]
            if cand in used_new_pm:
                cand = check_uint32(
                    max(used_new_pm | set(img_map.values())) + 1, "remapped point_map_id"
                )
        pm_map[old_pm] = cand
        used_new_pm.add(cand)

    with use_field_registry(registry):
        new_cameras: dict[int, CameraV2] = {}
        for old_cid, cam in model.cameras.items():
            ncid = cam_map[old_cid]
            new_cameras[ncid] = CameraV2(
                camera_id=ncid,
                width=cam.width,
                height=cam.height,
                intrinsics_kind=cam.intrinsics_kind,
                model=cam.model,
                params=cam.params,
                ray_grid_id=None if cam.ray_grid_id is None else rg_map[cam.ray_grid_id],
                extensions=dict(cam.extensions),
            )

        new_images: dict[int, ImageV2] = {}
        for old_iid, img in model.images.items():
            niid = img_map[old_iid]
            new_pm_id = None if img.point_map_id is None else pm_map[img.point_map_id]
            new_p2d = [
                Point2DV2(
                    x=p.x,
                    y=p.y,
                    point3d_id=None if p.point3d_id is None else p3d_map[p.point3d_id],
                )
                for p in img.points2D
            ]
            new_images[niid] = ImageV2(
                image_id=niid,
                camera_id=cam_map[img.camera_id],
                name=img.name,
                registered=img.registered,
                qvec=img.qvec,
                tvec=img.tvec,
                time_ns=img.time_ns,
                points2D=new_p2d,
                point_map_id=new_pm_id,
                ray_grid_id=None if img.ray_grid_id is None else rg_map[img.ray_grid_id],
                extensions=dict(img.extensions),
                sensor_id=None if img.sensor_id is None else sen_map[img.sensor_id],
            )

        new_sensors: dict[int, SensorV2] = {}
        for old_sid, sen in model.sensors.items():
            nsid = sen_map[old_sid]
            new_sensors[nsid] = SensorV2(
                sensor_id=nsid,
                name=sen.name,
                extensions=dict(sen.extensions),
            )

        new_points: dict[int, Point3DV2] = {}
        for old_pid, pt in model.points3D.items():
            npid = p3d_map[old_pid]
            new_obs = [ObservationRef(img_map[o.image_id], o.point2d_idx) for o in pt.observations]
            new_points[npid] = Point3DV2(
                point3d_id=npid,
                xyz=pt.xyz,
                rgb=pt.rgb,
                error=pt.error,
                time_ns=pt.time_ns,
                track_id=None if pt.track_id is None else trk_map[pt.track_id],
                observations=new_obs,
                extensions=dict(pt.extensions),
            )

        new_tracks: dict[int, TrackV2] = {}
        for old_tid, trk in model.tracks.items():
            ntid = trk_map[old_tid]
            new_members = [p3d_map[pid] for pid in trk.point3d_ids]
            new_members.sort(key=lambda pid: _track_member_sort_key(new_points, pid))
            new_tracks[ntid] = TrackV2(
                track_id=ntid,
                point3d_ids=new_members,
                extensions=dict(trk.extensions),
            )

    out_manifest = _clone_manifest(model.manifest)
    if new_sensors and "sensors" not in out_manifest.tables:
        out_manifest.tables["sensors"] = DEFAULT_SENSORS_TABLE_PATH
        out_manifest.revalidate()

    return (
        ModelV2(
            manifest=out_manifest,
            cameras=new_cameras,
            images=new_images,
            points3D=new_points,
            tracks=new_tracks,
            sensors=new_sensors,
        ),
        IdRemap(
            cameras=cam_map,
            images=img_map,
            points3D=p3d_map,
            tracks=trk_map,
            point_maps=pm_map,
            ray_grids=rg_map,
            sensors=sen_map,
        ),
    )


def crop_v2_model(
    model: ModelV2,
    *,
    image_ids: Iterable[int] | None = None,
    point3d_ids: Iterable[int] | None = None,
    track_ids: Iterable[int] | None = None,
    time_range_ns: tuple[int | None, int | None] | None = None,
    include_untimed: bool = True,
    drop_unobserved_points: bool = False,
    drop_empty_tracks: bool = True,
    drop_unused_cameras: bool = False,
    drop_unused_sensors: bool = False,
    compact_ids: bool = False,
    registry: FieldRegistry | None = None,
) -> ModelV2:
    """Crop a ``ModelV2`` while preserving non-contiguous IDs (default) and full reciprocity.

    Cross-boundary ``Point2D <-> Point3D`` and ``Point3D <-> Track`` links are detached cleanly.
    """
    t_min: int | None = None
    t_max: int | None = None
    if time_range_ns is not None:
        t_min = check_optional_int64_ns(time_range_ns[0], "time_range_ns[0]")
        t_max = check_optional_int64_ns(time_range_ns[1], "time_range_ns[1]")
        if t_min is not None and t_max is not None and t_min > t_max:
            raise ValueError(f"invalid time_range_ns: {t_min} > {t_max}")

    def _in_time_window(t: int | None) -> bool:
        if time_range_ns is None:
            return True
        if t is None:
            return include_untimed
        if t_min is not None and t < t_min:
            return False
        if t_max is not None and t > t_max:
            return False
        return True

    keep_images = (
        set(model.images.keys())
        if image_ids is None
        else (set(image_ids) & set(model.images.keys()))
    )
    keep_images = {iid for iid in keep_images if _in_time_window(model.images[iid].time_ns)}

    keep_tracks = (
        set(model.tracks.keys())
        if track_ids is None
        else (set(track_ids) & set(model.tracks.keys()))
    )

    keep_points = (
        set(model.points3D.keys())
        if point3d_ids is None
        else (set(point3d_ids) & set(model.points3D.keys()))
    )
    if track_ids is not None:
        keep_points = {pid for pid in keep_points if model.points3D[pid].track_id in keep_tracks}
    keep_points = {pid for pid in keep_points if _in_time_window(model.points3D[pid].time_ns)}

    if drop_unobserved_points:
        keep_points = {
            pid
            for pid in keep_points
            if any(obs.image_id in keep_images for obs in model.points3D[pid].observations)
        }

    with use_field_registry(registry):
        new_points: dict[int, Point3DV2] = {}
        for pid in sorted(keep_points):
            pt = model.points3D[pid]
            surviving_obs = [obs for obs in pt.observations if obs.image_id in keep_images]
            new_tid = (
                pt.track_id if (pt.track_id is not None and pt.track_id in keep_tracks) else None
            )
            new_points[pid] = Point3DV2(
                point3d_id=pid,
                xyz=pt.xyz,
                rgb=pt.rgb,
                error=pt.error,
                time_ns=pt.time_ns,
                track_id=new_tid,
                observations=surviving_obs,
                extensions=dict(pt.extensions),
            )

        new_images: dict[int, ImageV2] = {}
        used_cameras: set[int] = set()
        used_sensors: set[int] = set()
        for iid in sorted(keep_images):
            img = model.images[iid]
            used_cameras.add(img.camera_id)
            if img.sensor_id is not None:
                used_sensors.add(img.sensor_id)
            new_p2d = [
                Point2DV2(
                    x=p.x,
                    y=p.y,
                    point3d_id=p.point3d_id if (p.point3d_id in new_points) else None,
                )
                for p in img.points2D
            ]
            new_images[iid] = ImageV2(
                image_id=iid,
                camera_id=img.camera_id,
                name=img.name,
                registered=img.registered,
                qvec=img.qvec,
                tvec=img.tvec,
                time_ns=img.time_ns,
                points2D=new_p2d,
                point_map_id=img.point_map_id,
                ray_grid_id=img.ray_grid_id,
                extensions=dict(img.extensions),
                sensor_id=img.sensor_id,
            )

        keep_cameras = used_cameras if drop_unused_cameras else set(model.cameras.keys())
        new_cameras = {
            cid: CameraV2(
                camera_id=cam.camera_id,
                width=cam.width,
                height=cam.height,
                intrinsics_kind=cam.intrinsics_kind,
                model=cam.model,
                params=cam.params,
                ray_grid_id=cam.ray_grid_id,
                extensions=dict(cam.extensions),
            )
            for cid, cam in model.cameras.items()
            if cid in keep_cameras
        }

        keep_sensors = used_sensors if drop_unused_sensors else set(model.sensors.keys())
        new_sensors = {
            sid: SensorV2(
                sensor_id=sen.sensor_id,
                name=sen.name,
                extensions=dict(sen.extensions),
            )
            for sid, sen in model.sensors.items()
            if sid in keep_sensors
        }

        new_tracks: dict[int, TrackV2] = {}
        for tid in sorted(keep_tracks):
            trk = model.tracks[tid]
            members = [pid for pid in trk.point3d_ids if pid in new_points]
            if drop_empty_tracks and not members:
                continue
            members.sort(key=lambda pid: _track_member_sort_key(new_points, pid))
            new_tracks[tid] = TrackV2(
                track_id=tid,
                point3d_ids=members,
                extensions=dict(trk.extensions),
            )

    crop_manifest = _clone_manifest(model.manifest)
    if new_sensors and "sensors" not in crop_manifest.tables:
        crop_manifest.tables["sensors"] = DEFAULT_SENSORS_TABLE_PATH
        crop_manifest.revalidate()
    elif not new_sensors and drop_unused_sensors and "sensors" in crop_manifest.tables:
        del crop_manifest.tables["sensors"]

    cropped = ModelV2(
        manifest=crop_manifest,
        cameras=new_cameras,
        images=new_images,
        points3D=new_points,
        tracks=new_tracks,
        sensors=new_sensors,
    )
    if compact_ids:
        cropped, _ = renumber_v2_model(cropped, compact=True, registry=registry)
    return cropped


def merge_v2_models(
    models: Sequence[ModelV2],
    *,
    id_conflict: str = "offset",
    track_merges: Sequence[tuple[int, int]] | None = None,
    check_clock_domain: bool = True,
    registry: FieldRegistry | None = None,
    _extra_ray_grid_ids_per_model: Sequence[set[str]] | None = None,
) -> tuple[ModelV2, list[IdRemap]]:
    """Structurally merge multiple ``ModelV2`` segments while maintaining strict reciprocity.

    Parameters
    ----------
    id_conflict:
        - ``"preserve"``: require all IDs (including ``ray_grid_id`` and ``point_map_id``)
          across input models to be disjoint (preserves original non-contiguous IDs verbatim;
          raises ``ValueError`` on collision).
        - ``"offset"`` (default): preserves the first model's non-contiguous IDs verbatim and
          shifts colliding subsequent models cleanly above the current max ID (and namespaces
          colliding ``ray_grid_id`` values), returning the exact :class:`IdRemap` per input.
    track_merges:
        Optional sequence of ``(target_track_id, source_track_id)`` pairs (in merged ID space)
        fusing overlapping-segment tracks into ``target_track_id`` and re-sorting members in
        non-decreasing ``time_ns`` order (allowing equal timestamps and gaps).
    check_clock_domain:
        When ``True`` (default), strictly rejects:
        - merging two or more timed models when any timed model has undeclared
          ``clock_domain=None`` (single-model relative timestamps must never be merged),
        - conflicting declared ``clock_domain`` values,
        - conflicting ``time_convention`` values (including declared vs ``None`` on timed models),
        - conflicting ``length_unit`` or ``meters_per_unit`` scales (including known vs ``None``).
    """
    if not models:
        raise ValueError("merge_v2_models requires at least one ModelV2")
    if id_conflict not in ("preserve", "offset"):
        raise ValueError(f"id_conflict must be 'preserve' or 'offset', got {id_conflict!r}")

    if check_clock_domain and len(models) > 1:
        domains = {m.manifest.clock_domain for m in models if m.manifest.clock_domain is not None}
        if len(domains) > 1:
            raise ValueError(
                "refusing to merge colmap4d.v2 models with conflicting clock_domains: "
                f"{sorted(domains)}"
            )
        timed_models = [m for m in models if m.t0_ns() is not None]
        has_undeclared_timed = any(m.manifest.clock_domain is None for m in timed_models)
        if has_undeclared_timed and (domains or len(timed_models) >= 2):
            raise ValueError(
                "refusing to merge timed colmap4d.v2 models when clock_domain is undeclared "
                "(None); undeclared relative timestamps are single-model only and must not be "
                "merged across models"
            )

        convs_declared = {
            m.manifest.time_convention for m in models if m.manifest.time_convention is not None
        }
        if len(convs_declared) > 1:
            raise ValueError(
                "refusing to merge colmap4d.v2 models with conflicting time_conventions: "
                f"{sorted(convs_declared)}"
            )
        if len(timed_models) >= 2:
            timed_convs = {m.manifest.time_convention for m in timed_models}
            if len(timed_convs) > 1:
                raise ValueError(
                    "refusing to merge timed colmap4d.v2 models mixing declared and undeclared "
                    f"time_convention: {sorted(repr(c) for c in timed_convs)}"
                )

        units = {m.manifest.length_unit for m in models}
        if len(units) > 1:
            raise ValueError(
                f"refusing to merge models with conflicting length_units: {sorted(units)}"
            )

        mpus = [m.manifest.meters_per_unit for m in models]
        non_none_mpus = [v for v in mpus if v is not None]
        if non_none_mpus:
            if len(non_none_mpus) != len(mpus):
                raise ValueError(
                    "refusing to merge models mixing known meters_per_unit with undeclared None"
                )
            ref_mpu = non_none_mpus[0]
            if any(not math.isclose(v, ref_mpu, rel_tol=1e-9, abs_tol=0.0) for v in non_none_mpus):
                raise ValueError(
                    f"refusing to merge models with conflicting meters_per_unit: {non_none_mpus}"
                )

    all_domains = {m.manifest.clock_domain for m in models}
    declared_domains = {d for d in all_domains if d is not None}
    all_convs = {m.manifest.time_convention for m in models}
    declared_convs = {c for c in all_convs if c is not None}
    timed_models_all = [m for m in models if m.t0_ns() is not None]
    all_mpus = [m.manifest.meters_per_unit for m in models]
    non_none_mpus_all = [v for v in all_mpus if v is not None]

    base_manifest = _clone_manifest(models[0].manifest)
    if len(models) > 1:
        # Never mislabel merged timestamps with models[0]'s clock_domain/convention/scale
        # when heterogeneous models are force-merged with check_clock_domain=False.
        has_domain_conflict = len(declared_domains) > 1 or (
            bool(declared_domains)
            and any(m.manifest.clock_domain is None for m in timed_models_all)
        )
        if has_domain_conflict:
            base_manifest.clock_domain = None
        elif base_manifest.clock_domain is None and len(declared_domains) == 1:
            base_manifest.clock_domain = next(iter(declared_domains))

        has_conv_conflict = len(declared_convs) > 1 or (
            len(timed_models_all) >= 2
            and len({m.manifest.time_convention for m in timed_models_all}) > 1
        )
        if has_conv_conflict:
            base_manifest.time_convention = None
        elif base_manifest.time_convention is None and len(declared_convs) == 1:
            base_manifest.time_convention = next(iter(declared_convs))

        if non_none_mpus_all:
            ref_m = non_none_mpus_all[0]
            if len(non_none_mpus_all) != len(all_mpus) or any(
                not math.isclose(v, ref_m, rel_tol=1e-9, abs_tol=0.0) for v in non_none_mpus_all
            ):
                base_manifest.meters_per_unit = None

    if any(m.sensors or ("sensors" in m.manifest.tables) for m in models):
        if "sensors" not in base_manifest.tables:
            first_sen_path = next(
                (m.manifest.tables["sensors"] for m in models if "sensors" in m.manifest.tables),
                DEFAULT_SENSORS_TABLE_PATH,
            )
            base_manifest.tables["sensors"] = first_sen_path
            base_manifest.revalidate()

    merged = ModelV2(manifest=base_manifest)
    remaps: list[IdRemap] = []
    used_rg_ids: set[str] = set()
    used_pm_ids: set[int] = set()

    for idx, seg in enumerate(models):
        cam_off = img_off = p3d_off = trk_off = sen_off = 0
        rg_explicit: dict[str, str] | None = None
        extra_rg = (
            _extra_ray_grid_ids_per_model[idx]
            if _extra_ray_grid_ids_per_model is not None
            else None
        )
        seg_rg_ids = _collect_model_ray_grid_ids(seg, extra_ray_grid_ids=extra_rg)
        seg_pm_ids = {
            img.point_map_id for img in seg.images.values() if img.point_map_id is not None
        }

        if idx > 0:
            cam_col = bool(set(seg.cameras) & set(merged.cameras))
            img_col = bool(set(seg.images) & set(merged.images))
            p3d_col = bool(set(seg.points3D) & set(merged.points3D))
            trk_col = bool(set(seg.tracks) & set(merged.tracks))
            sen_col = bool(set(seg.sensors) & set(merged.sensors))
            rg_col = seg_rg_ids & used_rg_ids
            pm_col = seg_pm_ids & used_pm_ids
            if id_conflict == "preserve":
                if cam_col or img_col or p3d_col or trk_col or sen_col or rg_col or pm_col:
                    raise ValueError(
                        f"segment {idx} has colliding IDs under id_conflict='preserve' "
                        f"(cam={cam_col}, img={img_col}, p3d={p3d_col}, trk={trk_col}, "
                        f"sensor={sen_col}, ray_grid={bool(rg_col)}, point_map={bool(pm_col)})"
                    )
            else:
                if cam_col and merged.cameras:
                    cam_off = max(merged.cameras) + 1 - min(seg.cameras)
                if (img_col or pm_col) and (merged.images or used_pm_ids):
                    floor_img = max(set(merged.images) | used_pm_ids) + 1
                    img_off = max(0, floor_img - min(seg.images)) if seg.images else 0
                if p3d_col and merged.points3D:
                    p3d_off = max(merged.points3D) + 1 - min(seg.points3D)
                if trk_col and merged.tracks:
                    trk_off = max(merged.tracks) + 1 - min(seg.tracks)
                if sen_col and merged.sensors:
                    sen_off = max(merged.sensors) + 1 - min(seg.sensors)
                if rg_col:
                    rg_explicit = {}
                    local_used = set(used_rg_ids)
                    for old_rg in sorted(seg_rg_ids):
                        if old_rg in local_used:
                            new_rg = _make_unique_ray_grid_id(old_rg, f"seg{idx}_", local_used)
                        else:
                            new_rg = old_rg
                        rg_explicit[old_rg] = new_rg
                        local_used.add(new_rg)

        shifted, remap = renumber_v2_model(
            seg,
            camera_offset=cam_off,
            image_offset=img_off,
            point3d_offset=p3d_off,
            track_offset=trk_off,
            sensor_offset=sen_off,
            ray_grid_id_map=rg_explicit,
            compact=False,
            registry=registry,
            _extra_ray_grid_ids=extra_rg,
        )
        # Ensure shifted point_map_ids don't collide with previously merged point_map_ids
        pm_fix: dict[int, int] = dict(remap.point_maps)
        for img in shifted.images.values():
            if img.point_map_id is not None and img.point_map_id in used_pm_ids:
                new_pm = check_uint32(
                    max(used_pm_ids | set(merged.images) | set(shifted.images)) + 1,
                    "merged point_map_id",
                )
                for k_old, v_mid in list(pm_fix.items()):
                    if v_mid == img.point_map_id:
                        pm_fix[k_old] = new_pm
                img.point_map_id = new_pm
        if pm_fix != remap.point_maps:
            remap = IdRemap(
                cameras=remap.cameras,
                images=remap.images,
                points3D=remap.points3D,
                tracks=remap.tracks,
                point_maps=pm_fix,
                ray_grids=remap.ray_grids,
                sensors=remap.sensors,
            )

        remaps.append(remap)
        used_rg_ids.update(remap.ray_grids.values())
        used_pm_ids.update(
            img.point_map_id for img in shifted.images.values() if img.point_map_id is not None
        )
        merged.cameras.update(shifted.cameras)
        merged.images.update(shifted.images)
        merged.points3D.update(shifted.points3D)
        merged.tracks.update(shifted.tracks)
        merged.sensors.update(shifted.sensors)

    if track_merges:
        for target_tid, source_tid in track_merges:
            if target_tid == source_tid:
                continue
            if target_tid not in merged.tracks:
                raise KeyError(f"track_merges target_track_id {target_tid} not found")
            if source_tid not in merged.tracks:
                raise KeyError(f"track_merges source_track_id {source_tid} not found")
            src_trk = merged.tracks.pop(source_tid)
            dst_trk = merged.tracks[target_tid]
            existing = set(dst_trk.point3d_ids)
            for pid in src_trk.point3d_ids:
                merged.points3D[pid].track_id = target_tid
                if pid not in existing:
                    dst_trk.point3d_ids.append(pid)
                    existing.add(pid)
            dst_trk.point3d_ids.sort(key=lambda pid: _track_member_sort_key(merged.points3D, pid))

    return merged, remaps


# --------------------------------------------------------------------------- #
# Directory-level sidecar-synchronized structural operations (staged commit)
# --------------------------------------------------------------------------- #
def _identity_remap_for_model(model: ModelV2) -> IdRemap:
    rg_ids = _collect_model_ray_grid_ids(model)
    pm_ids = {img.point_map_id for img in model.images.values() if img.point_map_id is not None}
    return IdRemap(
        cameras={cid: cid for cid in model.cameras},
        images={iid: iid for iid in model.images},
        points3D={pid: pid for pid in model.points3D},
        tracks={tid: tid for tid in model.tracks},
        point_maps={pm: pm for pm in pm_ids},
        ray_grids={rg: rg for rg in rg_ids},
        sensors={sid: sid for sid in model.sensors},
    )


def _write_staged_model_with_sidecars(
    stage_dir: Path,
    out_model: ModelV2,
    sources: Sequence[tuple[Path, ModelV2, IdRemap]],
    *,
    copy_point_maps: bool,
    copy_ray_grids: bool,
    copy_dynamic_masks: bool,
    strict_dynamic_masks: bool = False,
    registry: FieldRegistry,
) -> list[IdRemap]:
    """Synchronize optional ``ray_grids``, ``point_maps``, and ``dynamic_mask_path`` into stage."""
    from colmap4d.v2.validate import validate_v2_dir
    from colmap4d.validate import exit_code

    # 1. Ray grids (.c4ray + ray_grids.json)
    out_ray_grids: dict[str, RayGridMeta] = {}
    effective_rg_maps: list[dict[str, str]] = [dict(rmp.ray_grids) for _, _, rmp in sources]

    if copy_ray_grids:
        used_rg_ids: set[str] = set()
        for seg_idx, (src_dir, _src_m, remap) in enumerate(sources):
            if not (src_dir / RAY_GRIDS_JSON).is_file():
                continue
            src_rgs = load_ray_grids_manifest(src_dir)
            seg_rg_map = effective_rg_maps[seg_idx]
            for old_rg_id, old_rg_meta in src_rgs.items():
                old_cam_id = old_rg_meta.binding.camera_id
                if old_cam_id not in remap.cameras:
                    continue
                new_cam_id = remap.cameras[old_cam_id]
                if new_cam_id not in out_model.cameras:
                    continue
                if old_rg_meta.binding.scope == "image":
                    assert old_rg_meta.binding.image_id is not None
                    old_img_id = old_rg_meta.binding.image_id
                    if old_img_id not in remap.images:
                        continue
                    new_img_id = remap.images[old_img_id]
                    if new_img_id not in out_model.images:
                        continue
                    new_binding = RayGridBinding(
                        scope="image", camera_id=new_cam_id, image_id=new_img_id
                    )
                else:
                    new_binding = RayGridBinding(scope="camera", camera_id=new_cam_id)

                new_rg_id = seg_rg_map.get(old_rg_id, old_rg_id)
                if new_rg_id in used_rg_ids:
                    new_rg_id = _make_unique_ray_grid_id(old_rg_id, f"seg{seg_idx}_", used_rg_ids)
                seg_rg_map[old_rg_id] = new_rg_id
                used_rg_ids.add(new_rg_id)

                src_c4ray = _resolve_safe_path(src_dir, old_rg_meta.path)
                if not src_c4ray.is_file():
                    raise FileNotFoundError(
                        f"{src_dir}: referenced ray_grid file {old_rg_meta.path!r} is missing"
                    )
                new_rel = f"ray_grids/{new_rg_id}.c4ray"
                rewrite_ray_grid_file_identity(
                    src_c4ray,
                    stage_dir / new_rel,
                    ray_grid_id=new_rg_id,
                    binding=new_binding,
                )
                out_ray_grids[new_rg_id] = RayGridMeta(
                    ray_grid_id=new_rg_id,
                    path=new_rel,
                    binding=new_binding,
                    pixel_domain=old_rg_meta.pixel_domain,
                    ray_encoding=old_rg_meta.ray_encoding,
                    origin_mode=old_rg_meta.origin_mode,
                    dtype=old_rg_meta.dtype,
                    has_valid_mask=old_rg_meta.has_valid_mask,
                    provenance=old_rg_meta.provenance,
                    extra=dict(old_rg_meta.extra),
                )
        if out_ray_grids:
            write_ray_grids_manifest(
                stage_dir, out_ray_grids, length_unit=out_model.manifest.length_unit
            )
    else:
        for cam in out_model.cameras.values():
            if cam.intrinsics_kind == "ray_grid":
                raise ValueError(
                    f"camera {cam.camera_id} uses intrinsics_kind='ray_grid' but "
                    "copy_ray_grids=False"
                )
        for img in out_model.images.values():
            img.ray_grid_id = None

    # 2. Point maps (.c4pm + point_maps.json)
    out_point_maps: dict[int, PointMapMeta] = {}
    pm_manifest_domains: set[str] = set()
    pm_manifest_convs: set[str] = set()
    if copy_point_maps:
        for seg_idx, (src_dir, _src_m, remap) in enumerate(sources):
            if not (src_dir / POINT_MAPS_JSON).is_file():
                continue
            src_pm_manifest = load_point_maps_manifest(src_dir, include_legacy=False)
            if src_pm_manifest.clock_domain is not None:
                pm_manifest_domains.add(src_pm_manifest.clock_domain)
            if src_pm_manifest.time_convention is not None:
                pm_manifest_convs.add(src_pm_manifest.time_convention)
            seg_rg_map = effective_rg_maps[seg_idx]
            for old_iid, old_pm_meta in src_pm_manifest.point_maps.items():
                if old_iid not in remap.images:
                    continue
                new_iid = remap.images[old_iid]
                if new_iid not in out_model.images:
                    continue
                new_img = out_model.images[new_iid]
                if old_pm_meta.camera_id is not None:
                    new_cam_id: int | None = remap.cameras.get(
                        old_pm_meta.camera_id, new_img.camera_id
                    )
                else:
                    new_cam_id = None
                new_rg_id = (
                    seg_rg_map.get(old_pm_meta.ray_grid_id, old_pm_meta.ray_grid_id)
                    if old_pm_meta.ray_grid_id is not None
                    else None
                )
                src_c4pm = _resolve_safe_path(src_dir, old_pm_meta.path)
                if not src_c4pm.is_file():
                    raise FileNotFoundError(
                        f"{src_dir}: referenced point_map file {old_pm_meta.path!r} is missing"
                    )
                new_rel = f"point_maps/image_{new_iid}.c4pm"
                rewrite_point_map_file_identity(
                    src_c4pm,
                    stage_dir / new_rel,
                    image_id=new_iid,
                    camera_id=new_cam_id,
                    ray_grid_id=new_rg_id,
                )
                eff_pm_domain = (
                    old_pm_meta.clock_domain
                    if old_pm_meta.clock_domain is not None
                    else (
                        src_pm_manifest.clock_domain
                        if old_pm_meta.time_source == "explicit"
                        else None
                    )
                )
                eff_pm_conv = (
                    old_pm_meta.time_convention
                    if old_pm_meta.time_convention is not None
                    else (
                        src_pm_manifest.time_convention
                        if old_pm_meta.time_source == "explicit"
                        else None
                    )
                )
                out_point_maps[new_iid] = PointMapMeta(
                    image_id=new_iid,
                    camera_id=new_cam_id,
                    path=new_rel,
                    fields=old_pm_meta.fields,
                    pixel_domain=old_pm_meta.pixel_domain,
                    dtype=old_pm_meta.dtype,
                    color_dtype=old_pm_meta.color_dtype,
                    color_range=old_pm_meta.color_range,
                    color_space=old_pm_meta.color_space,
                    depth_kind=old_pm_meta.depth_kind,
                    xyz_depth_consistency=old_pm_meta.xyz_depth_consistency,
                    ray_grid_id=new_rg_id,
                    meters_per_unit=old_pm_meta.meters_per_unit,
                    has_valid_mask=old_pm_meta.has_valid_mask,
                    has_confidence=old_pm_meta.has_confidence,
                    time_ns=old_pm_meta.time_ns,
                    time_source=old_pm_meta.time_source,
                    clock_domain=eff_pm_domain,
                    time_convention=eff_pm_conv,
                    provenance=old_pm_meta.provenance,
                    source_format="unified_v2",
                    extra=dict(old_pm_meta.extra),
                )
                new_img.point_map_id = new_iid
        if out_point_maps:
            write_point_maps_manifest(
                stage_dir,
                out_point_maps,
                length_unit=out_model.manifest.length_unit,
                meters_per_unit=out_model.manifest.meters_per_unit,
                clock_domain=(
                    next(iter(pm_manifest_domains)) if len(pm_manifest_domains) == 1 else None
                ),
                time_convention=(
                    next(iter(pm_manifest_convs)) if len(pm_manifest_convs) == 1 else None
                ),
            )
    else:
        for img in out_model.images.values():
            img.point_map_id = None

    # 3. Optional dynamic_mask_path files on disk:
    #    - Pre-reserve ALL logical declared paths across segments so a missing file in segment A
    #      can NEVER be shadowed/cross-linked by a real file written by segment B.
    #    - Loop-allocate unique prefixed paths on collision so nested paths (e.g. seg1/masks/a.bin
    #      already owned by seg0) are NEVER silently overwritten.
    if copy_dynamic_masks:
        all_reserved_masks: set[str] = set()
        for _src_dir, src_m, remap in sources:
            for old_iid, old_img in src_m.images.items():
                new_iid = remap.images.get(old_iid)
                if new_iid is None or new_iid not in out_model.images:
                    continue
                rel_mask = old_img.extensions.get("dynamic_mask_path")
                if rel_mask:
                    all_reserved_masks.add(rel_mask)

        owner_of_path: dict[str, int] = {}
        copied_paths: set[str] = set()
        for seg_idx, (src_dir, src_m, remap) in enumerate(sources):
            seg_rename_map: dict[str, str] = {}
            for old_iid in sorted(src_m.images):
                old_img = src_m.images[old_iid]
                new_iid = remap.images.get(old_iid)
                if new_iid is None or new_iid not in out_model.images:
                    continue
                rel_mask = old_img.extensions.get("dynamic_mask_path")
                if not rel_mask:
                    continue
                if rel_mask not in seg_rename_map:
                    if rel_mask not in owner_of_path:
                        dst_rel = rel_mask
                    else:
                        cand = f"seg{seg_idx}/{rel_mask}"
                        suffix_n = 1
                        while cand in all_reserved_masks or cand in owner_of_path:
                            cand = f"seg{seg_idx}_{suffix_n}/{rel_mask}"
                            suffix_n += 1
                        dst_rel = cand
                    seg_rename_map[rel_mask] = dst_rel
                    owner_of_path[dst_rel] = seg_idx
                    all_reserved_masks.add(dst_rel)
                dst_rel = seg_rename_map[rel_mask]
                out_model.images[new_iid].extensions["dynamic_mask_path"] = dst_rel

                src_mask = _resolve_safe_path(src_dir, rel_mask)
                if not src_mask.is_file():
                    if strict_dynamic_masks:
                        raise FileNotFoundError(
                            f"{src_dir}: referenced dynamic_mask_path {rel_mask!r} "
                            f"(image {old_iid}) is missing on disk"
                        )
                    continue
                if dst_rel not in copied_paths:
                    dst_mask = _resolve_safe_path(stage_dir, dst_rel, for_write=True)
                    dst_mask.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_mask, dst_mask)
                    copied_paths.add(dst_rel)

    # 4. Write all core tables (+ optional sensors) + manifest into stage_dir & validate
    manifest_to_write = out_model.manifest
    if out_model.sensors and "sensors" not in manifest_to_write.tables:
        manifest_to_write = _clone_manifest(manifest_to_write)
        manifest_to_write.tables["sensors"] = DEFAULT_SENSORS_TABLE_PATH
        manifest_to_write.revalidate()
    table_data = {
        "cameras": out_model.cameras,
        "images": out_model.images,
        "points3D": out_model.points3D,
        "tracks": out_model.tracks,
    }
    tables_to_write = ["cameras", "images", "points3D", "tracks"]
    if "sensors" in manifest_to_write.tables:
        table_data["sensors"] = out_model.sensors
        tables_to_write.append("sensors")
    for table in tables_to_write:
        tpath = resolve_table_path(stage_dir, manifest_to_write, table)
        write_table_file(tpath, table, table_data[table], registry=registry)
    write_manifest(stage_dir, manifest_to_write)

    problems = validate_v2_dir(stage_dir, check_optional_sidecars=True, registry=registry)
    if exit_code(problems) != 0:
        errs = [str(p) for p in problems if p.severity == "ERROR"]
        raise ValueError(f"staged v2 directory failed sidecar/model validation: {errs[:5]}")

    return [
        IdRemap(
            cameras=rmp.cameras,
            images=rmp.images,
            points3D=rmp.points3D,
            tracks=rmp.tracks,
            point_maps=rmp.point_maps,
            ray_grids=dict(effective_rg_maps[idx]),
            sensors=rmp.sensors,
        )
        for idx, (_sd, _sm, rmp) in enumerate(sources)
    ]


def crop_v2_dir(
    src_dir: str | Path,
    dst_dir: str | Path,
    *,
    image_ids: Iterable[int] | None = None,
    point3d_ids: Iterable[int] | None = None,
    track_ids: Iterable[int] | None = None,
    time_range_ns: tuple[int | None, int | None] | None = None,
    include_untimed: bool = True,
    drop_unobserved_points: bool = False,
    drop_empty_tracks: bool = True,
    drop_unused_cameras: bool = False,
    drop_unused_sensors: bool = False,
    compact_ids: bool = False,
    overwrite: bool = False,
    copy_point_maps: bool = True,
    copy_ray_grids: bool = True,
    copy_dynamic_masks: bool = True,
    strict_dynamic_masks: bool = False,
    registry: FieldRegistry | None = None,
) -> Path:
    """Crop an on-disk ``colmap4d.v2`` directory AND synchronize all sidecar files/headers."""
    src = Path(src_dir)
    dst = Path(dst_dir)
    if src.resolve() == dst.resolve():
        raise ValueError("crop_v2_dir requires dst_dir != src_dir")
    reg = load_field_registry() if registry is None else registry
    src_model = read_v2_model(src, validate=True, registry=reg)
    cropped = crop_v2_model(
        src_model,
        image_ids=image_ids,
        point3d_ids=point3d_ids,
        track_ids=track_ids,
        time_range_ns=time_range_ns,
        include_untimed=include_untimed,
        drop_unobserved_points=drop_unobserved_points,
        drop_empty_tracks=drop_empty_tracks,
        drop_unused_cameras=drop_unused_cameras,
        drop_unused_sensors=drop_unused_sensors,
        compact_ids=False,
        registry=reg,
    )
    extra_rg_ids = _collect_dir_ray_grid_ids(src, cropped, copy_ray_grids=copy_ray_grids)
    if compact_ids:
        out_model, remap = renumber_v2_model(
            cropped, compact=True, registry=reg, _extra_ray_grid_ids=extra_rg_ids
        )
    else:
        out_model = cropped
        base_id_remap = _identity_remap_for_model(cropped)
        remap = IdRemap(
            cameras=base_id_remap.cameras,
            images=base_id_remap.images,
            points3D=base_id_remap.points3D,
            tracks=base_id_remap.tracks,
            point_maps=base_id_remap.point_maps,
            ray_grids={rg: rg for rg in extra_rg_ids},
            sensors=base_id_remap.sensors,
        )

    with staged_v2_directory(dst, overwrite=overwrite) as stage_dir:
        _write_staged_model_with_sidecars(
            stage_dir,
            out_model,
            [(src, src_model, remap)],
            copy_point_maps=copy_point_maps,
            copy_ray_grids=copy_ray_grids,
            copy_dynamic_masks=copy_dynamic_masks,
            strict_dynamic_masks=strict_dynamic_masks,
            registry=reg,
        )
    return dst


def renumber_v2_dir(
    src_dir: str | Path,
    dst_dir: str | Path,
    *,
    camera_id_map: Mapping[int, int] | None = None,
    image_id_map: Mapping[int, int] | None = None,
    point3d_id_map: Mapping[int, int] | None = None,
    track_id_map: Mapping[int, int] | None = None,
    ray_grid_id_map: Mapping[str, str] | None = None,
    sensor_id_map: Mapping[int, int] | None = None,
    camera_offset: int = 0,
    image_offset: int = 0,
    point3d_offset: int = 0,
    track_offset: int = 0,
    ray_grid_prefix: str = "",
    sensor_offset: int = 0,
    compact: bool = False,
    overwrite: bool = False,
    copy_point_maps: bool = True,
    copy_ray_grids: bool = True,
    copy_dynamic_masks: bool = True,
    strict_dynamic_masks: bool = False,
    registry: FieldRegistry | None = None,
) -> tuple[Path, IdRemap]:
    """Renumber an on-disk ``colmap4d.v2`` directory AND rewrite `.c4pm`/`.c4ray` headers."""
    src = Path(src_dir)
    dst = Path(dst_dir)
    if src.resolve() == dst.resolve():
        raise ValueError("renumber_v2_dir requires dst_dir != src_dir")
    reg = load_field_registry() if registry is None else registry
    src_model = read_v2_model(src, validate=True, registry=reg)
    extra_rg_ids = _collect_dir_ray_grid_ids(src, src_model, copy_ray_grids=copy_ray_grids)
    out_model, remap = renumber_v2_model(
        src_model,
        camera_id_map=camera_id_map,
        image_id_map=image_id_map,
        point3d_id_map=point3d_id_map,
        track_id_map=track_id_map,
        ray_grid_id_map=ray_grid_id_map,
        sensor_id_map=sensor_id_map,
        camera_offset=camera_offset,
        image_offset=image_offset,
        point3d_offset=point3d_offset,
        track_offset=track_offset,
        ray_grid_prefix=ray_grid_prefix,
        sensor_offset=sensor_offset,
        compact=compact,
        registry=reg,
        _extra_ray_grid_ids=extra_rg_ids,
    )
    with staged_v2_directory(dst, overwrite=overwrite) as stage_dir:
        final_remaps = _write_staged_model_with_sidecars(
            stage_dir,
            out_model,
            [(src, src_model, remap)],
            copy_point_maps=copy_point_maps,
            copy_ray_grids=copy_ray_grids,
            copy_dynamic_masks=copy_dynamic_masks,
            strict_dynamic_masks=strict_dynamic_masks,
            registry=reg,
        )
    return dst, final_remaps[0]


def merge_v2_dirs(
    src_dirs: Sequence[str | Path],
    dst_dir: str | Path,
    *,
    id_conflict: str = "offset",
    track_merges: Sequence[tuple[int, int]] | None = None,
    check_clock_domain: bool = True,
    overwrite: bool = False,
    copy_point_maps: bool = True,
    copy_ray_grids: bool = True,
    copy_dynamic_masks: bool = True,
    strict_dynamic_masks: bool = False,
    registry: FieldRegistry | None = None,
) -> tuple[Path, list[IdRemap]]:
    """Merge multiple on-disk ``colmap4d.v2`` directories AND rewrite all sidecars consistently."""
    if not src_dirs:
        raise ValueError("merge_v2_dirs requires at least one source directory")
    dst = Path(dst_dir)
    resolved_dst = dst.resolve()
    src_paths = [Path(p) for p in src_dirs]
    for sp in src_paths:
        if sp.resolve() == resolved_dst:
            raise ValueError(f"merge_v2_dirs requires dst_dir != src_dir ({sp})")
    reg = load_field_registry() if registry is None else registry
    src_models = [read_v2_model(sp, validate=True, registry=reg) for sp in src_paths]
    extra_rg_per_seg = [
        _collect_dir_ray_grid_ids(sp, sm, copy_ray_grids=copy_ray_grids)
        for sp, sm in zip(src_paths, src_models)
    ]
    merged, remaps = merge_v2_models(
        src_models,
        id_conflict=id_conflict,
        track_merges=track_merges,
        check_clock_domain=check_clock_domain,
        registry=reg,
        _extra_ray_grid_ids_per_model=extra_rg_per_seg,
    )
    with staged_v2_directory(dst, overwrite=overwrite) as stage_dir:
        final_remaps = _write_staged_model_with_sidecars(
            stage_dir,
            merged,
            list(zip(src_paths, src_models, remaps)),
            copy_point_maps=copy_point_maps,
            copy_ray_grids=copy_ray_grids,
            copy_dynamic_masks=copy_dynamic_masks,
            strict_dynamic_masks=strict_dynamic_masks,
            registry=reg,
        )
    return dst, final_remaps
