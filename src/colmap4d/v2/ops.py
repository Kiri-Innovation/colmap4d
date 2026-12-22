"""Structural operations on ``ModelV2``: crop, renumber, and multi-segment merge.

All operations strictly maintain ``Point2D <-> Point3D`` and ``Point3D <-> Track``
reciprocity, preserve non-contiguous IDs by default, and respect ``clock_domain``
non-merging boundaries.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from colmap4d.v2.model import ModelV2, _track_member_sort_key
from colmap4d.v2.schema import (
    CameraV2,
    ImageV2,
    ManifestV2,
    ObservationRef,
    Point2DV2,
    Point3DV2,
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


def renumber_v2_model(
    model: ModelV2,
    *,
    camera_id_map: Mapping[int, int] | None = None,
    image_id_map: Mapping[int, int] | None = None,
    point3d_id_map: Mapping[int, int] | None = None,
    track_id_map: Mapping[int, int] | None = None,
    camera_offset: int = 0,
    image_offset: int = 0,
    point3d_offset: int = 0,
    track_offset: int = 0,
    compact: bool = False,
) -> tuple[ModelV2, IdRemap]:
    """Return a new ``ModelV2`` with all IDs & cross-references remapped consistently.

    By default (``compact=False`` and zero offsets), preserves non-contiguous IDs verbatim.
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
            ray_grid_id=cam.ray_grid_id,
            extensions=dict(cam.extensions),
        )

    new_images: dict[int, ImageV2] = {}
    for old_iid, img in model.images.items():
        niid = img_map[old_iid]
        new_pm_id = (
            img_map[img.point_map_id]
            if (img.point_map_id is not None and img.point_map_id in img_map)
            else img.point_map_id
        )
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
            ray_grid_id=img.ray_grid_id,
            extensions=dict(img.extensions),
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

    return (
        ModelV2(
            manifest=_clone_manifest(model.manifest),
            cameras=new_cameras,
            images=new_images,
            points3D=new_points,
            tracks=new_tracks,
        ),
        IdRemap(cameras=cam_map, images=img_map, points3D=p3d_map, tracks=trk_map),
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
    compact_ids: bool = False,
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

    # Build cropped points with observations restricted to keep_images
    new_points: dict[int, Point3DV2] = {}
    for pid in sorted(keep_points):
        pt = model.points3D[pid]
        surviving_obs = [obs for obs in pt.observations if obs.image_id in keep_images]
        new_tid = pt.track_id if (pt.track_id is not None and pt.track_id in keep_tracks) else None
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

    # Build cropped images with Point2D.point3d_id detached if target point was dropped
    new_images: dict[int, ImageV2] = {}
    used_cameras: set[int] = set()
    for iid in sorted(keep_images):
        img = model.images[iid]
        used_cameras.add(img.camera_id)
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

    cropped = ModelV2(
        manifest=_clone_manifest(model.manifest),
        cameras=new_cameras,
        images=new_images,
        points3D=new_points,
        tracks=new_tracks,
    )
    if compact_ids:
        cropped, _ = renumber_v2_model(cropped, compact=True)
    return cropped


def merge_v2_models(
    models: Sequence[ModelV2],
    *,
    id_conflict: str = "offset",
    track_merges: Sequence[tuple[int, int]] | None = None,
    check_clock_domain: bool = True,
) -> tuple[ModelV2, list[IdRemap]]:
    """Structurally merge multiple ``ModelV2`` segments while maintaining strict reciprocity.

    Parameters
    ----------
    id_conflict:
        - ``"preserve"``: require all IDs across input models to be disjoint (preserves original
          non-contiguous IDs verbatim; raises ``ValueError`` on collision).
        - ``"offset"`` (default): preserves the first model's non-contiguous IDs verbatim and
          shifts colliding subsequent models cleanly above the current max ID, returning the
          exact :class:`IdRemap` per input model.
    track_merges:
        Optional sequence of ``(target_track_id, source_track_id)`` pairs (in merged ID space)
        fusing overlapping-segment tracks into ``target_track_id`` and re-sorting members in
        non-decreasing ``time_ns`` order (allowing equal timestamps and gaps).
    check_clock_domain:
        When ``True`` (default), refuses to merge models with conflicting declared
        ``clock_domain`` or ``length_unit`` values.
    """
    if not models:
        raise ValueError("merge_v2_models requires at least one ModelV2")
    if id_conflict not in ("preserve", "offset"):
        raise ValueError(f"id_conflict must be 'preserve' or 'offset', got {id_conflict!r}")

    # Check manifest compatibility (clock_domain, time_convention, length_unit)
    domains = {m.manifest.clock_domain for m in models if m.manifest.clock_domain is not None}
    if check_clock_domain and len(domains) > 1:
        raise ValueError(
            "refusing to merge colmap4d.v2 models with conflicting clock_domains: "
            f"{sorted(domains)}"
        )
    has_declared_domain = bool(domains)
    has_undeclared_timed = any(
        m.manifest.clock_domain is None and m.t0_ns() is not None for m in models
    )
    if check_clock_domain and has_declared_domain and has_undeclared_timed:
        raise ValueError(
            "refusing to merge a timed model with undeclared clock_domain into a declared "
            f"clock_domain {sorted(domains)}"
        )
    units = {m.manifest.length_unit for m in models}
    if check_clock_domain and len(units) > 1:
        raise ValueError(f"refusing to merge models with conflicting length_units: {sorted(units)}")

    base_manifest = _clone_manifest(models[0].manifest)
    if base_manifest.clock_domain is None and domains:
        base_manifest.clock_domain = next(iter(domains))
    convs = {m.manifest.time_convention for m in models if m.manifest.time_convention is not None}
    if base_manifest.time_convention is None and len(convs) == 1:
        base_manifest.time_convention = next(iter(convs))

    merged = ModelV2(manifest=base_manifest)
    remaps: list[IdRemap] = []

    for idx, seg in enumerate(models):
        cam_off = img_off = p3d_off = trk_off = 0
        if idx > 0:
            cam_col = bool(set(seg.cameras) & set(merged.cameras))
            img_col = bool(set(seg.images) & set(merged.images))
            p3d_col = bool(set(seg.points3D) & set(merged.points3D))
            trk_col = bool(set(seg.tracks) & set(merged.tracks))
            if id_conflict == "preserve":
                if cam_col or img_col or p3d_col or trk_col:
                    raise ValueError(
                        f"segment {idx} has colliding IDs under id_conflict='preserve' "
                        f"(cam={cam_col}, img={img_col}, p3d={p3d_col}, trk={trk_col})"
                    )
            else:
                if cam_col and merged.cameras:
                    cam_off = max(merged.cameras) + 1 - min(seg.cameras)
                if img_col and merged.images:
                    img_off = max(merged.images) + 1 - min(seg.images)
                if p3d_col and merged.points3D:
                    p3d_off = max(merged.points3D) + 1 - min(seg.points3D)
                if trk_col and merged.tracks:
                    trk_off = max(merged.tracks) + 1 - min(seg.tracks)

        shifted, remap = renumber_v2_model(
            seg,
            camera_offset=cam_off,
            image_offset=img_off,
            point3d_offset=p3d_off,
            track_offset=trk_off,
            compact=False,
        )
        remaps.append(remap)
        merged.cameras.update(shifted.cameras)
        merged.images.update(shifted.images)
        merged.points3D.update(shifted.points3D)
        merged.tracks.update(shifted.tracks)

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
