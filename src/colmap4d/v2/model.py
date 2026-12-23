"""In-memory ``ModelV2`` with strict bidirectional reciprocity maintenance and v2 I/O."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from colmap4d import sidecar
from colmap4d.v2.binary import (
    DEFAULT_SENSORS_TABLE_PATH,
    TABLE_MAGICS,
    TableRandomAccessReader,
    read_manifest,
    read_table_file,
    resolve_table_path,
    staged_v2_directory,
    write_manifest,
    write_table_file,
)
from colmap4d.v2.registry import FieldRegistry, load_field_registry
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


def _track_member_sort_key(points3d: dict[int, Point3DV2], pid: int) -> tuple[int, int, int]:
    t = points3d[pid].time_ns
    if t is None:
        return (1, 0, pid)
    return (0, t, pid)


@dataclass
class ModelV2:
    """Authoritative in-memory ``colmap4d.v2`` model.

    All mutators preserve:
    1. ``Point2D <-> Point3D`` bidirectional reciprocity ``(image_id, point2d_idx) <-> point3d_id``.
    2. ``Point3D <-> Track`` bidirectional reciprocity ``point.track_id <-> track.point3d_ids``.
    3. Non-decreasing ``time_ns`` order on every ``Track`` (equal timestamps and gaps allowed;
       untimed ``None`` members placed after timed members, never coerced to ``0``).
    4. Arbitrary non-contiguous IDs preserved verbatim.
    """

    manifest: ManifestV2 = field(default_factory=ManifestV2)
    cameras: dict[int, CameraV2] = field(default_factory=dict)
    images: dict[int, ImageV2] = field(default_factory=dict)
    points3D: dict[int, Point3DV2] = field(default_factory=dict)
    tracks: dict[int, TrackV2] = field(default_factory=dict)
    sensors: dict[int, SensorV2] = field(default_factory=dict)

    # ------------------------------------------------------------------ #
    # Time helpers (reusing COLMAP4D int64 ns & derived t0 rules)
    # ------------------------------------------------------------------ #
    def t0_ns(self) -> int | None:
        """Derived minimum int64 ns timestamp over all timed images & points (``None`` if none)."""
        vals: list[int] = [img.time_ns for img in self.images.values() if img.time_ns is not None]
        vals.extend(pt.time_ns for pt in self.points3D.values() if pt.time_ns is not None)
        return min(vals) if vals else None

    def rebase_time_seconds_f32(
        self, time_ns: int | None, *, t0_ns: int | None = None
    ) -> float | None:
        """Rebase a timestamp to seconds float relative to ``t0_ns`` (``None`` stays ``None``)."""
        checked_t = check_optional_int64_ns(time_ns, "time_ns")
        if checked_t is None:
            return None
        origin = self.t0_ns() if t0_ns is None else check_optional_int64_ns(t0_ns, "t0_ns")
        if origin is None:
            raise ValueError("cannot rebase time_ns when model has no timed records and t0_ns=None")
        return sidecar.rebase_to_seconds_f32(checked_t, origin)

    # ------------------------------------------------------------------ #
    # Camera mutations
    # ------------------------------------------------------------------ #
    def add_camera(self, camera: CameraV2, *, replace: bool = False) -> CameraV2:
        if not isinstance(camera, CameraV2):
            raise TypeError(f"expected CameraV2, got {type(camera).__name__}")
        if not replace and camera.camera_id in self.cameras:
            raise ValueError(f"camera_id {camera.camera_id} already exists")
        self.cameras[camera.camera_id] = camera
        return camera

    def remove_camera(self, camera_id: int, *, cascade: bool = False) -> None:
        cid = check_uint32(camera_id, "camera_id")
        if cid not in self.cameras:
            raise KeyError(f"camera_id {cid} not found")
        using = [iid for iid, img in self.images.items() if img.camera_id == cid]
        if using and not cascade:
            raise ValueError(
                f"cannot remove camera_id {cid}: referenced by {len(using)} image(s); "
                "pass cascade=True to remove dependent images"
            )
        for iid in using:
            self.remove_image(iid)
        del self.cameras[cid]

    # ------------------------------------------------------------------ #
    # Sensor (physical camera-position identity) mutations
    # ------------------------------------------------------------------ #
    def add_sensor(self, sensor: SensorV2, *, replace: bool = False) -> SensorV2:
        """Insert ``sensor`` and register optional ``manifest.tables['sensors']`` on demand."""
        if not isinstance(sensor, SensorV2):
            raise TypeError(f"expected SensorV2, got {type(sensor).__name__}")
        if not replace and sensor.sensor_id in self.sensors:
            raise ValueError(f"sensor_id {sensor.sensor_id} already exists")
        self.sensors[sensor.sensor_id] = sensor
        if "sensors" not in self.manifest.tables:
            self.manifest.tables["sensors"] = DEFAULT_SENSORS_TABLE_PATH
            self.manifest.revalidate()
        return sensor

    def remove_sensor(self, sensor_id: int, *, detach_images: bool = False) -> None:
        """Remove ``sensor_id``; requires ``detach_images=True`` if referenced by images."""
        sid = check_uint32(sensor_id, "sensor_id")
        if sid not in self.sensors:
            raise KeyError(f"sensor_id {sid} not found")
        using = [iid for iid, img in self.images.items() if img.sensor_id == sid]
        if using and not detach_images:
            raise ValueError(
                f"cannot remove sensor_id {sid}: referenced by {len(using)} image(s); "
                "pass detach_images=True to clear ImageV2.sensor_id"
            )
        for iid in using:
            self.images[iid].sensor_id = None
        del self.sensors[sid]

    # ------------------------------------------------------------------ #
    # Image & Point2D <-> Point3D reciprocity mutations
    # ------------------------------------------------------------------ #
    def add_image(self, image: ImageV2, *, sync_observations: bool = True) -> ImageV2:
        """Insert ``image``, verifying camera existence and syncing linked Point2D->Point3D."""
        if not isinstance(image, ImageV2):
            raise TypeError(f"expected ImageV2, got {type(image).__name__}")
        if image.image_id in self.images:
            raise ValueError(f"image_id {image.image_id} already exists")
        if image.camera_id not in self.cameras:
            raise ValueError(
                f"image {image.image_id} references missing camera_id {image.camera_id}"
            )
        if image.sensor_id is not None and image.sensor_id not in self.sensors:
            raise ValueError(
                f"image {image.image_id} references missing sensor_id {image.sensor_id}"
            )
        if sync_observations:
            for idx, p2d in enumerate(image.points2D):
                if p2d.point3d_id is not None:
                    if p2d.point3d_id not in self.points3D:
                        raise ValueError(
                            f"image {image.image_id} points2D[{idx}] references missing "
                            f"point3d_id {p2d.point3d_id}"
                        )
        self.images[image.image_id] = image
        if sync_observations:
            for idx, p2d in enumerate(image.points2D):
                if p2d.point3d_id is not None:
                    pt = self.points3D[p2d.point3d_id]
                    ref = ObservationRef(image.image_id, idx)
                    if ref not in pt.observations:
                        pt.observations.append(ref)
        return image

    def remove_image(
        self,
        image_id: int,
        *,
        drop_unobserved_points: bool = False,
        drop_empty_tracks: bool = False,
    ) -> None:
        """Remove ``image_id`` and cleanly detach all inverse ``Point3D.observations``."""
        iid = check_uint32(image_id, "image_id")
        if iid not in self.images:
            raise KeyError(f"image_id {iid} not found")
        img = self.images.pop(iid)
        touched_pids: set[int] = set()
        for p2d in img.points2D:
            if p2d.point3d_id is not None:
                touched_pids.add(p2d.point3d_id)
        for pid in touched_pids:
            pt = self.points3D.get(pid)
            if pt is not None:
                pt.observations = [obs for obs in pt.observations if obs.image_id != iid]
                if drop_unobserved_points and not pt.observations:
                    self.remove_point3d(pid, drop_empty_track=drop_empty_tracks)

    def add_point2d(
        self,
        image_id: int,
        x: float,
        y: float,
        *,
        point3d_id: int | None = None,
    ) -> int:
        """Append a sub-pixel ``Point2DV2`` to ``image_id`` and sync ``Point3D.observations``."""
        iid = check_uint32(image_id, "image_id")
        if iid not in self.images:
            raise KeyError(f"image_id {iid} not found")
        p2d = Point2DV2(x=x, y=y, point3d_id=point3d_id)
        if p2d.point3d_id is not None and p2d.point3d_id not in self.points3D:
            raise KeyError(f"point3d_id {p2d.point3d_id} not found")
        img = self.images[iid]
        idx = len(img.points2D)
        img.points2D.append(p2d)
        if p2d.point3d_id is not None:
            self.points3D[p2d.point3d_id].observations.append(ObservationRef(iid, idx))
        return idx

    def link_observation(self, image_id: int, point2d_idx: int, point3d_id: int) -> None:
        """Atomically link ``(image_id, point2d_idx) <-> point3d_id`` on both sides."""
        iid = check_uint32(image_id, "image_id")
        idx = check_uint32(point2d_idx, "point2d_idx")
        pid = check_uint64(point3d_id, "point3d_id")
        if iid not in self.images:
            raise KeyError(f"image_id {iid} not found")
        if pid not in self.points3D:
            raise KeyError(f"point3d_id {pid} not found")
        img = self.images[iid]
        if idx >= len(img.points2D):
            raise IndexError(
                f"image {iid}: point2d_idx {idx} out of range [0, {len(img.points2D)})"
            )
        p2d = img.points2D[idx]
        ref = ObservationRef(iid, idx)
        if p2d.point3d_id == pid:
            if ref not in self.points3D[pid].observations:
                self.points3D[pid].observations.append(ref)
            return
        if p2d.point3d_id is not None:
            old_pt = self.points3D.get(p2d.point3d_id)
            if old_pt is not None:
                old_pt.observations = [o for o in old_pt.observations if o != ref]
        p2d.point3d_id = pid
        if ref not in self.points3D[pid].observations:
            self.points3D[pid].observations.append(ref)

    def unlink_observation(self, image_id: int, point2d_idx: int) -> None:
        """Atomically unlink ``(image_id, point2d_idx)`` from its ``Point3D`` on both sides."""
        iid = check_uint32(image_id, "image_id")
        idx = check_uint32(point2d_idx, "point2d_idx")
        if iid not in self.images:
            raise KeyError(f"image_id {iid} not found")
        img = self.images[iid]
        if idx >= len(img.points2D):
            raise IndexError(
                f"image {iid}: point2d_idx {idx} out of range [0, {len(img.points2D)})"
            )
        p2d = img.points2D[idx]
        if p2d.point3d_id is None:
            return
        ref = ObservationRef(iid, idx)
        old_pt = self.points3D.get(p2d.point3d_id)
        if old_pt is not None:
            old_pt.observations = [o for o in old_pt.observations if o != ref]
        p2d.point3d_id = None

    def remove_point2d(self, image_id: int, point2d_idx: int) -> None:
        """Safely remove ``images[image_id].points2D[point2d_idx]`` and re-index inverse refs."""
        iid = check_uint32(image_id, "image_id")
        idx = check_uint32(point2d_idx, "point2d_idx")
        if iid not in self.images:
            raise KeyError(f"image_id {iid} not found")
        img = self.images[iid]
        if idx >= len(img.points2D):
            raise IndexError(
                f"image {iid}: point2d_idx {idx} out of range [0, {len(img.points2D)})"
            )
        self.unlink_observation(iid, idx)
        del img.points2D[idx]
        # Shift inverse ObservationRef.point2d_idx for all remaining linked points in this image
        touched_pids = {p2d.point3d_id for p2d in img.points2D[idx:] if p2d.point3d_id is not None}
        for pid in touched_pids:
            pt = self.points3D.get(pid)
            if pt is not None:
                pt.observations = [
                    ObservationRef(o.image_id, o.point2d_idx - 1)
                    if (o.image_id == iid and o.point2d_idx > idx)
                    else o
                    for o in pt.observations
                ]

    # ------------------------------------------------------------------ #
    # Point3D & Track bidirectional reciprocity mutations
    # ------------------------------------------------------------------ #
    def _sort_track_members(self, track_id: int) -> None:
        trk = self.tracks[track_id]
        trk.point3d_ids.sort(key=lambda pid: _track_member_sort_key(self.points3D, pid))

    def add_point3d(
        self,
        point: Point3DV2,
        *,
        create_track_if_missing: bool = True,
    ) -> Point3DV2:
        """Insert ``point``, syncing both ``Point2D <-> Point3D`` and ``Point3D <-> Track``."""
        if not isinstance(point, Point3DV2):
            raise TypeError(f"expected Point3DV2, got {type(point).__name__}")
        pid = point.point3d_id
        if pid in self.points3D:
            raise ValueError(f"point3d_id {pid} already exists")

        # Validate observation targets before mutating state
        seen_obs: set[ObservationRef] = set()
        for ref in point.observations:
            if ref in seen_obs:
                raise ValueError(f"point3D {pid}: duplicate observation {ref}")
            seen_obs.add(ref)
            if ref.image_id not in self.images:
                raise ValueError(
                    f"point3D {pid}: observation references missing image {ref.image_id}"
                )
            img = self.images[ref.image_id]
            if ref.point2d_idx >= len(img.points2D):
                raise ValueError(
                    f"point3D {pid}: observation point2d_idx {ref.point2d_idx} out of range "
                    f"for image {ref.image_id}"
                )
            existing_pid = img.points2D[ref.point2d_idx].point3d_id
            if existing_pid is not None and existing_pid != pid:
                raise ValueError(
                    f"point3D {pid}: image {ref.image_id} points2D[{ref.point2d_idx}] is already "
                    f"linked to point3d_id {existing_pid}"
                )

        if point.track_id is not None and point.track_id not in self.tracks:
            if not create_track_if_missing:
                raise ValueError(f"point3D {pid}: track_id {point.track_id} does not exist")
            self.tracks[point.track_id] = TrackV2(track_id=point.track_id, point3d_ids=[])

        self.points3D[pid] = point
        for ref in point.observations:
            self.images[ref.image_id].points2D[ref.point2d_idx].point3d_id = pid
        if point.track_id is not None:
            trk = self.tracks[point.track_id]
            if pid not in trk.point3d_ids:
                trk.point3d_ids.append(pid)
            self._sort_track_members(point.track_id)
        return point

    def create_point3d_from_image(
        self,
        *,
        point3d_id: int,
        xyz: tuple[float, float, float],
        rgb: tuple[int, int, int] = (0, 0, 0),
        target_image_id: int,
        time_ns: int | None = None,
        inherit_image_time: bool = True,
        track_id: int | None = None,
        uv: tuple[float, float] | None = None,
        error: float = 0.0,
        extensions: dict | None = None,
    ) -> Point3DV2:
        """Create a ``Point3DV2`` inheriting ``time_ns`` from ``target_image_id`` when unset.

        If ``uv=(x, y)`` is supplied, appends a linked ``Point2DV2`` to ``target_image_id``.
        """
        iid = check_uint32(target_image_id, "target_image_id")
        if iid not in self.images:
            raise KeyError(f"target_image_id {iid} not found")
        # Validate optional uv BEFORE mutating self.points3D / self.tracks (atomic on error)
        pending_p2d: Point2DV2 | None = None
        if uv is not None:
            try:
                uv_pair = tuple(uv)
            except TypeError as exc:
                raise ValueError(f"uv must be a length-2 (x, y) sequence, got {uv!r}") from exc
            if len(uv_pair) != 2:
                raise ValueError(f"uv must have 2 elements (x, y), got {len(uv_pair)}")
            pending_p2d = Point2DV2(x=uv_pair[0], y=uv_pair[1], point3d_id=None)

        resolved_t = (
            self.images[iid].time_ns if (time_ns is None and inherit_image_time) else time_ns
        )
        pt = Point3DV2(
            point3d_id=point3d_id,
            xyz=xyz,
            rgb=rgb,
            error=error,
            time_ns=resolved_t,
            track_id=track_id,
            observations=[],
            extensions=dict(extensions) if extensions else {},
        )
        self.add_point3d(pt, create_track_if_missing=True)
        if pending_p2d is not None:
            self.add_point2d(iid, pending_p2d.x, pending_p2d.y, point3d_id=pt.point3d_id)
        return pt

    def remove_point3d(self, point3d_id: int, *, drop_empty_track: bool = False) -> None:
        """Remove ``point3d_id`` and cleanly detach both ``Point2D`` and ``Track`` links."""
        pid = check_uint64(point3d_id, "point3d_id")
        if pid not in self.points3D:
            raise KeyError(f"point3d_id {pid} not found")
        pt = self.points3D.pop(pid)
        for ref in pt.observations:
            img = self.images.get(ref.image_id)
            if img is not None and ref.point2d_idx < len(img.points2D):
                if img.points2D[ref.point2d_idx].point3d_id == pid:
                    img.points2D[ref.point2d_idx].point3d_id = None
        if pt.track_id is not None and pt.track_id in self.tracks:
            trk = self.tracks[pt.track_id]
            trk.point3d_ids = [m for m in trk.point3d_ids if m != pid]
            if drop_empty_track and not trk.point3d_ids:
                del self.tracks[pt.track_id]

    def set_point3d_time(self, point3d_id: int, time_ns: int | None) -> None:
        """Update ``Point3D.time_ns`` and re-sort its parent ``Track`` to keep time order valid."""
        pid = check_uint64(point3d_id, "point3d_id")
        if pid not in self.points3D:
            raise KeyError(f"point3d_id {pid} not found")
        pt = self.points3D[pid]
        pt.time_ns = check_optional_int64_ns(time_ns, f"point3D[{pid}].time_ns")
        if pt.track_id is not None and pt.track_id in self.tracks:
            self._sort_track_members(pt.track_id)

    def add_track(self, track: TrackV2, *, sort_members: bool = True) -> TrackV2:
        """Insert ``track`` and synchronize ``Point3D.track_id`` on all member points."""
        if not isinstance(track, TrackV2):
            raise TypeError(f"expected TrackV2, got {type(track).__name__}")
        tid = track.track_id
        if tid in self.tracks:
            raise ValueError(f"track_id {tid} already exists")
        for pid in track.point3d_ids:
            if pid not in self.points3D:
                raise ValueError(f"track {tid}: member point3d_id {pid} does not exist")
            old_tid = self.points3D[pid].track_id
            if old_tid is not None and old_tid != tid:
                raise ValueError(
                    f"track {tid}: member point3d_id {pid} already belongs to track {old_tid}"
                )
        if not sort_members:
            seen_none = False
            prev_t: int | None = None
            for pid in track.point3d_ids:
                t = self.points3D[pid].time_ns
                if t is None:
                    seen_none = True
                else:
                    if seen_none:
                        raise ValueError(
                            f"track {tid}: timed member point3d_id {pid} (time_ns={t}) cannot "
                            "appear after untimed (None) member when sort_members=False"
                        )
                    if prev_t is not None and t < prev_t:
                        raise ValueError(
                            f"track {tid}: non-monotonic member time_ns ({t} < {prev_t}) at "
                            f"point3d_id {pid} when sort_members=False"
                        )
                    prev_t = t
        self.tracks[tid] = track
        for pid in track.point3d_ids:
            self.points3D[pid].track_id = tid
        if sort_members:
            self._sort_track_members(tid)
        return track

    def remove_track(self, track_id: int, *, remove_points: bool = False) -> None:
        """Remove ``track_id``; either detaches member points or deletes them."""
        tid = check_uint64(track_id, "track_id")
        if tid not in self.tracks:
            raise KeyError(f"track_id {tid} not found")
        trk = self.tracks.pop(tid)
        for pid in list(trk.point3d_ids):
            if pid in self.points3D:
                if remove_points:
                    self.points3D[pid].track_id = None
                    self.remove_point3d(pid)
                else:
                    self.points3D[pid].track_id = None

    def assign_point_to_track(
        self,
        point3d_id: int,
        track_id: int,
        *,
        create_track_if_missing: bool = True,
    ) -> None:
        """Move or attach ``point3d_id`` to ``track_id`` while preserving track time ordering."""
        pid = check_uint64(point3d_id, "point3d_id")
        tid = check_uint64(track_id, "track_id")
        if pid not in self.points3D:
            raise KeyError(f"point3d_id {pid} not found")
        pt = self.points3D[pid]
        if pt.track_id == tid and tid in self.tracks:
            if pid not in self.tracks[tid].point3d_ids:
                self.tracks[tid].point3d_ids.append(pid)
                self._sort_track_members(tid)
            return
        if pt.track_id is not None and pt.track_id in self.tracks:
            old_trk = self.tracks[pt.track_id]
            old_trk.point3d_ids = [m for m in old_trk.point3d_ids if m != pid]
        if tid not in self.tracks:
            if not create_track_if_missing:
                raise KeyError(f"track_id {tid} not found")
            self.tracks[tid] = TrackV2(track_id=tid, point3d_ids=[])
        pt.track_id = tid
        if pid not in self.tracks[tid].point3d_ids:
            self.tracks[tid].point3d_ids.append(pid)
        self._sort_track_members(tid)

    def unassign_point_from_track(self, point3d_id: int, *, drop_empty_track: bool = False) -> None:
        """Detach ``point3d_id`` from its parent track (setting ``point.track_id = None``)."""
        pid = check_uint64(point3d_id, "point3d_id")
        if pid not in self.points3D:
            raise KeyError(f"point3d_id {pid} not found")
        pt = self.points3D[pid]
        if pt.track_id is None:
            return
        old_tid = pt.track_id
        pt.track_id = None
        if old_tid in self.tracks:
            trk = self.tracks[old_tid]
            trk.point3d_ids = [m for m in trk.point3d_ids if m != pid]
            if drop_empty_track and not trk.point3d_ids:
                del self.tracks[old_tid]


# --------------------------------------------------------------------------- #
# Model-level read, write, and single-record/track random access
# --------------------------------------------------------------------------- #
def write_v2_model(
    model_dir: str | Path,
    model: ModelV2,
    *,
    overwrite: bool = False,
    validate: bool = True,
    registry: FieldRegistry | None = None,
) -> Path:
    """Validate and stage-commit a full ``colmap4d.v2`` model directory.

    Refuses to overwrite a legacy COLMAP / colmap4d v1 or unknown non-empty directory.
    Writes all 4 binary tables + ``manifest.json`` into a sibling staging directory first:
    - Fresh directory: single POSIX rename (atomic).
    - Existing v2 directory (``overwrite=True``): backup-swap with rollback on failure.
    """
    from colmap4d.v2.validate import validate_v2_model
    from colmap4d.validate import exit_code

    if not isinstance(model, ModelV2):
        raise TypeError(f"expected ModelV2, got {type(model).__name__}")
    reg = load_field_registry() if registry is None else registry
    if validate:
        problems = validate_v2_model(model, registry=reg)
        if exit_code(problems) != 0:
            errs = [str(p) for p in problems if p.severity == "ERROR"]
            raise ValueError(f"refusing to write invalid colmap4d.v2 model: {errs[:5]}")

    manifest_to_write = model.manifest
    if model.sensors and "sensors" not in manifest_to_write.tables:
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
        "cameras": model.cameras,
        "images": model.images,
        "points3D": model.points3D,
        "tracks": model.tracks,
    }
    tables_to_write = ["cameras", "images", "points3D", "tracks"]
    if "sensors" in manifest_to_write.tables:
        table_data["sensors"] = model.sensors
        tables_to_write.append("sensors")

    with staged_v2_directory(model_dir, overwrite=overwrite) as stage_dir:
        for table in tables_to_write:
            tpath = resolve_table_path(stage_dir, manifest_to_write, table)
            write_table_file(tpath, table, table_data[table], registry=reg)
        write_manifest(stage_dir, manifest_to_write)
    return Path(model_dir)


def read_v2_model(
    model_dir: str | Path,
    *,
    validate: bool = True,
    registry: FieldRegistry | None = None,
) -> ModelV2:
    """Read a full ``colmap4d.v2`` model directory (strictly rejects legacy COLMAP/v1 dirs)."""
    from colmap4d.v2.validate import validate_v2_model
    from colmap4d.validate import exit_code

    d = Path(model_dir)
    reg = load_field_registry() if registry is None else registry
    manifest = read_manifest(d)

    _, cameras = read_table_file(
        resolve_table_path(d, manifest, "cameras"), "cameras", registry=reg
    )
    _, images = read_table_file(resolve_table_path(d, manifest, "images"), "images", registry=reg)
    _, points3d = read_table_file(
        resolve_table_path(d, manifest, "points3D"), "points3D", registry=reg
    )
    _, tracks = read_table_file(resolve_table_path(d, manifest, "tracks"), "tracks", registry=reg)
    sensors = {}
    if "sensors" in manifest.tables:
        _, sensors = read_table_file(
            resolve_table_path(d, manifest, "sensors"), "sensors", registry=reg
        )

    m = ModelV2(
        manifest=manifest,
        cameras=cameras,
        images=images,
        points3D=points3d,
        tracks=tracks,
        sensors=sensors,
    )
    if validate:
        problems = validate_v2_model(m, registry=reg)
        if exit_code(problems) != 0:
            errs = [str(p) for p in problems if p.severity == "ERROR"]
            raise ValueError(f"{d}: invalid colmap4d.v2 model: {errs[:5]}")
    return m


def open_v2_table(
    model_dir: str | Path,
    table: str,
    *,
    registry: FieldRegistry | None = None,
) -> TableRandomAccessReader:
    """Open one ``colmap4d.v2`` binary table for true ``O(log N)`` random access by ID."""
    if table not in TABLE_MAGICS:
        raise ValueError(f"unknown v2 table {table!r}")
    manifest = read_manifest(model_dir)
    if table not in manifest.tables:
        raise KeyError(f"{model_dir}: manifest.tables does not declare optional table {table!r}")
    tpath = resolve_table_path(model_dir, manifest, table)
    return TableRandomAccessReader(tpath, table, registry=registry)


def read_v2_track_points(
    model_dir: str | Path,
    track_id: int,
    *,
    registry: FieldRegistry | None = None,
) -> tuple[TrackV2, list[Point3DV2]]:
    """Random-access read ONE ``TrackV2`` and ONLY its member ``Point3DV2`` records from disk."""
    tid = check_uint64(track_id, "track_id")
    manifest = read_manifest(model_dir)
    reg = load_field_registry() if registry is None else registry
    with (
        TableRandomAccessReader(
            resolve_table_path(model_dir, manifest, "tracks"), "tracks", registry=reg
        ) as trk_reader,
        TableRandomAccessReader(
            resolve_table_path(model_dir, manifest, "points3D"), "points3D", registry=reg
        ) as p3d_reader,
    ):
        trk = trk_reader.get(tid)
        if trk is None:
            raise KeyError(f"track_id {tid} not found in {model_dir}")
        pts: list[Point3DV2] = []
        for pid in trk.point3d_ids:
            pt = p3d_reader.get(pid)
            if pt is None:
                raise ValueError(
                    f"track {tid}: dangling member point3d_id {pid} missing from points3D.bin"
                )
            if pt.track_id != tid:
                raise ValueError(
                    f"track {tid}: reciprocity violation on point3d_id {pid} "
                    f"(point.track_id={pt.track_id})"
                )
            pts.append(pt)
    return trk, pts
