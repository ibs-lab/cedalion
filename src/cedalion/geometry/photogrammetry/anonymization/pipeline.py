"""Top-level orchestrator: ``anonymize_scan``.

Single entry point that chains the helper functions from ``preprocessing``
and ``mask``. The individual functions remain public so downstream code can
re-run an intermediate step or inspect the head-isolation / deletion masks,
but the canonical pipeline lives here and only here.
"""

from typing import Literal

import numpy as np

import cedalion.dataclasses as cdc
import cedalion.typing as cdt
from cedalion import units
from cedalion.errors import CRSMismatchError
from cedalion.geometry.landmarks import normalize_landmarks_labels

from ._utils import _REQUIRED_LABELS
from .mask import (
    CapDetectionParams,
    delete_masked_vertices,
    detect_cap_boundary,
    face_mask_from_landmarks,
)
from .preprocessing import (
    align_to_ctf,
    isolate_head,
    revert_to_einstar_frame,
)

MAX_LANDMARK_DISTANCE_MM = 10.0
"""Largest allowed distance in mm of a landmark from the nearest scan vertex."""


@cdc.validate_schemas
def anonymize_scan(
    surface: cdc.TrimeshSurface,
    landmarks: cdt.LabeledPoints,
    *,
    head_isolation_radius_mm: float = 220.0,
    ear_delete_radius_mm: float = 40.0,
    landmark_keep_radius_mm: float = 8.0,
    cap: CapDetectionParams = CapDetectionParams(),
    min_remaining_frac: float = 0.20,
    return_frame: Literal["digitized", "ctf"] = "digitized",
) -> tuple[cdc.TrimeshSurface, cdt.LabeledPoints]:
    """Run the full face-anonymization pipeline on a raw photogrammetry scan.

    The landmarks must lie on the scan: each of them must be within
    ``MAX_LANDMARK_DISTANCE_MM`` of a vertex of the surface.

    Steps (each is also exposed as a standalone function for inspection):

    1. ``isolate_head``: keep the sphere around the landmark head center,
       which strips body and shoulders.
    2. ``align_to_ctf``: map into the CTF coordinate system.
    3. ``detect_cap_boundary``: find the cap front edge along Z.
    4. ``face_mask_from_landmarks``: union face region + ear spheres
       (clamped below the cap), then carve out preservation spheres around
       each landmark and a midline nasion strip up to the cap.
    5. ``delete_masked_vertices``: drop triangles touching any masked
       vertex, keeping UVs in sync.
    6. (default) ``revert_to_einstar_frame``: map back into the CRS of
       ``surface``, so the output overlays the input scan and can be fed to
       ``save_anonymized_scan`` and downstream co-registration.

    Args:
        surface: TrimeshSurface with a defined CRS (typically ``"digitized"``
            from :func:`cedalion.io.read_einstar_obj`).
        landmarks: LabeledPoints with Nz, Iz, Cz, LPA, RPA (mixed-case
            aliases like Lpa/Rpa accepted; normalized via
            ``normalize_landmarks_labels``). Must share ``surface.crs``;
            the CRS string itself is arbitrary as long as both agree. Any
            length units; they are converted to ``surface.units``.
        head_isolation_radius_mm: Sphere radius around the landmark head
            center for ``isolate_head``.
        ear_delete_radius_mm: sphere radius around LPA/RPA for the ear
            region of the deletion mask.
        landmark_keep_radius_mm: per-landmark preservation sphere radius
            and half-width of the midline nasion strip.
        cap: cap-detection parameters; see :class:`CapDetectionParams`.
        min_remaining_frac: minimum fraction of vertices that must survive
            masking, otherwise a ``RuntimeError`` is raised. Catches
            pathological inputs that would silently produce a near-empty
            mesh. Set to ``0`` to disable the post-condition.
        return_frame: ``"digitized"`` (default) maps the result back into the
            CRS of ``surface``, whatever its name and scanner; ``"ctf"`` keeps
            the CTF coordinate system.

    Returns:
        Tuple of (anonymized_surface, anonymized_landmarks). CRS is
        controlled by ``return_frame``. The surface can be written with
        ``save_anonymized_scan`` when ``return_frame="digitized"``.

    Raises:
        ValueError: If a required landmark is missing or lies more than
            ``MAX_LANDMARK_DISTANCE_MM`` from the nearest vertex of the surface,
            if the landmarks are mirrored (Nz and Iz are swapped, LPA and RPA
            are swapped, or the scan is mirrored; see ``align_to_ctf``), or if
            ``return_frame`` is neither ``"digitized"`` nor ``"ctf"``.
        CRSMismatchError: If surface and landmarks are in different CRSs.
        NotImplementedError: If the surface is not in mm, because the radii and
            the cap-detection parameters are mm values.
        RuntimeError: If the mask selects no vertex, so nothing would be
            deleted, or if fewer than ``min_remaining_frac`` of the vertices
            survive the masking.
    """
    if return_frame not in ("digitized", "ctf"):
        raise ValueError(
            f'return_frame must be "digitized" or "ctf", got {return_frame!r}.'
        )
    landmarks = normalize_landmarks_labels(landmarks)
    labels = list(landmarks["label"].values)
    missing = set(_REQUIRED_LABELS) - set(labels)
    if missing:
        raise ValueError(f"Missing landmarks for anonymization: {missing}")

    if surface.crs != landmarks.points.crs:
        raise CRSMismatchError.unexpected_crs(surface.crs, landmarks.points.crs)
    if surface.units != units.mm:
        raise NotImplementedError(
            "anonymize_scan currently supports mm-scale surfaces only; got "
            f"units={surface.units}. Convert the surface to mm first (e.g. "
            "`surface.mesh.apply_scale(factor); surface.units = cedalion.units.mm`)."
        )
    landmarks = landmarks.pint.to(surface.units)

    required = landmarks.sel(label=list(_REQUIRED_LABELS))
    distances, _ = surface.kdtree.query(required.pint.dequantify().values)
    off_surface = distances > MAX_LANDMARK_DISTANCE_MM
    if off_surface.any():
        details = ", ".join(
            f"{label} {distance:.1f} mm"
            for label, distance in zip(
                np.array(_REQUIRED_LABELS)[off_surface], distances[off_surface]
            )
        )
        raise ValueError(
            f"Landmarks farther than {MAX_LANDMARK_DISTANCE_MM:.0f} mm from the "
            f"nearest scan vertex: {details}. The landmarks don't lie on this scan "
            "(wrong scan or wrong units)."
        )

    surface_iso, _ = isolate_head(surface, landmarks, radius=head_isolation_radius_mm)

    surface_h, landmarks_ctf, T_align = align_to_ctf(surface_iso, landmarks)

    Nz, Iz, Cz, Lpa, Rpa = (landmarks_ctf.sel(label=lbl).pint.dequantify().values
                            for lbl in _REQUIRED_LABELS)

    verts = np.asarray(surface_h.mesh.vertices)
    cap_z = detect_cap_boundary(verts, Nz, Cz, Lpa, Rpa, params=cap)

    mask, _ = face_mask_from_landmarks(
        verts, Nz, Lpa, Rpa,
        Iz=Iz, Cz=Cz,
        cap_z=cap_z,
        ear_delete_radius=ear_delete_radius_mm,
        landmark_keep_radius=landmark_keep_radius_mm,
    )
    if not mask.any():
        raise RuntimeError(
            "The anonymization mask selects no vertex, so nothing would be "
            "deleted and the face would stay in the scan. Likely cause: the "
            "radii are in mm but the coordinates of the scan aren't, e.g. a scan "
            "in m read with the mm default."
        )

    surface_anon = delete_masked_vertices(surface_h, mask)

    if min_remaining_frac > 0:
        remaining = surface_anon.nvertices / max(surface_h.nvertices, 1)
        if remaining < min_remaining_frac:
            raise RuntimeError(
                f"Anonymization mask removed {(1 - remaining) * 100:.1f}% of "
                f"vertices ({surface_h.nvertices} -> {surface_anon.nvertices}); "
                f"expected at least {min_remaining_frac * 100:.0f}% to survive. "
                f"Check landmark CRS and cap detection."
            )

    if return_frame == "ctf":
        return surface_anon, landmarks_ctf

    return revert_to_einstar_frame(surface_anon, landmarks_ctf, T_align)
