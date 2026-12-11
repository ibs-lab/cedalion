"""Preprocessing: head isolation and CTF alignment.

Gets a photogrammetry scan into a standard reference CRS suitable for mask
building:

- ``isolate_head`` keeps the part of the scan around the landmark head center
  and strips body, shoulders and chair.
- ``align_to_ctf`` maps the scan into the CTF coordinate system
  (ALS: +X=anterior, +Y=left, +Z=up, origin at the LPA-RPA midpoint).
"""

import logging

import numpy as np

import cedalion.dataclasses as cdc
import cedalion.typing as cdt
from cedalion.errors import CRSMismatchError

from ._utils import (
    _REQUIRED_LABELS,
    _apply_affine,
    _ear_midpoint,
    _rebuild_mesh,
    _reindex_faces,
)

logger = logging.getLogger("cedalion")


@cdc.validate_schemas
def isolate_head(
    surface: cdc.TrimeshSurface,
    landmarks: cdt.LabeledPoints,
    radius: float = 220.0,
) -> tuple[cdc.TrimeshSurface, np.ndarray]:
    """Remove shoulders, body, and chair; keep only the head.

    Keeps the faces whose three vertices lie within ``radius`` of the head
    center, the midpoint of Cz and the LPA-RPA midpoint. The center comes from
    the landmarks alone, so the result doesn't depend on the orientation of the
    scan. Separate mesh components inside the sphere, such as optode tops, are
    kept.

    Args:
        surface: TrimeshSurface in any CRS.
        landmarks: LabeledPoints with the canonical labels Cz, LPA and RPA (see
            ``normalize_landmarks_labels``) in the CRS of ``surface``. They are
            converted to ``surface.units``.
        radius: Sphere radius in the units of ``surface`` (default 220 mm). A
            human head has a radius of about 90 mm; 220 mm adds margin for the
            ears and the jaw.

    Returns:
        Tuple of (head_surface, head_mask). head_mask is a boolean array of
        shape (n_vertices,) indicating which original vertices were kept. If
        every vertex is kept, head_surface is the input surface.

    Raises:
        CRSMismatchError: If surface and landmarks are in different CRSs.
        ValueError: If Cz, LPA or RPA is missing.
    """
    if surface.crs != landmarks.points.crs:
        raise CRSMismatchError.unexpected_crs(surface.crs, landmarks.points.crs)
    missing = {"Cz", "LPA", "RPA"} - set(landmarks["label"].values.tolist())
    if missing:
        raise ValueError(f"Missing landmarks for head isolation: {missing}")

    landmarks = landmarks.pint.to(surface.units).pint.dequantify()
    ear_midpoint = _ear_midpoint(
        landmarks.sel(label="LPA").values, landmarks.sel(label="RPA").values
    )
    center = 0.5 * (ear_midpoint + landmarks.sel(label="Cz").values)

    vertices = np.asarray(surface.mesh.vertices)
    faces = np.asarray(surface.mesh.faces)
    in_sphere = np.linalg.norm(vertices - center, axis=1) < radius
    face_mask = in_sphere[faces].all(axis=1)
    new_verts, new_faces, kept_vidx = _reindex_faces(vertices, faces, face_mask)

    head_mask = np.zeros(len(vertices), dtype=bool)
    head_mask[kept_vidx] = True
    if head_mask.all():
        return surface, head_mask

    new_mesh = _rebuild_mesh(
        surface.mesh,
        vertices=new_verts,
        faces=new_faces,
        vertex_index=kept_vidx,
    )
    head_surface = cdc.TrimeshSurface(new_mesh, crs=surface.crs, units=surface.units)

    logger.debug(
        f"Head isolation: {len(vertices):,} -> {len(new_verts):,} vertices, "
        f"radius={radius:.0f} {surface.units}"
    )

    return head_surface, head_mask


@cdc.validate_schemas
def align_to_ctf(
    surface: cdc.TrimeshSurface,
    landmarks: cdt.LabeledPoints,
) -> tuple[cdc.TrimeshSurface, cdt.LabeledPoints, cdt.AffineTransform]:
    """Map mesh + landmarks into the CTF anatomical CRS.

    CTF convention:

        +X = anterior (toward Nz)
        +Y = left (toward Lpa)
        +Z = up (toward Cz)
        origin = midpoint of Lpa and Rpa (interaural midpoint)

    The returned surface and landmarks carry ``crs="ctf"``.

    Args:
        surface: TrimeshSurface in any CRS, typically after ``isolate_head``.
            Labels must already be canonicalized via
            ``normalize_landmarks_labels``.
        landmarks: LabeledPoints with canonical labels Nz, Iz, Cz, LPA, RPA
            (matching the surface CRS).

    Returns:
        Tuple of (aligned_surface, aligned_landmarks, T_align).
        ``T_align`` is an :class:`~cedalion.typing.AffineTransform` with
        ``dims=["ctf", surface.crs]`` carrying pint units, suitable for
        ``points.apply_transform`` and ``TrimeshSurface.apply_transform``.

    Raises:
        ValueError: If any of the required landmarks (Nz, Iz, Cz, LPA, RPA)
            are missing, or if the landmarks are degenerate (LPA==RPA, or
            Nz on the LPA-RPA axis) so an orthonormal CTF basis cannot be
            constructed, or if they are mirrored: Cz lies below the plane
            through Nz, LPA and RPA in the right-handed frame with X toward Nz
            and Y toward LPA. This happens when Nz and Iz are swapped, LPA and
            RPA are swapped, or the scan is mirrored.
    """
    missing = set(_REQUIRED_LABELS) - set(landmarks["label"].values.tolist())
    if missing:
        raise ValueError(f"Missing landmarks for alignment: {missing}")

    Nz = landmarks.sel(label="Nz").pint.dequantify().values
    Cz = landmarks.sel(label="Cz").pint.dequantify().values
    Lpa = landmarks.sel(label="LPA").pint.dequantify().values
    Rpa = landmarks.sel(label="RPA").pint.dequantify().values
    origin = _ear_midpoint(Lpa, Rpa)

    ear_axis = Lpa - Rpa
    ear_norm = float(np.linalg.norm(ear_axis))
    if ear_norm < 1e-6:
        raise ValueError(
            f"Degenerate landmarks: LPA and RPA coincide "
            f"(|LPA - RPA| = {ear_norm:.3e} mm). Cannot define CTF Y-axis."
        )
    y_ax = ear_axis / ear_norm

    nz_dir = Nz - origin
    nz_dir = nz_dir - np.dot(nz_dir, y_ax) * y_ax
    nz_norm = float(np.linalg.norm(nz_dir))
    if nz_norm < 1e-6:
        raise ValueError(
            f"Degenerate landmarks: Nz lies on the LPA-RPA axis "
            f"(perpendicular component = {nz_norm:.3e} mm). "
            f"Cannot define CTF X-axis."
        )
    x_ax = nz_dir / nz_norm

    if np.dot(np.cross(Lpa - Rpa, Cz - origin), Nz - origin) <= 0:
        raise ValueError(
            "Mirrored landmarks: LPA - RPA, Cz and Nz form a left-handed system. "
            "Nz and Iz are swapped, LPA and RPA are swapped, or the scan is "
            "mirrored."
        )
    z_ax = np.cross(x_ax, y_ax)

    R = np.vstack([x_ax, y_ax, z_ax])
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = -R @ origin

    units_str = str(surface.units)
    T_align = cdc.affine_transform_from_numpy(
        M,
        from_crs=surface.crs,
        to_crs="ctf",
        from_units=units_str,
        to_units=units_str,
    )

    aligned_landmarks = landmarks.points.apply_transform(T_align)

    # Mesh stays on _apply_affine + _rebuild_mesh per the texture-preservation
    # contract documented in _rebuild_mesh and _copy_visual.
    aligned_verts = _apply_affine(np.asarray(surface.mesh.vertices), M)
    new_mesh = _rebuild_mesh(
        surface.mesh,
        vertices=aligned_verts,
        faces=surface.mesh.faces,
    )
    aligned_surface = cdc.TrimeshSurface(
        new_mesh, crs="ctf", units=surface.units,
    )

    return aligned_surface, aligned_landmarks, T_align


@cdc.validate_schemas
def revert_to_einstar_frame(
    surface: cdc.TrimeshSurface,
    landmarks: cdt.LabeledPoints,
    T_align: cdt.AffineTransform,
) -> tuple[cdc.TrimeshSurface, cdt.LabeledPoints]:
    """Map an aligned surface and landmarks back into the raw Einstar CRS.

    Applies the inverse of ``T_align``, so the returned mesh and landmarks land
    back in the CRS the original ``align_to_ctf`` was called from (i.e.
    ``T_align.dims[1]``), matching ``read_einstar_obj``'s output.

    Note that ``isolate_head`` is not invertible: the returned mesh is still
    head-only even though its coordinates are in the original CRS.

    Args:
        surface: TrimeshSurface in the CTF CRS (post
            ``align_to_ctf``, optionally after masking).
        landmarks: LabeledPoints in the CTF CRS.
        T_align: :class:`~cedalion.typing.AffineTransform` returned by
            ``align_to_ctf``, with dims ``[ctf, source_crs]``.

    Returns:
        Tuple of (surface_revert, landmarks_revert). The output CRS is taken
        from ``T_align.dims[1]`` (the original source CRS, typically
        ``"digitized"``); the mesh preserves UVs / vertex colors.

    Raises:
        CRSMismatchError: If ``T_align`` doesn't map into ``surface.crs``, e.g.
            because it is transposed.
    """
    if T_align.dims[0] != surface.crs:
        raise CRSMismatchError.unexpected_crs(surface.crs, T_align.dims[0])
    target_crs = T_align.dims[1]
    units_str = str(surface.units)
    M_align = T_align.pint.dequantify().values
    T_align_inv = cdc.affine_transform_from_numpy(
        np.linalg.inv(M_align),
        from_crs="ctf",
        to_crs=target_crs,
        from_units=units_str,
        to_units=units_str,
    )

    raw_landmarks = landmarks.points.apply_transform(T_align_inv)

    # Mesh stays on _apply_affine + _rebuild_mesh per the texture-preservation
    # contract documented in _rebuild_mesh and _copy_visual.
    raw_verts = _apply_affine(np.asarray(surface.mesh.vertices), np.linalg.inv(M_align))
    new_mesh = _rebuild_mesh(
        surface.mesh,
        vertices=raw_verts,
        faces=surface.mesh.faces,
    )
    raw_surface = cdc.TrimeshSurface(
        new_mesh, crs=target_crs, units=surface.units,
    )

    return raw_surface, raw_landmarks
