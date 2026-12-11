"""Unit tests for the face anonymization pipeline."""

import os

import numpy as np
import pytest
import trimesh
from numpy.testing import assert_allclose, assert_array_equal

from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import cedalion
import cedalion.dataclasses as cdc
import cedalion.io
from cedalion.errors import CRSMismatchError

from cedalion.geometry.photogrammetry.anonymization import (
    CapDetectionParams,
    align_to_ctf,
    anonymize_scan,
    delete_masked_vertices,
    detect_cap_boundary,
    face_mask_from_landmarks,
    isolate_head,
    revert_to_einstar_frame,
    save_anonymized_scan,
)
from cedalion.geometry.photogrammetry.anonymization.mask import (
    _sanitize_texture_from_uv,
)


@pytest.fixture
def simple_sphere_surface():
    """Sphere of radius 100 mm as a minimal TrimeshSurface for geometry-only tests."""
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=100)
    return cdc.TrimeshSurface(
        mesh=sphere, crs="digitized", units=cedalion.units.millimeter
    )


@pytest.fixture
def head_like_surface():
    """Elongated sphere; X=up, Y=anterior, Z=left (axis-normalized frame)."""
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=100)
    vertices = sphere.vertices.copy()
    vertices[:, 0] *= 1.2
    vertices[:, 1] *= 0.9
    head_mesh = trimesh.Trimesh(vertices=vertices, faces=sphere.faces)
    return cdc.TrimeshSurface(
        mesh=head_mesh, crs="digitized", units=cedalion.units.millimeter
    )


@pytest.fixture
def axis_normalized_landmarks():
    """Five landmarks on ``head_like_surface``; X=up, Y=anterior, Z=left."""
    coords = np.array([
        [0, 90, 0],      # Nz (anterior)
        [0, -90, 0],     # Iz (posterior)
        [120, 0, 0],     # Cz (top, +X)
        [0, 0, 100],     # LPA (left, +Z)
        [0, 0, -100],    # RPA (right, -Z)
    ], dtype=float)
    return cdc.build_labeled_points(
        coords,
        crs="digitized",
        units="mm",
        labels=["Nz", "Iz", "Cz", "LPA", "RPA"],
        types=[cdc.PointType.LANDMARK] * 5,
    )


@pytest.fixture
def head_torso_surface():
    """Head sphere (r=100 mm), neck and torso as one connected surface; X=up.

    The torso reaches 450 mm below the ear plane. Vertices are 5 mm apart along
    the profile, so head and torso are equally dense.
    """
    theta = np.linspace(0, 0.8 * np.pi, 40)
    outline = np.vstack([
        np.column_stack([100 * np.sin(theta), 100 * np.cos(theta)]),
        [[55, -110], [55, -150], [200, -200], [200, -450], [0, -450]],
    ])
    segments = np.linalg.norm(np.diff(outline, axis=0), axis=1)
    arc = np.concatenate([[0], np.cumsum(segments)])
    samples = np.linspace(0, arc[-1], int(arc[-1] / 5.0) + 1)
    profile = np.column_stack([np.interp(samples, arc, outline[:, i]) for i in (0, 1)])
    body = trimesh.creation.revolve(profile, sections=48)
    body.merge_vertices()
    assert body.body_count == 1
    vertices = np.asarray(body.vertices)[:, [2, 0, 1]]  # revolution axis -> X (up)
    return cdc.TrimeshSurface(
        trimesh.Trimesh(vertices, body.faces, process=False),
        crs="digitized",
        units=cedalion.units.millimeter,
    )


@pytest.fixture
def head_torso_landmarks():
    """Landmarks on the head sphere of ``head_torso_surface``."""
    return cdc.build_labeled_points(
        np.array([
            [0, 100, 0], [0, -100, 0], [100, 0, 0], [0, 0, 100], [0, 0, -100]
        ], dtype=float),
        crs="digitized",
        units="mm",
        labels=["Nz", "Iz", "Cz", "LPA", "RPA"],
        types=[cdc.PointType.LANDMARK] * 5,
    )


# midpoint of Cz and the LPA-RPA midpoint of head_torso_landmarks
_HEAD_TORSO_CENTER = np.array([50.0, 0.0, 0.0])
_HEAD_TORSO_NECK_X = -110.0


def _moved(surface, landmarks, rotation):
    """Surface and landmarks moved by a 4x4 rigid transform."""
    vertices = np.asarray(surface.mesh.vertices)
    moved = cdc.TrimeshSurface(
        trimesh.Trimesh(
            vertices @ rotation[:3, :3].T + rotation[:3, 3],
            surface.mesh.faces,
            process=False,
        ),
        crs=surface.crs,
        units=surface.units,
    )
    return moved, landmarks.points.apply_transform(rotation)


def _rigid_motions():
    """A random pose and two poses that put the fixtures' up axis (X) on Y and Z."""
    for seed, up_axis in [(1, None), (2, "y"), (3, "z")]:
        rotation = np.eye(4)
        if up_axis is None:
            rotation[:3, :3] = Rotation.random(random_state=seed).as_matrix()
        else:
            rotation[:3, :3] = Rotation.align_vectors(
                [[0, 1, 0] if up_axis == "y" else [0, 0, 1]], [[1, 0, 0]]
            )[0].as_matrix()
        rotation[:3, 3] = np.random.default_rng(seed).uniform(-300, 300, 3)
        yield rotation


_LANDMARK_KEEP_RADIUS = 8.0


def _ctf_axes(landmarks):
    """CTF origin and axes (rows) from the landmarks, independent of align_to_ctf."""
    lm = {lbl: landmarks.sel(label=lbl).pint.to("mm").pint.dequantify().values
          for lbl in ("Nz", "Cz", "LPA", "RPA")}
    origin = 0.5 * (lm["LPA"] + lm["RPA"])
    y = (lm["LPA"] - lm["RPA"]) / np.linalg.norm(lm["LPA"] - lm["RPA"])
    x = lm["Nz"] - origin
    x = x - np.dot(x, y) * y
    x /= np.linalg.norm(x)
    z = np.cross(x, y)
    z = z if np.dot(lm["Cz"] - origin, z) > 0 else -z
    return origin, np.vstack([x, y, z])


def _assert_face_deleted(surface_in, landmarks_in, surface_out, landmarks_out=None):
    """Output is a subset of the input without vertices in the lower face region.

    The region checked is anterior to the ear midpoint and below the height of
    Nz, outside the landmark spheres. It lies inside the deletion region for
    every cap height, because the cap edge is never below Nz.
    """
    v_in = np.asarray(surface_in.mesh.vertices)
    v_out = np.asarray(surface_out.mesh.vertices)
    dist, _ = cKDTree(v_in).query(v_out)
    assert dist.max() < 1e-6

    origin, axes = _ctf_axes(landmarks_in)
    v_ctf = (v_out - origin) @ axes.T
    lm_in = landmarks_in.pint.to("mm").pint.dequantify()
    lm_ctf = (lm_in.values - origin) @ axes.T
    nz_height = lm_ctf[list(lm_in.label.values).index("Nz"), 2]
    near_landmark = (
        np.linalg.norm(v_ctf[:, None] - lm_ctf[None], axis=2) < _LANDMARK_KEEP_RADIUS
    ).any(axis=1)
    in_lower_face = (v_ctf[:, 0] > 0) & (v_ctf[:, 2] < nz_height) & ~near_landmark
    assert in_lower_face.sum() == 0
    v_in_ctf = (v_in - origin) @ axes.T
    assert ((v_in_ctf[:, 0] > 0) & (v_in_ctf[:, 2] < nz_height)).any()

    if landmarks_out is not None:
        for lbl in landmarks_in.label.values:
            assert_allclose(
                landmarks_out.sel(label=lbl).pint.to("mm").pint.dequantify().values,
                landmarks_in.sel(label=lbl).pint.to("mm").pint.dequantify().values,
                atol=1e-6,
            )


_ATLAS_CELL_PX = 8


@pytest.fixture
def textured_head_surface():
    """Head-like mesh in which every face has its own UV triangle in an 8x8 px cell.

    Each cell of the gray-level texture has its own value, so a cell identifies
    its face. Vertices are not shared between faces.
    """
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=100)
    vertices = sphere.vertices.copy()
    vertices[:, 0] *= 1.2
    vertices[:, 1] *= 0.9
    n_faces = len(sphere.faces)
    n_cols = int(np.ceil(np.sqrt(n_faces)))
    size = n_cols * _ATLAS_CELL_PX
    corners = np.array([[1.5, 1.5], [6.5, 1.5], [1.5, 6.5]])
    col, row = np.arange(n_faces) % n_cols, np.arange(n_faces) // n_cols
    px = (np.stack([col, row], axis=1)[:, None, :] * _ATLAS_CELL_PX + corners[None])
    uv = np.column_stack([px[..., 0].ravel() / size, 1.0 - px[..., 1].ravel() / size])
    rng = np.random.default_rng(0)
    levels = rng.integers(60, 250, n_faces).astype(np.uint8)
    cell_image = np.zeros((n_cols, n_cols), np.uint8)
    cell_image.ravel()[:n_faces] = levels
    gray = np.kron(cell_image, np.ones((_ATLAS_CELL_PX, _ATLAS_CELL_PX), np.uint8))
    image = Image.fromarray(np.repeat(gray[..., None], 3, axis=2))
    mesh = trimesh.Trimesh(
        vertices=vertices[sphere.faces].reshape(-1, 3),
        faces=np.arange(3 * n_faces).reshape(-1, 3),
        visual=trimesh.visual.TextureVisuals(uv=uv, image=image),
        process=False,
    )
    return cdc.TrimeshSurface(mesh, crs="digitized", units=cedalion.units.mm)


def _atlas_face_index(surface, uv):
    """Input face index of each face, read from the UV cell of its centroid."""
    size = surface.mesh.visual.material.image.size[0]
    n_cols = size // _ATLAS_CELL_PX
    centroid = uv[np.asarray(surface.mesh.faces)].mean(axis=1)
    col = (centroid[:, 0] * size) // _ATLAS_CELL_PX
    row = ((1.0 - centroid[:, 1]) * size) // _ATLAS_CELL_PX
    return (row * n_cols + col).astype(int)


def _atlas_centroid_pixels(uv_faces, size):
    """Pixel (row, col) at the centroid of each face's UV triangle."""
    centroid = uv_faces.mean(axis=1)
    rows = ((1.0 - centroid[:, 1]) * size).astype(int)
    cols = (centroid[:, 0] * size).astype(int)
    return rows, cols


def test_isolate_head_only_scan_unchanged(
    simple_sphere_surface, axis_normalized_landmarks
):
    """A head-only scan (no body) is returned unchanged."""
    out, mask = isolate_head(simple_sphere_surface, axis_normalized_landmarks)
    assert out is simple_sphere_surface
    assert mask.all()


def test_isolate_reduces_count_with_body(head_torso_surface, head_torso_landmarks):
    """A torso connected to the head is cut off; every head vertex survives."""
    vertices = np.asarray(head_torso_surface.mesh.vertices)
    head_surface, mask = isolate_head(head_torso_surface, head_torso_landmarks)

    kept = np.asarray(head_surface.mesh.vertices)
    assert_array_equal(kept, vertices[mask])
    n_head = (vertices[:, 0] > _HEAD_TORSO_NECK_X).sum()
    assert (kept[:, 0] > _HEAD_TORSO_NECK_X).sum() == n_head
    assert (np.linalg.norm(kept - _HEAD_TORSO_CENTER, axis=1) >= 220.0).sum() == 0
    assert (vertices[:, 0] < -300).sum() > 0


def test_isolate_head_cuts_torso_in_every_orientation(
    head_torso_surface, head_torso_landmarks
):
    """The head is kept and the torso beyond the radius is cut in every pose."""
    vertices = np.asarray(head_torso_surface.mesh.vertices)
    n_head = (vertices[:, 0] > _HEAD_TORSO_NECK_X).sum()
    for rotation in _rigid_motions():
        moved, landmarks = _moved(head_torso_surface, head_torso_landmarks, rotation)
        head_surface, _ = isolate_head(moved, landmarks)
        kept = (
            np.asarray(head_surface.mesh.vertices) - rotation[:3, 3]
        ) @ rotation[:3, :3]
        assert (kept[:, 0] > _HEAD_TORSO_NECK_X + 1e-6).sum() == n_head
        assert (np.linalg.norm(kept - _HEAD_TORSO_CENTER, axis=1) >= 220.0).sum() == 0


def test_isolate_head_keeps_separate_components(
    head_like_surface, axis_normalized_landmarks
):
    """A separate mesh component inside the sphere, like an optode top, is kept."""
    optode = trimesh.creation.icosphere(subdivisions=2, radius=5.0)
    direction = np.array([0.8, -0.5, 0.3]) / np.linalg.norm([0.8, -0.5, 0.3])
    # point on the head ellipsoid (semi-axes 120, 90, 100) in that direction
    on_head = direction / np.linalg.norm(direction / [120.0, 90.0, 100.0])
    optode.apply_translation(on_head + 10.0 * direction)
    combined = trimesh.util.concatenate([head_like_surface.mesh, optode])
    surface = cdc.TrimeshSurface(
        trimesh.Trimesh(combined.vertices, combined.faces, process=False),
        crs="digitized",
        units=cedalion.units.mm,
    )

    isolated, _ = isolate_head(surface, axis_normalized_landmarks)
    anonymized, _ = anonymize_scan(surface, axis_normalized_landmarks)

    for result in (isolated, anonymized):
        dist, _ = cKDTree(np.asarray(result.mesh.vertices)).query(optode.vertices)
        assert (dist < 1e-6).sum() == len(optode.vertices)


def test_isolate_head_raises_on_crs_mismatch(
    simple_sphere_surface, axis_normalized_landmarks
):
    """Landmarks in another CRS than the surface are rejected."""
    landmarks = axis_normalized_landmarks.rename({"digitized": "mri"})
    with pytest.raises(CRSMismatchError):
        isolate_head(simple_sphere_surface, landmarks)


def test_align_origin_at_ear_midpoint(simple_sphere_surface, axis_normalized_landmarks):
    """CTF origin is placed at the midpoint of LPA and RPA."""
    _, aligned_lm, _ = align_to_ctf(
        simple_sphere_surface, axis_normalized_landmarks
    )
    lm = aligned_lm.pint.dequantify()
    lpa = lm.sel(label="LPA").values
    rpa = lm.sel(label="RPA").values
    assert_allclose(0.5 * (lpa + rpa), [0, 0, 0], atol=1e-6)


def test_align_to_ctf_orientation(simple_sphere_surface, axis_normalized_landmarks):
    """Nz points along +X, LPA along +Y, and Cz along +Z in the CTF frame."""
    _, aligned_lm, _ = align_to_ctf(
        simple_sphere_surface, axis_normalized_landmarks
    )
    lm = aligned_lm.pint.dequantify()
    nz = lm.sel(label="Nz").values
    lpa = lm.sel(label="LPA").values
    cz = lm.sel(label="Cz").values
    assert nz[0] > abs(nz[1]) and nz[0] > abs(nz[2])
    assert lpa[1] > abs(lpa[0]) and lpa[1] > abs(lpa[2])
    assert cz[2] > abs(cz[0]) and cz[2] > abs(cz[1])


def test_align_returns_ctf_crs(simple_sphere_surface, axis_normalized_landmarks):
    """Aligned surface carries crs='ctf'."""
    aligned_surface, _, _ = align_to_ctf(
        simple_sphere_surface, axis_normalized_landmarks
    )
    assert aligned_surface.crs == "ctf"


def test_align_raises_on_missing_landmark(
    simple_sphere_surface, axis_normalized_landmarks
):
    """ValueError is raised when a required landmark is absent."""
    partial = axis_normalized_landmarks.isel(label=slice(0, 4))
    with pytest.raises(ValueError, match="Missing landmarks"):
        align_to_ctf(simple_sphere_surface, partial)


def test_align_raises_on_degenerate_lpa_rpa(simple_sphere_surface):
    """ValueError when LPA and RPA coincide (ear axis is undefined)."""
    coords = np.array([
        [0, 100, 0],
        [0, -100, 0],
        [100, 0, 0],
        [0, 0, 50],
        [0, 0, 50],   # RPA == LPA
    ], dtype=float)
    lm = cdc.build_labeled_points(
        coords,
        crs="digitized",
        units="mm",
        labels=["Nz", "Iz", "Cz", "LPA", "RPA"],
        types=[cdc.PointType.LANDMARK] * 5,
    )
    with pytest.raises(ValueError, match="LPA and RPA coincide"):
        align_to_ctf(simple_sphere_surface, lm)


def test_align_raises_on_nz_on_ear_axis(simple_sphere_surface):
    """ValueError when Nz lies on the LPA-RPA line (X axis is undefined)."""
    coords = np.array([
        [0, 0, 50],      # Nz on LPA-RPA line (Y=Z=0 has no Nz-perp component)
        [0, -100, 0],
        [100, 0, 0],
        [0, 0, 100],
        [0, 0, -100],
    ], dtype=float)
    # Nz at (0, 0, 50): origin = 0, ear_axis along Z, Nz-origin = (0,0,50) ||
    # ear_axis -> perpendicular component is zero.
    lm = cdc.build_labeled_points(
        coords,
        crs="digitized",
        units="mm",
        labels=["Nz", "Iz", "Cz", "LPA", "RPA"],
        types=[cdc.PointType.LANDMARK] * 5,
    )
    with pytest.raises(ValueError, match="Nz lies on the LPA-RPA axis"):
        align_to_ctf(simple_sphere_surface, lm)


def _swapped(landmarks, label_a, label_b):
    """Landmarks with the labels label_a and label_b exchanged."""
    swap = {label_a: label_b, label_b: label_a}
    return landmarks.assign_coords(
        label=[swap.get(lbl, lbl) for lbl in landmarks.label.values]
    )


def test_align_to_ctf_maps_landmarks_onto_ctf_axes(
    simple_sphere_surface, axis_normalized_landmarks
):
    """Nz, Iz, Cz, LPA and RPA land on +X, -X, +Z, +Y and -Y at their distances."""
    _, aligned_lm, _ = align_to_ctf(simple_sphere_surface, axis_normalized_landmarks)
    expected = np.array([
        [90, 0, 0], [-90, 0, 0], [0, 0, 120], [0, 100, 0], [0, -100, 0]
    ], dtype=float)
    assert_allclose(aligned_lm.pint.dequantify().values, expected, atol=1e-9)


@pytest.mark.parametrize("swap", [("Nz", "Iz"), ("LPA", "RPA")])
def test_align_to_ctf_raises_on_mirrored_landmarks(
    simple_sphere_surface, axis_normalized_landmarks, swap
):
    """Swapping Nz and Iz or LPA and RPA gives a left-handed frame and raises."""
    with pytest.raises(ValueError, match="Nz and Iz are swapped, LPA and RPA"):
        align_to_ctf(simple_sphere_surface, _swapped(axis_normalized_landmarks, *swap))


def test_cap_boundary_in_sane_range():
    """cap_z stays inside the documented [Nz[2], Nz[2] + ceiling] window."""
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=100)
    verts = np.asarray(sphere.vertices)
    Nz = np.array([100, 0, 0])
    Cz = np.array([0, 0, 100])
    Lpa = np.array([0, 1, 0])
    Rpa = np.array([0, -1, 0])
    cap_z = detect_cap_boundary(verts, Nz, Cz, Lpa, Rpa)
    assert Nz[2] <= cap_z <= Nz[2] + 40.0


def test_cap_boundary_failsafe_clamps_implausible_cap():
    """Failsafe clamps cap_z to Nz[2] + eyebrow_offset_mm when detection runs hot.

    Builds a midline X-max profile that rises steeply early then creeps gently
    up to Cz; the gradient walk-back catches the gentle phase at high z, so
    without the failsafe cap_z would land above the ceiling.
    """
    z = np.linspace(0.5, 99.5, 200)
    x = 50.0 + 50.0 * np.tanh(z / 8.0) + 0.05 * z
    y = np.zeros_like(z)
    anterior = np.column_stack([x, y, z])
    posterior = np.column_stack([-x, y, z])
    verts = np.vstack([anterior, posterior])
    Nz = np.array([100.0, 0.0, 0.0])
    Cz = np.array([0.0, 0.0, 100.0])
    Lpa = np.array([0.0, 1.0, 0.0])
    Rpa = np.array([0.0, -1.0, 0.0])
    cap_z = detect_cap_boundary(verts, Nz, Cz, Lpa, Rpa)
    assert cap_z == pytest.approx(Nz[2] + 10.0)


def test_cap_boundary_failsafe_when_peak_at_edge():
    """Failsafe fires when the smoothed X-max profile peaks at the lowest bin.

    Builds an anterior X-max profile that decreases monotonically with z, so
    ``argmax(xv_s) == 0`` and the walk-back loop has no iterations to take.
    Without the failsafe, cap_z would silently stay at the first bin center
    (~Nz[2]) and the deletion mask would collapse to almost nothing.
    """
    z = np.linspace(1.0, 99.0, 197)
    x = 100.0 - 0.5 * z
    y = np.zeros_like(z)
    verts = np.column_stack([x, y, z])
    Nz = np.array([100.0, 0.0, 0.0])
    Cz = np.array([0.0, 0.0, 100.0])
    Lpa = np.array([0.0, 1.0, 0.0])
    Rpa = np.array([0.0, -1.0, 0.0])
    cap_z = detect_cap_boundary(verts, Nz, Cz, Lpa, Rpa)
    assert cap_z == pytest.approx(Nz[2] + 10.0)


def test_face_mask_region_semantics():
    """Anterior-below-cap vertex is masked; posterior and above-cap are not."""
    Nz = np.array([100, 0, 10])
    Lpa = np.array([0, 100, 0])
    Rpa = np.array([0, -100, 0])
    verts = np.array([
        [50, 0, 0],     # anterior, below cap
        [-50, 0, 0],    # posterior
        [50, 0, 50],    # anterior, above cap
    ])
    mask, _ = face_mask_from_landmarks(verts, Nz, Lpa, Rpa, cap_z=20.0)
    assert mask.tolist() == [True, False, False]


def test_face_mask_ear_sphere():
    """Vertex near LPA is masked even when posterior to the ear coronal plane."""
    Nz = np.array([100, 0, 0])
    Lpa = np.array([0, 100, 0])
    Rpa = np.array([0, -100, 0])
    # 10mm posterior to ear midpoint, but 20mm from LPA (within ear_delete_radius=40)
    verts = np.array([[-10, 80, 0]])
    mask, _ = face_mask_from_landmarks(
        verts, Nz, Lpa, Rpa, cap_z=10.0, ear_delete_radius=40.0
    )
    assert mask[0]


def test_delete_no_op_on_false_mask(simple_sphere_surface):
    """All-False mask leaves the vertex count unchanged."""
    mask = np.zeros(simple_sphere_surface.nvertices, dtype=bool)
    result = delete_masked_vertices(simple_sphere_surface, mask)
    assert result.nvertices == simple_sphere_surface.nvertices


def test_delete_partial_mask_reduces_count(simple_sphere_surface):
    """Masking one hemisphere reduces the vertex count."""
    mask = np.asarray(simple_sphere_surface.mesh.vertices)[:, 0] > 0
    result = delete_masked_vertices(simple_sphere_surface, mask)
    assert result.nvertices < simple_sphere_surface.nvertices


def test_delete_preserves_crs_and_units(simple_sphere_surface):
    """CRS and units are propagated unchanged after vertex deletion."""
    mask = np.zeros(simple_sphere_surface.nvertices, dtype=bool)
    mask[0] = True
    result = delete_masked_vertices(simple_sphere_surface, mask)
    assert result.crs == simple_sphere_surface.crs
    assert result.units == simple_sphere_surface.units


def test_revert_round_trip_with_align(simple_sphere_surface, axis_normalized_landmarks):
    """Align then revert recovers the original vertex positions."""
    aligned_surface, aligned_lm, T = align_to_ctf(
        simple_sphere_surface, axis_normalized_landmarks
    )
    reverted_surface, _ = revert_to_einstar_frame(
        aligned_surface, aligned_lm, T_align=T
    )
    assert_allclose(
        np.asarray(reverted_surface.mesh.vertices),
        np.asarray(simple_sphere_surface.mesh.vertices),
        atol=1e-6,
    )


def test_revert_round_trip_with_rotation(head_like_surface, axis_normalized_landmarks):
    """Align and revert recover vertices and landmarks of a tilted, shifted scan."""
    rotation = np.eye(4)
    rotation[:3, :3] = Rotation.from_euler("x", 37, degrees=True).as_matrix()
    rotation[:3, 3] = [40.0, -25.0, 300.0]
    surface, landmarks = _moved(head_like_surface, axis_normalized_landmarks, rotation)

    surface_ctf, landmarks_ctf, T_align = align_to_ctf(surface, landmarks)
    surface_rev, landmarks_rev = revert_to_einstar_frame(
        surface_ctf, landmarks_ctf, T_align
    )

    assert not np.allclose(
        np.asarray(surface_ctf.mesh.vertices), np.asarray(surface.mesh.vertices)
    )
    assert_allclose(
        np.asarray(surface_rev.mesh.vertices),
        np.asarray(surface.mesh.vertices),
        atol=1e-6,
    )
    assert_allclose(
        landmarks_rev.pint.dequantify().values,
        landmarks.pint.dequantify().values,
        atol=1e-6,
    )


def test_revert_raises_on_transposed_transform(
    simple_sphere_surface, axis_normalized_landmarks
):
    """A transposed T_align does not map into the surface CRS and is rejected."""
    aligned_surface, aligned_lm, T = align_to_ctf(
        simple_sphere_surface, axis_normalized_landmarks
    )
    with pytest.raises(CRSMismatchError, match="digitized"):
        revert_to_einstar_frame(aligned_surface, aligned_lm, T.transpose())


def test_revert_returns_digitized_crs(
    simple_sphere_surface, axis_normalized_landmarks
):
    """Reverted surface carries crs='digitized'."""
    aligned_surface, aligned_lm, T = align_to_ctf(
        simple_sphere_surface, axis_normalized_landmarks
    )
    reverted_surface, _ = revert_to_einstar_frame(aligned_surface, aligned_lm, T)
    assert reverted_surface.crs == "digitized"


def test_save_raises_on_bad_extension(simple_sphere_surface, tmp_path):
    """Trimesh raises on extensions it cannot export."""
    out = str(tmp_path / "out.txt")
    with pytest.raises(ValueError, match="exporter not available"):
        save_anonymized_scan(simple_sphere_surface, out)


def test_save_geometry_only(textured_head_surface, tmp_path):
    """strip_texture=True writes only the OBJ file of a textured mesh, no MTL or JPG."""
    out = str(tmp_path / "anon.obj")
    written = save_anonymized_scan(textured_head_surface, out, strip_texture=True)
    assert written == [out]
    assert sorted(os.listdir(tmp_path)) == ["anon.obj"]


def test_anonymize_scan_on_textureless_surface(
    head_like_surface, axis_normalized_landmarks
):
    """End-to-end pipeline succeeds on a textureless mesh (no UV, no JPG)."""
    assert getattr(head_like_surface.mesh.visual, "uv", None) is None
    surface_anon, landmarks_anon = anonymize_scan(
        head_like_surface, axis_normalized_landmarks
    )
    _assert_face_deleted(
        head_like_surface, axis_normalized_landmarks, surface_anon, landmarks_anon
    )
    assert getattr(surface_anon.mesh.visual, "uv", None) is None


def test_save_anonymized_scan_ply(
    head_like_surface, axis_normalized_landmarks, tmp_path
):
    """A textureless anonymized surface round-trips through a .ply export."""
    surface_anon, _ = anonymize_scan(head_like_surface, axis_normalized_landmarks)
    out = str(tmp_path / "anon.ply")
    written = save_anonymized_scan(surface_anon, out)
    assert written == [out]
    assert os.path.exists(out)
    assert not os.path.exists(str(tmp_path / "anon.mtl"))
    assert not os.path.exists(str(tmp_path / "anon.jpg"))
    reloaded = trimesh.load(out)
    assert len(reloaded.vertices) == surface_anon.nvertices


def test_anonymize_scan_deletes_face_keeps_rest(
    head_like_surface, axis_normalized_landmarks
):
    """Surviving vertices are input vertices outside the face; landmarks unchanged."""
    surface_anon, landmarks_anon = anonymize_scan(
        head_like_surface, axis_normalized_landmarks
    )
    _assert_face_deleted(
        head_like_surface, axis_normalized_landmarks, surface_anon, landmarks_anon
    )


@pytest.mark.parametrize(
    "surface_name, landmarks_name",
    [
        ("head_like_surface", "axis_normalized_landmarks"),
        ("head_torso_surface", "head_torso_landmarks"),
    ],
)
def test_anonymize_scan_rigid_motion_invariant(surface_name, landmarks_name, request):
    """Moving scan and landmarks rigidly moves the anonymized scan the same way.

    The vertices get a 0.01 mm jitter: on the exact meshes, vertices lie on
    the mask's planes and flip side with rounding errors.
    """
    surface = request.getfixturevalue(surface_name)
    landmarks = request.getfixturevalue(landmarks_name)
    rng = np.random.default_rng(0)
    jitter = rng.uniform(-0.01, 0.01, (surface.nvertices, 3))
    surface = cdc.TrimeshSurface(
        trimesh.Trimesh(
            np.asarray(surface.mesh.vertices) + jitter,
            surface.mesh.faces,
            process=False,
        ),
        crs="digitized",
        units=cedalion.units.mm,
    )
    reference, _ = anonymize_scan(surface, landmarks)
    for rotation in _rigid_motions():
        moved, moved_landmarks = _moved(surface, landmarks, rotation)

        surface_anon, _ = anonymize_scan(moved, moved_landmarks)

        moved_back = (
            np.asarray(surface_anon.mesh.vertices) - rotation[:3, 3]
        ) @ rotation[:3, :3]
        assert surface_anon.nvertices == reference.nvertices
        dist, _ = cKDTree(np.asarray(reference.mesh.vertices)).query(moved_back)
        assert dist.max() < 1e-6


def test_anonymize_scan_converts_landmark_units(
    head_like_surface, axis_normalized_landmarks
):
    """Landmarks in cm give the same anonymized surface as landmarks in mm."""
    surface_mm, _ = anonymize_scan(head_like_surface, axis_normalized_landmarks)
    surface_cm, _ = anonymize_scan(
        head_like_surface, axis_normalized_landmarks.pint.to("cm")
    )
    assert_allclose(
        np.asarray(surface_cm.mesh.vertices), np.asarray(surface_mm.mesh.vertices)
    )


def test_anonymize_scan_raises_on_surface_in_m(axis_normalized_landmarks):
    """A surface in m is rejected because radii and cap parameters are in mm."""
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.1)
    surface_m = cdc.TrimeshSurface(sphere, crs="digitized", units=cedalion.units.m)
    with pytest.raises(NotImplementedError, match="mm-scale"):
        anonymize_scan(surface_m, axis_normalized_landmarks.pint.to("m"))


def _landmarks_off_surface(surface, landmarks, distance):
    """Landmarks snapped to their nearest vertex and moved along its normal."""
    lm = landmarks.pint.dequantify()
    _, idx = cKDTree(np.asarray(surface.mesh.vertices)).query(lm.values)
    moved = (
        np.asarray(surface.mesh.vertices)[idx]
        + distance * np.asarray(surface.mesh.vertex_normals)[idx]
    )
    return cdc.build_labeled_points(
        moved,
        crs=surface.crs,
        units="mm",
        labels=list(lm.label.values),
        types=[cdc.PointType.LANDMARK] * len(moved),
    )


def test_anonymize_scan_raises_on_landmarks_off_surface(
    head_like_surface, axis_normalized_landmarks
):
    """Landmarks 11 mm off a convex scan are rejected, 9 mm off are accepted."""
    far = _landmarks_off_surface(head_like_surface, axis_normalized_landmarks, 11.0)
    with pytest.raises(ValueError, match=r"Nz 11\.0 mm"):
        anonymize_scan(head_like_surface, far)

    near = _landmarks_off_surface(head_like_surface, axis_normalized_landmarks, 9.0)
    surface_anon, _ = anonymize_scan(head_like_surface, near)
    _assert_face_deleted(head_like_surface, near, surface_anon)


def test_anonymize_scan_raises_on_landmarks_of_another_scan(
    head_like_surface, axis_normalized_landmarks
):
    """The landmarks of the same head in another scan's frame are rejected."""
    other = axis_normalized_landmarks.points.apply_transform(next(_rigid_motions()))
    with pytest.raises(ValueError, match="don't lie on this scan"):
        anonymize_scan(head_like_surface, other)


def test_anonymize_scan_raises_on_swapped_nz_iz(
    head_like_surface, axis_normalized_landmarks
):
    """Nz and Iz swapped would cut the back of the head and keep the face."""
    swapped = _swapped(axis_normalized_landmarks, "Nz", "Iz")
    with pytest.raises(ValueError, match="Nz and Iz are swapped, LPA and RPA"):
        anonymize_scan(head_like_surface, swapped)


def test_anonymize_scan_raises_when_mask_is_empty(
    head_like_surface, axis_normalized_landmarks
):
    """A head in m labeled mm lies inside the 8 mm carve-outs, so nothing is masked."""
    mesh = head_like_surface.mesh.copy()
    mesh.apply_scale(1e-3)
    surface = cdc.TrimeshSurface(mesh, crs="digitized", units=cedalion.units.mm)
    landmarks = axis_normalized_landmarks * 1e-3
    with pytest.raises(RuntimeError, match="mask selects no vertex"):
        anonymize_scan(surface, landmarks)


def test_delete_masked_vertices_keeps_uv_in_lockstep(textured_head_surface):
    """Each surviving face keeps the positions and UVs of its input face."""
    vertices = np.asarray(textured_head_surface.mesh.vertices)
    mask = vertices[:, 1] > 30.0

    result = delete_masked_vertices(textured_head_surface, mask)

    uv_out = np.asarray(result.mesh.visual.uv)
    assert len(uv_out) == result.nvertices
    face_index = _atlas_face_index(result, uv_out)
    faces_in = np.asarray(textured_head_surface.mesh.faces)
    assert_allclose(
        np.asarray(result.mesh.vertices)[np.asarray(result.mesh.faces)],
        vertices[faces_in[face_index]],
    )
    assert_allclose(
        uv_out[np.asarray(result.mesh.faces)],
        np.asarray(textured_head_surface.mesh.visual.uv)[faces_in[face_index]],
    )
    expected = ~mask[faces_in].any(axis=1)
    assert sorted(face_index) == np.flatnonzero(expected).tolist()


def test_anonymize_scan_texture_and_obj_round_trip(
    textured_head_surface, axis_normalized_landmarks, tmp_path
):
    """Faces keep their UVs; the texture is black where only deleted faces map.

    Kept texels are unchanged before JPEG compression. Reading the .obj back
    gives the same vertices, faces, UVs and image size.
    """
    surface_anon, landmarks_anon = anonymize_scan(
        textured_head_surface, axis_normalized_landmarks
    )
    _assert_face_deleted(
        textured_head_surface, axis_normalized_landmarks, surface_anon, landmarks_anon
    )
    uv_in = np.asarray(textured_head_surface.mesh.visual.uv)
    uv_out = np.asarray(surface_anon.mesh.visual.uv)
    assert len(uv_out) == surface_anon.nvertices
    faces_in = np.asarray(textured_head_surface.mesh.faces)
    kept = _atlas_face_index(surface_anon, uv_out)
    assert_allclose(
        np.asarray(surface_anon.mesh.vertices)[np.asarray(surface_anon.mesh.faces)],
        np.asarray(textured_head_surface.mesh.vertices)[faces_in[kept]],
        atol=1e-6,
    )
    deleted = np.setdiff1d(np.arange(len(faces_in)), kept)
    assert len(deleted) > 0

    out = str(tmp_path / "anon.obj")
    written = save_anonymized_scan(surface_anon, out)
    assert sorted(os.path.basename(p) for p in written) == [
        "anon.jpg", "anon.mtl", "anon.obj"
    ]
    image_in = np.asarray(textured_head_surface.mesh.visual.material.image)
    jpg = np.asarray(Image.open(tmp_path / "anon.jpg").convert("RGB")).astype(int)
    size = image_in.shape[0]
    rows, cols = _atlas_centroid_pixels(uv_in[faces_in[deleted]], size)
    assert jpg[rows, cols].max() <= 8
    sanitized = np.asarray(_sanitize_texture_from_uv(surface_anon.mesh))
    rows, cols = _atlas_centroid_pixels(uv_in[faces_in[kept]], size)
    assert_array_equal(sanitized[rows, cols], image_in[rows, cols])

    reloaded = cedalion.io.read_einstar_obj(out)
    assert reloaded.nvertices == surface_anon.nvertices
    assert reloaded.nfaces == surface_anon.nfaces
    assert_allclose(
        np.asarray(reloaded.mesh.vertices),
        np.asarray(surface_anon.mesh.vertices),
        atol=1e-6,
    )
    assert_allclose(np.asarray(reloaded.mesh.visual.uv), uv_out, atol=1e-6)
    assert reloaded.mesh.visual.material.image.size == (size, size)


def test_anonymize_scan_returns_digitized_frame(
    head_like_surface, axis_normalized_landmarks
):
    """Default return frame is 'digitized' for both surface and landmarks."""
    surface_anon, landmarks_anon = anonymize_scan(
        head_like_surface, axis_normalized_landmarks
    )
    assert surface_anon.crs == "digitized"
    assert "digitized" in landmarks_anon.dims


def test_anonymize_scan_return_frame_ctf(head_like_surface, axis_normalized_landmarks):
    """return_frame='ctf' keeps the surface in the CTF coordinate frame."""
    surface_anon, landmarks_anon = anonymize_scan(
        head_like_surface, axis_normalized_landmarks, return_frame="ctf"
    )
    assert surface_anon.crs == "ctf"


@pytest.mark.parametrize("return_frame", ["CTF", "scan"])
def test_anonymize_scan_raises_on_unknown_return_frame(
    head_like_surface, axis_normalized_landmarks, return_frame
):
    """A return_frame other than "digitized" or "ctf" is rejected."""
    with pytest.raises(ValueError, match="return_frame must be"):
        anonymize_scan(
            head_like_surface, axis_normalized_landmarks, return_frame=return_frame
        )


def test_anonymize_scan_raises_on_missing_landmark(
    head_like_surface, axis_normalized_landmarks
):
    """ValueError is raised when fewer than 5 required landmarks are provided."""
    partial = axis_normalized_landmarks.isel(label=slice(0, 3))
    with pytest.raises(ValueError, match="Missing landmarks"):
        anonymize_scan(head_like_surface, partial)


def test_anonymize_raises_on_crs_mismatch(head_like_surface):
    """CRSMismatchError when surface and landmarks live in different CRSs."""
    coords = np.array([
        [0, 100, 0], [0, -100, 0], [100, 0, 0],
        [0, 0, 100], [0, 0, -100],
    ], dtype=float)
    mismatched = cdc.build_labeled_points(
        coords,
        crs="mri",   # head_like_surface is "digitized"
        units="mm",
        labels=["Nz", "Iz", "Cz", "LPA", "RPA"],
        types=[cdc.PointType.LANDMARK] * 5,
    )
    with pytest.raises(CRSMismatchError):
        anonymize_scan(head_like_surface, mismatched)


def test_anonymize_raises_when_mask_destroys_mesh(
    head_like_surface, axis_normalized_landmarks
):
    """RuntimeError fires when the deletion mask removes >80% of vertices.

    A huge ``ear_delete_radius_mm`` puts every vertex inside one of the ear
    spheres (still gated below ``cap_z``), so far more than 80% of the head
    is wiped out and the post-condition guard trips.
    """
    with pytest.raises(RuntimeError, match="removed"):
        anonymize_scan(
            head_like_surface,
            axis_normalized_landmarks,
            ear_delete_radius_mm=10_000.0,
            cap=CapDetectionParams(
                z_ceiling=0.0,        # force the failsafe path
                eyebrow_offset=10_000.0,  # lifts cap far above the head
            ),
        )


def test_full_anonymization_pipeline(
    head_like_surface, axis_normalized_landmarks, tmp_path
):
    """End-to-end pipeline: isolate, align, mask, revert, save."""
    surface_n, _ = isolate_head(head_like_surface, axis_normalized_landmarks)

    surface_h, landmarks_n, T_ctf = align_to_ctf(surface_n, axis_normalized_landmarks)
    verts = np.asarray(surface_h.mesh.vertices)
    lm_n = landmarks_n.pint.dequantify()
    Nz = lm_n.sel(label="Nz").values
    Cz = lm_n.sel(label="Cz").values
    Lpa = lm_n.sel(label="LPA").values
    Rpa = lm_n.sel(label="RPA").values

    cap_z = detect_cap_boundary(verts, Nz, Cz, Lpa, Rpa)
    mask, _ = face_mask_from_landmarks(verts, Nz, Lpa, Rpa, cap_z=cap_z)
    surface_anon = delete_masked_vertices(surface_h, mask)
    surface_anon_dig, _ = revert_to_einstar_frame(surface_anon, landmarks_n, T_ctf)

    out = str(tmp_path / "anon.obj")
    save_anonymized_scan(surface_anon_dig, out, strip_texture=True)

    _assert_face_deleted(
        head_like_surface, axis_normalized_landmarks, surface_anon_dig
    )
    assert surface_anon_dig.crs == "digitized"
    assert os.path.exists(out)
