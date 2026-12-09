import numpy as np
import pytest
import trimesh
import xarray as xr
from scipy.ndimage import map_coordinates

import cedalion
import cedalion.dataclasses as cdc
import cedalion.geometry.segmentation as segm

SHAPE = (41, 41, 30)


def _ball_mask(center_k: float, radius: float):
    """Boolean mask of a ball centered at (20, 20, center_k), and its center."""
    ii, jj, kk = np.meshgrid(*[np.arange(s) for s in SHAPE], indexing="ij")
    center = np.array([20.0, 20.0, center_k])
    distance = np.sqrt(
        (ii - center[0]) ** 2 + (jj - center[1]) ** 2 + (kk - center[2]) ** 2
    )
    return distance <= radius, center


def _as_segmentation(mask):
    return xr.DataArray(
        mask.astype(np.uint8)[None],
        dims=["segmentation_type", "i", "j", "k"],
        coords={"segmentation_type": ["s"]},
    )


def _outward_fraction(mesh, center):
    face = (((mesh.triangles_center - center) * mesh.face_normals).sum(1) > 0).mean()
    vertex = (((mesh.vertices - center) * mesh.vertex_normals).sum(1) > 0).mean()
    return face, vertex


def _outward_fraction_by_mask(mesh, mask):
    """Fraction of faces whose normal points from the mask into the background.

    The interpolated mask is lower half a voxel in front of an outward face than half
    a voxel behind it. The normals are computed from the winding of the faces. Beyond
    the volume border the mask continues with its border values, so that faces at
    the cut are judged by the tissue next to them.
    """
    mesh = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    centers, normals = mesh.triangles_center, mesh.face_normals
    values = mask.astype(float)
    sample = {"order": 1, "mode": "nearest"}
    front = map_coordinates(values, (centers + 0.5 * normals).T, **sample)
    back = map_coordinates(values, (centers - 0.5 * normals).T, **sample)
    return (front < back).mean()


@pytest.mark.parametrize("center_k", [15.0, 6.0], ids=["closed", "cut_by_border"])
def test_surface_from_segmentation_faces_point_outward(center_k):
    """Faces and vertex normals of an extracted ball surface point outward.

    A ball cut by the volume border gives an open surface, like a head with the neck
    cut off, which trimesh cannot orient by its volume. The orientation must hold
    after a transformation, which recomputes the vertex normals from the faces.
    """
    mask, center = _ball_mask(center_k, radius=14.0)
    surface = segm.surface_from_segmentation(_as_segmentation(mask), ["s"])

    face_outward, vertex_outward = _outward_fraction(surface.mesh, center)
    assert face_outward > 0.95
    assert vertex_outward > 0.95

    t = cdc.affine_transform_from_numpy(
        np.diag([2.0, 2.0, 2.0, 1.0]), "ijk", "ras", "1", "mm"
    )
    transformed = surface.fix_vertex_normals().apply_transform(t)
    face_outward, vertex_outward = _outward_fraction(transformed.mesh, 2 * center)
    assert face_outward > 0.95
    assert vertex_outward > 0.95


def test_surface_from_segmentation_shell_faces_point_outward():
    """Faces of a shell cut by the volume border point out of the shell.

    A single tissue such as the scalp is a shell. Its inner side faces the center, so
    the distance to the center cannot judge it; the mask values on both sides of each
    face can.
    """
    outer, _ = _ball_mask(6.0, radius=14.0)
    inner, _ = _ball_mask(6.0, radius=10.0)
    shell = outer & ~inner
    surface = segm.surface_from_segmentation(_as_segmentation(shell), ["s"])
    assert _outward_fraction_by_mask(surface.mesh, shell) > 0.99


def test_fix_vertex_normals_inverts_winding():
    """fix_vertex_normals orients an inverted mesh by its faces, not by its cache."""
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=10.0)
    # remove a cap to make the mesh non-watertight and invert the winding
    keep = sphere.triangles_center[:, 2] < 8.0
    inverted = trimesh.Trimesh(sphere.vertices, sphere.faces[keep][:, ::-1])
    assert not inverted.is_watertight

    surface = cdc.TrimeshSurface(inverted, "ijk", cedalion.units.Unit("mm"))
    center = np.zeros(3)
    assert _outward_fraction(surface.mesh, center)[0] < 0.05

    fixed = surface.fix_vertex_normals()
    assert _outward_fraction(fixed.mesh, center)[0] > 0.95
    assert _outward_fraction(fixed.copy().mesh, center)[1] > 0.95
