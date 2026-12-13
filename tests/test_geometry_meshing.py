import numpy as np
import trimesh

from cedalion.geometry.meshing import brain_voxel_to_vertex, surface_topology

ORIGIN = np.array([-25.0, -25.0, -25.0])
AFFINE = np.eye(4)
AFFINE[:3, 3] = ORIGIN
SHAPE = (50, 50, 50)
MEDIAL_LH = "Background+FreeSurfer_Defined_Medial_Wall_LH"
MEDIAL_RH = "Background+FreeSurfer_Defined_Medial_Wall_RH"


def _vertex_parcel(v):
    hemi = "LH" if v[0] < 0 else "RH"
    if v[2] >= 0:
        return f"A_1_{hemi}"
    if v[1] > 0:
        return f"A_2_{hemi}"
    return MEDIAL_LH if hemi == "LH" else MEDIAL_RH


def test_surface_topology_euler_numbers():
    sphere = surface_topology(trimesh.creation.icosphere(subdivisions=2))
    torus = surface_topology(trimesh.creation.torus(10, 3))
    assert sphere["euler_number"] == 2 and sphere["watertight"]
    assert torus["euler_number"] == 0 and torus["watertight"]
    assert sphere["components"] == torus["components"] == 1


def test_brain_voxel_to_vertex():
    # a spherical brain: white matter r < 8, gray matter 8 <= r < 11 (voxels of
    # AFFINE), cortex surface an icosphere of radius 10
    ijk = np.stack(np.meshgrid(*[np.arange(n) for n in SHAPE], indexing="ij"), -1)
    radius = np.linalg.norm(ijk + ORIGIN, axis=-1)
    brain_mask = radius < 11
    brain = trimesh.creation.icosphere(subdivisions=3, radius=10)
    labels = np.array([_vertex_parcel(v) for v in brain.vertices])
    mapping = brain_voxel_to_vertex(brain_mask, AFFINE, brain, labels).tocsr()

    assert mapping.shape == (brain_mask.size, len(brain.vertices))
    per_voxel = np.asarray(mapping.sum(axis=1)).ravel()
    assert per_voxel.max() == 1
    # only brain voxels are mapped
    assert np.all(brain_mask.ravel()[per_voxel > 0])
    # every parcel vertex has a voxel, medial wall vertices none
    per_vertex = np.asarray(mapping.sum(axis=0)).ravel()
    medial = np.char.startswith(labels.astype(str), "Background")
    assert np.all(per_vertex[~medial] > 0)
    assert np.all(per_vertex[medial] == 0)
    # a voxel goes to a vertex of the parcel of its nearest vertex; voxels on the
    # symmetry planes of the sphere have several nearest vertices
    rows, cols = mapping.nonzero()
    ijk = np.column_stack(np.unravel_index(rows, brain_mask.shape))
    dist = np.linalg.norm((ijk + ORIGIN)[:, None, :] - brain.vertices[None], axis=-1)
    nearest = dist <= dist.min(axis=1, keepdims=True) + 1e-6
    assert all(labels[c] in labels[n] for c, n in zip(cols, nearest))
