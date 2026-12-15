"""Convert the cortex surface for SPM's mesh inflation and back.

``mask_brain.obj`` of the pipeline holds both hemispheres in 1-based voxel
indices, left hemisphere first. ``spm_mesh_inflate`` works on one closed surface,
so the surface is split into one GIfTI per hemisphere in world mm, inflated in the
image, and the two inflated hemispheres are joined again in the vertex order of
``mask_brain.obj``.

Runs on the host and needs only numpy and nibabel.
"""

import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np


def read_obj(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and 0-based faces of a triangle OBJ file."""
    vertices, faces = [], []
    with open(path) as fin:
        for line in fin:
            if line.startswith("v "):
                vertices.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                faces.append([int(x.split("/")[0]) - 1 for x in line.split()[1:4]])
    return np.array(vertices), np.array(faces, dtype=np.int64)


def write_obj(path: str | Path, vertices: np.ndarray, faces: np.ndarray):
    """Write a triangle OBJ file (faces given 0-based)."""
    with open(path, "w") as fout:
        for v in vertices:
            fout.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for f in faces + 1:
            fout.write(f"f {f[0]} {f[1]} {f[2]}\n")


def left_hemisphere_count(parcels_json: str | Path, nvertices: int) -> int:
    """Number of left-hemisphere vertices, which come first in mask_brain.obj.

    Raises:
        ValueError: If the ``LH`` vertices of ``parcels.json`` are not the vertices
            ``0 .. n-1`` or the parcels don't cover all vertices.
    """
    with open(parcels_json) as fin:
        parcels = json.load(fin)
    hemisphere = np.full(nvertices, "", dtype=object)
    for parcel in parcels:
        hemisphere[np.atleast_1d(parcel["Vertices"]).astype(int)] = parcel["Region"]
    if np.any(hemisphere == ""):
        raise ValueError(f"{parcels_json}: not every vertex is in a parcel.")
    n_left = int(np.sum(hemisphere == "LH"))
    first_block = hemisphere[:n_left] == "LH"
    if not (np.all(first_block) and np.all(hemisphere[n_left:] == "RH")):
        raise ValueError(f"{parcels_json}: LH vertices are not the first block.")
    return n_left


def _write_gifti(path, vertices, faces):
    image = nib.gifti.GiftiImage()
    image.add_gifti_data_array(nib.gifti.GiftiDataArray(
        vertices.astype(np.float32), intent="NIFTI_INTENT_POINTSET"))
    image.add_gifti_data_array(nib.gifti.GiftiDataArray(
        faces.astype(np.int32), intent="NIFTI_INTENT_TRIANGLE"))
    nib.save(image, path)


def _read_gifti(path):
    image = nib.load(path)
    vertices = image.agg_data("NIFTI_INTENT_POINTSET")
    faces = image.agg_data("NIFTI_INTENT_TRIANGLE")
    return np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def split_hemispheres(brain_obj, parcels_json, reference, lh_gifti, rh_gifti,
                      split_json):
    """Write each hemisphere of the brain surface as a GIfTI in world mm.

    Args:
        brain_obj: ``mask_brain.obj`` (1-based voxel indices of ``reference``).
        parcels_json: ``parcels.json`` of the same run (hemisphere of each vertex).
        reference: NIfTI on the grid of the surface (e.g. ``mask_gray.nii``).
        lh_gifti: Output, left hemisphere.
        rh_gifti: Output, right hemisphere.
        split_json: Output, vertex and face counts of the split.

    Raises:
        ValueError: If a face joins vertices of both hemispheres.
    """
    vertices, faces = read_obj(brain_obj)
    n_left = left_hemisphere_count(parcels_json, len(vertices))
    left_faces = np.all(faces < n_left, axis=1)
    if not np.all(left_faces | np.all(faces >= n_left, axis=1)):
        raise ValueError(f"{brain_obj}: a face joins both hemispheres.")
    if np.any(np.diff(left_faces.astype(int)) > 0):
        raise ValueError(f"{brain_obj}: LH faces are not the first block.")

    affine = nib.load(reference).affine
    world = nib.affines.apply_affine(affine, vertices - 1.0)
    _write_gifti(lh_gifti, world[:n_left], faces[left_faces])
    _write_gifti(rh_gifti, world[n_left:], faces[~left_faces] - n_left)
    Path(split_json).write_text(json.dumps({
        "n_vertices_lh": n_left,
        "n_vertices_rh": len(vertices) - n_left,
        "n_faces_lh": int(left_faces.sum()),
        "n_faces_rh": int((~left_faces).sum()),
    }, indent=1))


def join_hemispheres(lh_gifti, rh_gifti, split_json, inflated_obj, layout=True):
    """Join two inflated hemispheres into one OBJ in the order of mask_brain.obj.

    With ``layout`` the hemispheres are placed as in cedalion's shipped
    ``cortex_pial_inflated.obj``: each is centered in y and z, and shifted in x so
    that its medial extreme lies at x = 0, so the two don't overlap.

    Args:
        lh_gifti: Inflated left hemisphere.
        rh_gifti: Inflated right hemisphere.
        split_json: Counts written by :func:`split_hemispheres`.
        inflated_obj: Output OBJ (coordinates in mm, CRS ``inflated``).
        layout: Place the hemispheres side by side; False keeps the coordinates.

    Raises:
        ValueError: If a hemisphere lost or gained vertices or faces.
    """
    counts = json.loads(Path(split_json).read_text())
    parts = []
    for hemi, path in (("lh", lh_gifti), ("rh", rh_gifti)):
        vertices, faces = _read_gifti(path)
        if (len(vertices), len(faces)) != (counts[f"n_vertices_{hemi}"],
                                           counts[f"n_faces_{hemi}"]):
            raise ValueError(f"{path}: vertex or face count differs from the split.")
        if layout:
            center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
            vertices = vertices - [0.0, center[1], center[2]]
            medial = vertices[:, 0].max() if hemi == "lh" else vertices[:, 0].min()
            vertices[:, 0] -= medial
        parts.append((vertices, faces))
    (lv, lf), (rv, rf) = parts
    write_obj(inflated_obj, np.vstack([lv, rv]), np.vstack([lf, rf + len(lv)]))


def _run_from_snakemake(smk):
    sys.stdout = sys.stderr = open(smk.log[0], "w")
    # by the outputs, not smk.rule: an importing workflow may rename the rules
    if "split" in smk.output.keys():
        split_hemispheres(smk.input.brain_obj, smk.input.parcels, smk.input.reference,
                          smk.output.lh, smk.output.rh, smk.output.split)
    else:
        join_hemispheres(smk.input.lh, smk.input.rh, smk.input.split,
                         smk.output.inflated)


if "snakemake" in globals():
    _run_from_snakemake(snakemake)  # noqa: F821
