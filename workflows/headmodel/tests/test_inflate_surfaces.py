"""Tests of the surface conversion around spm_mesh_inflate."""

import importlib.util
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import trimesh

SCRIPT = Path(__file__).parents[1] / "workflow" / "scripts" / "inflate_surfaces.py"
spec = importlib.util.spec_from_file_location("inflate_surfaces", SCRIPT)
inflate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inflate)

AFFINE = np.array([[1.0, 0, 0, -90], [0, 1, 0, -126], [0, 0, 1, -72], [0, 0, 0, 1]])


@pytest.fixture
def two_hemispheres(tmp_path):
    """mask_brain.obj with two spheres (LH first, 1-based voxel indices)."""
    left = trimesh.creation.icosphere(subdivisions=2, radius=20)
    right = trimesh.creation.icosphere(subdivisions=1, radius=20)
    world_left = left.vertices + [-30, 0, 10]
    world_right = right.vertices + [30, 0, 10]
    world = np.vstack([world_left, world_right])
    faces = np.vstack([left.faces, right.faces + len(world_left)])
    voxels = nib.affines.apply_affine(np.linalg.inv(AFFINE), world) + 1.0
    inflate.write_obj(tmp_path / "mask_brain.obj", voxels, faces)

    n_left = len(world_left)
    parcels = [
        {"Vertices": list(range(0, n_left)), "Label": "a_LH", "Region": "LH"},
        {"Vertices": list(range(n_left, len(world) - 1)), "Label": "b_RH",
         "Region": "RH"},
        {"Vertices": len(world) - 1, "Label": "c_RH", "Region": "RH"},
    ]
    (tmp_path / "parcels.json").write_text(json.dumps(parcels))
    nib.Nifti1Image(np.zeros((4, 4, 4), np.uint8), AFFINE).to_filename(
        tmp_path / "ref.nii")
    return tmp_path, world, faces, n_left


def split(folder):
    """Split the fixture surface into hemisphere GIfTIs in ``folder``."""
    inflate.split_hemispheres(folder / "mask_brain.obj", folder / "parcels.json",
                              folder / "ref.nii", folder / "lh.gii", folder / "rh.gii",
                              folder / "split.json")


def test_round_trip_keeps_vertices_and_faces(two_hemispheres):
    """Split then join without layout returns the input surface."""
    folder, world, faces, n_left = two_hemispheres
    split(folder)
    assert json.loads((folder / "split.json").read_text())["n_vertices_lh"] == n_left
    inflate.join_hemispheres(folder / "lh.gii", folder / "rh.gii",
                             folder / "split.json", folder / "out.obj", layout=False)
    vertices, out_faces = inflate.read_obj(folder / "out.obj")
    np.testing.assert_allclose(vertices, world, atol=1e-5)
    np.testing.assert_array_equal(out_faces, faces)


def test_layout_places_hemispheres_side_by_side(two_hemispheres):
    """Layout only translates each hemisphere and meets at x = 0."""
    folder, world, faces, n_left = two_hemispheres
    split(folder)
    inflate.join_hemispheres(folder / "lh.gii", folder / "rh.gii",
                             folder / "split.json", folder / "out.obj")
    vertices, out_faces = inflate.read_obj(folder / "out.obj")
    np.testing.assert_array_equal(out_faces, faces)
    left, right = vertices[:n_left], vertices[n_left:]
    assert left[:, 0].max() == pytest.approx(0, abs=1e-5)
    assert right[:, 0].min() == pytest.approx(0, abs=1e-5)
    for hemi in (left, right):
        np.testing.assert_allclose((hemi.min(0) + hemi.max(0))[1:] / 2, 0, atol=1e-5)
    # translation only: shapes unchanged
    np.testing.assert_allclose(left - left.mean(0), world[:n_left]
                               - world[:n_left].mean(0), atol=1e-4)


def test_split_rejects_face_across_hemispheres(two_hemispheres):
    """A face joining both hemispheres is an error."""
    folder, world, faces, n_left = two_hemispheres
    bad = faces.copy()
    bad[0] = [0, 1, n_left]
    voxels, _ = inflate.read_obj(folder / "mask_brain.obj")
    inflate.write_obj(folder / "mask_brain.obj", voxels, bad)
    with pytest.raises(ValueError, match="both hemispheres"):
        split(folder)


def test_split_rejects_right_hemisphere_first(two_hemispheres):
    """parcels.json with the right hemisphere first is an error."""
    folder, world, faces, n_left = two_hemispheres
    parcels = json.loads((folder / "parcels.json").read_text())
    parcels[0]["Region"], parcels[1]["Region"] = "RH", "LH"
    parcels[2]["Region"] = "LH"
    (folder / "parcels.json").write_text(json.dumps(parcels))
    with pytest.raises(ValueError, match="first block"):
        split(folder)


class Files(dict):
    """Named files as Snakemake passes them: smk.input.lh and smk.input.keys()."""

    __getattr__ = dict.__getitem__


def test_snakemake_jobs_work_with_renamed_rules(two_hemispheres, monkeypatch):
    """Split and join run by their files, also when a module renames the rules."""
    folder, world, faces, n_left = two_hemispheres
    monkeypatch.setattr("sys.stdout", None)
    monkeypatch.setattr("sys.stderr", None)
    gii = {"lh": folder / "lh.gii", "rh": folder / "rh.gii",
           "split": folder / "split.json"}

    class Job:
        def __init__(self, rule, input, output):
            self.rule, self.input, self.output = rule, Files(input), Files(output)
            self.log = [folder / f"{rule}.log"]

    inflate._run_from_snakemake(Job(
        "headmodel_inflate_split",
        {"brain_obj": folder / "mask_brain.obj", "parcels": folder / "parcels.json",
         "reference": folder / "ref.nii"}, gii))
    inflate._run_from_snakemake(Job(
        "headmodel_inflate_join", gii, {"inflated": folder / "out.obj"}))
    vertices, out_faces = inflate.read_obj(folder / "out.obj")
    np.testing.assert_array_equal(out_faces, faces)


def test_join_rejects_changed_vertex_count(two_hemispheres):
    """An inflated hemisphere with another vertex count is an error."""
    folder, world, faces, n_left = two_hemispheres
    split(folder)
    counts = json.loads((folder / "split.json").read_text())
    counts["n_vertices_lh"] += 1
    (folder / "split.json").write_text(json.dumps(counts))
    with pytest.raises(ValueError, match="count differs"):
        inflate.join_hemispheres(folder / "lh.gii", folder / "rh.gii",
                                 folder / "split.json", folder / "out.obj")
