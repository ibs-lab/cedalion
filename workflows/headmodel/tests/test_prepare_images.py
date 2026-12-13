"""Tests of the host-side image preparation of the head model workflow."""

import gzip
import importlib.util
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

SCRIPTS = Path(__file__).parents[1] / "workflow" / "scripts"


def load_script(name):
    """Import a workflow script as a module (its Snakemake entry does not run)."""
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prep = load_script("prepare_images")
stage = load_script("stage_image")

# SHA256 of b"abc", test vector of FIPS 180-2
SHA256_ABC = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def image(data, voxel_mm=0.5, origin=(-1.25, -1.25, -1.25)):
    """A NIfTI image with isotropic voxels of ``voxel_mm`` at ``origin``."""
    affine = np.diag([voxel_mm, voxel_mm, voxel_mm, 1.0])
    affine[:3, 3] = origin
    img = nib.Nifti1Image(np.asarray(data, dtype=np.float32), affine)
    img.set_sform(affine, 1)
    return img


def test_stage_image_copies_gunzips_and_checks_sha256(tmp_path):
    """Staging copies or gunzips and checks the configured digest."""
    source = tmp_path / "t1.nii"
    source.write_bytes(b"abc")
    stage.stage_image(source, tmp_path / "out" / "t1.nii", SHA256_ABC)
    assert (tmp_path / "out" / "t1.nii").read_bytes() == b"abc"

    zipped = tmp_path / "t1.nii.gz"
    zipped.write_bytes(gzip.compress(b"abc"))
    stage.stage_image(zipped, tmp_path / "unzipped.nii", None)
    assert (tmp_path / "unzipped.nii").read_bytes() == b"abc"

    with pytest.raises(ValueError, match="SHA256"):
        stage.stage_image(source, tmp_path / "x.nii", SHA256_ABC[::-1])
    assert source.read_bytes() == b"abc"


def test_resample_block_mean_values_and_grid():
    """Block means and the new affine match explicit values."""
    rng = np.random.default_rng(0)
    data = rng.random((4, 6, 8))
    out = prep.resample_block_mean(image(data), 1.0)

    assert out.shape == (2, 3, 4)
    # each new voxel is the mean of its 2 x 2 x 2 source block
    expected = np.empty((2, 3, 4))
    for i in range(2):
        for j in range(3):
            for k in range(4):
                expected[i, j, k] = data[2 * i:2 * i + 2, 2 * j:2 * j + 2,
                                         2 * k:2 * k + 2].mean()
    np.testing.assert_allclose(out.get_fdata(), expected, rtol=1e-6)
    # voxel centers: midpoint of the two source centers -1.25 and -0.75
    np.testing.assert_allclose(out.affine[:3, 3], [-1.0, -1.0, -1.0])
    np.testing.assert_allclose(np.diag(out.affine)[:3], [1.0, 1.0, 1.0])
    assert int(out.header["sform_code"]) == 1


@pytest.mark.parametrize("voxel_mm", [0.5, 0.75, 1.25])
def test_resample_block_mean_rejects_non_integer_multiple(voxel_mm):
    """Target voxel sizes that are no integer multiple >= 2 fail."""
    with pytest.raises(ValueError, match="integer multiple"):
        prep.resample_block_mean(image(np.ones((4, 4, 4))), voxel_mm)


def test_resample_block_mean_rejects_indivisible_grid():
    """A grid not divisible by the block size fails."""
    with pytest.raises(ValueError, match="divisible"):
        prep.resample_block_mean(image(np.ones((5, 4, 4))), 1.0)


def test_erase_regions_zeroes_exactly_the_box():
    """Erasing zeroes the voxels with centers in the box, nothing else."""
    data = np.ones((6, 6, 6))
    img = image(data, voxel_mm=1.0, origin=(-3, -3, -3))
    region = {"x": [1, 2], "y": [-3, 0], "z": [-0.5, 0.5]}
    out, changed = prep.erase_regions(img, [region])

    world = np.stack(np.meshgrid(*[np.arange(6) - 3.0] * 3, indexing="ij"), axis=-1)
    inside = ((world[..., 0] >= 1) & (world[..., 0] <= 2)
              & (world[..., 1] >= -3) & (world[..., 1] <= 0)
              & (world[..., 2] >= -0.5) & (world[..., 2] <= 0.5))
    assert changed == [int(inside.sum())] == [2 * 4 * 1]
    np.testing.assert_array_equal(out.get_fdata() == 0, inside)


def test_erase_regions_rejects_regions_outside_or_without_effect():
    """Boxes outside the volume or without effect fail."""
    img = image(np.ones((6, 6, 6)), voxel_mm=1.0, origin=(-3, -3, -3))
    with pytest.raises(ValueError, match="outside"):
        prep.erase_regions(img, [{"x": [10, 20], "y": [-3, 0], "z": [0, 1]}])
    erased, _ = prep.erase_regions(img, [{"x": [0, 1], "y": [0, 1], "z": [0, 1]}])
    with pytest.raises(ValueError, match="changes no voxel"):
        prep.erase_regions(erased, [{"x": [0, 1], "y": [0, 1], "z": [0, 1]}])
    with pytest.raises(ValueError, match="x, y and z"):
        prep.erase_regions(img, [{"x": [0, 1], "y": [0, 1]}])


def test_prepare_images_same_regions_in_t1_and_t2(tmp_path):
    """T1 and T2 get the same voxels erased."""
    t1 = image(np.ones((4, 4, 4)), voxel_mm=1.0, origin=(0, 0, 0))
    t2 = image(2 * np.ones((4, 4, 4)), voxel_mm=1.0, origin=(0, 0, 0))
    t1.to_filename(tmp_path / "t1.nii")
    t2.to_filename(tmp_path / "t2.nii")
    region = {"x": [0, 1], "y": [0, 3], "z": [0, 3]}
    prep.prepare_images(tmp_path / "t1.nii", tmp_path / "a.nii", tmp_path / "t2.nii",
                        tmp_path / "b.nii", erase=[region])
    a = nib.load(tmp_path / "a.nii").get_fdata()
    b = nib.load(tmp_path / "b.nii").get_fdata()
    np.testing.assert_array_equal(a == 0, b == 0)
    assert (a == 0).sum() == 2 * 4 * 4


def test_prepare_images_without_switches_copies(tmp_path):
    """Without prepare switches the image is copied unchanged."""
    image(np.arange(64).reshape(4, 4, 4)).to_filename(tmp_path / "t1.nii")
    prep.prepare_images(tmp_path / "t1.nii", tmp_path / "out.nii")
    assert (tmp_path / "out.nii").read_bytes() == (tmp_path / "t1.nii").read_bytes()


def test_prepare_images_rejects_t2_on_another_grid(tmp_path):
    """A T2 on another voxel grid than the T1 fails."""
    image(np.ones((4, 4, 4))).to_filename(tmp_path / "t1.nii")
    image(np.ones((4, 4, 4)), origin=(-1.0, -1.25, -1.25)).to_filename(
        tmp_path / "t2.nii")
    with pytest.raises(ValueError, match="voxel grid"):
        prep.prepare_images(tmp_path / "t1.nii", tmp_path / "a.nii",
                            tmp_path / "t2.nii", tmp_path / "b.nii")
    image(np.ones((4, 4, 6))).to_filename(tmp_path / "t2.nii")
    with pytest.raises(ValueError, match="voxel grid"):
        prep.prepare_images(tmp_path / "t1.nii", tmp_path / "a.nii",
                            tmp_path / "t2.nii", tmp_path / "b.nii")
