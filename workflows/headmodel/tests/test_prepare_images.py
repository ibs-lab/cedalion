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


def rotation(degrees=(20, -35, 50)):
    """Rotation matrix about x, then y, then z."""
    matrix = np.eye(3)
    for axis, angle in enumerate(np.deg2rad(degrees)):
        i, j = (axis + 1) % 3, (axis + 2) % 3
        step = np.eye(3)
        step[[i, j], [i, j]] = np.cos(angle)
        step[i, j], step[j, i] = -np.sin(angle), np.sin(angle)
        matrix = step @ matrix
    return matrix


def oblique_image(data, voxel_mm, axes=None, origin=(-7.0, 11.0, 3.0)):
    """A NIfTI image with the given voxel sizes and direction cosines."""
    affine = np.eye(4)
    affine[:3, :3] = (rotation() if axes is None else axes) * np.asarray(voxel_mm)
    affine[:3, 3] = origin
    img = nib.Nifti1Image(np.asarray(data, dtype=np.float32), affine)
    img.set_sform(affine, 1)
    return img


def center_of_view(img):
    """World position of the center of the field of view."""
    return img.affine[:3, :3] @ ((np.array(img.shape) - 1) / 2) + img.affine[:3, 3]


def block_mean(data, factor):
    """Mean of factor x factor x factor voxel blocks (reference for integer factors)."""
    n = np.array(data.shape) // factor
    return data.reshape(n[0], factor, n[1], factor, n[2], factor).mean(axis=(1, 3, 5))


def test_resample_box_mean_values_and_grid():
    """Box means and the new affine match explicit values for a factor of 2."""
    rng = np.random.default_rng(0)
    data = rng.random((4, 6, 8))
    out = prep.resample_box_mean(image(data), 1.0)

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


@pytest.mark.parametrize("voxel_mm, factor", [(0.5, 2), (1 / 3, 3), (0.2, 5)])
def test_resample_box_mean_equals_block_mean_for_integer_factors(voxel_mm, factor):
    """On an evenly dividing grid the box mean is the mean of whole voxel blocks."""
    data = 1000 * np.random.default_rng(1).random(np.array([4, 3, 5]) * factor)
    img = image(data, voxel_mm=voxel_mm)
    out = prep.resample_box_mean(img, 1.0)
    expected = block_mean(np.asarray(img.dataobj, dtype=np.float64), factor)
    np.testing.assert_allclose(out.get_fdata(), expected, rtol=1.2e-7)
    # the first new center is the center of the first block
    np.testing.assert_allclose(out.affine[:3, 3], -1.25 + (factor - 1) / 2 * voxel_mm)


@pytest.mark.parametrize(
    "voxel_mm", [(0.48, 0.48, 1.0), (0.45, 0.45, 5.5), (0.8, 0.8, 0.8)])
def test_resample_box_mean_keeps_a_constant(voxel_mm):
    """A constant image stays constant, at the edges too, with every voxel size."""
    img = oblique_image(np.full((11, 12, 7), 7.0), voxel_mm)
    out = prep.resample_box_mean(img, 1.0)
    np.testing.assert_allclose(out.get_fdata(), 7.0, rtol=1e-6)


def test_resample_box_mean_of_a_ramp_is_its_value_at_the_box_center():
    """A linear function of the world position keeps its value at every inner center.

    The new grid starts between two source voxels (9, 11 and 13 voxels, factor 2).
    The values are at the right world position only if the new affine is right.
    """
    gradient = np.array([1.5, -2.0, 0.7])
    img = oblique_image(np.zeros((9, 11, 13)), (0.5, 0.5, 0.5))

    def ramp(grid):
        index = np.stack(np.indices(grid.shape), axis=-1)
        return nib.affines.apply_affine(grid.affine, index) @ gradient

    out = prep.resample_box_mean(
        nib.Nifti1Image(ramp(img).astype(np.float32), img.affine), 1.0)
    inner = (slice(1, -1),) * 3
    assert out.shape == (5, 6, 7)
    np.testing.assert_allclose(out.get_fdata()[inner], ramp(out)[inner], atol=1e-5)


def test_resample_box_mean_keeps_the_signal():
    """The sum of signal times voxel volume stays where the boxes are covered.

    15 x 10 x 5 voxels of 0.8 x 1.2 x 1 mm are 12 x 12 x 5 mm.
    """
    data = np.random.default_rng(2).random((15, 10, 5))
    out = prep.resample_box_mean(oblique_image(data, (0.8, 1.2, 1.0)), 1.0)
    assert out.shape == (12, 12, 5)
    np.testing.assert_allclose(out.get_fdata().sum(), data.sum() * 0.8 * 1.2, rtol=1e-6)


def test_resample_box_mean_does_not_depend_on_the_orientation():
    """The same voxels on a rotated grid give the same values and a rotated grid."""
    data = np.random.default_rng(3).random((21, 16, 9))
    voxel_mm = (0.48, 0.48, 1.3)
    straight = prep.resample_box_mean(oblique_image(data, voxel_mm, np.eye(3)), 1.0)
    source = oblique_image(data, voxel_mm)
    rotated = prep.resample_box_mean(source, 1.0)
    # the voxel sizes of the rotated affine carry its float32 rounding
    np.testing.assert_allclose(rotated.get_fdata(), straight.get_fdata(), rtol=1e-5)
    np.testing.assert_allclose(rotated.affine[:3, :3], rotation(), atol=1e-6)
    np.testing.assert_allclose(center_of_view(rotated), center_of_view(source),
                               atol=1e-5)


def test_resample_box_mean_on_an_anisotropic_grid():
    """0.48 x 0.48 x 1 mm to 1 mm: means from the integral of the voxel values.

    Along one axis the integral of a piecewise constant signal is linear between
    the voxel edges, so its difference at the two faces of a box, divided by the
    covered length, is the mean.
    """
    data = np.random.default_rng(4).random((25, 30, 6))
    out = prep.resample_box_mean(oblique_image(data, (0.48, 0.48, 1.0)), 1.0)
    # 12.0, 14.4 and 6 mm
    assert out.shape == (12, 15, 6)

    expected = data
    for axis, (size, num) in enumerate([(0.48, 12), (0.48, 15), (1.0, 6)]):
        edges = size * np.arange(data.shape[axis] + 1)
        faces = (edges[-1] - num) / 2 + np.arange(num + 1)
        faces = np.clip(faces, 0, edges[-1])

        def mean(line):
            integral = np.concatenate([[0], np.cumsum(line * size)])
            return np.diff(np.interp(faces, edges, integral)) / np.diff(faces)

        expected = np.apply_along_axis(mean, axis, expected)
    np.testing.assert_allclose(out.get_fdata(), expected, rtol=1e-6)


def test_resample_box_mean_averages_the_covered_part_at_the_edges():
    """5 voxels of 1 mm to 2 mm: 3 voxels that reach 0.5 mm past both ends."""
    data = np.zeros((5, 2, 2))
    data[:] = np.array([1.0, 10.0, 100.0, 1000.0, 10000.0])[:, None, None]
    out = prep.resample_box_mean(image(data, voxel_mm=1.0, origin=(0, 0, 0)), 2.0)
    assert out.shape == (3, 1, 1)
    np.testing.assert_allclose(
        out.get_fdata()[:, 0, 0],
        [(1 + 5) / 1.5, (5 + 100 + 500) / 2, (500 + 10000) / 1.5], rtol=1e-6)
    np.testing.assert_allclose(out.affine[:3, 3], [0.0, 0.5, 0.5])


def test_resample_box_mean_ignores_float32_rounding_of_the_voxel_size():
    """512 voxels of 0.48046875 mm are 246 mm, also with a rounded affine."""
    voxel_mm = 0.48046875 * (1 + 1e-7)
    out = prep.resample_box_mean(
        oblique_image(np.ones((512, 2, 2)), (voxel_mm, 1.0, 1.0)), 1.0)
    assert out.shape == (246, 2, 2)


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


def test_erase_regions_on_an_oblique_grid():
    """On a rotated grid the erased voxels are those with their center in the box."""
    img = oblique_image(np.ones((12, 14, 10)), (0.8, 0.8, 1.5))
    region = {"x": [-6, -1], "y": [8, 14], "z": [3, 9]}
    out, changed = prep.erase_regions(img, [region])

    inside = np.zeros(img.shape, dtype=bool)
    for index in np.ndindex(img.shape):
        x, y, z = nib.affines.apply_affine(img.affine, index)
        inside[index] = -6 <= x <= -1 and 8 <= y <= 14 and 3 <= z <= 9
    assert 0 < inside.sum() < inside.size
    assert changed == [int(inside.sum())]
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


def test_prepare_images_resamples_t1_and_t2_to_one_grid(tmp_path):
    """T1 and T2 of an oblique scan end on the same new grid, each with its values."""
    data = np.random.default_rng(5).random((21, 16, 9))
    oblique_image(data, (0.48, 0.48, 1.3)).to_filename(tmp_path / "t1.nii")
    oblique_image(3 * data, (0.48, 0.48, 1.3)).to_filename(tmp_path / "t2.nii")
    prep.prepare_images(tmp_path / "t1.nii", tmp_path / "a.nii", tmp_path / "t2.nii",
                        tmp_path / "b.nii", resample_mm=1)
    a, b = nib.load(tmp_path / "a.nii"), nib.load(tmp_path / "b.nii")
    # 10.08, 7.68 and 11.7 mm
    assert a.shape == b.shape == (11, 8, 12)
    np.testing.assert_array_equal(a.affine, b.affine)
    np.testing.assert_allclose(b.get_fdata(), 3 * a.get_fdata(), rtol=1e-6)


@pytest.mark.parametrize("axes", [np.eye(3), rotation()], ids=["straight", "oblique"])
@pytest.mark.parametrize("voxel_mm", [(1, 1, 1), (1.000005, 1, 0.99999994)],
                         ids=["1 mm", "rounded header"])
def test_prepare_images_copies_a_scan_with_the_target_voxel_size(
        tmp_path, axes, voxel_mm):
    """A scan of 1 mm voxels keeps its bytes, data type and grid, T1 and T2."""
    data = np.arange(4 * 5 * 6).reshape(4, 5, 6)
    for name in ("t1", "t2"):
        img = oblique_image(data, voxel_mm, axes)
        img.set_data_dtype(np.int16)
        img.to_filename(tmp_path / f"{name}.nii")
    prep.prepare_images(tmp_path / "t1.nii", tmp_path / "a.nii", tmp_path / "t2.nii",
                        tmp_path / "b.nii", resample_mm=1)
    assert (tmp_path / "a.nii").read_bytes() == (tmp_path / "t1.nii").read_bytes()
    assert (tmp_path / "b.nii").read_bytes() == (tmp_path / "t2.nii").read_bytes()


@pytest.mark.parametrize("voxel_mm, shape", [
    ((0.5, 0.5, 0.5), (10, 10, 10)),
    ((1, 1, 1.25), (20, 20, 25)),
    ((0.9375, 1, 1), (19, 20, 20)),
])
def test_prepare_images_resamples_if_one_voxel_edge_differs(tmp_path, voxel_mm, shape):
    """One edge other than 1 mm is enough: 20 voxels of 0.9375 mm are 18.75 mm."""
    oblique_image(np.ones((20, 20, 20)), voxel_mm).to_filename(tmp_path / "t1.nii")
    prep.prepare_images(tmp_path / "t1.nii", tmp_path / "a.nii", resample_mm=1)
    out = nib.load(tmp_path / "a.nii")
    assert out.shape == shape
    np.testing.assert_allclose(nib.affines.voxel_sizes(out.affine), 1, rtol=1e-6)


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
