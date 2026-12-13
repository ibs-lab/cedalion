import nibabel as nib
import numpy as np
import pytest

from cedalion.dot.utils import sample_deformation, vertex_mni152


def _deformation_field(path, affine, shape, function):
    ijk = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1)
    world = nib.affines.apply_affine(affine, ijk)
    values = function(world)[:, :, :, None, :].astype(np.float32)
    nib.Nifti1Image(values, affine).to_filename(path)


def test_vertex_mni152():
    points = np.array([[0.0, 0.0, 0.0], [10.0, -20.0, 30.0]])
    np.testing.assert_array_equal(vertex_mni152(points, "mni152"), points)
    # FreeSurfer's MNI305 -> MNI152 matrix: the origin maps to its translation
    mni = vertex_mni152(points, "mni305")
    np.testing.assert_allclose(mni[0], [-0.0429, 1.5496, 1.1840])
    np.testing.assert_allclose(
        mni[1], [0.9975 * 10 + 0.0073 * 20 + 0.0176 * 30 - 0.0429,
                 0.0146 * 10 - 1.0009 * 20 - 0.0024 * 30 + 1.5496,
                 -0.0130 * 10 + 0.0093 * 20 + 0.9971 * 30 + 1.1840])
    with pytest.raises(ValueError, match="iy_"):
        vertex_mni152(points, "deformation")
    with pytest.raises(ValueError, match="mni_from"):
        vertex_mni152(points, "talairach")


def test_sample_deformation_linear_field(tmp_path):
    affine = np.diag([-1.5, 1.5, 1.5, 1.0])
    affine[:3, 3] = [20, -20, -20]
    _deformation_field(tmp_path / "y.nii", affine, (30, 30, 30),
                       lambda w: 2 * w + [1, 2, 3])
    points = np.array([[0.3, 0.1, -0.7], [-10.2, 5.5, 12.25]])
    # trilinear interpolation is exact for a linear field
    np.testing.assert_allclose(sample_deformation(tmp_path / "y.nii", points),
                               2 * points + [1, 2, 3], atol=1e-4)
    with pytest.raises(ValueError, match="outside the grid"):
        sample_deformation(tmp_path / "y.nii", np.array([[100.0, 0, 0]]))
    nib.Nifti1Image(np.zeros((3, 3, 3), np.float32), affine).to_filename(
        tmp_path / "t1.nii")
    with pytest.raises(ValueError, match="no SPM deformation"):
        sample_deformation(tmp_path / "t1.nii", points)
