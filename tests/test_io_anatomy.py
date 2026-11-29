import os
import tempfile

import nibabel as nib
import numpy as np
import pytest

import cedalion.dataclasses as cdc
from cedalion.io.anatomy import read_segmentation_masks


def test_read_segmentation_masks_rejects_mismatching_affines():
    """Masks with different affine transforms raise a ValueError.

    Regression test: the consistency check compared each affine with itself.
    """
    # disjoint masks, so that only the affine check can raise
    mask_a = np.zeros((5, 5, 5), np.uint8)
    mask_a[1:4, 1:4, 1:4] = 1
    mask_b = np.zeros((5, 5, 5), np.uint8)
    mask_b[0, 0, 0] = 1

    affine_ref = np.eye(4)
    affine_shifted = np.eye(4)
    affine_shifted[0, 3] = 10.0

    with tempfile.TemporaryDirectory() as tmp_dir:
        def save(name, mask, affine):
            nib.save(nib.Nifti1Image(mask, affine), os.path.join(tmp_dir, name))

        save("a.nii", mask_a, affine_ref)
        save("b_same.nii", mask_b, affine_ref)
        save("b_shifted.nii", mask_b, affine_shifted)

        read_segmentation_masks(tmp_dir, {"gm": "a.nii", "csf": "b_same.nii"})

        with pytest.raises(ValueError, match="affine"):
            read_segmentation_masks(tmp_dir, {"gm": "a.nii", "csf": "b_shifted.nii"})


def test_points_apply_transform_keeps_unit_attribute():
    """Dequantified points with a units attribute keep it through apply_transform.

    Regression test: an operator-precedence bug in the walrus expression stored
    True/False as the units attribute.
    """
    points = cdc.build_labeled_points(
        np.array([[1.0, 2.0, 3.0]]),
        labels=["A"],
        types=[cdc.PointType.LANDMARK],
        crs="pos",
        units="mm",
    ).pint.dequantify()
    assert points.attrs["units"] == "millimeter"

    transformed = points.points.apply_transform(np.eye(4))
    assert transformed.attrs["units"] == "millimeter"

    without_units = points.copy()
    del without_units.attrs["units"]
    transformed = without_units.points.apply_transform(np.eye(4))
    assert "units" not in transformed.attrs
