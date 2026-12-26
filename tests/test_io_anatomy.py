import json
import os
import tempfile

import nibabel as nib
import numpy as np
import pytest

import cedalion.dataclasses as cdc
from cedalion.io.anatomy import read_parcellations, read_segmentation_masks


def test_read_segmentation_masks_rejects_mismatching_affines():
    """Masks with different affine transforms raise a ValueError.

    Regression test: the consistency check compared each affine with itself.
    """
    gm_mask = np.zeros((5, 5, 5), np.uint8)
    gm_mask[1:4, 1:4, 1:4] = 1
    csf_mask = np.zeros((5, 5, 5), np.uint8)
    csf_mask[0, 0, 0] = 1

    affine = np.eye(4)
    shifted_affine = np.eye(4)
    shifted_affine[0, 3] = 10.0

    with tempfile.TemporaryDirectory() as tmp_dir:
        nib.save(nib.Nifti1Image(gm_mask, affine), os.path.join(tmp_dir, "gm.nii"))
        nib.save(nib.Nifti1Image(csf_mask, affine), os.path.join(tmp_dir, "csf.nii"))
        nib.save(
            nib.Nifti1Image(csf_mask, shifted_affine),
            os.path.join(tmp_dir, "csf_shifted.nii"),
        )

        read_segmentation_masks(tmp_dir, {"gm": "gm.nii", "csf": "csf.nii"})

        with pytest.raises(ValueError, match="affine"):
            read_segmentation_masks(tmp_dir, {"gm": "gm.nii", "csf": "csf_shifted.nii"})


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


def test_read_parcellations_reads_both_label_forms(tmp_path):
    """Labels "<name> L" become "<name>_LH"; labels "<name>_LH" stay as they are."""
    fname = tmp_path / "parcels.json"
    fname.write_text(json.dumps([
        {"Vertices": [3, 0], "Color": [0, 0, 0], "Label": "ContA_Cingm_1 L",
         "Region": "LU"},
        {"Vertices": [1], "Color": [0, 0, 0], "Label": "ID_0 R", "Region": "RU"},
        {"Vertices": [2, 4], "Color": [0, 0, 0], "Label": "ContA_Cingm_1_RH",
         "Region": "RH"},
    ]))
    parcels = read_parcellations(fname)
    assert parcels.Vertices.tolist() == [0, 1, 2, 3, 4]
    assert parcels.Label.tolist() == [
        "ContA_Cingm_1_LH", "ID_0_RH", "ContA_Cingm_1_RH", "ContA_Cingm_1_LH",
        "ContA_Cingm_1_RH",
    ]
