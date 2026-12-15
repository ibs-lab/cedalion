import json
import os
import tempfile

import nibabel as nib
import numpy as np
import pytest

import cedalion.dataclasses as cdc
from cedalion.io.anatomy import (
    parcel_colors,
    read_atlas_labelmaps,
    read_mriseg_parcels,
    read_parcellations,
    read_segmentation_masks,
)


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


def test_read_mriseg_parcels(tmp_path):
    fname = tmp_path / "parcels.json"
    fname.write_text(json.dumps([
        {"Vertices": [0, 2], "Label": "a", "Region": "LH"},
        {"Vertices": 1, "Label": "b", "Region": "RH"},
    ]))
    table = read_mriseg_parcels(fname, 3)
    assert table.parcel.tolist() == ["a", "b", "a"]
    assert table.hemisphere.tolist() == ["LH", "RH", "LH"]

    with pytest.raises(ValueError, match="in no parcel"):
        read_mriseg_parcels(fname, 4)
    with pytest.raises(ValueError, match="outside"):
        read_mriseg_parcels(fname, 2)
    fname.write_text(json.dumps([
        {"Vertices": [0, 1], "Label": "a", "Region": "LH"},
        {"Vertices": [1, 2], "Label": "b", "Region": "LH"},
    ]))
    with pytest.raises(ValueError, match="shares vertices"):
        read_mriseg_parcels(fname, 3)


def test_parcel_colors_from_labelmaps(tmp_path):
    medial_lh = "Background+FreeSurfer_Defined_Medial_Wall_LH"
    medial_rh = "Background+FreeSurfer_Defined_Medial_Wall_RH"
    label_colors = {
        "L": {medial_lh: [0.0, 0.0, 0.0], "A_1_LH": [0.2, 0.4, 0.6],
              "A_2_LH": [1.0, 0.5, 0.0]},
        "R": {medial_rh: [0.0, 0.0, 0.0], "A_1_RH": [0.1, 0.9, 0.3],
              "A_2_RH": [0.5, 0.5, 0.5], "A_3_RH": [0.0, 1.0, 1.0]},
    }
    for hemi, colors in label_colors.items():
        entries = [{"name": n, "color": c, "key": i}
                   for i, (n, c) in enumerate(colors.items())]
        (tmp_path / f"labelmap_{hemi}.json").write_text(json.dumps(entries))

    colors = read_atlas_labelmaps([tmp_path / "labelmap_L.json",
                                   tmp_path / "labelmap_R.json"])
    assert len(colors) == 7
    result = parcel_colors(colors)
    assert medial_lh not in result and medial_rh not in result
    assert result["A_1_LH"] == [51, 102, 153]
    assert result["A_2_LH"] == [255, 128, 0]
    assert result["A_2_RH"] == [128, 128, 128]
