"""Prepare the MRI images of one sample before the segmentation.

Runs on the host (Snakemake rules ``prepare`` and ``prepare_with_t2``) and needs
only numpy and nibabel, so that the segmentation target of the workflow runs
without cedalion.
"""

import shutil
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

AXES = ("x", "y", "z")

# Relative deviation of a voxel edge from resample_mm that counts as rounding of the
# header: 0.001 is a quarter voxel over 256 voxels.
VOXEL_SIZE_TOLERANCE = 1e-3


def _float_image(data: np.ndarray, affine: np.ndarray, reference: nib.Nifti1Image):
    """A float32 NIfTI with the sform and qform codes of ``reference``."""
    header = reference.header.copy()
    header.set_data_dtype(np.float32)
    image = nib.Nifti1Image(data.astype(np.float32), affine, header)
    image.set_sform(affine, int(reference.header["sform_code"]))
    image.set_qform(affine, int(reference.header["qform_code"]))
    return image


def overlap_weights(num_source: int, num_target: int, ratio: float) -> np.ndarray:
    """Weights of the source voxels in the box means along one axis.

    Both grids share their center. A row holds the overlap of one new voxel with
    each source voxel, divided by the row's sum, so a new voxel that reaches past
    the source grid averages over the covered part only.

    Args:
        num_source: Number of source voxels.
        num_target: Number of new voxels.
        ratio: New voxel size divided by the source voxel size.

    Returns:
        Array of shape (num_target, num_source) whose rows sum to 1.
    """
    # in units of source voxels; source voxel i covers [i, i + 1]
    start = (num_source - num_target * ratio) / 2
    low = start + ratio * np.arange(num_target)[:, None]
    source = np.arange(num_source)
    overlap = np.minimum(low + ratio, source + 1) - np.maximum(low, source)
    overlap = np.clip(overlap, 0, None)
    return overlap / overlap.sum(axis=1, keepdims=True)


def resample_box_mean(image: nib.Nifti1Image, voxel_mm: float) -> nib.Nifti1Image:
    """Resample an image to isotropic voxels by the mean over each new voxel's box.

    Each new voxel is the mean of the source voxels its box overlaps, weighted by
    the overlap. The new grid keeps the axes of the source, so the weights are a
    product of one factor per axis. It is centered on the field of view of the
    source and has ``ceil(extent / voxel_mm)`` voxels per axis. A box that reaches
    past the field of view averages over the covered part. Where the source voxels
    are larger than ``voxel_mm``, the result is piecewise constant along that axis:
    it adds no detail.

    Args:
        image: Image with any orientation and voxel size.
        voxel_mm: New voxel size in mm.

    Returns:
        The resampled float32 image.
    """
    affine = image.affine
    shape = np.array(image.shape[:3])
    ratio = voxel_mm / np.linalg.norm(affine[:3, :3], axis=0)
    # header affines are rounded to float32: 246.00001 voxels are 246
    new_shape = np.maximum(np.ceil(shape / ratio - 1e-3).astype(int), 1)

    data = np.asarray(image.dataobj, dtype=np.float64).reshape(shape)
    for axis in range(3):
        weights = overlap_weights(shape[axis], new_shape[axis], ratio[axis])
        data = np.moveaxis(np.tensordot(weights, data, axes=(1, axis)), 0, axis)

    # source voxel coordinates of the new voxel centers: ratio * index + offset
    scale = np.diag([*ratio, 1.0])
    scale[:3, 3] = (shape - 1) / 2 - ratio * (new_shape - 1) / 2
    return _float_image(data, affine @ scale, image)


def has_voxel_size(image: nib.Nifti1Image, voxel_mm: float) -> bool:
    """Whether every voxel edge of an image is ``voxel_mm`` long.

    Edges within ``VOXEL_SIZE_TOLERANCE`` of ``voxel_mm`` count as equal. The
    orientation of the image does not matter.

    Args:
        image: Image with any orientation and voxel size.
        voxel_mm: Voxel size in mm.
    """
    edges = np.linalg.norm(image.affine[:3, :3], axis=0)
    return np.allclose(edges, voxel_mm, rtol=VOXEL_SIZE_TOLERANCE, atol=0)


def voxel_centers_in_region(image: nib.Nifti1Image, region: dict) -> np.ndarray:
    """Mask of the voxels whose centers lie in a box in world mm.

    Args:
        image: Image with any orientation.
        region: ``{"x": [min, max], "y": [min, max], "z": [min, max]}`` in world
            mm, bounds included.

    Returns:
        Boolean array on the voxel grid of the image.
    """
    if set(region) != set(AXES):
        raise ValueError(f"erase region {region} needs the keys x, y and z.")
    i, j, k = np.ogrid[tuple(slice(n) for n in image.shape[:3])]
    inside = np.ones(image.shape[:3], dtype=bool)
    for row, name in zip(image.affine, AXES):
        low, high = sorted(region[name])
        world = row[0] * i + row[1] * j + row[2] * k + row[3]
        inside &= (world >= low) & (world <= high)
    return inside


def erase_regions(image: nib.Nifti1Image, regions: list[dict]):
    """Set the voxels of boxes in world mm to zero.

    Args:
        image: Image with any orientation.
        regions: Boxes as in :func:`voxel_centers_in_region`.

    Returns:
        The image with the regions set to zero, and the number of voxels each
        region changed.

    Raises:
        ValueError: If a region contains no voxel center of the image or changes
            no voxel.
    """
    data = np.asarray(image.dataobj, dtype=np.float32).copy()
    changed = []
    for region in regions:
        inside = voxel_centers_in_region(image, region)
        if not inside.any():
            raise ValueError(f"erase region {region} lies outside the volume.")
        count = int(np.count_nonzero(data[inside]))
        if count == 0:
            raise ValueError(f"erase region {region} changes no voxel.")
        data[inside] = 0
        changed.append(count)
    return _float_image(data, image.affine, image), changed


def prepare_images(t1, t1_out, t2=None, t2_out=None, resample_mm=None, erase=None):
    """Apply the host-side preparation switches to T1 and the optional T2.

    Without a switch the images are copied unchanged, also when the voxels of the
    T1 already have the size ``resample_mm``.

    Args:
        t1: Staged T1.
        t1_out: Prepared T1.
        t2: Staged T2 or None.
        t2_out: Prepared T2 (required with ``t2``).
        resample_mm: New voxel size in mm (box mean, see
            :func:`resample_box_mean`) or None.
        erase: List of boxes in world mm set to zero in every contrast (see
            :func:`erase_regions`) or None.

    Raises:
        ValueError: If the T2 is not on the voxel grid of the T1.
    """
    images = {t1_out: nib.load(t1)}
    if t2:
        t2_image = nib.load(t2)
        t1_image = images[t1_out]
        if t2_image.shape[:3] != t1_image.shape[:3] or not np.allclose(
            t2_image.affine, t1_image.affine, atol=1e-4
        ):
            raise ValueError(
                f"{t2} is not on the voxel grid of {t1}: shape {t2_image.shape} "
                f"vs {t1_image.shape}, affines\n{t2_image.affine}\n{t1_image.affine}"
            )
        images[t2_out] = t2_image

    # decided on the T1 for both, so that they stay on one grid
    resample = bool(resample_mm) and not has_voxel_size(images[t1_out], resample_mm)
    for target, image in images.items():
        if resample:
            image = resample_box_mean(image, resample_mm)
        if erase:
            image, changed = erase_regions(image, erase)
            print(f"{target}: voxels changed per erase region: {changed}")
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        if resample or erase:
            image.to_filename(target)
        else:
            shutil.copyfile(image.get_filename(), target)


if "snakemake" in globals():
    sys.stdout = sys.stderr = open(snakemake.log[0], "w")  # noqa: F821
    prepare_images(
        snakemake.input.t1,  # noqa: F821
        snakemake.output.t1,  # noqa: F821
        snakemake.input.get("t2"),  # noqa: F821
        snakemake.output.get("t2"),  # noqa: F821
        resample_mm=snakemake.params.resample_mm,  # noqa: F821
        erase=snakemake.params.erase,  # noqa: F821
    )
