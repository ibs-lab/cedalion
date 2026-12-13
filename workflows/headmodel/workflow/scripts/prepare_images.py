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


def _float_image(data: np.ndarray, affine: np.ndarray, reference: nib.Nifti1Image):
    """A float32 NIfTI with the sform and qform codes of ``reference``."""
    header = reference.header.copy()
    header.set_data_dtype(np.float32)
    image = nib.Nifti1Image(data.astype(np.float32), affine, header)
    image.set_sform(affine, int(reference.header["sform_code"]))
    image.set_qform(affine, int(reference.header["qform_code"]))
    return image


def resample_block_mean(image: nib.Nifti1Image, voxel_mm: float) -> nib.Nifti1Image:
    """Resample an image to a coarser grid by the mean of voxel blocks.

    Each new voxel is the mean of the ``f x f x f`` source voxels it covers, with
    ``f = voxel_mm / source voxel size``. The new voxel center is the center of its
    block, so world coordinates are kept.

    Args:
        image: Axis-aligned image with isotropic voxels.
        voxel_mm: New voxel size in mm, an integer multiple of the source voxel
            size.

    Returns:
        The resampled float32 image.

    Raises:
        ValueError: If the image is not axis-aligned and isotropic, if
            ``voxel_mm`` is no integer multiple of the voxel size, or if a grid
            dimension is not divisible by the block size.
    """
    affine = image.affine
    linear = affine[:3, :3]
    if not np.allclose(linear, np.diag(np.diag(linear))):
        raise ValueError("resample_mm needs an axis-aligned image.")
    voxel = np.abs(np.diag(linear))
    if not np.allclose(voxel, voxel[0]):
        raise ValueError(f"resample_mm needs isotropic voxels, found {voxel}.")
    ratio = voxel_mm / voxel[0]
    factor = int(round(ratio))
    if factor < 2 or not np.isclose(ratio, factor):
        raise ValueError(
            f"resample_mm {voxel_mm} is no integer multiple (>= 2) of the voxel "
            f"size {voxel[0]} mm."
        )
    shape = np.array(image.shape[:3])
    if np.any(shape % factor):
        raise ValueError(f"grid {tuple(shape)} is not divisible by {factor}.")

    data = np.asarray(image.dataobj, dtype=np.float64)
    blocks = data.reshape(shape[0] // factor, factor, shape[1] // factor, factor,
                          shape[2] // factor, factor)
    resampled = blocks.mean(axis=(1, 3, 5))

    # new voxel (0, 0, 0) is centered on the source voxels 0 .. factor-1
    scale = np.diag([factor, factor, factor, 1.0])
    scale[:3, 3] = (factor - 1) / 2
    return _float_image(resampled, affine @ scale, image)


def voxel_centers_in_region(image: nib.Nifti1Image, region: dict) -> tuple:
    """Index arrays of the voxels whose centers lie in a box in world mm.

    Args:
        image: Axis-aligned image.
        region: ``{"x": [min, max], "y": [min, max], "z": [min, max]}`` in world
            mm, bounds included.

    Returns:
        A tuple of three index arrays, usable with ``numpy.ix_``.
    """
    affine = image.affine
    linear = affine[:3, :3]
    if not np.allclose(linear, np.diag(np.diag(linear))):
        raise ValueError("erase regions need an axis-aligned image.")
    if set(region) != set(AXES):
        raise ValueError(f"erase region {region} needs the keys x, y and z.")
    indices = []
    for axis, name in enumerate(AXES):
        low, high = sorted(region[name])
        world = affine[axis, axis] * np.arange(image.shape[axis]) + affine[axis, 3]
        indices.append(np.flatnonzero((world >= low) & (world <= high)))
    return tuple(indices)


def erase_regions(image: nib.Nifti1Image, regions: list[dict]):
    """Set the voxels of boxes in world mm to zero.

    Args:
        image: Axis-aligned image.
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
        indices = voxel_centers_in_region(image, region)
        if any(len(i) == 0 for i in indices):
            raise ValueError(f"erase region {region} lies outside the volume.")
        block = np.ix_(*indices)
        count = int(np.count_nonzero(data[block]))
        if count == 0:
            raise ValueError(f"erase region {region} changes no voxel.")
        data[block] = 0
        changed.append(count)
    return _float_image(data, image.affine, image), changed


def prepare_images(t1, t1_out, t2=None, t2_out=None, resample_mm=None, erase=None):
    """Apply the host-side preparation switches to T1 and the optional T2.

    Without a switch the images are copied unchanged.

    Args:
        t1: Staged T1.
        t1_out: Prepared T1.
        t2: Staged T2 or None.
        t2_out: Prepared T2 (required with ``t2``).
        resample_mm: New voxel size in mm (block mean, see
            :func:`resample_block_mean`) or None.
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

    for target, image in images.items():
        if resample_mm:
            image = resample_block_mean(image, resample_mm)
        if erase:
            image, changed = erase_regions(image, erase)
            print(f"{target}: voxels changed per erase region: {changed}")
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        if resample_mm or erase:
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
