"""Stage an input image of one sample into the work folder.

Runs on the host (Snakemake rules ``stage_t1`` and ``stage_t2``) with the Python
standard library only, so that the segmentation target of the workflow runs
without cedalion.
"""

import gzip
import hashlib
import shutil
import sys
from pathlib import Path


def sha256(path: str | Path) -> str:
    """SHA256 hex digest of a file's bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as fin:
        for block in iter(lambda: fin.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def stage_image(source: str | Path, target: str | Path, expected_sha256: str | None):
    """Copy (and gunzip) an input image into the work folder.

    The source is only read. If ``expected_sha256`` is given, the source must have
    this digest, so that a changed or wrong input file stops the workflow.

    Args:
        source: Path to a ``.nii`` or ``.nii.gz`` file.
        target: Path of the uncompressed copy (``.nii``).
        expected_sha256: SHA256 hex digest of ``source`` or None.

    Raises:
        ValueError: If the digest of ``source`` differs from ``expected_sha256``.
    """
    source, target = Path(source), Path(target)
    if expected_sha256:
        found = sha256(source)
        if found != expected_sha256.lower():
            raise ValueError(
                f"{source}: SHA256 {found} differs from the configured "
                f"{expected_sha256}."
            )
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix == ".gz":
        with gzip.open(source, "rb") as fin, open(target, "wb") as fout:
            shutil.copyfileobj(fin, fout)
    else:
        shutil.copyfile(source, target)


if "snakemake" in globals():
    sys.stdout = sys.stderr = open(snakemake.log[0], "w")  # noqa: F821
    stage_image(snakemake.input[0], snakemake.output[0],  # noqa: F821
                snakemake.params.sha256)  # noqa: F821
