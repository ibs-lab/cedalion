"""Dry runs of the head model workflow through Snakemake."""

import shutil
import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

WORKFLOW_ROOT = Path(__file__).parents[1]
SNAKEFILE = WORKFLOW_ROOT / "workflow" / "Snakefile"

pytestmark = pytest.mark.skipif(
    shutil.which("snakemake") is None, reason="snakemake is not installed"
)


def dry_run(tmp_path, prepare):
    """Dry run of target all for one sample with the given prepare switches."""
    t1 = tmp_path / "t1.nii"
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.float32), np.eye(4)), t1)
    samples = tmp_path / "samples.yaml"
    switches = "".join(f"      {key}: true\n" for key in prepare)
    samples.write_text(
        f"samples:\n  subj:\n    t1: {t1}\n    prepare:\n{switches}"
        "    mni_from: mni152\n"
    )
    return subprocess.run(
        ["snakemake", "-s", str(SNAKEFILE), "-n", "--config",
         f"samples={samples}", f"results_dir={tmp_path / 'results'}",
         f"atra_home={tmp_path / 'atra'}"],
        cwd=tmp_path, capture_output=True, text=True,
    )


@pytest.mark.parametrize(
    "prepare, base",
    [
        (["background_removal"], "subj_head"),
        (["atra"], "subj_RAS"),
        (["background_removal", "atra"], "subj_head_RAS"),
    ],
)
def test_renamed_image_resolves_to_one_segmentation_job(tmp_path, prepare, base):
    """The SPM outputs c1<base>.nii etc. match only the image of the sample.

    remove_background and atra rename the image to <name>_head and <name>_RAS.
    A base wildcard that accepts any name also matches c1<sample>_head.nii as the
    output of remove_background with base c1<sample>, and the DAG is ambiguous.
    """
    result = dry_run(tmp_path, prepare)
    output = result.stdout + result.stderr
    assert "AmbiguousRuleException" not in output
    assert result.returncode == 0, output
    assert f"base={base}" in output
    assert "base=c1" not in output


def test_test_config_dry_run_resolves(tmp_path):
    """The tiny config of .test resolves to the full DAG of one sample."""
    test = WORKFLOW_ROOT / ".test"
    result = subprocess.run(
        ["snakemake", "-s", str(SNAKEFILE), "-n", "--directory", str(tmp_path),
         "--configfile", str(test / "config" / "config.yaml"), "--config",
         f"input_dir={test / 'data'}", f"results_dir={tmp_path / 'results'}"],
        cwd=tmp_path, capture_output=True, text=True,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert str(Path("workflow", "profiles", "default")) in output
    for rule in ("stage_t1", "spm_segment", "parcellation", "headmodel", "qc"):
        assert f"rule {rule}:" in output, rule
