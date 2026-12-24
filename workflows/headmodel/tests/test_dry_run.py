"""Dry runs of the head model workflow through Snakemake."""

import shutil
import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml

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
        "    mni_from: mni152\n    fiducials: estimate\n"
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
         f"samples={test / 'config' / 'samples.yaml'}",
         f"input_dir={test / 'data'}", f"results_dir={tmp_path / 'results'}"],
        cwd=tmp_path, capture_output=True, text=True,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert str(Path("workflow", "profiles", "default")) in output
    for rule in ("stage_t1", "spm_segment", "parcellation", "landmarks",
                 "headmodel"):
        assert f"rule {rule}:" in output, rule


def test_statements_follow_mrisegmentation(tmp_path):
    """The parcellation takes config brain_surface; the segmentation checks classes."""
    test = WORKFLOW_ROOT / ".test"
    result = subprocess.run(
        ["snakemake", "-s", str(SNAKEFILE), "-n", "-p", "--directory", str(tmp_path),
         "--configfile", str(test / "config" / "config.yaml"), "--config",
         f"samples={test / 'config' / 'samples.yaml'}",
         f"input_dir={test / 'data'}", f"results_dir={tmp_path / 'results'}"],
        cwd=tmp_path, capture_output=True, text=True,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "struct('brain_surface', 'pial')" in output
    assert "check_segmentation('classes'," in output


def rule_paths(output, rule, directive):
    """Input or output paths of the first job of a rule in the printed DAG."""
    block = output.split(f"rule {rule}:", 1)[1]
    line = next(line for line in block.splitlines() if f"{directive}:" in line)
    return line.split(f"{directive}:", 1)[1].strip().split(", ")


def test_shipped_files_keep_their_path(tmp_path):
    """The shipped MNI152 fiducials are the file of the checkout in every run.

    A path that changed between runs would rerun landmarks and headmodel each time,
    because Snakemake reruns a job whose set of input files changed.
    """
    test = WORKFLOW_ROOT / ".test"
    command = [
        "snakemake", "-s", str(SNAKEFILE), "-n", "--directory", str(tmp_path),
        "--configfile", str(test / "config" / "config.yaml"), "--config",
        f"samples={test / 'config' / 'samples.yaml'}",
        f"input_dir={test / 'data'}", f"results_dir={tmp_path / 'results'}",
    ]
    outputs = []
    for _ in range(2):
        result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
        outputs.append(result.stdout + result.stderr)
        assert result.returncode == 0, outputs[-1]
    shipped = WORKFLOW_ROOT / "resources" / "fiducials" / "icbm152.mrk.json"
    first, second = (rule_paths(output, "landmarks", "input") for output in outputs)
    assert shipped.resolve().as_posix() in first
    assert second == first


def test_deformation_fields_go_to_their_rules(tmp_path):
    """Rule landmarks reads the y_ field, rule headmodel the iy_ field.

    y_ maps MNI152 to the image, iy_ the image to MNI152. The sample of .test uses
    the default mni_from deformation.
    """
    test = WORKFLOW_ROOT / ".test"
    result = subprocess.run(
        ["snakemake", "-s", str(SNAKEFILE), "-n", "--directory", str(tmp_path),
         "--configfile", str(test / "config" / "config.yaml"), "--config",
         f"samples={test / 'config' / 'samples.yaml'}",
         f"input_dir={test / 'data'}", f"results_dir={tmp_path / 'results'}"],
        cwd=tmp_path, capture_output=True, text=True,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    landmarks = [Path(p).name for p in rule_paths(output, "landmarks", "input")]
    headmodel = [Path(p).name for p in rule_paths(output, "headmodel", "input")]
    assert "y_tiny.nii" in landmarks and "iy_tiny.nii" not in landmarks
    assert "iy_tiny.nii" in headmodel and "y_tiny.nii" not in headmodel


def test_inflated_cortex_comes_from_the_parcellation(tmp_path):
    """Rule parcellation writes cortex_inflated.obj, rule headmodel reads it."""
    test = WORKFLOW_ROOT / ".test"
    result = subprocess.run(
        ["snakemake", "-s", str(SNAKEFILE), "-n", "--directory", str(tmp_path),
         "--configfile", str(test / "config" / "config.yaml"), "--config",
         f"samples={test / 'config' / 'samples.yaml'}",
         f"input_dir={test / 'data'}", f"results_dir={tmp_path / 'results'}"],
        cwd=tmp_path, capture_output=True, text=True,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    written = [Path(p).name for p in rule_paths(output, "parcellation", "output")]
    read = [Path(p).name for p in rule_paths(output, "headmodel", "input")]
    assert "cortex_inflated.obj" in written
    assert "cortex_inflated.obj" in read


def test_shipped_sheet_from_another_folder(tmp_path):
    """With -s from another folder, the shipped sheet finds its fiducial files."""
    with open(WORKFLOW_ROOT / "config" / "samples.yaml") as fin:
        samples = yaml.safe_load(fin)["samples"]
    for sample in samples.values():
        for key in ("t1", "t2"):
            if sample.get(key):
                image = tmp_path / "data" / sample[key]
                image.parent.mkdir(parents=True, exist_ok=True)
                image.touch()
    result = subprocess.run(
        ["snakemake", "-s", str(SNAKEFILE), "-n", "--config", "input_dir=data",
         "results_dir=results"],
        cwd=tmp_path, capture_output=True, text=True,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    colin = WORKFLOW_ROOT / "resources" / "fiducials" / "colin27.mrk.json"
    assert colin.resolve().as_posix() in output


def test_imported_as_module(tmp_path):
    """A study workflow imports this one; its relative paths start in its folder.

    The study config holds the module's keys under headmodel, next to a key of its
    own. The module names three keys only: the rest are the defaults of
    config/config.yaml, and fiducials_mni152 is the file shipped with the module.
    """
    (tmp_path / "data").mkdir()
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.float32), np.eye(4)),
             tmp_path / "data" / "t1.nii")
    (tmp_path / "fiducials").mkdir()
    shutil.copy(WORKFLOW_ROOT / "resources" / "fiducials" / "colin27.mrk.json",
                tmp_path / "fiducials" / "sub-01.mrk.json")
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "samples.yaml").write_text(
        "samples:\n"
        "  sub-01:\n    t1: t1.nii\n    fiducials: fiducials/sub-01.mrk.json\n"
        "  sub-02:\n    t1: t1.nii\n    fiducials: estimate\n"
    )
    (tmp_path / "config" / "config.yaml").write_text(
        "study_name: demo\nheadmodel:\n  samples: config/samples.yaml\n"
        "  input_dir: data\n  results_dir: results\n"
    )
    (tmp_path / "Snakefile").write_text(
        'configfile: "config/config.yaml"\n\n'
        "module headmodel:\n"
        f"    snakefile: {str(SNAKEFILE)!r}\n"
        '    config: config["headmodel"]\n\n'
        "use rule * from headmodel as headmodel_*\n"
    )
    result = subprocess.run(
        ["snakemake", "-n", "-p", "headmodel_all"],
        cwd=tmp_path, capture_output=True, text=True,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "rule headmodel_spm_segment:" in output
    assert (tmp_path / "fiducials" / "sub-01.mrk.json").as_posix() in output
    shipped = WORKFLOW_ROOT / "resources" / "fiducials" / "icbm152.mrk.json"
    assert shipped.as_posix() in output
