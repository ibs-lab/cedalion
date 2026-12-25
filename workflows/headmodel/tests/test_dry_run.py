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


def dry_run(tmp_path, keys):
    """Dry run of target all for one sample with the given lines of sample keys."""
    t1 = tmp_path / "t1.nii"
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.float32), np.eye(4)), t1)
    samples = tmp_path / "samples.yaml"
    samples.write_text(
        f"samples:\n  subj:\n    t1: {t1}\n{keys}"
        "    mni_from: mni152\n    fiducials: estimate\n"
    )
    return subprocess.run(
        ["snakemake", "-s", str(SNAKEFILE), "-n", "--config",
         f"samples={samples}", f"results_dir={tmp_path / 'results'}",
         f"atra_home={tmp_path / 'atra'}"],
        cwd=tmp_path, capture_output=True, text=True,
    )


@pytest.mark.parametrize(
    "switches, base",
    [
        (["background_removal"], "subj_head"),
        (["atra"], "subj_RAS"),
        (["background_removal", "atra"], "subj_head_RAS"),
    ],
)
def test_renamed_image_resolves_to_one_segmentation_job(tmp_path, switches, base):
    """The SPM outputs c1<base>.nii etc. match only the image of the sample.

    remove_background and atra rename the image to <name>_head and <name>_RAS.
    A base wildcard that accepts any name also matches c1<sample>_head.nii as the
    output of remove_background with base c1<sample>, and the DAG is ambiguous.
    """
    keys = "    spm:\n" + "".join(f"      {key}: true\n" for key in switches)
    result = dry_run(tmp_path, keys)
    output = result.stdout + result.stderr
    assert "AmbiguousRuleException" not in output
    assert result.returncode == 0, output
    assert f"base={base}" in output
    assert "base=c1" not in output


@pytest.mark.parametrize(
    "keys, key",
    [
        ("    prepare:\n      background_removal: true\n", "background_removal"),
        ("    prepare:\n      atra: true\n", "atra"),
        ("    tpm: TPM\n", "tpm"),
    ],
    ids=["prepare background_removal", "prepare atra", "tpm"],
)
def test_spm_options_outside_key_spm_are_rejected(tmp_path, keys, key):
    """Options of the spm backend are valid only under the sample's key spm."""
    result = dry_run(tmp_path, keys)
    output = result.stdout + result.stderr
    assert result.returncode != 0
    assert f"'{key}' was unexpected" in output, output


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
    return all_rule_paths(output, rule, directive)[0]


def all_rule_paths(output, rule, directive):
    """Input or output paths of every job of a rule in the printed DAG."""
    paths = []
    for block in output.split(f"rule {rule}:")[1:]:
        line = next(line for line in block.splitlines() if f"{directive}:" in line)
        paths.append(line.split(f"{directive}:", 1)[1].strip().split(", "))
    return paths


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

    y_ maps MNI152 to the image, iy_ the image to MNI152. Both read the fields of
    the segmentation folder, named after the sample. The sample of .test uses the
    default mni_from deformation.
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
    folder = (tmp_path / "results" / "tiny" / "segmentation").as_posix()
    landmarks = rule_paths(output, "landmarks", "input")
    headmodel = rule_paths(output, "headmodel", "input")
    assert f"{folder}/y_tiny.nii" in landmarks
    assert f"{folder}/iy_tiny.nii" in headmodel
    assert not any(Path(p).name == "iy_tiny.nii" for p in landmarks)
    assert not any(Path(p).name == "y_tiny.nii" for p in headmodel)


def test_inflated_cortex_comes_from_the_parcellation(tmp_path):
    """Rule headmodel reads the inflated cortex that spm_export put in the folder.

    Rule parcellation writes cortex_inflated.obj in the sample folder, spm_export
    writes it to the segmentation folder.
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
    sample = (tmp_path / "results" / "tiny").as_posix()
    written = rule_paths(output, "parcellation", "output")
    exported = rule_paths(output, "spm_export", "input")
    read = rule_paths(output, "headmodel", "input")
    assert f"{sample}/cortex_inflated.obj" in written
    assert f"{sample}/cortex_inflated.obj" in exported
    assert f"{sample}/segmentation/cortex_inflated.obj" in read
    assert f"{sample}/segmentation/cortex_inflated.obj" in (
        rule_paths(output, "spm_export", "output"))


def test_headmodel_rules_read_only_the_segmentation_folder(tmp_path):
    """Rules landmarks and headmodel read the segmentation folder and fiducials.

    headmodel reads the landmarks that landmarks wrote, too. One sample has a
    fiducials file and the deformation field, the other the estimate and mni152.
    """
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.float32), np.eye(4)),
             tmp_path / "t1.nii")
    fiducials = WORKFLOW_ROOT / "resources" / "fiducials" / "colin27.mrk.json"
    (tmp_path / "samples.yaml").write_text(
        "samples:\n"
        f"  sub-01:\n    t1: t1.nii\n    fiducials: {fiducials.as_posix()}\n"
        "  sub-02:\n    t1: t1.nii\n    mni_from: mni152\n"
        "    fiducials: estimate\n"
    )
    result = subprocess.run(
        ["snakemake", "-s", str(SNAKEFILE), "-n", "--config",
         f"samples={tmp_path / 'samples.yaml'}", f"input_dir={tmp_path}",
         f"results_dir={tmp_path / 'results'}"],
        cwd=tmp_path, capture_output=True, text=True,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    shipped = WORKFLOW_ROOT / "resources" / "fiducials" / "icbm152.mrk.json"
    allowed_files = {fiducials.resolve().as_posix(), shipped.resolve().as_posix()}
    results = (tmp_path / "results").as_posix()
    jobs = 0
    for rule in ("landmarks", "headmodel"):
        for paths in all_rule_paths(output, rule, "input"):
            jobs += 1
            sample = next(p for p in paths if p.startswith(results)).split("/")[-3]
            allowed_dirs = [f"{results}/{sample}/segmentation/"]
            if rule == "headmodel":
                allowed_files.add(f"{results}/{sample}/headmodel/landmarks.mrk.json")
            outside = [p for p in paths if p not in allowed_files
                       and not any(p.startswith(d) for d in allowed_dirs)]
            assert not outside, (rule, outside)
    assert jobs == 4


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
    exported = sorted(
        next(line for line in block.splitlines() if "wildcards:" in line)
        .split("sample=", 1)[1]
        for block in output.split("rule spm_export:")[1:]
    )
    assert exported == sorted(samples)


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
