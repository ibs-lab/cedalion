"""Dry runs of the head model workflow through Snakemake."""

import hashlib
import os
import shutil
import subprocess
import sys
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
         f"spm={{atra_home: {tmp_path / 'atra'}}}"],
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


@pytest.mark.parametrize(
    "setting, key",
    [
        ("spm_tpm=TPM", "spm_tpm"),
        ("atra_home=atra", "atra_home"),
        ("volume_meshes=false", "volume_meshes"),
        ("maxvoxelvolume=3", "maxvoxelvolume"),
        ("container={image: x}", "image"),
        ("container={apptainer_image: x}", "apptainer_image"),
        ("freesurfer={mni_registration: talairach}", "mni_registration"),
    ],
)
def test_backend_settings_outside_their_block_are_rejected(tmp_path, setting, key):
    """Settings of a backend are valid only in its config block, e.g. spm: tpm.

    A key that the block does not have fails, too.
    """
    t1 = tmp_path / "t1.nii"
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.float32), np.eye(4)), t1)
    (tmp_path / "samples.yaml").write_text(
        f"samples:\n  subj:\n    t1: {t1}\n    fiducials: estimate\n")
    result = subprocess.run(
        ["snakemake", "-s", str(SNAKEFILE), "-n", "--config",
         f"samples={tmp_path / 'samples.yaml'}", f"results_dir={tmp_path / 'results'}",
         setting],
        cwd=tmp_path, capture_output=True, text=True,
    )
    output = result.stdout + result.stderr
    assert result.returncode != 0
    assert f"'{key}' was unexpected" in output, output


FREESURFER_RULES = {
    "fs_version_check", "fs_recon_all", "fs_samseg", "fs_color_table", "fs_atlas",
    "fs_surf2surf", "fs_ribbon_cortex", "fs_surf2volseg", "fs_medial_wall",
    "fs_transfer", "fs_masks", "fs_surfaces", "fs_parcels", "fs_deformations",
    "fs_segmentation_json",
}


def sheet_dry_run(tmp_path, samples, *settings):
    """Dry run with -p of target all for the given lines of the sample sheet."""
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.float32), np.eye(4)),
             tmp_path / "t1.nii")
    (tmp_path / "license.txt").write_text("license\n")
    (tmp_path / "samples.yaml").write_text("samples:\n" + samples)
    return subprocess.run(
        ["snakemake", "-s", str(SNAKEFILE), "-n", "-p", "--config",
         f"samples={tmp_path / 'samples.yaml'}", f"input_dir={tmp_path}",
         f"results_dir={tmp_path / 'results'}", *settings],
        cwd=tmp_path, capture_output=True, text=True,
    )


def jobs(output):
    """(rule, sample wildcard or None, shell line or None) of every printed job."""
    found = []
    for block in output.split("\nrule ")[1:]:
        rule = block.split(":", 1)[0]
        lines = block.splitlines()
        wildcards = next((line for line in lines if "wildcards:" in line), "")
        sample = next((part.split("=", 1)[1] for part in
                       wildcards.split("wildcards:", 1)[-1].strip().split(", ")
                       if part.startswith("sample=")), None)
        shell = next((line.split(":", 1)[1].strip() for line in lines
                      if line.startswith("Shell command:")), None)
        found.append((rule, sample, shell))
    return found


def test_freesurfer_sample_runs_only_freesurfer_rules(tmp_path):
    """A sample with backend freesurfer needs the fs_ rules and the cedalion rules."""
    result = sheet_dry_run(
        tmp_path,
        "  sub-01:\n    t1: t1.nii\n    backend: freesurfer\n    fiducials: estimate\n",
        f"freesurfer={{license: {tmp_path / 'license.txt'}}}",
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    rules = {rule for rule, _, _ in jobs(output)}
    assert rules == FREESURFER_RULES | {"stage_t1", "prepare", "landmarks",
                                        "headmodel", "all"}


def test_freesurfer_commands_start_in_the_job_tmpdir(tmp_path):
    """Every fs_ command changes to TMPDIR first, a folder its user can enter."""
    result = sheet_dry_run(
        tmp_path,
        "  sub-01:\n    t1: t1.nii\n    backend: freesurfer\n    fiducials: estimate\n",
        f"freesurfer={{license: {tmp_path / 'license.txt'}}}",
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    found = [(rule, shell) for rule, _, shell in jobs(output)
             if rule in FREESURFER_RULES and shell]
    assert {rule for rule, _ in found} == FREESURFER_RULES
    assert all("bash -c 'cd \"$TMPDIR\"; " in shell for _, shell in found)


def test_mixed_sheet_takes_each_sample_to_its_backend(tmp_path):
    """With one sample per backend, every backend job is one of its sample's backend."""
    result = sheet_dry_run(
        tmp_path,
        "  sub-fs:\n    t1: t1.nii\n    backend: freesurfer\n    fiducials: estimate\n"
        "  sub-spm:\n    t1: t1.nii\n    fiducials: estimate\n",
        f"freesurfer={{license: {tmp_path / 'license.txt'}}}",
    )
    output = result.stdout + result.stderr
    assert "AmbiguousRuleException" not in output
    assert result.returncode == 0, output
    found = jobs(output)
    spm_rules = {"spm_segment", "tissue_masks", "surface_meshes", "volume_meshes",
                 "cat12", "parcellation", "spm_export"}
    assert {(rule, sample) for rule, sample, _ in found if rule in spm_rules} == {
        (rule, "sub-spm") for rule in spm_rules}
    per_sample = {(rule, sample) for rule, sample, _ in found
                  if rule in FREESURFER_RULES and sample is not None}
    assert {sample for _, sample in per_sample} == {"sub-fs"}
    assert {rule for rule, _, _ in found} >= FREESURFER_RULES | spm_rules


def test_t2_goes_to_recon_all_with_t2pial(tmp_path):
    """recon-all gets -T2 <T2> -T2pial for a sample with a T2, and neither without."""
    result = sheet_dry_run(
        tmp_path,
        "  sub-t1:\n    t1: t1.nii\n    backend: freesurfer\n    fiducials: estimate\n"
        "  sub-t2:\n    t1: t1.nii\n    t2: t1.nii\n    backend: freesurfer\n"
        "    fiducials: estimate\n",
        f"freesurfer={{license: {tmp_path / 'license.txt'}}}",
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    shells = {sample: shell for rule, sample, shell in jobs(output)
              if rule == "fs_recon_all"}
    t2 = (tmp_path / "results" / "sub-t2" / "T2_sub-t2.nii").as_posix()
    assert f"-T2 {t2} -T2pial -all" in shells["sub-t2"]
    assert "-s sub-t2 -all -T2pial" in shells["sub-t2"]
    assert "-T2" not in shells["sub-t1"]


@pytest.mark.skipif(sys.platform == "win32", reason="runs a shell line with bash")
def test_recon_all_stops_on_a_subject_of_another_image(tmp_path):
    """The printed fs_recon_all line, run with a stub recon-all, checks the record.

    Without a SHA256 program the job stops. A new subject gets the SHA256 of the
    prepared T1 and T2; a changed T1 stops the job; a subject without the record is
    used with a note in the log. When recon-all fails, the last three non-blank lines
    of its log go to stderr.
    """
    result = sheet_dry_run(
        tmp_path,
        "  sub-01:\n    t1: t1.nii\n    t2: t1.nii\n    backend: freesurfer\n"
        "    fiducials: estimate\n",
        "container={engine: none}",
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    shell = next(shell for rule, _, shell in jobs(output) if rule == "fs_recon_all")
    results = tmp_path / "results"
    subject = results / "freesurfer" / "subjects" / "sub-01"
    t1 = results / "sub-01" / "sub-01.nii"
    log = results / "logs" / "sub-01" / "fs_recon_all.log"
    (results / "sub-01" / "freesurfer").mkdir(parents=True)
    log.parent.mkdir(parents=True)
    t1.write_bytes(b"first image")
    (results / "sub-01" / "T2_sub-01.nii").write_bytes(b"t2 image")
    stub = tmp_path / "bin" / "recon-all"
    stub.parent.mkdir()
    # a new subject: recon-all makes its folders first, then finishes
    stub.write_text(f'#!/bin/sh\necho "$@" >> {tmp_path / "calls"}\n'
                    f'case " $* " in *" -i "*) mkdir -p {subject}/scripts;; esac\n'
                    f"touch {subject}/scripts/recon-all.done\n")
    stub.chmod(0o755)
    env = {**os.environ, "PATH": f"{stub.parent}{os.pathsep}{os.environ['PATH']}"}

    def run(env=env):
        return subprocess.run(["bash", "-c", "set -euo pipefail; " + shell], env=env,
                              capture_output=True, text=True)

    no_sha256 = tmp_path / "no_sha256"
    no_sha256.mkdir()
    for name in ("sha256sum", "shasum"):
        (no_sha256 / name).write_text("#!/bin/sh\nexit 1\n")
        (no_sha256 / name).chmod(0o755)
    without = run({**env, "PATH": f"{no_sha256}{os.pathsep}{env['PATH']}"})
    assert without.returncode != 0
    assert "no SHA256 of the input images" in without.stderr
    assert not (tmp_path / "calls").exists()

    first = run()
    assert first.returncode == 0, first.stderr + log.read_text()
    record = subject / "scripts" / "headmodel_input_sha256.txt"
    digests = [hashlib.sha256(data).hexdigest()
               for data in (b"first image", b"t2 image")]
    assert record.read_text() == f"t1 {digests[0]} t2 {digests[1]}\n"
    assert " -i " in (tmp_path / "calls").read_text()

    t1.write_bytes(b"second image")
    second = run()
    assert second.returncode != 0
    assert f"{subject.as_posix()} was made from other input images" in second.stderr

    record.unlink()
    third = run()
    assert third.returncode == 0, third.stderr
    assert "its input images are not checked" in log.read_text()
    assert len((tmp_path / "calls").read_text().splitlines()) == 1

    # recon-all ends its log with blank lines, the log can hold binary bytes
    (subject / "scripts" / "recon-all.done").unlink()
    stub.write_text("#!/bin/sh\nprintf 'step\\000one\\nstep two\\n\\nexited with ERRORS"
                    "\\n\\nsee the log\\n \\n\\n'\nexit 1\n")
    failed = run()
    assert failed.returncode != 0
    assert failed.stderr.splitlines() == ["step two", "exited with ERRORS",
                                          "see the log"]


@pytest.mark.skipif(sys.platform == "win32", reason="runs a shell line with bash")
def test_surf2surf_links_a_missing_fsaverage(tmp_path):
    """The printed fs_surf2surf line links FreeSurfer's fsaverage when it is missing.

    An fsaverage without the sphere.reg of the hemisphere stops the job.
    """
    result = sheet_dry_run(
        tmp_path,
        "  sub-01:\n    t1: t1.nii\n    backend: freesurfer\n    fiducials: estimate\n",
        "container={engine: none}",
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    shell = next(shell for rule, _, shell in jobs(output)
                 if rule == "fs_surf2surf" and "--hemi lh" in shell)
    home = tmp_path / "freesurfer"
    (home / "subjects" / "fsaverage" / "surf").mkdir(parents=True)
    (home / "subjects" / "fsaverage" / "surf" / "lh.sphere.reg").write_text("sphere\n")
    stub = tmp_path / "bin" / "mri_surf2surf"
    stub.parent.mkdir()
    stub.write_text("#!/bin/sh\n")
    stub.chmod(0o755)
    (tmp_path / "results" / "logs" / "sub-01").mkdir(parents=True)
    env = {**os.environ, "FREESURFER_HOME": str(home),
           "PATH": f"{stub.parent}{os.pathsep}{os.environ['PATH']}"}

    def run():
        return subprocess.run(["bash", "-c", "set -euo pipefail; " + shell], env=env,
                              capture_output=True, text=True)

    fsaverage = tmp_path / "results" / "freesurfer" / "subjects" / "fsaverage"
    first = run()
    assert first.returncode == 0, first.stderr
    assert os.readlink(fsaverage) == f"{home}/subjects/fsaverage"

    fsaverage.unlink()
    (fsaverage / "surf").mkdir(parents=True)
    log = tmp_path / "results" / "logs" / "sub-01" / "fs_surf2surf_lh.log"
    assert run().returncode != 0
    assert f"{fsaverage.as_posix()}/surf/lh.sphere.reg is missing" in log.read_text()


@pytest.mark.parametrize("engine, fails", [("docker", True), ("apptainer", True),
                                           ("none", False)])
def test_freesurfer_needs_a_license_in_a_container(tmp_path, engine, fails):
    """Without config freesurfer: license only engine none runs a freesurfer sample."""
    result = sheet_dry_run(
        tmp_path,
        "  sub-01:\n    t1: t1.nii\n    backend: freesurfer\n    fiducials: estimate\n",
        f"container={{engine: {engine}}}",
    )
    output = result.stdout + result.stderr
    assert (result.returncode != 0) == fails, output
    message = "sub-01: backend freesurfer needs config freesurfer: license"
    assert (message in output) == fails


@pytest.mark.parametrize("license_path", ["no_such_license.txt", ""],
                         ids=["missing file", "directory"])
@pytest.mark.parametrize("backend, fails", [("freesurfer", True), ("spm", False)])
def test_freesurfer_license_must_be_a_file(tmp_path, license_path, backend, fails):
    """A license path that is no file stops a run with a freesurfer sample."""
    path = (tmp_path / license_path).as_posix()
    result = sheet_dry_run(
        tmp_path,
        f"  sub-01:\n    t1: t1.nii\n    backend: {backend}\n    fiducials: estimate\n",
        f"freesurfer={{license: {path}}}",
    )
    output = result.stdout + result.stderr
    assert (result.returncode != 0) == fails, output
    assert (f"config freesurfer: license is no file: {path}" in output) == fails


@pytest.mark.parametrize("key", ["results_dir", "subjects_dir", "license"])
@pytest.mark.parametrize("backend, fails", [("freesurfer", True), ("spm", False)])
def test_freesurfer_paths_with_whitespace_are_rejected(tmp_path, key, backend, fails):
    """With a freesurfer sample, the three paths of its commands have no whitespace."""
    folder = tmp_path / "a folder"
    folder.mkdir()
    (folder / "license.txt").write_text("license\n")
    paths = {"results_dir": tmp_path / "results",
             "subjects_dir": tmp_path / "subjects",
             "license": tmp_path / "license.txt"}
    paths[key] = folder / ("license.txt" if key == "license" else key)
    result = sheet_dry_run(
        tmp_path,
        f"  sub-01:\n    t1: t1.nii\n    backend: {backend}\n    fiducials: estimate\n",
        f"freesurfer={{license: '{paths['license']}', "
        f"subjects_dir: '{paths['subjects_dir']}'}}",
        f"results_dir={paths['results_dir']}",
    )
    output = result.stdout + result.stderr
    assert (result.returncode != 0) == fails, output
    name = key if key == "results_dir" else f"freesurfer: {key}"
    message = (f"config {name}: the freesurfer backend needs a path without "
               f"whitespace, got {paths[key].as_posix()!r}")
    assert (message in output) == fails, output


@pytest.mark.parametrize("backend, fails", [("freesurfer", True), ("spm", False)])
def test_freesurfer_subjects_dir_must_not_be_a_file(tmp_path, backend, fails):
    """A subjects_dir that is a file stops a run with a freesurfer sample."""
    path = tmp_path / "subjects"
    path.write_text("a file\n")
    result = sheet_dry_run(
        tmp_path,
        f"  sub-01:\n    t1: t1.nii\n    backend: {backend}\n    fiducials: estimate\n",
        f"freesurfer={{license: {tmp_path / 'license.txt'}, subjects_dir: {path}}}",
    )
    output = result.stdout + result.stderr
    assert (result.returncode != 0) == fails, output
    message = ("config freesurfer: subjects_dir must be a folder, this is a file: "
               f"{path.as_posix()}")
    assert (message in output) == fails, output


@pytest.mark.parametrize("config, expected", [
    ("", {"default": 4, "empty": 4, "two": 2, "native": 8}),
    ("resample_mm: 2\n", {"default": 2, "empty": 2, "two": 2, "native": 8}),
    ("resample_mm: null\n", {"default": 8, "empty": 8, "two": 2, "native": 8}),
], ids=["shipped default", "config 2", "config null"])
def test_resample_mm_of_config_and_sample(tmp_path, config, expected):
    """The rule prepare uses config resample_mm (1) unless the sample has its own.

    A scan of 8 voxels of 0.5 mm has 4 voxels at 1 mm and 2 at 2 mm. A sample's
    null overrides the config and keeps the 8 voxels.
    """
    nib.save(nib.Nifti1Image(np.ones((8, 8, 8), np.float32),
                             np.diag([0.5, 0.5, 0.5, 1])), tmp_path / "t1.nii")
    prepare = {"default": "", "empty": "    prepare:\n",
               "two": "    prepare: {resample_mm: 2}\n",
               "native": "    prepare: {resample_mm: null}\n"}
    (tmp_path / "samples.yaml").write_text("samples:\n" + "".join(
        f"  {name}:\n    t1: t1.nii\n    fiducials: estimate\n{keys}"
        for name, keys in prepare.items()))
    (tmp_path / "config.yaml").write_text(
        "samples: samples.yaml\nresults_dir: results\n" + config)
    images = {name: tmp_path / "results" / name / f"{name}.nii" for name in prepare}
    result = subprocess.run(
        ["snakemake", "-s", str(SNAKEFILE), "--cores", "1", "--configfile",
         "config.yaml", "--", *map(str, images.values())],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert {name: nib.load(path).shape for name, path in images.items()} == {
        name: (n, n, n) for name, n in expected.items()}


@pytest.mark.parametrize("value", ["0", "-1", "fine"])
@pytest.mark.parametrize("place", ["config", "sample"])
def test_resample_mm_must_be_positive_or_null(tmp_path, place, value):
    """The schemas reject a voxel size that is no positive number."""
    sample = f"    prepare: {{resample_mm: {value}}}\n" if place == "sample" else ""
    settings = [f"resample_mm={value}"] if place == "config" else []
    result = sheet_dry_run(
        tmp_path, "  subj:\n    t1: t1.nii\n    fiducials: estimate\n" + sample,
        *settings)
    assert result.returncode != 0
    assert "resample_mm" in result.stdout + result.stderr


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
    fiducials file and the deformation field, one the estimate and mni152, one the
    freesurfer backend.
    """
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.float32), np.eye(4)),
             tmp_path / "t1.nii")
    fiducials = WORKFLOW_ROOT / "resources" / "fiducials" / "colin27.mrk.json"
    (tmp_path / "samples.yaml").write_text(
        "samples:\n"
        f"  sub-01:\n    t1: t1.nii\n    fiducials: {fiducials.as_posix()}\n"
        "  sub-02:\n    t1: t1.nii\n    mni_from: mni152\n"
        "    fiducials: estimate\n"
        "  sub-03:\n    t1: t1.nii\n    backend: freesurfer\n"
        "    fiducials: estimate\n"
    )
    (tmp_path / "license.txt").write_text("license\n")
    result = subprocess.run(
        ["snakemake", "-s", str(SNAKEFILE), "-n", "--config",
         f"samples={tmp_path / 'samples.yaml'}", f"input_dir={tmp_path}",
         f"results_dir={tmp_path / 'results'}",
         f"freesurfer={{license: {tmp_path / 'license.txt'}}}"],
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
    assert jobs == 6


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
