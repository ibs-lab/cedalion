# Samples, paths, the segmentation folder, the container runner, and the helpers of
# the backend rules. Imports nothing from cedalion: the segmentation target runs
# with Snakemake, nibabel and a container engine only.

import functools
import os
import re
import shlex
import subprocess
from pathlib import Path

import yaml
from snakemake.utils import validate

TISSUES = ["air", "skin", "bone", "csf", "gray", "white"]


# ---------------------------------------------------------------------------
# Config: the defaults of config/config.yaml, then the user's settings
# ---------------------------------------------------------------------------
# Relative paths in the user's config and sample sheet start in the working
# directory. Relative paths in the files shipped with the workflow (the defaults
# of config/config.yaml and config/samples.yaml) start in workflows/headmodel,
# also when another workflow imports this one as a module.
LOCAL_ROOT = Path(str(workflow.current_basedir)).resolve().parents[1]


def shipped_file(path):
    """Path of a file of workflows/headmodel, e.g. config/config.yaml.

    A local checkout gives its own file, so the path stays the same from one run
    to the next. A module imported from GitHub gets Snakemake's cached copy.
    """
    local = LOCAL_ROOT / path
    if local.is_file():
        return local.as_posix()
    return Path(str(workflow.source_path(f"../../{path}"))).as_posix()


def merged(defaults, overrides):
    """defaults updated with overrides, nested mappings key by key."""
    out = dict(defaults)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            value = merged(out[key], value)
        out[key] = value
    return out


def load_config(user):
    """The defaults of config/config.yaml with the user's settings on top.

    A module gets the config of the importing workflow, and Snakemake ignores the
    configfile directive of a module: so the defaults are read here, also for a
    standalone run (snakemake [--configfile ...] [--config ...]).
    """
    with open(shipped_file("config/config.yaml")) as fin:
        defaults = yaml.safe_load(fin)
    for key in ("samples", "fiducials_mni152"):
        if key not in user:
            defaults[key] = shipped_file(defaults[key])
    return merged(defaults, user)


SHIPPED_SAMPLES = "samples" not in config
_config = load_config(config)
config.clear()
config.update(_config)
del _config

validate(config, "../schemas/config.schema.yaml")


def flag(value):
    """A config switch; values from --config key=false arrive as strings."""
    if isinstance(value, str):
        if value.lower() not in ("true", "false", "yes", "no", "1", "0"):
            raise ValueError(f"expected true or false, got {value!r}")
        return value.lower() in ("true", "yes", "1")
    return bool(value)


def config_path(path):
    """A path from the config, relative to the working directory if not absolute."""
    return Path(os.path.abspath(path)).as_posix()


def input_path(path):
    """An input image path, relative to config input_dir if not absolute."""
    return Path(os.path.abspath(config.get("input_dir") or "."), path).as_posix()


def load_samples(fname, shipped):
    """The sample sheet, validated, with the defaults of config filled in.

    The schema checks names, keys and types. Checked here: the SHA256 digests,
    because YAML reads an unquoted digest of digits as a number and the schema
    message would not say to quote it; that the key spm comes with backend spm;
    and spm atra, which needs config atra_home. The files fiducials (unless
    estimate) and spm tpm become absolute paths: in the shipped sheet relative to
    workflows/headmodel, else to the working directory.
    """
    with open(fname) as fin:
        sheet = yaml.safe_load(fin) or {}
    validate(sheet, "../schemas/samples.schema.yaml")
    samples = sheet["samples"]
    resolve = shipped_file if shipped else config_path
    for name, sample in samples.items():
        if sample["fiducials"] != "estimate":
            sample["fiducials"] = resolve(sample["fiducials"])
        for key in ("t1_sha256", "t2_sha256"):
            digest = sample.get(key)
            if digest is not None and not (
                isinstance(digest, str) and re.fullmatch(r"[0-9a-fA-F]{64}", digest)
            ):
                raise ValueError(
                    f"sample {name}: {key} must be 64 hex digits (quote it in YAML), "
                    f"got {digest!r}"
                )
        sample["prepare"] = sample.get("prepare") or {}
        sample.setdefault("backend", config["backend"])
        sample.setdefault("mni_from", config["mni_from"])
        sample.setdefault("ras_crs", config["ras_crs"])
        if "spm" in sample and sample["backend"] != "spm":
            raise ValueError(
                f"sample {name}: key spm needs backend spm, got {sample['backend']!r}"
            )
        spm = sample["spm"] = sample.get("spm") or {}
        if spm.get("tpm") not in (None, "eTPM", "TPM"):
            spm["tpm"] = resolve(spm["tpm"])
        if spm.get("atra") and not config.get("atra_home"):
            raise ValueError(f"sample {name}: spm atra needs config atra_home")
    return samples


SAMPLES = load_samples(config_path(config["samples"]), SHIPPED_SAMPLES)

RESULTS_DIR = Path(os.path.abspath(config["results_dir"])).as_posix()
SAMPLE_DIR = f"{RESULTS_DIR}/{{sample}}"
LOG_DIR = f"{RESULTS_DIR}/logs/{{sample}}"
BACKENDS = sorted({sample["backend"] for sample in SAMPLES.values()})


def has_t2(sample):
    return bool(SAMPLES[sample].get("t2"))


# ---------------------------------------------------------------------------
# Helpers of the spm backend (rules/spm.smk)
# ---------------------------------------------------------------------------
SPM_SAMPLES = [s for s in SAMPLES if SAMPLES[s]["backend"] == "spm"]


def spm_base(sample):
    """File name stem of the image MATLAB segments.

    The prepared T1 is <sample>.nii; background removal appends _head, ATRA _RAS,
    as the pipeline names its outputs. The T2 is T2_<base>.nii at every stage.
    """
    options = SAMPLES[sample]["spm"]
    stem = sample
    if options.get("background_removal"):
        stem += "_head"
    if options.get("atra"):
        stem += "_RAS"
    return stem


def spm_image(sample):
    return f"{RESULTS_DIR}/{sample}/{spm_base(sample)}.nii"


def spm_t2_image(sample):
    return f"{RESULTS_DIR}/{sample}/T2_{spm_base(sample)}.nii"


def sample_regex(names):
    """Wildcard constraint matching exactly the given samples (nothing if empty)."""
    return "|".join(re.escape(n) for n in names) if names else "(?!)"


def spm_image_stems(names):
    """Every file name stem an image of the given samples can have."""
    return [f"{n}{head}{ras}" for n in names for head in ("", "_head")
            for ras in ("", "_RAS")]


wildcard_constraints:
    sample=sample_regex(SAMPLES),


# ---------------------------------------------------------------------------
# Container runner
# ---------------------------------------------------------------------------
@functools.cache
def docker_is_rootless():
    """Whether `docker` is rootless Podman or rootless Docker.

    There, root in the container is the calling user on the host, and any
    other uid in the container is an unprivileged subordinate uid that cannot
    use the user's files (e.g. the 0700 temp folder of a job).
    """
    queries = [
        ["docker", "info", "--format", "{{.Host.Security.Rootless}}"],  # Podman
        ["docker", "info", "--format", "{{json .SecurityOptions}}"],  # Docker
    ]
    for cmd in queries:
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            return False
        if out.returncode == 0:
            return out.stdout.strip() == "true" or "rootless" in out.stdout
    return False


def runner(image, apptainer_image, binds=(), env=()):
    """Command prefix that runs a program inside a container image.

    image is the image for docker, apptainer_image the one for apptainer. The
    results folder is mounted at the same path, so the commands use host paths.
    Every job gets its own TMPDIR ($tmp, created by the shell line of the rule):
    tools such as iso2mesh write intermediate files with fixed names there.
    """
    c = config["container"]
    engine = c["engine"]
    binds = [(RESULTS_DIR, RESULTS_DIR), *binds]
    env = [("TMPDIR", '"$tmp"'), *env]
    extra = c.get("extra_args") or ""
    if engine == "none":
        return "env " + " ".join(f"{k}={v}" for k, v in env)
    if engine == "docker":
        user = c.get("user", "host")
        if user == "host" and docker_is_rootless():
            # container root is the calling user; files written are theirs
            user_flag = ""
        elif user == "host":
            # files written in the container belong to the calling user
            user_flag = "--user $(id -u):$(id -g)"
            env.append(("HOME", '"$tmp"'))
        elif user == "root":
            user_flag = ""
        else:
            user_flag = f"--user {shlex.quote(str(user))}"
            env.append(("HOME", '"$tmp"'))
        vols = " ".join(f"-v {shlex.quote(h)}:{shlex.quote(k)}" for h, k in binds)
        envs = " ".join(f"-e {k}={v}" for k, v in env)
        return (f'docker run --rm {user_flag} {vols} -v "$tmp":"$tmp" {envs} '
                f"{extra} {image}")
    if engine == "apptainer":
        vols = " ".join(f"--bind {shlex.quote(h)}:{shlex.quote(k)}" for h, k in binds)
        envs = " ".join(f"--env {k}={v}" for k, v in env)
        return (f'apptainer exec {vols} --bind "$tmp":"$tmp" {envs} {extra} '
                f"{apptainer_image}")
    raise ValueError(f"container engine must be docker, apptainer or none: {engine!r}")


def mriseg_shell(binds=(), env=()):
    """Shell line that runs params.cmd (one MATLAB statement) in the image.

    The pipeline functions skip their work when an output file exists; Snakemake
    deletes the outputs of a job before it runs it. The MATLAB Runtime cache goes
    to the job's temp folder, so that parallel jobs don't share it.
    """
    c = config["container"]
    env = [("MCR_CACHE_ROOT", '"$tmp/mcr"'), *env]
    return (
        'tmp=$(mktemp -d "${{TMPDIR:-/tmp}}/mriseg.XXXXXX"); '
        "trap 'rm -rf \"$tmp\"' EXIT; "
        f"{runner(c['image'], c['apptainer_image'], binds, env)} "
        'mriseg "{params.cmd}" > {log} 2>&1'
    )


def matlab_str(path):
    return "'" + str(path).replace("'", "''") + "'"


def spm_tpm(sample):
    """MATLAB expression of the tissue probability map and its host folder."""
    choice = SAMPLES[sample]["spm"].get("tpm") or config["spm_tpm"]
    if choice == "eTPM":
        return "fullfile(pwd, 'Huang_et_al_2013', 'eTPM.nii')", None
    if choice == "TPM":
        return "fullfile(spm('Dir'), 'tpm', 'TPM.nii')", None
    path = config_path(choice)
    return matlab_str(path), os.path.dirname(path)


def spm_tpm_binds():
    folders = {spm_tpm(s)[1] for s in SPM_SAMPLES} - {None}
    return [(f, f) for f in sorted(folders)]


THREADS = int(config["resources"]["threads"])
MEM_MB = int(config["resources"]["mem_mb"])


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------
def segmentation_dir(sample="{sample}"):
    """Folder that every backend writes, on the grid of the prepared T1."""
    return f"{RESULTS_DIR}/{sample}/segmentation"


def segmentation_files(sample="{sample}"):
    """The files of the segmentation folder that the cedalion rules read."""
    d = segmentation_dir(sample)
    return [f"{d}/mask_{t}.nii" for t in TISSUES] + [
        f"{d}/mask_scalp.obj",
        f"{d}/mask_brain.obj",
        f"{d}/cortex_inflated.obj",
        f"{d}/parcels.json",
        f"{d}/y_{sample}.nii",
        f"{d}/iy_{sample}.nii",
        f"{d}/segmentation.json",
    ]


# backend -> function of the sample: files built beside the segmentation folder
EXTRA_TARGETS = {}


def segmentation_targets(sample):
    extra = EXTRA_TARGETS.get(SAMPLES[sample]["backend"])
    return segmentation_files(sample) + (extra(sample) if extra else [])


def headmodel_targets(sample):
    return [f"{RESULTS_DIR}/{sample}/headmodel/headmodel_manifest.json"]


# ---------------------------------------------------------------------------
# Input and params functions of the rules
# ---------------------------------------------------------------------------
def prepare_params(wc):
    return SAMPLES[wc.sample]["prepare"]


def spm_with_t2(samples_with_t2):
    return sample_regex(
        [s for s in SPM_SAMPLES if has_t2(s) == samples_with_t2])


def matlab_cell(*paths):
    return "{" + ", ".join(matlab_str(p) for p in paths) + "}"


def spm_segment_cmd(wc, input):
    t2 = matlab_str(input.t2[0]) if input.t2 else "[]"
    return (
        f"check_segmentation('input', {matlab_str(input.img)}); "
        f"start_seg({matlab_str(input.img)}, {t2}, {spm_tpm(wc.sample)[0]}, false); "
        f"check_segmentation('classes', {matlab_str(input.img)})"
    )


def fiducials_file(wc):
    """The sample's fiducials file; none for the keyword estimate."""
    fiducials = SAMPLES[wc.sample]["fiducials"]
    return [] if fiducials == "estimate" else fiducials
