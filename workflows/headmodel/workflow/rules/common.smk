# Samples, paths and the container runner of the head model workflow.
# Imports nothing from cedalion: the segmentation target runs with Snakemake,
# nibabel and a container engine only.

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
# of config/config.yaml and config/samples.yaml) start in workflows/headmodel;
# workflow.source_path finds them also when another workflow imports this one as
# a module, from a local folder or from GitHub. It resolves relative to the file
# that calls it, so it is only called in this file.
def shipped_file(path):
    """Local path of a file of workflows/headmodel, e.g. config/config.yaml."""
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


def load_samples(fname):
    """The sample sheet, validated, with the defaults of config filled in.

    The schema checks names, keys and types. Checked here: the SHA256 digests,
    because YAML reads an unquoted digest of digits as a number and the schema
    message would not say to quote it, and atra, which needs config atra_home.
    The files fiducials and tpm become absolute paths: in the shipped sheet
    relative to workflows/headmodel, else to the working directory.
    """
    with open(fname) as fin:
        sheet = yaml.safe_load(fin) or {}
    validate(sheet, "../schemas/samples.schema.yaml")
    samples = sheet["samples"]
    shipped = fname == shipped_file("config/samples.yaml")
    resolve = shipped_file if shipped else config_path
    for name, sample in samples.items():
        if sample.get("fiducials"):
            sample["fiducials"] = resolve(sample["fiducials"])
        if sample.get("tpm") not in (None, "eTPM", "TPM"):
            sample["tpm"] = resolve(sample["tpm"])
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
        sample.setdefault("mni_from", config["mni_from"])
        sample.setdefault("ras_crs", config["ras_crs"])
        if sample["prepare"].get("atra") and not config.get("atra_home"):
            raise ValueError(f"sample {name}: prepare atra needs config atra_home")
    return samples


SAMPLES = load_samples(config_path(config["samples"]))

RESULTS_DIR = Path(os.path.abspath(config["results_dir"])).as_posix()
SAMPLE_DIR = f"{RESULTS_DIR}/{{sample}}"
LOG_DIR = f"{RESULTS_DIR}/logs/{{sample}}"


def has_t2(sample):
    return bool(SAMPLES[sample].get("t2"))


def base(sample):
    """File name stem of the image MATLAB segments.

    The prepared T1 is <sample>.nii; background removal appends _head, ATRA _RAS,
    as the pipeline names its outputs. The T2 is T2_<base>.nii at every stage.
    """
    prepare = SAMPLES[sample]["prepare"]
    stem = sample
    if prepare.get("background_removal"):
        stem += "_head"
    if prepare.get("atra"):
        stem += "_RAS"
    return stem


def image(sample):
    return f"{RESULTS_DIR}/{sample}/{base(sample)}.nii"


def t2_image(sample):
    return f"{RESULTS_DIR}/{sample}/T2_{base(sample)}.nii"


def sample_regex(names):
    """Wildcard constraint matching exactly the given samples (nothing if empty)."""
    return "|".join(re.escape(n) for n in names) if names else "(?!)"


def image_stems(names):
    """Every file name stem an image of the given samples can have."""
    return [f"{n}{head}{ras}" for n in names for head in ("", "_head")
            for ras in ("", "_RAS")]


wildcard_constraints:
    sample=sample_regex(SAMPLES),
    base=sample_regex(image_stems(SAMPLES)),


# ---------------------------------------------------------------------------
# Container runner
# ---------------------------------------------------------------------------
@functools.cache
def docker_is_rootless():
    """Whether `docker` is rootless Podman or rootless Docker.

    There, root in the container is the calling user on the host, and any
    other uid in the container is an unprivileged subordinate uid that cannot
    use the user's files (e.g. the 0700 temp folder of mriseg_shell).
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


def runner(binds=(), env=()):
    """Command prefix that runs a program inside the MRIsegmentation image.

    The results folder is mounted at the same path, so the MATLAB statements use
    host paths. Every job gets its own TMPDIR ($tmp, created by mriseg_shell):
    iso2mesh writes intermediate files with fixed names to the temp folder. The
    MATLAB Runtime cache goes there too, so that parallel jobs don't share it.
    """
    c = config["container"]
    engine = c["engine"]
    binds = [(RESULTS_DIR, RESULTS_DIR), *binds]
    env = [("TMPDIR", '"$tmp"'), ("MCR_CACHE_ROOT", '"$tmp/mcr"'), *env]
    extra = c.get("extra_args") or ""
    if engine == "none":
        return "env " + " ".join(f"{k}={v}" for k, v in env)
    if engine == "docker":
        user = c.get("user", "host")
        if user == "host" and docker_is_rootless():
            # container root is the calling user; files written are theirs
            user_flag = ""
        elif user == "host":
            # files written by MATLAB belong to the calling user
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
                f"{extra} {c['image']}")
    if engine == "apptainer":
        vols = " ".join(f"--bind {shlex.quote(h)}:{shlex.quote(k)}" for h, k in binds)
        envs = " ".join(f"--env {k}={v}" for k, v in env)
        return (f'apptainer exec {vols} --bind "$tmp":"$tmp" {envs} {extra} '
                f"{c['apptainer_image']}")
    raise ValueError(f"container engine must be docker, apptainer or none: {engine!r}")


def mriseg_shell(binds=(), env=()):
    """Shell line that runs params.cmd (one MATLAB statement) in the image.

    The pipeline functions skip their work when an output file exists; Snakemake
    deletes the outputs of a job before it runs it.
    """
    return (
        'tmp=$(mktemp -d "${{TMPDIR:-/tmp}}/mriseg.XXXXXX"); '
        "trap 'rm -rf \"$tmp\"' EXIT; "
        f'{runner(binds, env)} mriseg "{{params.cmd}}" > {{log}} 2>&1'
    )


def matlab_str(path):
    return "'" + str(path).replace("'", "''") + "'"


def tpm(sample):
    """MATLAB expression of the tissue probability map and its host folder."""
    choice = SAMPLES[sample].get("tpm") or config["spm_tpm"]
    if choice == "eTPM":
        return "fullfile(pwd, 'Huang_et_al_2013', 'eTPM.nii')", None
    if choice == "TPM":
        return "fullfile(spm('Dir'), 'tpm', 'TPM.nii')", None
    path = config_path(choice)
    return matlab_str(path), os.path.dirname(path)


def tpm_binds():
    folders = {tpm(s)[1] for s in SAMPLES} - {None}
    return [(f, f) for f in sorted(folders)]


ATLAS_DIR = "fullfile(pwd, 'Schaefer2018_Parcellations')"
ATLAS = "Schaefer17_600"
LABELMAPS = [f"fsaverage6.{h}.{ATLAS}.labelmap.json" for h in ("L", "R")]
CAT12 = "fullfile(pwd, 'fieldtrip', 'external', 'spm12', 'toolbox', 'cat12')"

SCALP_VERTICES = int(config["num_vertices"])
CORTEX_VERTICES = int(config["cortex_vertices"])
MAX_VOXEL_VOLUME = config["maxvoxelvolume"]
MAX_VOXEL_VOLUME = (str(int(MAX_VOXEL_VOLUME)) if float(MAX_VOXEL_VOLUME).is_integer()
                    else str(MAX_VOXEL_VOLUME))

THREADS = int(config["resources"]["threads"])
MEM_MB = int(config["resources"]["mem_mb"])


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------
def masks(sample):
    return [f"{RESULTS_DIR}/{sample}/mask_{t}.nii" for t in TISSUES]


def segmentation_targets(sample):
    d = f"{RESULTS_DIR}/{sample}"
    targets = masks(sample) + [
        f"{d}/mask_scalp.obj",
        f"{d}/mask_brain.obj",
        f"{d}/parcels.json",
        f"{d}/y_{base(sample)}.nii",
        f"{d}/iy_{base(sample)}.nii",
        *[f"{d}/{name}" for name in LABELMAPS],
    ]
    if flag(config["volume_meshes"]):
        targets.append(f"{d}/mesh6_maxvox{MAX_VOXEL_VOLUME}.msh")
    if flag(config["inflate"]):
        targets.append(f"{d}/cortex_inflated.obj")
    return targets


def headmodel_targets(sample):
    return [
        f"{RESULTS_DIR}/{sample}/headmodel/headmodel_manifest.json",
        f"{RESULTS_DIR}/{sample}/qc/qc.json",
    ]


# ---------------------------------------------------------------------------
# Input and params functions of the rules
# ---------------------------------------------------------------------------
def prepare_params(wc):
    return SAMPLES[wc.sample]["prepare"]


def with_t2(samples_with_t2):
    return sample_regex(
        [s for s in SAMPLES if has_t2(s) == samples_with_t2])


def cell(*paths):
    return "{" + ", ".join(matlab_str(p) for p in paths) + "}"


def spm_segment_cmd(wc, input):
    t2 = matlab_str(input.t2[0]) if input.t2 else "[]"
    return (
        f"check_segmentation('input', {matlab_str(input.img)}); "
        f"start_seg({matlab_str(input.img)}, {t2}, {tpm(wc.sample)[0]}, false)"
    )


def fiducial_inputs(wc):
    """Fiducials from the sample's file, else MNI152 fiducials through SPM's y_."""
    fiducials = SAMPLES[wc.sample].get("fiducials")
    if fiducials:
        return {"fiducials": fiducials,
                "fiducials_mni152": [], "mni152_to_native": []}
    return {
        "fiducials": [],
        "fiducials_mni152": config_path(config["fiducials_mni152"]),
        "mni152_to_native": f"{RESULTS_DIR}/{wc.sample}/y_{base(wc.sample)}.nii",
    }
