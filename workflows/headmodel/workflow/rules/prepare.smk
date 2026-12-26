# Staging and host-side preparation (numpy, nibabel), the same for every backend.
# The prepared T1 <results_dir>/<sample>/<sample>.nii is the input of the backend
# and fixes the grid of the segmentation folder.

HOST_ENV = "../envs/host.yaml"


rule stage_t1:
    """Copy (or gunzip) an input image; the original is only read, its SHA256 checked."""
    input:
        lambda wc: input_path(SAMPLES[wc.sample]["t1"]),
    output:
        temp(f"{SAMPLE_DIR}/input/t1.nii"),
    log:
        f"{LOG_DIR}/stage_t1.log",
    params:
        sha256=lambda wc: SAMPLES[wc.sample].get("t1_sha256"),
    conda:
        HOST_ENV
    script:
        "../scripts/stage_image.py"


use rule stage_t1 as stage_t2 with:
    input:
        lambda wc: input_path(SAMPLES[wc.sample]["t2"]),
    output:
        temp(f"{SAMPLE_DIR}/input/t2.nii"),
    log:
        f"{LOG_DIR}/stage_t2.log",
    params:
        sha256=lambda wc: SAMPLES[wc.sample].get("t2_sha256"),


rule prepare:
    """Resample (block mean) and erase regions of the T1; a copy without switches."""
    input:
        t1=f"{SAMPLE_DIR}/input/t1.nii",
    output:
        t1=f"{RESULTS_DIR}/{{sample}}/{{sample}}.nii",
    log:
        f"{LOG_DIR}/prepare.log",
    params:
        resample_mm=lambda wc: prepare_params(wc).get("resample_mm"),
        erase=lambda wc: prepare_params(wc).get("erase"),
    wildcard_constraints:
        sample=sample_regex([s for s in SAMPLES if not has_t2(s)]),
    conda:
        HOST_ENV
    script:
        "../scripts/prepare_images.py"


use rule prepare as prepare_with_t2 with:
    input:
        t1=f"{SAMPLE_DIR}/input/t1.nii",
        t2=f"{SAMPLE_DIR}/input/t2.nii",
    output:
        t1=f"{RESULTS_DIR}/{{sample}}/{{sample}}.nii",
        t2=f"{RESULTS_DIR}/{{sample}}/T2_{{sample}}.nii",
    wildcard_constraints:
        sample=sample_regex([s for s in SAMPLES if has_t2(s)]),
