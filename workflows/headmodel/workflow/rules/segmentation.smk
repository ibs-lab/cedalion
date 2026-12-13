# Image rules: staging, preparation and the MATLAB steps of
# start_segmentation_cedalion.m (MRIsegmentation v1.2), one statement per rule.


# ---------------------------------------------------------------------------
# Staging and host-side preparation (numpy, nibabel)
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Optional image-side preparation: background removal and ATRA (both off by
# default). Both write <name>_head / <name>_RAS beside each input image.
# ---------------------------------------------------------------------------
rule remove_background:
    input:
        t1=f"{SAMPLE_DIR}/{{base}}.nii",
    output:
        t1=f"{SAMPLE_DIR}/{{base}}_head.nii",
    log:
        f"{LOG_DIR}/remove_background_{{base}}.log",
    params:
        cmd=lambda wc, input: f"remove_background({cell(input.t1)})",
    wildcard_constraints:
        sample=with_t2(False),
    threads: THREADS
    resources:
        mem_mb=MEM_MB,
    shell:
        mriseg_shell()


use rule remove_background as remove_background_with_t2 with:
    input:
        t1=f"{SAMPLE_DIR}/{{base}}.nii",
        t2=f"{SAMPLE_DIR}/T2_{{base}}.nii",
    output:
        t1=f"{SAMPLE_DIR}/{{base}}_head.nii",
        t2=f"{SAMPLE_DIR}/T2_{{base}}_head.nii",
    params:
        cmd=lambda wc, input: f"remove_background({cell(input.t1, input.t2)})",
    wildcard_constraints:
        sample=with_t2(True),


ATRA_HOME = config.get("atra_home") or ""
ATRA_BINDS = [(os.path.abspath(ATRA_HOME), os.path.abspath(ATRA_HOME))] if ATRA_HOME else []
ATRA_ENV = [("ARTHOME", shlex.quote(os.path.abspath(ATRA_HOME)))] if ATRA_HOME else []


rule atra:
    """ACPC alignment with ATRA (not in the image: mounted from config atra_home)."""
    input:
        t1=f"{SAMPLE_DIR}/{{base}}.nii",
    output:
        t1=f"{SAMPLE_DIR}/{{base}}_RAS.nii",
    log:
        f"{LOG_DIR}/atra_{{base}}.log",
    params:
        cmd=lambda wc, input: f"preprocessing({cell(input.t1)})",
    wildcard_constraints:
        sample=with_t2(False),
    threads: THREADS
    resources:
        mem_mb=MEM_MB,
    shell:
        mriseg_shell(ATRA_BINDS, ATRA_ENV)


use rule atra as atra_with_t2 with:
    input:
        t1=f"{SAMPLE_DIR}/{{base}}.nii",
        t2=f"{SAMPLE_DIR}/T2_{{base}}.nii",
    output:
        t1=f"{SAMPLE_DIR}/{{base}}_RAS.nii",
        t2=f"{SAMPLE_DIR}/T2_{{base}}_RAS.nii",
    params:
        cmd=lambda wc, input: f"preprocessing({cell(input.t1, input.t2)})",
    wildcard_constraints:
        sample=with_t2(True),


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------
SPM_CLASSES = [f"{SAMPLE_DIR}/c{i}{{base}}.nii" for i in range(1, 7)]


rule spm_segment:
    """SPM12 unified segmentation with the configured TPM (eTPM by default)."""
    input:
        img=f"{SAMPLE_DIR}/{{base}}.nii",
        t2=lambda wc: [t2_image(wc.sample)] if has_t2(wc.sample) else [],
    output:
        SPM_CLASSES,
        seg8=f"{SAMPLE_DIR}/{{base}}_seg8.mat",
        warp=f"{SAMPLE_DIR}/y_{{base}}.nii",
        invwarp=f"{SAMPLE_DIR}/iy_{{base}}.nii",
    log:
        f"{LOG_DIR}/spm_segment_{{base}}.log",
    params:
        cmd=spm_segment_cmd,
        # recorded by Snakemake (cmd is not, it reads input), so a new TPM reruns
        tpm=lambda wc: tpm(wc.sample)[0],
    threads: THREADS
    resources:
        mem_mb=MEM_MB,
    shell:
        mriseg_shell(tpm_binds())


rule tissue_masks:
    """Andy's tools: binary tissue masks from the SPM classes, then their check."""
    input:
        lambda wc: [p.format(sample=wc.sample, base=base(wc.sample))
                    for p in SPM_CLASSES],
    output:
        [f"{SAMPLE_DIR}/mask_{t}.nii" for t in TISSUES],
    log:
        f"{LOG_DIR}/tissue_masks.log",
    params:
        cmd=lambda wc: (
            f"mysegment({matlab_str(f'{RESULTS_DIR}/{wc.sample}')}, "
            f"{matlab_str(base(wc.sample))}, true); "
            f"check_segmentation('masks', {matlab_str(f'{RESULTS_DIR}/{wc.sample}')})"
        ),
    threads: THREADS
    resources:
        mem_mb=MEM_MB,
    shell:
        mriseg_shell()


# ---------------------------------------------------------------------------
# Meshes
# ---------------------------------------------------------------------------
rule surface_meshes:
    """iso2mesh surfaces with checks and repairs; mask_scalp.obj for cedalion."""
    input:
        img=lambda wc: image(wc.sample),
        masks=[f"{SAMPLE_DIR}/mask_{t}.nii" for t in TISSUES],
    output:
        f"{SAMPLE_DIR}/segmentedmri.mat",
        f"{SAMPLE_DIR}/bnd4_{SCALP_VERTICES}.mat",
        f"{SAMPLE_DIR}/bnd4_{SCALP_VERTICES}_corrected.mat",
        f"{SAMPLE_DIR}/bnd4_{SCALP_VERTICES}_corrected_scalp.tri",
        f"{SAMPLE_DIR}/mask_scalp{SCALP_VERTICES}.stl",
        f"{SAMPLE_DIR}/mask_scalp{SCALP_VERTICES}_smoothed.stl",
        f"{SAMPLE_DIR}/mask_brain{SCALP_VERTICES}.stl",
        scalp=f"{SAMPLE_DIR}/mask_scalp.obj",
    log:
        f"{LOG_DIR}/surface_meshes.log",
    params:
        cmd=lambda wc, input: (
            f"create_surface_meshes_cedalion({matlab_str(input.img)}, {SCALP_VERTICES})"
        ),
    threads: THREADS
    resources:
        mem_mb=MEM_MB,
    shell:
        mriseg_shell()


rule volume_meshes:
    """iso2mesh tetrahedral mesh with tissue labels (NIRFASTer), and its neck variant."""
    input:
        img=lambda wc: image(wc.sample),
        masks=[f"{SAMPLE_DIR}/mask_{t}.nii" for t in TISSUES],
    output:
        f"{SAMPLE_DIR}/segmentedmri_hartmut.mat",
        f"{SAMPLE_DIR}/mesh6_maxvox{MAX_VOXEL_VOLUME}.mat",
        f"{SAMPLE_DIR}/mesh6_maxvox{MAX_VOXEL_VOLUME}.msh",
        f"{SAMPLE_DIR}/mesh6_maxvox{MAX_VOXEL_VOLUME}_hartmut.mat",
        f"{SAMPLE_DIR}/mesh6_maxvox{MAX_VOXEL_VOLUME}_hartmut.msh",
    log:
        f"{LOG_DIR}/volume_meshes.log",
    params:
        cmd=lambda wc, input: f"create_volume_meshes({matlab_str(input.img)}, {MAX_VOXEL_VOLUME})",
    threads: THREADS
    resources:
        mem_mb=MEM_MB,
    shell:
        mriseg_shell()


# ---------------------------------------------------------------------------
# CAT12 cortex and Schaefer parcels
# ---------------------------------------------------------------------------
CAT_SURFACES = [
    f"{SAMPLE_DIR}/surf/{h}.{s}.{{base}}.gii"
    for h in ("lh", "rh")
    for s in ("central", "pial", "white", "sphere", "sphere.reg")
]


rule cat12:
    """CAT12 segmentation and cortical surfaces, options as start_segmentation_cedalion."""
    input:
        img=f"{SAMPLE_DIR}/{{base}}.nii",
    output:
        CAT_SURFACES,
        report=f"{SAMPLE_DIR}/report/cat_{{base}}.mat",
    log:
        f"{LOG_DIR}/cat12_{{base}}.log",
    params:
        cmd=lambda wc, input: (
            f"cat12_path = {CAT12}; "
            f"start_cat({matlab_str(input.img)}, "
            "fullfile(cat12_path, 'atlases_surfaces', 'lh.aparc_DK40.freesurfer.annot'), "
            "fullfile(cat12_path, 'templates_MNI152NLin2009cAsym', 'Template_1_Dartel.nii'))"
        ),
    threads: THREADS
    resources:
        mem_mb=MEM_MB,
    shell:
        mriseg_shell()


rule parcellation:
    """Schaefer parcels on the CAT12 cortex at cortex_vertices vertices.

    Also copies the atlas labelmaps out of the image: the Python steps take the
    parcel colors and the full parcel list from them.
    """
    input:
        img=lambda wc: image(wc.sample),
        surfaces=lambda wc: [p.format(sample=wc.sample, base=base(wc.sample))
                             for p in CAT_SURFACES],
    output:
        brain=f"{SAMPLE_DIR}/mask_brain.obj",
        parcels=f"{SAMPLE_DIR}/parcels.json",
        labelmaps=[f"{SAMPLE_DIR}/{name}" for name in LABELMAPS],
    log:
        f"{LOG_DIR}/parcellation.log",
    params:
        # recorded by Snakemake (cmd is not, it reads input), so a new count reruns
        cortex_vertices=CORTEX_VERTICES,
        cmd=lambda wc, input: (
            f"label_subject_and_write_json({matlab_str(input.img)}, {ATLAS_DIR}, {CORTEX_VERTICES}); "
            + " ".join(
                f"copyfile(fullfile({ATLAS_DIR}, '{name}'), "
                f"{matlab_str(f'{RESULTS_DIR}/{wc.sample}')});"
                for name in LABELMAPS
            )
        ),
    threads: THREADS
    resources:
        mem_mb=MEM_MB,
    shell:
        mriseg_shell()


# ---------------------------------------------------------------------------
# Inflated cortex: split per hemisphere (host), spm_mesh_inflate (image), join
# ---------------------------------------------------------------------------
rule inflate_split:
    input:
        brain_obj=f"{SAMPLE_DIR}/mask_brain.obj",
        parcels=f"{SAMPLE_DIR}/parcels.json",
        reference=f"{SAMPLE_DIR}/mask_gray.nii",
    output:
        lh=f"{SAMPLE_DIR}/inflate/lh.brain.gii",
        rh=f"{SAMPLE_DIR}/inflate/rh.brain.gii",
        split=f"{SAMPLE_DIR}/inflate/split.json",
    log:
        f"{LOG_DIR}/inflate_split.log",
    conda:
        HOST_ENV
    script:
        "../scripts/inflate_surfaces.py"


rule inflate:
    """spm_mesh_inflate per hemisphere; keeps vertex count and order."""
    input:
        lh=f"{SAMPLE_DIR}/inflate/lh.brain.gii",
        rh=f"{SAMPLE_DIR}/inflate/rh.brain.gii",
    output:
        lh=f"{SAMPLE_DIR}/inflate/lh.inflated.gii",
        rh=f"{SAMPLE_DIR}/inflate/rh.inflated.gii",
    log:
        f"{LOG_DIR}/inflate.log",
    params:
        cmd=lambda wc, input, output: " ".join(
            f"g = spm_mesh_inflate(gifti({matlab_str(i)})); save(g, {matlab_str(o)});"
            for i, o in ((input.lh, output.lh), (input.rh, output.rh))
        ),
    threads: THREADS
    resources:
        mem_mb=MEM_MB,
    shell:
        mriseg_shell()


rule inflate_join:
    input:
        lh=f"{SAMPLE_DIR}/inflate/lh.inflated.gii",
        rh=f"{SAMPLE_DIR}/inflate/rh.inflated.gii",
        split=f"{SAMPLE_DIR}/inflate/split.json",
    output:
        inflated=f"{SAMPLE_DIR}/cortex_inflated.obj",
    log:
        f"{LOG_DIR}/inflate_join.log",
    conda:
        HOST_ENV
    script:
        "../scripts/inflate_surfaces.py"
