# SPM backend: the MATLAB steps of start_segmentation_cedalion.m (MRIsegmentation
# v1.3.0), one statement per rule, for the samples with backend spm. Intermediate
# files stay in <results_dir>/<sample>/; spm_export writes the segmentation folder.
# The helper functions of these rules are in common.smk.

SPM_SAMPLE_REGEX = sample_regex(SPM_SAMPLES)


wildcard_constraints:
    base=sample_regex(spm_image_stems(SPM_SAMPLES)),


ATLAS_DIR = "fullfile(pwd, 'Schaefer2018_Parcellations')"
ATLAS = config["atlas"]
BRAIN_SURFACE = config["brain_surface"]
CAT12 = "fullfile(pwd, 'fieldtrip', 'external', 'spm12', 'toolbox', 'cat12')"

SCALP_VERTICES = int(config["num_scalp_vertices"])
CORTEX_VERTICES = int(config["cortex_vertices"])
MAX_VOXEL_VOLUME = config["spm"]["maxvoxelvolume"]
MAX_VOXEL_VOLUME = (str(int(MAX_VOXEL_VOLUME)) if float(MAX_VOXEL_VOLUME).is_integer()
                    else str(MAX_VOXEL_VOLUME))

# the volume mesh, if config spm: volume_meshes is true
EXTRA_TARGETS["spm"] = lambda sample: (
    [f"{RESULTS_DIR}/{sample}/mesh6_maxvox{MAX_VOXEL_VOLUME}.msh"]
    if flag(config["spm"]["volume_meshes"]) else []
)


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
        cmd=lambda wc, input: f"remove_background({matlab_cell(input.t1)})",
    wildcard_constraints:
        sample=spm_with_t2(False),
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
        cmd=lambda wc, input: f"remove_background({matlab_cell(input.t1, input.t2)})",
    wildcard_constraints:
        sample=spm_with_t2(True),


ATRA_HOME = config["spm"].get("atra_home") or ""
ATRA_BINDS = [(os.path.abspath(ATRA_HOME), os.path.abspath(ATRA_HOME))] if ATRA_HOME else []
ATRA_ENV = [("ARTHOME", shlex.quote(os.path.abspath(ATRA_HOME)))] if ATRA_HOME else []


rule atra:
    """ACPC alignment with ATRA (not in the image: mounted from config spm: atra_home)."""
    input:
        t1=f"{SAMPLE_DIR}/{{base}}.nii",
    output:
        t1=f"{SAMPLE_DIR}/{{base}}_RAS.nii",
    log:
        f"{LOG_DIR}/atra_{{base}}.log",
    params:
        cmd=lambda wc, input: f"preprocessing({matlab_cell(input.t1)})",
    wildcard_constraints:
        sample=spm_with_t2(False),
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
        cmd=lambda wc, input: f"preprocessing({matlab_cell(input.t1, input.t2)})",
    wildcard_constraints:
        sample=spm_with_t2(True),


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------
SPM_CLASSES = [f"{SAMPLE_DIR}/c{i}{{base}}.nii" for i in range(1, 7)]


rule spm_segment:
    """SPM12 unified segmentation with the configured TPM (eTPM by default)."""
    input:
        img=f"{SAMPLE_DIR}/{{base}}.nii",
        t2=lambda wc: [spm_t2_image(wc.sample)] if has_t2(wc.sample) else [],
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
        tpm=lambda wc: spm_tpm(wc.sample)[0],
    wildcard_constraints:
        sample=SPM_SAMPLE_REGEX,
    threads: THREADS
    resources:
        mem_mb=MEM_MB,
    shell:
        mriseg_shell(spm_tpm_binds())


rule tissue_masks:
    """Andy's tools: binary tissue masks from the SPM classes, then their check."""
    input:
        lambda wc: [p.format(sample=wc.sample, base=spm_base(wc.sample))
                    for p in SPM_CLASSES],
    output:
        [f"{SAMPLE_DIR}/mask_{t}.nii" for t in TISSUES],
    log:
        f"{LOG_DIR}/tissue_masks.log",
    params:
        cmd=lambda wc: (
            f"mysegment({matlab_str(f'{RESULTS_DIR}/{wc.sample}')}, "
            f"{matlab_str(spm_base(wc.sample))}, true); "
            f"check_segmentation('masks', {matlab_str(f'{RESULTS_DIR}/{wc.sample}')})"
        ),
    wildcard_constraints:
        sample=SPM_SAMPLE_REGEX,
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
        img=lambda wc: spm_image(wc.sample),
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
    wildcard_constraints:
        sample=SPM_SAMPLE_REGEX,
    threads: THREADS
    resources:
        mem_mb=MEM_MB,
    shell:
        mriseg_shell()


rule volume_meshes:
    """iso2mesh tetrahedral mesh with tissue labels (NIRFASTer), and its neck variant."""
    input:
        img=lambda wc: spm_image(wc.sample),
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
    wildcard_constraints:
        sample=SPM_SAMPLE_REGEX,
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
    wildcard_constraints:
        sample=SPM_SAMPLE_REGEX,
    threads: THREADS
    resources:
        mem_mb=MEM_MB,
    shell:
        mriseg_shell()


rule parcellation:
    """Parcels of config atlas on the CAT12 surface brain_surface; inflated cortex."""
    input:
        img=lambda wc: spm_image(wc.sample),
        surfaces=lambda wc: [p.format(sample=wc.sample, base=spm_base(wc.sample))
                             for p in CAT_SURFACES],
    output:
        brain=f"{SAMPLE_DIR}/mask_brain.obj",
        inflated=f"{SAMPLE_DIR}/cortex_inflated.obj",
        parcels=f"{SAMPLE_DIR}/parcels.json",
    log:
        f"{LOG_DIR}/parcellation.log",
    params:
        # recorded by Snakemake (cmd is not, it reads input), so a new value reruns
        cortex_vertices=CORTEX_VERTICES,
        atlas=ATLAS,
        brain_surface=BRAIN_SURFACE,
        cmd=lambda wc, input: (
            f"label_subject_and_write_json({matlab_str(input.img)}, {ATLAS_DIR}, "
            f"{CORTEX_VERTICES}, [], struct('brain_surface', {matlab_str(BRAIN_SURFACE)}))"
        ),
    wildcard_constraints:
        sample=SPM_SAMPLE_REGEX,
    threads: THREADS
    resources:
        mem_mb=MEM_MB,
    shell:
        mriseg_shell()


# ---------------------------------------------------------------------------
# Segmentation folder
# ---------------------------------------------------------------------------
rule spm_export:
    """Segmentation folder on the grid of the prepared T1, with segmentation.json.

    export_segmentation crops what remove_background padded and clips the scalp
    to the volume of the prepared T1.
    """
    input:
        t1=f"{SAMPLE_DIR}/{{sample}}.nii",
        img=lambda wc: spm_image(wc.sample),
        masks=[f"{SAMPLE_DIR}/mask_{t}.nii" for t in TISSUES],
        scalp=f"{SAMPLE_DIR}/mask_scalp.obj",
        brain=f"{SAMPLE_DIR}/mask_brain.obj",
        inflated=f"{SAMPLE_DIR}/cortex_inflated.obj",
        parcels=f"{SAMPLE_DIR}/parcels.json",
        warp=lambda wc: f"{RESULTS_DIR}/{wc.sample}/y_{spm_base(wc.sample)}.nii",
        invwarp=lambda wc: f"{RESULTS_DIR}/{wc.sample}/iy_{spm_base(wc.sample)}.nii",
    output:
        segmentation_files(),
    log:
        f"{LOG_DIR}/spm_export.log",
    params:
        cmd=lambda wc, input: (
            f"export_segmentation({matlab_str(input.t1)}, {matlab_str(input.img)}, "
            f"{matlab_str(segmentation_dir(wc.sample))})"
        ),
    wildcard_constraints:
        sample=SPM_SAMPLE_REGEX,
    threads: THREADS
    resources:
        mem_mb=MEM_MB,
    shell:
        mriseg_shell()
