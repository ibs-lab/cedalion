# FreeSurfer backend: the rules of MRIsegmentation-FreeSurfer v0.2.0 for the samples
# with backend freesurfer. FreeSurfer programs run in the FreeSurfer image, the
# Python steps in the package image. Intermediate files go to
# <results_dir>/<sample>/freesurfer/, files shared by all samples to
# <results_dir>/freesurfer/. The helper functions and paths are in common.smk.

FS_SAMPLE_REGEX = sample_regex(FREESURFER_SAMPLES)

# the labeled volume on the grid of the masks and its color table
EXTRA_TARGETS["freesurfer"] = lambda sample: [
    f"{segmentation_dir(sample)}/parcellation_{FS_ATLAS}.nii",
    f"{segmentation_dir(sample)}/parcellation_{FS_ATLAS}_lut.txt",
]


rule fs_version_check:
    """FreeSurfer image: stop unless it is FreeSurfer 8.2.0 or later (8.1.0 ignores
    run_samseg --atlas); writes the build stamp."""
    output:
        FS_VERSION_FILE,
    log:
        f"{FS_SHARED_DIR}/logs/fs_version_check.log",
    shell:
        freesurfer_shell(
            "freesurfer",
            r'stamp=$(cat "$FREESURFER_HOME/build-stamp.txt"); '
            r'version=$(echo "$stamp" | grep -oE "[0-9]+\.[0-9]+\.[0-9]+" | head -n 1); '
            r'lowest=$(printf "%s\n%s\n" 8.2.0 "$version" | sort -V | head -n 1); '
            r'if [ -z "$version" ] || [ "$lowest" != 8.2.0 ]; then '
            r'echo "FreeSurfer $version ($stamp): this workflow needs 8.2.0 or later'
            r' (8.1.0 ignores run_samseg --atlas)."; exit 1; fi; '
            r'echo "$stamp" > {output}',
        ) + " || (cat {log} >&2; exit 1)"


rule fs_recon_all:
    """FreeSurfer image: recon-all on the prepared T1 (with a T2: -T2 -T2pial).

    Without a subject directory, recon-all starts from the T1 and the SHA256 of the
    T1 (and T2) go to scripts/headmodel_input_sha256.txt in the new directory. A
    subject directory whose record differs from the prepared images stops the job.
    Otherwise a finished one (scripts/recon-all.done) is used as it is and an
    unfinished one is resumed, also one without a record (e.g. copied there), whose
    input the log says is unchecked.
    """
    input:
        t1=f"{SAMPLE_DIR}/{{sample}}.nii",
        t2=lambda wc: (
            [f"{RESULTS_DIR}/{wc.sample}/T2_{wc.sample}.nii"] if has_t2(wc.sample) else []
        ),
        version=FS_VERSION_FILE,
    output:
        FS_RECON_ALL_DONE,
    log:
        f"{LOG_DIR}/fs_recon_all.log",
    params:
        subject=freesurfer_subject_dir,
        record=freesurfer_input_record,
        new_t2=lambda wc, input: f" -T2 {input.t2[0]} -T2pial" if input.t2 else "",
        resume_t2=lambda wc, input: " -T2pial" if input.t2 else "",
    wildcard_constraints:
        sample=FS_SAMPLE_REGEX,
    threads: THREADS
    resources:
        mem_mb=FS_RECON_ALL_MEM_MB,
    shell:
        freesurfer_shell(
            "freesurfer",
            "set -e; "
            f"s={{params.subject}}; r=$s/{FS_INPUT_RECORD}; "
            "record=\"{params.record}\"; "
            "if ! echo \"$record\" | grep -Eq \"^t1 [0-9a-f]{{64}}( t2 [0-9a-f]{{64}})?$\"; then "
            "echo no SHA256 of the input images: the job needs sha256sum or shasum; "
            "exit 1; fi; "
            "if [ -e $s ] && [ ! -e $r ]; then "
            f"echo \"$s has no {FS_INPUT_RECORD}: its input images are not checked\"; "
            "elif [ -e $s ] && [ \"$(cat $r)\" != \"$record\" ]; then "
            "echo \"$s was made from other input images: delete it or set another"
            " freesurfer: subjects_dir\"; exit 1; fi; "
            "if [ -e $s/scripts/recon-all.done ]; then "
            "echo recon-all finished before: $s is used as it is; "
            "elif [ -e $s ]; then "
            f"recon-all -sd {FS_SUBJECTS_DIR} -s {{wildcards.sample}} -all{{params.resume_t2}}"
            " -parallel -openmp {threads}; "
            f"else recon-all -sd {FS_SUBJECTS_DIR} -s {{wildcards.sample}} -i {{input.t1}}"
            "{params.new_t2} -all -parallel -openmp {threads} || failed=1; "
            "if [ -d $s/scripts ]; then echo \"$record\" > $r; fi; "
            "[ -z \"$failed\" ]; fi; "
            "date > {output}",
        ) + " || (tail -n 1 {log} >&2; exit 1)"


rule fs_samseg:
    """FreeSurfer image: SAMSEG on the prepared T1, with the atlas of samseg_atlas.

    The OpenMP and linear algebra thread counts are set to the rule's threads, so
    the segmentation does not depend on the executor's environment.
    """
    input:
        t1=f"{SAMPLE_DIR}/{{sample}}.nii",
        version=FS_VERSION_FILE,
    output:
        FS_SAMSEG,
    log:
        f"{LOG_DIR}/fs_samseg.log",
    params:
        folder=freesurfer_output_folder,
        atlas=freesurfer_samseg_atlas_argument(),
    wildcard_constraints:
        sample=FS_SAMPLE_REGEX,
    threads: FS_CONFIG["samseg_threads"]
    resources:
        mem_mb=MEM_MB,
    shell:
        freesurfer_shell(
            "freesurfer",
            "export OMP_NUM_THREADS={threads} GOTO_NUM_THREADS={threads}"
            " OPENBLAS_NUM_THREADS={threads} MKL_NUM_THREADS={threads}"
            " VECLIB_MAXIMUM_THREADS={threads} NUMEXPR_NUM_THREADS={threads}; "
            "run_samseg -i {input.t1} -o {params.folder} --threads {threads}{params.atlas}",
        )


rule fs_color_table:
    """FreeSurfer image: FreeSurfer's color table."""
    input:
        FS_VERSION_FILE,
    output:
        FS_COLOR_TABLE,
    log:
        f"{FS_SHARED_DIR}/logs/fs_color_table.log",
    shell:
        freesurfer_shell("freesurfer", "cp $FREESURFER_HOME/FreeSurferColorLUT.txt {output}")


rule fs_atlas:
    """Package image: the atlas annotations, from the image or downloaded, checked by SHA256."""
    output:
        FS_ATLAS_FILES,
    log:
        f"{FS_SHARED_DIR}/logs/fs_atlas.log",
    params:
        out_dir=freesurfer_output_folder,
    shell:
        freesurfer_shell(
            "package", f"{FS_CLI} atlas --atlas {FS_ATLAS} --out-dir {{params.out_dir}}"
        )


rule fs_surf2surf:
    """FreeSurfer image: the atlas annotation mapped from fsaverage onto the subject
    (each subject vertex takes the label of the nearest fsaverage vertex on the
    registered spheres), written outside the subject directory. A subjects folder
    without fsaverage gets a link to $FREESURFER_HOME/subjects/fsaverage, as
    recon-all -all makes it."""
    input:
        recon=FS_RECON_ALL_DONE,
        annot=f"{FS_SHARED_DIR}/atlas/{{hemisphere}}.{FS_ATLAS_FILE_NAMES[FS_ATLAS]}",
        version=FS_VERSION_FILE,
    output:
        FS_SUBJECT_ANNOT,
    log:
        f"{LOG_DIR}/fs_surf2surf_{{hemisphere}}.log",
    wildcard_constraints:
        sample=FS_SAMPLE_REGEX,
        hemisphere="|".join(FS_HEMISPHERES),
    shell:
        freesurfer_shell(
            "freesurfer",
            f"f={FS_SUBJECTS_DIR}/fsaverage; "
            "[ -e $f ] || [ -L $f ] || ln -sn $FREESURFER_HOME/subjects/fsaverage $f; "
            "if [ ! -e $f/surf/{wildcards.hemisphere}.sphere.reg ]; then"
            " echo $f/surf/{wildcards.hemisphere}.sphere.reg is missing; exit 1; fi; "
            f"mri_surf2surf --sd {FS_SUBJECTS_DIR} --srcsubject fsaverage"
            " --trgsubject {wildcards.sample} --hemi {wildcards.hemisphere}"
            " --sval-annot {input.annot} --tval {output}",
        )


rule fs_ribbon_cortex:
    """Package image: a copy of aseg.mgz with ribbon.mgz's cortex (3, 42) where aseg
    says CSF outside the brain (24), written outside the subject directory."""
    input:
        recon=FS_RECON_ALL_DONE,
    output:
        FS_ASEG_RIBBON_CORTEX,
    log:
        f"{LOG_DIR}/fs_ribbon_cortex.log",
    params:
        subject=freesurfer_subject_dir,
    wildcard_constraints:
        sample=FS_SAMPLE_REGEX,
    shell:
        freesurfer_shell(
            "package",
            f"{FS_CLI} ribbon-cortex --aseg {{params.subject}}/mri/aseg.mgz"
            " --ribbon {params.subject}/mri/ribbon.mgz --out {output}",
        )


rule fs_surf2volseg:
    """FreeSurfer image: aseg with the atlas parcels on the conformed grid, by the
    call that makes recon-all's aparc+aseg.mgz, with the atlas annotations and the
    aseg of fs_ribbon_cortex."""
    input:
        recon=FS_RECON_ALL_DONE,
        aseg=FS_ASEG_RIBBON_CORTEX,
        annots=expand(FS_SUBJECT_ANNOT, hemisphere=FS_HEMISPHERES, allow_missing=True),
        version=FS_VERSION_FILE,
    output:
        FS_SURF2VOLSEG,
    log:
        f"{LOG_DIR}/fs_surf2volseg.log",
    params:
        subject=freesurfer_subject_dir,
    wildcard_constraints:
        sample=FS_SAMPLE_REGEX,
    threads: THREADS
    resources:
        mem_mb=MEM_MB,
    shell:
        freesurfer_shell(
            "freesurfer",
            "s={params.subject}; "
            "mri_surf2volseg --o {output} --label-cortex --i {input.aseg} --threads {threads}"
            " --lh-annot {input.annots[0]} 1000 --lh-cortex-mask $s/label/lh.cortex.label"
            " --lh-white $s/surf/lh.white --lh-pial $s/surf/lh.pial"
            " --rh-annot {input.annots[1]} 2000 --rh-cortex-mask $s/label/rh.cortex.label"
            " --rh-white $s/surf/rh.white --rh-pial $s/surf/rh.pial",
        )


rule fs_medial_wall:
    """Package image: the medial-wall code of the hemisphere (1000, 2000) where the
    input of mri_surf2volseg says cortex and its output 0."""
    input:
        aseg=FS_ASEG_RIBBON_CORTEX,
        labels=FS_SURF2VOLSEG,
    output:
        FS_LABELS_CONFORMED,
    log:
        f"{LOG_DIR}/fs_medial_wall.log",
    wildcard_constraints:
        sample=FS_SAMPLE_REGEX,
    shell:
        freesurfer_shell(
            "package",
            f"{FS_CLI} medial-wall --cortex-input {{input.aseg}} --labels {{input.labels}}"
            " --out {output}",
        )


rule fs_transfer:
    """Package image: the labeled volume moved from the conformed grid onto the grid
    of the prepared T1, the tissue of each voxel first, then its label among the
    labels of that tissue (trilinear votes, cubic B-spline vote at ties)."""
    input:
        labels=FS_LABELS_CONFORMED,
        t1=f"{SAMPLE_DIR}/{{sample}}.nii",
        annots=FS_ATLAS_FILES,
    output:
        FS_LABELS,
    log:
        f"{LOG_DIR}/fs_transfer.log",
    params:
        annot_dir=lambda wc, input: os.path.dirname(input.annots[0]),
    wildcard_constraints:
        sample=FS_SAMPLE_REGEX,
    resources:
        mem_mb=MEM_MB,
    shell:
        freesurfer_shell(
            "package",
            f"{FS_CLI} transfer --labels {{input.labels}} --image {{input.t1}}"
            f" --annot-dir {{params.annot_dir}} --atlas {FS_ATLAS} --out {{output}}",
        )


rule fs_masks:
    """Package image: six tissue masks from the labeled volume and SAMSEG, and the
    labeled volume inside the gray and white masks with its color table."""
    input:
        t1=f"{SAMPLE_DIR}/{{sample}}.nii",
        labels=FS_LABELS,
        samseg=FS_SAMSEG,
        annots=FS_ATLAS_FILES,
        color_table=FS_COLOR_TABLE,
    output:
        masks=[f"{segmentation_dir()}/mask_{t}.nii" for t in TISSUES],
        labeled=[f"{segmentation_dir()}/parcellation_{FS_ATLAS}.nii",
                  f"{segmentation_dir()}/parcellation_{FS_ATLAS}_lut.txt"],
    log:
        f"{LOG_DIR}/fs_masks.log",
    params:
        out_dir=freesurfer_output_folder,
        annot_dir=lambda wc, input: os.path.dirname(input.annots[0]),
        samseg_atlas=FS_CONFIG["samseg_atlas"],
    wildcard_constraints:
        sample=FS_SAMPLE_REGEX,
    resources:
        mem_mb=MEM_MB,
    shell:
        freesurfer_shell(
            "package",
            f"{FS_CLI} masks --image {{input.t1}} --labels {{input.labels}}"
            " --samseg {input.samseg} --samseg-atlas {params.samseg_atlas}"
            f" --annot-dir {{params.annot_dir}} --atlas {FS_ATLAS}"
            " --color-table {input.color_table} --out-dir {params.out_dir}",
        )


rule fs_surfaces:
    """Package image: scalp, reduced cortex and inflated cortex as OBJ files."""
    input:
        recon=FS_RECON_ALL_DONE,
        masks=[f"{segmentation_dir()}/mask_{t}.nii" for t in TISSUES],
    output:
        scalp=f"{segmentation_dir()}/mask_scalp.obj",
        brain=f"{segmentation_dir()}/mask_brain.obj",
        inflated=f"{segmentation_dir()}/cortex_inflated.obj",
        cortex=[f"{segmentation_dir()}/cortex_{name}.obj" for name in ("pial", "mid", "white")],
        subset=FS_CORTEX_SUBSET,
    log:
        f"{LOG_DIR}/fs_surfaces.log",
    params:
        masks_dir=lambda wc, input: os.path.dirname(input.masks[0]),
        out_dir=freesurfer_output_folder,
        subject=freesurfer_subject_dir,
        brain_surface=config["brain_surface"],
        cortex_vertices=config["cortex_vertices"],
        num_scalp_vertices=config["num_scalp_vertices"],
    wildcard_constraints:
        sample=FS_SAMPLE_REGEX,
    resources:
        mem_mb=MEM_MB,
    shell:
        freesurfer_shell(
            "package",
            f"{FS_CLI} surfaces --subject-dir {{params.subject}} --masks-dir {{params.masks_dir}}"
            " --out-dir {params.out_dir} --subset-out {output.subset}"
            " --brain-surface {params.brain_surface}"
            " --cortex-vertices {params.cortex_vertices}"
            " --num-scalp-vertices {params.num_scalp_vertices}",
        )


rule fs_parcels:
    """Package image: parcels.json on the reduced cortex, from the subject annotation."""
    input:
        subject_annots=expand(FS_SUBJECT_ANNOT, hemisphere=FS_HEMISPHERES,
                              allow_missing=True),
        annots=FS_ATLAS_FILES,
        subset=FS_CORTEX_SUBSET,
    output:
        f"{segmentation_dir()}/parcels.json",
    log:
        f"{LOG_DIR}/fs_parcels.log",
    params:
        subject_annot_dir=lambda wc, input: os.path.dirname(input.subject_annots[0]),
        annot_dir=lambda wc, input: os.path.dirname(input.annots[0]),
        out_dir=freesurfer_output_folder,
    wildcard_constraints:
        sample=FS_SAMPLE_REGEX,
    shell:
        freesurfer_shell(
            "package",
            f"{FS_CLI} parcels --subject-annot-dir {{params.subject_annot_dir}}"
            " --subset {input.subset} --annot-dir {params.annot_dir}"
            f" --atlas {FS_ATLAS} --out-dir {{params.out_dir}}",
        )


rule fs_mni152_warps:
    """FreeSurfer image: recon-all's SynthMorph warps to MNI152 as RAS displacement fields."""
    input:
        recon=FS_RECON_ALL_DONE,
        version=FS_VERSION_FILE,
    output:
        warp=temp(FS_WARPS["warp"]),
        inverse_warp=temp(FS_WARPS["inverse_warp"]),
    log:
        f"{LOG_DIR}/fs_mni152_warps.log",
    params:
        warp=lambda wc: (
            f"{freesurfer_subject_dir(wc)}/{FS_SYNTHMORPH_DIR}/warp.to.mni152.1.0mm.1.0mm"
        ),
    wildcard_constraints:
        sample=FS_SAMPLE_REGEX,
    resources:
        mem_mb=MEM_MB,
    shell:
        freesurfer_shell(
            "freesurfer",
            "if [ ! -e {params.warp}.nii.gz ]; then"
            " echo no SynthMorph warp {params.warp}.nii.gz: use mni_registration talairach;"
            " exit 1; fi; "
            "mri_warp_convert --infswarp {params.warp}.nii.gz --outras {output.warp} && "
            "mri_warp_convert --infswarp {params.warp}.inv.nii.gz --outras {output.inverse_warp}",
        )


rule fs_deformations:
    """Package image: SPM-format y_ and iy_ of the registration mni_registration."""
    input:
        unpack(freesurfer_deformation_inputs),
        masks=[f"{segmentation_dir()}/mask_{t}.nii" for t in TISSUES],
    output:
        y=f"{segmentation_dir()}/y_{{sample}}.nii",
        iy=f"{segmentation_dir()}/iy_{{sample}}.nii",
    log:
        f"{LOG_DIR}/fs_deformations.log",
    params:
        masks_dir=lambda wc, input: os.path.dirname(input.masks[0]),
        registration=FS_MNI_REGISTRATION,
        sources=freesurfer_deformation_arguments,
    wildcard_constraints:
        sample=FS_SAMPLE_REGEX,
    resources:
        mem_mb=MEM_MB,
    shell:
        freesurfer_shell(
            "package",
            f"{FS_CLI} deformations --registration {{params.registration}} {{params.sources}}"
            " --masks-dir {params.masks_dir} --y-out {output.y} --iy-out {output.iy}",
        )


rule fs_segmentation_json:
    """Package image: segmentation.json (format version, pipeline and its version,
    FreeSurfer version of the subject directory, SAMSEG atlas, MNI152 registration
    and template space)."""
    input:
        recon=FS_RECON_ALL_DONE,
    output:
        f"{segmentation_dir()}/segmentation.json",
    log:
        f"{LOG_DIR}/fs_segmentation_json.log",
    params:
        subject=freesurfer_subject_dir,
        samseg_atlas=FS_CONFIG["samseg_atlas"],
    wildcard_constraints:
        sample=FS_SAMPLE_REGEX,
    shell:
        freesurfer_shell(
            "package",
            f"{FS_CLI} segmentation-json --subject-dir {{params.subject}}"
            " --samseg-atlas {params.samseg_atlas}"
            f" --mni-registration {FS_MNI_REGISTRATION} --out {{output}}",
        )
