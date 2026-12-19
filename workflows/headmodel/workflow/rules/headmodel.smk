# Python rules: landmarks, head model folder and QC. They run cedalion functions
# through workflows/scripts/run_step.py (cedalion_workflows), so they need an
# environment with cedalion; the segmentation target does not.

RUN_STEP = "../../../scripts/run_step.py"
STEPS = "cedalion.dot.steps"
HEADMODEL_DIR = f"{SAMPLE_DIR}/headmodel"


rule landmarks:
    """10-10 landmarks on mask_scalp.obj from four fiducials snapped to the scalp.

    The MNI152 fiducials mapped through the y_ deformation field of the
    segmentation are written as the estimate; the landmarks come from the sample's
    fiducials file, or from the estimate.
    """
    input:
        scalp_surface=f"{SAMPLE_DIR}/mask_scalp.obj",
        reference=f"{SAMPLE_DIR}/mask_gray.nii",
        fiducials_mni152=config_path(config["fiducials_mni152"]),
        mni152_to_native=lambda wc: f"{RESULTS_DIR}/{wc.sample}/y_{base(wc.sample)}.nii",
        fiducials=fiducials_file,
    output:
        fiducials_estimate=f"{SAMPLE_DIR}/fiducials_estimate.mrk.json",
        landmarks=f"{HEADMODEL_DIR}/landmarks.mrk.json",
        fiducials_report=f"{SAMPLE_DIR}/qc/fiducials.json",
    params:
        func=f"{STEPS}:make_landmarks",
        config={"max_snap_mm": config["max_snap_mm"]},
    script:
        RUN_STEP


rule headmodel:
    """Head model folder: masks, surfaces, vertex table, colors, mapping, manifest."""
    input:
        masks=lambda wc: masks(wc.sample),
        scalp_surface=f"{SAMPLE_DIR}/mask_scalp.obj",
        brain_surface=f"{SAMPLE_DIR}/mask_brain.obj",
        parcels=f"{SAMPLE_DIR}/parcels.json",
        landmarks=f"{HEADMODEL_DIR}/landmarks.mrk.json",
        mni_deformation=lambda wc: (
            [f"{RESULTS_DIR}/{wc.sample}/iy_{base(wc.sample)}.nii"]
            if SAMPLES[wc.sample]["mni_from"] == "deformation" else []
        ),
        inflated_surface=lambda wc: (
            [f"{RESULTS_DIR}/{wc.sample}/cortex_inflated.obj"] if flag(config["inflate"]) else []
        ),
    output:
        [f"{HEADMODEL_DIR}/mask_{t}.nii" for t in TISSUES],
        f"{HEADMODEL_DIR}/mask_scalp.obj",
        f"{HEADMODEL_DIR}/mask_brain.obj",
        f"{HEADMODEL_DIR}/brain_vertex_coordinates.csv",
        f"{HEADMODEL_DIR}/parcel_colors.json",
        f"{HEADMODEL_DIR}/voxel_to_vertex_brain.mtx.gz",
        manifest=f"{HEADMODEL_DIR}/headmodel_manifest.json",
    params:
        func=f"{STEPS}:make_head_model",
        config=lambda wc: {
            "name": wc.sample,
            "mni_from": SAMPLES[wc.sample]["mni_from"],
            "ras_crs": SAMPLES[wc.sample]["ras_crs"],
        },
    resources:
        mem_mb=MEM_MB,
    script:
        RUN_STEP


rule qc:
    """Load the head model and report grid, tissues, topology, parcels, fiducials."""
    input:
        manifest=f"{HEADMODEL_DIR}/headmodel_manifest.json",
        fiducials_report=f"{SAMPLE_DIR}/qc/fiducials.json",
    output:
        qc_report=f"{SAMPLE_DIR}/qc/qc.json",
    params:
        func=f"{STEPS}:head_model_qc",
        config={"max_estimate_distance_mm": config["max_estimate_distance_mm"]},
    resources:
        mem_mb=MEM_MB,
    script:
        RUN_STEP
