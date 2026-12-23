# Head models from an MRI

A Snakemake workflow that turns a T1 (and an optional T2) into a head model folder
for `cedalion.dot.TwoSurfaceHeadModel.from_manifest`. The MATLAB steps run in the
license-free image of [MRIsegmentation](https://github.com/harmening/MRIsegmentation)
(`ghcr.io/harmening/mrisegmentation:v1.2.2`), one `mriseg "<statement>"` call per
rule.

## Layout

```
workflow/Snakefile      targets all and segmentation
workflow/rules/         common.smk (samples, paths, container runner),
                        segmentation.smk (image rules), headmodel.smk (cedalion rules)
workflow/scripts/       host scripts: stage_image.py, prepare_images.py
                        (numpy and nibabel only)
workflow/schemas/       JSON schemas of config.yaml and samples.yaml
workflow/envs/host.yaml conda environment of the host scripts (--use-conda)
workflow/profiles/default/
config/                 config.yaml, samples.yaml
resources/fiducials/    fiducial files of the templates
.test/                  a 4 x 4 x 4 image and its config, for a dry run
tests/                  pytest tests of the scripts and dry runs
```

## Run

From `workflows/headmodel`; Snakemake finds `workflow/Snakefile` and
`workflow/profiles/default` by itself:

```bash
snakemake -n -p
snakemake --cores 1 segmentation
snakemake --cores 1
```

The images of `config/samples.yaml` are MNI downloads that you place under
`input_dir` first, because even the dry run needs them.

From another folder, give the Snakefile with `-s`; the profile next to it is
found as well.

A study workflow can import this one as a module. Give the module its settings
under one key of the study config:

```python
module headmodel:
    snakefile: "<path to>/workflows/headmodel/workflow/Snakefile"
    config: config["headmodel"]

use rule * from headmodel as headmodel_*
```

The module fills that key with the defaults of `config/config.yaml` and leaves the
other keys of the study config alone. Relative paths in it start in the working
directory, as in a standalone run.

The target `segmentation` runs every rule of the image and imports nothing from
cedalion: the host needs Snakemake, numpy, nibabel and Docker (or Apptainer). The
default target adds the cedalion rules `landmarks`, `headmodel` and `qc`; run it in
the cedalion environment. Give Docker 16 GB of memory and run one sample at a time.

Paths and switches go to `config/config.yaml` or the command line:

```bash
snakemake --cores 1 --config input_dir=/data/raw results_dir=/data/headmodels
```

## Samples

`config/samples.yaml` lists one entry per head; its header documents the keys. The
four templates (Colin27 1998 and 2008, ICBM-152 2020 symmetric and asymmetric) are
the entries shipped with the workflow, with the SHA256 of each MNI download.

`mni_from` sets the MNI152 coordinates of the brain vertices:

- `mni152`: the image is in ICBM-152 space, the coordinates are the vertex
  positions;
- `mni305`: the image is in MNI305 space (Colin27), the coordinates go through
  `cedalion.dot.utils.mni305_to_mni152`;
- `deformation`: individual heads, the coordinates come from the `iy_` deformation
  field of the segmentation and so lie in its template space; with the
  MRIsegmentation image that is the space of SPM's template.

Config `brain_surface` chooses the CAT12 cortex surface of `mask_brain.obj`:
`pial` (default), `mid` or `white`. `pial` matches the FreeSurfer pial surface
of cedalion's current default head models. `cortex_inflated.obj` is the inflated
white surface with the vertex order of `mask_brain.obj`, whatever `brain_surface` is.

The parcels come from config `atlas`. The image's `label_subject_and_write_json.m`
hard-codes `Schaefer17_600` and takes no atlas argument, so the schema allows only
that value.

### Fiducials

Each sample needs `fiducials`: a markup file with Nz, Iz, LPA and RPA in the RAS of
the image, or `estimate`. The rule `landmarks` maps the MNI152 fiducials of config
`fiducials_mni152` into every image with the `y_` deformation field of the
segmentation. It writes them to `<results_dir>/<sample>/fiducials_estimate.mrk.json`;
with `estimate` it builds the landmarks from them. `qc/qc.json` gives the distance
of each fiducial to its estimate. It warns when the fiducials are only the estimate,
and when one lies farther than config `max_estimate_distance_mm` from it, as swapped
fiducials do.
For a new head:

1. Build once with `fiducials: estimate`.
2. Load the head model and pick Nz, Iz, LPA and RPA on the scalp in RAS (right
   click places a point; a right click on it changes its label):

   ```python
   import pyvista as pv
   from cedalion.dot import TwoSurfaceHeadModel
   from cedalion.io.probe_geometry import save_mrk_json
   from cedalion.vis.blocks import plot_surface

   head = TwoSurfaceHeadModel.from_manifest(
       "<results_dir>/<sample>/headmodel/headmodel_manifest.json"
   )
   head_ras = head.apply_transform(head.t_ijk2ras)
   plotter = pv.Plotter()
   picked = plot_surface(plotter, head_ras.scalp,
                         pick_landmarks=["Nz", "Iz", "LPA", "RPA"])
   plotter.show()
   save_mrk_json("resources/fiducials/<sample>.mrk.json", picked(), "ras")
   ```

3. Set `fiducials: resources/fiducials/<sample>.mrk.json` in the sample sheet and
   rerun from `landmarks`: `snakemake --cores 1 -R landmarks`.

## Rules

| Rule | Runs in | Output |
|---|---|---|
| `stage_t1`, `stage_t2` | host | copy or gunzip of the input, SHA256 checked |
| `prepare`, `prepare_with_t2` | host | `resample_mm`, `erase` |
| `remove_background`, `atra` (and `_with_t2`) | image | optional, `<name>_head`, `<name>_RAS` |
| `spm_segment`, `tissue_masks` | image | SPM segmentation, deformations, masks |
| `surface_meshes`, `volume_meshes` | image | scalp surface, tetrahedral mesh |
| `cat12`, `parcellation` | image | `mask_brain.obj`, `cortex_inflated.obj`, `parcels.json` |
| `landmarks` | cedalion | `fiducials_estimate.mrk.json`, `landmarks.mrk.json` on the scalp |
| `headmodel` | cedalion | `headmodel/` with `headmodel_manifest.json` |
| `qc` | cedalion | `qc/qc.json` |

Each image rule builds its own `docker run` (or `apptainer exec`) line instead of
Snakemake's `container:` directive. Snakemake runs `container:` jobs only through
Apptainer, which does not run on macOS, and it has no local Docker runner. The
line runs the job as the calling user (`--user $(id -u):$(id -g)`), so the files
belong to you, and mounts the results folder at the same path, so the MATLAB
statements use host paths. Each job gets its own `TMPDIR`, because iso2mesh writes
fixed file names.

So `snakemake --lint` reports a missing `container:` or `conda:` directive for
these rules, and for `landmarks`, `headmodel` and `qc`, which run in the cedalion
environment. It also reports that those three rules have no log, because
`run_step.py` writes none yet.

A job reruns when an input is newer than its outputs, when its recorded params
changed (`cortex_vertices`, the TPM, `erase`, `resample_mm`) or when its set of
inputs changed (`workflow/profiles/default`). Switching the container engine
or the image reruns nothing. Force a rerun with `-R <rule>`. Results built before
these params were recorded rerun `spm_segment` and `parcellation` once;
`snakemake --touch` records the params without running anything.

The schemas in `workflow/schemas/` check the config and the sample sheet when
the workflow starts. `common.smk` checks what a schema can't: the SHA256 digests
(an unquoted digest of digits is read as a number by YAML) and that `atra` has
`atra_home`.

## Tests

```bash
python -m pytest workflows/headmodel/tests
cd workflows/headmodel && snakemake -n --configfile .test/config/config.yaml
```

The first runs from the repository root; `python -m pytest` there collects these
tests too. The dry-run tests skip when Snakemake is not installed.

## Output

`<results_dir>/<sample>/headmodel/` holds the masks, `mask_scalp.obj`,
`mask_brain.obj`, `cortex_inflated.obj`, `landmarks.mrk.json`,
`brain_vertex_coordinates.csv`, `parcel_colors.json`,
`voxel_to_vertex_brain.mtx.gz` and the manifest. Load it with

```python
from cedalion.dot import TwoSurfaceHeadModel

head = TwoSurfaceHeadModel.from_manifest(
    "<results_dir>/<sample>/headmodel/headmodel_manifest.json"
)
```

`qc/qc.json` reports grid, voxels per tissue, Euler number and watertightness of the
surfaces, parcels without a vertex, the source of the fiducials, their snap distance
and distance to the estimate, and the landmark count. It warns when the scalp has
handles (a marker in the image, see `erase`) and about the fiducials (see
Fiducials).
