# Head models from an MRI

A Snakemake workflow that turns a T1 (and an optional T2) into a head model folder
for `cedalion.dot.TwoSurfaceHeadModel.from_manifest`. A segmentation backend, chosen
per sample, writes the [segmentation folder](#the-segmentation-folder); the cedalion
rules read only that folder. The one backend so far, `spm`, runs the MATLAB steps in
the license-free image of
[MRIsegmentation](https://github.com/harmening/MRIsegmentation)
(`ghcr.io/harmening/mrisegmentation:v1.3.0`), one `mriseg "<statement>"` call per
rule.

## Layout

```
workflow/Snakefile      targets all and segmentation
workflow/rules/         common.smk (samples, paths, segmentation folder, container
                        runner), prepare.smk (staging and preparation of the T1),
                        <backend>.smk (one per backend: spm.smk),
                        headmodel.smk (cedalion rules)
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

The target `segmentation` runs the rules of the backend up to the segmentation folder
and imports nothing from cedalion: the host needs Snakemake, numpy, nibabel and
Docker (or Apptainer). The default target adds the cedalion rules `landmarks` and
`headmodel`; run it in the cedalion environment. Give Docker 16 GB of memory and run
one sample at a time.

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
  field of the segmentation folder and so lie in its template space; with the
  `spm` backend that is the space of SPM's template.

`backend` names the rules file that writes the segmentation folder of the sample
(default: config `backend`, `spm`). The options of the backend go under the sample
key of the same name, e.g. `spm: {background_removal: true}`.

### Fiducials

Each sample needs `fiducials`: a markup file with Nz, Iz, LPA and RPA in the RAS of
the image, or `estimate`. The rule `landmarks` maps the MNI152 fiducials of config
`fiducials_mni152` into every image with the `y_` deformation field of the
segmentation. It writes them to `<results_dir>/<sample>/fiducials_estimate.mrk.json`;
with `estimate` it builds the landmarks from them. The rule warns when the fiducials
are only the estimate, when one lies farther than config `max_estimate_distance_mm`
from it, as swapped fiducials do, and when the scalp has handles (a marker in the
image, see `erase`). `fiducials_report.json` next to the estimate keeps the warnings,
the distance of each fiducial to its estimate and to the scalp, and the number of
landmarks.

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

## The segmentation folder

Every backend writes `<results_dir>/<sample>/segmentation/`:

| File | Content |
|---|---|
| `mask_{air,skin,bone,csf,gray,white}.nii` | zero or non-zero after the header's scaling (non-zero is the tissue), disjoint, shape and affine of the prepared T1 `<results_dir>/<sample>/<sample>.nii` |
| `mask_scalp.obj` | scalp, vertices as 1-based voxel indices of that grid |
| `mask_brain.obj` | cortex surface chosen by `brain_surface`, left hemisphere first, same convention |
| `cortex_inflated.obj` | inflated cortex in mm, vertex order and faces of `mask_brain.obj` |
| `parcels.json` | one entry per parcel: `Vertices` (0-based), `Color`, `Label`, `Region` |
| `y_<sample>.nii`, `iy_<sample>.nii` | MNI152-to-native and native-to-MNI152 deformation fields (X, Y, Z, 1, 3) |
| `segmentation.json` | `format_version`, `pipeline` (name of the software that wrote the folder), `version`, `tools`, and what it reports about the run |

A backend may write more files there (`cortex_{pial,mid,white}.obj`); the cedalion
rules ignore them. Intermediate files of a backend stay in `<results_dir>/<sample>/`.

## The spm backend

`rules/spm.smk` runs `start_segmentation_cedalion.m` of MRIsegmentation one statement
per rule and ends with `spm_export`. That rule calls `export_segmentation` of the
image, which crops what `remove_background` padded, clips the scalp to the volume of
the prepared T1 and writes `segmentation.json`. Its options:

- config `container`: the image (`image` for Docker, `apptainer_image` for
  Apptainer);
- config `spm_tpm`, per sample `spm: tpm`: the tissue probability map of SPM's
  segmentation, `eTPM` (default), `TPM` or a path to a 6-class map;
- per sample `spm: background_removal` and `spm: atra` (with config `atra_home`),
  which rename the segmented image to `<name>_head` and `<name>_RAS`;
- config `num_scalp_vertices` and `cortex_vertices`: vertex counts of the scalp and
  of the CAT12 cortex;
- config `brain_surface`: the CAT12 cortex surface of `mask_brain.obj`, `pial`
  (default), `mid` or `white`. `pial` matches the FreeSurfer pial surface of
  cedalion's current default head models. `cortex_inflated.obj` is the inflated
  white surface with the vertex order of `mask_brain.obj`, whatever `brain_surface`
  is;
- config `atlas`: the parcels. The image's `label_subject_and_write_json.m`
  hard-codes `Schaefer17_600` and takes no atlas argument, so the schema allows only
  that value;
- config `volume_meshes` and `maxvoxelvolume`: the tetrahedral mesh
  `<results_dir>/<sample>/mesh6_maxvox<maxvoxelvolume>.msh`, a target of
  `segmentation` beside the folder.

## Adding a backend

1. Write `workflow/rules/<backend>.smk`. Its rules take the prepared T1 (and
   `T2_<sample>.nii` for samples with a T2), keep their intermediate files in
   `<results_dir>/<sample>/` and end with one rule whose outputs are
   `segmentation_files()` (`common.smk`), constrained to the samples with
   `backend: <backend>`. The rules can run an image with `runner(image,
   apptainer_image, ...)` of `common.smk`. Files to build beside the folder go to
   `EXTRA_TARGETS["<backend>"]`. Helper functions of the rules go to `common.smk`,
   named after the backend, because `snakemake --lint` asks for rules and functions
   in separate files.
2. Add `<backend>` to the `backend` enums of `workflow/schemas/config.schema.yaml`
   and `workflow/schemas/samples.schema.yaml`. Per-sample options of the backend go
   into a mapping `<backend>` of the sample schema.

The Snakefile includes the rules file of every backend that a sample uses.

## Rules

| Rule | Runs in | Output |
|---|---|---|
| `stage_t1`, `stage_t2` | host | copy or gunzip of the input, SHA256 checked |
| `prepare`, `prepare_with_t2` | host | `resample_mm`, `erase` |
| `remove_background`, `atra` (and `_with_t2`) | image (spm) | optional, `<name>_head`, `<name>_RAS` |
| `spm_segment`, `tissue_masks` | image (spm) | SPM segmentation, deformations, masks |
| `surface_meshes`, `volume_meshes` | image (spm) | scalp surface, tetrahedral mesh |
| `cat12`, `parcellation` | image (spm) | `mask_brain.obj`, `cortex_inflated.obj`, `parcels.json` |
| `spm_export` | image (spm) | `segmentation/` |
| `landmarks` | cedalion | `fiducials_estimate.mrk.json`, `fiducials_report.json`, `landmarks.mrk.json` on the scalp |
| `headmodel` | cedalion | `headmodel/` with `headmodel_manifest.json` |

Each image rule builds its own `docker run` (or `apptainer exec`) line instead of
Snakemake's `container:` directive. Snakemake runs `container:` jobs only through
Apptainer, which does not run on macOS, and it has no local Docker runner. The
line runs the job as the calling user (`--user $(id -u):$(id -g)`), so the files
belong to you, and mounts the results folder at the same path, so the commands use
host paths. Each job gets its own `TMPDIR`, because iso2mesh writes fixed file
names.

So `snakemake --lint` reports a missing `container:` or `conda:` directive for
these rules, and for `landmarks` and `headmodel`, which run in the cedalion
environment. It also reports that those two rules have no log, because
`run_step.py` writes none yet.

A job reruns when an input is newer than its outputs, when its recorded params
changed (`cortex_vertices`, the TPM, `erase`, `resample_mm`) or when its set of
inputs changed (`workflow/profiles/default`). Switching the container engine
or the image reruns nothing. Force a rerun with `-R <rule>`. Results built before
these params were recorded rerun `spm_segment` and `parcellation` once;
`snakemake --touch` records the params without running anything.

The schemas in `workflow/schemas/` check the config and the sample sheet when
the workflow starts. `common.smk` checks what a schema can't: the SHA256 digests
(an unquoted digest of digits is read as a number by YAML), that a sample with the
key `spm` has backend `spm`, and that `spm: atra` has `atra_home`.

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
