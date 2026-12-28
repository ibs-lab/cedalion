# Head models from an MRI

A Snakemake workflow that turns a T1 (and an optional T2) into a head model folder
for `cedalion.dot.TwoSurfaceHeadModel.from_manifest`. A segmentation backend, chosen
per sample, writes the [segmentation folder](#the-segmentation-folder); the cedalion
rules read only that folder. Two backends exist:

| Backend | Runs | Needs on the host |
|---|---|---|
| `spm` (default) | the MATLAB steps of [MRIsegmentation](https://github.com/harmening/MRIsegmentation) in its license-free image `ghcr.io/harmening/mrisegmentation:v1.3.0`, one `mriseg "<statement>"` call per rule | Docker (or Apptainer) with 16 GB of memory |
| `freesurfer` | `recon-all` and SAMSEG in `freesurfer/freesurfer:8.2.0`, the steps of MRIsegmentation-FreeSurfer in `ghcr.io/harmening/mrisegmentation-freesurfer:v0.3.0` | Docker (or Apptainer) with 24 GB of memory, a FreeSurfer license file, and hours of `recon-all` per sample |

## Layout

```
workflow/Snakefile      targets all and segmentation
workflow/rules/         common.smk (samples, paths, segmentation folder, container
                        runner), prepare.smk (staging and preparation of the T1),
                        <backend>.smk (one per backend: spm.smk,
                        freesurfer.smk),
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
`headmodel`; run it in the cedalion environment. Give Docker the memory of the
backend (table above) and run one sample at a time.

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
  `spm` backend that is the space of SPM's template, with the `freesurfer` backend
  MNI152 through the affine `talairach.xfm` of `recon-all`.

`backend` names the rules file that writes the segmentation folder of the sample,
`spm` or `freesurfer` (default: config `backend`, `spm`). The options of the backend
go under the sample key of the same name, e.g. `spm: {background_removal: true}`;
the settings shared by its samples go under the config key of that name.

### Resampling

`prepare` resamples the T1 (and T2) to isotropic voxels of 1 mm before the
segmentation, because MCX assumes cubic voxels and cedalion's forward models are
tested only with 1 mm ones (other sizes give a warning). The segmentation folder
and the head model lie on the new grid. Config `resample_mm`
(default 1) sets the voxel size for every sample, `prepare: {resample_mm: ...}` for
one sample. `null` switches the resampling off: `prepare: {resample_mm: null}` keeps
the grid of that scan (for all samples on the command line: `--config resample_mm=`).

A scan whose voxel edges all equal `resample_mm` within 0.1 % is copied unchanged,
whatever its orientation. In every other scan, each new voxel is the mean of the scan
over the box of that voxel, weighted by the overlap with each source voxel. The new
grid keeps the axes of the scan and is centered on its field of view, with
`ceil(extent / resample_mm)` voxels per axis. A box that reaches past the field of
view averages over the covered part.

- Scans finer than `resample_mm` lose resolution, and the run needs less memory,
  which grows with the number of voxels
  ([SAMSEG on such a scan](#the-freesurfer-backend)).
- Scans coarser than `resample_mm` are resampled too. Along an axis with thicker
  voxels the result is piecewise constant, so it adds no detail.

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

- config `spm: image` for Docker, `spm: apptainer_image` for Apptainer;
- config `spm: tpm`, per sample `spm: tpm`: the tissue probability map of SPM's
  segmentation, `eTPM` (default), `TPM` or a path to a 6-class map;
- per sample `spm: background_removal` and `spm: atra` (with config
  `spm: atra_home`), which rename the segmented image to `<name>_head` and
  `<name>_RAS`;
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
- config `spm: volume_meshes` and `spm: maxvoxelvolume`: the tetrahedral mesh
  `<results_dir>/<sample>/mesh6_maxvox<maxvoxelvolume>.msh`, a target of
  `segmentation` beside the folder.

## The freesurfer backend

`rules/freesurfer.smk` runs the rules of
MRIsegmentation-FreeSurfer v0.3.0, each with the prefix `fs_`: `recon-all` on the
prepared T1 (with a T2: `-T2 T2_<sample>.nii -T2pial`), SAMSEG, the atlas mapped onto
the subject, the labels moved onto the grid of the prepared T1, then the masks,
surfaces, parcels, deformation fields and `segmentation.json`. FreeSurfer programs run
in the FreeSurfer image, the Python steps in the package image. Its options, all
under the config key `freesurfer`:

- `image`, `apptainer_image`: the FreeSurfer image (8.2.0 or later; `fs_version_check`
  stops the run otherwise); `package_image`, `package_apptainer_image`: the image of
  MRIsegmentation-FreeSurfer;
- `license`: the FreeSurfer license file, mounted read-only into the FreeSurfer image.
  Required unless config `container: engine` is `none`, which takes FreeSurfer and
  the package from the local environment, and with `license: null` also its
  `FS_LICENSE`;
- `subjects_dir`: the FreeSurfer subject directories `<subjects_dir>/<sample>`
  (default `<results_dir>/freesurfer/subjects`). A subject directory with
  `scripts/recon-all.done` is used as it is, one without it is resumed, and a
  missing one is made by `recon-all` from the prepared T1. `fs_recon_all` records the
  SHA256 of the T1 (and T2) of a new subject in its `scripts/headmodel_input_sha256.txt`
  and stops when a subject directory's record differs from the prepared images. No
  other rule writes into it. To reuse a finished subject directory, copy it there
  under the sample's name;
- `samseg_atlas`: `charm-combined` (default) or `default`, SAMSEG's own;
  `samseg_threads`: threads of SAMSEG, 1 (default) gives the same result on every
  run;
- config `num_scalp_vertices`, `cortex_vertices`, `brain_surface` and `atlas`, shared
  with the spm backend.

Intermediate files go to `<results_dir>/<sample>/freesurfer/`, files shared by all
samples (build stamp, color table, atlas annotations) to `<results_dir>/freesurfer/`.
Beside the files of the table, the backend writes `cortex_{pial,mid,white}.obj` and
the labeled volume `parcellation_<atlas>.nii` with its color table
`parcellation_<atlas>_lut.txt` into the segmentation folder; the last two are targets
of `segmentation`. `y_` and `iy_` come from the affine `talairach.xfm`.
`fs_recon_all` asks for 24000 MB.

SAMSEG's memory grows with the number of voxels. On a scan of 512 x 512 x 160 voxels of 0.48 x 0.48 x 1 mm it needed more than
15 GiB, while on the same scan resampled to 1 mm it needed 7.2 GiB (`docs/methods.md` of MRIsegmentation-FreeSurfer v0.3.0). Keep
the default [`resample_mm: 1`](#resampling) for such a scan.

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
| `fs_version_check`, `fs_recon_all`, `fs_samseg`, `fs_color_table`, `fs_surf2surf`, `fs_surf2volseg` | FreeSurfer image (freesurfer) | subject directory, SAMSEG, build stamp, color table, atlas on the subject and on the conformed grid |
| `fs_atlas`, `fs_ribbon_cortex`, `fs_medial_wall`, `fs_transfer` | package image (freesurfer) | atlas annotations, labeled volume on the grid of the prepared T1 |
| `fs_masks`, `fs_surfaces`, `fs_parcels`, `fs_deformations`, `fs_segmentation_json` | package image (freesurfer) | `segmentation/` |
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
`snakemake --touch` records the params without running anything. Results built before
`resample_mm` had a default rerun all their jobs once, also when the scan has 1 mm
voxels and the prepared image stays the same. Use `--touch` there only if
`<results_dir>/<sample>/<sample>.nii` has 1 mm voxels; otherwise let them rerun, or
set `resample_mm: null`.

The schemas in `workflow/schemas/` check the config and the sample sheet when
the workflow starts. `common.smk` checks what a schema can't: the SHA256 digests
(an unquoted digest of digits is read as a number by YAML), that a sample with the
key `spm` has backend `spm`, that `spm: atra` has config `spm: atra_home`, and that
samples with backend `freesurfer` have config `freesurfer: license`, an existing file,
unless the engine is `none`, `results_dir`, `freesurfer: subjects_dir` and
`freesurfer: license` without whitespace, and a `freesurfer: subjects_dir` that is
no file.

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
