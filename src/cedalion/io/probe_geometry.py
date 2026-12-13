"""Module for reading and writing probe geometry files."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh
import xarray as xr
import scipy.io

import cedalion
import cedalion.typing as cdt
import cedalion.utils as utils
from cedalion.dataclasses import PointType, TrimeshSurface, build_labeled_points


def load_tsv(tsv_fname: str, crs: str=None, units: str=None) -> xr.DataArray:
    """Load a tsv file containing optodes or landmarks.

    This function reads tsv-files with a column layout that differs from the
    NIRS-BIDS standard.

    Args:
        tsv_fname: Path to the tsv file.
        crs: Coordinate reference system of the points if not in the file header.
        units: Units of the points if not in the file header.

    Returns:
        xr.DataArray containing the optodes or landmarks with ``label``, ``type``,
        and positional dimensions.
    """
    # load the tsv file without header
    data = pd.read_csv(tsv_fname, sep="\t", header=None)
    if data.values[0][0] == 'sourceIndex':
        # tsv file contains a meas_list (with header)
        return pd.read_csv(tsv_fname, sep="\t")
    elif data.values[0][0] == 'labels':
        # tsv file contains a header
        data = pd.read_csv(tsv_fname, sep="\t")
    else:
        datadict = {'labels': data.iloc[:, 0],
                    'X': data.iloc[:, 1],
                    'Y': data.iloc[:, 2],
                    'Z': data.iloc[:, 3]}
        if len(data.columns) > 4:
            datadict['PointType'] = data.iloc[:, 4]
        data = datadict

    # parse crs and units
    for k in data.keys():
        if k.startswith("crs"):
            crs = k.split("=")[1].strip()
            data = data.drop(k, axis=1)
        if k.startswith("units"):
            units = k.split("=")[1].strip()
            data = data.drop(k, axis=1)

    for k in ["labels", "X", "Y", "Z"]:
        if k not in data.keys():
            raise ValueError(f"Missing {k} in tsv file")

    # parse labels
    labels = data["labels"].values

    # parse types
    types = []
    if 'PointType' in data.keys():
        for t in data.get('PointType', ''):
            if t.endswith('SOURCE'):
                types.append(PointType(1)) # sources
            elif t.endswith('DETECTOR'):
                types.append(PointType(2)) # detectors
            elif t.endswith('LANDMARK'):
                types.append(PointType(3)) # landmarks
            elif t.endswith('ELECTRODE'):
                types.append(PointType(4)) # electrodes
            else:
                types.append(PointType(0)) # unknown
    else:
        # try to detect point types if not in the file
        for lab in labels:
            if lab[0] == 'S':
                types.append(PointType(1)) # sources
            elif lab[0] == 'D':
                types.append(PointType(2)) # detectors
            elif lab in ['NAS', 'Nz', 'Iz', 'LPA', 'RPA']:
                types.append(PointType(3)) # landmarks
            elif lab[0] in ["A", "C", "F", "I", "N", "O", "P", "T"]:
                types.append(PointType(4))  # electrodes
            else:
                types.append(PointType(0))  # unknown

    # parse data
    data = np.array([data["X"].values, data["Y"].values, data["Z"].values]).T

    # convert to xarray DataArray
    geo3d = build_labeled_points(data, labels=labels, crs=crs, types=types, units=units)
    return geo3d


def export_to_tsv(tsv_filename, points):
    """Export optodes, fiducials, landmarks, electrodes, or measurement lists to tsv.

    This function writes tsv-files with a column layout that differs from the
    NIRS-BIDS standard.

    Args:
        tsv_filename: Path to the output tsv file.
        points: Points to save. Either an :class:`xr.DataArray` (optodes /
            landmarks / electrodes) or a :class:`pd.DataFrame` (measurement list).
    """
    # if measurement list, save it as tsv using pandas
    if isinstance(points, pd.DataFrame):
        points.to_csv(tsv_filename, sep="\t", index=False)
        return
    elif isinstance(points, xr.DataArray):
        # else: types are optodes, fiducials, landmarks, electrodes
        with open(tsv_filename, 'w') as f:
            labels = points.label.values
            types = points.type.values
            header = "labels\tX\tY\tZ\tPointType"
            if points.points.crs is not None:
                header += "\tcrs=%s" % points.points.crs
            if points.pint.units is not None:
                if points.pint.units == cedalion.units.mm:
                    header += "\tunits=mm"
                else:
                    header += "\tunits=%s" % points.pint.units
            f.write(header + "\n")

            points = np.array(points.to_numpy())
            for lbl, p, t in zip(labels, points, types):
                f.write("%s\t%f\t%f\t%f\t%s\n" % (lbl, p[0], p[1], p[2], str(t)))
    else:
        raise ValueError("Unknown points type: %s" % type(points))
    return





def read_mrk_json(fname: str, crs: str) -> xr.DataArray:
    """Read a JSON file containing landmarks (3D Slicer ``.mrk.json`` format).

    Args:
        fname: Path to the JSON file.
        crs: Coordinate reference system of the landmarks.

    Returns:
        xr.DataArray containing landmark positions with ``label`` and ``type``
        coordinates, quantified with pint units.
    """
    with open(fname) as fin:
        x = json.load(fin)

    units = []
    labels = []
    positions = []
    types = []

    for markup in x["markups"]:
        units.append(markup["coordinateUnits"])  # FIXME handling of units

        for cp in markup["controlPoints"]:
            labels.append(cp["label"])

            # 3x3 matrix. column vectors are coordinate axes
            orientation = np.asarray(cp["orientation"]).reshape(3, 3)

            pos = cp["position"]
            positions.append(pos @ orientation)
            types.append(PointType.LANDMARK)

    unique_units = list(set(units))
    if len(unique_units) > 1:
        raise ValueError(f"more than one unit found in {fname}: {unique_units}")

    result = xr.DataArray(
        positions,
        dims=["label", crs],
        coords={"label": ("label", labels), "type": ("label", types)},
        attrs={"units": unique_units[0]},
    )

    result = result.pint.quantify()

    return result


# coordinateSystem values of a markup file whose positions are RAS mm; LPS files
# are converted, anything else is rejected
RAS_LIKE_SYSTEMS = {"RAS", "SCANNER_RAS", "WORLD", "MNI", "MNI152", "MNI305"}


def read_fiducials(fname: str | Path) -> tuple[xr.DataArray, str]:
    """Fiducials of a Slicer markup file in RAS mm, and the file's CRS name.

    ``read_mrk_json`` ignores the file's ``coordinateSystem``. An ``LPS`` file is
    converted here (x and y point the other way); a system that is not RAS-like is
    rejected.

    Args:
        fname: Path to the ``.mrk.json`` file.

    Returns:
        The points with dims ``("label", "ras")`` in the file's units, and the CRS
        name: ``"ras"`` for an LPS file, else the lower-case ``coordinateSystem``.

    Raises:
        ValueError: If the file mixes coordinate systems or uses an unknown one.
    """
    with open(fname) as fin:
        markups = json.load(fin)["markups"]
    systems = {str(m.get("coordinateSystem", "")).upper() for m in markups}
    if len(systems) != 1:
        raise ValueError(f"{fname}: expected one coordinateSystem, got {systems}.")
    system = systems.pop()
    points = read_mrk_json(str(fname), crs="ras")
    if system == "LPS":
        points = points * xr.DataArray([-1.0, -1.0, 1.0], dims=["ras"])
    elif system not in RAS_LIKE_SYSTEMS:
        raise ValueError(
            f"{fname}: coordinateSystem {system!r} is neither LPS nor one of "
            f"{sorted(RAS_LIKE_SYSTEMS)}."
        )
    return points, ("ras" if system == "LPS" else system.lower())


def save_mrk_json(fname: str, landmarks: xr.DataArray, crs: str):
    """Save landmarks to a 3D Slicer ``.mrk.json`` file.

    Args:
        fname: Path to the output JSON file.
        landmarks: Landmark positions as an xr.DataArray with ``label`` coordinate.
        crs: Coordinate reference system name to embed in the file.
    """
    control_points = [{"id": i,
                       "label": lm.label.item(),
                       "position": list(np.array(landmarks[i])),
                       "orientation": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                       }
                      for i, lm in enumerate(landmarks)]
    data_dict = {"@schema": "https://raw.githubusercontent.com/slicer/slicer/master/Modules/Loadable/Markups/Resources/Schema/markups-schema-v1.0.3.json",
                 "markups": [{
                     "type": "Fiducial",
                     "coordinateSystem": crs,
                     "coordinateUnits": "mm", #landmark.units,
                     "controlPoints": control_points,
                     }]}
    json.dump(data_dict, open(fname, "w"), indent=2)


def read_digpts(fname: str, units: str="mm") -> xr.DataArray:
    """Read a file containing digitized 3D points.

    Each line must have the format ``label: x y z``.

    Args:
        fname: Path to the digitized-points file.
        units: Physical units of the coordinates (default: ``"mm"``).

    Returns:
        xr.DataArray with dimensions ``["label", "pos"]``, quantified with pint units.
    """
    with open(fname) as fin:
        lines = fin.readlines()

    labels = []
    coordinates = []

    for line in lines:
        label, coords = line.strip().split(":")
        coords = list(map(float, coords.split()))
        coordinates.append(coords)
        labels.append(label)

    result = xr.DataArray(
        coordinates,
        dims=["label", "pos"],
        coords={"label": labels},
        attrs={"units": units},
    )
    result = result.pint.quantify()

    return result


def read_einstar_obj(
    fname: str,
    crs: str = "digitized",
    units=cedalion.units.mm,
) -> TrimeshSurface:
    """Read a textured triangle mesh (Einstar, Scaniverse, ...).

    Args:
        fname: Path to the ``.obj`` mesh file.
        crs: Coordinate reference system tag. Defaults to ``"digitized"``.
        units: Units of the vertex coordinates in the file. Defaults to
            millimetres (Einstar convention). Pass e.g. ``cedalion.units.m``
            for Scaniverse exports.

    Returns:
        TrimeshSurface in the given CRS and units.
    """
    mesh = trimesh.load(fname)
    return TrimeshSurface(mesh, crs=crs, units=units)


def read_fieldtrip_elc(fname : Path | str) -> cdt.LabeledPoints:
    """Read electrode positions from a FieldTrip ``.elc`` file.

    Args:
        fname: Path to the ``.elc`` file.

    Returns:
        LabeledPoints with electrode positions, ``label`` and ``type`` coordinates,
        and pint units derived from the file header.
    """
    section = "header"

    crs : str = None
    npoints : int = 0
    units : str = None
    coordinates = []
    labels = []

    with open(fname, "r") as fin:
        for line in fin:
            line = line.strip()

            if line.startswith("#"):
                continue
            if line == "Positions":
                section = "positions"
                continue
            if line == "Labels":
                section = "labels"
                continue

            if section == "header":
                if line.startswith("ReferenceLabel"):
                    crs = line.split()[1]
                    continue
                if line.startswith("UnitPosition"):
                    units = line.split()[1]
                    continue
                if line.startswith("NumberPositions"):
                    npoints = int(line.split()[1])
                    continue
            elif section == "positions":
                coordinates.append(np.asarray([float(i) for i in line.split()]))
            elif section == "labels":
                labels.append(line)

    assert len(coordinates) == npoints
    assert len(labels) == npoints
    assert crs is not None
    assert units is not None

    coordinates = np.vstack(coordinates)

    return build_labeled_points(
        coordinates,
        crs=crs,
        units = units,
        labels = labels,
        types=[PointType.LANDMARK]*npoints
    )


def read_sd(fname : Path | str, crs="av") -> cdt.LabeledPoints:
    """Read optode positions from a Homer/AtlasViewer ``.mat`` SD file.

    Args:
        fname: Path to the ``.mat`` SD file.
        crs: Coordinate reference system label to assign (default: ``"av"``).

    Returns:
        LabeledPoints with source, detector, and landmark positions.
    """
    x = scipy.io.loadmat(fname, squeeze_me=True)
    lm_pos = x["SD"]["Landmarks"][()][()][()]["pos"]
    lm_labels = x["SD"]["Landmarks"][()][()][()]["labels"]
    src_pos = x["SD"]["SrcPos3D"][()]
    det_pos = x["SD"]["DetPos3D"][()]
    units = x["SD"]["SpatialUnit"][()]

    nsrc = len(src_pos)
    ndet = len(det_pos)
    nlm = len(lm_pos)

    src_labels = utils.zero_padded_numbers(range(1, nsrc + 1), prefix="S")
    det_labels = utils.zero_padded_numbers(range(1, ndet + 1), prefix="D")

    coords = np.vstack((src_pos, det_pos, lm_pos))

    return build_labeled_points(
        coords,
        crs=crs,
        units=units,
        labels=np.hstack((src_labels, det_labels, lm_labels)),
        types=(
            [PointType.SOURCE] * nsrc
            + [PointType.DETECTOR] * ndet
            + [PointType.LANDMARK] * nlm
        ),
    )
