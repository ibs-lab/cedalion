"""Minimal ONNX Runtime helpers for deep-learning fNIRS artifact detection."""

from __future__ import annotations

import json
import os
from fractions import Fraction
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.signal import resample_poly


def resolve_model_path(model_path: str | Path | None) -> Path:
    """Resolve explicit model_path or fall back to bundled artifact_detector model."""
    if model_path is not None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {path}")
        return path
    try:
        from artifact_detector.segmenter import DEFAULT_ONNX

        if DEFAULT_ONNX.is_file():
            return DEFAULT_ONNX
    except ImportError:
        pass
    raise ValueError(
        "No ONNX model path provided. Pass `model_path='/path/to/model.onnx'` "
        "or install the `fnirs-artifact-detector` package."
    )


def load_session(model_path: Path):
    """Load an ONNX Runtime CPU session and parse its JSON metadata."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError(
            "onnxruntime is required for detect_artifacts_dl(). "
            "Install it with `pip install onnxruntime`."
        ) from exc

    opts = ort.SessionOptions()
    try:
        opts.intra_op_num_threads = len(os.sched_getaffinity(0))
    except AttributeError:
        opts.intra_op_num_threads = os.cpu_count() or 1

    session = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
    raw_meta = session.get_modelmeta().custom_metadata_map
    cfg = json.loads(raw_meta.get("config", "{}"))
    tile_len = int(raw_meta.get("trained_seq_len", 270))
    seg_sec = cfg.get("SEGMENT_SEC")
    trained_fs = (
        float(raw_meta["trained_fs_hz"])
        if raw_meta.get("trained_fs_hz")
        else (tile_len / float(seg_sec) if seg_sec else None)
    )
    meta = {
        "input_name": session.get_inputs()[0].name,
        "class_names": tuple(json.loads(raw_meta.get("class_names", "[]"))),
        "feature_groups": [list(g) for g in cfg.get("FEATURE_GROUPS", [[0, 1], [2, 3]])],
        "tile_len": tile_len,
        "trained_fs": trained_fs,
        "n_scale_rows": int(cfg.get("N_SCALE_ROWS", 1)),
        "n_premask_rows": int(cfg.get("N_PREMASK_ROWS", 1)),
        "premask": json.loads(raw_meta.get("premask", "null")),
        "decoder": json.loads(raw_meta.get("decoder", "{}")),
    }
    return session, meta


def resample_amp(amp: xr.DataArray, fs_new: float) -> xr.DataArray:
    """Polyphase-resample pint-quantified amplitude along time to fs_new."""
    amp_raw = amp.pint.dequantify()
    unit = amp_raw.attrs.get("units", "V")
    t = amp_raw.time.values.astype(float)
    fs = 1.0 / float(np.median(np.diff(t)))
    ratio = Fraction(fs_new / fs).limit_denominator(2000)
    axis = amp_raw.get_axis_num("time")

    vals = np.moveaxis(amp_raw.values.astype(np.float64), axis, -1)
    invalid = ~(vals > 0)
    if invalid.any():
        idx = np.arange(vals.shape[-1])
        for row, bad in zip(vals.reshape(-1, vals.shape[-1]), invalid.reshape(-1, vals.shape[-1])):
            if bad.any() and not bad.all():
                row[bad] = np.interp(idx[bad], idx[~bad], row[~bad])
            elif bad.all():
                row[:] = 0.0

    out = resample_poly(vals, ratio.numerator, ratio.denominator, axis=-1, padtype="line")
    fs_out = fs * ratio.numerator / ratio.denominator
    t_new = t[0] + np.arange(out.shape[-1]) / fs_out
    if invalid.any():
        nearest = np.clip(np.rint((t_new - t[0]) * fs).astype(int), 0, vals.shape[-1] - 1)
        out[invalid[..., nearest]] = 0.0

    coords = {k: c for k, c in amp_raw.coords.items() if "time" not in c.dims}
    coords["time"] = ("time", t_new, amp_raw.time.attrs)
    if "samples" in amp_raw.coords:
        coords["samples"] = ("time", np.arange(out.shape[-1]))
    attrs = {k: v for k, v in amp_raw.attrs.items() if k != "units"}
    da = xr.DataArray(np.moveaxis(out, -1, axis), dims=amp_raw.dims, coords=coords, attrs=attrs)
    return da.pint.quantify(unit)


def sci_psp_premask(amp: xr.DataArray, settings: dict) -> np.ndarray:
    """Compute [n_channel, n_time] bool low-quality pre-mask via SCI, PSP, and SNR."""
    from cedalion import units
    from . import quality

    t = amp.pint.dequantify().time.values.astype(float)
    _, sci_ok = quality.sci(amp, settings["window_sec"] * units.s, settings["sci_min"])
    _, psp_ok = quality.psp(amp, settings["window_sec"] * units.s, settings["psp_min"])
    _, snr_ok = quality.snr(amp, snr_thresh=settings["snr_min"])
    bad = ~(sci_ok & psp_ok)
    try:
        times = bad.time.pint.dequantify().values.astype(float)
    except Exception:
        times = bad.time.values.astype(float)

    # Shift trailing rolling window timestamps to window starts and drop the first partial window.
    ws = float(times[1] - times[0])
    starts = times[1:] - ws
    bad_v = bad.transpose("channel", "time").values[:, 1:]
    snr_map = dict(
        zip(
            [str(c) for c in snr_ok.channel.values],
            snr_ok.transpose("channel", "wavelength").values.all(axis=1),
        )
    )
    bad_chans = [str(c) for c in bad.channel.values]
    channels = [str(c) for c in amp.channel.values]

    mask = np.zeros((len(channels), len(t)), dtype=bool)
    for ci, ch in enumerate(channels):
        if not snr_map.get(ch, True):
            continue
        for s0 in starts[bad_v[bad_chans.index(ch)]]:
            mask[ci, np.searchsorted(t, s0, "left") : np.searchsorted(t, s0 + ws, "left")] = True
    return mask


def prepare_tiles(segments: np.ndarray, premask: np.ndarray | None, meta: dict) -> np.ndarray:
    """Build [B, 1, 7, T] model input: normalized amp/OD + zero mask + OD scale + pre-mask."""
    seg = np.asarray(segments, dtype=np.float32)
    norm = np.empty_like(seg)
    for rows in meta["feature_groups"]:
        block = seg[:, rows, :]
        block = block - block.mean(axis=-1, keepdims=True)
        scale = np.abs(block).max(axis=(-2, -1), keepdims=True)
        norm[:, rows, :] = block / (scale + 1e-8)

    rows_list = [norm, np.zeros_like(norm[:, :1, :])]
    if meta["n_scale_rows"] == 1:
        od = seg[:, 2:4, :].astype(np.float64)
        od_scale = np.log10(np.abs(od - od.mean(axis=-1, keepdims=True)).max(axis=(-2, -1)) + 1e-8)
        val = np.clip((od_scale + 1.5) / 1.5, -3.0, 3.0).astype(np.float32)
        rows_list.append(np.repeat(val[:, None, None], seg.shape[-1], axis=-1))
    if meta["n_premask_rows"]:
        pm = np.asarray(premask, dtype=np.float32).reshape(seg.shape[0], 1, seg.shape[-1])
        rows_list.append((pm > 0.5).astype(np.float32))
    return np.concatenate(rows_list, axis=1)[:, None]


def predict_recording(
    session,
    meta: dict,
    amp: np.ndarray,
    od: np.ndarray,
    premask: np.ndarray | None,
    overlap: bool = False,
    batch_size: int = 256,
) -> np.ndarray:
    """Run tiled ONNX forward pass over [n_ch, 2, N] amp/OD -> [n_ch, N, n_classes] probs."""
    n_ch, _, n = amp.shape
    tile = min(meta["tile_len"], n)
    starts = [0] if n <= tile else list(range(0, n - tile + 1, tile))
    if starts[-1] + tile < n:
        starts.append(n - tile)
    if overlap and n > tile:
        starts += list(range(tile // 2, n - tile + 1, tile))

    signal = np.concatenate([amp, od], axis=1)
    tiles = np.stack([signal[:, :, s : s + tile] for s in starts], axis=1).reshape(-1, 4, tile)
    pm_tiles = None
    if premask is not None:
        pm_tiles = np.stack([premask[:, s : s + tile] for s in starts], axis=1).reshape(-1, tile)

    n_classes = len(meta["class_names"])
    probs = np.empty((len(tiles), tile, n_classes), dtype=np.float32)
    for i in range(0, len(tiles), batch_size):
        pm_batch = None if pm_tiles is None else pm_tiles[i : i + batch_size]
        x = prepare_tiles(tiles[i : i + batch_size], pm_batch, meta)
        logits = session.run(None, {meta["input_name"]: x})[0]
        z = logits - logits.max(axis=-1, keepdims=True)
        e = np.exp(z)
        probs[i : i + batch_size] = e / e.sum(axis=-1, keepdims=True)

    probs = probs.reshape(n_ch, len(starts), tile, n_classes)
    w = np.minimum(np.arange(tile) + 0.5, tile - np.arange(tile) - 0.5).astype(np.float32)
    out = np.zeros((n_ch, n, n_classes), dtype=np.float32)
    weight = np.zeros(n, dtype=np.float32)
    for j, s in enumerate(starts):
        out[:, s : s + tile] += probs[:, j] * w[:, None]
        weight[s : s + tile] += w
    return out / weight[None, :, None]


def _runs(row: np.ndarray):
    d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
    return zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))


def decode(probs: np.ndarray, amp: np.ndarray, fs: float, meta: dict) -> np.ndarray:
    """Decode class probabilities [n_ch, N, n_classes] into class indices [n_ch, N]."""
    names = list(meta["class_names"])
    d = meta["decoder"]
    p = np.array(probs, dtype=np.float32)
    if not d:
        return p.argmax(axis=-1).astype(np.int8)

    mot, sat = names.index("motion"), names.index("saturation")
    amp_max = amp.max(axis=-2)
    if d.get("sat_rel_min") is not None:
        ref = float(np.nanmax(amp_max))
        p[..., sat] = np.where(amp_max >= d["sat_rel_min"] * ref, p[..., sat], -np.inf)
    if d.get("tau_lq") is not None and "low_quality" in names:
        lq = names.index("low_quality")
        p[..., lq] = np.where(probs[..., lq] >= d["tau_lq"], p[..., lq], -np.inf)

    p_motion = probs[..., mot]
    if d.get("renorm_low_quality") and "low_quality" in names:
        p_motion = p_motion / np.maximum(1.0 - probs[..., names.index("low_quality")], 1e-6)

    gap = int(round(d["merge_gap_sec"] * fs))
    min_len = int(round(d["min_motion_sec"] * fs))
    min_pk = int(round((d.get("min_peak_sec") or 0.0) * fs))
    peak_tau = d.get("peak_tau")

    is_motion = np.array(p_motion > d["tau_motion"], dtype=bool)
    n = is_motion.shape[-1]
    for k, row in enumerate(is_motion):
        for s, e in _runs(~row):
            if s > 0 and e < n and e - s < gap:
                row[s:e] = True
        for s, e in _runs(row):
            if s > 0 and e < n and e - s < min_len:
                if peak_tau is not None and e - s >= min_pk and float(p_motion[k, s:e].max()) >= peak_tau:
                    continue
                row[s:e] = False

    p[..., mot] = -np.inf
    return np.where(is_motion, mot, p.argmax(axis=-1)).astype(np.int8)
