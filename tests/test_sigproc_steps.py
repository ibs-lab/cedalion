"""Tests for preprocessing step adapters."""

import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from cedalion import units
import cedalion.data
import cedalion.dataclasses as cdc
import cedalion.nirs.cw
import cedalion.sigproc.steps as steps


class DummyRecording(dict):
    """Minimal recording-like object needed by step adapter tests."""

    def __init__(self):
        super().__init__()
        self.geo3d = object()


def _make_timeseries(
    channels=("ch1", "ch2", "ch3"),
    wavelengths=(760.0, 850.0),
    times=(0.0, 1.0, 2.0, 3.0),
):
    """Create a small deterministic amplitude time series."""
    values = np.ones(
        (len(channels), len(wavelengths), len(times)),
        dtype=float,
    )

    return xr.DataArray(
        values,
        dims=("channel", "wavelength", "time"),
        coords={
            "channel": list(channels),
            "wavelength": list(wavelengths),
            "time": list(times),
        },
    )


def _make_context(ts, step_name):
    """Create a preprocessing context with lightweight test containers."""
    return steps.Context(
        rec=DummyRecording(),
        sidecar={},
        ts=ts,
        step_name=step_name,
    )


def test_collapse_channel_mask_collapses_non_channel_dimensions():
    """Require all values across non-channel dimensions to be clean."""
    mask = xr.DataArray(
        [
            [True, True],
            [True, False],
            [False, False],
        ],
        dims=("channel", "wavelength"),
        coords={
            "channel": ["ch1", "ch2", "ch3"],
            "wavelength": [760.0, 850.0],
        },
    )

    result = steps._collapse_channel_mask(mask)

    expected = xr.DataArray(
        [True, False, False],
        dims=("channel",),
        coords={"channel": ["ch1", "ch2", "ch3"]},
    )

    xr.testing.assert_equal(result, expected)


def test_collapse_channel_mask_requires_channel_dimension():
    """Reject masks that cannot be reduced to channel quality."""
    mask = xr.DataArray(
        [True, False],
        dims=("wavelength",),
        coords={"wavelength": [760.0, 850.0]},
    )

    with pytest.raises(
        ValueError,
        match="must contain a channel dimension",
    ):
        steps._collapse_channel_mask(mask)


def test_dpf_from_config():
    """Turn DPFs from a dict or a list into a DataArray; keep None."""
    assert steps.dpf_from_config(None, [760.0, 850.0]) is None

    from_dict = steps.dpf_from_config({850.0: 5.0, 760.0: 6.0})
    assert from_dict.dims == ("wavelength",)
    assert from_dict.wavelength.values.tolist() == [850.0, 760.0]
    assert from_dict.values.tolist() == [5.0, 6.0]

    from_list = steps.dpf_from_config((6.0, 5.0), np.array([760.0, 850.0]))
    assert from_list.wavelength.values.tolist() == [760.0, 850.0]
    assert from_list.values.tolist() == [6.0, 5.0]


@pytest.mark.parametrize(
    "dpf, wavelengths, error, match",
    [
        ((6.0, 6.0), None, ValueError, "need wavelengths"),
        ((6.0, 6.0, 6.0), [760.0, 850.0], ValueError, "3 DPF values for 2"),
        (6.0, [760.0, 850.0], TypeError, "got float"),
    ],
)
def test_dpf_from_config_rejects_invalid_input(dpf, wavelengths, error, match):
    """Reject DPF lists without matching wavelengths and unsupported types."""
    with pytest.raises(error, match=match):
        steps.dpf_from_config(dpf, wavelengths)


@pytest.mark.parametrize(
    "dpf, conc_units",
    [
        (None, "micromolar * mm"),
        ((6.0, 6.0), "micromolar"),
        ({760.0: 6.0, 850.0: 6.0}, "micromolar"),
    ],
)
def test_od2conc_adapter_converts_dpf(dpf, conc_units):
    """Pass DPFs from the configuration to od2conc; skip pathlength without DPFs."""
    rec =cedalion.data.get_snirf_test_data()[0]
    od = cedalion.nirs.cw.int2od(rec["amp"])
    ctx = steps.Context(rec=rec, sidecar={}, ts=od, step_name="conc")

    steps.PREPROC_STEP_ADAPTERS["od2conc"](ctx, dpf=dpf)

    assert rec["conc"].pint.units == units.Unit(conc_units)
    expected = cedalion.nirs.cw.od2conc(
        od, rec.geo3d, steps.dpf_from_config(dpf, od.wavelength.values)
    )
    xr.testing.assert_allclose(rec["conc"], expected)


def test_snr_adapter_stores_metric_and_mask(monkeypatch):
    """Store SNR diagnostics without modifying the current time series."""
    ts = _make_timeseries()
    ctx = _make_context(ts, "snr")

    snr_values = xr.DataArray(
        [
            [10.0, 11.0],
            [4.0, 3.0],
            [8.0, 9.0],
        ],
        dims=("channel", "wavelength"),
        coords={
            "channel": ts.channel,
            "wavelength": ts.wavelength,
        },
    )

    snr_mask = snr_values > 5.0

    def fake_snr(amplitudes, *, snr_thresh):
        assert amplitudes is ts
        assert snr_thresh == 5.0
        return snr_values, snr_mask

    monkeypatch.setattr(
        steps.cedalion.sigproc.quality,
        "snr",
        fake_snr,
    )

    steps._snr(ctx, snr_thresh=5.0)

    xr.testing.assert_equal(ctx.sidecar["snr"], snr_values)
    xr.testing.assert_equal(ctx.sidecar["snr_mask"], snr_mask)

    assert ctx.rec == {}


def test_gvtd_adapter_stores_trace_mask_and_threshold(monkeypatch):
    """Store all information required to reproduce the GVTD report."""
    ts = _make_timeseries()
    ctx = _make_context(ts, "gvtd_before")

    gvtd_values = xr.DataArray(
        [0.0, 0.1, 0.4, 0.2],
        dims=("time",),
        coords={"time": ts.time},
    )
    gvtd_mask = gvtd_values < 0.3
    gvtd_threshold = xr.DataArray(0.3)

    def fake_gvtd(amplitudes, *, stat_type, n_std):
        assert amplitudes is ts
        assert stat_type == "histogram_mode"
        assert n_std == 10
        return gvtd_values, gvtd_mask

    def fake_threshold(values, *, stat_type, n_std):
        assert values is gvtd_values
        assert stat_type == "histogram_mode"
        assert n_std == 10
        return gvtd_threshold

    monkeypatch.setattr(
        steps.cedalion.sigproc.quality,
        "gvtd",
        fake_gvtd,
    )
    monkeypatch.setattr(
        steps.cedalion.sigproc.quality,
        "_get_gvtd_threshold",
        fake_threshold,
    )

    steps._gvtd(
        ctx,
        stat_type="histogram_mode",
        n_std=10,
    )

    xr.testing.assert_equal(
        ctx.sidecar["gvtd_before"],
        gvtd_values,
    )
    xr.testing.assert_equal(
        ctx.sidecar["gvtd_before_mask"],
        gvtd_mask,
    )
    xr.testing.assert_equal(
        ctx.sidecar["gvtd_before_threshold"],
        gvtd_threshold,
    )


def test_gvtd_from_od_reconstructs_relative_amplitude(monkeypatch):
    """Convert OD back to relative amplitude before calculating GVTD."""
    od_values = np.array(
        [
            [
                [0.0, 0.1, 0.2, 0.3],
                [0.2, 0.3, 0.4, 0.5],
            ],
            [
                [0.1, 0.2, 0.3, 0.4],
                [0.3, 0.4, 0.5, 0.6],
            ],
            [
                [0.2, 0.3, 0.4, 0.5],
                [0.4, 0.5, 0.6, 0.7],
            ],
        ]
    )

    od = xr.DataArray(
        od_values,
        dims=("channel", "wavelength", "time"),
        coords={
            "channel": ["ch1", "ch2", "ch3"],
            "wavelength": [760.0, 850.0],
            "time": [0.0, 1.0, 2.0, 3.0],
        },
    ).pint.quantify("dimensionless")

    ctx = _make_context(od, "gvtd_after")

    gvtd_values = xr.DataArray(
        [0.0, 0.1, 0.2, 0.1],
        dims=("time",),
        coords={"time": od.time},
    )
    gvtd_mask = xr.DataArray(
        [True, True, False, True],
        dims=("time",),
        coords={"time": od.time},
    )
    gvtd_threshold = xr.DataArray(0.15)

    captured = {}

    def fake_gvtd(amplitudes, *, stat_type, n_std):
        captured["amplitudes"] = amplitudes
        assert stat_type == "histogram_mode"
        assert n_std == 10
        return gvtd_values, gvtd_mask

    monkeypatch.setattr(
        steps.cedalion.sigproc.quality,
        "gvtd",
        fake_gvtd,
    )
    monkeypatch.setattr(
        steps.cedalion.sigproc.quality,
        "_get_gvtd_threshold",
        lambda values, *, stat_type, n_std: gvtd_threshold,
    )

    steps._gvtd_from_od(
        ctx,
        stat_type="histogram_mode",
        n_std=10,
    )

    relative_amp = captured["amplitudes"]

    assert relative_amp.pint.units == units.dimensionless

    np.testing.assert_allclose(
        relative_amp.pint.dequantify().values,
        np.exp(-od.pint.dequantify().values),
    )

    xr.testing.assert_equal(
        ctx.sidecar["gvtd_after"],
        gvtd_values,
    )
    xr.testing.assert_equal(
        ctx.sidecar["gvtd_after_mask"],
        gvtd_mask,
    )
    xr.testing.assert_equal(
        ctx.sidecar["gvtd_after_threshold"],
        gvtd_threshold,
    )


def test_log_variance_calculates_log10_temporal_variance():
    """Calculate variance over time and convert nonfinite values to NaN."""
    values = np.array(
        [
            [
                [1.0, 2.0, 3.0, 4.0],
                [5.0, 5.0, 5.0, 5.0],
            ],
            [
                [2.0, 4.0, 6.0, 8.0],
                [1.0, 3.0, 5.0, 7.0],
            ],
        ]
    )

    ts = xr.DataArray(
        values,
        dims=("channel", "wavelength", "time"),
        coords={
            "channel": ["ch1", "ch2"],
            "wavelength": [760.0, 850.0],
            "time": [0.0, 1.0, 2.0, 3.0],
        },
    )

    ctx = _make_context(ts, "od_variance_corrected")

    steps._log_variance(ctx)

    expected_variance = values.var(axis=2)

    with np.errstate(
        divide="ignore",
        invalid="ignore",
    ):
        expected = np.log10(expected_variance)

    expected[~np.isfinite(expected)] = np.nan

    result = ctx.sidecar["od_variance_corrected"]

    assert result.dims == ("channel", "wavelength")

    np.testing.assert_allclose(
        result.values,
        expected,
        equal_nan=True,
    )


def test_prune_stores_diagnostics_and_drops_bad_channels(monkeypatch):
    """Drop rejected channels while retaining diagnostics for all channels."""
    ts = _make_timeseries()
    ctx = _make_context(ts, "amp_pruned")

    channels = ts.channel.values
    wavelengths = ts.wavelength.values
    times = ts.time.values

    snr_values = xr.DataArray(
        [
            [10.0, 10.0],
            [2.0, 2.0],
            [10.0, 10.0],
        ],
        dims=("channel", "wavelength"),
        coords={
            "channel": channels,
            "wavelength": wavelengths,
        },
    )
    snr_mask = snr_values > 5.0

    sd_dist = xr.DataArray(
        [20.0, 20.0, 20.0],
        dims=("channel",),
        coords={"channel": channels},
    )
    sd_mask = xr.DataArray(
        [True, True, True],
        dims=("channel",),
        coords={"channel": channels},
    )

    mean_amp = xr.DataArray(
        np.full((3, 2), 0.5),
        dims=("channel", "wavelength"),
        coords={
            "channel": channels,
            "wavelength": wavelengths,
        },
    )
    amp_mask = xr.DataArray(
        np.ones((3, 2), dtype=bool),
        dims=("channel", "wavelength"),
        coords={
            "channel": channels,
            "wavelength": wavelengths,
        },
    )

    sci_values = xr.DataArray(
        np.ones((3, 4)),
        dims=("channel", "time"),
        coords={
            "channel": channels,
            "time": times,
        },
    )
    sci_mask = xr.DataArray(
        [
            [True, True, True, True],
            [True, True, True, True],
            [True, False, False, False],
        ],
        dims=("channel", "time"),
        coords={
            "channel": channels,
            "time": times,
        },
    )

    psp_values = xr.DataArray(
        np.ones((3, 4)),
        dims=("channel", "time"),
        coords={
            "channel": channels,
            "time": times,
        },
    )
    psp_mask = xr.DataArray(
        np.ones((3, 4), dtype=bool),
        dims=("channel", "time"),
        coords={
            "channel": channels,
            "time": times,
        },
    )

    monkeypatch.setattr(
        steps.cedalion.sigproc.quality,
        "snr",
        lambda amplitudes, *, snr_thresh: (
            snr_values,
            snr_mask,
        ),
    )
    monkeypatch.setattr(
        steps.cedalion.sigproc.quality,
        "sd_dist",
        lambda amplitudes, geo3d, *, sd_range: (
            sd_dist,
            sd_mask,
        ),
    )
    monkeypatch.setattr(
        steps.cedalion.sigproc.quality,
        "mean_amp",
        lambda amplitudes, *, amp_range: (
            mean_amp,
            amp_mask,
        ),
    )
    monkeypatch.setattr(
        steps.cedalion.sigproc.quality,
        "sci",
        lambda amplitudes, window_length, sci_thresh: (
            sci_values,
            sci_mask,
        ),
    )
    monkeypatch.setattr(
        steps.cedalion.sigproc.quality,
        "psp",
        lambda amplitudes, window_length, psp_thresh: (
            psp_values,
            psp_mask,
        ),
    )

    captured = {}

    def fake_prune_ch(
        amplitudes,
        masks,
        operator,
        flag_drop,
    ):
        assert amplitudes is ts
        assert operator == "all"
        assert flag_drop is True

        captured["mask"] = masks[0]

        return (
            amplitudes.sel(channel=["ch1"]),
            ["ch2", "ch3"],
        )

    monkeypatch.setattr(
        steps.cedalion.sigproc.quality,
        "prune_ch",
        fake_prune_ch,
    )

    steps._prune(
        ctx,
        snr_thresh=5.0,
        sd_thresh_min=1 * units.mm,
        sd_thresh_max=45 * units.mm,
        amp_thresh_min=0.001,
        amp_thresh_max=0.84,
        window_length=5 * units.s,
        sci_thresh=0.6,
        psp_thresh=0.1,
        perc_time_clean_thresh=0.6,
        use_sci=True,
        use_psp=False,
    )

    np.testing.assert_array_equal(
        captured["mask"].values,
        [True, False, False],
    )

    assert ctx.rec["amp_pruned"].channel.values.tolist() == ["ch1"]

    expected_sidecar_entries = {
        "amp_pruned_snr",
        "amp_pruned_snr_mask",
        "amp_pruned_sd_dist",
        "amp_pruned_sd_mask",
        "amp_pruned_mean_amp",
        "amp_pruned_amp_mask",
        "amp_pruned_sci",
        "amp_pruned_sci_mask",
        "amp_pruned_psp",
        "amp_pruned_psp_mask",
        "amp_pruned_time_clean_fraction",
        "amp_pruned_time_clean_mask",
        "amp_pruned_initial_mask",
        "amp_pruned_mask",
        "amp_pruned_reason",
    }

    assert expected_sidecar_entries <= set(ctx.sidecar)

    np.testing.assert_array_equal(
        ctx.sidecar["amp_pruned_mask"].values,
        [True, False, False],
    )

    reason = ctx.sidecar["amp_pruned_reason"]

    assert reason.dims == ("channel",)
    assert reason.sel(channel="ch1").item() == 0

    assert set(np.unique(reason.values)) <= {
        0,
        1,
        2,
        3,
        4,
        5,
    }


def test_prune_rejects_invalid_clean_fraction():
    """Reject a clean-time threshold outside the valid probability range."""
    ts = _make_timeseries()
    ctx = _make_context(ts, "amp_pruned")

    with pytest.raises(
        ValueError,
        match="perc_time_clean_thresh",
    ):
        steps._prune(
            ctx,
            snr_thresh=5.0,
            sd_thresh_min=1 * units.mm,
            sd_thresh_max=45 * units.mm,
            amp_thresh_min=0.001,
            amp_thresh_max=0.84,
            window_length=5 * units.s,
            sci_thresh=0.6,
            psp_thresh=0.1,
            perc_time_clean_thresh=1.1,
            use_sci=True,
            use_psp=False,
        )


def test_preprocess_normalizes_landmarks_and_stores_config(
    tmp_path,
    monkeypatch,
):
    """Preprocess applies landmark normalization and records its configuration."""
    class FakePreprocessRecording:
        def __init__(self):
            self.timeseries = {
                "amp": _make_timeseries(),
            }
            self.geo3d = object()
            self.stim = None

        def __getitem__(self, name):
            return self.timeseries[name]

    rec = FakePreprocessRecording()
    original_geo3d = rec.geo3d
    normalized_geo3d = object()
    normalization_calls = []
    written = []

    def fake_normalize_landmarks_labels(geo3d):
        normalization_calls.append(geo3d)
        return normalized_geo3d

    monkeypatch.setattr(
        steps.cedalion.io,
        "read_snirf",
        lambda *args, **kwargs: [rec],
    )

    monkeypatch.setattr(
        steps.cedalion.io,
        "write_snirf",
        lambda path, recording: written.append((path, recording)),
    )

    monkeypatch.setattr(
        steps,
        "normalize_landmarks_labels",
        fake_normalize_landmarks_labels,
    )

    preprocess_steps = [
        {
            "name": "od",
            "method": "int2od",
            "enable": False,
        },
    ]

    output_snirf = tmp_path / "preproc.snirf"
    output_sidecar = tmp_path / "sidecar.nc"

    steps.preprocess(
        input_snirf=(tmp_path / "input.snirf"),
        input_events=None,
        input_optodes=None,
        input_coordsystem=None,
        output_snirf=output_snirf,
        output_sidecar=output_sidecar,
        methods=preprocess_steps,
        keep_intermediate=False,
        normalize_landmarks=True,
    )

    assert normalization_calls == [original_geo3d]
    assert rec.geo3d is normalized_geo3d
    assert written == [(output_snirf, rec)]

    with xr.open_dataset(output_sidecar) as sidecar:
        preprocess_config = json.loads(sidecar.attrs["preprocess"])

    assert preprocess_config == {
        "steps": preprocess_steps,
        "keep_intermediate": False,
        "normalize_landmarks": True,
    }


def test_preprocess_uses_bids_optodes(tmp_path, monkeypatch):
    """Probe geometry from a BIDS *_optodes.tsv replaces the SNIRF geometry."""

    class FakePreprocessRecording:
        def __init__(self):
            self.timeseries = {"amp": _make_timeseries()}
            self.geo3d = object()
            self.stim = None

        def __getitem__(self, name):
            return self.timeseries[name]

    rec = FakePreprocessRecording()
    bids_geo3d = object()
    loaded = []

    def fake_load_from_bids_optodes_tsv(fname):
        loaded.append(fname)
        return bids_geo3d

    monkeypatch.setattr(steps.cedalion.io, "read_snirf", lambda *a, **kw: [rec])
    monkeypatch.setattr(steps.cedalion.io, "write_snirf", lambda path, recording: None)
    monkeypatch.setattr(
        steps.cedalion.io.bids,
        "load_from_bids_optodes_tsv",
        fake_load_from_bids_optodes_tsv,
    )
    monkeypatch.setattr(steps, "normalize_landmarks_labels", lambda geo3d: geo3d)

    input_optodes = tmp_path / "sub-01_optodes.tsv"
    input_optodes.write_text("name\ttype\tx\ty\tz\n")

    steps.preprocess(
        input_snirf=tmp_path / "input.snirf",
        input_events=None,
        input_optodes=input_optodes,
        input_coordsystem=tmp_path / "sub-01_coordsystem.json",
        output_snirf=tmp_path / "preproc.snirf",
        output_sidecar=tmp_path / "sidecar.nc",
        methods=[{"name": "od", "method": "int2od", "enable": False}],
        normalize_landmarks=True,
    )

    assert loaded == [input_optodes]
    assert rec.geo3d is bids_geo3d


def _make_blockaverage_recording(
    conc_values,
    *,
    conc_channels,
    amp_channels=None,
    trial_type="A",
):
    """Create a minimal recording for blockaverage regression tests."""
    if amp_channels is None:
        amp_channels = conc_channels

    conc_values = np.asarray(conc_values, dtype=float)
    if conc_values.ndim == 1:
        conc_values = conc_values[None, :]

    channel_index = {
        channel: index + 1
        for index, channel in enumerate(amp_channels)
    }

    rec = cdc.Recording()

    rec["conc"] = cdc.build_timeseries(
        conc_values[:, :, None],
        dims=["channel", "time", "chromo"],
        time=np.arange(5, dtype=float),
        channel=conc_channels,
        value_units="uM",
        time_units="s",
        other_coords={
            "chromo": ["HbO"],
            "source": (
                "channel",
                [f"S{channel_index[channel]}" for channel in conc_channels],
            ),
            "detector": (
                "channel",
                [f"D{channel_index[channel]}" for channel in conc_channels],
            ),
        },
    )

    rec["amp"] = cdc.build_timeseries(
        np.ones((len(amp_channels), 5, 1), dtype=float),
        dims=["channel", "time", "wavelength"],
        time=np.arange(5, dtype=float),
        channel=amp_channels,
        value_units="V",
        time_units="s",
        other_coords={
            "wavelength": [760.0],
            "source": (
                "channel",
                [f"S{channel_index[channel]}" for channel in amp_channels],
            ),
            "detector": (
                "channel",
                [f"D{channel_index[channel]}" for channel in amp_channels],
            ),
        },
    )

    rec.stim = pd.DataFrame(
        {
            "onset": [1.0],
            "duration": [1.0],
            "value": [1.0],
            "trial_type": [trial_type],
        }
    )

    return rec


def _patch_blockaverage_io(monkeypatch, tmp_path, recordings):
    """Mock SNIRF I/O and return synthetic input paths plus written outputs."""
    input_paths = [
        tmp_path / f"run{index}.snirf"
        for index in range(1, len(recordings) + 1)
    ]
    recordings_by_path = dict(zip(input_paths, recordings, strict=True))

    written = []

    monkeypatch.setattr(
        steps.cedalion.io,
        "read_snirf",
        lambda fname: [recordings_by_path[fname]],
    )
    monkeypatch.setattr(
        steps.cedalion.io,
        "write_snirf",
        lambda path, recording: written.append((path, recording)),
    )

    return input_paths, written


def test_blockaverage_partial_pruning(tmp_path, monkeypatch):
    """Use valid epochs when a channel was pruned from only one run."""
    run1 = _make_blockaverage_recording(
        [
            [0.0, 1.0, 3.0, 5.0, 7.0],
            [0.0, 10.0, 20.0, 30.0, 40.0],
        ],
        conc_channels=["ch1", "ch2"],
    )
    run2 = _make_blockaverage_recording(
        [[0.0, 2.0, 6.0, 10.0, 14.0]],
        conc_channels=["ch1"],
    )

    input_paths, written = _patch_blockaverage_io(
        monkeypatch,
        tmp_path,
        [run1, run2],
    )
    output_path = tmp_path / "blockaverage.snirf"

    steps.blockaverage(
        input_snirf=input_paths,
        output_snirf=output_path,
        t_pre="1 s",
        t_post="2 s",
        ts_name="conc",
        trial_types=["A"],
    )

    assert len(written) == 1
    assert written[0][0] == output_path

    result = written[0][1]["hrf_blockaverage"]

    assert result.channel.values.tolist() == ["ch1", "ch2"]
    assert result.source.dims == ("channel",)
    assert result.detector.dims == ("channel",)

    np.testing.assert_allclose(
        result.sel(
            trial_type="A",
            channel="ch1",
            chromo="HbO",
        ).pint.dequantify().values,
        [0.0, 1.5, 4.5, 7.5],
    )
    np.testing.assert_allclose(
        result.sel(
            trial_type="A",
            channel="ch2",
            chromo="HbO",
        ).pint.dequantify().values,
        [0.0, 10.0, 20.0, 30.0],
    )


def test_blockaverage_all_runs_pruned(tmp_path, monkeypatch):
    """Retain an always-pruned channel as NaN in the block-average output."""
    run1 = _make_blockaverage_recording(
        [[0.0, 1.0, 3.0, 5.0, 7.0]],
        conc_channels=["ch1"],
        amp_channels=["ch1", "ch2"],
    )
    run2 = _make_blockaverage_recording(
        [[0.0, 2.0, 6.0, 10.0, 14.0]],
        conc_channels=["ch1"],
        amp_channels=["ch1", "ch2"],
    )

    input_paths, written = _patch_blockaverage_io(
        monkeypatch,
        tmp_path,
        [run1, run2],
    )

    steps.blockaverage(
        input_snirf=input_paths,
        output_snirf=tmp_path / "blockaverage.snirf",
        t_pre="1 s",
        t_post="2 s",
        ts_name="conc",
        trial_types=["A"],
    )

    result = written[0][1]["hrf_blockaverage"]

    assert result.channel.values.tolist() == ["ch1", "ch2"]
    assert (
        result.sel(
            trial_type="A",
            channel="ch2",
            chromo="HbO",
        )
        .pint.dequantify()
        .isnull()
        .all()
        .item()
    )


def test_blockaverage_trial_types_across_runs(tmp_path, monkeypatch):
    """Combine trial types even when individual runs contain only a subset."""
    run1 = _make_blockaverage_recording(
        [0.0, 1.0, 3.0, 5.0, 7.0],
        conc_channels=["ch1"],
        trial_type="A",
    )
    run2 = _make_blockaverage_recording(
        [0.0, 2.0, 6.0, 10.0, 14.0],
        conc_channels=["ch1"],
        trial_type="B",
    )

    input_paths, written = _patch_blockaverage_io(
        monkeypatch,
        tmp_path,
        [run1, run2],
    )

    steps.blockaverage(
        input_snirf=input_paths,
        output_snirf=tmp_path / "blockaverage.snirf",
        t_pre="1 s",
        t_post="2 s",
        ts_name="conc",
        trial_types=["A", "B"],
    )

    result = written[0][1]["hrf_blockaverage"]

    assert set(result.trial_type.values.tolist()) == {"A", "B"}

    np.testing.assert_allclose(
        result.sel(
            trial_type="A",
            channel="ch1",
            chromo="HbO",
        ).pint.dequantify().values,
        [0.0, 1.0, 3.0, 5.0],
    )
    np.testing.assert_allclose(
        result.sel(
            trial_type="B",
            channel="ch1",
            chromo="HbO",
        ).pint.dequantify().values,
        [0.0, 2.0, 6.0, 10.0],
    )


def test_blockaverage_missing_trial_type(tmp_path, monkeypatch):
    """Reject explicitly requested trial types that occur in no input run."""
    rec = _make_blockaverage_recording(
        np.arange(5, dtype=float),
        conc_channels=["ch1"],
        trial_type="A",
    )
    input_paths, _ = _patch_blockaverage_io(
        monkeypatch,
        tmp_path,
        [rec],
    )

    with pytest.raises(ValueError, match="B"):
        steps.blockaverage(
            input_snirf=input_paths,
            output_snirf=tmp_path / "blockaverage.snirf",
            t_pre="1 s",
            t_post="2 s",
            ts_name="conc",
            trial_types=["A", "B"],
        )
