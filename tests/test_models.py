import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from integra import models
from integra.features import build_features


@pytest.fixture
def features(prepared, cfg):
    return build_features(prepared, cfg)


# --- A) simulazione -------------------------------------------------------------------------


def test_simulation_metrics_table(features, cfg, monkeypatch):
    # un solo algoritmo veloce: qui si controlla la struttura, non la qualita'
    monkeypatch.setattr(models, "SIMULATION_MODELS", {"lineare": LinearRegression})
    table = models.simulation_metrics(features, cfg)
    assert len(table) == 2 * 3 * 1 * 2  # insiemi x variabili x algoritmi x test
    assert list(table.columns) == ["set", "target", "modello", "test", "MAE", "RMSE", "R2"]
    tair = table[table["target"] == "Tair"]
    assert (tair["R2"] > 0.8).all()  # nei dati sintetici Tair dipende dagli ingressi


# --- B) previsione --------------------------------------------------------------------------


def _series(n_hours=24 * 6):
    index = pd.date_range("2025-01-01", periods=n_hours, freq="1h")
    values = {c: np.arange(n_hours, dtype=float) for c in models.FORECAST_TARGETS}
    values |= {c: 1.0 for c in models.FORECAST_EXOGENOUS}
    return pd.DataFrame(values, index=index)


def test_make_windows_shapes_and_persistence():
    series = _series()
    w = models.make_windows(series, past=24, future=48, stride=1, step=pd.Timedelta("1h"))
    assert len(w) == len(series) - 24 - 48 + 1
    assert w.X.shape == (len(w), 72, 8) and w.Y.shape == (len(w), 48, 2)
    # persistenza: le ultime 24 h ripetute due volte
    first_day = np.arange(24.0)
    assert np.array_equal(w.persistence[0, :, 0], np.concatenate([first_day, first_day]))
    assert w.origins[0] == series.index[24]


def test_make_windows_skips_missing_values_and_time_gaps():
    series = _series()
    series.iloc[60, 0] = np.nan
    with_nan = models.make_windows(series, 24, 48, 1, pd.Timedelta("1h"))
    gap = _series().drop(_series().index[60])
    with_gap = models.make_windows(gap, 24, 48, 1, pd.Timedelta("1h"))
    for w in (with_nan, with_gap):
        assert len(w) < len(_series()) - 72 + 1
        assert not np.isnan(w.X).any()
    assert np.all(np.diff(with_gap.origins).astype("timedelta64[h]").astype(int) >= 1)


def test_make_windows_empty():
    w = models.make_windows(_series(48), 24, 48, 1, pd.Timedelta("1h"))
    assert len(w) == 0 and w.X.shape == (0, 72, 8)


def test_forecasters_accept_a_third_target():
    series = _series(24 * 12)
    hour = series.index.hour.to_numpy()
    series["Iglob"] = np.clip(np.sin((hour - 6) / 12 * np.pi), 0, None) * 500
    series["Iint"] = 0.6 * series["Iglob"]
    targets = [*models.FORECAST_TARGETS, "Iint"]
    w = models.make_windows(series, 24, 48, 1, pd.Timedelta("1h"), targets)
    assert w.X.shape[2] == 9 and w.n_targets == 3
    pred = models.RidgeForecaster(24).fit(w).predict(w)
    assert pred.shape == w.Y.shape
    assert np.abs(pred[..., 2] - w.Y[..., 2]).mean() < 5
    # i valori futuri delle variabili da prevedere non entrano fra gli ingressi
    hidden = models.Windows(w.X.copy(), w.Y, w.persistence, w.origins)
    hidden.X[:, 24:, :3] = -999
    assert np.array_equal(models.RidgeForecaster(24).fit(w).predict(hidden), pred)


def test_forecast_windows_do_not_overlap_the_split(features, cfg):
    windows = models.forecast_windows(features, cfg)
    train = windows["train"]
    temporal = windows[cfg.divisione.etichetta_test_temporale]
    horizon = pd.Timedelta(hours=cfg.previsione.orizzonte_ore)
    history = pd.Timedelta(hours=cfg.previsione.storia_ore)
    # l'ultimo dato usato in addestramento precede il primo usato nel test
    assert train.origins.max() + horizon <= cfg.divisione.split
    assert temporal.origins.min() - history >= cfg.divisione.split


def test_forecast_experiment_without_lstm(features, cfg):
    result = models.forecast_experiment(features, cfg, use_lstm=False)
    assert result.lstm is None
    assert len(result.metrics) == 2 * 2 * 2 * 2  # test x modelli x variabili x orizzonti
    assert set(result.metrics["orizzonte"]) == {"1-24 h", "25-48 h"}


def test_lstm_runs(monkeypatch):
    monkeypatch.setenv("KERAS_BACKEND", "jax")
    pytest.importorskip("keras")
    w = models.make_windows(_series(24 * 10), 24, 48, 6, pd.Timedelta("1h"))
    lstm = models.LstmForecaster(past=24, epochs=1).fit(w)
    assert lstm.predict(w).shape == w.Y.shape


# --- C) scenari -----------------------------------------------------------------------------


@pytest.fixture
def scenarios(features, cfg):
    return models.shading_scenarios(features, cfg)


def test_shading_cools_and_humidifies(scenarios):
    s = scenarios.summary
    assert list(s["ombreggiamento"]) == ["0%", "20%", "35%", "50%"]
    assert s["Tair_media_diurna"].is_monotonic_decreasing
    assert s["VPD_media_diurna"].is_monotonic_decreasing
    assert s["Rhair_media_diurna"].is_monotonic_increasing


def test_shading_scales_radiation(scenarios):
    rad = scenarios.summary.set_index("ombreggiamento")["Rad_globale_MJ_esterna_equiv"]
    assert rad["50%"] == pytest.approx(rad["0%"] * 0.5)


def test_scenarios_use_only_the_configured_period(scenarios, cfg):
    start, end = cfg.scenari.periodo
    index = scenarios.measured.index
    assert index.min() >= pd.Timestamp(start) and index.max() < pd.Timestamp(end)


def test_best_models():
    table = pd.DataFrame(
        {
            "set": models.SCENARIO_SET,
            "target": ["Tair", "Tair", "Rhair", "VPD"],
            "modello": ["a", "b", "a", "b"],
            "test": "t",
            "MAE": [2.0, 1.0, 1.0, 1.0],
        }
    )

    class Cfg:
        class divisione:
            etichetta_test_temporale = "t"

    assert models.best_models(table, Cfg) == {"Tair": "b", "Rhair": "a", "VPD": "b"}
