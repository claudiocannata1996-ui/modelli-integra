import numpy as np
import pandas as pd
import pytest

from integra.features import (
    add_hour_of_day,
    add_lags,
    build_features,
    exogenous_features,
    feature_sets,
    interpolate_gaps,
)


def _two_compartments():
    index = pd.date_range("2025-01-01", periods=4, freq="1h", name="time")
    return pd.concat(
        [
            pd.DataFrame({"Iglob": [1.0, 2, 3, 4], "Tout": 10.0, "comp": "comp0"}, index=index),
            pd.DataFrame({"Iglob": [5.0, 6, 7, 8], "Tout": 20.0, "comp": "comp1"}, index=index),
        ]
    )


def test_lags_do_not_cross_compartments():
    out = add_lags(_two_compartments(), [1], steps_per_hour=1)
    comp1 = out[out["comp"] == "comp1"]
    assert np.isnan(comp1["Iglob_l1"].iloc[0])  # non prende il 4 di comp0
    assert comp1["Iglob_l1"].iloc[1:].tolist() == [5, 6, 7]


def test_lags_are_in_hours_whatever_the_step():
    index = pd.date_range("2025-01-01", periods=8, freq="15min", name="time")
    df = pd.DataFrame({"Iglob": np.arange(8.0), "Tout": 0.0, "comp": "comp0"}, index=index)
    out = add_lags(df, [1], steps_per_hour=4)
    assert out["Iglob_l1"].iloc[4] == 0.0  # un'ora = 4 righe prima


def test_hour_of_day_is_cyclic():
    index = pd.DatetimeIndex(["2025-01-01 00:00", "2025-01-01 06:00", "2025-01-01 12:00"])
    out = add_hour_of_day(pd.DataFrame({"x": [0, 0, 0]}, index=index))
    assert out["hs"].tolist() == pytest.approx([0, 1, 0], abs=1e-12)
    assert out["hc"].tolist() == pytest.approx([1, 0, -1], abs=1e-12)


def test_interpolation_respects_limit():
    index = pd.date_range("2025-01-01", periods=6, freq="1h")
    df = pd.DataFrame({"Tair": [0.0, np.nan, np.nan, 3, np.nan, 5], "comp": "comp0"}, index=index)
    out = interpolate_gaps(df, max_steps=1)
    assert out["Tair"].tolist()[3:] == [3, 4, 5]
    assert out["Tair"].iloc[1] == 1 and np.isnan(out["Tair"].iloc[2])


def test_feature_sets(cfg):
    sets = feature_sets(cfg)
    assert sets["esterne+radiazione"] == exogenous_features(cfg)
    assert sets["esterne+radiazione+attuatori"][-3:] == ["Window", "Dest", "VentSP"]
    assert len(exogenous_features(cfg)) == 12


def test_build_features_adds_all_inputs(prepared, cfg):
    out = build_features(prepared, cfg)
    for set_features in feature_sets(cfg).values():
        assert set(set_features) <= set(out.columns)
