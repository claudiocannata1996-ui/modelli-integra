import numpy as np
import pandas as pd
import pytest

from integra.data import average_sensors, load_raw, prepare, raw_file


def test_average_sensors_matches_whole_name():
    df = pd.DataFrame({"T_0": [1.0, 2.0], "T_1": [3.0, np.nan], "T_10x": [100.0, 100.0]})
    assert average_sensors(df, r"T_\d").tolist() == [2.0, 2.0]


def test_average_sensors_without_match_is_nan():
    df = pd.DataFrame({"A": [1.0, 2.0]})
    assert average_sensors(df, r"T_\d").isna().all()


def test_load_raw_cleans_names_order_and_duplicates(tmp_path):
    path = tmp_path / "Cartagena_comp0_raw.csv"
    path.write_text(
        "dateTime,VPD_Cartagena_comp0_raw\n"
        "2025-01-01 00:02:00,3\n"
        "2025-01-01 00:01:00,x\n"
        "2025-01-01 00:02:00,9\n"
    )
    df = load_raw(path)
    assert list(df.columns) == ["VPD"]
    assert df.index.is_monotonic_increasing and df.index.is_unique
    assert np.isnan(df["VPD"].iloc[0])  # "x" non numerico -> NaN


@pytest.fixture
def prepared_raw(raw_dir, cfg):
    return prepare(raw_dir, cfg)


def test_prepare_columns_and_step(prepared_raw):
    assert list(prepared_raw.columns) == [
        "Tair", "Rhair", "VPD", "Window", "Dest", "VentSP",
        "Tout", "Rhout", "Iglob", "Windsp", "Rain", "comp", "hour", "AbsHumOut",
    ]  # fmt: skip
    comp0 = prepared_raw[prepared_raw["comp"] == "comp0"]
    assert (comp0.index.to_series().diff().dropna() == pd.Timedelta("1h")).all()


def test_prepare_averages_double_sensors(prepared_raw):
    comp0 = prepared_raw[prepared_raw["comp"] == "comp0"]
    assert (comp0["Tair"] == 21.0).all()
    assert (comp0["Window"] == 20.0).all()
    assert (comp0["Tout"] == 19.0).all()


def test_prepare_converts_wind_to_m_per_s(prepared_raw):
    assert prepared_raw["Windsp"].iloc[0] == pytest.approx(10.0)


def test_prepare_drops_indoor_climate_with_low_coverage(prepared_raw):
    # comp1, ora 01: 10 minuti di dati + 30 di ffill = 40 minuti < 45 richiesti
    comp1 = prepared_raw[prepared_raw["comp"] == "comp1"]
    hour1 = comp1.loc["2025-06-01 01:00"]
    assert np.isnan(hour1["Tair"]) and np.isnan(hour1["Rhair"])
    assert hour1["Window"] == 20.0  # gli attuatori restano


def test_prepare_removes_implausible_tair(prepared_raw):
    comp2 = prepared_raw[prepared_raw["comp"] == "comp2"]
    assert len(comp2) == 2  # la terza ora (Tair = 70 C) e' scartata


def test_raw_file_name(tmp_path):
    assert raw_file(tmp_path, "meteo").name == "Cartagena_meteo_raw.csv"


def test_prepare_reports_missing_files(raw_dir, cfg):
    raw_file(raw_dir, "comp1").unlink()
    with pytest.raises(FileNotFoundError, match="Cartagena_comp1_raw.csv"):
        prepare(raw_dir, cfg)


def test_prepare_reports_missing_directory(tmp_path, cfg):
    with pytest.raises(FileNotFoundError, match="non esiste"):
        prepare(tmp_path / "non_ce", cfg)
