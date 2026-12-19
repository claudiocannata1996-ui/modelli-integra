"""Previsione del giorno dopo: dati sintetici nel formato SIAS e in quello di un datalogger."""

import json

import numpy as np
import pandas as pd
import pytest

from integra import giorno_dopo as gd
from integra.cli import main
from integra.physics import latlon_to_utm
from tests.conftest import CONFIGS

GRANDEZZE = {
    "Tmed": "Temperatura aria media giornaliera da orarie (°C)",
    "URmax": "Umidità relativa massima giornaliera (%)",
    "URmin": "Umidità relativa minima giornaliera (%)",
    "Rad": "Radiazione solare totale giornaliera (MJ/mq)",
    "Pioggia": "Precipitazioni totali giornaliere (mm)",
    "Vento": "Velocità vento 2m media giornaliera (m/s)",
}


def make_weather(start="2024-01-01", days=300, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=days, freq="D")
    season = np.sin(2 * np.pi * (idx.dayofyear - 110) / 365)
    return pd.DataFrame(
        {
            "Tmed": 18 + 8 * season + rng.normal(0, 2, days),
            "URmax": 90 + rng.normal(0, 4, days),
            "URmin": 45 - 10 * season + rng.normal(0, 6, days),
            "Rad": 17 + 9 * season + rng.normal(0, 3, days),
            "Pioggia": rng.exponential(1, days),
            "Vento": 2 + rng.random(days),
        },
        index=idx,
    )


def sias_raw(weather: pd.DataFrame, stazione="Catania") -> pd.DataFrame:
    rows = [
        {
            "Stazione": stazione,
            "Grandezza": GRANDEZZE[v],
            "Data rilevazione": f"{d:%d/%m/%Y}",
            "Ora rilevazione": "00:00",
            "Valore": f"{x:.2f}",
        }
        for v in GRANDEZZE
        for d, x in weather[v].items()
    ]
    other = dict(rows[0], Stazione="Paternò")
    return pd.DataFrame([*rows, other])


def serra_raw(weather: pd.DataFrame, step_min=60, seed=1) -> pd.DataFrame:
    """Serra che segue la Tmed esterna di oggi e di ieri, piu' la radiazione: prevedibile."""
    rng = np.random.default_rng(seed)
    t_daily = 4 + 0.7 * weather.Tmed + 0.2 * weather.Tmed.shift(1).bfill() + 0.15 * weather.Rad
    idx = pd.date_range(weather.index[0], weather.index[-1] + pd.Timedelta("23h59min"),
                        freq=f"{step_min}min")  # fmt: skip
    hours = idx.hour + idx.minute / 60
    tair = t_daily.reindex(idx.normalize()).to_numpy() + 5 * np.sin(np.pi * (hours - 8) / 12)
    tair = tair + rng.normal(0, 0.3, len(idx))
    ur = np.clip(95 - 1.5 * (tair - 15), 20, 100)
    return pd.DataFrame(
        {
            "Data e ora": idx.strftime("%d/%m/%Y %H:%M"),
            "T interna": [f"{x:.2f}".replace(".", ",") for x in tair],
            "UR interna": [f"{x:.1f}".replace(".", ",") for x in ur],
        }
    )


def write_config(tmp_path, serra_file, sias_file, **extra) -> object:
    text = (CONFIGS / "catania_giorno_dopo.toml").read_text()
    values = {
        'file = "DA COMPLETARE"            # per esempio "data/serra_catania.csv"': (
            f'file = "{serra_file.as_posix()}"'
        ),
        'colonna_tempo = "DA COMPLETARE"': 'colonna_tempo = "Data e ora"',
        'colonna_Tair = "DA COMPLETARE"': 'colonna_Tair = "T interna"',
        'colonna_UR = "DA COMPLETARE"': 'colonna_UR = "UR interna"',
        'passo_min = "DA COMPLETARE"': "passo_min = 60",
        'stazione = "DA COMPLETARE"': 'stazione = "Catania"',
        'latitudine = "DA COMPLETARE"': "latitudine = 37.45",
        'longitudine = "DA COMPLETARE"': "longitudine = 15.05",
        'formato_tempo = ""': 'formato_tempo = "%d/%m/%Y %H:%M"',
    }
    values.update(extra)
    for old, new in values.items():
        assert old in text, old
        text = text.replace(old, new)
    # l'unico "file" rimasto da completare e' quello SIAS
    text = text.replace('file = "DA COMPLETARE"', f'file = "{sias_file.as_posix()}"')
    path = tmp_path / "config.toml"
    path.write_text(text)
    return path


@pytest.fixture
def files(tmp_path):
    weather = make_weather()
    sias = tmp_path / "CT.csv"
    sias_raw(weather).to_csv(sias, sep=";", index=False, encoding="latin-1")
    serra = tmp_path / "serra.csv"
    serra_raw(weather).to_csv(serra, sep=";", index=False)
    return weather, sias, serra


def test_template_lists_fields_to_complete():
    cfg = gd.load_config_giorno_dopo(CONFIGS / "catania_giorno_dopo.toml")
    todo = cfg.da_completare()
    assert "serra.file" in todo and "sias.stazione" in todo
    assert "serra.latitudine" not in todo
    assert "serra.latitudine" in cfg.da_completare(per_eseguire=False)


def test_cli_stops_until_config_is_complete(tmp_path):
    with pytest.raises(SystemExit, match="serra.colonna_Tair"):
        main(["giorno-dopo", "--config", str(CONFIGS / "catania_giorno_dopo.toml"),
              "--out", str(tmp_path)])  # fmt: skip


def test_sias_daily_pivots_station(files):
    weather, sias, _ = files
    raw = pd.read_csv(sias, sep=";", dtype=str, encoding="latin-1")
    daily = gd.sias_daily(raw, "Catania")
    assert set(GRANDEZZE) <= set(daily.columns)
    assert daily.loc["2024-02-01", "Tmed"] == pytest.approx(
        weather.loc["2024-02-01", "Tmed"], abs=0.01
    )
    with pytest.raises(ValueError, match="Stazioni"):
        gd.sias_daily(raw, "Vittoria")


def test_serra_daily_coverage_and_decimal_comma(files, tmp_path):
    _, sias, serra = files
    cfg = gd.load_config_giorno_dopo(write_config(tmp_path, serra, sias))
    raw = pd.read_csv(serra, sep=";", dtype=str)
    raw = raw.drop(index=range(24 * 10, 24 * 10 + 12))  # meta' del 11/01 mancante
    daily = gd.serra_daily(raw, cfg.serra)
    assert np.isnan(daily.loc["2024-01-11", "Tair_media"])
    assert daily.loc["2024-01-12", "copertura_Tair"] == 1.0
    assert daily["Tair_max"].gt(daily["Tair_min"]).all() or daily["Tair_max"].isna().any()


def test_end_to_end_beats_persistence(files, tmp_path):
    _, sias, serra = files
    config = write_config(tmp_path, serra, sias)
    out = tmp_path / "risultati"
    main(["giorno-dopo", "--config", str(config), "--out", str(out)])
    outputs = ["metriche_giorno_dopo.csv", "previsioni_giorno_dopo.csv", "tabella_giornaliera.csv",
               "fig_previsione_giorno_dopo.png", "config_usato.toml"]  # fmt: skip
    for name in outputs:
        assert (out / name).exists(), name
    m = pd.read_csv(out / "metriche_giorno_dopo.csv")
    perfect = m[(m.obiettivo == "Tair_media") & m["meteo del giorno dopo"].str.contains("perfetta")]
    mae = perfect.set_index("modello").MAE
    assert mae["Ridge, solo meteo SIAS"] < 0.5 * mae["Persistenza (domani come oggi)"]
    noisy = m[(m.obiettivo == "Tair_media") & m["meteo del giorno dopo"].str.contains("errore")]
    assert noisy.set_index("modello").MAE["Ridge, solo meteo SIAS"] > mae["Ridge, solo meteo SIAS"]
    assert json.loads((out / "config.json").read_text())["stazione_SIAS"] == "Catania"


def test_no_overlap_explains_dates(files, tmp_path):
    weather, sias, _ = files
    late = serra_raw(make_weather(start="2026-03-01", days=40))
    serra = tmp_path / "serra_2026.csv"
    late.to_csv(serra, sep=";", index=False)
    cfg = gd.load_config_giorno_dopo(write_config(tmp_path, serra, sias))
    s = gd.serra_daily(pd.read_csv(serra, sep=";", dtype=str), cfg.serra)
    w = gd.sias_daily(pd.read_csv(sias, sep=";", dtype=str, encoding="latin-1"), "Catania")
    with pytest.raises(ValueError, match="Servono i dati SIAS"):
        gd.build_table(s, w, cfg)


def test_latlon_to_utm_reference():
    # 37,5 N sul meridiano centrale del fuso 33: est 500 km, nord dalla lunghezza dell'arco
    east, north = latlon_to_utm(37.5, 15.0)
    assert east == pytest.approx(500000, abs=0.01)
    assert north == pytest.approx(4150341, abs=5)


def test_nearest_stations():
    meta = pd.DataFrame(
        {"Comune": ["Catania", "Paternò", "Agrigento"],
         "coord_X_utm": ["506089", "487181", "371497"],
         "coord_Y_utm": ["4144073", "4152071", "4133668"]}
    )  # fmt: skip
    near = gd.nearest_stations(meta, 37.44, 15.06)
    assert near.Comune.iloc[0] == "Catania" and near.distanza_km.iloc[0] < 3
