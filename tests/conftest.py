"""Dati sintetici per i test: piccoli, deterministici e con una fisica plausibile
(la serra si scalda con la radiazione, con un ritardo), cosi' i test girano in pochi secondi
senza i dati reali."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from integra.config import load_config
from integra.physics import absolute_humidity, saturation_vapour_pressure

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture
def cfg():
    return load_config(CONFIGS / "cartagena_orario.toml")


@pytest.fixture
def cfg_15min():
    return load_config(CONFIGS / "cartagena_15min.toml")


def make_prepared(start="2025-05-01", end="2025-08-31 23:00", seed=0) -> pd.DataFrame:
    """Tabella con le stesse colonne di `data.prepare`, a passo orario, tre compartimenti."""
    rng = np.random.default_rng(seed)
    index = pd.date_range(start, end, freq="1h", name="time")
    hour = index.hour.to_numpy()
    day = np.arange(len(index)) / 24
    iglob = np.clip(np.sin(np.pi * (hour - 6) / 12), 0, None) * 800 * (0.8 + 0.2 * np.cos(day))
    tout = 22 + 5 * np.sin(np.pi * (hour - 9) / 12) + rng.normal(0, 0.5, len(index))
    rhout = np.clip(70 - 1.5 * (tout - 22) + rng.normal(0, 2, len(index)), 20, 100)

    tables = []
    for k, comp in enumerate(["comp0", "comp1", "comp2"]):
        iglob_lag2 = pd.Series(iglob).shift(2).bfill().to_numpy()
        window = np.clip(iglob / 8, 0, 100)
        tair = tout + 0.012 * iglob_lag2 - 0.02 * window + 0.3 * k + rng.normal(0, 0.3, len(index))
        rhair = np.clip(85 - 1.8 * (tair - tout) - 0.02 * iglob, 10, 100)
        vpd = saturation_vapour_pressure(tair) * (1 - rhair / 100)
        tables.append(
            pd.DataFrame(
                {
                    "Tair": tair,
                    "Rhair": rhair,
                    "VPD": vpd,
                    "Window": window,
                    "Dest": (iglob > 400).astype(float),
                    "VentSP": 26.0,
                    "Tout": tout,
                    "Rhout": rhout,
                    "Iglob": iglob,
                    "Windsp": 2 + rng.random(len(index)),
                    "Rain": 0.0,
                    "comp": comp,
                    "hour": hour,
                    "AbsHumOut": absolute_humidity(tout, rhout),
                },
                index=index,
            )
        )
    return pd.concat(tables)


@pytest.fixture
def prepared():
    return make_prepared()


def write_raw_dir(path: Path) -> Path:
    """Tre ore di file grezzi a 1 minuto, nel formato NUTRICONTROL.

    - comp0: dati completi, due sonde di temperatura (20 e 22 C) e due finestre (10 e 30 %);
    - comp1: nella seconda ora solo i primi 10 minuti (copertura insufficiente);
    - comp2: Tair a 70 C nella terza ora (fuori dall'intervallo valido).
    """
    minutes = pd.date_range("2025-06-01 00:00", "2025-06-01 02:59", freq="1min")
    stamp = minutes.strftime("%Y-%m-%d %H:%M:%S")

    meteo = pd.DataFrame(
        {
            "dateTime": stamp,
            "DB_TEMP_EXT_0_Cartagena_meteo_raw": 18.0,
            "DB_TEMP_EXT_1_Cartagena_meteo_raw": 20.0,
            "REL_HUM_EXT_0_Cartagena_meteo_raw": 60.0,
            "RADIATION_Cartagena_meteo_raw": 100.0,
            "WIND_VELOCITY_0_Cartagena_meteo_raw": 36.0,  # km/h -> 10 m/s
            "RAIN_Cartagena_meteo_raw": 0.0,
        }
    )
    meteo.to_csv(path / "Cartagena_meteo_raw.csv", index=False)

    for comp in ["comp0", "comp1", "comp2"]:
        suffix = f"_Cartagena_{comp}_raw"
        tair_1 = np.full(len(minutes), 22.0)
        if comp == "comp2":
            tair_1[minutes.hour == 2] = 70.0
        df = pd.DataFrame(
            {
                "dateTime": stamp,
                f"DB_TEMP_INT_0{suffix}": 20.0 if comp != "comp2" else tair_1,
                f"DB_TEMP_INT_1{suffix}": tair_1,
                f"REL_HUM_INT{suffix}": 70.0,
                f"VPD{suffix}": 0.8,
                f"WINDOW_0{suffix}": 10.0,
                f"WINDOW_1{suffix}": 30.0,
                f"DEST{suffix}": 1.0,
                f"VENTIL_TEMP{suffix}": 26.0,
            }
        )
        if comp == "comp1":
            df = df[~((minutes.hour == 1) & (minutes.minute >= 10))]
        df.to_csv(path / f"Cartagena_{comp}_raw.csv", index=False)
    return path


@pytest.fixture
def raw_dir(tmp_path):
    return write_raw_dir(tmp_path)
