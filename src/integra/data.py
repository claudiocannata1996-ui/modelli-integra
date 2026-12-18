"""Dati NUTRICONTROL di Cartagena: dai CSV grezzi (circa 1 minuto) a una tabella a passo fisso.

I sistemi di monitoraggio registrano "a evento": un valore resta valido finche' non arriva il
successivo. Per questo i dati vengono prima portati a 1 minuto, propagati in avanti per un
tempo massimo (ffill) e poi mediati sul passo scelto nel config.

Tabella in uscita, una riga per intervallo e compartimento (indice `time`):
    Tair, Rhair, VPD             clima interno (gradi C, %, kPa)
    Window, Dest, VentSP         attuatori: finestre (%), destratificatori, consegna ventilazione
    Tout, Rhout, Iglob, Windsp, Rain   meteo esterno (gradi C, %, W/m2, m/s, mm)
    comp, hour, AbsHumOut        compartimento, ora, umidita' assoluta esterna (g/m3)
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from integra.config import Config
from integra.physics import absolute_humidity

log = logging.getLogger(__name__)

INDOOR = ["Tair", "Rhair", "VPD"]
ACTUATORS = ["Window", "Dest", "VentSP"]
WEATHER = ["Tout", "Rhout", "Iglob", "Windsp", "Rain"]

_SITE_SUFFIX = re.compile(r"_Cartagena.*")
_KMH_PER_MS = 3.6


def raw_file(raw_dir: str | Path, name: str) -> Path:
    """Percorso di un file grezzo, per esempio `raw_file(d, "comp0")`."""
    return Path(raw_dir) / f"Cartagena_{name}_raw.csv"


def load_raw(path: str | Path) -> pd.DataFrame:
    """Legge un CSV grezzo: indice temporale ordinato e senza duplicati, valori numerici,
    nomi delle colonne senza il suffisso del sito (`DB_TEMP_INT_0_Cartagena_comp0_raw` ->
    `DB_TEMP_INT_0`)."""
    df = pd.read_csv(path, parse_dates=["dateTime"]).set_index("dateTime")
    df = df.apply(pd.to_numeric, errors="coerce").sort_index()
    df = df[~df.index.duplicated()]
    df.columns = [_SITE_SUFFIX.sub("", c) for c in df.columns]
    return df


def average_sensors(df: pd.DataFrame, pattern: str) -> pd.Series:
    """Media riga per riga delle colonne il cui nome corrisponde per intero a `pattern`
    (sensori doppi, per esempio `DB_TEMP_INT_\\d`). Se nessuna colonna corrisponde, NaN."""
    cols = [c for c in df.columns if re.fullmatch(pattern, c)]
    if not cols:
        return pd.Series(np.nan, index=df.index)
    return df[cols].mean(axis=1)


def _column(df: pd.DataFrame, name: str) -> pd.Series:
    """Colonna `name` se presente, altrimenti una serie di NaN."""
    return df[name] if name in df.columns else pd.Series(np.nan, index=df.index)


def weather_table(meteo_raw: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Meteo esterno a passo fisso."""
    weather = pd.DataFrame(
        {
            "Tout": average_sensors(meteo_raw, r"DB_TEMP_EXT_\d"),
            "Rhout": average_sensors(meteo_raw, r"REL_HUM_EXT_\d"),
            "Iglob": average_sensors(meteo_raw, r"RADIATION(_\d)?"),
            "Windsp": average_sensors(meteo_raw, r"WIND_VELOCITY_\d") / _KMH_PER_MS,
            "Rain": _column(meteo_raw, "RAIN"),
        }
    )
    prep = cfg.preparazione
    per_minute = weather.resample("1min").mean().ffill(limit=prep.ffill_meteo_min)
    return per_minute.resample(prep.passo).mean()


def compartment_table(comp_raw: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Clima interno e attuatori di un compartimento a passo fisso.

    Gli intervalli con meno di `copertura_minima_min` minuti di Tair valida hanno il clima
    interno a NaN (gli attuatori restano)."""
    table = pd.DataFrame(
        {
            "Tair": average_sensors(comp_raw, r"DB_TEMP_INT_\d"),
            "Rhair": comp_raw["REL_HUM_INT"],
            "VPD": comp_raw["VPD"],
            "Window": average_sensors(comp_raw, r"WINDOW_\d"),
            "Dest": _column(comp_raw, "DEST"),
            "VentSP": _column(comp_raw, "VENTIL_TEMP"),
        }
    )
    prep = cfg.preparazione
    per_minute = table.resample("1min").mean()
    per_minute[INDOOR] = per_minute[INDOOR].ffill(limit=prep.ffill_interne_min)
    per_minute[ACTUATORS] = per_minute[ACTUATORS].ffill(limit=prep.ffill_attuatori_min)

    out = per_minute.resample(prep.passo).mean()
    minutes_covered = per_minute["Tair"].resample(prep.passo).count()
    out.loc[minutes_covered < prep.copertura_minima_min, INDOOR] = np.nan
    return out


def check_raw_dir(raw_dir: str | Path, cfg: Config) -> None:
    """Controlla che in `raw_dir` ci siano tutti i file grezzi; se no, dice quali mancano."""
    raw_dir = Path(raw_dir)
    expected = [raw_file(raw_dir, name) for name in ["meteo", *cfg.sito.compartimenti]]
    missing = [p.name for p in expected if not p.is_file()]
    if missing:
        found = sorted(p.name for p in raw_dir.iterdir()) if raw_dir.is_dir() else []
        raise FileNotFoundError(
            f"Mancano i file grezzi {missing} nella cartella {raw_dir.resolve()}. "
            f"La cartella contiene: {found or 'nulla (o non esiste)'}. "
            "Scarica i file NUTRICONTROL di Cartagena e copiali li', senza rinominarli."
        )


def prepare(raw_dir: str | Path, cfg: Config) -> pd.DataFrame:
    """Legge tutti i file grezzi di `raw_dir` e restituisce la tabella preparata (vedi docstring
    del modulo). E' la funzione dietro `integra prep`."""
    check_raw_dir(raw_dir, cfg)
    weather = weather_table(load_raw(raw_file(raw_dir, "meteo")), cfg)

    tables = []
    for comp in cfg.sito.compartimenti:
        log.info("Preparazione %s", comp)
        table = compartment_table(load_raw(raw_file(raw_dir, comp)), cfg)
        table = table.join(weather, how="left")
        table["comp"] = comp
        tables.append(table)

    data = pd.concat(tables)
    data.index.name = "time"
    t_min, t_max = cfg.preparazione.tair_valida
    data = data[data["Tair"].between(t_min, t_max) | data["Tair"].isna()]
    data["hour"] = data.index.hour
    data["AbsHumOut"] = absolute_humidity(data["Tout"], data["Rhout"])
    return data


def load_prepared(path: str | Path) -> pd.DataFrame:
    """Rilegge la tabella scritta da `integra prep`."""
    return pd.read_csv(path, parse_dates=["time"]).set_index("time")


def coverage_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Numero di intervalli e di valori validi per compartimento, per il controllo dei dati."""
    return data.groupby("comp").agg(
        intervalli=("Tair", "size"),
        Tair_validi=("Tair", "count"),
        Tout_validi=("Tout", "count"),
        Iglob_validi=("Iglob", "count"),
        Window_validi=("Window", "count"),
    )
