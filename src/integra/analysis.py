"""Analisi esplorative sui dati preparati (non entrano nei modelli A, B e C).

Inerzia termica: dopo quanto tempo Tair risponde a radiazione e temperatura esterna. Da qui
vengono i ritardi usati come ingressi dei modelli.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from integra.config import Config
from integra.physics import sun_position


def training_period(data: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Compartimenti e periodo di addestramento."""
    div = cfg.divisione
    return data[data["comp"].isin(div.addestramento) & (data.index < div.split)]


def solar_alignment(data: pd.DataFrame, cfg: Config, offsets_h=(0, 1, 2, 3)) -> pd.DataFrame:
    """Correlazione tra Iglob e seno dell'elevazione solare per diversi fusi orari ipotizzati.

    I timestamp del dataset non dichiarano il fuso: quello con correlazione massima e' il piu'
    plausibile (nei dati di Cartagena risulta UTC+2)."""
    valid = data[data["Iglob"].notna()]
    rows = []
    for offset in offsets_h:
        elevation, _ = sun_position(
            valid.index - pd.Timedelta(hours=offset), cfg.sito.latitudine, cfg.sito.longitudine
        )
        clear_sky = np.clip(np.sin(np.radians(elevation)), 0, None)
        rows.append({"utc_offset_h": offset, "corr": np.corrcoef(valid["Iglob"], clear_sky)[0, 1]})
    return pd.DataFrame(rows)


def _daily_anomaly(s: pd.Series) -> pd.Series:
    """Scostamento dalla media mobile centrata di 24 h (toglie stagione e tendenza)."""
    return s - s.rolling("24h", center=True).mean()


def lag_correlation(comp_data: pd.DataFrame, cfg: Config, max_hours: int = 7) -> pd.DataFrame:
    """Correlazione tra anomalie di Tair e anomalie ritardate di Iglob e Tout, per ritardo."""
    sph = cfg.preparazione.passi_per_ora
    series = comp_data.asfreq(cfg.preparazione.passo)
    tair = _daily_anomaly(series["Tair"])
    rows = []
    for var in ["Iglob", "Tout"]:
        driver = _daily_anomaly(series[var])
        for k in range(max_hours * sph):
            corr = tair.corr(driver.shift(k))
            rows.append({"variabile": var, "ritardo_h": k / sph, "corr": corr})
    return pd.DataFrame(rows)


def best_lags(correlations: pd.DataFrame) -> pd.DataFrame:
    """Ritardo con correlazione massima per ogni variabile."""
    idx = correlations.groupby("variabile")["corr"].idxmax()
    return correlations.loc[idx].reset_index(drop=True)


def lag_response(comp_data: pd.DataFrame, cfg: Config, max_hours: int = 8) -> pd.DataFrame:
    """Coefficienti standardizzati di una regressione ridge Tair ~ Iglob e Tout ritardati
    (da 0 a `max_hours` ore, ogni mezz'ora se il passo lo consente)."""
    sph = cfg.preparazione.passi_per_ora
    series = comp_data.asfreq(cfg.preparazione.passo)
    every = max(1, sph // 2)
    keys, columns = [], {}
    for k in range(0, max_hours * sph + 1, every):
        for var in ["Iglob", "Tout"]:
            keys.append((var, k / sph))
            columns[f"{var}_{k}"] = series[var].shift(k)
    table = pd.DataFrame(columns).assign(y=series["Tair"]).dropna()
    X = StandardScaler().fit_transform(table.drop(columns="y"))
    ridge = RidgeCV(alphas=[1, 10, 100]).fit(X, table["y"])
    index = pd.MultiIndex.from_tuples(keys, names=["variabile", "ritardo_h"])
    return pd.Series(ridge.coef_, index=index, name="coefficiente").reset_index()
