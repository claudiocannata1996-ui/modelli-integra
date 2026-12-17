"""Ingressi dei modelli: interpolazione dei piccoli buchi, ora del giorno, ritardi.

Tutte le operazioni lungo il tempo sono fatte compartimento per compartimento, cosi' un
ritardo o un'interpolazione non "scavalca" mai da un compartimento all'altro.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from integra.config import Config

LAGGED = ["Iglob", "Tout"]
TARGETS = ["Tair", "Rhair", "VPD"]
ACTUATORS = ["Window", "Dest", "VentSP"]


def lag_name(var: str, hours: int) -> str:
    """Nome della colonna ritardata, per esempio `Iglob_l2` = Iglob di 2 ore prima."""
    return f"{var}_l{hours}"


def interpolate_gaps(data: pd.DataFrame, max_steps: int) -> pd.DataFrame:
    """Interpola linearmente i buchi lunghi al massimo `max_steps` intervalli."""
    out = data.copy()
    numeric = list(out.columns.drop("comp"))
    out[numeric] = out.groupby("comp")[numeric].transform(lambda s: s.interpolate(limit=max_steps))
    return out


def add_hour_of_day(data: pd.DataFrame) -> pd.DataFrame:
    """Ora del giorno come seno e coseno (`hs`, `hc`): 23:45 e' vicina a 00:00."""
    out = data.copy()
    hour = out.index.hour + out.index.minute / 60
    out["hs"] = np.sin(2 * np.pi * hour / 24)
    out["hc"] = np.cos(2 * np.pi * hour / 24)
    return out


def add_lags(data: pd.DataFrame, lag_hours: list[int], steps_per_hour: int) -> pd.DataFrame:
    """Aggiunge Iglob e Tout di `lag_hours` ore prima, per rappresentare l'inerzia termica.

    Il ritardo e' in righe (`steps_per_hour` righe per ora): la tabella preparata e' a passo
    regolare per ogni compartimento."""
    out = data.copy()
    by_comp = out.groupby("comp")
    for var in LAGGED:
        for hours in lag_hours:
            out[lag_name(var, hours)] = by_comp[var].shift(hours * steps_per_hour)
    return out


def exogenous_features(cfg: Config) -> list[str]:
    """Ingressi "esterni" del modello di simulazione.

    L'ordine conta (la rete MLP dipende dall'ordine delle colonne): e' quello dei risultati
    del report."""
    lags = cfg.simulazione.ritardi_ore
    return (
        ["Tout", "AbsHumOut", "Windsp", "Iglob"]
        + [lag_name("Iglob", h) for h in lags]
        + [lag_name("Tout", h) for h in lags]
        + ["hs", "hc"]
    )


def radiation_features(cfg: Config) -> list[str]:
    """Colonne di radiazione (attuale e ritardata): sono quelle ridotte negli scenari di ombra."""
    return ["Iglob"] + [lag_name("Iglob", h) for h in cfg.simulazione.ritardi_ore]


def feature_sets(cfg: Config) -> dict[str, list[str]]:
    """I due insiemi di ingressi confrontati nel modello A."""
    exogenous = exogenous_features(cfg)
    return {
        "esterne+radiazione": exogenous,
        "esterne+radiazione+attuatori": exogenous + ACTUATORS,
    }


def build_features(data: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Dalla tabella preparata alla tabella con tutti gli ingressi dei modelli."""
    out = interpolate_gaps(data, cfg.simulazione.interpolazione_max_passi)
    out = add_hour_of_day(out)
    return add_lags(out, cfg.simulazione.ritardi_ore, cfg.preparazione.passi_per_ora)
