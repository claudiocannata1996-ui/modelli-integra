"""Divisione dei dati e metriche.

Due test, entrambi su dati mai visti in addestramento:
- test temporale: compartimenti di addestramento, dalla data di split in poi;
- test di compartimento: un compartimento escluso dall'addestramento, per tutto il periodo.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from integra.config import Config


@dataclass
class Split:
    train: pd.DataFrame
    tests: dict[str, pd.DataFrame]  # etichetta del test -> dati


def split(data: pd.DataFrame, cfg: Config) -> Split:
    """Addestramento e i due test, con le etichette definite nel config."""
    div = cfg.divisione
    in_train_comps = data["comp"].isin(div.addestramento)
    before = data.index < div.split
    return Split(
        train=data[in_train_comps & before],
        tests={
            div.etichetta_test_temporale: data[in_train_comps & ~before],
            div.etichetta_test_compartimento: data[data["comp"] == div.compartimento_test],
        },
    )


def metrics(y_true, y_pred) -> dict[str, float]:
    """MAE, RMSE e R2."""
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
        "R2": r2_score(y_true, y_pred),
    }
