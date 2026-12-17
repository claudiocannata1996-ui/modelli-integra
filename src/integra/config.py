"""Lettura e controllo dei file di configurazione in `configs/`.

Il codice dice come si calcola, il config dice con quali valori. Ogni sezione del file TOML
diventa una dataclass immutabile; gli errori (campi mancanti, date incoerenti) emergono
subito, al caricamento, invece che a meta' di un addestramento.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields
from datetime import date, datetime
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class Sito:
    nome: str
    latitudine: float
    longitudine: float
    compartimenti: list[str]


@dataclass(frozen=True)
class Preparazione:
    passo: str
    ffill_interne_min: int
    ffill_meteo_min: int
    ffill_attuatori_min: int
    copertura_minima_min: int
    tair_valida: list[float]

    @property
    def passo_td(self) -> pd.Timedelta:
        return pd.Timedelta(self.passo)

    @property
    def passi_per_ora(self) -> int:
        """Numero di intervalli in un'ora (1 a passo orario, 4 a 15 minuti)."""
        return int(pd.Timedelta("1h") / self.passo_td)


@dataclass(frozen=True)
class Divisione:
    data_split: date
    addestramento: list[str]
    compartimento_test: str
    etichetta_test_temporale: str
    etichetta_test_compartimento: str

    @property
    def split(self) -> pd.Timestamp:
        return pd.Timestamp(self.data_split)


@dataclass(frozen=True)
class Simulazione:
    ritardi_ore: list[int]
    interpolazione_max_passi: int


@dataclass(frozen=True)
class Previsione:
    storia_ore: int
    orizzonte_ore: int
    data_esempio: datetime


@dataclass(frozen=True)
class Scenari:
    ombreggiamento: list[float]
    periodo: list[date]
    escludi: list[date]
    soglia_giorno_Wm2: float
    soglie_Tair: list[float]
    soglia_VPD: float


@dataclass(frozen=True)
class Config:
    sito: Sito
    preparazione: Preparazione
    divisione: Divisione
    simulazione: Simulazione
    previsione: Previsione
    scenari: Scenari
    percorso: Path


def _section(cls, raw: dict, name: str):
    """Costruisce la dataclass `cls` dalla sezione `name`, segnalando campi mancanti o in piu'."""
    if name not in raw:
        raise ValueError(f"Sezione [{name}] mancante nel file di configurazione")
    values = raw[name]
    expected = {f.name for f in fields(cls)}
    missing = expected - values.keys()
    extra = values.keys() - expected
    if missing or extra:
        raise ValueError(
            f"Sezione [{name}]: campi mancanti {sorted(missing)}, campi sconosciuti {sorted(extra)}"
        )
    return cls(**values)


def _validate(cfg: Config) -> None:
    prep = cfg.preparazione
    if pd.Timedelta("1h") % prep.passo_td != pd.Timedelta(0):
        raise ValueError(f"Il passo {prep.passo!r} deve dividere esattamente un'ora")
    if not 0 < prep.copertura_minima_min <= prep.passo_td / pd.Timedelta("1min"):
        raise ValueError("copertura_minima_min deve essere compresa tra 1 e la durata del passo")
    div = cfg.divisione
    unknown = set(div.addestramento + [div.compartimento_test]) - set(cfg.sito.compartimenti)
    if unknown:
        raise ValueError(f"Compartimenti non presenti in [sito]: {sorted(unknown)}")
    if div.compartimento_test in div.addestramento:
        raise ValueError("Il compartimento di test non puo' essere usato per l'addestramento")
    prev = cfg.previsione
    if prev.orizzonte_ore % 24 or prev.storia_ore < 24:
        raise ValueError("orizzonte_ore deve essere multiplo di 24 e storia_ore almeno 24")
    for name in ("periodo", "escludi"):
        start, end = getattr(cfg.scenari, name)
        if start >= end:
            raise ValueError(f"[scenari] {name}: la data iniziale deve precedere quella finale")


def load_config(path: str | Path) -> Config:
    """Legge un file TOML di `configs/` e restituisce la configurazione controllata."""
    path = Path(path)
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    cfg = Config(
        sito=_section(Sito, raw, "sito"),
        preparazione=_section(Preparazione, raw, "preparazione"),
        divisione=_section(Divisione, raw, "divisione"),
        simulazione=_section(Simulazione, raw, "simulazione"),
        previsione=_section(Previsione, raw, "previsione"),
        scenari=_section(Scenari, raw, "scenari"),
        percorso=path,
    )
    _validate(cfg)
    return cfg
