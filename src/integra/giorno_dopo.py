"""Previsione del clima interno del giorno dopo in una serra, con i dati giornalieri SIAS
della stazione piu' vicina al posto della previsione meteo.

Idea: la sera del giorno D si vuole sapere la temperatura (e l'umidita') media della serra nel
giorno D+1. Come "previsione meteo" si usano i valori SIAS misurati il giorno D+1: e' una
previsione perfetta, quindi il risultato e' un limite superiore. Per avvicinarsi al caso reale,
il test viene ripetuto aggiungendo alla temperatura SIAS del giorno dopo un errore casuale pari
a quello tipico delle previsioni (`errore_previsione_Tmed_C` nel config).

Modelli confrontati, tutti sugli stessi giorni di test:
- Persistenza: domani come oggi (valore misurato in serra il giorno D).
- Meteo SIAS + scarto medio: temperatura (o umidita') SIAS del giorno dopo piu' lo scarto medio
  serra-esterno visto in addestramento.
- Ridge e gradient boosting, con due gruppi di ingressi: solo meteo SIAS (oggi e domani) e
  meteo SIAS + clima della serra di oggi.

Come nel resto del pacchetto, le funzioni ricevono e restituiscono tabelle: i file li legge e
li scrive `cli.py`.
"""

from __future__ import annotations

import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from integra.physics import latlon_to_utm

SEED = 0
DA_COMPLETARE = "DA COMPLETARE"

# ---------------------------------------------------------------------------------------------
# Configurazione
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SerraCfg:
    nome: str
    latitudine: float | str
    longitudine: float | str
    file: str
    separatore: str
    decimale: str
    colonna_tempo: str
    formato_tempo: str
    colonna_Tair: str
    colonna_UR: str
    passo_min: int | str
    copertura_minima: float
    tair_valida: list[float]


@dataclass(frozen=True)
class SiasCfg:
    file: str
    stazione: str
    variabili: list[str]


@dataclass(frozen=True)
class PeriodoCfg:
    inizio: str
    fine: str


@dataclass(frozen=True)
class DivisioneCfg:
    data_split: str
    quota_test: float


@dataclass(frozen=True)
class ModelloCfg:
    obiettivi: list[str]
    errore_previsione_Tmed_C: float


@dataclass(frozen=True)
class ConfigGiornoDopo:
    serra: SerraCfg
    sias: SiasCfg
    periodo: PeriodoCfg
    divisione: DivisioneCfg
    modello: ModelloCfg
    percorso: Path = field(compare=False)

    def da_completare(self, per_eseguire: bool = True) -> list[str]:
        """Campi ancora segnati "DA COMPLETARE". Con `per_eseguire` esclude la posizione della
        serra, che serve solo a scegliere la stazione."""
        skip = {"serra.latitudine", "serra.longitudine"} if per_eseguire else set()
        out = []
        for section in ("serra", "sias", "periodo", "divisione", "modello"):
            obj = getattr(self, section)
            for f in fields(obj):
                name = f"{section}.{f.name}"
                if getattr(obj, f.name) == DA_COMPLETARE and name not in skip:
                    out.append(name)
        return out


SIAS_VARIABILI = {
    "Tmed": r"Temperatura aria media",
    "Tmax": r"Temperatura aria massima",
    "Tmin": r"Temperatura aria minima",
    "URmax": r"Umidit.+ relativa massima",
    "URmin": r"Umidit.+ relativa minima",
    "Rad": r"Radiazione solare",
    "Pioggia": r"Precipitazioni",
    "Vento": r"Velocit.+ vento 2m media",
    "ET0": r"Evapotraspirazione",
}
OBIETTIVI = ["Tair_media", "Tair_max", "Tair_min", "UR_media", "UR_max", "UR_min"]


def _section(cls, raw: dict, name: str):
    if name not in raw:
        raise ValueError(f"Sezione [{name}] mancante nel file di configurazione")
    values = raw[name]
    expected = {f.name for f in fields(cls)}
    missing, extra = expected - values.keys(), values.keys() - expected
    if missing or extra:
        raise ValueError(
            f"Sezione [{name}]: campi mancanti {sorted(missing)}, campi sconosciuti {sorted(extra)}"
        )
    return cls(**values)


def load_config_giorno_dopo(path: str | Path) -> ConfigGiornoDopo:
    """Legge `configs/catania_giorno_dopo.toml` (o una sua copia) e controlla i valori noti."""
    path = Path(path)
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    cfg = ConfigGiornoDopo(
        serra=_section(SerraCfg, raw, "serra"),
        sias=_section(SiasCfg, raw, "sias"),
        periodo=_section(PeriodoCfg, raw, "periodo"),
        divisione=_section(DivisioneCfg, raw, "divisione"),
        modello=_section(ModelloCfg, raw, "modello"),
        percorso=path,
    )
    unknown = set(cfg.sias.variabili) - SIAS_VARIABILI.keys()
    if unknown:
        raise ValueError(
            f"[sias] variabili sconosciute {sorted(unknown)}: usa {list(SIAS_VARIABILI)}"
        )
    unknown = set(cfg.modello.obiettivi) - set(OBIETTIVI)
    if unknown:
        raise ValueError(f"[modello] obiettivi sconosciuti {sorted(unknown)}: usa {OBIETTIVI}")
    if not 0 < cfg.divisione.quota_test < 1:
        raise ValueError("[divisione] quota_test deve essere tra 0 e 1")
    if not 0 < cfg.serra.copertura_minima <= 1:
        raise ValueError("[serra] copertura_minima deve essere tra 0 e 1")
    return cfg


# ---------------------------------------------------------------------------------------------
# Dati
# ---------------------------------------------------------------------------------------------


def sias_daily(raw: pd.DataFrame, stazione: str) -> pd.DataFrame:
    """Dal CSV puntuale SIAS (Stazione;Grandezza;Data rilevazione;Ora rilevazione;Valore) a una
    tabella con un giorno per riga e una colonna per variabile (nomi di `SIAS_VARIABILI`)."""
    names = raw["Stazione"].astype(str).str.strip()
    if stazione not in set(names):
        raise ValueError(
            f"Stazione {stazione!r} non presente nel file SIAS. Stazioni: {sorted(set(names))}"
        )
    d = raw[names == stazione]
    var = pd.Series(np.nan, index=d.index, dtype=object)
    for short, pattern in SIAS_VARIABILI.items():
        var[d["Grandezza"].astype(str).str.contains(pattern, regex=True)] = short
    d = d.assign(
        var=var,
        date=pd.to_datetime(d["Data rilevazione"], format="%d/%m/%Y"),
        val=pd.to_numeric(d["Valore"].astype(str).str.replace(",", "."), errors="coerce"),
    ).dropna(subset=["var"])
    out = d.pivot_table(index="date", columns="var", values="val", aggfunc="mean")
    out.columns.name = None
    return out.asfreq("D")


def serra_daily(raw: pd.DataFrame, cfg: SerraCfg) -> pd.DataFrame:
    """Dai dati interni a passo fisso (temperatura e umidita') alle statistiche giornaliere.

    Un giorno e' valido se ha almeno `copertura_minima` delle letture attese con il passo
    `passo_min`; le temperature fuori da `tair_valida` e le UR fuori da 0-100 sono scartate."""
    fmt = cfg.formato_tempo or None
    t = pd.to_datetime(raw[cfg.colonna_tempo], format=fmt, dayfirst=fmt is None)

    def num(col: str) -> pd.Series:
        s = raw[col]
        if not pd.api.types.is_numeric_dtype(s):
            s = s.astype(str).str.replace(cfg.decimale, ".", regex=False)
        return pd.to_numeric(s, errors="coerce")

    d = pd.DataFrame(
        {"Tair": num(cfg.colonna_Tair).values, "UR": num(cfg.colonna_UR).values}, index=t
    )
    d = d[~d.index.duplicated()].sort_index()
    lo, hi = cfg.tair_valida
    d.loc[~d["Tair"].between(lo, hi), "Tair"] = np.nan
    d.loc[~d["UR"].between(0, 100), "UR"] = np.nan

    day = d.resample("D")
    out = pd.concat(
        {
            "Tair_media": day["Tair"].mean(),
            "Tair_max": day["Tair"].max(),
            "Tair_min": day["Tair"].min(),
            "UR_media": day["UR"].mean(),
            "UR_max": day["UR"].max(),
            "UR_min": day["UR"].min(),
        },
        axis=1,
    )
    expected = 24 * 60 / float(cfg.passo_min)
    for var, cols in [("Tair", OBIETTIVI[:3]), ("UR", OBIETTIVI[3:])]:
        cov = day[var].count() / expected
        out[f"copertura_{var}"] = cov.round(3)
        out.loc[cov < cfg.copertura_minima, cols] = np.nan
    out.index.name = "date"
    return out


def nearest_stations(meta: pd.DataFrame, lat: float, lon: float, n: int = 5) -> pd.DataFrame:
    """Stazioni SIAS piu' vicine a un punto, dai metadati (coord_X_utm, coord_Y_utm in UTM 33)."""
    east, north = latlon_to_utm(lat, lon)
    x = pd.to_numeric(meta["coord_X_utm"], errors="coerce")
    y = pd.to_numeric(meta["coord_Y_utm"], errors="coerce")
    out = meta.assign(distanza_km=(np.hypot(x - east, y - north) / 1000).round(1))
    keep = [
        c for c in ["Codice_Stazione", "Provincia", "Comune", "Località", "quota_mslm"] if c in out
    ]
    return out.sort_values("distanza_km")[keep + ["distanza_km"]].head(n).reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# Tabella dei modelli: una riga per giorno di previsione (D+1)
# ---------------------------------------------------------------------------------------------


@dataclass
class Tabella:
    data: pd.DataFrame  # indice = giorno previsto (D+1)
    meteo_domani: list[str]  # SIAS del giorno D+1, la "previsione"
    meteo_oggi: list[str]  # SIAS del giorno D
    serra_oggi: list[str]  # clima della serra del giorno D
    stagione: list[str]


def build_table(serra: pd.DataFrame, sias: pd.DataFrame, cfg: ConfigGiornoDopo) -> Tabella:
    """Unisce serra e SIAS e costruisce ingressi e obiettivi per la previsione del giorno dopo."""
    missing = [v for v in cfg.sias.variabili if v not in sias]
    if missing:
        raise ValueError(f"Variabili SIAS assenti per la stazione {cfg.sias.stazione!r}: {missing}")
    serra = serra.asfreq("D")
    start = max(serra.index.min(), sias.index.min() + pd.Timedelta(days=1))
    end = min(serra.index.max(), sias.index.max())
    if cfg.periodo.inizio:
        start = max(start, pd.Timestamp(cfg.periodo.inizio))
    if cfg.periodo.fine:
        end = min(end, pd.Timestamp(cfg.periodo.fine))
    if start > end:
        raise ValueError(
            f"Nessun giorno in comune: serra dal {serra.index.min():%d/%m/%Y} al "
            f"{serra.index.max():%d/%m/%Y}, SIAS dal {sias.index.min():%d/%m/%Y} al "
            f"{sias.index.max():%d/%m/%Y}. Servono i dati SIAS del periodo della serra."
        )
    days = pd.date_range(start, end, freq="D", name="date")
    met = sias[cfg.sias.variabili].reindex(days.union(days - pd.Timedelta(days=1)))
    s = serra.reindex(days.union(days - pd.Timedelta(days=1)))

    t = pd.DataFrame(index=days)
    dom = [f"{v}_domani" for v in cfg.sias.variabili]
    oggi = [f"{v}_oggi" for v in cfg.sias.variabili]
    t[dom] = met.reindex(days).to_numpy()
    t[oggi] = met.shift(1, freq="D").reindex(days).to_numpy()
    serra_cols = list(dict.fromkeys(["Tair_media", "UR_media", *cfg.modello.obiettivi]))
    s_oggi = [f"{c}_oggi" for c in serra_cols]
    t[s_oggi] = s[serra_cols].shift(1, freq="D").reindex(days).to_numpy()
    doy = days.dayofyear.to_numpy()
    t["giorno_sin"] = np.sin(2 * np.pi * doy / 365.25)
    t["giorno_cos"] = np.cos(2 * np.pi * doy / 365.25)
    for c in cfg.modello.obiettivi:
        t[c] = s[c].reindex(days).to_numpy()
    return Tabella(t, dom, oggi, s_oggi, ["giorno_sin", "giorno_cos"])


def split_date(days: pd.DatetimeIndex, cfg: ConfigGiornoDopo) -> pd.Timestamp:
    """Data dalla quale inizia il test."""
    if cfg.divisione.data_split:
        return pd.Timestamp(cfg.divisione.data_split)
    return days[int(len(days) * (1 - cfg.divisione.quota_test))]


# ---------------------------------------------------------------------------------------------
# Modelli
# ---------------------------------------------------------------------------------------------

MODELLI: dict[str, Callable[[], object]] = {
    "Ridge": lambda: make_pipeline(StandardScaler(), Ridge(1.0)),
    "Gradient boosting": lambda: HistGradientBoostingRegressor(
        max_iter=200, learning_rate=0.05, min_samples_leaf=10, random_state=SEED
    ),
}


def _riferimento_esterno(obiettivo: str, x: pd.DataFrame) -> pd.Series | None:
    """Grandezza SIAS del giorno dopo confrontabile con l'obiettivo, se disponibile."""
    if obiettivo.startswith("Tair") and "Tmed_domani" in x:
        return x["Tmed_domani"]
    if obiettivo.startswith("UR") and {"URmax_domani", "URmin_domani"} <= set(x.columns):
        return (x["URmax_domani"] + x["URmin_domani"]) / 2
    return None


def _metrics(y, p) -> dict[str, float]:
    return {
        "MAE": mean_absolute_error(y, p),
        "RMSE": mean_squared_error(y, p) ** 0.5,
        "R2": r2_score(y, p) if len(y) > 1 else np.nan,
        "bias": float(np.mean(np.asarray(p) - np.asarray(y))),
        "giorni": len(y),
    }


@dataclass
class RisultatoGiornoDopo:
    metriche: pd.DataFrame
    previsioni: pd.DataFrame  # una riga per giorno di test e obiettivo
    split: pd.Timestamp
    giorni_addestramento: int


def forecast_next_day(tab: Tabella, cfg: ConfigGiornoDopo) -> RisultatoGiornoDopo:
    """Addestra e confronta i modelli su ogni obiettivo, con meteo del giorno dopo perfetto e
    con un errore di previsione simulato sulla temperatura SIAS."""
    sets = {
        "solo meteo SIAS": tab.meteo_domani + tab.meteo_oggi + tab.stagione,
        "meteo SIAS + serra di oggi": tab.meteo_domani
        + tab.meteo_oggi
        + tab.serra_oggi
        + tab.stagione,
    }
    all_feats = sets["meteo SIAS + serra di oggi"]
    sd = cfg.modello.errore_previsione_Tmed_C
    meteo_cases = {"misurato (previsione perfetta)": 0.0}
    if sd > 0 and "Tmed_domani" in tab.data:
        meteo_cases[f"con errore di previsione (Tmed ± {sd:g} °C)"] = sd

    rows, preds = [], []
    split_at, n_train = None, 0
    for target in cfg.modello.obiettivi:
        d = tab.data.dropna(subset=[*all_feats, target])
        if len(d) < 20:
            raise ValueError(f"Solo {len(d)} giorni completi per {target}: troppo pochi")
        split_at = split_date(d.index, cfg)
        train, test = d[d.index < split_at], d[d.index >= split_at]
        if len(train) < 10 or len(test) < 5:
            raise ValueError(
                f"{target}: {len(train)} giorni per addestrare, {len(test)} per il test: pochi"
            )
        n_train = len(train)
        fitted = {
            (sname, mname): make().fit(train[feats], train[target])
            for sname, feats in sets.items()
            for mname, make in MODELLI.items()
        }
        ref_train = _riferimento_esterno(target, train)
        offset = None if ref_train is None else float((train[target] - ref_train).mean())
        persist = f"{target}_oggi"

        rng = np.random.default_rng(SEED)
        noise = rng.normal(0, 1, len(test))
        for case, err in meteo_cases.items():
            x = test.copy()
            if err:
                x["Tmed_domani"] = x["Tmed_domani"] + err * noise
            p = {"Persistenza (domani come oggi)": x[persist]}
            ref = _riferimento_esterno(target, x)
            if ref is not None:
                p["Meteo SIAS + scarto medio"] = ref + offset
            for (sname, mname), model in fitted.items():
                p[f"{mname}, {sname}"] = pd.Series(model.predict(x[sets[sname]]), index=x.index)
            for mname, pred in p.items():
                rows.append(
                    {"obiettivo": target, "meteo del giorno dopo": case, "modello": mname,
                     **_metrics(test[target], pred)}
                )  # fmt: skip
                preds.append(
                    pd.DataFrame(
                        {
                            "obiettivo": target,
                            "meteo del giorno dopo": case,
                            "modello": mname,
                            "misurato": test[target],
                            "previsto": pred.to_numpy(),
                        },
                        index=test.index,
                    )  # fmt: skip
                )
    metriche = pd.DataFrame(rows).sort_values(["obiettivo", "meteo del giorno dopo", "MAE"])
    return RisultatoGiornoDopo(metriche.reset_index(drop=True), pd.concat(preds), split_at, n_train)
