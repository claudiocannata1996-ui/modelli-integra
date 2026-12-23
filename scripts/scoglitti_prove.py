"""Prove di miglioramento dei modelli sulla serra di Scoglitti (stessi algoritmi).

Varianti confrontate sulle stesse partenze giornaliere (previsione a 48 ore, meteo Previous Runs):

- finestra di addestramento: tutto lo storico, ultimi 45 o 30 giorni, oppure tutto lo storico
  pesato sui giorni recenti (peso dimezzato ogni 30 giorni);
- ingressi meteo in piu' (nuvolosita' e punto di rugiada), se presenti nei file Open-Meteo.

Lo storico e' il file della serra piu' i CSV orari di misure successive.

    python scripts/scoglitti_prove.py SERRA.xlsx STORICO.csv PREVIOUS_RUNS.csv OUT/ \
        --misure m1.csv m2.csv --dal 2026-12-01 --al 2026-12-16 [--ingressi-extra]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
import catania_8_9dic as c89  # noqa: E402
import catania_rolling as rol  # noqa: E402
import scoglitti_previsione as sp  # noqa: E402
import scoglitti_rolling as sr  # noqa: E402

from integra import models  # noqa: E402
from integra.features import add_hour_of_day  # noqa: E402

VARS = ["Tair", "Rhair"]
EXTRA_METEO = {"cloud_cover": "Cloud", "dew_point_2m": "Tdew"}
FINESTRE = {"tutto lo storico": None, "ultimi 45 giorni": 45, "ultimi 30 giorni": 30,
            "pesato (dimezza ogni 30 giorni)": "peso"}  # fmt: skip
MEZZA_VITA_GIORNI = 30.0


def _media_oraria(s: pd.Series) -> pd.Series:
    """Variabili istantanee a hh:00 -> media dell'intervallo hh:00-hh+1:00 (come allinea_meteo)."""
    return (s + s.shift(-1)) / 2


def meteo_storico(path, extra: bool) -> pd.DataFrame:
    raw = rol.leggi_csv_openmeteo(path)
    m = rol.storico(path)
    if extra:
        for k, v in EXTRA_METEO.items():
            m[v] = _media_oraria(raw[rol.colonna(raw, k)]).reindex(m.index)
    return m


def meteo_previsto(raw: pd.DataFrame, origine: pd.Timestamp, extra: bool) -> pd.DataFrame:
    m = rol.previsto(raw, origine)
    if extra:
        giorno2 = raw.index >= origine + pd.Timedelta("1D")
        for k, v in EXTRA_METEO.items():
            s = pd.Series(
                np.where(
                    giorno2,
                    raw[rol.colonna(raw, k, "_previous_day2")],
                    raw[rol.colonna(raw, k, "_previous_day1")],
                ),
                index=raw.index,
            )
            m[v] = _media_oraria(s).reindex(m.index)
    return m


def prepara(serra_h, meteo_h, raw, origine, extra):
    fine = origine + pd.Timedelta("48h")
    meteo = meteo_h.copy()
    fut = meteo_previsto(raw, origine, extra)
    sel = (fut.index >= origine) & (fut.index < fine)
    cols = [c for c in fut.columns if c in meteo.columns]
    meteo.loc[fut.index[sel], cols] = fut.loc[sel, cols]
    sh = serra_h[serra_h.index < origine]
    data = sh.join(meteo, how="outer")
    data = data[(data.index >= sh.index.min() - pd.Timedelta("3h")) & (data.index < fine)]
    data[list(meteo.columns)] = data[list(meteo.columns)].interpolate(limit=c89.INTERP_MAX)
    data = c89.aggiungi_ritardi(add_hour_of_day(data))
    train = data[data.index < origine].copy()
    train[c89.TARGETS] = train[c89.TARGETS].interpolate(limit=c89.INTERP_MAX, limit_area="inside")
    return train, data[(data.index >= origine) & (data.index < fine)].copy()


def fit(make, x, y, w):
    m = make()
    if w is None:
        return m.fit(x, y)
    if isinstance(m, Pipeline):
        return m.fit(x, y, **{f"{m.steps[-1][0]}__sample_weight": w})
    return m.fit(x, y, sample_weight=w)


def prevedi(train, futuro, origine, finestra, feats):
    if isinstance(finestra, int):
        train = train[train.index >= origine - pd.Timedelta(days=finestra)]
    tr = train.dropna(subset=feats + c89.TARGETS)
    w = None
    if finestra == "peso":
        eta = (origine - tr.index).total_seconds().to_numpy() / 86400
        w = 0.5 ** (eta / MEZZA_VITA_GIORNI)
    prev = {}
    for name, make in models.SIMULATION_MODELS.items():
        p = {t: fit(make, tr[feats], tr[t], w).predict(futuro[feats]) for t in VARS}
        prev[sp.NOMI["A " + name]] = pd.DataFrame(p, index=futuro.index)
    storia = train.loc[origine - pd.Timedelta("24h") : origine - pd.Timedelta("1h")]
    tr_w = models.make_windows(train, 24, 48, 1, pd.Timedelta("1h"))
    block = pd.concat([storia, futuro])[models.FORECAST_TARGETS + models.FORECAST_EXOGENOUS]
    block = block.to_numpy().copy()
    if len(block) == 72 and not np.isnan(block[:24]).any() and len(tr_w):
        block[24:, :2] = 0.0
        test = models.Windows(block[None], np.zeros((1, 48, 2)), np.zeros((1, 48, 2)),
                              pd.DatetimeIndex([origine]))  # fmt: skip
        prev["B ridge"] = pd.DataFrame(
            models.RidgeForecaster(24).fit(tr_w).predict(test)[0], futuro.index, VARS
        )
    return prev


def metriche(prev: pd.DataFrame, mis: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (var_, mod, o), g in prev.groupby(["variante", "modello", "partenza"]):
        g = g.join(mis[VARS], rsuffix="_mis")
        h = np.arange(len(g))
        for v in VARS:
            e = g[v] - g[v + "_mis"]
            for oriz, sel in [("1-24 h", h < 24), ("25-48 h", h >= 24)]:
                if e[sel].notna().sum() < 18:
                    continue
                rows.append(dict(variante=var_, modello=mod, partenza=o, variabile=v,
                                 indicatore="MAE " + oriz, valore=e[sel].abs().mean()))  # fmt: skip
                notte = sel & (g.index.hour < 7)
                rows.append(dict(variante=var_, modello=mod, partenza=o, variabile=v,
                                 indicatore="MAE notte (0-6) " + oriz,
                                 valore=e[notte].abs().mean()))  # fmt: skip
                if v == "Tair":
                    gg = g[sel]
                    giorno = gg.between_time("10:00", "15:00")["Tair_mis"]
                    if giorno.notna().sum() == 6:
                        err = abs(gg["Tair"].max() - gg["Tair_mis"].max())
                        rows.append(dict(variante=var_, modello=mod, partenza=o, variabile=v,
                                         indicatore="errore sulla massima " + oriz,
                                         valore=err))  # fmt: skip
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("serra")
    ap.add_argument("storico")
    ap.add_argument("previous_runs")
    ap.add_argument("out")
    ap.add_argument("--misure", nargs="*", default=[])
    ap.add_argument("--dal", default="2026-12-01")
    ap.add_argument("--al", default="2026-12-16")
    ap.add_argument("--ingressi-extra", action="store_true")
    ap.add_argument("--finestre", nargs="*", default=list(FINESTRE))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    serra_h = c89.serra_oraria(sr.leggi_serra(args.serra))
    for f in args.misure:
        serra_h = serra_h.combine_first(sp.leggi_misure(f))
    serra_h = serra_h.asfreq("1h")
    raw = rol.leggi_csv_openmeteo(args.previous_runs)
    varianti = [(f, c89.EXT, False) for f in args.finestre]
    if args.ingressi_extra:
        varianti += [(f + " + nuvolosita' e rugiada", c89.EXT + list(EXTRA_METEO.values()), True)
                     for f in args.finestre]  # fmt: skip
    meteo = {False: rol.storico(args.storico)}
    if args.ingressi_extra:
        meteo[True] = meteo_storico(args.storico, True)

    tutte = []
    for origine in pd.date_range(args.dal, args.al, freq="D"):
        cache = {}
        for nome, feats, extra in varianti:
            if extra not in cache:
                cache[extra] = prepara(serra_h, meteo[extra], raw, origine, extra)
            train, futuro = cache[extra]
            if len(futuro) != 48 or futuro[feats].isna().any().any():
                print("salto", origine.date(), nome)
                continue
            finestra = FINESTRE[nome.split(" + ")[0]]
            for mod, p in prevedi(train, futuro, origine, finestra, feats).items():
                p = p.copy()
                p["variante"], p["modello"], p["partenza"] = nome, mod, origine
                tutte.append(p)
        print(origine.date(), "fatto", flush=True)
    prev = pd.concat(tutte)
    prev.index.name = "time"
    prev.to_csv(out / "previsioni.csv")
    met = metriche(prev, serra_h)
    met.to_csv(out / "metriche_per_partenza.csv", index=False)
    riep = met.groupby(["variabile", "indicatore", "modello", "variante"])["valore"].mean()
    riep = riep.unstack("variante").round(2)
    riep.to_csv(out / "metriche_riepilogo.csv")
    pd.set_option("display.width", 250)
    print(riep.to_string())


if __name__ == "__main__":
    main()
