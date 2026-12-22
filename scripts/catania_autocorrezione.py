"""Correzioni automatiche dei picchi per il modello A (stessi tre algoritmi).

Tutte le correzioni sono calcolate dal modello sui soli dati di addestramento, a ogni nuova
previsione, senza interventi manuali:

- ingressi: radiazione cumulata dall'alba e seconda armonica dell'ora del giorno;
- peso giorno: in addestramento le ore con sole (Iglob > 50 W/m2) pesano di piu';
- correzione oraria: il modello stima il proprio errore medio per ora del giorno con una
  validazione a blocchi sui dati di addestramento e lo sottrae alla previsione.

Valutazione sulle stesse 10 partenze 8-17/12 di catania_rolling.py (meteo Previous Runs).

    python scripts/catania_autocorrezione.py SERRA.xlsx STORICO.csv PREVIOUS_RUNS.csv OUT/
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
import catania_8_9dic as c89  # noqa: E402
import catania_rolling as rol  # noqa: E402

from integra import models  # noqa: E402
from integra.config import load_serra  # noqa: E402
from integra.features import add_hour_of_day  # noqa: E402

VARS = ["Tair", "Rhair"]
EXTRA = ["Icum", "h2s", "h2c"]
PESO_GIORNO = 3.0
SOGLIA_SOLE = 50.0
BLOCCHI = 5
NOMI = {
    "Regressione lineare (ridge)": "ridge",
    "Gradient boosting": "gradient boosting",
    "Rete neurale MLP": "MLP",
}
VARIANTI = {
    "base": dict(extra=False, peso=False, corr=False),
    "+ ingressi": dict(extra=True, peso=False, corr=False),
    "+ peso giorno": dict(extra=False, peso=True, corr=False),
    "+ correzione oraria": dict(extra=False, peso=False, corr=True),
    "tutte": dict(extra=True, peso=True, corr=True),
}


def aggiungi_extra(d: pd.DataFrame) -> pd.DataFrame:
    out = d.copy()
    giorno = out.index.normalize()
    out["Icum"] = out["Iglob"].fillna(0).groupby(giorno).cumsum() * 3600 / 1e6  # MJ/m2
    ang = 2 * np.pi * out.index.hour / 24
    out["h2s"], out["h2c"] = np.sin(2 * ang), np.cos(2 * ang)
    return out


def fit(make, x, y, w=None):
    m = make()
    if w is None:
        return m.fit(x, y)
    if isinstance(m, Pipeline):
        return m.fit(x, y, **{f"{m.steps[-1][0]}__sample_weight": w})
    return m.fit(x, y, sample_weight=w)


def addestra_e_prevedi(train, futuro, make, target, feats, peso, corr):
    tr = train.dropna(subset=feats + [target])
    w = np.where(tr["Iglob"] > SOGLIA_SOLE, PESO_GIORNO, 1.0) if peso else None
    pred = fit(make, tr[feats], tr[target], w).predict(futuro[feats])
    if corr:
        # errore fuori campione per ora del giorno, con blocchi contigui di giorni
        giorni = tr.index.normalize()
        ug = np.array(sorted(giorni.unique()))
        res = pd.Series(np.nan, index=tr.index)
        for blocco in np.array_split(ug, BLOCCHI):
            te = giorni.isin(blocco)
            wt = None if w is None else w[~te]
            m = fit(make, tr.loc[~te, feats], tr.loc[~te, target], wt)
            res[te] = m.predict(tr.loc[te, feats]) - tr.loc[te, target].to_numpy()
        per_ora = res.groupby(res.index.hour).mean()
        pred = pred - per_ora.reindex(futuro.index.hour).fillna(0).to_numpy()
    return pred


def prepara(serra_h, meteo_h, prev_raw, origine):
    fine = origine + pd.Timedelta("48h")
    meteo = meteo_h.copy()
    fut = rol.previsto(prev_raw, origine)
    meteo = meteo.reindex(meteo.index.union(fut.index))
    sel = (fut.index >= origine) & (fut.index < fine)
    cols = [c for c in fut.columns if c in meteo.columns]
    meteo.loc[fut.index[sel], cols] = fut.loc[sel, cols]
    sh = serra_h[serra_h.index < origine]
    data = sh.join(meteo, how="outer")
    data = data[(data.index >= sh.index.min() - pd.Timedelta("3h")) & (data.index < fine)]
    data[list(meteo.columns)] = data[list(meteo.columns)].interpolate(limit=c89.INTERP_MAX)
    data = aggiungi_extra(c89.aggiungi_ritardi(add_hour_of_day(data)))
    train = data[data.index < origine].copy()
    train[VARS] = train[VARS].interpolate(limit=c89.INTERP_MAX, limit_area="inside")
    return train, data[(data.index >= origine) & (data.index < fine)].copy()


def prevedi(train, futuro):
    righe = []
    for var, opt in VARIANTI.items():
        feats = c89.EXT + (EXTRA if opt["extra"] else [])
        for mname, make in models.SIMULATION_MODELS.items():
            p = {
                t: addestra_e_prevedi(train, futuro, make, t, feats, opt["peso"], opt["corr"])
                for t in VARS
            }
            df = pd.DataFrame(p, index=futuro.index)
            df["modello"], df["variante"] = NOMI[mname], var
            righe.append(df)
    return pd.concat(righe)


def metriche(prev: pd.DataFrame, mis: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (m, v, o), g in prev.groupby(["modello", "variante", "partenza"]):
        g = g.join(mis[VARS], rsuffix="_mis")
        h = np.arange(len(g))
        for var in VARS:
            e = g[var] - g[var + "_mis"]
            for oriz, sel in [("1-24 h", h < 24), ("25-48 h", h >= 24)]:
                rows.append(
                    dict(
                        modello=m,
                        variante=v,
                        partenza=o,
                        variabile=var,
                        orizzonte=oriz,
                        MAE=e[sel].abs().mean(),
                        bias=e[sel].mean(),
                    )
                )
            if var == "Tair":
                gg = g.groupby(g.index.normalize())
                emax = gg["Tair"].max() - gg["Tair_mis"].max()
                for d, val in emax.dropna().items():
                    rows.append(
                        dict(
                            modello=m,
                            variante=v,
                            partenza=o,
                            variabile="Tmax",
                            orizzonte="1-24 h" if d == o else "25-48 h",
                            MAE=abs(val),
                            bias=val,
                        )
                    )
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("serra")
    ap.add_argument("storico")
    ap.add_argument("previous_runs")
    ap.add_argument("out")
    ap.add_argument("--dal", default="2026-12-08")
    ap.add_argument("--al", default="2026-12-17")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    serra = load_serra(c89.CONFIG)
    with c89.CONFIG.open("rb") as fh:
        gestione = tomllib.load(fh)["gestione_aperture"]
    d10 = c89.leggi_serra(args.serra)
    d10["Window"] = c89.finestre_da_regola(d10["Tair"], gestione, serra)
    serra_h = c89.serra_oraria(d10)
    meteo_h = rol.storico(args.storico)
    prev_raw = rol.leggi_csv_openmeteo(args.previous_runs)
    tutte = []
    for origine in pd.date_range(args.dal, args.al, freq="D"):
        train, futuro = prepara(serra_h, meteo_h, prev_raw, origine)
        if futuro[c89.EXT].isna().any().any():
            print("salto", origine.date())
            continue
        p = prevedi(train, futuro)
        p["partenza"] = origine
        tutte.append(p)
        print("fatto", origine.date(), flush=True)
    prev = pd.concat(tutte)
    prev.index.name = "time"
    prev.to_csv(out / "previsioni_autocorrezione.csv")
    met = metriche(prev, serra_h)
    met.to_csv(out / "metriche_per_partenza.csv", index=False)
    riep = met.groupby(["variabile", "orizzonte", "modello", "variante"])[["MAE", "bias"]].mean()
    riep.round(2).to_csv(out / "metriche_riepilogo.csv")
    print(riep.round(2).unstack("orizzonte").to_string())


if __name__ == "__main__":
    main()
