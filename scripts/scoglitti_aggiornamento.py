"""Previsione aggiornata la mattina (punto 3) sulla serra di Scoglitti.

Per ogni giorno D confronta, sulle ore 6-23 di D:
- previsione di mezzanotte: partenza D 00:00, meteo emesso 24 h prima (previous_day1);
- previsione delle 6: partenza D 06:00, storico misurato fino alle 6 e meteo piu' recente
  (variabile senza suffisso di Previous Runs, cioe' la corsa piu' vicina all'ora prevista).
La corsa piu' recente include anche corse emesse dopo le 6: il guadagno misurato e' quindi un
limite superiore di quello ottenibile davvero alle 6.

    python scripts/scoglitti_aggiornamento.py SERRA.xlsx STORICO.csv PREVIOUS_RUNS.csv OUT/ \
        --misure m1.csv m2.csv --dal 2026-12-01 --al 2026-12-17
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import catania_8_9dic as c89  # noqa: E402
import catania_rolling as rol  # noqa: E402
import scoglitti_previsione as sp  # noqa: E402
import scoglitti_prove as pr  # noqa: E402
import scoglitti_rolling as sr  # noqa: E402

from integra.features import add_hour_of_day  # noqa: E402

VARS = ["Tair", "Rhair"]
# finestra di addestramento per modello, come deciso dal punto 2
FINESTRA = {"A ridge": 30, "A gradient boosting": None, "A MLP": None, "B ridge": None}


def meteo_misto(raw: pd.DataFrame, origine: pd.Timestamp) -> pd.DataFrame:
    """Meteo dalla partenza delle 6: corsa piu' recente per il giorno D, poi previous_day1."""
    giorno = origine.normalize()
    oggi = raw.index < giorno + pd.Timedelta("1D")
    m = pd.DataFrame(index=raw.index)
    for k, v in rol.NOMI.items():
        m[v] = np.where(oggi, raw[rol.colonna(raw, k)], raw[rol.colonna(raw, k, "_previous_day1")])
    return c89.allinea_meteo(m)


def prepara(serra_h, meteo_h, fut, origine):
    fine = origine + pd.Timedelta("48h")
    meteo = meteo_h.copy()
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


def previsione(serra_h, meteo_h, fut, origine):
    train, futuro = prepara(serra_h, meteo_h, fut, origine)
    if len(futuro) != 48 or futuro[c89.EXT].isna().any().any():
        return None
    out = {}
    for finestra in set(FINESTRA.values()):
        for mod, p in pr.prevedi(train, futuro, origine, finestra, c89.EXT).items():
            if FINESTRA.get(mod, "no") == finestra:
                out[mod] = p
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("serra")
    ap.add_argument("storico")
    ap.add_argument("previous_runs")
    ap.add_argument("out")
    ap.add_argument("--misure", nargs="*", default=[])
    ap.add_argument("--dal", default="2026-12-01")
    ap.add_argument("--al", default="2026-12-17")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    serra_h = c89.serra_oraria(sr.leggi_serra(args.serra))
    for f in args.misure:
        serra_h = serra_h.combine_first(sp.leggi_misure(f))
    serra_h = serra_h.asfreq("1h")
    meteo_h = rol.storico(args.storico)
    raw = rol.leggi_csv_openmeteo(args.previous_runs)

    righe, tutte = [], []
    for giorno in pd.date_range(args.dal, args.al, freq="D"):
        ore = pd.date_range(giorno + pd.Timedelta("6h"), giorno + pd.Timedelta("23h"), freq="h")
        mis = serra_h.reindex(ore)[VARS]
        if mis["Tair"].notna().sum() < 12:
            print("salto", giorno.date(), "(misure insufficienti)")
            continue
        o6 = giorno + pd.Timedelta("6h")
        casi = {
            "mezzanotte (meteo di 24 h prima)": (giorno, rol.previsto(raw, giorno)),
            "ore 6 (meteo piu' recente)": (o6, meteo_misto(raw, o6)),
        }
        for caso, (origine, fut) in casi.items():
            prev = previsione(serra_h, meteo_h, fut, origine)
            if prev is None:
                print("salto", giorno.date(), caso)
                continue
            for mod, p in prev.items():
                q = p.reindex(ore)
                df = q.join(mis, rsuffix="_misurato")
                df["modello"], df["caso"], df["giorno"] = mod, caso, giorno
                tutte.append(df)
                for v in VARS:
                    e = (q[v] - mis[v]).dropna()
                    righe.append({"giorno": giorno.date(), "modello": mod, "caso": caso,
                                  "variabile": v, "MAE ore 6-23": e.abs().mean(),
                                  "bias": e.mean()})  # fmt: skip
        print(giorno.date(), "fatto", flush=True)
    det = pd.DataFrame(righe)
    det.to_csv(out / "metriche_per_giorno.csv", index=False)
    pd.concat(tutte).to_csv(out / "previsioni.csv")
    riep = det.groupby(["variabile", "modello", "caso"])[["MAE ore 6-23", "bias"]].mean().round(2)
    riep.to_csv(out / "metriche_riepilogo.csv")
    print(riep.unstack("caso").to_string())


if __name__ == "__main__":
    main()
