"""Previsione a 48 ore della radiazione interna nella serra di Scoglitti, con i modelli A e B.

Per ogni partenza (mezzanotte) i modelli sono riaddestrati sui dati precedenti e usano il meteo
Open-Meteo Previous Runs, come in scoglitti_rolling.py. Modelli confrontati:

- riferimento: trasmissivita' x radiazione esterna prevista (trasmissivita' unica, oppure una per
  ogni ora del giorno), calcolata sui soli dati precedenti la partenza;
- A (ridge, gradient boosting, MLP) con la radiazione interna come variabile da prevedere, oppure
  ("correzione") con la differenza fra radiazione interna e riferimento per ora;
- B (persistenza, ridge, LSTM) a tre variabili: Tair, Rhair e radiazione interna.

Il modello B a due variabili viene riaddestrato sulle stesse partenze, su tutto lo storico (la
configurazione attuale) e sul solo periodo con la radiazione, per vedere se aggiungere la terza
variabile peggiora temperatura e umidita'.

I vuoti del sensore riempiti (RIEMPITI.xlsx, foglio "Dati orari") servono solo per addestrare e
come storia di B: gli errori sono calcolati solo sulle ore misurate.

    python scripts/scoglitti_radiazione.py SERRA.xlsx MISURE.csv RIEMPITI.xlsx STORICO.csv \
        PREVIOUS_RUNS.csv OUT/ --dal 2026-12-01 --al 2026-12-19 \
        [--senza-lstm] [--senza-riempiti] [--meteo-storico]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import catania_8_9dic as c89  # noqa: E402
import catania_rolling as rol  # noqa: E402
import scoglitti_prove as spr  # noqa: E402
import scoglitti_rolling as sr  # noqa: E402

from integra import models  # noqa: E402

RAD = "Iint"
VARS3 = [*models.FORECAST_TARGETS, RAD]
ORA = pd.Timedelta("1h")
RIF_UNICO = "Riferimento, trasmissività unica"
RIF_ORARIO = "Riferimento, trasmissività per ora"
ORIZZONTI = {"1-24 h": slice(0, 24), "25-48 h": slice(24, 48)}
MJ = 3600 / 1e6  # W/m2 per un'ora -> MJ/m2


def leggi_misure(path) -> pd.DataFrame:
    """Export del sensore (testo separato da tabulazioni) -> medie a 10 minuti."""
    raw = pd.read_csv(path, sep="\t")
    raw.index = pd.DatetimeIndex(
        pd.to_datetime(raw.iloc[:, 0], format="%d/%m/%Y %H:%M:%S"), name="time"
    )
    d = pd.DataFrame(
        {
            "Tair": raw["Temperatura (°C)"],
            "Rhair": raw["Umidità (%RH)"],
            "VPD": raw["VPD (hPa)"] / 10,  # hPa -> kPa
            RAD: raw["Radiazione solare (W/m²)"],
        }
    )
    return d.sort_index().resample("10min").mean()


def leggi_riempiti(path) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name="Dati orari", index_col=0)
    raw.index = pd.DatetimeIndex(raw.index, name="time").round("1h")
    return pd.DataFrame(
        {
            "Tair": raw["Temperatura (°C)"],
            "Rhair": raw["Umidità (%RH)"],
            "VPD": raw["VPD (hPa)"] / 10,
            RAD: raw["Radiazione solare (W/m²)"],
        }
    )


def orarie(d10: pd.DataFrame) -> pd.DataFrame:
    """Come serra_oraria, ma la radiazione ha il proprio controllo sulle letture mancanti."""
    h = c89.serra_oraria(d10)
    r = d10[RAD].resample("1h")
    h[RAD] = r.mean().where(r.count() >= 4)
    return h


def trasmissivita(train: pd.DataFrame) -> tuple[float, pd.Series]:
    d = train[[RAD, "Iglob"]].dropna()
    unica = d[RAD].sum() / d["Iglob"].sum()
    s = d.groupby(d.index.hour).sum()
    return unica, (s[RAD] / s["Iglob"].where(s["Iglob"] > 0)).fillna(unica)


def prevedi_b(train, futuro, origine, targets, use_lstm):
    """Modelli B con le variabili `targets`: nome -> previsione delle 48 ore."""
    n = len(targets)
    storia = train.loc[origine - 24 * ORA : origine - ORA]
    finestre = models.make_windows(train, 24, 48, 1, ORA, targets)
    block = pd.concat([storia, futuro])[targets + models.FORECAST_EXOGENOUS].to_numpy().copy()
    if len(block) != 72 or np.isnan(block[:24]).any() or not len(finestre):
        return {}
    block[24:, :n] = 0.0
    persist = np.tile(block[:24, :n], (2, 1))[None]
    test = models.Windows(block[None], np.zeros((1, 48, n)), persist, pd.DatetimeIndex([origine]))
    prev = {
        "B persistenza": persist[0],
        "B ridge": models.RidgeForecaster(24).fit(finestre).predict(test)[0],
    }
    if use_lstm:
        prev["B LSTM"] = models.LstmForecaster(24).fit(finestre).predict(test)[0]
    return {k: pd.DataFrame(v, futuro.index, targets) for k, v in prev.items()}


def una_partenza(train, futuro, origine, use_lstm) -> dict[str, pd.DataFrame]:
    prev = {}
    con_rad = train.dropna(subset=c89.EXT + [RAD])
    unica, per_ora = trasmissivita(con_rad)
    prev[RIF_UNICO] = pd.DataFrame({RAD: unica * futuro["Iglob"]})
    prev[RIF_ORARIO] = pd.DataFrame(
        {RAD: futuro["Iglob"] * per_ora.reindex(futuro.index.hour).to_numpy()}
    )
    for nome, make in models.SIMULATION_MODELS.items():
        m = make().fit(con_rad[c89.EXT], con_rad[RAD])
        prev[f"A {nome}"] = pd.DataFrame({RAD: m.predict(futuro[c89.EXT])}, futuro.index)
        # variante: il modello impara solo la correzione da dare al riferimento per ora
        rif = con_rad["Iglob"] * per_ora.reindex(con_rad.index.hour).to_numpy()
        m = make().fit(con_rad[c89.EXT], con_rad[RAD] - rif)
        prev[f"A {nome}, correzione"] = prev[RIF_ORARIO] + m.predict(futuro[c89.EXT]).reshape(-1, 1)
    prev |= prevedi_b(train, futuro, origine, VARS3, use_lstm)

    # B a due variabili: serve solo al confronto su temperatura e umidita'
    due = models.FORECAST_TARGETS
    recente = train[train.index >= train[RAD].first_valid_index()]
    for etichetta, dati in [("tutto lo storico", train), ("stesso periodo", recente)]:
        for nome, p in prevedi_b(dati, futuro, origine, due, use_lstm).items():
            if nome != "B persistenza":
                prev[f"{nome}, 2 variabili ({etichetta})"] = p

    for p in prev.values():
        if RAD in p:  # niente valori negativi, e zero quando il sole e' sotto l'orizzonte
            p[RAD] = p[RAD].clip(lower=0).where(futuro["Iglob"] > 0, 0.0)
    return prev


def metriche(prev: pd.DataFrame, mis: pd.DataFrame, luce: pd.Series) -> pd.DataFrame:
    """Radiazione: errore sulle ore di luce misurate e sul totale dei giorni con tutte le ore di
    luce misurate. Temperatura e umidita': errore sulle ore misurate (almeno 18 su 24)."""
    righe = []
    for (mod, o), g in prev.groupby(["modello", "partenza"], sort=False):
        for oriz, sl in ORIZZONTI.items():
            p = g.iloc[sl]
            m, sole = mis.reindex(p.index), luce.reindex(p.index)
            base = {"modello": mod, "partenza": o, "orizzonte": oriz}
            for v in models.FORECAST_TARGETS:
                e = p[v] - m[v]
                if e.notna().sum() >= 18:
                    righe.append(base | {"indicatore": f"{v} MAE", "valore": e.abs().mean()})
            e = (p[RAD] - m[RAD])[sole]
            if p[RAD].isna().all() or e.notna().sum() < 5:
                continue
            righe.append(base | {"indicatore": "rad MAE W/m2", "valore": e.abs().mean()})
            righe.append(base | {"indicatore": "rad bias W/m2", "valore": e.mean()})
            if e.notna().all():
                tot = e.sum() * MJ
                righe.append(base | {"indicatore": "rad totale MJ/m2", "valore": abs(tot)})
                righe.append(base | {"indicatore": "rad bias totale MJ/m2", "valore": tot})
    return pd.DataFrame(righe)


def main():
    ap = argparse.ArgumentParser()
    for nome in ["serra", "misure", "riempiti", "storico", "previous_runs", "out"]:
        ap.add_argument(nome)
    ap.add_argument("--dal", default="2026-12-01")
    ap.add_argument("--al", default="2026-12-19")
    ap.add_argument("--senza-lstm", action="store_true")
    ap.add_argument(
        "--senza-riempiti", action="store_true", help="addestra solo sulle ore misurate"
    )
    ap.add_argument(
        "--meteo-storico",
        action="store_true",
        help="usa l'Historical Forecast anche per le 48 ore previste, per separare l'errore del "
        "meteo da quello del modello",
    )
    args = ap.parse_args()
    os.environ.setdefault("KERAS_BACKEND", "jax")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    serra, misure = sr.leggi_serra(args.serra), leggi_misure(args.misure)
    d10 = pd.concat([serra[serra.index < misure.index[0]], misure])
    mis = orarie(d10).asfreq("1h")
    storia = mis if args.senza_riempiti else mis.combine_first(leggi_riempiti(args.riempiti))
    storia = storia.asfreq("1h")
    meteo_h = rol.storico(args.storico)
    raw = rol.leggi_csv_openmeteo(args.previous_runs)

    tutte = []
    for origine in pd.date_range(args.dal, args.al, freq="D"):
        train, futuro = spr.prepara(storia, meteo_h, raw, origine, False)
        if args.meteo_storico:
            solo_meteo = storia[storia.index < origine].join(meteo_h, how="outer")
            solo_meteo = c89.aggiungi_ritardi(spr.add_hour_of_day(solo_meteo))
            futuro = solo_meteo.reindex(futuro.index)
        if len(futuro) != 48 or futuro[c89.EXT].isna().any().any():
            print("salto", origine.date())
            continue
        for nome, p in una_partenza(train, futuro, origine, not args.senza_lstm).items():
            p = p.reindex(columns=VARS3)
            p["modello"], p["partenza"] = nome, origine
            tutte.append(p)
        print(origine.date(), "fatto", flush=True)

    prev = pd.concat(tutte)
    prev.index.name = "time"
    prev.join(mis[VARS3], rsuffix="_misurato").to_csv(out / "previsioni.csv")
    met = metriche(prev, mis, meteo_h["Iglob"] > 0)
    met.to_csv(out / "metriche_per_partenza.csv", index=False)
    riep = met.pivot_table(
        index=["indicatore", "modello"], columns="orizzonte", values="valore",
        aggfunc=["mean", "count"],
    )  # fmt: skip
    riep.columns = [f"{'media' if a == 'mean' else 'n'} {b}" for a, b in riep.columns]
    riep = riep.round(2)
    riep.to_csv(out / "metriche_riepilogo.csv")
    pd.set_option("display.width", 200)
    print(riep.to_string())


if __name__ == "__main__":
    main()
