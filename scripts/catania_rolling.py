"""Serra di Catania: previsioni ripetute a 48 ore, una per ogni giorno di partenza.

Per ogni partenza (mezzanotte) i modelli A e B della LA 2.5 vengono riaddestrati sui soli dati
della serra precedenti, e il meteo delle 48 ore previste e' quello emesso in anticipo (Open-Meteo
Previous Runs): previous_day1 per le prime 24 ore, previous_day2 per le ore 25-48. Le ore 1-24 sono
quindi previste con un meteo vecchio di 24 ore e le ore 25-48 con uno vecchio di 48: e' una
stima prudente dell'orizzonte reale.

Uso:
    python scripts/catania_rolling.py SERRA.xlsx HISTORICAL.csv PREVIOUS_RUNS.csv USCITA \
        --dal 2026-12-08 --al 2026-12-17 [--senza-lstm]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tomllib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import catania_8_9dic as c89  # noqa: E402

from integra import models  # noqa: E402
from integra.config import load_serra  # noqa: E402
from integra.features import add_hour_of_day  # noqa: E402

VARS = ["Tair", "Rhair"]


def leggi_csv_openmeteo(path) -> pd.DataFrame:
    raw = pd.read_csv(path, skiprows=3)
    raw.index = pd.DatetimeIndex(pd.to_datetime(raw.iloc[:, 0]), name="time")
    return raw.iloc[:, 1:]


NOMI = {
    "temperature_2m": "Tout",
    "relative_humidity_2m": "Rhout",
    "shortwave_radiation": "Iglob",
    "precipitation": "Rain",
    "wind_speed_10m": "Windsp",
}


def colonna(raw, chiave, suffisso=""):
    return [c for c in raw.columns if c.split(" ")[0] == f"{chiave}{suffisso}"][0]


def storico(path) -> pd.DataFrame:
    raw = leggi_csv_openmeteo(path)
    return c89.allinea_meteo(pd.DataFrame({v: raw[colonna(raw, k)] for k, v in NOMI.items()}))


def previsto(raw: pd.DataFrame, origine: pd.Timestamp) -> pd.DataFrame:
    """Meteo previsto per le 48 ore da `origine`: previous_day1 nelle prime 24, poi day2."""
    giorno2 = raw.index >= origine + pd.Timedelta("1D")
    m = pd.DataFrame(index=raw.index)
    for k, v in NOMI.items():
        m[v] = np.where(
            giorno2, raw[colonna(raw, k, "_previous_day2")], raw[colonna(raw, k, "_previous_day1")]
        )
    return c89.allinea_meteo(m)


def una_partenza(d10, serra_h, meteo_h, prev_raw, origine, gestione, serra, use_lstm):
    fine = origine + pd.Timedelta("48h")
    meteo = meteo_h.copy()
    fut_met = previsto(prev_raw, origine)
    sel = (fut_met.index >= origine) & (fut_met.index < fine)
    cols = [c for c in fut_met.columns if c in meteo.columns]
    meteo.loc[fut_met.index[sel], cols] = fut_met.loc[sel, cols]

    sh = serra_h[serra_h.index < origine]
    data = sh.join(meteo, how="outer")
    data = data[(data.index >= sh.index.min() - pd.Timedelta("3h")) & (data.index < fine)]
    data[list(meteo.columns)] = data[list(meteo.columns)].interpolate(limit=c89.INTERP_MAX)
    data = c89.aggiungi_ritardi(add_hour_of_day(data))
    train = data[data.index < origine].copy()
    sc = ["Tair", "Rhair", "VPD", "Window"]
    train[sc] = train[sc].interpolate(limit=c89.INTERP_MAX, limit_area="inside")
    futuro = data[(data.index >= origine) & (data.index < fine)].copy()

    prev = {}
    for (set_name, model_name), p in c89.simula_A(train, futuro, gestione, serra).items():
        tag = "A " + model_name + (" + finestre" if "attuatori" in set_name else "")
        prev[tag] = pd.DataFrame(p, index=futuro.index)[VARS]

    storia = train.loc[origine - pd.Timedelta("24h") : origine - pd.Timedelta("1h")]
    sf = pd.concat([storia, futuro])
    tr_w = models.make_windows(train, 24, 48, 1, pd.Timedelta("1h"))
    block = sf[models.FORECAST_TARGETS + models.FORECAST_EXOGENOUS].to_numpy().copy()
    if len(block) != 72 or np.isnan(block[:24]).any():
        return None
    block[24:, :2] = 0.0
    persist = np.tile(block[:24, :2], (2, 1))[None]
    test = models.Windows(block[None], np.zeros((1, 48, 2)), persist, pd.DatetimeIndex([origine]))
    prev["B " + models.PERSISTENCE] = pd.DataFrame(test.persistence[0], futuro.index, VARS)
    prev["B " + models.RIDGE] = pd.DataFrame(
        models.RidgeForecaster(24).fit(tr_w).predict(test)[0], futuro.index, VARS
    )
    if use_lstm:
        lstm = models.LstmForecaster(24).fit(tr_w)
        prev["B " + models.LSTM] = pd.DataFrame(lstm.predict(test)[0], futuro.index, VARS)
    return prev, len(train.dropna(subset=c89.EXT + c89.TARGETS)), len(tr_w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("serra")
    ap.add_argument("storico")
    ap.add_argument("previous_runs")
    ap.add_argument("out")
    ap.add_argument("--dal", default="2026-12-08")
    ap.add_argument("--al", default="2026-12-17")
    ap.add_argument("--senza-lstm", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("KERAS_BACKEND", "jax")

    serra = load_serra(c89.CONFIG)
    with c89.CONFIG.open("rb") as fh:
        gestione = tomllib.load(fh)["gestione_aperture"]
    d10 = c89.leggi_serra(args.serra)
    d10["Window"] = c89.finestre_da_regola(d10["Tair"], gestione, serra)
    serra_h = c89.serra_oraria(d10)
    meteo_h = storico(args.storico)
    prev_raw = leggi_csv_openmeteo(args.previous_runs)

    righe, tutte, info = [], [], {}
    for origine in pd.date_range(args.dal, args.al, freq="D"):
        res = una_partenza(d10, serra_h, meteo_h, prev_raw, origine, gestione, serra,
                           not args.senza_lstm)  # fmt: skip
        if res is None:
            print("salto", origine)
            continue
        prev, n_ore, n_fin = res
        info[str(origine.date())] = {"ore_addestramento": n_ore, "finestre_B": n_fin}
        mis = serra_h.loc[origine : origine + pd.Timedelta("47h"), VARS]
        for nome, p in prev.items():
            df = p.join(mis, rsuffix="_misurato")
            df["modello"], df["partenza"] = nome, origine
            df["orizzonte_h"] = np.arange(1, len(df) + 1)
            tutte.append(df)
            for var in VARS:
                for oriz, sl in [("1-24 h", slice(0, 24)), ("25-48 h", slice(24, 48))]:
                    y, q = mis[var].iloc[sl], p[var].iloc[sl]
                    ok = y.notna()
                    if ok.sum() < 18:
                        continue
                    y, q = y[ok], q[ok]
                    righe.append({"partenza": origine.date(), "modello": nome, "variabile": var,
                                  "orizzonte": oriz, "MAE": float((q - y).abs().mean()),
                                  "RMSE": float(np.sqrt(((q - y) ** 2).mean())),
                                  "bias": float((q - y).mean()),
                                  "errore_max": float(q.max() - y.max()),
                                  "errore_min": float(q.min() - y.min())})  # fmt: skip
        print(origine.date(), "fatto")

    det = pd.DataFrame(righe)
    det.to_csv(out / "metriche_per_partenza.csv", index=False)
    pd.concat(tutte).to_csv(out / "previsioni_tutte.csv")
    agg = (
        det.groupby(["variabile", "orizzonte", "modello"])
        .agg(
            MAE=("MAE", "mean"),
            RMSE=("RMSE", "mean"),
            bias=("bias", "mean"),
            err_max_abs=("errore_max", lambda s: s.abs().mean()),
            err_min_abs=("errore_min", lambda s: s.abs().mean()),
            MAE_peggiore=("MAE", "max"),
            previsioni=("MAE", "size"),
        )  # fmt: skip
        .reset_index()
        .sort_values(["variabile", "orizzonte", "MAE"])
    )
    agg.to_csv(out / "metriche_riepilogo.csv", index=False)
    (out / "info.json").write_text(json.dumps(info, indent=1))

    # figura: MAE per partenza, Tair, orizzonte 1-24 e 25-48
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    for i, var in enumerate(VARS):
        for j, oriz in enumerate(["1-24 h", "25-48 h"]):
            ax = axes[i, j]
            d = det[(det.variabile == var) & (det.orizzonte == oriz)]
            for nome, g in d.groupby("modello"):
                ax.plot(pd.to_datetime(g.partenza), g.MAE, marker="o", lw=1, label=nome)
            ax.set_title(f"{var}, orizzonte {oriz}")
            ax.set_ylabel("MAE (°C)" if var == "Tair" else "MAE (%)")
            ax.grid(alpha=0.3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.autofmt_xdate()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.savefig(out / "fig_MAE_per_partenza.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    pd.set_option("display.width", 200)
    print(agg.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
