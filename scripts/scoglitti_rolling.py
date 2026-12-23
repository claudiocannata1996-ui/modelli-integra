"""Previsioni ripetute a 24/48 h sulla serra di Scoglitti, con gli stessi modelli di Catania.

Stesso schema di catania_rolling.py: per ogni partenza (una al giorno) i modelli sono
riaddestrati sui dati precedenti e prevedono le 48 ore successive con il meteo Open-Meteo
Previous Runs (emesso 24 h prima per le ore 1-24, 48 h prima per le ore 25-48).
Della serra non si conosce la regola delle aperture: il modello A e' usato solo senza finestre.

    python scripts/scoglitti_rolling.py SERRA.xlsx STORICO.csv PREVIOUS_RUNS.csv OUT/ \
        --dal 2026-12-01 --al 2026-12-10
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import catania_8_9dic as c89  # noqa: E402
import catania_rolling as rol  # noqa: E402

from integra import models  # noqa: E402
from integra.features import add_hour_of_day  # noqa: E402

VARS = rol.VARS


def leggi_serra(path) -> pd.DataFrame:
    """Foglio 'Dati organizzati' (letture ogni 2-4 minuti) -> medie a 10 minuti."""
    raw = pd.read_excel(path, sheet_name="Dati organizzati").drop_duplicates()
    d = pd.DataFrame(
        {
            "Tair": pd.to_numeric(raw.iloc[:, 1], errors="coerce").to_numpy(),
            "Rhair": pd.to_numeric(raw.iloc[:, 2], errors="coerce").to_numpy(),
            "VPD": pd.to_numeric(raw.iloc[:, 3], errors="coerce").to_numpy() / 10,  # hPa->kPa
            "Iint": pd.to_numeric(raw.iloc[:, 4], errors="coerce").to_numpy(),
        },
        index=pd.DatetimeIndex(pd.to_datetime(raw.iloc[:, 0]), name="time"),
    ).sort_index()
    return d.resample("10min").mean()


def trasmissivita(serra_h, meteo_h) -> float:
    """Rapporto fra radiazione interna misurata e radiazione esterna Open-Meteo (ore diurne)."""
    d = serra_h[["Iint"]].join(meteo_h["Iglob"]).dropna()
    d = d[d["Iglob"] > 50]
    return float(d["Iint"].sum() / d["Iglob"].sum())


def una_partenza(serra_h, meteo_h, prev_raw, origine, use_lstm, rad_misurata=None):
    """rad_misurata: radiazione esterna ricostruita dalla misura interna (Iint / tau). Se data,
    sostituisce la radiazione prevista nelle 48 ore: errore del meteo sulla radiazione nullo."""
    fine = origine + pd.Timedelta("48h")
    meteo = meteo_h.copy()
    fut = rol.previsto(prev_raw, origine)
    sel = (fut.index >= origine) & (fut.index < fine)
    cols = [c for c in fut.columns if c in meteo.columns]
    meteo.loc[fut.index[sel], cols] = fut.loc[sel, cols]
    if rad_misurata is not None:
        r = rad_misurata.reindex(fut.index[sel])
        if r.isna().sum() > c89.INTERP_MAX:
            return None
        meteo.loc[fut.index[sel], "Iglob"] = r.interpolate(limit_direction="both").to_numpy()

    sh = serra_h[serra_h.index < origine]
    data = sh.join(meteo, how="outer")
    data = data[(data.index >= sh.index.min() - pd.Timedelta("3h")) & (data.index < fine)]
    data[list(meteo.columns)] = data[list(meteo.columns)].interpolate(limit=c89.INTERP_MAX)
    data = c89.aggiungi_ritardi(add_hour_of_day(data))
    train = data[data.index < origine].copy()
    train[c89.TARGETS] = train[c89.TARGETS].interpolate(limit=c89.INTERP_MAX, limit_area="inside")
    futuro = data[(data.index >= origine) & (data.index < fine)].copy()
    if len(futuro) != 48 or futuro[c89.EXT].isna().any().any():
        return None

    prev = {}
    tr = train.dropna(subset=c89.EXT + c89.TARGETS)
    for name, make in models.SIMULATION_MODELS.items():
        p = {t: make().fit(tr[c89.EXT], tr[t]).predict(futuro[c89.EXT]) for t in VARS}
        prev["A " + name] = pd.DataFrame(p, index=futuro.index)[VARS]

    storia = train.loc[origine - pd.Timedelta("24h") : origine - pd.Timedelta("1h")]
    sf = pd.concat([storia, futuro])
    tr_w = models.make_windows(train, 24, 48, 1, pd.Timedelta("1h"))
    block = sf[models.FORECAST_TARGETS + models.FORECAST_EXOGENOUS].to_numpy().copy()
    if len(block) == 72 and not np.isnan(block[:24]).any():
        block[24:, :2] = 0.0
        persist = np.tile(block[:24, :2], (2, 1))[None]
        test = models.Windows(
            block[None], np.zeros((1, 48, 2)), persist, pd.DatetimeIndex([origine])
        )
        prev["B " + models.PERSISTENCE] = pd.DataFrame(test.persistence[0], futuro.index, VARS)
        prev["B " + models.RIDGE] = pd.DataFrame(
            models.RidgeForecaster(24).fit(tr_w).predict(test)[0], futuro.index, VARS
        )
        if use_lstm:
            lstm = models.LstmForecaster(24).fit(tr_w)
            prev["B " + models.LSTM] = pd.DataFrame(lstm.predict(test)[0], futuro.index, VARS)
    return prev, len(tr), len(tr_w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("serra")
    ap.add_argument("storico")
    ap.add_argument("previous_runs")
    ap.add_argument("out")
    ap.add_argument("--dal", default="2026-12-01")
    ap.add_argument("--al", default="2026-12-10")
    ap.add_argument("--senza-lstm", action="store_true")
    ap.add_argument(
        "--radiazione-misurata",
        action="store_true",
        help="usa la radiazione misurata in serra (diviso la trasmissivita') al posto di quella "
        "prevista, per separare l'errore del meteo da quello del modello",
    )
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("KERAS_BACKEND", "jax")

    serra_h = c89.serra_oraria(leggi_serra(args.serra))
    meteo_h = rol.storico(args.storico)
    prev_raw = rol.leggi_csv_openmeteo(args.previous_runs)
    tau = trasmissivita(serra_h, meteo_h)
    print(f"trasmissivita' effettiva: {tau:.3f}")
    rad = serra_h["Iint"] / tau if args.radiazione_misurata else None

    righe, tutte, info = [], [], {}
    for origine in pd.date_range(args.dal, args.al, freq="D"):
        res = una_partenza(serra_h, meteo_h, prev_raw, origine, not args.senza_lstm, rad)
        if res is None:
            print("salto", origine.date())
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
        print(origine.date(), "fatto", flush=True)

    det = pd.DataFrame(righe)
    det.to_csv(out / "metriche_per_partenza.csv", index=False)
    pd.concat(tutte).to_csv(out / "previsioni_tutte.csv")
    agg = (
        det.groupby(["variabile", "orizzonte", "modello"])
        .agg(
            MAE=("MAE", "mean"),
            RMSE=("RMSE", "mean"),
            bias=("bias", "mean"),
            errore_picco_medio=("errore_max", "mean"),
            errore_picco_abs=("errore_max", lambda s: s.abs().mean()),
            errore_minimo_abs=("errore_min", lambda s: s.abs().mean()),
            previsioni=("MAE", "size"),
        )  # fmt: skip
        .reset_index()
        .sort_values(["variabile", "orizzonte", "MAE"])
    )
    agg.to_csv(out / "metriche_riepilogo.csv", index=False)
    info["trasmissivita_effettiva"] = tau
    (out / "info.json").write_text(json.dumps(info, indent=1))

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    for i, var in enumerate(VARS):
        for j, oriz in enumerate(["1-24 h", "25-48 h"]):
            ax = axes[i, j]
            d = det[(det.variabile == var) & (det.orizzonte == oriz)]
            for nome, g in d.groupby("modello"):
                ax.plot(pd.to_datetime(g.partenza), g.MAE, marker="o", label=nome)
            ax.set_title(f"{'Tair (°C)' if var == 'Tair' else 'UR (%)'}, {oriz}")
            ax.set_ylabel("MAE")
            ax.grid(alpha=0.3)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.autofmt_xdate()
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False)
    fig.savefig(out / "fig_MAE_per_partenza.png", dpi=150, bbox_inches="tight")
    print(agg.round(2).to_string())


if __name__ == "__main__":
    main()
