"""Serra di Catania (Passo Martino): previsione di Tair e UR per l'8 e il 9/12/2026 con i modelli
della LA 2.5, usando solo il meteo Open-Meteo (Historical Forecast) di quei due giorni.

Modelli, tutti dal pacchetto `integra` senza modifiche:
- A, simulazione (ridge, gradient boosting, MLP), con ingressi "esterne+radiazione" e
  "esterne+radiazione+attuatori"; l'attuatore e' l'apertura delle finestre, ricostruita dalla
  regola di gestione (28 gradi C interni, a scatti di 10 minuti) e, per l'8-9/12, accoppiata alla
  temperatura prevista;
- B, previsione a 48 h (persistenza, ridge, LSTM) da 24 h di storia (il 7/12) e dal meteo futuro.

Addestramento: tutti i dati della serra fino al 7/12/2026 23:50. I dati dall'8/12 in poi servono
solo a calcolare gli errori, dopo la previsione.

Uso:
    python scripts/catania_8_9dic.py SERRA.xlsx METEO.xlsx CARTELLA_USCITA [--senza-lstm]
        [--previsione PREVIOUS_RUNS.csv]

Con --previsione, il meteo dell'8-9/12 e' quello previsto 24 ore prima (8/12) e 48 ore prima
(9/12) dalla Previous Runs API di Open-Meteo: e' una vera previsione a 24 e 48 ore. Senza, si usa
l'Historical Forecast, che unisce le corse piu' recenti ed e' quindi ottimistico a 48 ore.
"""

from __future__ import annotations

import argparse
import json
import os
import tomllib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from integra import models  # noqa: E402
from integra.config import load_serra  # noqa: E402
from integra.evaluation import metrics  # noqa: E402
from integra.features import add_hour_of_day, lag_name  # noqa: E402
from integra.physics import absolute_humidity  # noqa: E402

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "serre" / "catania.toml"
FINE_ADDESTRAMENTO = pd.Timestamp("2026-12-08 00:00")
GIORNI_TEST = (pd.Timestamp("2026-12-08 00:00"), pd.Timestamp("2026-12-10 00:00"))
RITARDI_ORE = [1, 2, 3]  # come configs/cartagena_orario.toml
INTERP_MAX = 3
TARGETS = ["Tair", "Rhair", "VPD"]
EXT = (
    ["Tout", "AbsHumOut", "Windsp", "Iglob"]
    + [lag_name("Iglob", h) for h in RITARDI_ORE]
    + [lag_name("Tout", h) for h in RITARDI_ORE]
    + ["hs", "hc"]
)
SETS = {"esterne+radiazione": EXT, "esterne+radiazione+attuatori": EXT + ["Window"]}


# ------------------------------------------------------------------------------------------
# Dati
# ------------------------------------------------------------------------------------------


def leggi_serra(path) -> pd.DataFrame:
    """Medie a 10 minuti dal file Excel. Le date dall'8/12 sono numeri seriali di Excel."""
    raw = pd.read_excel(path, header=3)
    t = raw.iloc[:, 0]
    serial = pd.to_numeric(t, errors="coerce")
    when = pd.to_datetime(t.where(serial.isna()), errors="coerce")
    when = when.fillna(pd.Timestamp("1899-12-30") + pd.to_timedelta(serial, unit="D"))
    d = pd.DataFrame(
        {
            "Tair": pd.to_numeric(raw.iloc[:, 1], errors="coerce").to_numpy(),
            "Rhair": pd.to_numeric(raw.iloc[:, 2], errors="coerce").to_numpy(),
            "VPD": pd.to_numeric(raw.iloc[:, 4], errors="coerce").to_numpy() / 10,  # hPa -> kPa
        },
        index=pd.DatetimeIndex(when.dt.round("10min"), name="time"),
    )
    return d[~d.index.duplicated()].sort_index().asfreq("10min")


def finestre_da_regola(tair_10min: pd.Series, gestione: dict, serra) -> pd.Series:
    """Apertura delle finestre (% dell'area di ventilazione totale) ricostruita dalla regola:
    uno scatto in apertura per ogni 10 minuti con Tair > soglia, uno in chiusura con Tair < soglia.
    Dopo un buco nei dati le finestre ripartono chiuse."""
    soglia = gestione["soglia_C"]
    n_lat, n_colmo = gestione["scatti_laterali"], gestione["scatti_colmo"]
    a_lat, a_colmo = serra.area_finestre_laterali_m2, serra.area_finestre_colmo_m2
    lat = colmo = 0
    out = np.full(len(tair_10min), np.nan)
    for i, t in enumerate(tair_10min.to_numpy()):
        if np.isnan(t):
            lat = colmo = 0
            continue
        if t > soglia:
            lat, colmo = min(lat + 1, n_lat), min(colmo + 1, n_colmo)
        elif t < soglia:
            lat, colmo = max(lat - 1, 0), max(colmo - 1, 0)
        out[i] = 100 * (a_lat * lat / n_lat + a_colmo * colmo / n_colmo) / (a_lat + a_colmo)
    return pd.Series(out, index=tair_10min.index, name="Window")


def serra_oraria(d10: pd.DataFrame) -> pd.DataFrame:
    """Medie orarie (etichetta = inizio dell'ora) con almeno 4 intervalli da 10 minuti su 6."""
    h = d10.resample("1h").mean()
    h.loc[d10["Tair"].resample("1h").count() < 4, :] = np.nan
    return h


def leggi_meteo(path) -> pd.DataFrame:
    """Meteo orario Open-Meteo Historical Forecast (Excel), sugli intervalli orari della serra."""
    m = pd.read_excel(path)
    m.index = pd.DatetimeIndex(pd.to_datetime(m.iloc[:, 0]), name="time")
    m = m.iloc[:, 1:]
    m.columns = ["Tout", "Rhout", "ET0", "VPDout", "Iglob", "Rain", "Windsp"]
    return allinea_meteo(m)


def leggi_previsione(path) -> pd.DataFrame:
    """Previsioni Open-Meteo Previous Runs (CSV): per l'8/12 la previsione emessa 24 ore prima
    (previous_day1), dal 9/12 quella emessa 48 ore prima (previous_day2)."""
    raw = pd.read_csv(path, skiprows=3)
    raw.index = pd.DatetimeIndex(pd.to_datetime(raw.iloc[:, 0]), name="time")
    names = {
        "temperature_2m": "Tout",
        "relative_humidity_2m": "Rhout",
        "shortwave_radiation": "Iglob",
        "precipitation": "Rain",
        "wind_speed_10m": "Windsp",
    }
    out = pd.DataFrame(index=raw.index)
    day2 = raw.index >= GIORNI_TEST[0] + pd.Timedelta("1D")
    for key, name in names.items():
        c1 = [c for c in raw.columns if c.startswith(f"{key}_previous_day1")][0]
        c2 = [c for c in raw.columns if c.startswith(f"{key}_previous_day2")][0]
        out[name] = np.where(day2, raw[c2], raw[c1])
    return allinea_meteo(out)


def allinea_meteo(m: pd.DataFrame) -> pd.DataFrame:
    """Riporta il meteo orario sugli intervalli orari della serra (hh:00-hh:59).

    Temperatura, umidita' e vento sono istantanei a hh:00: per l'intervallo si usa la media tra
    hh:00 e hh+1:00. Radiazione e pioggia sono riferite all'ora precedente: il valore etichettato
    hh+1:00 descrive l'intervallo hh:00-hh:59."""
    m = m.copy()
    m["Windsp"] = m["Windsp"] / 3.6  # km/h -> m/s
    inst = [c for c in ["Tout", "Rhout", "VPDout", "Windsp"] if c in m]
    out = (m[inst] + m[inst].shift(-1)) / 2
    for c in ["Iglob", "Rain", "ET0"]:
        if c in m:
            out[c] = m[c].shift(-1)
    out["AbsHumOut"] = absolute_humidity(out["Tout"], out["Rhout"])
    return out


def aggiungi_ritardi(d: pd.DataFrame) -> pd.DataFrame:
    """Come features.add_lags (passo orario, un solo compartimento)."""
    out = d.copy()
    for var in ["Iglob", "Tout"]:
        for h in RITARDI_ORE:
            out[lag_name(var, h)] = out[var].shift(h)
    return out


# ------------------------------------------------------------------------------------------
# Modello A, simulazione dell'8-9/12
# ------------------------------------------------------------------------------------------


def simula_A(train, futuro, gestione, serra, iterazioni=10):
    """Addestra i modelli A sui dati fino al 7/12 e simula l'8-9/12 con il solo meteo.

    Con l'attuatore Window, l'apertura dipende dalla temperatura interna: si parte dalla
    previsione senza finestre, si applica la regola a 10 minuti sulla Tair prevista (interpolata)
    e si ripete finche' apertura e temperatura si stabilizzano. La regola parte dallo stato delle
    finestre misurato alla fine del 7/12."""
    out = {}
    for set_name, feats in SETS.items():
        tr = train.dropna(subset=feats + TARGETS)
        for target in TARGETS:
            for model_name, make in models.SIMULATION_MODELS.items():
                out[(set_name, target, model_name)] = make().fit(tr[feats], tr[target])

    pred = {}
    for model_name in models.SIMULATION_MODELS:
        # senza attuatori: previsione diretta
        x = futuro[SETS["esterne+radiazione"]]
        pred[("esterne+radiazione", model_name)] = {
            t: out[("esterne+radiazione", t, model_name)].predict(x) for t in TARGETS
        }
        # con attuatori: accoppiamento finestre-temperatura
        feats = SETS["esterne+radiazione+attuatori"]
        tair = pred[("esterne+radiazione", model_name)]["Tair"]
        xw = futuro.copy()
        for _ in range(iterazioni):
            t10 = (
                pd.Series(tair, index=futuro.index + pd.Timedelta("30min"))
                .reindex(
                    pd.date_range(
                        futuro.index[0], futuro.index[-1] + pd.Timedelta("50min"), freq="10min"
                    )
                )  # fmt: skip
                .interpolate(limit_direction="both")
            )
            xw["Window"] = finestre_da_regola(t10, gestione, serra).resample("1h").mean().to_numpy()
            new = out[("esterne+radiazione+attuatori", "Tair", model_name)].predict(xw[feats])
            if np.max(np.abs(new - tair)) < 0.01:
                tair = new
                break
            tair = new
        pred[("esterne+radiazione+attuatori", model_name)] = {
            t: out[("esterne+radiazione+attuatori", t, model_name)].predict(xw[feats])
            for t in TARGETS
        }
        pred[("esterne+radiazione+attuatori", model_name)]["Window"] = xw["Window"].to_numpy()
    return pred


# ------------------------------------------------------------------------------------------
# Modello B, previsione a 48 h dal 7/12
# ------------------------------------------------------------------------------------------


def finestre_B(train: pd.DataFrame, futuro_storia: pd.DataFrame):
    """Finestre di addestramento (storia 24 h + orizzonte 48 h, origine ogni ora) e la finestra
    dell'8-9/12, con Tair e UR futuri non noti (azzerati: i modelli non li usano)."""
    tr = models.make_windows(train, 24, 48, 1, pd.Timedelta("1h"))
    block = futuro_storia[models.FORECAST_TARGETS + models.FORECAST_EXOGENOUS].to_numpy().copy()
    block[24:, :2] = 0.0
    hist = block[:24, :2]
    test = models.Windows(
        block[None], np.zeros((1, 48, 2)), np.tile(hist, (2, 1))[None],
        pd.DatetimeIndex([GIORNI_TEST[0]]),
    )  # fmt: skip
    return tr, test


# ------------------------------------------------------------------------------------------
# Valutazione
# ------------------------------------------------------------------------------------------


def valuta(previsioni: dict[str, pd.DataFrame], misurato: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for nome, p in previsioni.items():
        for var in [c for c in ["Tair", "Rhair", "VPD"] if c in p]:
            ok = misurato[var].notna() & p[var].notna()
            y, q = misurato.loc[ok, var], p.loc[ok, var]
            for periodo, sel in [("8-9/12", slice(None)), ("8/12", "2026-12-08"),
                                 ("9/12", "2026-12-09")]:  # fmt: skip
                yy, qq = y.loc[sel], q.loc[sel]
                row = {"modello": nome, "variabile": var, "periodo": periodo,
                       **metrics(yy, qq), "bias": float((qq - yy).mean())}  # fmt: skip
                if periodo != "8-9/12":
                    row["errore_max"] = float(qq.max() - yy.max())
                    row["errore_min"] = float(qq.min() - yy.min())
                    row["ritardo_picco_h"] = int((qq.idxmax() - yy.idxmax()) / pd.Timedelta("1h"))
                rows.append(row)
    return pd.DataFrame(rows)


def figura(previsioni, misurato, storia, out: Path):
    """Previsto e misurato, modello A a sinistra e B a destra; legende sotto i grafici."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    gruppi = {
        "Modello A": [k for k in previsioni if k.startswith("A ")],
        "Modello B": [k for k in previsioni if k.startswith("B ")],
    }
    for j, (gname, keys) in enumerate(gruppi.items()):
        for i, (var, unit) in enumerate([("Tair", "°C"), ("Rhair", "%")]):
            ax = axes[i, j]
            ax.plot(storia.index, storia[var], color="0.5", lw=1, label="misurato 7/12 (storia)")
            ax.plot(misurato.index, misurato[var], "k", lw=2, label="misurato 8-9/12")
            for k in keys:
                ax.plot(previsioni[k].index, previsioni[k][var], lw=1.2, label=k[2:])
            ax.axvline(GIORNI_TEST[0], color="0.3", ls=":", lw=1)
            ax.set_ylabel(f"{var} ({unit})")
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(gname)
        handles, labels = axes[0, j].get_legend_handles_labels()
        axes[1, j].legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.22),
                          ncol=2, fontsize=8, frameon=False)  # fmt: skip
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("serra")
    ap.add_argument("meteo")
    ap.add_argument("out")
    ap.add_argument("--senza-lstm", action="store_true")
    ap.add_argument(
        "--previsione",
        help="CSV Open-Meteo Previous Runs: meteo dell'8-9/12 emesso 24 e 48 ore prima",
    )
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    serra = load_serra(CONFIG)
    with CONFIG.open("rb") as fh:
        gestione = tomllib.load(fh)["gestione_aperture"]

    d10_all = leggi_serra(args.serra)
    d10 = d10_all[d10_all.index < FINE_ADDESTRAMENTO]  # niente dati dal giorno della previsione
    d10["Window"] = finestre_da_regola(d10["Tair"], gestione, serra)
    serra_h = serra_oraria(d10)
    meteo = leggi_meteo(args.meteo)
    if args.previsione:
        prev = leggi_previsione(args.previsione)
        sel = (prev.index >= GIORNI_TEST[0]) & (prev.index < GIORNI_TEST[1])
        cols = [c for c in prev.columns if c in meteo.columns]
        meteo.loc[prev.index[sel], cols] = prev.loc[sel, cols]
        meteo.loc[prev.index[sel], ["ET0", "VPDout"]] = np.nan

    data = serra_h.join(meteo, how="outer")
    data = data[(data.index >= serra_h.index.min() - pd.Timedelta("3h"))
                & (data.index < GIORNI_TEST[1])]  # fmt: skip
    meteo_cols = list(meteo.columns)
    data[meteo_cols] = data[meteo_cols].interpolate(limit=INTERP_MAX)
    data = aggiungi_ritardi(add_hour_of_day(data))
    train = data[data.index < FINE_ADDESTRAMENTO].copy()
    serra_cols = ["Tair", "Rhair", "VPD", "Window"]
    train[serra_cols] = train[serra_cols].interpolate(limit=INTERP_MAX, limit_area="inside")
    futuro = data[(data.index >= GIORNI_TEST[0]) & (data.index < GIORNI_TEST[1])].copy()
    assert futuro[EXT].notna().all().all(), "meteo dell'8-9/12 incompleto"

    # allineamento: ritardo tra radiazione esterna e scarto interno-esterno
    dT = train["Tair"] - train["Tout"]
    corr = {lag: dT.corr(train["Iglob"].shift(lag)) for lag in range(-2, 5)}

    previsioni = {}
    pa = simula_A(train, futuro, gestione, serra)
    for (set_name, model_name), p in pa.items():
        tag = "A " + model_name + (" + finestre" if "attuatori" in set_name else "")
        previsioni[tag] = pd.DataFrame(p, index=futuro.index)

    storia_futuro = pd.concat([train.loc["2026-12-07"], futuro])
    tr_w, test_w = finestre_B(train, storia_futuro)
    previsioni["B " + models.PERSISTENCE] = pd.DataFrame(
        test_w.persistence[0], index=futuro.index, columns=models.FORECAST_TARGETS
    )
    ridge = models.RidgeForecaster(24).fit(tr_w)
    previsioni["B " + models.RIDGE] = pd.DataFrame(
        ridge.predict(test_w)[0], index=futuro.index, columns=models.FORECAST_TARGETS
    )
    lstm_epochs = None
    if not args.senza_lstm:
        os.environ.setdefault("KERAS_BACKEND", "jax")
        lstm = models.LstmForecaster(24).fit(tr_w)
        lstm_epochs = lstm.epochs_run
        previsioni["B " + models.LSTM] = pd.DataFrame(
            lstm.predict(test_w)[0], index=futuro.index, columns=models.FORECAST_TARGETS
        )

    # solo ora si leggono i dati misurati dell'8-9/12
    test10 = d10_all[(d10_all.index >= GIORNI_TEST[0]) & (d10_all.index < GIORNI_TEST[1])].copy()
    misurato = serra_oraria(test10)
    test10["Window"] = finestre_da_regola(test10["Tair"], gestione, serra)
    misurato["Window"] = test10["Window"].resample("1h").mean()

    met = valuta(previsioni, misurato)
    met.to_csv(out / "metriche_8_9dic.csv", index=False)
    allp = pd.concat({k: v for k, v in previsioni.items()}, names=["modello", "time"])
    allp.to_csv(out / "previsioni_8_9dic.csv")
    misurato.join(futuro[["Tout", "Rhout", "Iglob", "Windsp"]]).to_csv(out / "misurato_8_9dic.csv")
    figura(previsioni, misurato, train.loc["2026-12-07"], out / "fig_previsione_8_9dic.png")

    info = {
        "ore_addestramento_complete": int(train.dropna(subset=EXT + TARGETS).shape[0]),
        "periodo_serra": [str(d10["Tair"].first_valid_index()), str(d10.index[-1])],
        "finestre_B_addestramento": len(tr_w),
        "lstm_epoche": lstm_epochs,
        "correlazione_dT_radiazione_per_ritardo_h": {k: round(v, 3) for k, v in corr.items()},
        "ore_con_finestre_aperte_addestramento": int((train["Window"] > 0).sum()),
        "ore_con_finestre_aperte_8_9dic_misurate": int((misurato["Window"] > 0).sum()),
    }
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))
    pd.set_option("display.width", 200)
    tot = met[met.periodo == "8-9/12"].round(2).sort_values(["variabile", "MAE"])
    print(tot.to_string(index=False))


if __name__ == "__main__":
    main()
