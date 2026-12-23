"""Previsione di due giorni per la serra di Scoglitti, con tutti i modelli.

Lo storico e' il file Excel della serra piu' eventuali CSV orari di misure successive
(colonne: Data e ora, Tair (°C), UR (%)), aggiunti man mano che arrivano. Se per i giorni
previsti ci sono gia' le misure, il grafico e l'Excel riportano anche il confronto.

Con --export si aggiungono gli export completi del sensore (testo separato da tabulazioni, con la
radiazione). La radiazione interna prevista e' la radiazione esterna prevista per la
trasmissivita' di quell'ora del giorno, calcolata sulle misure degli ultimi 30 giorni: nelle prove
di scoglitti_radiazione.py nessun modello la batte in modo chiaro.

    python scripts/scoglitti_previsione.py SERRA.xlsx STORICO.csv PREVIOUS_RUNS.csv OUT/ \
        --origine 2026-12-14 --misure misurato_12-13.12.csv [--confronto misurato_14-15.12.csv] \
        [--export Dati_registrati_11.12-21.12.csv]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as md  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import catania_8_9dic as c89  # noqa: E402
import catania_rolling as rol  # noqa: E402
import scoglitti_rolling as sr  # noqa: E402

from integra import models  # noqa: E402

NOMI = {
    "B Regressione lineare (ridge)": "B ridge",
    "A Gradient boosting": "A gradient boosting",
    "A Rete neurale MLP": "A MLP",
    "A Regressione lineare (ridge)": "A ridge",
    "B Persistenza (ultime 24 h ripetute)": "B persistenza",
    "B LSTM": "B LSTM",
}
MODELLO_EXCEL = (
    Path(__file__).resolve().parents[1] / "templates" / "Previsione_Scoglitti_modello.xlsx"
)
GIORNI_RIDGE_A = 30
GIORNI_TRASMISSIVITA = 30
MESI = ["gen", "feb", "mar", "apr", "mag", "giu", "lug", "ago", "set", "ott", "nov", "dic"]
COLORI = dict(zip(NOMI.values(), ["C0", "C1", "C2", "C3", "C4", "C5"], strict=True))


def leggi_misure(path) -> pd.DataFrame:
    m = pd.read_csv(path, parse_dates=[0], dayfirst=True)
    t, rh = m.iloc[:, 1].astype(float), m.iloc[:, 2].astype(float)
    es = 0.6108 * np.exp(17.27 * t / (t + 237.3))
    return pd.DataFrame(
        {"Tair": t.to_numpy(), "Rhair": rh.to_numpy(), "VPD": (es * (1 - rh / 100)).to_numpy()},
        index=pd.DatetimeIndex(m.iloc[:, 0], name="time"),
    )


def excel_standard(x: pd.DataFrame, note: list[str], o: pd.Timestamp, path: Path) -> None:
    """Scrive la previsione nel formato Excel concordato (fogli Note, Previsione oraria,
    Grafico Tair, Grafico UR, Grafico Radiazione, Errori modelli), partendo dal file modello:
    i grafici e le formule degli errori restano quelli del modello e si aggiornano all'apertura."""
    import openpyxl

    vecchi = ("12-13/12", "12/12", "13/12")
    g1, g2 = o.strftime("%d/%m"), (o + pd.Timedelta("1D")).strftime("%d/%m")
    nuovi = (f"{o:%d}-{o + pd.Timedelta('1D'):%d}/{o:%m}", g1, g2)

    def sostituisci(testo: str) -> str:
        segnaposto = [f"@@{i}@@" for i in range(len(vecchi))]
        for v, sp in zip(vecchi, segnaposto, strict=True):
            testo = testo.replace(v, sp)
        for sp, n in zip(segnaposto, nuovi, strict=True):
            testo = testo.replace(sp, n)
        return testo

    wb = openpyxl.load_workbook(MODELLO_EXCEL)
    ws = wb["Note"]
    for r in range(2, ws.max_row + 1):
        ws.cell(r, 1).value = None
    for i, riga in enumerate(note, start=2):
        ws.cell(i, 1).value = riga

    ws = wb["Previsione oraria"]
    intestazioni = [ws.cell(1, c).value for c in range(2, ws.max_column + 1)]
    for r, (t, riga) in enumerate(x.iterrows(), start=2):
        ws.cell(r, 1).value = t.to_pydatetime()
        for c, nome in enumerate(intestazioni, start=2):
            v = riga.get(nome, np.nan)
            ws.cell(r, c).value = None if pd.isna(v) else float(v)

    ws = wb["Errori modelli"]
    for row in ws.iter_rows():
        for cell in row:
            if isinstance(cell.value, str) and not cell.value.startswith("="):
                cell.value = sostituisci(cell.value)
    for name in ("Grafico Tair", "Grafico UR", "Grafico Radiazione"):
        for ch in wb[name]._charts:
            for par in ch.title.tx.rich.p:
                for run in par.r or []:
                    run.t = sostituisci(run.t)
    wb.calculation.fullCalcOnLoad = True
    wb.save(path)


def trasmissivita_per_ora(serra_h: pd.DataFrame, meteo_h: pd.DataFrame, o: pd.Timestamp):
    """Radiazione interna / esterna per ogni ora del giorno, sulle misure dei giorni prima di `o`.
    None se nel periodo non c'e' radiazione misurata."""
    import scoglitti_radiazione as rad

    d = serra_h[["Iint"]].join(meteo_h["Iglob"]).dropna()
    d = d[(d.index >= o - pd.Timedelta(days=GIORNI_TRASMISSIVITA)) & (d.index < o)]
    return rad.trasmissivita(d)[1] if d["Iglob"].sum() > 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("serra")
    ap.add_argument("storico")
    ap.add_argument("previous_runs")
    ap.add_argument("out")
    ap.add_argument("--origine", required=True)
    ap.add_argument("--misure", nargs="*", default=[])
    ap.add_argument("--confronto")
    ap.add_argument("--export", nargs="*", default=[], help="export completi del sensore")
    args = ap.parse_args()
    os.environ.setdefault("KERAS_BACKEND", "jax")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    o = pd.Timestamp(args.origine)
    g1, g2 = o.strftime("%d/%m"), (o + pd.Timedelta("1D")).strftime("%d/%m")

    import scoglitti_radiazione as rad

    d10 = sr.leggi_serra(args.serra)
    for f in args.export:
        e = rad.leggi_misure(f)
        d10 = pd.concat([d10[d10.index < e.index[0]], e])
    serra_h = rad.orarie(d10)
    for f in args.misure:
        serra_h = serra_h.combine_first(leggi_misure(f))
    serra_h = serra_h.asfreq("1h")
    meteo_h = rol.storico(args.storico)
    raw = rol.leggi_csv_openmeteo(args.previous_runs)
    res = sr.una_partenza(serra_h, meteo_h, raw, o, True)
    if res is None:
        sys.exit("dati insufficienti per questa partenza")
    prev, n, _ = res
    # ridge A addestrata sugli ultimi 30 giorni (prove di miglioramento, dicembre 2026)
    import scoglitti_prove as pr

    train, futuro = pr.prepara(serra_h, meteo_h, raw, o, False)
    tr30 = train[train.index >= o - pd.Timedelta(days=GIORNI_RIDGE_A)].dropna(
        subset=c89.EXT + c89.TARGETS
    )
    ridge = models.SIMULATION_MODELS["Regressione lineare (ridge)"]
    prev["A Regressione lineare (ridge)"] = pd.DataFrame(
        {
            t: ridge().fit(tr30[c89.EXT], tr30[t]).predict(futuro[c89.EXT])
            for t in ("Tair", "Rhair")
        },
        index=futuro.index,
    )
    fut = rol.previsto(raw, o).loc[o : o + pd.Timedelta("47h")]

    x = pd.DataFrame(index=fut.index)
    mis = serra_h.reindex(fut.index)
    if args.confronto:
        mis = leggi_misure(args.confronto).reindex(fut.index).combine_first(mis)
    if mis["Tair"].isna().all():
        mis = None
    for v, u, lab in [("Tair", "°C", "Tair"), ("Rhair", "%", "UR")]:
        x[f"{lab} misurata ({u})"] = np.nan if mis is None else mis[v]
        for k, nome in NOMI.items():
            if k in prev:
                x[f"{lab} {nome} ({u})"] = prev[k][v].round(1)
    x["T esterna prevista (°C)"] = fut["Tout"].round(1)
    x["UR esterna prevista (%)"] = fut["Rhout"].round(0)
    x["Radiazione esterna prevista (W/m²)"] = fut["Iglob"].round(0)
    tau = trasmissivita_per_ora(serra_h, meteo_h, o)
    x["Radiazione interna misurata (W/m²)"] = np.nan if mis is None else mis["Iint"].round(0)
    x["Radiazione interna prevista (W/m²)"] = (
        np.nan if tau is None else (fut["Iglob"] * tau.reindex(fut.index.hour).to_numpy()).round(0)
    )
    x.index.name = "Data e ora"

    ultima = serra_h.loc[serra_h.index < o, "Tair"].last_valid_index()
    note = pd.DataFrame({"Note": [
        f"Previsione di Tair, UR e radiazione interna nella serra di Scoglitti per il {g1} e {g2}, "
        "tutti i modelli.",
        f"Storico: dati della serra dal 25/09 al {ultima:%d/%m %H:%M} ({n} ore complete per A).",
        "Modello A: solo meteo previsto (ridge A addestrata sugli ultimi 30 giorni). "
        "Modello B: ultime 24 ore misurate + meteo previsto.",
        f"Meteo: Open-Meteo Previous Runs, emesso 24 h prima per il {g1}, 48 h prima per il {g2}.",
        "Radiazione interna: radiazione esterna prevista × trasmissività di quell'ora del giorno, "
        f"calcolata sulle misure degli ultimi {GIORNI_TRASMISSIVITA} giorni.",
        "Ora = inizio dell'intervallo orario.",
    ]})  # fmt: skip
    righe = []
    if mis is not None:
        for nome in NOMI.values():
            for lab, u in [("Tair", "°C"), ("UR", "%")]:
                col = f"{lab} {nome} ({u})"
                if col not in x:
                    continue
                periodi = [(f"{g1} (1-24 h)", slice(0, 24)), (f"{g2} (25-48 h)", slice(24, 48))]
                for per, sl in periodi:
                    p, m = x[col].iloc[sl], x[f"{lab} misurata ({u})"].iloc[sl]
                    e = p - m
                    righe.append({"modello": nome, "variabile": f"{lab} ({u})", "periodo": per,
                                  "MAE": e.abs().mean(), "bias": e.mean(),
                                  "errore_max_ass": e.abs().max(),
                                  "errore_sulla_massima": p.max() - m.max(),
                                  "errore_sulla_minima": p.min() - m.min()})  # fmt: skip
    errori = pd.DataFrame(righe).round(2)

    nome_file = f"Previsione_Scoglitti_{o:%d}-{o + pd.Timedelta('1D'):%d}{MESI[o.month - 1]}"
    excel_standard(x, list(note["Note"]), o, out / f"{nome_file}.xlsx")

    storia = serra_h.loc[o - pd.Timedelta("48h") : o - pd.Timedelta("1h")]
    fig, ax = plt.subplots(3, 1, figsize=(15, 13.5), sharex=True)
    for i, (v, lab, u, titolo) in enumerate(
        [
            ("Tair", "Tair", "°C", "Temperatura interna"),
            ("Rhair", "UR", "%", "Umidità relativa"),
            ("Iint", "Radiazione", "W/m²", "Radiazione"),
        ]
    ):
        misurato = storia[v] if mis is None else pd.concat([storia[v], mis[v]])
        ax[i].plot(misurato.index, misurato.to_numpy(), color="k", lw=2.6, label="misurato")
        for nome in NOMI.values():
            col = f"{lab} {nome} ({u})"
            if col in x:
                ax[i].plot(x.index, x[col], color=COLORI[nome], lw=1.3, marker="o", ms=2.5,
                           label=nome)  # fmt: skip
        if v == "Iint":
            for tipo, stile in [("interna", dict(color="C1", lw=1.8, marker="o", ms=2.5)),
                                ("esterna", dict(color="0.5", ls=":", lw=1.2))]:  # fmt: skip
                ax[i].plot(x.index, x[f"Radiazione {tipo} prevista (W/m²)"],
                           label=f"{tipo} prevista", **stile)  # fmt: skip
            ax[i].legend(loc="upper left", frameon=False, fontsize=10)
        if v == "Tair":
            ax[i].plot(x.index, x["T esterna prevista (°C)"], color="0.5", ls=":", lw=1.2,
                       label="T esterna prevista")  # fmt: skip
        ax[i].axvline(o, color="0.3", lw=1)
        ax[i].axvline(o + pd.Timedelta("1D"), color="0.6", lw=0.8, ls="--")
        ax[i].set_ylabel(f"{titolo} ({u})")
        ax[i].xaxis.set_major_locator(md.HourLocator(byhour=range(0, 24, 6)))
        ax[i].xaxis.set_minor_locator(md.HourLocator())
        ax[i].xaxis.set_major_formatter(md.DateFormatter("%H:%M\n%d/%m"))
        ax[i].grid(which="major", alpha=0.4)
        ax[i].grid(which="minor", alpha=0.1)
    ax[0].set_title(f"Serra di Scoglitti: previsione del {g1} e {g2} (prima della linea: storico)")
    for a in ax[1:]:
        a.tick_params(axis="x", labelbottom=True)
    h, lab = ax[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=10)
    fig.savefig(out / f"fig_{nome_file}.png", dpi=160, bbox_inches="tight")
    print(f"ore addestramento A: {n}, ultimo dato serra: {ultima}")
    d = x.groupby(x.index.date)
    print(d[[c for c in x.columns if c.startswith("Tair")]].agg(["min", "max"]).T.round(1))
    print(d[[c for c in x.columns if c.startswith("UR")]].mean().T.round(0))
    print(
        d[
            [
                "T esterna prevista (°C)",
                "Radiazione esterna prevista (W/m²)",
                "Radiazione interna prevista (W/m²)",
            ]
        ]
        .agg(["min", "max"])
        .T
    )
    if len(errori):
        print(errori.to_string())


if __name__ == "__main__":
    main()
