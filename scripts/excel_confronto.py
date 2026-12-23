"""Excel di confronto previsto/misurato dai risultati di catania_8_9dic.py.

Uso: python scripts/excel_confronto.py CARTELLA_RISULTATI FILE.xlsx "nota sul meteo usato"
"""

import sys

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ORDINE = [
    "A Regressione lineare (ridge)",
    "A Regressione lineare (ridge) + finestre",
    "A Gradient boosting",
    "A Gradient boosting + finestre",
    "A Rete neurale MLP",
    "A Rete neurale MLP + finestre",
    "B Persistenza (ultime 24 h ripetute)",
    "B Regressione lineare (ridge)",
    "B LSTM",
]
UNITA = {"Tair": "°C", "Rhair": "%", "VPD": "kPa"}
NOMI = {"Tair": "Temperatura", "Rhair": "Umidità relativa", "VPD": "VPD"}
HDR, FILL = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="305496")
GRIGIO = PatternFill("solid", fgColor="D9D9D9")


def breve(nome: str) -> str:
    return (
        nome.replace("Regressione lineare (ridge)", "Ridge")
        .replace("Persistenza (ultime 24 h ripetute)", "Persistenza 7/12")
        .replace("Rete neurale MLP", "MLP")
    )


def intestazione(ws, valori, altezza=45):
    ws.append(valori)
    for c in range(1, len(valori) + 1):
        cell = ws.cell(1, c)
        cell.font, cell.fill = HDR, FILL
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    ws.row_dimensions[1].height = altezza


def main(cartella, uscita, nota_meteo):
    prev = pd.read_csv(f"{cartella}/previsioni_8_9dic.csv", parse_dates=["time"])
    mis = pd.read_csv(f"{cartella}/misurato_8_9dic.csv", parse_dates=["time"]).set_index("time")
    met = pd.read_csv(f"{cartella}/metriche_8_9dic.csv")
    wb = Workbook()
    wb.remove(wb.active)
    note = wb.create_sheet("Note")
    for riga in [
        "Serra di Catania (Passo Martino): previsione dell'8 e del 9/12/2026 con i modelli LA 2.5",
        "",
        "Addestramento: dati della serra dal 29/10 al 7/12/2026 (manca il 12-29/11), medie orarie.",
        f"Meteo usato per l'8-9/12: {nota_meteo}",
        "Il modello B usa anche le 24 ore misurate in serra il 7/12.",
        "Misurato = medie orarie del sensore interno l'8-9/12",
        "    (righe dall'8/12 del file della serra).",
        "Ora = inizio dell'intervallo (12:00 = media 12:00-12:59).",
        "Errore = previsto - misurato (positivo: il modello sovrastima).",
        "Errori, MAE, max e min sono formule. 8/12 = orizzonte 1-24 h, 9/12 = orizzonte 25-48 h.",
        "",
        "A = simulazione del clima interno dal meteo (ridge, gradient boosting, MLP);",
        "    '+ finestre' usa l'apertura ricostruita con la regola dei 28 gradi C interni,",
        "    accoppiata alla Tair prevista.",
        "B = previsione a 48 ore: persistenza (7/12 ripetuto), ridge, LSTM.",
        "",
        "Ipotesi: altezze (gronda 4,0 m, colmo 5,5 m) e trasmittanza; trasmissività 0,70.",
    ]:
        note.append([riga])
    note["A1"].font = Font(bold=True, size=13)
    note.column_dimensions["A"].width = 120

    for var in ["Tair", "Rhair", "VPD"]:
        ws = wb.create_sheet(NOMI[var])
        cols = [o for o in ORDINE if prev.loc[prev.modello == o, var].notna().any()]
        k = len(cols)
        intestazione(
            ws,
            ["Data e ora", f"Misurato ({UNITA[var]})"]
            + [breve(o) for o in cols]
            + [f"Errore {breve(o)}" for o in cols],
        )
        piv = prev[prev.modello.isin(cols)].pivot(index="time", columns="modello", values=var)[cols]
        n = len(piv)
        for i, (t, row) in enumerate(piv.iterrows(), start=2):
            ws.cell(i, 1, t.to_pydatetime()).number_format = "dd/mm/yyyy hh:mm"
            ws.cell(i, 2, round(float(mis.loc[t, var]), 2)).fill = GRIGIO
            for j, o in enumerate(cols):
                ws.cell(i, 3 + j, round(float(row[o]), 2))
                c = ws.cell(i, 3 + k + j, f"={get_column_letter(3 + j)}{i}-B{i}")
                c.number_format = "0.00"
        r = n + 3
        righe = [
            ("MAE (errore medio assoluto)", "=SUMPRODUCT(ABS({E}2:{E}{n}))/COUNT({E}2:{E}{n})"),
            ("Errore sul massimo (2 giorni)", "=MAX({P}2:{P}{n})-MAX(B2:B{n})"),
            ("Errore sul minimo (2 giorni)", "=MIN({P}2:{P}{n})-MIN(B2:B{n})"),
        ]
        for dr, (etichetta, formula) in enumerate(righe):
            ws.cell(r + dr, 1, etichetta).font = Font(bold=True)
            for j in range(k):
                f = formula.format(
                    E=get_column_letter(3 + k + j), P=get_column_letter(3 + j), n=n + 1
                )
                ws.cell(r + dr, 3 + j, f).number_format = "0.00"
        ws.column_dimensions["A"].width = 26
        for c in range(2, 3 + 2 * k):
            ws.column_dimensions[get_column_letter(c)].width = 14
        ws.freeze_panes = "C2"
        ch = LineChart()
        ch.title = f"{NOMI[var]}: misurato e previsto, 8-9/12/2026"
        ch.y_axis.title = UNITA[var]
        ch.height, ch.width = 14, 26
        ch.add_data(Reference(ws, min_col=2, max_col=2 + k, min_row=1, max_row=n + 1),
                    titles_from_data=True)  # fmt: skip
        ch.set_categories(Reference(ws, min_col=1, min_row=2, max_row=n + 1))
        ch.series[0].graphicalProperties.line.width = 38000
        ch.series[0].graphicalProperties.line.solidFill = "000000"
        ch.x_axis.number_format = "dd/mm hh"
        ch.x_axis.delete = ch.y_axis.delete = False
        ch.legend.position = "b"
        ws.add_chart(ch, f"A{r + 5}")

    ws = wb.create_sheet("Metriche")
    m = met.copy()
    m["modello"] = m.modello.map(breve)
    m["variabile"] = m.variabile.map(NOMI)
    m = m.rename(columns={"errore_max": "Errore massimo", "errore_min": "Errore minimo",
                          "ritardo_picco_h": "Ritardo picco (h)", "bias": "Bias"})  # fmt: skip
    intestazione(ws, list(m.columns), 20)
    for row in m.itertuples(index=False):
        ws.append([None if pd.isna(v) else (round(v, 3) if isinstance(v, float) else v)
                   for v in row])  # fmt: skip
    for c in range(1, len(m.columns) + 1):
        ws.column_dimensions[get_column_letter(c)].width = 16
    ws.column_dimensions["A"].width = 30
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    ws = wb.create_sheet("Meteo e finestre")
    intestazione(ws, ["Data e ora", "T esterna (°C)", "UR esterna (%)", "Radiazione (W/m²)",
                      "Vento (m/s)", "Apertura finestre dal misurato (%)"])  # fmt: skip
    for t, r in mis[["Tout", "Rhout", "Iglob", "Windsp", "Window"]].iterrows():
        ws.append([t.to_pydatetime()] + [round(float(v), 2) for v in r])
        ws.cell(ws.max_row, 1).number_format = "dd/mm/yyyy hh:mm"
    for c in range(1, 7):
        ws.column_dimensions[get_column_letter(c)].width = 17
    wb.save(uscita)


if __name__ == "__main__":
    main(*sys.argv[1:4])
