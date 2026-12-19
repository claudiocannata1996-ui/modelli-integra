"""Le figure del report. Ogni funzione riceve i risultati e restituisce una figura matplotlib."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from integra.config import Config  # noqa: E402
from integra.models import ForecastResult, ScenarioResult  # noqa: E402

_UNITS = {"Tair": "°C", "Rhair": "%"}
_MONTHS_IT = ["gen", "feb", "mar", "apr", "mag", "giu", "lug", "ago", "set", "ott", "nov", "dic"]


def forecast_error_by_horizon(result: ForecastResult, cfg: Config) -> plt.Figure:
    """MAE in funzione dell'orizzonte di previsione, sul test temporale."""
    test = cfg.divisione.etichetta_test_temporale
    y_true, preds = result.tests[test].Y, result.predictions[test]
    sph = cfg.preparazione.passi_per_ora
    hours = np.arange(1, y_true.shape[1] + 1) / sph

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for j, (var, unit) in enumerate(_UNITS.items()):
        for model_name, pred in preds.items():
            axes[j].plot(hours, np.abs(y_true[:, :, j] - pred[:, :, j]).mean(0), label=model_name)
        axes[j].set_xlabel("orizzonte di previsione (h)")
        axes[j].set_ylabel(f"MAE {var} ({unit})")
        axes[j].grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    return fig


def forecast_example(result: ForecastResult, cfg: Config) -> plt.Figure:
    """Tair misurata e prevista a partire dall'origine piu' vicina a [previsione] data_esempio."""
    test = cfg.divisione.etichetta_test_temporale
    windows, preds = result.tests[test], result.predictions[test]
    target_time = pd.Timestamp(cfg.previsione.data_esempio)
    i = int(np.argmin(np.abs(windows.origins - target_time)))
    hours = np.arange(windows.Y.shape[1]) / cfg.preparazione.passi_per_ora

    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.plot(hours, windows.Y[i, :, 0], "k", label="misurato")
    for model_name, pred in preds.items():
        ax.plot(hours, pred[i, :, 0], label=model_name)
    ax.set_xlabel(f"ore dall'origine di previsione ({windows.origins[i]:%d/%m/%Y %H:%M})")
    ax.set_ylabel("Tair (°C)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def shading_scenarios(result: ScenarioResult) -> plt.Figure:
    """A sinistra il profilo giornaliero medio di Tair per scenario; a destra la differenza
    tra l'ombreggiamento massimo e nessun ombreggiamento, per mese e ora."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for shade, tair in result.tair.items():
        axes[0].plot(tair.groupby(tair.index.hour).mean(), label=f"ombreggiamento {shade:.0%}")
    measured = result.measured["Tair"]
    axes[0].plot(measured.groupby(measured.index.hour).mean(), "k--", label="misurato")
    axes[0].set_xlabel("ora")
    axes[0].set_ylabel("Tair media (°C)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    shades = sorted(result.tair)
    diff = result.tair[shades[-1]] - result.tair[shades[0]]
    table = diff.groupby([diff.index.month, diff.index.hour]).mean().unstack()
    limit = np.abs(table.values).max()
    image = axes[1].imshow(table.values, aspect="auto", cmap="coolwarm", vmin=-limit, vmax=limit)
    axes[1].set_yticks(range(len(table.index)))
    axes[1].set_yticklabels([_MONTHS_IT[m - 1] for m in table.index])
    axes[1].set_xlabel("ora")
    axes[1].set_title(f"ΔTair {shades[-1]:.0%} vs {shades[0]:.0%} (°C)", fontsize=9)
    fig.colorbar(image, ax=axes[1])
    fig.tight_layout()
    return fig


def next_day_forecast(result) -> plt.Figure:
    """Previsione del giorno dopo sul periodo di test: misurato, persistenza e miglior modello
    (con meteo perfetto), un pannello per obiettivo. `result` e' un `RisultatoGiornoDopo`."""
    perfect = [c for c in result.metriche["meteo del giorno dopo"].unique() if "perfetta" in c][0]
    targets = list(result.metriche["obiettivo"].unique())
    fig, axes = plt.subplots(len(targets), 1, figsize=(9, 3.2 * len(targets)), squeeze=False)
    for ax, target in zip(axes[:, 0], targets, strict=True):
        m = result.metriche
        m = m[(m.obiettivo == target) & (m["meteo del giorno dopo"] == perfect)]
        best = m[~m.modello.str.startswith("Persistenza")].sort_values("MAE").iloc[0]
        p = result.previsioni
        p = p[(p.obiettivo == target) & (p["meteo del giorno dopo"] == perfect)]
        obs = p[p.modello == best.modello]["misurato"]
        ax.plot(obs.index, obs, "k", lw=1.5, label="misurato in serra")
        pers = p[p.modello.str.startswith("Persistenza")]["previsto"]
        ax.plot(pers.index, pers, color="0.6", lw=1, label="persistenza (domani come oggi)")
        bp = p[p.modello == best.modello]["previsto"]
        ax.plot(bp.index, bp, color="C0", lw=1.3, label=f"{best.modello} (MAE {best.MAE:.2f})")
        unit = "°C" if target.startswith("Tair") else "%"
        ax.set_ylabel(f"{target} ({unit})")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig
