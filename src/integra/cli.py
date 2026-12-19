"""Comando `integra`: l'unico punto del pacchetto che legge percorsi e scrive file.

    integra prep    --config CONFIG --raw data/raw --out data/nc_15min.csv
    integra run     --config CONFIG --data data/nc_15min.csv --out risultati/15min
    integra inerzia --config CONFIG --data data/nc_15min.csv
    integra serra   --config CONFIG --destinazione configs/serre/vittoria.toml

dove CONFIG e' per esempio configs/cartagena_15min.toml.

Le stesse operazioni sono disponibili come funzioni (`run_prep`, `run_models`, `run_inertia`,
`run_serra`) per il notebook.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import platform
import shutil
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from integra import analysis, models, plots, serra
from integra.config import Config, load_config, load_serra
from integra.data import coverage_summary, load_prepared, prepare
from integra.features import build_features

log = logging.getLogger("integra")


def _versions() -> dict[str, str]:
    """Versioni di Python e delle librerie, salvate con i risultati per riprodurli."""
    out = {"python": platform.python_version()}
    for pkg in ["integra", "numpy", "pandas", "scikit-learn", "keras", "jax"]:
        with contextlib.suppress(PackageNotFoundError):
            out[pkg] = version(pkg)
    return out


def _save_figure(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_prep(cfg: Config, raw_dir: str | Path, out_csv: str | Path) -> pd.DataFrame:
    """Prepara i dati grezzi e li scrive in `out_csv`."""
    data = prepare(raw_dir, cfg)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(out_csv)
    log.info(
        "Scritto %s (%d righe, dal %s al %s)",
        out_csv,
        len(data),
        data.index.min(),
        data.index.max(),
    )
    log.info("Copertura:\n%s", coverage_summary(data).to_string())
    return data


def run_models(
    cfg: Config, data_csv: str | Path, out_dir: str | Path, use_lstm: bool = True
) -> dict[str, pd.DataFrame]:
    """Modelli A, B e C sui dati preparati. Scrive in `out_dir` metriche, figure, la rete LSTM,
    config.json e una copia del file di configurazione usato."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(cfg.percorso, out / "config_usato.toml")
    data = build_features(load_prepared(data_csv), cfg)

    sim = models.simulation_metrics(data, cfg)
    sim.to_csv(out / "A_simulazione_metriche.csv", index=False)

    forecast = models.forecast_experiment(data, cfg, use_lstm=use_lstm)
    forecast.metrics.to_csv(out / "B_previsione_metriche.csv", index=False)
    if forecast.lstm is not None:
        forecast.lstm.model.save(out / "lstm_24_48h.keras")
    _save_figure(plots.forecast_error_by_horizon(forecast, cfg), out / "fig_B_errore_orizzonte.png")
    _save_figure(plots.forecast_example(forecast, cfg), out / "fig_B_esempio_previsione.png")

    best = models.best_models(sim, cfg)
    scenarios = models.shading_scenarios(data, cfg)
    scenarios.summary.to_csv(out / "C_scenari_ombreggiamento.csv", index=False)
    _save_figure(plots.shading_scenarios(scenarios), out / "fig_C_scenari_Tair.png")

    summary = {
        "best_scenari": best,
        "split": str(cfg.divisione.split),
        "train": cfg.divisione.addestramento,
        "hold": cfg.divisione.compartimento_test,
        "lstm_epochs": forecast.lstm.epochs_run if forecast.lstm else None,
        "versioni": _versions(),
    }
    (out / "config.json").write_text(json.dumps(summary, indent=1))
    log.info("Risultati in %s", out)
    return {"A": sim, "B": forecast.metrics, "C": scenarios.summary}


def run_inertia(cfg: Config, data_csv: str | Path) -> dict[str, pd.DataFrame]:
    """Analisi dell'inerzia termica sul periodo di addestramento."""
    data = analysis.training_period(load_prepared(data_csv), cfg)
    results = {"allineamento_solare": analysis.solar_alignment(data, cfg)}
    for comp, comp_data in data.groupby("comp"):
        results[f"{comp}_ritardo_migliore"] = analysis.best_lags(
            analysis.lag_correlation(comp_data, cfg)
        )
        results[f"{comp}_risposta"] = analysis.lag_response(comp_data, cfg)
    if cfg.serra is not None:
        # costante di tempo attesa dalla geometria, da confrontare con i ritardi misurati
        results["serra"] = serra.riepilogo(cfg.serra).rename("valore").reset_index()
    return results


def run_serra(
    cfg: Config,
    destinazione: str | Path | None = None,
    apertura_pct: float = 50.0,
    vento_ms: float = 2.0,
) -> dict[str, pd.DataFrame]:
    """Grandezze geometriche e termiche della serra del config e, se c'e' una destinazione,
    il confronto tra le due e le aperture equivalenti da dare ai modelli."""
    if cfg.serra is None:
        raise SystemExit(f"Sezione [serra] mancante in {cfg.percorso}")
    origine = cfg.serra
    if destinazione is None:
        table = serra.riepilogo(origine, apertura_pct, vento_ms).rename("valore").reset_index()
        return {origine.nome: table}
    dest = load_serra(destinazione)
    return {
        "confronto": serra.confronto(origine, dest, apertura_pct, vento_ms),
        "aperture_equivalenti": serra.tabella_aperture(origine, dest),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="integra", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prep", help="dati grezzi NUTRICONTROL -> tabella a passo fisso")
    p.add_argument("--config", required=True)
    p.add_argument("--raw", required=True, help="cartella con i file Cartagena_*_raw.csv")
    p.add_argument("--out", required=True, help="CSV da scrivere")

    r = sub.add_parser("run", help="modelli A, B e C")
    r.add_argument("--config", required=True)
    r.add_argument("--data", required=True, help="CSV scritto da `integra prep`")
    r.add_argument("--out", required=True, help="cartella dei risultati")
    r.add_argument("--senza-lstm", action="store_true", help="salta la rete LSTM (piu' veloce)")

    i = sub.add_parser("inerzia", help="analisi dei ritardi di risposta")
    i.add_argument("--config", required=True)
    i.add_argument("--data", required=True)

    g = sub.add_parser("serra", help="geometria della serra e confronto con un'altra serra")
    g.add_argument("--config", required=True)
    g.add_argument("--destinazione", help="TOML con la sezione [serra] della serra di arrivo")
    g.add_argument("--apertura", type=float, default=50.0, help="apertura finestre (%%)")
    g.add_argument("--vento", type=float, default=2.0, help="velocita' del vento (m/s)")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(args.config)

    if args.command == "prep":
        run_prep(cfg, args.raw, args.out)
    elif args.command == "run":
        run_models(cfg, args.data, args.out, use_lstm=not args.senza_lstm)
    elif args.command == "inerzia":
        for name, table in run_inertia(cfg, args.data).items():
            print(f"\n== {name}\n{table.round(3).to_string(index=False)}")
    elif args.command == "serra":
        tables = run_serra(cfg, args.destinazione, args.apertura, args.vento)
        print(f"Apertura {args.apertura:g}%, vento {args.vento:g} m/s")
        for name, table in tables.items():
            print(f"\n== {name}\n{table.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
