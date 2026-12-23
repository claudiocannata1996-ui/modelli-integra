"""I tre modelli della LA 2.5.

A) Simulazione: clima interno dell'intervallo (Tair, Rhair, VPD) dal clima esterno, dalla
   radiazione (anche ritardata) e, in una seconda versione, dagli attuatori.
B) Previsione a 24/48 h di Tair e Rhair, da 24 h di storia e dal meteo "previsto" (qui il meteo
   misurato, cioe' una previsione perfetta). Confronto tra persistenza, ridge e LSTM.
C) Scenari di ombreggiamento FV: la radiazione in ingresso viene ridotta del 20, 35 e 50% e si
   guarda come cambia il clima interno simulato nell'estate 2025.

Le funzioni ricevono la tabella costruita da `features.build_features` e restituiscono tabelle
e modelli: non leggono e non scrivono file (lo fa `cli.py`).
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from integra.config import Config
from integra.evaluation import metrics, split
from integra.features import TARGETS, feature_sets, radiation_features

log = logging.getLogger(__name__)

SEED = 0

# ---------------------------------------------------------------------------------------------
# A) Modello di simulazione
# ---------------------------------------------------------------------------------------------


def gradient_boosting(**kwargs) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, random_state=SEED, **kwargs
    )


SIMULATION_MODELS: dict[str, Callable[[], object]] = {
    "Regressione lineare (ridge)": lambda: make_pipeline(StandardScaler(), Ridge(1.0)),
    "Gradient boosting": gradient_boosting,
    "Rete neurale MLP": lambda: make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(64, 32), max_iter=400, early_stopping=True, random_state=SEED
        ),
    ),
}


def simulation_metrics(data: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Addestra ogni algoritmo per ogni insieme di ingressi e ogni variabile, e lo valuta sui
    due test. Una riga per combinazione: set, target, modello, test, MAE, RMSE, R2."""
    rows = []
    for set_name, features in feature_sets(cfg).items():
        parts = split(data.dropna(subset=features + TARGETS), cfg)
        for target in TARGETS:
            for model_name, make_model in SIMULATION_MODELS.items():
                log.info("A | %s | %s | %s", set_name, target, model_name)
                model = make_model().fit(parts.train[features], parts.train[target])
                for test_name, test in parts.tests.items():
                    rows.append(
                        {
                            "set": set_name,
                            "target": target,
                            "modello": model_name,
                            "test": test_name,
                            **metrics(test[target], model.predict(test[features])),
                        }
                    )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# B) Previsione 24/48 h
# ---------------------------------------------------------------------------------------------

FORECAST_TARGETS = ["Tair", "Rhair"]
FORECAST_EXOGENOUS = ["Tout", "AbsHumOut", "Windsp", "Iglob", "hs", "hc"]
PERSISTENCE = "Persistenza (ultime 24 h ripetute)"
RIDGE = "Regressione lineare (ridge)"
LSTM = "LSTM"


@dataclass
class Windows:
    """Finestre di previsione. Con P passi di storia e H passi di orizzonte:
    X (n, P+H, n_target+n_exo): variabili da prevedere e variabili esterne, storia + futuro;
    Y (n, H, n_target): variabili da prevedere (di norma Tair e Rhair);
    persistence (n, H, n_target): previsione di riferimento, le ultime 24 h ripetute;
    origins (n,): istante del primo passo previsto."""

    X: np.ndarray
    Y: np.ndarray
    persistence: np.ndarray
    origins: pd.DatetimeIndex

    def __len__(self) -> int:
        return len(self.X)

    @property
    def n_targets(self) -> int:
        return self.Y.shape[2]

    def select(self, mask) -> Windows:
        mask = np.asarray(mask, dtype=bool)
        return Windows(self.X[mask], self.Y[mask], self.persistence[mask], self.origins[mask])

    @staticmethod
    def concat(parts: list[Windows]) -> Windows:
        return Windows(
            np.concatenate([w.X for w in parts]),
            np.concatenate([w.Y for w in parts]),
            np.concatenate([w.persistence for w in parts]),
            pd.DatetimeIndex(np.concatenate([w.origins.values for w in parts])),
        )


def make_windows(
    series: pd.DataFrame,
    past: int,
    future: int,
    stride: int,
    step: pd.Timedelta,
    targets: list[str] | None = None,
) -> Windows:
    """Taglia le finestre (storia di `past` passi + orizzonte di `future` passi) da una serie
    di un solo compartimento, con un'origine ogni `stride` passi.

    `targets` sono le variabili da prevedere (se omesse, `FORECAST_TARGETS`): i modelli B
    ricavano dalle finestre quante sono, quindi se ne possono aggiungere altre, per esempio
    la radiazione interna.
    Si scartano le finestre con dati mancanti o con salti nell'indice temporale."""
    steps_per_day = int(pd.Timedelta("1D") / step)
    if future % steps_per_day:
        raise ValueError("L'orizzonte deve essere un numero intero di giorni")
    targets = FORECAST_TARGETS if targets is None else targets
    values = series[targets + FORECAST_EXOGENOUS].to_numpy()
    index = series.index
    expected_span = step * (past + future - 1)
    n_vars, n_targets = values.shape[1], len(targets)

    X, Y, P, origins = [], [], [], []
    for i in range(past, len(values) - future + 1, stride):
        block = values[i - past : i + future]
        if np.isnan(block).any() or index[i + future - 1] - index[i - past] != expected_span:
            continue
        X.append(block)
        Y.append(values[i : i + future, :n_targets])
        last_day = values[i - steps_per_day : i, :n_targets]
        P.append(np.tile(last_day, (future // steps_per_day, 1)))
        origins.append(index[i])

    if not X:
        empty = np.empty((0, past + future, n_vars))
        return Windows(
            empty,
            np.empty((0, future, n_targets)),
            np.empty((0, future, n_targets)),
            pd.DatetimeIndex([]),
        )
    return Windows(np.array(X), np.array(Y), np.array(P), pd.DatetimeIndex(origins))


class RidgeForecaster:
    """Ridge su tutta la storia (target ed esterne) e sulle sole esterne future."""

    def __init__(self, past: int, alpha: float = 10.0):
        self.past = past
        self.model: Pipeline = make_pipeline(StandardScaler(), Ridge(alpha))

    def _inputs(self, w: Windows) -> np.ndarray:
        history = w.X[:, : self.past, :].reshape(len(w), -1)
        future_exo = w.X[:, self.past :, w.n_targets :].reshape(len(w), -1)
        return np.hstack([history, future_exo])

    def fit(self, w: Windows) -> RidgeForecaster:
        self.model.fit(self._inputs(w), w.Y.reshape(len(w), -1))
        return self

    def predict(self, w: Windows) -> np.ndarray:
        return self.model.predict(self._inputs(w)).reshape(w.Y.shape)


class LstmForecaster:
    """LSTM a due strati che prevede lo scarto rispetto alla persistenza.

    Ingresso: la finestra standardizzata, con le variabili da prevedere azzerate nel futuro
    (non note) e una colonna che vale 1 nella storia e 0 nel futuro."""

    def __init__(self, past: int, epochs: int = 60, batch_size: int = 64, patience: int = 8):
        self.past, self.epochs, self.batch_size, self.patience = past, epochs, batch_size, patience
        self.model = None
        self.epochs_run: int | None = None

    def _sequence(self, w: Windows) -> np.ndarray:
        z = (w.X - self.x_mean) / self.x_std
        z[:, self.past :, : w.n_targets] = 0
        is_history = np.zeros(z.shape[:2] + (1,))
        is_history[:, : self.past] = 1
        return np.concatenate([z, is_history], axis=2).astype("float32")

    def fit(self, w: Windows) -> LstmForecaster:
        os.environ.setdefault("KERAS_BACKEND", "jax")
        import keras  # facoltativo: pip install -e ".[lstm]"

        flat = w.X.reshape(-1, w.X.shape[2])
        self.x_mean, self.x_std = flat.mean(0), flat.std(0) + 1e-6
        residual = (w.Y - w.persistence).reshape(-1, w.n_targets)
        self.y_mean, self.y_std = residual.mean(0), residual.std(0)

        keras.utils.set_random_seed(SEED)
        horizon = w.Y.shape[1]
        self.model = keras.Sequential(
            [
                keras.Input((w.X.shape[1], w.X.shape[2] + 1)),
                keras.layers.LSTM(64, return_sequences=True),
                keras.layers.LSTM(32),
                keras.layers.Dense(horizon * w.n_targets),
                keras.layers.Reshape((horizon, w.n_targets)),
            ]
        )
        self.model.compile("adam", "mse")
        target = ((w.Y - w.persistence - self.y_mean) / self.y_std).astype("float32")
        history = self.model.fit(
            self._sequence(w),
            target,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=0.15,
            callbacks=[
                keras.callbacks.EarlyStopping(patience=self.patience, restore_best_weights=True)
            ],
            verbose=0,
        )
        self.epochs_run = len(history.history["loss"])
        return self

    def predict(self, w: Windows) -> np.ndarray:
        scaled = self.model.predict(self._sequence(w), verbose=0)
        return w.persistence + scaled * self.y_std + self.y_mean


@dataclass
class ForecastResult:
    metrics: pd.DataFrame
    tests: dict[str, Windows]
    predictions: dict[str, dict[str, np.ndarray]]  # test -> modello -> previsioni
    lstm: LstmForecaster | None


def horizon_slices(cfg: Config) -> dict[str, slice]:
    """Orizzonte diviso per giorni: '1-24 h', '25-48 h', ..."""
    steps_per_day = 24 * cfg.preparazione.passi_per_ora
    days = cfg.previsione.orizzonte_ore // 24
    return {
        f"{d * 24 + 1}-{(d + 1) * 24} h": slice(d * steps_per_day, (d + 1) * steps_per_day)
        for d in range(days)
    }


def forecast_windows(data: pd.DataFrame, cfg: Config) -> dict[str, Windows]:
    """Finestre di addestramento e dei due test.

    Per evitare che finestre di addestramento e di test si sovrappongano, si escludono le
    origini a meno di un orizzonte prima dello split e a meno di una storia dopo."""
    prep, prev, div = cfg.preparazione, cfg.previsione, cfg.divisione
    sph = prep.passi_per_ora
    past, future = prev.storia_ore * sph, prev.orizzonte_ore * sph
    by_comp = {
        comp: make_windows(data[data["comp"] == comp], past, future, sph, prep.passo_td)
        for comp in div.addestramento + [div.compartimento_test]
    }
    train_end = div.split - pd.Timedelta(hours=prev.orizzonte_ore)
    test_start = div.split + pd.Timedelta(hours=prev.storia_ore)
    train_comps = [by_comp[c] for c in div.addestramento]
    return {
        "train": Windows.concat([w.select(w.origins < train_end) for w in train_comps]),
        div.etichetta_test_temporale: Windows.concat(
            [w.select(w.origins >= test_start) for w in train_comps]
        ),
        div.etichetta_test_compartimento: by_comp[div.compartimento_test],
    }


def forecast_experiment(data: pd.DataFrame, cfg: Config, use_lstm: bool = True) -> ForecastResult:
    """Addestra ridge e (se richiesto) LSTM, e li confronta con la persistenza sui due test."""
    windows = forecast_windows(data, cfg)
    train = windows.pop("train")
    log.info(
        "B | finestre: addestramento %d, %s",
        len(train),
        ", ".join(f"{k} {len(v)}" for k, v in windows.items()),
    )
    past = cfg.previsione.storia_ore * cfg.preparazione.passi_per_ora

    ridge = RidgeForecaster(past).fit(train)
    lstm = None
    if use_lstm:
        lstm = LstmForecaster(past).fit(train)
        log.info("B | LSTM addestrata per %d epoche", lstm.epochs_run)

    rows, predictions = [], {}
    for test_name, w in windows.items():
        preds = {PERSISTENCE: w.persistence, RIDGE: ridge.predict(w)}
        if lstm is not None:
            preds[LSTM] = lstm.predict(w)
        predictions[test_name] = preds
        for model_name, pred in preds.items():
            for j, var in enumerate(FORECAST_TARGETS):
                for horizon_name, sl in horizon_slices(cfg).items():
                    rows.append(
                        {
                            "test": test_name,
                            "modello": model_name,
                            "variabile": var,
                            "orizzonte": horizon_name,
                            **metrics(w.Y[:, sl, j].ravel(), pred[:, sl, j].ravel()),
                        }
                    )
    return ForecastResult(pd.DataFrame(rows), windows, predictions, lstm)


# ---------------------------------------------------------------------------------------------
# C) Scenari di ombreggiamento
# ---------------------------------------------------------------------------------------------

SCENARIO_SET = "esterne+radiazione+attuatori"


def best_models(sim_metrics: pd.DataFrame, cfg: Config) -> dict[str, str]:
    """Algoritmo con MAE minimo sul test temporale, per ogni variabile (dal modello A).

    Nota: e' riportato in config.json come riferimento, ma gli scenari usano sempre il
    gradient boosting con vincolo di monotonia (vedi `fit_scenario_models`)."""
    temporal = sim_metrics[
        (sim_metrics["set"] == SCENARIO_SET)
        & (sim_metrics["test"] == cfg.divisione.etichetta_test_temporale)
    ]
    return {
        target: temporal[temporal["target"] == target].sort_values("MAE").iloc[0]["modello"]
        for target in TARGETS
    }


def monotonic_gradient_boosting(features: list[str], radiation: list[str], sign: int):
    """Gradient boosting vincolato: la risposta alla radiazione e' monotona nel verso `sign`
    (+1 crescente, -1 decrescente). Impedisce risultati non fisici negli scenari, come una
    serra che si scalda togliendo luce."""
    constraints = [sign if f in radiation else 0 for f in features]
    return gradient_boosting(monotonic_cst=constraints)


# verso fisico della risposta alla radiazione: Tair e VPD non decrescenti, UR non crescente
RADIATION_RESPONSE = {"Tair": 1, "VPD": 1, "Rhair": -1}


def _between(index: pd.DatetimeIndex, start, end) -> np.ndarray:
    return (index >= pd.Timestamp(start)) & (index < pd.Timestamp(end))


def fit_scenario_models(data: pd.DataFrame, cfg: Config) -> dict[str, object]:
    """Modelli per gli scenari, riaddestrati su tutti i dati (tutti i compartimenti, intero
    periodo) tranne il periodo anomalo indicato in [scenari] escludi."""
    features = feature_sets(cfg)[SCENARIO_SET]
    radiation = radiation_features(cfg)
    complete = data.dropna(subset=features + TARGETS)
    complete = complete[~_between(complete.index, *cfg.scenari.escludi)]
    return {
        target: monotonic_gradient_boosting(features, radiation, sign).fit(
            complete[features], complete[target]
        )
        for target, sign in RADIATION_RESPONSE.items()
    }


@dataclass
class ScenarioResult:
    summary: pd.DataFrame
    tair: dict[float, pd.Series]  # ombreggiamento -> Tair simulata
    measured: pd.DataFrame  # dati misurati del periodo, per confronto


def shading_scenarios(data: pd.DataFrame, cfg: Config) -> ScenarioResult:
    """Simula il periodo [scenari] periodo con la radiazione ridotta di ogni frazione di
    ombreggiamento e riassume gli indicatori di stress (medie, ore sopra soglia)."""
    sc = cfg.scenari
    features = feature_sets(cfg)[SCENARIO_SET]
    radiation = radiation_features(cfg)
    models = fit_scenario_models(data, cfg)

    period = data.dropna(subset=features + TARGETS)
    period = period[_between(period.index, *sc.periodo)]
    is_day = (period["Iglob"] > sc.soglia_giorno_Wm2).to_numpy()
    n_comps = period["comp"].nunique()
    n_days = period.index.normalize().nunique()
    steps_per_hour = cfg.preparazione.passi_per_ora
    step_seconds = cfg.preparazione.passo_td.total_seconds()

    def hours_above(values: np.ndarray, threshold: float) -> float:
        """Ore al giorno sopra soglia, in media per compartimento."""
        return (values > threshold).sum() / n_comps / steps_per_hour / n_days

    rows, tair = [], {}
    for shade in sc.ombreggiamento:
        x = period[features].copy()
        x[radiation] = x[radiation] * (1 - shade)
        pred = {target: model.predict(x) for target, model in models.items()}

        row = {
            "ombreggiamento": f"{round(shade * 100)}%",
            "Tair_media_diurna": pred["Tair"][is_day].mean(),
            "Tair_media_24h": pred["Tair"].mean(),
            "Tair_p95_diurna": np.percentile(pred["Tair"][is_day], 95),
        }
        for t in sc.soglie_Tair:
            row[f"ore_Tair_sopra_{t:g}"] = hours_above(pred["Tair"], t)
        row["VPD_media_diurna"] = pred["VPD"][is_day].mean()
        row[f"ore_VPD_sopra_{sc.soglia_VPD:g}".replace(".", "_")] = hours_above(
            pred["VPD"], sc.soglia_VPD
        )
        row["Rhair_media_diurna"] = pred["Rhair"][is_day].mean()
        daily_mj = (x["Iglob"] * step_seconds / 1e6).groupby(period.index.date).sum()
        row["Rad_globale_MJ_esterna_equiv"] = daily_mj.mean() / n_comps
        rows.append(row)
        tair[shade] = pd.Series(pred["Tair"], index=period.index)

    return ScenarioResult(pd.DataFrame(rows), tair, period)
