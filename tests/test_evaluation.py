import pytest

from integra.evaluation import metrics, split


def test_split_is_disjoint_and_respects_the_rules(prepared, cfg):
    parts = split(prepared, cfg)
    temporal = parts.tests[cfg.divisione.etichetta_test_temporale]
    compartment = parts.tests[cfg.divisione.etichetta_test_compartimento]

    assert set(parts.train["comp"]) == {"comp0", "comp1"}
    assert parts.train.index.max() < cfg.divisione.split
    assert temporal.index.min() >= cfg.divisione.split
    assert set(temporal["comp"]) == {"comp0", "comp1"}
    assert set(compartment["comp"]) == {"comp2"}
    assert len(parts.train) + len(temporal) + len(compartment) == len(prepared)


def test_metrics_perfect_prediction():
    m = metrics([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert m == {"MAE": 0.0, "RMSE": 0.0, "R2": 1.0}


def test_metrics_values():
    m = metrics([0.0, 0.0], [1.0, -3.0])
    assert m["MAE"] == pytest.approx(2.0)
    assert m["RMSE"] == pytest.approx(5**0.5)
