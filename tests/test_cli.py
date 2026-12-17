import json

from integra import models
from integra.cli import main, run_models
from tests.conftest import CONFIGS, make_prepared


def test_prep_command(raw_dir, tmp_path):
    out = tmp_path / "nc_1h.csv"
    main(["prep", "--config", str(CONFIGS / "cartagena_orario.toml"),
          "--raw", str(raw_dir), "--out", str(out)])  # fmt: skip
    assert out.exists()


def test_run_models_writes_all_outputs(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(
        models, "SIMULATION_MODELS", {"Gradient boosting": models.gradient_boosting}
    )
    data_csv = tmp_path / "nc.csv"
    make_prepared().to_csv(data_csv)
    out = tmp_path / "risultati"
    run_models(cfg, data_csv, out, use_lstm=False)

    for name in [
        "A_simulazione_metriche.csv",
        "B_previsione_metriche.csv",
        "C_scenari_ombreggiamento.csv",
        "fig_B_errore_orizzonte.png",
        "fig_B_esempio_previsione.png",
        "fig_C_scenari_Tair.png",
        "config_usato.toml",
    ]:
        assert (out / name).exists(), name
    summary = json.loads((out / "config.json").read_text())
    assert summary["lstm_epochs"] is None and "numpy" in summary["versioni"]
