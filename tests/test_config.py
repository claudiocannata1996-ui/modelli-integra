import dataclasses

import pytest

from integra.config import load_config
from tests.conftest import CONFIGS


def test_both_configs_load(cfg, cfg_15min):
    assert cfg.preparazione.passi_per_ora == 1
    assert cfg_15min.preparazione.passi_per_ora == 4


def test_configs_differ_only_in_preparation(cfg, cfg_15min):
    for f in dataclasses.fields(cfg):
        if f.name not in ("preparazione", "percorso"):
            assert getattr(cfg, f.name) == getattr(cfg_15min, f.name), f.name


def _write(tmp_path, text):
    path = tmp_path / "c.toml"
    path.write_text(text)
    return path


def test_missing_field_is_reported(tmp_path):
    text = (CONFIGS / "cartagena_orario.toml").read_text().replace("soglia_VPD = 1.2", "")
    with pytest.raises(ValueError, match="soglia_VPD"):
        load_config(_write(tmp_path, text))


def test_test_compartment_cannot_be_in_training(tmp_path):
    text = (CONFIGS / "cartagena_orario.toml").read_text()
    text = text.replace('addestramento = ["comp0", "comp1"]', 'addestramento = ["comp0", "comp2"]')
    with pytest.raises(ValueError, match="compartimento di test"):
        load_config(_write(tmp_path, text))


def test_step_must_divide_an_hour(tmp_path):
    text = (CONFIGS / "cartagena_orario.toml").read_text().replace('passo = "1h"', 'passo = "7min"')
    with pytest.raises(ValueError, match="passo"):
        load_config(_write(tmp_path, text))
