import dataclasses

import numpy as np
import pytest

from integra import serra
from integra.cli import run_serra
from integra.config import Serra, load_config, load_serra
from tests.conftest import CONFIGS

VITTORIA = CONFIGS / "serre" / "vittoria.toml"


def _box(**changes) -> Serra:
    """Serra di prova: una campata 10 x 20 m, gronda 4 m, colmo 6 m."""
    base = Serra(
        nome="prova",
        campate=1,
        larghezza_campata_m=10.0,
        lunghezza_m=20.0,
        altezza_gronda_m=4.0,
        altezza_colmo_m=6.0,
        area_finestre_colmo_m2=20.0,
        area_finestre_laterali_m2=0.0,
        u_copertura_Wm2K=6.0,
        trasmissivita_copertura=0.7,
        coeff_ventilazione=0.2,
    )
    return dataclasses.replace(base, **changes)


def test_geometry_by_hand():
    s = _box()
    assert serra.superficie_pavimento(s) == 200
    assert serra.volume(s) == pytest.approx(200 * 4 + 0.5 * 10 * 2 * 20)
    falda = np.hypot(5, 2)
    expected = 2 * falda * 20 + 2 * 20 * 4 + 2 * 10 * 4 + 2 * 0.5 * 10 * 2
    assert serra.superficie_copertura(s) == pytest.approx(expected)


def test_flat_roof_is_a_box():
    s = _box(altezza_colmo_m=4.0)
    assert serra.volume(s) == pytest.approx(10 * 20 * 4)
    assert serra.superficie_copertura(s) == pytest.approx(200 + 2 * (10 + 20) * 4)


def test_ventilation_by_hand():
    s = _box()
    # G = 20 m2 * 0,2 / 2 * 3 m/s = 6 m3/s, a finestre tutte aperte
    assert serra.portata_ventilazione(s, 100, 3.0) == pytest.approx(6.0)
    assert serra.portata_ventilazione(s, 50, 3.0) == pytest.approx(3.0)
    assert serra.ricambi_ora(s, 100, 3.0) == pytest.approx(6 * 3600 / serra.volume(s))


def test_more_ventilation_means_faster_and_cooler():
    s = _box()
    assert serra.costante_tempo_h(s, 100, 3) < serra.costante_tempo_h(s, 10, 3)
    assert serra.delta_t_radiazione(s, 600, 100, 3) < serra.delta_t_radiazione(s, 600, 10, 3)


def test_closed_greenhouse_balance():
    s = _box()
    # finestre chiuse: dT = tau * 0,5 * I * A_pav / (U * A_cop)
    expected = 0.7 * 0.5 * 500 * 200 / (6 * serra.superficie_copertura(s))
    assert serra.delta_t_radiazione(s, 500, 0, 3) == pytest.approx(expected)


def test_equivalent_opening():
    origine = _box()
    doppia = _box(area_finestre_colmo_m2=40.0)  # stesso volume, finestre doppie
    assert serra.apertura_equivalente(origine, doppia, 30) == pytest.approx(60)
    assert serra.apertura_equivalente(origine, doppia, 80) == 100  # limite dell'origine
    assert serra.apertura_equivalente(origine, origine, 42) == pytest.approx(42)
    with pytest.raises(ValueError, match="finestre"):
        serra.apertura_equivalente(_box(area_finestre_colmo_m2=0.0), origine, 50)


def test_configs_have_a_greenhouse(cfg):
    assert cfg.serra is not None
    vittoria = load_serra(VITTORIA)
    assert serra.superficie_pavimento(vittoria) == pytest.approx(27 * 28.8)


def test_greenhouse_section_is_optional(tmp_path):
    text = (CONFIGS / "cartagena_orario.toml").read_text().split("[serra]")[0]
    path = tmp_path / "c.toml"
    path.write_text(text)
    assert load_config(path).serra is None


def test_invalid_greenhouse_is_reported(tmp_path):
    text = VITTORIA.read_text().replace("altezza_colmo_m = 5.5", "altezza_colmo_m = 3.0")
    path = tmp_path / "s.toml"
    path.write_text(text)
    with pytest.raises(ValueError, match="altezza_colmo_m"):
        load_serra(path)


def test_run_serra(cfg):
    tables = run_serra(cfg, VITTORIA)
    confronto = tables["confronto"].set_index("grandezza")
    assert confronto.loc["superficie_pavimento_m2", "Vittoria"] == pytest.approx(777.6)
    assert (tables["aperture_equivalenti"].iloc[:, 1] <= 100).all()
