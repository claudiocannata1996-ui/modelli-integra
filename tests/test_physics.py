import numpy as np
import pandas as pd
import pytest

from integra.physics import absolute_humidity, saturation_vapour_pressure, sun_position

LAT = 37.6


def test_solstice_noon_elevation():
    # al mezzogiorno solare del solstizio d'estate: 90 - lat + 23,44
    elevation, azimuth = sun_position(pd.DatetimeIndex(["2025-06-21 12:00"]), LAT, 0.0)
    assert elevation[0] == pytest.approx(90 - LAT + 23.44, abs=0.5)
    assert azimuth[0] == pytest.approx(180, abs=2)


def test_equinox_noon_elevation():
    # all'equinozio la declinazione e' circa zero: elevazione = 90 - lat
    elevation, _ = sun_position(pd.DatetimeIndex(["2025-03-20 12:07"]), LAT, 0.0)
    assert elevation[0] == pytest.approx(90 - LAT, abs=0.5)


def test_sun_below_horizon_at_midnight():
    elevation, _ = sun_position(pd.DatetimeIndex(["2025-06-21 00:00"]), LAT, 0.0)
    assert elevation[0] < 0


def test_morning_sun_is_in_the_east():
    _, azimuth = sun_position(pd.DatetimeIndex(["2025-06-21 08:00"]), LAT, 0.0)
    assert 45 < azimuth[0] < 135


def test_longitude_shifts_solar_noon():
    # 15 gradi a ovest = mezzogiorno solare un'ora dopo
    east, _ = sun_position(pd.DatetimeIndex(["2025-06-21 12:00"]), LAT, 0.0)
    west, _ = sun_position(pd.DatetimeIndex(["2025-06-21 13:00"]), LAT, -15.0)
    assert west[0] == pytest.approx(east[0], abs=0.1)


def test_saturation_vapour_pressure():
    assert saturation_vapour_pressure(0.0) == pytest.approx(0.6108)
    assert saturation_vapour_pressure(20.0) == pytest.approx(2.338, abs=0.002)


def test_absolute_humidity():
    # aria satura a 20 C: circa 17,3 g/m3
    assert absolute_humidity(20.0, 100.0) == pytest.approx(17.28, abs=0.05)
    assert absolute_humidity(20.0, 0.0) == 0.0
    assert absolute_humidity(20.0, 50.0) == pytest.approx(absolute_humidity(20.0, 100.0) / 2)


def test_absolute_humidity_works_on_arrays():
    out = absolute_humidity(np.array([10.0, 30.0]), np.array([80.0, 80.0]))
    assert out.shape == (2,) and out[1] > out[0]
