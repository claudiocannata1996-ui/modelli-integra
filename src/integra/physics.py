"""Formule fisiche pure: posizione del sole e psicrometria.

Nessuna dipendenza da file o dataset: ogni funzione riceve numeri o array e restituisce
numeri o array, quindi si verifica contro valori da manuale (vedi tests/test_physics.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def saturation_vapour_pressure(temp_c):
    """Pressione di vapore saturo (kPa) con la formula di Tetens; `temp_c` in gradi C."""
    return 0.6108 * np.exp(17.27 * temp_c / (temp_c + 237.3))


def absolute_humidity(temp_c, rel_hum_pct):
    """Umidita' assoluta dell'aria (g/m3) da temperatura (gradi C) e umidita' relativa (%)."""
    # rho_v = e * M_w / (R * T): con e in kPa e T in K, M_w / R = 2.1667e-3 kg K / J.
    # Ordine delle operazioni identico agli script originali, per risultati bit a bit uguali.
    vapour_pressure_kpa = saturation_vapour_pressure(temp_c) * rel_hum_pct / 100
    return vapour_pressure_kpa * 1000 * 2.1667 / (temp_c + 273.15)


def sun_position(t_utc, lat: float, lon: float) -> tuple[np.ndarray, np.ndarray]:
    """Elevazione e azimut del sole in gradi (algoritmo NOAA semplificato, errore < 0,5 gradi).

    `t_utc` sono istanti in UTC; `lat` e `lon` in gradi decimali (est positivo).
    L'azimut e' misurato da nord in senso orario.
    """
    t = pd.DatetimeIndex(t_utc)
    day_of_year = t.dayofyear.values
    hour = (t.hour + t.minute / 60 + t.second / 3600).values

    # anno frazionario (radianti)
    g = 2 * np.pi / 365 * (day_of_year - 1 + (hour - 12) / 24)
    eq_of_time_min = 229.18 * (
        0.000075
        + 0.001868 * np.cos(g)
        - 0.032077 * np.sin(g)
        - 0.014615 * np.cos(2 * g)
        - 0.040849 * np.sin(2 * g)
    )
    declination = (
        0.006918
        - 0.399912 * np.cos(g)
        + 0.070257 * np.sin(g)
        - 0.006758 * np.cos(2 * g)
        + 0.000907 * np.sin(2 * g)
        - 0.002697 * np.cos(3 * g)
        + 0.00148 * np.sin(3 * g)
    )

    true_solar_time_min = hour * 60 + eq_of_time_min + 4 * lon
    hour_angle = np.radians(true_solar_time_min / 4 - 180)
    lat_rad = np.radians(lat)

    cos_zenith = np.sin(lat_rad) * np.sin(declination) + np.cos(lat_rad) * np.cos(
        declination
    ) * np.cos(hour_angle)
    zenith = np.arccos(np.clip(cos_zenith, -1, 1))
    azimuth = (
        np.degrees(
            np.arctan2(
                np.sin(hour_angle),
                np.cos(hour_angle) * np.sin(lat_rad) - np.tan(declination) * np.cos(lat_rad),
            )
        )
        + 180
    )
    return 90 - np.degrees(zenith), azimuth % 360


def latlon_to_utm(lat, lon, zone: int = 33) -> tuple[np.ndarray, np.ndarray]:
    """Coordinate UTM WGS84 (est, nord in metri) da latitudine e longitudine in gradi decimali,
    emisfero nord. Formule di Snyder (1987), errore sotto il metro vicino al meridiano centrale.
    La Sicilia sta nel fuso 33 (meridiano centrale 15 gradi E), come i metadati SIAS."""
    a, f, k0 = 6378137.0, 1 / 298.257223563, 0.9996
    e2 = f * (2 - f)
    ep2 = e2 / (1 - e2)
    phi = np.radians(np.asarray(lat, dtype=float))
    dlam = np.radians(np.asarray(lon, dtype=float) - (6 * zone - 183))
    n = a / np.sqrt(1 - e2 * np.sin(phi) ** 2)
    t = np.tan(phi) ** 2
    c = ep2 * np.cos(phi) ** 2
    aa = np.cos(phi) * dlam
    m = a * (
        (1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256) * phi
        - (3 * e2 / 8 + 3 * e2**2 / 32 + 45 * e2**3 / 1024) * np.sin(2 * phi)
        + (15 * e2**2 / 256 + 45 * e2**3 / 1024) * np.sin(4 * phi)
        - (35 * e2**3 / 3072) * np.sin(6 * phi)
    )
    east = 500000 + k0 * n * (
        aa + (1 - t + c) * aa**3 / 6 + (5 - 18 * t + t**2 + 72 * c - 58 * ep2) * aa**5 / 120
    )
    north = k0 * (
        m
        + n
        * np.tan(phi)
        * (
            aa**2 / 2
            + (5 - t + 9 * c + 4 * c**2) * aa**4 / 24
            + (61 - 58 * t + t**2 + 600 * c - 330 * ep2) * aa**6 / 720
        )
    )
    return east, north
