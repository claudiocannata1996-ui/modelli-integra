"""Geometria della serra e grandezze fisiche che ne dipendono.

I modelli A, B e C sono addestrati su una sola serra (Cartagena): volume, superficie di
copertura e area delle finestre sono costanti nei dati e il modello non puo' impararne
l'effetto. Per usare i modelli su un'altra serra (Vittoria) servono quindi le dimensioni delle
due serre e qualche relazione fisica che dica come cambiano inerzia e ventilazione.

Questo modulo, come `physics.py`, contiene solo funzioni pure: ricevono una `Serra` (vedi
`config.py`) e numeri, e restituiscono numeri o tabelle.

Relazioni usate:

- portata di ventilazione naturale per effetto del vento (Boulard e Baille, 1995):
  G = A_aperta * Cd*sqrt(Cw) / 2 * u   [m3/s]
- bilancio stazionario dell'aria: la conduttanza totale verso l'esterno e'
  K = U * A_copertura + rho*cp * G   [W/K]
- costante di tempo dell'aria: tau = rho*cp * V / K
- aumento di temperatura interno-esterno per una radiazione I:
  dT = trasmissivita * quota_sensibile * I * A_pavimento / K

La costante di tempo considera solo l'aria: suolo, coltura e struttura la allungano. Va letta
come confronto tra serre (rapporto destinazione/origine), non come valore assoluto.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from integra.config import Serra

RHO_CP_ARIA = 1200.0  # J/(m3 K), aria a circa 20-25 gradi C


def superficie_pavimento(s: Serra) -> float:
    """Superficie coperta in pianta (m2)."""
    return s.campate * s.larghezza_campata_m * s.lunghezza_m


def volume(s: Serra) -> float:
    """Volume d'aria (m3): parallelepipedo fino alla gronda e un prisma triangolare per campata."""
    larghezza = s.campate * s.larghezza_campata_m
    sotto_gronda = larghezza * s.lunghezza_m * s.altezza_gronda_m
    tetto = s.campate * 0.5 * s.larghezza_campata_m * s.dislivello_m * s.lunghezza_m
    return sotto_gronda + tetto


def superficie_copertura(s: Serra) -> float:
    """Superficie disperdente (m2): falde, pareti laterali, testate e loro timpani."""
    larghezza = s.campate * s.larghezza_campata_m
    falda = np.hypot(s.larghezza_campata_m / 2, s.dislivello_m)
    falde = s.campate * 2 * falda * s.lunghezza_m
    pareti = 2 * s.lunghezza_m * s.altezza_gronda_m + 2 * larghezza * s.altezza_gronda_m
    timpani = 2 * s.campate * 0.5 * s.larghezza_campata_m * s.dislivello_m
    return float(falde + pareti + timpani)


def area_finestre(s: Serra) -> float:
    """Area di ventilazione con tutte le finestre aperte (m2)."""
    return s.area_finestre_colmo_m2 + s.area_finestre_laterali_m2


def portata_ventilazione(s: Serra, apertura_pct, vento_ms):
    """Portata d'aria per effetto del vento (m3/s), con le finestre aperte di `apertura_pct` (%)."""
    aperta = area_finestre(s) * np.clip(apertura_pct, 0, 100) / 100
    return aperta * s.coeff_ventilazione / 2 * np.asarray(vento_ms, dtype=float)


def ricambi_ora(s: Serra, apertura_pct, vento_ms):
    """Ricambi d'aria all'ora: portata di ventilazione rispetto al volume."""
    return portata_ventilazione(s, apertura_pct, vento_ms) * 3600 / volume(s)


def conduttanza(s: Serra, apertura_pct, vento_ms):
    """Conduttanza termica totale verso l'esterno (W/K): copertura + ventilazione."""
    return s.u_copertura_Wm2K * superficie_copertura(s) + RHO_CP_ARIA * portata_ventilazione(
        s, apertura_pct, vento_ms
    )


def costante_tempo_h(s: Serra, apertura_pct, vento_ms):
    """Costante di tempo dell'aria interna (ore): quanto in fretta Tair segue l'esterno."""
    return RHO_CP_ARIA * volume(s) / conduttanza(s, apertura_pct, vento_ms) / 3600


def delta_t_radiazione(s: Serra, iglob_wm2, apertura_pct, vento_ms, quota_sensibile=0.5):
    """Aumento stazionario di Tair sull'esterno (gradi C) dovuto alla radiazione `iglob_wm2`.

    `quota_sensibile` e' la frazione della radiazione entrata che scalda l'aria (il resto va
    in traspirazione); 0,5 e' il valore usato nel bilancio del passo 3b."""
    guadagno = s.trasmissivita_copertura * quota_sensibile * np.asarray(iglob_wm2, dtype=float)
    return guadagno * superficie_pavimento(s) / conduttanza(s, apertura_pct, vento_ms)


def apertura_equivalente(origine: Serra, destinazione: Serra, apertura_pct):
    """Apertura (%) che dà nella serra di origine gli stessi ricambi d'aria orari che la
    destinazione ha con `apertura_pct`, a parita' di vento.

    Serve a usare un modello addestrato sull'origine (ingresso `Window`) con la gestione delle
    finestre della destinazione. Il risultato e' limitato a 100: oltre, l'origine non riesce a
    ventilare quanto la destinazione."""
    if area_finestre(origine) == 0:
        raise ValueError(f"La serra {origine.nome!r} non ha finestre: apertura non convertibile")
    per_volume_dest = area_finestre(destinazione) / volume(destinazione)
    per_volume_orig = area_finestre(origine) / volume(origine)
    apertura = np.asarray(apertura_pct, dtype=float)
    return np.clip(apertura * per_volume_dest / per_volume_orig, 0, 100)


def riepilogo(s: Serra, apertura_pct: float = 50.0, vento_ms: float = 2.0) -> pd.Series:
    """Grandezze geometriche e termiche principali di una serra."""
    pavimento = superficie_pavimento(s)
    v = volume(s)
    return pd.Series(
        {
            "superficie_pavimento_m2": pavimento,
            "volume_m3": v,
            "altezza_media_m": v / pavimento,
            "superficie_copertura_m2": superficie_copertura(s),
            "rapporto_copertura_pavimento": superficie_copertura(s) / pavimento,
            "area_finestre_m2": area_finestre(s),
            "rapporto_finestre_pavimento": area_finestre(s) / pavimento,
            "ricambi_ora": ricambi_ora(s, apertura_pct, vento_ms),
            "costante_tempo_h": costante_tempo_h(s, apertura_pct, vento_ms),
            "dT_per_100Wm2": delta_t_radiazione(s, 100.0, apertura_pct, vento_ms),
        },
        name=s.nome,
    ).rename_axis("grandezza")


def confronto(
    origine: Serra, destinazione: Serra, apertura_pct: float = 50.0, vento_ms: float = 2.0
) -> pd.DataFrame:
    """Riepilogo delle due serre affiancato, con il rapporto destinazione/origine."""
    table = pd.concat(
        [
            riepilogo(origine, apertura_pct, vento_ms),
            riepilogo(destinazione, apertura_pct, vento_ms),
        ],
        axis=1,
    )
    table["rapporto"] = table.iloc[:, 1] / table.iloc[:, 0]
    return table.reset_index()


def tabella_aperture(
    origine: Serra, destinazione: Serra, aperture_pct=(10, 25, 50, 75, 100)
) -> pd.DataFrame:
    """Per ogni apertura della destinazione, l'apertura equivalente da dare al modello."""
    aperture = np.asarray(aperture_pct, dtype=float)
    return pd.DataFrame(
        {
            f"apertura_{destinazione.nome}_pct": aperture,
            f"apertura_equivalente_{origine.nome}_pct": apertura_equivalente(
                origine, destinazione, aperture
            ),
        }
    )
