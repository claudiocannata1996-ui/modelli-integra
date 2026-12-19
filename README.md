# modelli-integra

Codice dei modelli microclimatici del progetto INTEGRA (MI_RNP_00220), **LA 2.5 "Modellazione microclimatica per il benessere colturale sotto i pannelli"**, Università di Catania - Di3A.

I modelli sono addestrati sui dati pubblici NUTRICONTROL della serra di Cartagena (Carlavilla-Lázaro et al., 2026, *Data in Brief* 69, 113345; dati su Zenodo, [doi:10.5281/zenodo.21037153](https://doi.org/10.5281/zenodo.21037153)):

- **A, simulazione**: clima interno (Tair, UR, VPD) dal clima esterno, dalla radiazione e dagli attuatori;
- **B, previsione** di Tair e UR a 24 e 48 h (persistenza, ridge, LSTM);
- **C, scenari** di ombreggiamento fotovoltaico (radiazione ridotta del 20, 35 e 50%).

## Installazione

Serve Python 3.11 o successivo.

```bash
pip install -e ".[dev]"          # pacchetto, test e controllo stile
pip install -e ".[lstm]"         # solo per la rete LSTM del modello B (keras + jax)
```

## Riprodurre i risultati

1. Scarica da Zenodo i file `Cartagena_*_raw.csv` (meteo, comp0, comp1, comp2) e mettili in `data/raw/`.
2. Lancia:

```bash
integra prep --config configs/cartagena_15min.toml --raw data/raw --out data/nc_15min.csv
integra run  --config configs/cartagena_15min.toml --data data/nc_15min.csv --out risultati/15min
```

Per l'analisi a passo orario usa `configs/cartagena_orario.toml`. Con `--senza-lstm` il modello B si limita a persistenza e ridge e il tempo di calcolo scende molto. `integra inerzia` stampa l'analisi dei ritardi di risposta.

### Dimensioni della serra e trasferimento a Vittoria

I modelli A, B e C non usano le dimensioni della serra: sono addestrati su una sola serra e il volume, la copertura e le finestre sono costanti nei dati. Per portarli a un'altra serra la sezione `[serra]` dei config descrive la geometria (campate, lunghezza, altezze di gronda e di colmo, area delle finestre di colmo e laterali, trasmittanza e trasmissività della copertura, coefficiente di ventilazione). La geometria della serra di arrivo sta in un file a parte, come `configs/serre/vittoria.toml`.

```bash
integra serra --config configs/cartagena_15min.toml --destinazione configs/serre/vittoria.toml --apertura 50 --vento 2
```

stampa per le due serre volume, altezza media, rapporti copertura/pavimento e finestre/pavimento, ricambi d'aria, costante di tempo dell'aria e aumento di temperatura per 100 W/m², con il rapporto Vittoria/Cartagena. Stampa anche l'**apertura equivalente**: l'apertura delle finestre da dare al modello di Cartagena perché abbia gli stessi ricambi d'aria orari della serra di Vittoria. Con la sezione `[serra]` presente, `integra inerzia` aggiunge la costante di tempo attesa dalla geometria accanto ai ritardi misurati.

Le dimensioni di Cartagena non sono pubblicate nel dataset e quelle in `configs/cartagena_*.toml` sono ipotesi; a Vittoria pianta e campate vengono dal progetto, altezze e finestre sono ipotesi. Vanno sostituite con i valori reali prima di usare i risultati. La costante di tempo considera solo l'aria (suolo e coltura la allungano): va letta come rapporto tra serre, non come valore assoluto.

In alternativa usa il notebook [`notebooks/pipeline.ipynb`](notebooks/pipeline.ipynb), che esegue gli stessi passi e mostra tabelle e figure.

Ogni cartella di risultati contiene le metriche (`A_*.csv`, `B_*.csv`, `C_*.csv`), le figure, la rete LSTM, una copia del config usato (`config_usato.toml`) e `config.json` con le versioni delle librerie.

## Com'è fatto

```
configs/                  parametri di ogni analisi: un file per risoluzione
configs/serre/            geometria di altre serre (Vittoria)
src/integra/
  config.py               legge e controlla i file di config
  data.py                 dati grezzi -> tabella a passo fisso
  features.py             ingressi dei modelli: ora del giorno, ritardi, interpolazione
  physics.py              posizione del sole, umidità assoluta
  models.py               modelli A, B e C
  evaluation.py           divisione dei dati e metriche
  plots.py                figure del report
  analysis.py             analisi dell'inerzia termica
  serra.py                geometria della serra: volume, copertura, ventilazione, inerzia
  cli.py                  comando `integra`, l'unico punto che legge e scrive file
notebooks/pipeline.ipynb  lancio guidato della pipeline
tests/                    test su dati sintetici
```

Tre regole tengono in ordine il codice:

- **Parametri nei config, non nel codice.** Date di split, soglie, passo temporale e periodi degli scenari stanno in `configs/*.toml`. L'analisi oraria e quella a 15 minuti usano lo stesso codice e differiscono solo nella sezione `[preparazione]`.
- **Le funzioni non toccano il disco.** Ricevono e restituiscono tabelle; solo `cli.py` legge e scrive file. Per questo si possono testare con dati sintetici.
- **Dati di test mai visti.** Due test: gli stessi compartimenti dopo il 1/07/2025 (test temporale) e il compartimento comp2 per tutto il periodo. Le finestre di previsione vicine alla data di split sono escluse per evitare sovrapposizioni.

## Verifica

```bash
pytest           # test su dati sintetici: non servono i dati reali
ruff check .     # stile
```

La CI di GitHub esegue entrambi a ogni push e pull request.

Il codice nasce dal refactoring degli script `prep_nutri*.py` e `models_nutri*.py` usati per il report. Rieseguito sui dati reali dà gli stessi risultati degli script originali:

- tabella preparata, oraria e a 15 minuti: identica bit a bit;
- metriche dei modelli A e C e di persistenza e ridge del modello B, orarie e a 15 minuti: identiche ai CSV del report;
- LSTM oraria: stesse metriche e stesso numero di epoche (17). La LSTM a 15 minuti non è stata rieseguita per i tempi di calcolo.

## Limiti noti

- L'interpolazione dei buchi è limitata a 3 passi: 3 ore a passo orario, 45 minuti a 15 minuti. È lasciata così per riprodurre i risultati del report.
- Gli scenari C usano sempre il gradient boosting con vincolo di monotonia sulla radiazione. Il "modello migliore" del modello A è riportato in `config.json` solo come riferimento.
- La LSTM dipende dalla versione di keras/jax: con versioni diverse da quelle salvate in `config.json` le metriche possono variare leggermente.
