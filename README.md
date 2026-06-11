# Filtro Notch Ottimizzato per la Rimozione di Rumore Periodico

Implementazione in Python dell'algoritmo di **Optimum Notch Filtering** per la rimozione di rumore periodico (es. pattern moiré) da immagini digitali.

A differenza del filtro notch classico, che annulla completamente le frequenze del rumore eliminando anche informazione utile, questo approccio stima il pattern di rumore e lo sottrae in modo adattivo tramite un peso ottimale $w(x,y)$ calcolato localmente:

$$\hat{f}(x,y) = g(x,y) - w(x,y) \cdot \eta_{est}(x,y)$$

## Requisiti

- Python 3.10+
- Dipendenze elencate in `requirements.txt`

```bash
pip install -r requirements.txt
```

## Utilizzo

Posizionare l'immagine da elaborare nella stessa cartella dello script, quindi eseguire:

```bash
python notch_Ottimizzato_One_Comment.py
```

Per default lo script cerca il file `test4.webp`. Per usare un'immagine diversa, modificare la variabile `image_path` nel blocco `__main__` dello script.

I parametri principali del filtro (soglia, sigma dei notch, dimensione finestra, ecc.) sono configurabili nello stesso blocco.

## Output

I risultati vengono salvati nella cartella `risultati/`:

| File | Contenuto |
|------|-----------|
| `immagine_senza_moire_dist_min.png` | Immagine filtrata |
| `plot_spettro_originale.png` | Spettro di magnitudine originale |
| `plot_spettro_filtrato.png` | Spettro dopo il filtraggio |
| `plot_maschera_isolamento_H_NP.png` | Maschera notch-pass generata |
| `plot_rumore_eta_vis.png` | Rumore stimato nel dominio spaziale |
| `plot_mappa_pesi_w.png` | Mappa dei pesi ottimali $w(x,y)$ |
| `plot_confronto_finale.png` | Confronto originale vs. risultato |

## Documentazione

La relazione completa del progetto è disponibile in `Relazione_Eliva.pdf`.

## Struttura del repository

```
.
├── notch_Ottimizzato_One_Comment.py   # Script principale
├── Relazione_Eliva.pdf                # Relazione di progetto
├── test4.webp                         # Immagine di esempio
├── requirements.txt
├── .gitignore
└── README.md
```

## Corso

Progetto realizzato per il corso **ELIVA** — Università degli Studi di Torino, A.A. 2024-2025.
