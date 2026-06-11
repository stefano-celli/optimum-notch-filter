import cv2
import numpy as np
import matplotlib.pyplot as plt
import os


# --- Funzioni di Utilita ---
def gaussian_2d(coords, A, x0, y0, sigma_x, sigma_y):
    """Genera un picco Gaussiano 2D (usato per creare i notch morbidi)."""
    x, y = coords
    return A * np.exp(-(((x - x0)**2 / (2 * sigma_x**2)) + ((y - y0)**2 / (2 * sigma_y**2))))

# --- Funzione Principale del Filtro Notch Ottimizzato ---
def optimum_notch_filter(
    image_path,
    threshold,              # Soglia per identificare picchi candidati nello spettro
    win_size,               # Dimensione (altezza, larghezza) della finestra per medie locali [corrisponde a (2a+1, 2b+1)]
    epsilon,                # Piccolo valore per evitare divisione per zero nel calcolo di w
    notch_sigma,            # Deviazione standard (larghezza) dei notch Gaussiani nello spettro
    clip_w_range,           # Range (min, max) per limitare (clipping) il peso w(x,y)
    max_peaks_to_process,   # Numero massimo di picchi da usare per stimare il rumore
    center_exclusion_radius_sq, # Raggio al quadrato per escludere picchi vicini al centro dello spettro
    min_dist_between_peaks_sq   # Distanza minima al quadrato tra i picchi selezionati nello spettro
    ):
    """
    Implementa l'algoritmo di "Optimum Notch Filtering".

    Passi principali:
    1. Stima il pattern di rumore eta(x,y) identificando picchi nello spettro |G(u,v)|.
    2. Calcola il peso ottimale w(x,y) minimizzando la varianza locale.
    3. Sottrae il rumore pesato: f_hat(x,y) = g(x,y) - w(x,y) * eta(x,y).
    """

    # --- Passo 1: Caricamento e Preparazione Immagine g(x,y) ---
    print("--- Inizio Filtro Notch Ottimizzato ---")
    g_xy = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE).astype(np.float64)
    rows, cols = g_xy.shape
    crow, ccol = rows // 2, cols // 2 # Coordinate del centro
    print(f"Immagine caricata: {image_path} ({rows}x{cols})")

    # --- Passo 2: Trasformata di Fourier G(u,v) ---
    # Calcola la Trasformata di Fourier 2D dell'immagine originale g(x,y)
    G_uv_unshifted = np.fft.fft2(g_xy)
    # Sposta la componente a frequenza zero (DC) al centro per analisi e visualizzazione
    G_uv = np.fft.fftshift(G_uv_unshifted)
    # Calcola lo spettro di magnitudine (logaritmico per visualizzazione e soglia)
    magnitude_spectrum = 20 * np.log(np.abs(G_uv) + 1) # Aggiungi 1 per evitare log(0)
    print("Trasformata di Fourier calcolata.")

    # --- Passo 3: Stima Maschera Notch-Pass H_NP(u,v) tramite Selezione Picchi ---
    # L'obiettivo e' creare una maschera H_NP(u,v) che sia 1 dove c'e' il rumore
    # e 0 altrove. Lo facciamo identificando i picchi nello spettro.

    # 3a. Identifica Candidati Iniziali sopra la Soglia
    print(f"threshold usato= {threshold}")
    finite_spectrum = magnitude_spectrum[np.isfinite(magnitude_spectrum)]
    magnitude_mean = np.mean(finite_spectrum)
    magnitude_max = np.max(finite_spectrum)
    # Calcola il valore di soglia basato sulla media e il massimo dello spettro
    thresh_value = magnitude_mean + threshold * (magnitude_max - magnitude_mean)
    # Trova tutte le coordinate (r,c) nello spettro la cui magnitudine supera la soglia
    peaks_r_all, peaks_c_all = np.where(magnitude_spectrum > thresh_value)
    print(f"Identificati {len(peaks_r_all)} punti candidati sopra la soglia.")

    # 3b. Filtra Candidati: Esclusione Centro e Creazione Lista
    candidates = [] # Lista di candidati validi {'r': r, 'c': c, 'mag': magnitudo}
    for i in range(len(peaks_r_all)):
        r, c = peaks_r_all[i], peaks_c_all[i]
        # Calcola distanza (al quadrato) dal centro dello spettro
        dist_sq_from_center = (r - crow)**2 + (c - ccol)**2
        # Mantieni solo i picchi che sono sufficientemente lontani dal centro
        if dist_sq_from_center >= center_exclusion_radius_sq:
            candidates.append({'r': r, 'c': c, 'mag': magnitude_spectrum[r, c]})
    print(f"Trovati {len(candidates)} candidati validi (lontani dal centro raggio^2={center_exclusion_radius_sq}).")

    # 3c. Ordina Candidati per Forza e Seleziona Top N con Distanza Minima
    candidates.sort(key=lambda p: p['mag'], reverse=True) # Ordina dal piu forte al piu debole

    selected_peaks_coords = [] # Lista finale di coordinate (r,c) dei picchi selezionati
    if len(candidates) > 0:
        # Aggiungi sempre il primo candidato (il piu forte in assoluto)
        selected_peaks_coords.append((candidates[0]['r'], candidates[0]['c']))

        # Itera sugli altri candidati per selezionarne altri, garantendo distanza minima
        for cand in candidates[1:]:
            # Controlla se questo candidato e' abbastanza lontano da TUTTI quelli gia selezionati
            is_far_enough = True
            for p_r, p_c in selected_peaks_coords:
                dist_sq = (cand['r'] - p_r)**2 + (cand['c'] - p_c)**2
                if dist_sq < min_dist_between_peaks_sq:
                    is_far_enough = False
                    break # Trovato uno troppo vicino, inutile controllare gli altri

            # Se e' lontano da tutti, aggiungilo alla lista
            if is_far_enough:
                selected_peaks_coords.append((cand['r'], cand['c']))
                # Fermati se abbiamo raggiunto il numero massimo desiderato
                if len(selected_peaks_coords) >= max_peaks_to_process:
                    break
    print(f"Selezionati {len(selected_peaks_coords)} picchi finali (obiettivo max: {max_peaks_to_process}, dist min^2: {min_dist_between_peaks_sq}) per la maschera.")

    # 3d. Costruisci la Maschera Notch-Reject (mask) e Notch-Pass (H_NP_uv)
    # Inizializza una maschera passa-tutto (valore 1)
    mask_notch_reject = np.ones((rows, cols), dtype=np.float64)
    coords = np.indices(mask_notch_reject.shape) # Coordinate per la funzione gaussiana

    print(f"Applicheremo maschere notch Gaussiane (sigma={notch_sigma}) a {len(selected_peaks_coords)} picchi.")
    applied_peak_count = 0
    for r, c in selected_peaks_coords:
        # Sicurezza: controlla se le coordinate sono valide
        if r < 0 or r >= rows or c < 0 or c >= cols: continue
        # Crea una Gaussiana inversa (0 al centro, 1 lontano) per questo picco
        gaussian_notch = gaussian_2d(coords, A=1.0, x0=r, y0=c, sigma_x=notch_sigma, sigma_y=notch_sigma)
        # Sottrai la Gaussiana dalla maschera passa-tutto per creare il notch
        mask_notch_reject -= gaussian_notch
        applied_peak_count += 1
    print(f"DEBUG Loop Maschera: Ciclo completato. Applicate effettivamente {applied_peak_count} maschere.")
    # Assicura che la maschera rimanga tra 0 e 1 (potrebbe andare sotto zero per sovrapposizioni)
    mask_notch_reject = np.clip(mask_notch_reject, 0, 1)

    # La maschera Notch-Pass H_NP(u,v) e' l'inverso della maschera Reject
    # H_NP = 1 dove c'e' il rumore (dove mask_notch_reject e' 0), 0 altrove.
    H_NP_uv = 1.0 - mask_notch_reject
    print("Maschera Notch-Pass H_NP(u,v) creata.")

    # --- Passo 4: Stima del Rumore nel Dominio Spaziale eta(x,y) ---
    # Calcola la Trasformata di Fourier del rumore: N(u,v) = G(u,v) * H_NP(u,v)
    N_uv = G_uv * H_NP_uv
    # Riporta N(u,v) allo shift originale per l'IFFT
    N_uv_unshifted = np.fft.ifftshift(N_uv)
    # Calcola la Trasformata Inversa per ottenere il rumore nel dominio spaziale eta(x,y)
    # Usa np.real perche l'IFFT di un segnale reale (modificato da una maschera reale) dovrebbe essere reale
    # (la parte immaginaria e' dovuta a errori numerici).
    eta_xy = np.real(np.fft.ifft2(N_uv_unshifted))
    print("Rumore eta(x,y) stimato nel dominio spaziale.")
    print(f"Statistiche eta_xy: Min={np.min(eta_xy):.2f}, Max={np.max(eta_xy):.2f}, Mean={np.mean(eta_xy):.2f}, StdDev={np.std(eta_xy):.2f}")

    # --- Passo 5: Calcolo del Peso Ottimale w(x,y) ---
    # Implementa la formula: w = (E[g*eta] - E[g]E[eta]) / (E[eta^2] - (E[eta])^2)
    # dove E[] e' la media locale calcolata su finestre sovrapposte 'win_size'.

    print(f"Calcolo medie locali per w(x,y) con finestra {win_size}...")
    # E[g] = Media locale di g(x,y)
    g_mean_local = cv2.blur(g_xy, win_size)
    # E[eta] = Media locale di eta(x,y)
    eta_mean_local = cv2.blur(eta_xy, win_size)
    # eta^2(x,y)
    eta_squared_xy = eta_xy**2
    # E[eta^2] = Media locale di eta^2(x,y)
    eta_squared_mean_local = cv2.blur(eta_squared_xy, win_size)
    # g(x,y)*eta(x,y)
    g_eta_product_xy = g_xy * eta_xy
    # E[g*eta] = Media locale di g(x,y)*eta(x,y)
    g_eta_product_mean_local = cv2.blur(g_eta_product_xy, win_size)

    # Numeratore di w: Covarianza locale tra g e eta
    numerator_w = g_eta_product_mean_local - g_mean_local * eta_mean_local
    # Denominatore di w: Varianza locale di eta
    denominator_w = eta_squared_mean_local - eta_mean_local**2

    # Calcola w(x,y), aggiungendo epsilon per evitare divisione per zero
    w_xy = numerator_w / (denominator_w + epsilon)
    print(f"Peso w(x,y) calcolato (prima del clipping). Range: Min={np.min(w_xy):.2f}, Max={np.max(w_xy):.2f}")

    # Clipping pratico del peso w(x,y) per stabilita
    w_xy = np.clip(w_xy, clip_w_range[0], clip_w_range[1])
    print(f"Peso w(x,y) clippato nell'intervallo {clip_w_range}.")

    # --- Passo 6: Applicazione Filtro - Calcolo Immagine Filtrata f_hat(x,y) ---
    # f_hat(x,y) = g(x,y) - w(x,y)*eta(x,y)
    f_hat_xy = g_xy - w_xy * eta_xy
    print("Immagine filtrata f_hat(x,y) calcolata.")

    # --- Passo 7: Preparazione Output e Visualizzazione/Salvataggio ---
    # Normalizza l'immagine filtrata f_hat(x,y) a 8-bit [0, 255] per visualizzazione/salvataggio
    f_hat_xy_norm = cv2.normalize(f_hat_xy, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    # Normalizza il rumore eta(x,y) a 8-bit per visualizzazione
    eta_xy_display = cv2.normalize(eta_xy, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    F_hat_uv_unshifted = np.fft.fft2(f_hat_xy)
    F_hat_uv = np.fft.fftshift(F_hat_uv_unshifted)
    filtered_magnitude_spectrum = 20 * np.log(np.abs(F_hat_uv) + 1)
    print("Spettro dell'immagine filtrata calcolato per confronto.")
    
    # Salva i plot intermedi per analisi
    output_dir = "risultati"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    print("Salvataggio plot intermedi...")
    try:
        
        # Plot 1: Spettro di Magnitudine Originale |G(u,v)| 
        plt.figure(figsize=(8,8))
        plt.imshow(magnitude_spectrum, cmap='gray') 
        plt.title('Spettro di Magnitudine Originale |G(u,v)|')
        plt.savefig(os.path.join(output_dir, "plot_spettro_originale.png"))
        plt.close()
        
        # Maschera H_NP usata per isolare il rumore
        plt.figure(figsize=(6,6))
        plt.imshow(H_NP_uv, cmap='gray')
        plt.title('Maschera Isolamento Rumore H_NP(u,v)')
        plt.savefig(os.path.join(output_dir, "plot_maschera_isolamento_H_NP.png"))
        plt.close()

        # Rumore stimato eta(x,y) (visualizzazione normalizzata)
        plt.figure(figsize=(8,8))
        plt.imshow(eta_xy_display, cmap='gray')
        plt.title('Rumore stimato eta(x,y) (Vis)')
        plt.savefig(os.path.join(output_dir, "plot_rumore_eta_vis.png"))
        plt.close()

        # Mappa dei pesi w(x,y) (clippata)
        plt.figure(figsize=(8,8))
        plt.imshow(w_xy, cmap='jet', vmin=clip_w_range[0], vmax=clip_w_range[1])
        plt.title(f'Peso ottimale w(x,y) Clipped {clip_w_range}')
        plt.colorbar()
        plt.savefig(os.path.join(output_dir, "plot_mappa_pesi_w.png"))
        plt.close()

        # Confronto tra Originale g(x,y) e Risultato f_hat(x,y)
        plt.figure(figsize=(12, 6))
        plt.subplot(121)
        plt.imshow(g_xy, cmap='gray')
        plt.title('Originale g(x,y)')
        plt.subplot(122)
        plt.imshow(f_hat_xy_norm, cmap='gray')
        plt.title('Risultato f_hat(x,y)')
        plt.savefig(os.path.join(output_dir, "plot_confronto_finale.png"))
        plt.close()
        
        plt.figure(figsize=(8,8))
        plt.imshow(filtered_magnitude_spectrum, cmap='gray')
        plt.title('Spettro di Magnitudine Filtrato |F_hat(u,v)|')
        plt.savefig(os.path.join(output_dir, "plot_spettro_filtrato.png"))
        plt.close()
        
    except Exception as plot_err:
        print(f"ATTENZIONE: Errore durante il salvataggio dei plot: {plot_err}")
        import traceback
        traceback.print_exc()

    # Restituisci l'immagine originale (per confronto), lo spettro, eta (vis), f_hat (norm), w
    return g_xy, magnitude_spectrum, eta_xy_display, f_hat_xy_norm, w_xy


# --- Esempio di Utilizzo ---
if __name__ == "__main__": 
    image_path = os.path.join(".", "test4.webp") # Immagine del fumetto

    try:
        # --- Parametri di Configurazione del Filtro ---
        # Finestra per medie locali (deve essere dispari)
        win_size = (15, 15)
        # Stabilita numerica per w(x,y)
        epsilon = 1e-6
        # Larghezza dei notch gaussiani
        notch_sigma = 3.0
        # Clipping del peso w(x,y)
        clip_w = (0, 1.0)   # Range [min, max] per w

        # Parametri per la Selezione dei Picchi
        threshold = 0.55     # Soglia per identificare picchi candidati
        num_peaks = 160       # Numero massimo di picchi da usare
        center_exclude_sq = 100**2 # Escludi picchi entro 100 pixel dal centro (al quadrato)
        min_dist_peaks_sq = 2**2  # Distanza minima (al quadrato) tra i picchi selezionati

        print(f"--- Avvio Esempio con Parametri: ---")
        print(f"  win_size={win_size}, epsilon={epsilon}, notch_sigma={notch_sigma}")
        print(f"  clip_w={clip_w}, threshold={threshold}, num_peaks={num_peaks}")
        print(f"  center_exclude_sq={center_exclude_sq}, min_dist_peaks_sq={min_dist_peaks_sq}")
        print("-" * 30)

        # Chiama la funzione principale del filtro
        g_original, spectrum, eta_vis, f_hat_norm, w_map = optimum_notch_filter(
            image_path,
            threshold=threshold,
            win_size=win_size,
            epsilon=epsilon,
            notch_sigma=notch_sigma,
            clip_w_range=clip_w,
            max_peaks_to_process=num_peaks,
            center_exclusion_radius_sq=center_exclude_sq,
            min_dist_between_peaks_sq=min_dist_peaks_sq
        )

        # Se la funzione ha restituito un risultato, salvalo
        if f_hat_norm is not None:
            # Crea cartella per i risultati, se non esiste
            output_dir = "risultati"
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)
                
            # Salva l'immagine nella cartella specifica
            output_path = os.path.join(output_dir, "immagine_senza_moire_dist_min.png")
            cv2.imwrite(output_path, f_hat_norm)            
            print("--- ESECUZIONE COMPLETATA ---")
        else:
            print("--- ESECUZIONE FALLITA (la funzione non ha restituito un'immagine) ---")

    except ValueError as ve:
        print(f"ERRORE di Valore: {ve}")
    except FileNotFoundError:
        print(f"ERRORE: File immagine non trovato: {image_path}")
    except Exception as e:
        print(f"ERRORE Generale Inaspettato: {e}")
        import traceback
        traceback.print_exc()