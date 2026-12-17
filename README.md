# DICOM Viewer

Viewer DICOM multipiattaforma (macOS e Windows) scritto in Python + Qt (PySide6).

## Funzioni

- **Importazione da CD/DVD/USB**: il programma controlla ogni 3 secondi i supporti
  rimovibili; quando viene inserito un CD con immagini DICOM chiede se importarlo.
  Oppure *File → Importa da CD/DVD/USB* (Ctrl+D).
- **Importazione da cartella**: *File → Apri cartella* (Ctrl+O), oppure trascinare
  una cartella sulla finestra. La lettura è ricorsiva e riconosce anche i file
  senza estensione tipici dei CD (`DICOM/ST000001/SE000001/IM00001`).
- Immagini compresse (JPEG lossless, JPEG-LS, JPEG 2000, RLE) e multi-frame (Enhanced CT/MR).
- **Rimozione dall'elenco**: clic destro su una serie o uno studio → *Rimuovi…*, oppure
  tasto Canc/Backspace (più elementi con Cmd/Ctrl o Maiusc + clic). I file su disco/CD non
  vengono cancellati; le finestre e le schede MPR che li mostravano vengono chiuse.
- **Più finestre affiancate**: qualsiasi layout da 1×1 a 4×4 (righe × colonne: 1×3, 1×4,
  2×3, 3×4, 4×4…). Pulsante *Layout* nella barra: si apre una griglia e si sceglie
  passando col mouse; oppure menu *Visualizza → Layout*.
  Trascinare una serie dall'elenco a sinistra in una finestra, oppure doppio clic
  sulla serie per caricarla nella finestra attiva. Doppio clic su una finestra per
  ingrandirla.
- **Scorrimento sincronizzato** (tasto `S`): le finestre con serie *sullo stesso piano*
  (assiale/assiale, coronale/coronale…) scorrono insieme.
  - stesso esame (stesso Frame of Reference): sincronizzazione per posizione in mm
    — funziona anche tra serie con spessori diversi (es. 5 mm e 1.25 mm);
  - esami diversi (es. confronto con il precedente): sincronizzazione relativa,
    si allineano manualmente le due serie e poi scorrono insieme;
  - clic destro → *Sincronizza questa finestra* per escluderne una.
- **Linee di riferimento**: affiancando serie su piani diversi (es. assiale e coronale)
  ogni finestra mostra una linea dove passa la slice delle altre. La linea gialla viene
  dalla finestra attiva, quelle azzurre dalle altre finestre. Ctrl+R le accende e spegne.
- **Localizzatore 3D**: Maiusc + clic (oppure strumento *Localizza*, tasto `L`) su un
  punto: le altre finestre dello stesso esame vanno alla slice che lo contiene e lo
  segnano con una crocetta verde. `Esc` la nasconde.
- **MPR** (tasto `M`, clic destro su una serie → *Apri MPR*): si apre in una nuova scheda
  con i tre piani standard. Nel mirino:
  - trascinare il **centro** sposta il punto di incrocio;
  - trascinare una **linea** sposta quel piano;
  - trascinare un **cerchietto** ruota i piani → paracoronali, parasagittali,
    parassiali; ruotando in due viste diverse si ottengono piani doppio obliqui;
  - *Piani standard* riporta tutto all'inizio;
  - **Slab** regolabile (media, MIP, MinIP), tre layout, doppio clic per ingrandire una vista.
- **Orientamento** (menu *Orientamento*, pulsante nella barra, clic destro): rotazione di
  90° (`]` orario, `[` antiorario), 180°, specchiatura destra/sinistra (`H`) e su/giù (`V`),
  rotazione libera col mouse (strumento *Ruota*, `T`, con "calamita" ogni 45°) o con un
  angolo preciso. Le specchiature sono sempre rispetto allo schermo. Lettere di
  orientamento, linee di riferimento, localizzatore e valori HU seguono la rotazione;
  `Maiusc+R` ripristina. Funziona anche su ogni vista dell'MPR: le serie create da una
  vista ruotata/specchiata mantengono quell'orientamento.
- **Nuove serie dall'MPR** (*Crea serie…* nella barra MPR o clic destro su una vista): piano
  della vista (anche obliquo), estensione (tutto il volume o un intervallo attorno al
  mirino), **FOV** (automatico = tutto il volume, oppure larghezza × altezza in mm
  centrato sul mirino, con opzione quadrato), distanza fra le immagini, spessore con media/MIP/MinIP, dimensione pixel.
  Mentre la finestra *Crea serie* è aperta, le viste MPR mostrano l'**anteprima del volume**:
  una linea per ogni immagine prevista e il riquadro dell'area, aggiornati dal vivo se si
  cambiano i parametri o si sposta/ruota il mirino.
  Distanza, spessore e dimensione pixel non possono scendere sotto la risoluzione del
  volume: scrivendo 0 il campo passa al valore minimo (spessore minimo = piano sottile).
  Invio conferma il valore del campo; la serie si crea solo con il pulsante *Crea serie*.
  La serie viene salvata come **DICOM** (stesso paziente e studio, con geometria completa:
  si apre in qualsiasi PACS) e aggiunta all'elenco; facoltativamente anche come
  PNG, JPEG, TIFF, BMP o volume NumPy.
- **Esportazione** di qualsiasi serie (clic destro → *Esporta serie…*, Ctrl+E): DICOM
  (copia degli originali, utile per salvare un CD su disco), PNG, JPEG, TIFF, BMP con la
  finestra scelta, oppure NumPy `.npy` con i valori originali (HU) + metadati JSON, comodo
  per il denoiser. *Salva immagine corrente…* (Ctrl+S) salva la singola immagine, pulita o
  con le scritte.
- **Scritte informative** (nome, esame, serie, W/L…): menu *Visualizza → Dimensione
  scritte* (piccole, medie, grandi, molto grandi), `Ctrl` `+` / `Ctrl` `-` per
  ingrandire/rimpicciolire, `O` per nasconderle del tutto. Le scelte vengono ricordate.
- **Valori della finestra scrivibili**: clic sulla scritta `W … L …` (in basso a sinistra),
  oppure `Maiusc+W` o clic destro → *Finestra → Scrivi i valori…*: si inseriscono
  livello e ampiezza esatti. Funziona anche nell'MPR.
- **Zoom scrivibile**: clic sulla scritta `Zoom: …x` (sotto W/L), oppure `Maiusc+Z`
  (*Visualizza → Scrivi lo zoom…*) o clic destro → *Scrivi lo zoom…*. 1x = immagine
  adattata alla finestra; pulsanti rapidi 0,5x–4x e *Adatta*. Funziona anche nell'MPR.
- **Doppio clic** su una finestra: la mostra da sola, grande come in un layout 1×1; un
  secondo doppio clic torna al layout di prima. Vale anche per le viste dell'MPR.
- **MPR curva**: nella scheda MPR, pulsante *MPR curva*; si cliccano i punti su una vista
  (per esempio l'arcata dentaria su un'assiale) e con doppio clic o Invio si apre la
  ricostruzione "srotolata" lungo la curva (tipo panoramica), con spostamento laterale
  (rotella), spessore (media/MIP/MinIP) e salvataggio dell'immagine.
- **Icone** accanto alle scritte nella barra degli strumenti e nei menu, e **schermata di
  caricamento** all'avvio (utile su Windows, dove l'apertura richiede qualche secondo).
- Finestra/livello (preset TC F2–F8), zoom, pan, inversione, valore HU sotto il cursore,
  marcatori di orientamento, miniature delle serie.
- **Pannello Elaborazioni** (a destra, sempre visibile; si chiude e si riapre da
  *Elaborazione → Pannello elaborazioni*): una casella per ogni elaborazione, combinabili.
  L'ordine di applicazione è fisso e sensato (prima la correzione degli artefatti, poi la
  riduzione del rumore) e i denoiser si escludono a vicenda. Le voci non adatte alla serie
  (es. *solo RM* su una TC) sono disattivate. Le scelte valgono per la finestra attiva o,
  con *Applica a tutte le finestre*, per tutte. `E` alterna immagine elaborata e originale;
  sull'immagine compare sempre la scritta **IMMAGINE ELABORATA: …** (o **ORIGINALE**).
- **Versione "Denoise"** (build separata `DicomViewerDenoise`, il viewer di base non cambia):
  nel pannello Elaborazioni aggiunge
  - *Riduzione rumore BM3D* con cursore di forza (0,5 = leggera, 1,0 = standard): stima da
    sola il rumore di ogni immagine, tiene conto del rumore "a grana" delle immagini
    ingrandite in ricostruzione e non tocca i pixel fuori dal campo di vista; in TC la forza
    è limitata a 0,6 per non appiattire i dettagli piccoli;
  - *Rete neurale v2 (sperimentale)*, per TC e RM: piccola U-Net eseguita con ONNX Runtime.
    In TC è addestrata su coppie reali dose piena / bassa dose (Mayo Clinic LDCT, CC BY 4.0),
    in RM su BraTS, RM reali del rachide (Mendeley Data) e di 10 distretti (IDC/TCIA) con
    rumore noto, più ripetizioni reali della stessa sezione (M4Raw, CC BY; TSE 2D a 3T da OpenNeuro, CC0). Nei test toglie più rumore di BM3D senza
    creare macchie false e conserva noduli e tumori veri. Intensità iniziale 1,0 in TC e 0,6
    in RM (oltre, in RM i dettagli di 1-2 pixel si attenuano). Da confrontare sempre con
    l'originale.
  - *Rete neurale v2 + mappa di incertezza*: come sopra, e colora in rosso le zone dove la
    rete stessa stima di poter sbagliare di più (es. osso molto denso, bordi del liquor):
    lì conviene guardare l'immagine originale.
  - *Nitidezza dei bordi (filtro)* (solo RM, riquadro *Nitidezza*, alternativa alla rete di nitidezza), da combinare dopo un denoiser: rende più ripidi i bordi
    già presenti, solo dove c'è un bordo vero, senza amplificare il rumore delle zone uniformi.
    Forza consigliata 0,3; oltre 0,6 compare un alone sui bordi netti.
  - *Rimozione artefatto di Gibbs (solo RM)*, combinabile con un denoiser (anche la rete v2): toglie le
    righe parallele ai bordi netti dovute al troncamento del k-space (Kellner et al. 2016),
    che sulle T2 del midollo possono simulare una siringomielia. Lavora alla risoluzione
    realmente acquisita, stimata dallo spettro dell'immagine.
  - *Rete di nitidezza (contorni)*, sperimentale, per TC e RM, nel riquadro *Nitidezza*: va
    applicata dopo un denoiser. Una piccola rete riconosce i contorni anatomici veri (più
    forti del rumore) e solo lì applica un filtro di nitidezza; il risultato non supera mai i
    valori dei pixel vicini, quindi non crea aloni né macchie nuove e non amplifica il rumore
    nelle zone uniformi. Addestrata su 1.435 serie TC e RM pubbliche di 47 distretti (Imaging
    Data Commons e ginocchia KMAR-50K, CC BY). Intensità 1 consigliata, fino a 2.
  - *Movimento (rete)*, sperimentale, riquadro *Correzione artefatti*: riduce fantasmi e
    strisce da movimento nelle RM di tutti i distretti. Prima un rilevatore controlla la
    serie: se non vede movimento l'immagine resta identica. Addestrata su movimento reale
    (KMAR-50K ginocchio, CC BY; MR-ART cervello) e simulato su RM ferme di molti distretti
    (Imaging Data Commons). Nei test su pazienti mai visti: ginocchio 64% degli esami mossi
    corretti e 9% dei fermi toccati, cervello tutti i mossi trovati e nessun fermo toccato;
    nessuna struttura inventata, piccole lesioni conservate. Il movimento grave viene solo
    attenuato.

  La prima immagine richiede qualche secondo, le slice vicine vengono calcolate in anticipo.
  Uso sperimentale, solo visualizzazione. `bm3d` è gratuito solo per uso non commerciale.
  Da sorgente: `pip install -r requirements-dev.txt -r requirements-denoise.txt`.

## Comandi

| Azione | Comando |
|---|---|
| Scorrere le immagini | Rotella, ↑/↓, PagSu/PagGiù, Home/Fine |
| Finestra/livello | Tasto sinistro (strumento "Finestra W/L") |
| Menu (finestra, MPR, salva, esporta) | Clic destro |
| Zoom | Ctrl+rotella, pinch sul trackpad, strumento Zoom (Z); Maiusc+Z per scriverlo |
| Sposta | Tasto centrale |
| Finestra successiva | Tab |
| Sincronizzazione on/off | S |
| Ripristina vista / piani standard MPR | R |
| Localizzatore 3D | Maiusc + clic, oppure L |
| Linee di riferimento on/off | Ctrl+R |
| MPR della serie attiva | M |

## Avvio da sorgente

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python run.py                    # oppure: python run.py /percorso/cartella
```

Dati di prova: `python scripts/make_test_data.py test_cd` crea un finto CD con
due esami TC (assiali 5 mm e 1.25 mm, coronale, esame precedente).

Test: `python -m pytest -q tests`

## Creare gli eseguibili per Mac e Windows

Ad ogni push su GitHub la action `.github/workflows/build.yml` compila:

- `DicomViewer-windows-x64.zip` (cartella con `DicomViewer.exe`)
- `DicomViewer-macos-arm64.dmg` (Apple Silicon) e `DicomViewer-macos-x64.dmg` (Intel)
- gli stessi tre file per la versione con denoising: `DicomViewerDenoise-…`

Si scaricano dalla pagina *Actions* → build → *Artifacts*. Creando un tag `v0.1.0`
gli stessi file vengono pubblicati in una *Release*.

In locale (su ciascun sistema operativo):

```bash
pyinstaller packaging/DicomViewer.spec --noconfirm
```

Nota macOS: l'app non è firmata con un certificato Apple Developer; al primo avvio
fare clic destro → *Apri*. Per distribuirla ad altri serve firma + notarizzazione.

## Aggiungere un'elaborazione

Nel modulo della nuova elaborazione (es. `dicomviewer/processing/movimento.py`):

```python
from dicomviewer.processing.pipeline import CAT_ARTIFACTS, ProcessingStep, Strength, register_step

register_step(ProcessingStep(
    key="movimento", label="Correzione del movimento", short="Movimento",
    category=CAT_ARTIFACTS,      # riquadro del pannello (artefatti, rumore, altro)
    order=20,                    # posizione nella catena (Gibbs 10, denoiser 50)
    modalities=("MR",),          # None = tutte
    strength=None,               # oppure Strength(min, max, default, passo)
    # image: array 2D float32 (HU per TC); restituire stesso shape
    run=lambda image, series, stride, strength: correggi(image),
))
```

e aggiungere il nome del modulo a `PLUGIN_MODULES` in `dicomviewer/processing/__init__.py`.
Comparirà da solo nel pannello Elaborazioni, con cache e calcolo anticipato delle slice
vicine. Con `group="rumore"` si esclude a vicenda con gli altri denoiser.

## Struttura

```
dicomviewer/
  loader.py       scansione cartelle/CD, raggruppamento in studi e serie
  series.py       modello dati, ordinamento slice, decodifica pixel con cache
  media.py        rilevamento CD/DVD/USB (Windows, macOS, Linux)
  viewport.py     finestra di visualizzazione
  geometry.py     geometria 3D: linee di riferimento, localizzatore
  volume.py       volume 3D e ricampionamento su piani obliqui
  mpr.py          scheda MPR
  export.py       creazione serie DICOM dall'MPR, esportazione immagini
  dialogs.py      finestre di dialogo di creazione/esportazione
  sync.py         sincronizzazione dello scorrimento
  mainwindow.py   finestra principale
  processing/     elaborazioni (pipeline.py: registro e catena; cache.py: cache e calcolo anticipato)
  processing_panel.py  pannello Elaborazioni
packaging/        spec PyInstaller
```

> Software non certificato come dispositivo medico: non usare per diagnosi.
