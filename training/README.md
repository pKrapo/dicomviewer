# Addestramento della rete di denoising RM

Non serve per usare il viewer: serve solo per riaddestrare la rete. Funziona su GPU Apple
(MPS, es. Mac mini M2), su CUDA o, molto lentamente, su CPU.

```bash
python3 -m venv ~/dn_venv && source ~/dn_venv/bin/activate
pip install -r training/requirements.txt
cd training
python data.py --root ~/dn_data                       # ~30 GB di download, ~15 GB su disco alla fine
python train.py --root ~/dn_data --out ~/dn_runs/big  # riprende da solo se interrotto
python export.py ~/dn_runs/big/finale.pt ../dicomviewer/models/rete3_mr.onnx
```

Dati usati (tutti pubblici, CC BY): BraTS/MSD Task01, Mendeley Lumbar Spine MRI,
RM di 13 collezioni IDC/TCIA, M4Raw (ripetizioni reali), KMAR-50K ginocchio.
I pazienti usati per i test del progetto sono esclusi (`idc_test_patients.tsv` e criteri in `data.py`).

La rete (`model.py`, U-Net 64 canali e 3 livelli, ~7,7 M parametri) ha la stessa interfaccia
ONNX della rete v2 (ingresso "x" 1×3×H×W, uscita "y" immagine + log-varianza);
con 3 livelli H e W vanno portati a multipli di 8.
