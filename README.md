# Low-Light Image Denoising — Retinexformer (Kelompok Dexter)

Aplikasi web Streamlit untuk Final Project Deep Learning TA 2026/2027
(Tema 2: Image Denoising for Low-Quality Visual Data).

Anggota: Muhammad Faraby T · Muhammad Hafiz · Yan Syafiq

## Struktur
```
app.py              aplikasi Streamlit
model.py            arsitektur Retinexformer, Retinexformer tanpa IG (ablation), U-Net, DnCNN
requirements.txt
weights/            retinexformer.pth (wajib), unet_baseline.pth, retinexformer_noIG.pth, dncnn.pth (opsional)
examples/           (opsional) beberapa foto low-light dari LOL eval15
```
Model yang bobotnya ada di `weights/` otomatis muncul di menu pilihan model.

## Menjalankan di laptop
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy online (Streamlit Community Cloud, gratis)
1. Upload seluruh isi folder ini ke repo GitHub (termasuk folder weights/).
2. Buka share.streamlit.io → Create app → pilih repo, branch `main`, file `app.py`.
3. Advanced settings → Python 3.11 → Deploy.
4. Bagikan link `*.streamlit.app` yang muncul.

## Referensi
- Cai dkk., "Retinexformer: One-stage Retinex-based Transformer for Low-light Image Enhancement," ICCV 2023.
- Wei dkk., "Deep Retinex Decomposition for Low-Light Enhancement," BMVC 2018 (dataset LOL).
