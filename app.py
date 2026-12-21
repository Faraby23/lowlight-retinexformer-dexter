# Aplikasi web Streamlit — Denoising Citra Low-Light dengan Retinexformer (Kelompok Dexter)
import io, os, time
import numpy as np, streamlit as st, torch, torch.nn.functional as F
from PIL import Image
from model import Retinexformer, RetinexformerNoIG, UNetBaseline, DnCNN, count_params

st.set_page_config(page_title="Low-Light Denoising · Dexter", page_icon="🌙", layout="wide")
torch.set_num_threads(max(1, os.cpu_count() or 1))
MAX_SIDE = 1200  # foto besar diperkecil supaya tetap cepat di CPU server

# nama file bobot di folder weights/  ->  (label di menu, kelas model)
WEIGHTS = {
    "retinexformer.pth": ("Retinexformer (model utama)", Retinexformer),
    "retinexformer_noIG.pth": ("Retinexformer tanpa panduan iluminasi (ablation)", RetinexformerNoIG),
    "unet_baseline.pth": ("U-Net (baseline)", UNetBaseline),
    "dncnn.pth": ("DnCNN (baseline)", DnCNN),
}

@st.cache_resource
def load_models():
    models = {}
    for fname, (label, cls) in WEIGHTS.items():
        path = os.path.join("weights", fname)
        if os.path.exists(path):
            m = cls()
            m.load_state_dict(torch.load(path, map_location="cpu"))
            models[label] = m.eval()
    return models

@torch.no_grad()
def enhance(model, img_uint8, mult=8):
    x = torch.from_numpy(img_uint8).permute(2, 0, 1)[None].float().div(255)
    H, W = x.shape[-2:]
    x = F.pad(x, (0, (mult - W % mult) % mult, 0, (mult - H % mult) % mult), mode="reflect")
    y = model(x)[..., :H, :W].clamp(0, 1)
    return (y[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)

st.title("🌙 Denoising Citra Low-Light dengan Retinexformer")
st.write("Unggah foto yang gelap dan ber-noise. Model akan menerangkan dan membersihkan noise-nya. "
         "Final Project Deep Learning TA 2026/2027 · Kelompok Dexter (Muhammad Faraby T · Muhammad Hafiz · Yan Syafiq)")

models = load_models()
if not models:
    st.error("Bobot model belum ada. Letakkan retinexformer.pth di folder weights/."); st.stop()

col_a, col_b = st.columns([2, 1])
with col_a:
    up = st.file_uploader("Unggah foto gelap / ber-noise", type=["png", "jpg", "jpeg"])
with col_b:
    name = st.selectbox("Model", list(models))
    st.caption(f"{count_params(models[name]):.2f} juta parameter")
    examples = sorted(f for f in os.listdir("examples") if f.lower().endswith((".png", ".jpg", ".jpeg"))) if os.path.isdir("examples") else []
    ex = st.selectbox("…atau pakai contoh", ["-"] + examples)

src = up if up is not None else (os.path.join("examples", ex) if ex != "-" else None)
if src is not None:
    img = Image.open(src).convert("RGB")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE))
    img = np.array(img)
    t = time.time()
    with st.spinner("Memproses..."):
        out = enhance(models[name], img)
    c1, c2 = st.columns(2)
    c1.image(img, caption="Input low-light", width="stretch")
    c2.image(out, caption=f"Hasil · {name}", width="stretch")
    st.caption(f"Waktu proses: {(time.time() - t) * 1000:.0f} ms · ukuran {img.shape[1]}×{img.shape[0]} · CPU")
    buf = io.BytesIO(); Image.fromarray(out).save(buf, format="PNG")
    st.download_button("Unduh hasil", buf.getvalue(), "hasil_enhancement.png", "image/png")

st.divider()
st.caption("Model dilatih dari nol pada dataset LOL-v1 (485 pasang latih). Hasil terbaik pada foto yang gelap merata; "
           "foto yang sebagian sudah terang berada di luar distribusi data latih.")
