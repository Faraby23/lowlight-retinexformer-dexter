# Aplikasi web Streamlit — Denoising Citra Low-Light dengan Retinexformer (Kelompok Dexter)
import io, os, time
import numpy as np, pandas as pd, altair as alt, streamlit as st, torch, torch.nn.functional as F
from PIL import Image
from model import Retinexformer, RetinexformerNoIG, UNetBaseline, DnCNN, count_params

st.set_page_config(page_title="Low-Light Denoising · Dexter", page_icon="🌙", layout="wide")
torch.set_num_threads(max(1, os.cpu_count() or 1))
MAX_SIDE = 1200  # foto besar diperkecil supaya tetap cepat di CPU server

# nama file bobot di folder weights/  ->  (label, kelas model)
WEIGHTS = {
    "retinexformer.pth": ("Retinexformer (E2)", Retinexformer),
    "retinexformer_noIG.pth": ("Retinexformer tanpa IG (E3)", RetinexformerNoIG),
    "unet_baseline.pth": ("U-Net (E1)", UNetBaseline),
    "dncnn.pth": ("DnCNN", DnCNN),
}
WARNA = {"Input": "#9AA3AF", "U-Net (E1)": "#4C78A8", "Retinexformer tanpa IG (E3)": "#F2B544",
         "Retinexformer (E2)": "#D9480F", "DnCNN": "#6B8E23"}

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

def to_png(arr):
    buf = io.BytesIO(); Image.fromarray(arr).save(buf, format="PNG"); return buf.getvalue()

def bar(df, x, y, color, title, fmt=".2f", height=280):
    base = alt.Chart(df).encode(
        x=alt.X(f"{x}:N", title=None, sort=None, axis=alt.Axis(labelAngle=0, labelLimit=220)),
        y=alt.Y(f"{y}:Q", title=None),
        color=alt.Color(f"{color}:N", scale=alt.Scale(domain=[k for k in WARNA if k in set(df[color])], range=[v for k, v in WARNA.items() if k in set(df[color])]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=[x, color, alt.Tooltip(f"{y}:Q", format=fmt)])
    bars = base.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(xOffset=f"{color}:N")
    text = base.mark_text(dy=-7, fontSize=11).encode(xOffset=f"{color}:N", text=alt.Text(f"{y}:Q", format=fmt))
    return (bars + text).properties(title=title, height=height)

st.title("🌙 Denoising Citra Low-Light dengan Retinexformer")
st.write("Final Project Deep Learning TA 2026/2027 · Kelompok Dexter "
         "(Muhammad Faraby T · Muhammad Hafiz · Yan Syafiq)")

models = load_models()
if not models:
    st.error("Bobot model belum ada. Letakkan retinexformer.pth di folder weights/."); st.stop()

tab_coba, tab_banding, tab_hasil = st.tabs(["🖼️ Coba model", "📊 Bandingkan semua model", "📈 Hasil evaluasi"])
examples = sorted(f for f in os.listdir("examples") if f.lower().endswith((".png", ".jpg", ".jpeg"))) \
    if os.path.isdir("examples") else []

def pilih_gambar(key):
    a, b = st.columns([2, 1])
    up = a.file_uploader("Unggah foto gelap / ber-noise", type=["png", "jpg", "jpeg"], key=f"up_{key}")
    ex = b.selectbox("…atau pakai contoh", ["-"] + examples, key=f"ex_{key}")
    src = up if up is not None else (os.path.join("examples", ex) if ex != "-" else None)
    if src is None: return None
    img = Image.open(src).convert("RGB")
    if max(img.size) > MAX_SIDE: img.thumbnail((MAX_SIDE, MAX_SIDE))
    return np.array(img)

# ---------------- Tab 1: satu model ----------------
with tab_coba:
    name = st.selectbox("Model", list(models))
    st.caption(f"{count_params(models[name]):.2f} juta parameter")
    img = pilih_gambar("coba")
    if img is not None:
        t = time.time()
        with st.spinner("Memproses..."):
            out = enhance(models[name], img)
        c1, c2 = st.columns(2)
        c1.image(img, caption="Input low-light", width="stretch")
        c2.image(out, caption=f"Hasil · {name}", width="stretch")
        st.caption(f"Waktu proses: {(time.time() - t) * 1000:.0f} ms · ukuran {img.shape[1]}×{img.shape[0]} · CPU")
        st.download_button("Unduh hasil", to_png(out), "hasil_enhancement.png", "image/png")

# ---------------- Tab 2: semua model pada satu foto ----------------
with tab_banding:
    st.write("Semua model memproses foto yang sama, lalu hasil, waktu proses, dan kecerahannya dibandingkan.")
    img2 = pilih_gambar("banding")
    if img2 is not None:
        hasil, rows = {}, []
        with st.spinner("Memproses dengan semua model..."):
            for n, m in models.items():
                enhance(m, img2[:64, :64])  # pemanasan supaya waktu adil
                t = time.time(); hasil[n] = enhance(m, img2); ms = (time.time() - t) * 1000
                rows.append(dict(Model=n, **{"Waktu proses (ms)": ms, "Kecerahan rata-rata": hasil[n].mean(),
                                             "Kontras (std)": hasil[n].std(), "Parameter (juta)": count_params(m)}))
        rows.insert(0, dict(Model="Input", **{"Waktu proses (ms)": 0.0, "Kecerahan rata-rata": img2.mean(),
                                              "Kontras (std)": img2.std(), "Parameter (juta)": 0.0}))
        cols = st.columns(len(hasil) + 1)
        cols[0].image(img2, caption="Input", width="stretch")
        for c, (n, o) in zip(cols[1:], hasil.items()):
            c.image(o, caption=n, width="stretch")
        df = pd.DataFrame(rows); df["Kelompok"] = "Foto ini"
        g1, g2, g3 = st.columns(3)
        g1.altair_chart(bar(df[df.Model != "Input"], "Kelompok", "Waktu proses (ms)", "Model", "Waktu proses (ms, CPU server)", ".0f"), width="stretch")
        g2.altair_chart(bar(df, "Kelompok", "Kecerahan rata-rata", "Model", "Kecerahan rata-rata (0–255)", ".1f"), width="stretch")
        g3.altair_chart(bar(df, "Kelompok", "Kontras (std)", "Model", "Kontras (simpangan baku piksel)", ".1f"), width="stretch")
        st.caption("Foto unggahan tidak punya ground truth, jadi PSNR/SSIM/LPIPS tidak bisa dihitung di sini. "
                   "Metrik kualitas resmi ada di tab Hasil evaluasi.")

# ---------------- Tab 3: hasil eksperimen ----------------
with tab_hasil:
    path = "results/tabel_hasil_lengkap.csv"
    if not os.path.exists(path):
        st.info("Letakkan tabel_hasil_lengkap.csv dari Google Drive di folder results/.")
    else:
        df = pd.read_csv(path)
        df.columns = ["Dataset", "Model", "PSNR", "SSIM", "LPIPS", "Param", "Inferensi"]
        ganti = {"Input (tanpa enhancement)": "Input", "U-Net (E1, baseline)": "U-Net (E1)",
                 "Retinexformer tanpa IG (E3, ablation)": "Retinexformer tanpa IG (E3)",
                 "Retinexformer (E2, model utama)": "Retinexformer (E2)", "DnCNN (E1, opsional)": "DnCNN"}
        df["Model"] = df["Model"].replace(ganti)
        df["Dataset"] = df["Dataset"].str.replace(r"\s*\(.*", "", regex=True)
        st.write("Hasil evaluasi pada data uji LOL-v1 (15 citra) dan LOL-v2 Real (100 citra, tanpa training ulang). "
                 "Model dilatih dari nol pada LOL-v1 di GPU T4 Google Colab.")
        a, b, c = st.columns(3)
        a.altair_chart(bar(df, "Dataset", "PSNR", "Model", "PSNR (dB) — makin tinggi makin baik"), width="stretch")
        b.altair_chart(bar(df, "Dataset", "SSIM", "Model", "SSIM — makin tinggi makin baik", ".3f"), width="stretch")
        c.altair_chart(bar(df, "Dataset", "LPIPS", "Model", "LPIPS — makin rendah makin baik", ".3f"), width="stretch")

        st.subheader("Ablation: pengaruh panduan iluminasi (E2 − E3)")
        ab = []
        for d in df.Dataset.unique():
            e2 = df[(df.Dataset == d) & (df.Model == "Retinexformer (E2)")]
            e3 = df[(df.Dataset == d) & (df.Model == "Retinexformer tanpa IG (E3)")]
            e1 = df[(df.Dataset == d) & (df.Model == "U-Net (E1)")]
            if len(e2) and len(e3):
                ab.append({"Dataset": d, "ΔPSNR E2−E3 (dB)": e2.PSNR.iloc[0] - e3.PSNR.iloc[0],
                           "ΔSSIM E2−E3": e2.SSIM.iloc[0] - e3.SSIM.iloc[0],
                           "ΔLPIPS E2−E3 (negatif = lebih baik)": e2.LPIPS.iloc[0] - e3.LPIPS.iloc[0],
                           "ΔPSNR E2−E1 (dB)": e2.PSNR.iloc[0] - e1.PSNR.iloc[0] if len(e1) else np.nan})
        if ab:
            st.dataframe(pd.DataFrame(ab).style.format(precision=4), hide_index=True, width="stretch")

        st.subheader("Kecepatan dan ukuran model")
        sp = df[(df.Inferensi != "-") & (df.Dataset == df.Dataset.iloc[0])].copy()
        sp["Inferensi"] = sp.Inferensi.astype(float); sp["Param"] = sp.Param.astype(float); sp["Kelompok"] = "GPU T4, 600×400"
        k1, k2 = st.columns(2)
        k1.altair_chart(bar(sp, "Kelompok", "Inferensi", "Model", "Waktu inferensi (ms/citra) — makin rendah makin cepat", ".1f"), width="stretch")
        sp["Kelompok"] = "Jumlah parameter"
        k2.altair_chart(bar(sp, "Kelompok", "Param", "Model", "Parameter (juta)", ".2f"), width="stretch")

        with st.expander("Tabel lengkap"):
            st.dataframe(pd.read_csv(path), hide_index=True, width="stretch")

st.divider()
st.caption("Hasil terbaik pada foto yang gelap merata; foto yang sebagian sudah terang berada di luar distribusi data latih. "
           "Source code: github.com/Faraby23/lowlight-retinexformer-dexter")
