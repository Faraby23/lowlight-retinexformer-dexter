# Aplikasi web Streamlit — Denoising Citra Low-Light dengan Retinexformer (Kelompok Dexter)
import gc, io, os, time
import numpy as np, pandas as pd, altair as alt, streamlit as st, torch, torch.nn.functional as F
from PIL import Image
from model import Retinexformer, UNetBaseline, count_params

st.set_page_config(page_title="Low-Light Denoising · Dexter", page_icon="🌙", layout="wide")
torch.set_num_threads(2)
MAX_SIDE = 640   # foto diperkecil ke ±640 px (setara ukuran LOL 600×400) supaya muat di RAM server gratis

# nama file bobot di folder weights/  ->  (label, kelas model)
WEIGHTS = {
    "retinexformer.pth": ("Retinexformer (model utama)", Retinexformer),
    "unet_baseline.pth": ("U-Net (baseline)", UNetBaseline),
}
WARNA = {"Input": "#9AA3AF", "U-Net (baseline)": "#4C78A8", "Retinexformer (model utama)": "#D9480F"}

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

@torch.inference_mode()
def enhance(model, img_uint8, mult=8):
    x = torch.from_numpy(img_uint8).permute(2, 0, 1)[None].float().div(255)
    H, W = x.shape[-2:]
    x = F.pad(x, (0, (mult - W % mult) % mult, 0, (mult - H % mult) % mult), mode="reflect")
    y = model(x)[..., :H, :W].clamp(0, 1)
    out = (y[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    del x, y; gc.collect()
    return out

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

tab_coba, tab_banding, tab_hasil = st.tabs(["🖼️ Coba model", "📊 Bandingkan model", "📈 Hasil evaluasi"])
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
    st.write("Retinexformer dan U-Net memproses foto yang sama, lalu hasil, waktu proses, kecerahan, dan kontrasnya dibandingkan.")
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
    path = "results/tabel_hasil_final.csv"
    if not os.path.exists(path):
        st.info("Letakkan tabel_hasil_final.csv di folder results/.")
    else:
        df_all = pd.read_csv(path)
        st.write("Hasil evaluasi pada data uji yang tidak dipakai saat training. Model dilatih dari nol pada "
                 "LOL-v1 (485 pasang) di GPU T4 Google Colab.")
        st.warning("**Catatan data leakage:** 91 dari 100 ground truth LOL-v2 Real Test identik persis (hash MD5) "
                   "dengan citra latih LOL-v1. Karena itu uji generalisasi yang valid hanya memakai **9 citra LOL-v2 "
                   "yang tidak duplikat**. Hasil 100 citra tidak dipakai untuk menarik kesimpulan.")
        tampil_bocor = st.checkbox("Tampilkan juga hasil LOL-v2 100 citra (bocor) sebagai pembanding", value=False)
        df = df_all if tampil_bocor else df_all[df_all.Status == "valid"]
        df = df.copy()
        df["Dataset"] = df.apply(lambda r: f"LOL-v2 ({r['Jumlah citra']} citra, bocor)" if r.Status == "bocor"
                                 else f"{r.Dataset} ({r['Jumlah citra']} citra)", axis=1)
        a, b, c = st.columns(3)
        a.altair_chart(bar(df, "Dataset", "PSNR", "Model", "PSNR (dB) — makin tinggi makin baik"), width="stretch")
        b.altair_chart(bar(df, "Dataset", "SSIM", "Model", "SSIM — makin tinggi makin baik", ".3f"), width="stretch")
        c.altair_chart(bar(df, "Dataset", "LPIPS", "Model", "LPIPS — makin rendah makin baik", ".3f"), width="stretch")

        st.subheader("Selisih Retinexformer terhadap U-Net")
        sel = []
        for d in df.Dataset.unique():
            rf = df[(df.Dataset == d) & (df.Model == "Retinexformer (model utama)")]
            un = df[(df.Dataset == d) & (df.Model == "U-Net (baseline)")]
            if len(rf) and len(un):
                sel.append({"Dataset": d, "ΔPSNR (dB)": rf.PSNR.iloc[0] - un.PSNR.iloc[0],
                            "ΔSSIM": rf.SSIM.iloc[0] - un.SSIM.iloc[0],
                            "ΔLPIPS (negatif = lebih baik)": rf.LPIPS.iloc[0] - un.LPIPS.iloc[0]})
        st.dataframe(pd.DataFrame(sel).style.format(precision=4), hide_index=True, width="stretch")
        st.caption("Pada 9 citra LOL-v2 yang bersih, Retinexformer tetap unggul, tetapi selisihnya kecil (+0,86 dB) "
                   "dan jumlah citranya sedikit, sehingga bukti generalisasinya masih lemah.")

        st.subheader("Kecepatan dan ukuran model")
        sp = df_all[(df_all.Dataset == "LOL-v1") & df_all.Inferensi.notna()].copy()
        sp["Kelompok"] = "GPU T4, 600×400"
        k1, k2 = st.columns(2)
        k1.altair_chart(bar(sp, "Kelompok", "Inferensi", "Model", "Waktu inferensi (ms/citra) — makin rendah makin cepat", ".1f"), width="stretch")
        sp["Kelompok"] = "Jumlah parameter"
        k2.altair_chart(bar(sp, "Kelompok", "Param", "Model", "Parameter (juta)", ".2f"), width="stretch")

        with st.expander("Tabel lengkap"):
            st.dataframe(df_all, hide_index=True, width="stretch")

st.divider()
st.caption("Hasil terbaik pada foto yang gelap merata; foto yang sebagian sudah terang berada di luar distribusi data latih. "
           "Source code: github.com/Faraby23/lowlight-retinexformer-dexter")
