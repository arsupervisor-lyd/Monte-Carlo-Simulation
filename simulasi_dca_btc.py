"""
Simulasi DCA Bitcoin - Monte Carlo
==================================

Menabung rupiah dalam jumlah tetap tiap bulan ke Bitcoin, dengan:
  - pertumbuhan harga BTC (CAGR dalam USD) yang bergejolak,
  - "jackpot" berkala, misalnya bull run tiap 4 tahun, dalam dua versi:
      permanen      : kenaikannya tidak pernah hilang lagi,
      siklus        : naik, lalu crash, lalu pulih ke garis tren,
  - kurs USD/IDR yang ikut acak dan cenderung melemah,
  - inflasi untuk menghitung nilai riil.

Cara pakai
----------
  1. Install sekali     : pip install numpy pandas streamlit plotly
  2. Aplikasi + grafik  : streamlit run simulasi_dca_btc.py
  3. Tabel di terminal  : python simulasi_dca_btc.py   (cukup numpy + pandas)

Ubah angka default di kelas `Parameter` di bawah, atau geser slider di
aplikasi. Semua skenario memakai undian acak yang sama, jadi perbedaan
antar-skenario murni berasal dari asumsinya.

Ini alat hitung, bukan saran investasi: hasilnya hanya konsekuensi
aritmetika dari asumsi yang dimasukkan.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date

import numpy as np
import pandas as pd


# =============================================================================
#  PARAMETER  -  ubah angka di sini
# =============================================================================
@dataclass(frozen=True)
class Parameter:
    # --- Setoran -------------------------------------------------------------
    setoran_bulanan: float = 2_500_000     # rupiah, dibeli di awal setiap bulan
    lama_setor_tahun: int = 10             # berapa tahun terus menyetor
    horizon_tahun: int = 10                # total lama simulasi (>= lama setor)

    # --- Bitcoin (harga dalam USD) -------------------------------------------
    cagr_list: tuple = (0.10, 0.15, 0.20)  # CAGR median per tahun, boleh 1-6 nilai
    volatilitas_btc: float = 0.45          # volatilitas tahunan (2026: ~42-47%)

    # --- Jackpot (bull run berkala) ------------------------------------------
    jackpot_kenaikan: float = 1.00         # 1.00 = +100% selama satu bull run
    jackpot_durasi_bulan: int = 12         # lama bull run
    jackpot_pertama_bulan: int = 23        # bulan ke- bull run pertama dimulai (0 = bulan ini)
    jackpot_interval_bulan: int = 48       # jarak antar-jackpot (48 = tiap 4 tahun)
    crash_turun: float = 0.75              # skenario siklus: turun 75% dari puncak
    crash_durasi_bulan: int = 12           # lama crash
    pulih_durasi_bulan: int = 12           # lama pulih kembali ke garis tren

    # --- Kurs USD/IDR --------------------------------------------------------
    kurs_awal: float = 18_250              # kurs tengah BI, 17 Nov 2026
    pelemahan_rupiah: float = 0.036        # rata-rata pelemahan per tahun (2006-2026)
    volatilitas_kurs: float = 0.105        # volatilitas tahunan kurs (2000-2023)
    pelemahan_pembanding: tuple = (0.025, 0.0705)  # garis pembanding di grafik kurs

    # --- Lainnya -------------------------------------------------------------
    inflasi: float = 0.07                  # untuk menghitung nilai riil
    jumlah_jalur: int = 20_000             # jumlah jalur Monte Carlo
    seed: int = 20261126                   # ganti untuk undian acak yang lain


# Urutan di sini = urutan di tabel dan grafik.
SKENARIO = {
    "tanpa_kurs": "Tanpa pelemahan rupiah",
    "dasar":      "Dasar (rupiah melemah)",
    "siklus":     "Jackpot lalu crash",
    "permanen":   "Jackpot permanen",
}
WARNA = {
    "tanpa_kurs": "#9a9890",
    "dasar":      "#2a78d6",
    "siklus":     "#1baf7a",
    "permanen":   "#eb6834",
    "setoran":    "#5f5e5a",
}
PERSENTIL = (5, 25, 50, 75, 95)
NAMA_BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun",
              "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]


# =============================================================================
#  FORMAT ANGKA  (gaya Indonesia: 1.234,5)
# =============================================================================
def _id(s: str) -> str:
    return s.replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def rupiah(x: float) -> str:
    """916 jt, 2,41 M, 1,20 T."""
    a = abs(x)
    for batas, akhiran, desimal in ((1e12, " T", 2), (1e9, " M", 2),
                                    (1e6, " jt", 0), (1e3, " rb", 0)):
        if a >= batas:
            v = x / batas
            if desimal == 0 and a < 100 * batas and abs(v - round(v)) >= 0.05:
                desimal = 1
            return _id(f"{v:,.{desimal}f}") + akhiran
    return _id(f"{x:,.0f}")


def persen(x: float, desimal: int = 1) -> str:
    return _id(f"{x * 100:.{desimal}f}") + "%"


def label_cagr(g: float) -> str:
    return persen(g, 0 if abs(g * 100 - round(g * 100)) < 1e-9 else 1)


def nama_bulan(i: int, mulai: date | None = None) -> str:
    """Bulan ke-i (0 = bulan ini) sebagai 'Okt 2028'."""
    mulai = mulai or date.today()
    tahun, bulan = divmod(mulai.month - 1 + i, 12)
    return f"{NAMA_BULAN[bulan]} {mulai.year + tahun}"


# =============================================================================
#  MESIN SIMULASI
# =============================================================================
def periksa(p: Parameter) -> list[str]:
    """Daftar masalah pada parameter; kosong berarti aman."""
    m = []
    if p.setoran_bulanan <= 0:
        m.append("Setoran per bulan harus lebih dari 0.")
    if p.lama_setor_tahun < 1:
        m.append("Lama setor minimal 1 tahun.")
    if p.horizon_tahun < p.lama_setor_tahun:
        m.append("Horizon harus sama dengan atau lebih panjang dari lama setor.")
    if not p.cagr_list or len(p.cagr_list) > 6:
        m.append("Isi 1 sampai 6 nilai CAGR.")
    if any(g <= -1 for g in p.cagr_list):
        m.append("CAGR harus lebih besar dari -100%.")
    if p.volatilitas_btc < 0 or p.volatilitas_kurs < 0:
        m.append("Volatilitas tidak boleh negatif.")
    if p.jackpot_kenaikan <= -1:
        m.append("Kenaikan jackpot harus lebih besar dari -100%.")
    if not 0 <= p.crash_turun < 1:
        m.append("Crash harus antara 0% dan di bawah 100%.")
    if min(p.jackpot_durasi_bulan, p.jackpot_interval_bulan,
           p.crash_durasi_bulan, p.pulih_durasi_bulan) < 1:
        m.append("Semua durasi dan interval jackpot minimal 1 bulan.")
    if p.jackpot_pertama_bulan < 0:
        m.append("Bulan jackpot pertama tidak boleh negatif.")
    if p.kurs_awal <= 0:
        m.append("Kurs awal harus lebih dari 0.")
    if p.pelemahan_rupiah <= -1 or p.inflasi <= -1:
        m.append("Pelemahan rupiah dan inflasi harus lebih besar dari -100%.")
    if p.jumlah_jalur < 100:
        m.append("Jumlah jalur minimal 100.")
    return m


def jadwal_jackpot(p: Parameter, bulan_total: int) -> list[int]:
    """Bulan mulai setiap bull run yang SELESAI di dalam horizon.

    Bull run yang belum selesai di akhir horizon tidak dihitung (konservatif).
    """
    mulai, jadwal = p.jackpot_pertama_bulan, []
    while mulai + p.jackpot_durasi_bulan <= bulan_total:
        jadwal.append(mulai)
        mulai += p.jackpot_interval_bulan
    return jadwal


def overlay_jackpot(p: Parameter, versi: str, bulan_total: int) -> np.ndarray:
    """Tambahan log-return per bulan dari jackpot.

    versi = "tanpa", "permanen", atau "siklus".
    Pada "siklus", kenaikan x crash x pemulihan = 1, jadi harga kembali ke tren.
    """
    o = np.zeros(bulan_total)
    if versi not in ("permanen", "siklus"):
        return o
    naik = np.log1p(p.jackpot_kenaikan)
    turun = np.log1p(-p.crash_turun)
    pulih = -(naik + turun)                  # sisa log-return agar kembali ke tren
    for a in jadwal_jackpot(p, bulan_total):
        b = a + p.jackpot_durasi_bulan
        o[a:b] += naik / p.jackpot_durasi_bulan
        if versi == "siklus":
            c = b + p.crash_durasi_bulan
            o[b:c] += turun / p.crash_durasi_bulan
            o[c:c + p.pulih_durasi_bulan] += pulih / p.pulih_durasi_bulan
    return o


def undian(p: Parameter) -> tuple[np.ndarray, np.ndarray]:
    """Bilangan acak normal standar untuk BTC dan kurs, bentuk (jalur, bulan)."""
    rng = np.random.default_rng(p.seed)
    bulan = 12 * p.horizon_tahun
    return (rng.standard_normal((p.jumlah_jalur, bulan)),
            rng.standard_normal((p.jumlah_jalur, bulan)))


def nilai_portofolio(p: Parameter, cagr: float, skenario: str,
                     z_btc: np.ndarray, z_kurs: np.ndarray):
    """Nilai portofolio (rupiah) setiap jalur di setiap bulan, plus kursnya.

    Keluaran: (nilai, kurs), masing-masing berbentuk (jalur, bulan + 1).
    Kolom 0 = hari ini (setelah setoran pertama), kolom terakhir = akhir horizon.
    """
    n, bulan_total = z_btc.shape
    bulan_setor = min(12 * p.lama_setor_tahun, bulan_total)
    satu = np.ones((n, 1))

    # Harga BTC dalam USD (indeks, mulai 1). Drift log = ln(1+CAGR)/12,
    # sehingga pertumbuhan majemuk MEDIAN per jalur sama dengan CAGR.
    mu = np.log1p(cagr) / 12
    s = p.volatilitas_btc / np.sqrt(12)
    versi = skenario if skenario in ("permanen", "siklus") else "tanpa"
    log_ret = mu + s * z_btc + overlay_jackpot(p, versi, bulan_total)
    btc = np.hstack([satu, np.exp(np.cumsum(log_ret, axis=1))])

    # Kurs rupiah per USD.
    if skenario == "tanpa_kurs":
        kurs = np.full((n, bulan_total + 1), float(p.kurs_awal))
    else:
        mf = np.log1p(p.pelemahan_rupiah) / 12
        sf = p.volatilitas_kurs / np.sqrt(12)
        kurs = p.kurs_awal * np.hstack(
            [satu, np.exp(np.cumsum(mf + sf * z_kurs, axis=1))])

    harga_idr = btc * kurs
    unit = np.cumsum(p.setoran_bulanan / harga_idr[:, :bulan_setor], axis=1)
    unit = np.hstack(
        [unit, np.repeat(unit[:, -1:], bulan_total + 1 - bulan_setor, axis=1)])
    return unit * harga_idr, kurs


def jalankan(p: Parameter) -> dict:
    """Jalankan semua CAGR x skenario. Kembalikan tabel ringkasan dan data grafik."""
    masalah = periksa(p)
    if masalah:
        raise ValueError(" ".join(masalah))

    bulan_total = 12 * p.horizon_tahun
    bulan_setor = min(12 * p.lama_setor_tahun, bulan_total)
    total_setor = p.setoran_bulanan * bulan_setor
    # Setoran yang dinaikkan inflasi dari tanggal bayar ke akhir horizon:
    # di bawah angka ini, daya beli uangmu berkurang.
    setor_riil = sum(p.setoran_bulanan * (1 + p.inflasi) ** ((bulan_total - t) / 12)
                     for t in range(bulan_setor))
    pembagi_inflasi = (1 + p.inflasi) ** p.horizon_tahun

    z_btc, z_kurs = undian(p)
    nol = np.zeros((1, bulan_total))
    baris, corong, kurs_dasar = [], {}, None

    for g in p.cagr_list:
        for sk in SKENARIO:
            nilai, kurs = nilai_portofolio(p, g, sk, z_btc, z_kurs)
            akhir = nilai[:, -1]
            q = np.percentile(akhir, PERSENTIL)
            mulus = nilai_portofolio(p, g, sk, nol, nol)[0][0, -1]
            baris.append({
                "cagr": g, "skenario": sk, "nama": SKENARIO[sk],
                "mulus": mulus,
                "p5": q[0], "p25": q[1], "median": q[2], "p75": q[3], "p95": q[4],
                "rata2": akhir.mean(),
                "peluang_rugi": (akhir < total_setor).mean(),
                "peluang_kalah_inflasi": (akhir < setor_riil).mean(),
                "median_riil": q[2] / pembagi_inflasi,
            })
            corong[(g, sk)] = np.percentile(nilai, PERSENTIL, axis=0)
            if sk == "dasar" and kurs_dasar is None:
                kurs_dasar = kurs[:, ::12].copy()
            del nilai, kurs

    tahun = np.arange(p.horizon_tahun + 1)
    kq = np.percentile(kurs_dasar, (5, 50, 95), axis=0)
    kurs_df = pd.DataFrame({
        "tahun": tahun, "p5": kq[0], "median": kq[1], "p95": kq[2],
        "tren": p.kurs_awal * (1 + p.pelemahan_rupiah) ** tahun,
    })
    for r in p.pelemahan_pembanding:
        kurs_df[f"pembanding_{r}"] = p.kurs_awal * (1 + r) ** tahun

    return {
        "ringkasan": pd.DataFrame(baris), "corong": corong, "kurs": kurs_df,
        "total_setor": total_setor, "setor_riil": setor_riil,
        "pembagi_inflasi": pembagi_inflasi,
        "bulan_total": bulan_total, "bulan_setor": bulan_setor,
        "jadwal_jackpot": jadwal_jackpot(p, bulan_total),
    }


def cagr_efektif_permanen(p: Parameter, cagr: float) -> float:
    """CAGR BTC per tahun yang tersirat oleh skenario jackpot permanen."""
    n = len(jadwal_jackpot(p, 12 * p.horizon_tahun))
    return (1 + cagr) * (1 + p.jackpot_kenaikan) ** (n / p.horizon_tahun) - 1


# =============================================================================
#  MODE TERMINAL:  python simulasi_dca_btc.py
# =============================================================================
def cli(p: Parameter = Parameter()) -> None:
    h = jalankan(p)
    r = h["ringkasan"]
    jadwal = h["jadwal_jackpot"]
    print(f"\nSimulasi DCA Bitcoin - {p.jumlah_jalur:,} jalur".replace(",", "."))
    print(f"Setoran {rupiah(p.setoran_bulanan)}/bulan x {h['bulan_setor']} bulan "
          f"= {rupiah(h['total_setor'])} | horizon {p.horizon_tahun} tahun")
    print(f"Impas inflasi {persen(p.inflasi)}/th: {rupiah(h['setor_riil'])} | "
          f"kurs awal Rp {_id(f'{p.kurs_awal:,.0f}')}, melemah {persen(p.pelemahan_rupiah)}/th")
    if jadwal:
        print(f"Jackpot +{persen(p.jackpot_kenaikan, 0)}: "
              + ", ".join(nama_bulan(a) for a in jadwal))
    else:
        print("Jackpot: tidak ada yang selesai di dalam horizon")

    kolom = ("Skenario", "Mulus", "P5", "Median", "P95", "Rata-rata",
             "Kalah infl.", "Median riil")
    lebar = (24, 9, 9, 9, 10, 11, 13, 13)
    for g in p.cagr_list:
        print(f"\nCAGR {label_cagr(g)}")
        print("  " + "".join(k.ljust(w) if i == 0 else k.rjust(w)
                             for i, (k, w) in enumerate(zip(kolom, lebar))))
        for _, b in r[r.cagr == g].iterrows():
            isi = (b.nama, rupiah(b.mulus), rupiah(b.p5), rupiah(b["median"]),
                   rupiah(b.p95), rupiah(b.rata2), persen(b.peluang_kalah_inflasi),
                   rupiah(b.median_riil))
            print("  " + "".join(v.ljust(w) if i == 0 else v.rjust(w)
                                 for i, (v, w) in enumerate(zip(isi, lebar))))

    print("\nKurs USD/IDR (rupiah per USD)")
    print("  Tahun        P5    Median       P95      Tren")
    awal = date.today().year
    for _, k in h["kurs"].iterrows():
        print(f"  {awal + int(k.tahun):>5}" + "".join(
            f"{_id(f'{k[c]:,.0f}'):>10}" for c in ("p5", "median", "p95", "tren")))
    print("\nIni alat hitung, bukan saran investasi.\n")


# =============================================================================
#  MODE APLIKASI:  streamlit run simulasi_dca_btc.py
# =============================================================================
def app() -> None:
    import plotly.graph_objects as go
    import streamlit as st

    st.set_page_config(page_title="Simulasi DCA Bitcoin", layout="wide")
    d = Parameter()
    sb = st.sidebar
    sb.header("Parameter")

    with sb.expander("Setoran", expanded=True):
        setoran = st.number_input("Setoran per bulan (Rp)", min_value=100_000,
                                  max_value=1_000_000_000,
                                  value=int(d.setoran_bulanan), step=100_000)
        lama = st.slider("Lama menyetor (tahun)", 1, 30, d.lama_setor_tahun)
        horizon = st.slider("Horizon total (tahun)", 1, 40, d.horizon_tahun)
        if horizon < lama:
            st.warning(f"Horizon dinaikkan ke {lama} tahun agar sama dengan lama setor.")
            horizon = lama

    with sb.expander("Bitcoin", expanded=True):
        cagr_txt = st.text_input(
            "CAGR median BTC per tahun (%)",
            ", ".join(f"{g * 100:g}" for g in d.cagr_list),
            help="Pisahkan dengan koma; desimal pakai titik, misalnya 10, 12.5, 20. "
                 "Ini pertumbuhan harga BTC dalam USD.")
        vol = st.slider("Volatilitas BTC per tahun (%)", 0, 120,
                        int(round(d.volatilitas_btc * 100)))

    with sb.expander("Jackpot"):
        jk = st.slider("Kenaikan per jackpot (%)", 0, 500,
                       int(round(d.jackpot_kenaikan * 100)), step=10)
        jd = st.slider("Lama bull run (bulan)", 1, 36, d.jackpot_durasi_bulan)
        jp = st.slider("Bull run pertama mulai bulan ke-", 0, 120,
                       d.jackpot_pertama_bulan,
                       help="0 = bulan ini. 23 = sekitar Okt 2028, "
                            "enam bulan setelah halving April 2028.")
        ji = st.slider("Jarak antar-jackpot (bulan)", 6, 120, d.jackpot_interval_bulan)
        ct = st.slider("Skenario crash: turun dari puncak (%)", 0, 95,
                       int(round(d.crash_turun * 100)))
        cd = st.slider("Lama crash (bulan)", 1, 36, d.crash_durasi_bulan)
        pl = st.slider("Lama pulih ke tren (bulan)", 1, 36, d.pulih_durasi_bulan)

    with sb.expander("Kurs USD/IDR"):
        k0 = st.number_input("Kurs awal (Rp per USD)", min_value=1_000,
                             max_value=200_000, value=int(d.kurs_awal), step=50)
        kp = st.slider("Pelemahan rupiah per tahun (%)", -5.0, 15.0,
                       d.pelemahan_rupiah * 100, step=0.1,
                       help="Negatif berarti rupiah menguat.")
        kv = st.slider("Volatilitas kurs per tahun (%)", 0.0, 40.0,
                       d.volatilitas_kurs * 100, step=0.5)

    with sb.expander("Lainnya"):
        inf = st.slider("Inflasi per tahun (%)", 0.0, 20.0, d.inflasi * 100, step=0.5)
        nj = st.select_slider("Jumlah jalur", options=[1_000, 5_000, 10_000, 20_000, 50_000],
                              value=d.jumlah_jalur)
        seed = st.number_input("Seed acak", min_value=0, max_value=2**31 - 1,
                               value=d.seed, step=1,
                               help="Ganti angka ini untuk melihat undian acak yang lain.")

    try:
        cagr = tuple(sorted({round(float(x.strip()) / 100, 6)
                             for x in cagr_txt.split(",") if x.strip()}))
    except ValueError:
        st.error("CAGR tidak terbaca. Tulis angka dipisah koma, misalnya 10, 15, 20.")
        st.stop()

    p = replace(d, setoran_bulanan=float(setoran), lama_setor_tahun=lama,
                horizon_tahun=horizon, cagr_list=cagr, volatilitas_btc=vol / 100,
                jackpot_kenaikan=jk / 100, jackpot_durasi_bulan=jd,
                jackpot_pertama_bulan=jp, jackpot_interval_bulan=ji,
                crash_turun=ct / 100, crash_durasi_bulan=cd, pulih_durasi_bulan=pl,
                kurs_awal=float(k0), pelemahan_rupiah=kp / 100,
                volatilitas_kurs=kv / 100, inflasi=inf / 100,
                jumlah_jalur=int(nj), seed=int(seed))
    masalah = periksa(p)
    if masalah:
        for m in masalah:
            st.error(m)
        st.stop()

    # Batas aman memori (jalur x bulan). 6 juta sel ~ 620 MB puncak,
    # cukup untuk Streamlit Community Cloud. Naikkan kalau dijalankan di komputer sendiri.
    BATAS_SEL = 6_000_000
    bulan_total = 12 * p.horizon_tahun
    if p.jumlah_jalur * bulan_total > BATAS_SEL:
        aman = max(1_000, BATAS_SEL // bulan_total // 1_000 * 1_000)
        st.info(f"Jumlah jalur diturunkan ke {_id(f'{aman:,}')} agar memori cukup "
                f"untuk horizon {p.horizon_tahun} tahun.")
        p = replace(p, jumlah_jalur=aman)

    @st.cache_data(show_spinner="Menjalankan simulasi...", max_entries=8)
    def hitung(param: Parameter) -> dict:
        return jalankan(param)

    h = hitung(p)
    r = h["ringkasan"]
    awal = date.today().year

    def tampil(fig, tinggi: int = 400) -> None:
        fig.update_layout(height=tinggi, separators=",.",
                          margin=dict(l=10, r=10, t=30, b=10),
                          legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                          hoverlabel=dict(namelength=-1))
        try:
            st.plotly_chart(fig, use_container_width=True)
        except Exception:
            st.plotly_chart(fig, width="stretch")

    # --- Judul & ringkasan ---------------------------------------------------
    st.title("Simulasi DCA Bitcoin")
    jadwal = h["jadwal_jackpot"]
    teks_jp = (", ".join(nama_bulan(a) for a in jadwal) if jadwal
               else "tidak ada yang selesai di dalam horizon")
    st.caption(f"{rupiah(p.setoran_bulanan)}/bulan selama {p.lama_setor_tahun} tahun, "
               f"horizon {p.horizon_tahun} tahun, {_id(f'{p.jumlah_jalur:,}')} jalur. "
               f"Jackpot +{persen(p.jackpot_kenaikan, 0)}: {teks_jp}.")

    g_pilih = st.selectbox("CAGR untuk ringkasan, rentang, dan perjalanan",
                           p.cagr_list, index=len(p.cagr_list) // 2,
                           format_func=label_cagr)
    sub = r[r.cagr == g_pilih].set_index("skenario").loc[list(SKENARIO)]

    c = st.columns(5)
    c[0].metric("Total disetor", rupiah(h["total_setor"]))
    c[1].metric("Impas inflasi", rupiah(h["setor_riil"]),
                help="Setoran yang dinaikkan inflasi sampai akhir horizon.")
    c[2].metric("Median dasar", rupiah(sub.loc["dasar", "median"]))
    c[3].metric("Median jackpot permanen", rupiah(sub.loc["permanen", "median"]))
    c[4].metric("Peluang kalah inflasi (dasar)",
                persen(sub.loc["dasar", "peluang_kalah_inflasi"]))

    kiri, kanan = st.columns(2)

    # --- 1. Median nilai akhir -----------------------------------------------
    with kiri:
        st.subheader("Median nilai akhir")
        fig = go.Figure()
        x = [f"CAGR {label_cagr(g)}" for g in p.cagr_list]
        for sk, nama in SKENARIO.items():
            dd = r[r.skenario == sk]
            fig.add_bar(x=x, y=dd["median"] / 1e6, name=nama, marker_color=WARNA[sk],
                        customdata=[rupiah(v) for v in dd["median"]],
                        hovertemplate="%{x}: %{customdata}<extra>%{fullData.name}</extra>")
        fig.add_hline(y=h["setor_riil"] / 1e6, line_dash="dash", line_color="#898781",
                      annotation_text=f"impas inflasi {rupiah(h['setor_riil'])}",
                      annotation_position="top left")
        fig.update_layout(barmode="group", yaxis_title="juta Rp",
                          yaxis_tickformat=",.0f")
        tampil(fig)

    # --- 2. Rentang hasil (skala log) ----------------------------------------
    with kanan:
        st.subheader(f"Rentang hasil, CAGR {label_cagr(g_pilih)}")
        L = np.log10
        nama = [SKENARIO[s] for s in sub.index]
        fig = go.Figure()
        fig.add_bar(y=nama, x=L(sub.p95) - L(sub.p5), base=L(sub.p5), orientation="h",
                    marker_color="rgba(42,120,214,0.22)", name="90% jalur (P5-P95)",
                    width=0.55,
                    customdata=[f"{rupiah(a)} sampai {rupiah(b)}"
                                for a, b in zip(sub.p5, sub.p95)],
                    hovertemplate="%{y}<br>P5-P95: %{customdata}<extra></extra>")
        fig.add_bar(y=nama, x=L(sub.p75) - L(sub.p25), base=L(sub.p25), orientation="h",
                    marker_color="rgba(42,120,214,0.55)", name="50% tengah (P25-P75)",
                    width=0.55,
                    customdata=[f"{rupiah(a)} sampai {rupiah(b)}"
                                for a, b in zip(sub.p25, sub.p75)],
                    hovertemplate="%{y}<br>P25-P75: %{customdata}<extra></extra>")
        fig.add_scatter(y=nama, x=L(sub["median"]), mode="markers", name="Median",
                        marker=dict(symbol="line-ns-open", size=22, color="#0c447c",
                                    line=dict(width=3, color="#0c447c")),
                        customdata=[rupiah(v) for v in sub["median"]],
                        hovertemplate="%{y}<br>Median: %{customdata}<extra></extra>")
        fig.add_vline(x=L(h["setor_riil"]), line_dash="dash", line_color="#898781",
                      annotation_text="impas inflasi", annotation_position="top")
        lo, hi = sub.p5.min() / 1.4, sub.p95.max() * 1.4
        ticks = [v for v in (1e6, 2e6, 5e6, 1e7, 2e7, 5e7, 1e8, 2e8, 5e8, 1e9,
                             2e9, 5e9, 1e10, 2e10, 5e10, 1e11, 2e11, 5e11, 1e12)
                 if lo <= v <= hi]
        fig.update_xaxes(tickvals=[L(t) for t in ticks], ticktext=[rupiah(t) for t in ticks],
                         range=[L(lo), L(hi)], title="nilai akhir, skala log")
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(barmode="overlay")
        tampil(fig)

    kiri, kanan = st.columns(2)

    # --- 3. Peluang kalah inflasi --------------------------------------------
    with kiri:
        st.subheader("Peluang kalah inflasi")
        fig = go.Figure()
        for sk, nama in SKENARIO.items():
            dd = r[r.skenario == sk]
            fig.add_bar(x=x, y=dd["peluang_kalah_inflasi"] * 100, name=nama,
                        marker_color=WARNA[sk],
                        customdata=[persen(v) for v in dd["peluang_kalah_inflasi"]],
                        hovertemplate="%{x}: %{customdata}<extra>%{fullData.name}</extra>")
        fig.update_layout(barmode="group", yaxis_title="% jalur",
                          yaxis_ticksuffix="%", yaxis_rangemode="tozero")
        tampil(fig)

    # --- 4. Proyeksi kurs ----------------------------------------------------
    with kanan:
        st.subheader("Proyeksi kurs USD/IDR")
        k = h["kurs"]
        thn = awal + k.tahun
        fig = go.Figure()
        fig.add_scatter(x=thn, y=k.p95, mode="lines", line=dict(width=0),
                        showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=thn, y=k.p5, mode="lines", line=dict(width=0),
                        fill="tonexty", fillcolor="rgba(42,120,214,0.18)",
                        name="90% jalur Monte Carlo", hoverinfo="skip")
        fig.add_scatter(x=thn, y=k.p95, mode="lines", line=dict(width=0),
                        name="Batas atas 90%", showlegend=False,
                        hovertemplate="Batas atas 90%: Rp %{y:,.0f}<extra></extra>")
        fig.add_scatter(x=thn, y=k.p5, mode="lines", line=dict(width=0),
                        name="Batas bawah 90%", showlegend=False,
                        hovertemplate="Batas bawah 90%: Rp %{y:,.0f}<extra></extra>")
        for i, rr in enumerate(p.pelemahan_pembanding):
            fig.add_scatter(x=thn, y=k[f"pembanding_{rr}"], mode="lines",
                            name=f"Pembanding {persen(rr)}/th",
                            line=dict(color="#898781", width=1.5,
                                      dash="dot" if i == 0 else "dash"),
                            hovertemplate=f"{persen(rr)}/th: Rp %{{y:,.0f}}<extra></extra>")
        fig.add_scatter(x=thn, y=k.tren, mode="lines",
                        name=f"Tren {persen(p.pelemahan_rupiah)}/th",
                        line=dict(color=WARNA["dasar"], width=2.5),
                        hovertemplate="Tren: Rp %{y:,.0f}<extra></extra>")
        fig.update_layout(hovermode="x unified", yaxis_title="Rp per USD",
                          yaxis_tickformat=",.0f")
        fig.update_xaxes(dtick=1 if p.horizon_tahun <= 12 else 2)
        tampil(fig)

    kiri, kanan = st.columns(2)
    bulan = np.arange(h["bulan_total"] + 1)
    setor_kum = p.setoran_bulanan * np.minimum(bulan + 1, h["bulan_setor"])

    # --- 5. Perjalanan median ------------------------------------------------
    with kiri:
        st.subheader(f"Perjalanan median, CAGR {label_cagr(g_pilih)}")
        fig = go.Figure()
        for sk in ("permanen", "siklus", "dasar", "tanpa_kurs"):
            fig.add_scatter(x=bulan / 12, y=h["corong"][(g_pilih, sk)][2] / 1e6,
                            mode="lines", name=SKENARIO[sk],
                            line=dict(color=WARNA[sk], width=2),
                            hovertemplate="%{y:,.0f} jt<extra>%{fullData.name}</extra>")
        fig.add_scatter(x=bulan / 12, y=setor_kum / 1e6, mode="lines", name="Total disetor",
                        line=dict(color=WARNA["setoran"], width=1.5, dash="dash"),
                        hovertemplate="%{y:,.0f} jt<extra>Total disetor</extra>")
        fig.update_layout(hovermode="x unified", xaxis_title="tahun ke-",
                          yaxis_title="juta Rp", yaxis_tickformat=",.0f")
        tampil(fig)

    # --- 6. Corong satu skenario ---------------------------------------------
    with kanan:
        sk_pilih = st.selectbox("Corong untuk skenario", list(SKENARIO),
                                index=list(SKENARIO).index("siklus"),
                                format_func=SKENARIO.get)
        q = h["corong"][(g_pilih, sk_pilih)] / 1e6
        t = bulan / 12
        fig = go.Figure()
        fig.add_scatter(x=t, y=q[4], mode="lines", line=dict(width=0),
                        showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=t, y=q[0], mode="lines", line=dict(width=0), fill="tonexty",
                        fillcolor="rgba(42,120,214,0.15)", name="90% jalur", hoverinfo="skip")
        fig.add_scatter(x=t, y=q[3], mode="lines", line=dict(width=0),
                        showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=t, y=q[1], mode="lines", line=dict(width=0), fill="tonexty",
                        fillcolor="rgba(42,120,214,0.40)", name="50% tengah", hoverinfo="skip")
        fig.add_scatter(x=t, y=q[2], mode="lines", name="Median",
                        line=dict(color=WARNA[sk_pilih], width=2.5),
                        customdata=np.stack([q[0], q[4]], axis=1),
                        hovertemplate="Median %{y:,.0f} jt<br>"
                                      "90%: %{customdata[0]:,.0f} - %{customdata[1]:,.0f} jt"
                                      "<extra></extra>")
        fig.add_scatter(x=t, y=setor_kum / 1e6, mode="lines", name="Total disetor",
                        line=dict(color=WARNA["setoran"], width=1.5, dash="dash"),
                        hoverinfo="skip")
        fig.update_layout(hovermode="x unified", xaxis_title="tahun ke-",
                          yaxis_title="juta Rp (skala log)", yaxis_type="log")
        tampil(fig)

    # --- Tabel lengkap -------------------------------------------------------
    st.subheader("Tabel lengkap")
    tabel = pd.DataFrame({
        "CAGR": [label_cagr(g) for g in r.cagr],
        "Skenario": r.nama,
        "Mulus": r.mulus.map(rupiah),
        "P5": r.p5.map(rupiah),
        "P25": r.p25.map(rupiah),
        "Median": r["median"].map(rupiah),
        "P75": r.p75.map(rupiah),
        "P95": r.p95.map(rupiah),
        "Rata-rata": r.rata2.map(rupiah),
        "Di bawah setoran": r.peluang_rugi.map(persen),
        "Kalah inflasi": r.peluang_kalah_inflasi.map(persen),
        "Median riil (hari ini)": r.median_riil.map(rupiah),
    })
    st.dataframe(tabel, hide_index=True)
    st.download_button("Unduh angka mentah (CSV)", r.to_csv(index=False).encode("utf-8"),
                       file_name="simulasi_dca_btc.csv", mime="text/csv")

    with st.expander("Asumsi dan keterbatasan"):
        st.markdown(f"""
- **CAGR adalah asumsi, bukan prediksi.** Ini pertumbuhan median harga BTC dalam USD.
  Rata-rata selalu lebih tinggi dari median karena distribusinya miring ke kanan.
- **Jackpot permanen** dengan {len(jadwal)} jackpot dalam horizon setara CAGR BTC
  {persen(cagr_efektif_permanen(p, g_pilih))} per tahun pada CAGR {label_cagr(g_pilih)}.
- **Jackpot lalu crash**: naik {persen(p.jackpot_kenaikan, 0)}, turun
  {persen(p.crash_turun, 0)} dari puncak, lalu pulih ke garis tren.
- **BTC dan kurs dianggap independen.** Saat krisis, keduanya sering bergerak bersama.
- **Tidak ada risiko nol, biaya, pajak, atau penjualan panik.** Model mengasumsikan
  setoran berjalan disiplin di semua kondisi.
- Ini alat hitung, bukan saran investasi.
""")


# =============================================================================
def _di_streamlit() -> bool:
    try:
        from streamlit.runtime import exists
        return exists()
    except Exception:
        try:
            from streamlit.runtime.scriptrunner import get_script_run_ctx
            return get_script_run_ctx() is not None
        except Exception:
            return False


if __name__ == "__main__":
    if _di_streamlit():
        app()
    else:
        cli()
