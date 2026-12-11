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
  3. Tabel di terminal  : python simulasi_dca_btc.py          (cukup numpy + pandas)
                          python simulasi_dca_btc.py --live   (pakai data real-time)

Halaman kedua di aplikasi, "Puncak bull run 2028-2029", memperkirakan ATH siklus
berikutnya dari menyusutnya puncak antar-siklus (bukan dari harga hari ini).

Data real-time (harga BTC, kurs USD/IDR, volatilitas, pelemahan rupiah) diambil
dari API publik tanpa kunci. Di aplikasi, simulasi baru berjalan setelah tombol
"Jalankan simulasi" ditekan. Kalau internet atau API gagal, angka bawaan di kelas
`Parameter` yang dipakai.

Ubah angka default di kelas `Parameter` di bawah, atau geser slider di
aplikasi. Semua skenario memakai undian acak yang sama, jadi perbedaan
antar-skenario murni berasal dari asumsinya.

Ini alat hitung, bukan saran investasi: hasilnya hanya konsekuensi
aritmetika dari asumsi yang dimasukkan.
"""

from __future__ import annotations

import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone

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
#  DATA REAL-TIME  (API publik, tanpa kunci; hanya pustaka standar + numpy)
# =============================================================================
WIB = timezone(timedelta(hours=7))
TIMEOUT_DETIK = 8
JENDELA_BTC_HARI = 365       # volatilitas BTC dihitung dari setahun terakhir
JENDELA_KURS_TAHUN = 10      # pelemahan dan volatilitas kurs dari 10 tahun terakhir
_DETIK_TAHUN = 365.25 * 86400


@dataclass(frozen=True)
class DataPasar:
    """Hasil satu kali pengambilan data. Isian yang gagal diambil bernilai None."""
    waktu: datetime                          # kapan data diambil (UTC)
    btc_usd: float | None = None             # harga BTC sekarang
    perubahan_btc_1th: float | None = None   # perubahan harga BTC setahun terakhir
    vol_btc: float | None = None             # volatilitas tahunan BTC (realisasi)
    kurs: float | None = None                # Rp per USD sekarang
    pelemahan_rupiah: float | None = None    # pelemahan rupiah per tahun (realisasi)
    vol_kurs: float | None = None            # volatilitas tahunan kurs (realisasi)
    sumber_btc: str = ""
    sumber_kurs: str = ""
    ath_usd: float | None = None             # harga tertinggi BTC yang terlihat di data (intraday)
    sumber_ath: str = ""
    catatan: tuple = ()                      # pesan untuk pengguna bila ada yang gagal


def _ambil_json(url: str):
    req = urllib.request.Request(
        url, headers={"User-Agent": "simulasi-dca-btc/1.0", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_DETIK) as resp:
        return json.load(resp)


def statistik_seri(seri) -> tuple[float | None, float | None]:
    """(pertumbuhan per tahun, volatilitas per tahun) dari [(detik_epoch, harga), ...].

    Selang waktu antar-titik dihitung apa adanya, jadi data harian, mingguan,
    atau campuran sama-sama benar. None bila datanya terlalu sedikit.
    """
    if not seri:
        return None, None
    t = np.array([s[0] for s in seri], dtype=float)
    h = np.array([s[1] for s in seri], dtype=float)
    ok = np.isfinite(t) & np.isfinite(h) & (h > 0)
    t, h = t[ok], h[ok]
    t, idx = np.unique(t, return_index=True)       # urut naik, buang waktu kembar
    h = h[idx]
    if len(t) < 21:
        return None, None
    dt = np.diff(t) / _DETIK_TAHUN
    r = np.diff(np.log(h))
    mu = r.sum() / dt.sum()                        # drift log per tahun
    vol = np.sqrt(((r - mu * dt) ** 2).sum() / dt.sum())
    return float(np.expm1(mu)), float(vol)


# --- Harga BTC: tiap sumber mengembalikan [(detik_epoch, harga_usd), ...] harian.
#     Titik terakhir = harga sekarang.
def _kraken_candle():
    """Candle harian XBTUSD (maksimum 720 hari): [waktu, buka, tinggi, rendah, tutup, ...]."""
    j = _ambil_json("https://api.kraken.com/0/public/OHLC?pair=XBTUSD&interval=1440")
    if j.get("error"):
        raise ValueError(j["error"])
    hasil = j["result"]
    return hasil[next(k for k in hasil if k != "last")]


def _btc_kraken():
    return [(float(c[0]), float(c[4])) for c in _kraken_candle()]


def _btc_coingecko():
    j = _ambil_json("https://api.coingecko.com/api/v3/coins/bitcoin/market_chart"
                    f"?vs_currency=usd&days={JENDELA_BTC_HARI}&interval=daily")
    return [(ms / 1000, float(h)) for ms, h in j["prices"]]


def _binance_candle(limit: int):
    """BTCUSDT harian (USDT ~ 1 USD): [waktu_ms, buka, tinggi, rendah, tutup, ...].
    Host kedua adalah mirror data pasar publik Binance, untuk jaringan yang memblokir
    api.binance.com."""
    for host in ("https://api.binance.com", "https://data-api.binance.vision"):
        try:
            return _ambil_json(f"{host}/api/v3/klines"
                               f"?symbol=BTCUSDT&interval=1d&limit={limit}")
        except Exception:
            continue
    raise ConnectionError("Binance tidak terjangkau")


def _btc_binance():
    """Penutupan candle terakhir = harga transaksi terbaru."""
    return [(c[0] / 1000, float(c[4])) for c in _binance_candle(JENDELA_BTC_HARI)]


# Binance dicoba lebih dulu; dua lainnya hanya cadangan bila Binance gagal.
SUMBER_BTC = (("Binance", _btc_binance), ("Kraken", _btc_kraken),
              ("CoinGecko", _btc_coingecko))


# --- Harga tertinggi (ATH) yang terlihat di data. Binance menyimpan sampai 1000 hari,
#     Kraken 720 hari; keduanya cukup untuk menangkap puncak siklus 2025 dan sesudahnya.
def _ath_binance():
    return max(float(c[2]) for c in _binance_candle(1000))


def _ath_kraken():
    return max(float(c[2]) for c in _kraken_candle())


SUMBER_ATH = (("Binance", _ath_binance), ("Kraken", _ath_kraken))


# --- Kurs USD/IDR.
def _wajar(kurs: float) -> float:
    if not 1_000 <= kurs <= 200_000:
        raise ValueError(f"kurs tidak wajar: {kurs}")
    return float(kurs)


def _kurs_er_api():
    return _wajar(_ambil_json("https://open.er-api.com/v6/latest/USD")["rates"]["IDR"])


def _kurs_frankfurter_terbaru():
    for dasar in ("https://api.frankfurter.dev/v1", "https://api.frankfurter.app"):
        try:
            j = _ambil_json(f"{dasar}/latest?base=USD&symbols=IDR")
            return _wajar(j["rates"]["IDR"])
        except Exception:
            continue
    raise ConnectionError("frankfurter tidak terjangkau")


def _riwayat_kurs():
    """Kurs harian/mingguan 10 tahun terakhir dari data referensi Bank Sentral Eropa."""
    akhir = date.today()
    awal = akhir.replace(year=akhir.year - JENDELA_KURS_TAHUN, day=min(akhir.day, 28))
    for dasar in ("https://api.frankfurter.dev/v1", "https://api.frankfurter.app"):
        try:
            j = _ambil_json(f"{dasar}/{awal}..{akhir}?base=USD&symbols=IDR")
            return [(datetime.fromisoformat(tgl).replace(tzinfo=timezone.utc).timestamp(),
                     float(v["IDR"])) for tgl, v in j["rates"].items()]
        except Exception:
            continue
    raise ConnectionError("frankfurter tidak terjangkau")


SUMBER_KURS = (("open.er-api.com", _kurs_er_api),
               ("Frankfurter (BCE)", _kurs_frankfurter_terbaru))


def _coba(sumber):
    """Coba sumber satu per satu. Kembalikan (nama, hasil, None) atau (None, None, galat)."""
    galat = []
    for nama, f in sumber:
        try:
            return nama, f(), None
        except Exception as e:
            galat.append(f"{nama} ({type(e).__name__})")
    return None, None, ", ".join(galat)


def ambil_data_pasar() -> DataPasar:
    """Ambil harga BTC, kurs, dan statistik historisnya. Tidak pernah melempar galat:
    yang gagal diambil dibiarkan None dan dicatat di `catatan`."""
    with ThreadPoolExecutor(max_workers=4) as ex:
        f_btc = ex.submit(_coba, SUMBER_BTC)
        f_ath = ex.submit(_coba, SUMBER_ATH)
        f_kurs = ex.submit(_coba, SUMBER_KURS)
        f_riw = ex.submit(_coba, (("Frankfurter (BCE)", _riwayat_kurs),))
        n_btc, seri_btc, g_btc = f_btc.result()
        n_kurs, kurs, g_kurs = f_kurs.result()
        n_riw, seri_kurs, g_riw = f_riw.result()
        n_ath, ath, _ = f_ath.result()

    catatan = []
    d = {"waktu": datetime.now(timezone.utc)}

    if seri_btc:
        seri_btc = sorted(seri_btc)
        batas = seri_btc[-1][0] - JENDELA_BTC_HARI * 86400
        seri_btc = [s for s in seri_btc if s[0] >= batas]
        d["btc_usd"] = seri_btc[-1][1]
        d["sumber_btc"] = n_btc
        _, vol = statistik_seri(seri_btc)
        d["vol_btc"] = vol
        if seri_btc[-1][0] - seri_btc[0][0] > 300 * 86400:
            d["perubahan_btc_1th"] = seri_btc[-1][1] / seri_btc[0][1] - 1
        if vol is None:
            catatan.append("Data harga BTC terlalu sedikit untuk menghitung volatilitas.")
    else:
        catatan.append(f"Harga BTC gagal diambil: {g_btc}. Volatilitas BTC memakai angka bawaan.")

    if ath is not None:                            # gagal = tanpa catatan; halaman siklus
        d["ath_usd"], d["sumber_ath"] = ath, n_ath  # memakai angka bawaannya

    if kurs is None and seri_kurs:                 # kurs terbaru gagal, pakai titik terakhir riwayat
        kurs, n_kurs = _wajar(sorted(seri_kurs)[-1][1]), n_riw
    if kurs is not None:
        d["kurs"], d["sumber_kurs"] = kurs, n_kurs
    else:
        catatan.append(f"Kurs USD/IDR gagal diambil: {g_kurs}. Kurs awal memakai angka bawaan.")

    if seri_kurs:
        pel, vol_k = statistik_seri(seri_kurs)
        d["pelemahan_rupiah"], d["vol_kurs"] = pel, vol_k
    else:
        catatan.append(f"Riwayat kurs gagal diambil: {g_riw}. "
                       "Pelemahan dan volatilitas kurs memakai angka bawaan.")

    return DataPasar(catatan=tuple(catatan), **d)


def terapkan_data(p: Parameter, d: DataPasar) -> Parameter:
    """Ganti parameter yang punya data real-time. Nilai dibulatkan dan dibatasi supaya
    cocok dengan rentang slider di aplikasi."""
    ubah = {}
    if d.kurs is not None:
        ubah["kurs_awal"] = float(np.clip(round(d.kurs), 1_000, 200_000))
    if d.vol_btc is not None:
        ubah["volatilitas_btc"] = float(np.clip(round(d.vol_btc, 2), 0.0, 1.2))
    if d.pelemahan_rupiah is not None:
        ubah["pelemahan_rupiah"] = float(np.clip(round(d.pelemahan_rupiah, 3), -0.05, 0.15))
    if d.vol_kurs is not None:
        ubah["volatilitas_kurs"] = float(np.clip(round(d.vol_kurs * 200) / 200, 0.0, 0.40))
    return replace(p, **ubah)


def waktu_wib(w: datetime) -> str:
    w = w.astimezone(WIB)
    return f"{w.day} {NAMA_BULAN[w.month - 1]} {w.year} {w:%H:%M} WIB"


def usd(x: float) -> str:
    return "US$ " + _id(f"{x:,.0f}")


def ringkasan_data(d: DataPasar) -> list[str]:
    """Baris teks ringkas untuk mode terminal."""
    baris = [f"Data real-time, diambil {waktu_wib(d.waktu)}"]
    if d.btc_usd is not None:
        ubah = (f", {persen(d.perubahan_btc_1th)} dalam setahun"
                if d.perubahan_btc_1th is not None else "")
        baris.append(f"  Harga BTC        : {usd(d.btc_usd)}{ubah} ({d.sumber_btc})")
    if d.vol_btc is not None:
        baris.append(f"  Volatilitas BTC  : {persen(d.vol_btc)}/th (realisasi {JENDELA_BTC_HARI} hari)")
    if d.kurs is not None:
        baris.append(f"  Kurs USD/IDR     : Rp {_id(f'{d.kurs:,.0f}')} ({d.sumber_kurs})")
    if d.pelemahan_rupiah is not None:
        baris.append(f"  Pelemahan rupiah : {persen(d.pelemahan_rupiah)}/th, "
                     f"volatilitas {persen(d.vol_kurs)}/th (realisasi {JENDELA_KURS_TAHUN} tahun)")
    baris += [f"  ! {c}" for c in d.catatan]
    return baris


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
#  PUNCAK BULL RUN (ATH) 2028-2029
# =============================================================================
# Puncak tiap siklus (USD, harga tertinggi, perkiraan; cek ulang bila perlu) dan
# berapa bulan setelah halving puncak itu terjadi.
PUNCAK_SIKLUS = (
    ("2011", 32.0, None),
    ("2013", 1_150.0, 12),
    ("2017", 19_783.0, 17),
    ("2021", 69_000.0, 18),
    ("2025", 126_000.0, 18),
)
ATH_BAWAAN = PUNCAK_SIKLUS[-1][1]
BULAN_PUNCAK = [m for _, _, m in PUNCAK_SIKLUS if m]
AMBANG_ATH = (150_000, 200_000, 250_000, 300_000, 400_000, 500_000)


@dataclass(frozen=True)
class ParameterSiklus:
    ath_lama: float = ATH_BAWAAN         # puncak siklus terakhir (USD)
    laju_pelemahan: float | None = None  # None = rata-rata historis; 1 = tidak melemah
    sigma_struktur: float = 0.30         # sebaran di luar tren (log); 0,30 ~ +-35%
    halving_tahun: int = 2028
    halving_bulan: int = 4               # halving berikutnya: perkiraan April 2028
    jumlah_undian: int = 200_000
    seed: int = 20282029


def deret_puncak(ath_lama: float) -> np.ndarray:
    """Puncak tiap siklus; siklus terakhir diganti ATH yang dimasukkan."""
    puncak = np.array([p for _, p, _ in PUNCAK_SIKLUS], dtype=float)
    puncak[-1] = ath_lama
    return puncak


def faktor_pelemahan(ath_lama: float) -> tuple[np.ndarray, np.ndarray]:
    """(ln kelipatan puncak antar-siklus, faktor pelemahan antar-kelipatan).

    Kelipatan 2013->2017->2021->2025 menyusut: 17x, 3,5x, 1,8x. Faktor pelemahan
    adalah rasio ln-kelipatan siklus ini terhadap siklus sebelumnya (~0,57)."""
    rl = np.diff(np.log(deret_puncak(ath_lama)))
    return rl, rl[1:] / rl[:-1]


def periksa_siklus(ps: ParameterSiklus) -> list[str]:
    m = []
    if ps.ath_lama <= PUNCAK_SIKLUS[-2][1]:
        m.append(f"ATH sebelumnya harus lebih besar dari puncak siklus 2021 "
                 f"(US$ {_id(f'{PUNCAK_SIKLUS[-2][1]:,.0f}')}).")
    if ps.laju_pelemahan is not None and not 0 < ps.laju_pelemahan <= 2:
        m.append("Laju pelemahan harus antara 0 dan 2.")
    if ps.sigma_struktur < 0:
        m.append("Sebaran struktur tidak boleh negatif.")
    if not 1 <= ps.halving_bulan <= 12:
        m.append("Bulan halving harus 1 sampai 12.")
    if ps.jumlah_undian < 1_000:
        m.append("Jumlah undian minimal 1.000.")
    return m


def _undian_siklus(ps: ParameterSiklus):
    """Undian bersama: (ln-kelipatan historis, faktor historis, z, galat, bulan puncak)."""
    rl, d = faktor_pelemahan(ps.ath_lama)
    rng = np.random.default_rng(ps.seed)
    n = ps.jumlah_undian
    z = rng.standard_normal(n)
    galat = rng.normal(0, ps.sigma_struktur, n)
    bulan = np.clip(rng.choice(BULAN_PUNCAK, n) + np.round(rng.normal(0, 2, n)),
                    9, 24).astype(int)
    return rl, d, z, galat, bulan


def _puncak_dari(ps: ParameterSiklus, rl, d_sd: float, z, galat, laju: float):
    """(puncak siklus mentah, ATH) untuk laju pelemahan tertentu."""
    faktor = np.clip(laju + d_sd * z, 0.1, 1.2)
    puncak = ps.ath_lama * np.exp(rl[-1] * faktor + galat)
    return puncak, np.maximum(puncak, ps.ath_lama)


def simulasi_puncak_siklus(ps: ParameterSiklus) -> dict:
    """Monte Carlo puncak siklus berikutnya.

    ln(puncak baru / ATH lama) = ln(puncak 2025 / puncak 2021) x faktor pelemahan + galat
      - faktor pelemahan ~ Normal(laju, sebaran historis), dibatasi 0,1 sampai 1,2
      - galat ~ Normal(0, sigma_struktur)   (hal yang tidak ditangkap tren)
    ATH = maks(puncak siklus, ATH lama): kalau siklus gagal tembus, ATH tidak turun.
    Waktu puncak = bulan setelah halving (12, 17, 18, 18 dari sejarah) +- 2 bulan.
    """
    masalah = periksa_siklus(ps)
    if masalah:
        raise ValueError(" ".join(masalah))
    rl, d, z, galat, bulan = _undian_siklus(ps)
    n = ps.jumlah_undian
    d_rata, d_sd = float(d.mean()), float(d.std(ddof=1))
    laju = d_rata if ps.laju_pelemahan is None else ps.laju_pelemahan

    def hasil_untuk(l: float):
        return _puncak_dari(ps, rl, d_sd, z, galat, l)

    puncak, ath = hasil_untuk(laju)
    batas = np.percentile(ath, 99.5)
    cacah, tepi = np.histogram(ath[ath <= batas], bins=60)
    waktu = np.bincount(bulan, minlength=25)[9:25] / n

    sensitivitas = []
    for l in sorted({0.2, 0.4, round(laju, 2), 0.8, 1.0}):
        a = hasil_untuk(l)[1]
        sensitivitas.append((l, *np.percentile(a, (5, 50, 95))))

    return {
        "laju": laju, "d_hist": d, "d_rata": d_rata, "d_sd": d_sd, "rl": rl,
        "q_ath": np.percentile(ath, PERSENTIL),
        "q_puncak": np.percentile(puncak, PERSENTIL),
        "p_tembus": float((puncak > ps.ath_lama).mean()),
        "ambang": {k: float((puncak > k).mean()) for k in AMBANG_ATH},
        "hist": (cacah / n, tepi),
        "waktu": waktu,                                   # bulan setelah halving 9..24
        "bulan_median": int(np.median(bulan)),
        "p_tahun": {t: float((divmod(ps.halving_bulan - 1 + bulan, 12)[0]
                              + ps.halving_tahun == t).mean())
                    for t in range(ps.halving_tahun, ps.halving_tahun + 4)},
        "sensitivitas": sensitivitas,
    }


@dataclass(frozen=True)
class ParameterTabungan:
    """Menabung rutin dari sekarang sampai bulan puncak siklus."""
    setoran_bulanan: float = 2_500_000
    bulan_lalu: int = 3                  # setoran yang sudah berjalan (dianggap dibeli di harga sekarang)
    harga_btc_usd: float = 80_000        # harga BTC sekarang
    kurs_awal: float = 18_250
    pelemahan_rupiah: float = 0.036
    volatilitas_btc: float = 0.45
    volatilitas_kurs: float = 0.105
    inflasi: float = 0.07
    jumlah_jalur: int = 50_000           # bagian dari undian siklus; hemat memori
    seed: int = 20291


def periksa_tabungan(pt: ParameterTabungan, ps: ParameterSiklus) -> list[str]:
    m = []
    if pt.setoran_bulanan <= 0:
        m.append("Setoran per bulan harus lebih dari 0.")
    if not 0 <= pt.bulan_lalu <= 120:
        m.append("Setoran yang sudah berjalan harus 0 sampai 120 bulan.")
    if pt.harga_btc_usd <= 0 or pt.kurs_awal <= 0:
        m.append("Harga BTC dan kurs harus lebih dari 0.")
    elif pt.harga_btc_usd >= ps.ath_lama:
        m.append("Harga BTC sekarang sudah di atas ATH sebelumnya. Naikkan ATH sebelumnya "
                 "ke harga tertinggi terbaru.")
    if min(pt.volatilitas_btc, pt.volatilitas_kurs) < 0:
        m.append("Volatilitas tidak boleh negatif.")
    if pt.pelemahan_rupiah <= -1 or pt.inflasi <= -1:
        m.append("Pelemahan rupiah dan inflasi harus lebih besar dari -100%.")
    if pt.jumlah_jalur < 100:
        m.append("Jumlah jalur minimal 100.")
    return m


def simulasi_tabungan_ke_ath(ps: ParameterSiklus, pt: ParameterTabungan,
                             hari_ini: date | None = None) -> dict:
    """Nilai tabungan (rupiah) tepat di puncak siklus.

    Tiap jalur mengundi ATH dan bulan puncak (undian yang sama dengan
    `simulasi_puncak_siklus`), lalu harga BTC bergerak dari harga sekarang ke ATH
    lewat jembatan Brownian: ln harga = interpolasi ln harga sekarang -> ln ATH
    + gerak acak yang kembali ke nol di bulan puncak. Harga dibatasi tidak melewati ATH.
    Setoran dibeli di awal tiap bulan dari bulan ini sampai bulan puncak, ditambah
    `bulan_lalu` setoran yang dianggap dibeli di harga dan kurs sekarang.
    `bentuk` 1,0 = naik merata; 2,0 = baru naik tajam di akhir.
    """
    masalah = periksa_siklus(ps) + periksa_tabungan(pt, ps)
    if masalah:
        raise ValueError(" ".join(masalah))
    hari_ini = hari_ini or date.today()
    ke_halving = (ps.halving_tahun * 12 + ps.halving_bulan - 1
                  - (hari_ini.year * 12 + hari_ini.month - 1))

    rl, d, z, galat, bulan = _undian_siklus(ps)
    laju = float(d.mean()) if ps.laju_pelemahan is None else ps.laju_pelemahan
    m = min(pt.jumlah_jalur, ps.jumlah_undian)
    z, galat, bulan = z[:m], galat[:m], bulan[:m]
    ath = _puncak_dari(ps, rl, float(d.std(ddof=1)), z, galat, laju)[1]
    T = np.maximum(ke_halving + bulan, 1)             # bulan dari sekarang sampai puncak
    tmax = int(T.max())

    rng = np.random.default_rng(pt.seed)
    t = np.arange(tmax + 1)
    W = np.hstack([np.zeros((m, 1)), np.cumsum(rng.standard_normal((m, tmax)), axis=1)])
    jembatan = (W - (t / T[:, None]) * W[np.arange(m), T][:, None]) \
        * pt.volatilitas_btc / np.sqrt(12)
    kurs = pt.kurs_awal * np.exp(np.hstack([np.zeros((m, 1)), np.cumsum(
        np.log1p(pt.pelemahan_rupiah) / 12
        + pt.volatilitas_kurs / np.sqrt(12) * rng.standard_normal((m, tmax)), axis=1)]))
    setor_ke = t[None, :] <= T[:, None]               # bulan 0..T
    kurs_puncak = kurs[np.arange(m), T]
    total_setor = pt.setoran_bulanan * (pt.bulan_lalu + T + 1)
    lalu = pt.bulan_lalu * pt.setoran_bulanan / (pt.harga_btc_usd * pt.kurs_awal)

    def nilai_untuk(bentuk: float):
        frak = np.clip(t[None, :] / T[:, None], 0, 1) ** bentuk
        harga = np.exp(np.log(pt.harga_btc_usd)
                       + (np.log(ath)[:, None] - np.log(pt.harga_btc_usd)) * frak + jembatan)
        harga = np.minimum(harga, ath[:, None])
        btc = np.where(setor_ke, pt.setoran_bulanan / (harga * kurs), 0).sum(axis=1) + lalu
        return btc, btc * ath * kurs_puncak

    btc, nilai = nilai_untuk(1.0)
    nilai_akhir = nilai_untuk(2.0)[1]
    riil = nilai / (1 + pt.inflasi) ** (T / 12)
    return {
        "q_nilai": np.percentile(nilai, PERSENTIL),
        "median_rally_akhir": float(np.median(nilai_akhir)),
        "median_riil": float(np.median(riil)),
        "btc_median": float(np.median(btc)),
        "total_setor": float(np.median(total_setor)),
        "n_setoran": int(np.median(pt.bulan_lalu + T + 1)),
        "bulan_ke_puncak": int(np.median(T)),
        "kali_median": float(np.median(nilai / total_setor)),
        "p_rugi": float((nilai < total_setor).mean()),
        "kurs_puncak": float(np.median(kurs_puncak)),
        "ath_median": float(np.median(ath)),
    }


# =============================================================================
#  MODE TERMINAL:  python simulasi_dca_btc.py
# =============================================================================
def cli(p: Parameter = Parameter(), live: bool = False) -> None:
    if live:
        print("Mengambil data real-time ...")
        dp = ambil_data_pasar()
        print("\n".join(ringkasan_data(dp)))
        p = terapkan_data(p, dp)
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
HAL_DCA = "Simulasi DCA"
HAL_SIKLUS = "Puncak bull run 2028-2029"


def _tampil(fig, tinggi: int = 400) -> None:
    import streamlit as st
    fig.update_layout(height=tinggi, separators=",.",
                      margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                      hoverlabel=dict(namelength=-1))
    try:
        st.plotly_chart(fig, use_container_width=True)
    except Exception:
        st.plotly_chart(fig, width="stretch")


def usd_rb(x: float) -> str:
    return _id(f"{x / 1000:,.0f}") + " rb"


def halaman_puncak_siklus(dp: DataPasar, dasar: Parameter) -> None:
    """Halaman kedua: Monte Carlo puncak (ATH) bull run 2028-2029.

    `dasar` = parameter DCA dari sidebar (setoran, kurs, volatilitas, inflasi)."""
    import plotly.graph_objects as go
    import streamlit as st

    st.subheader("Puncak (ATH) bull run 2028-2029")
    st.caption("Seberapa tinggi puncak siklus berikutnya, dihitung dari menyusutnya puncak antar-siklus. "
               "Bukan ramalan: hasilnya hanya konsekuensi asumsi di bawah, dan datanya baru empat "
               "siklus. Parameter di sidebar untuk simulasi DCA; di halaman ini hanya bagian "
               "\"Kalau kamu menabung\" yang memakainya (setoran, kurs, volatilitas, inflasi).")

    c = st.columns(3)
    ath_lama = c[0].number_input(
        "ATH sebelumnya (US$)", min_value=1_000, max_value=10_000_000, step=1_000, key="c_ath",
        help="Puncak siklus terakhir. Terisi dari harga tertinggi di data Binance/Kraken, "
             f"tidak kurang dari US$ {_id(f'{ATH_BAWAAN:,.0f}')}.")
    laju = c[1].slider(
        "Laju pelemahan siklus", 0.1, 1.5, step=0.01, key="c_laju",
        help="Seberapa cepat kelipatan puncak menyusut dari siklus ke siklus. "
             "Rata-rata historis sekitar 0,57. 1,0 = tidak menyusut; di bawah 0,57 = menyusut lebih cepat.")
    sigma = c[2].slider(
        "Sebaran di luar tren", 0.05, 0.80, step=0.05, key="c_sigma",
        help="Ketidakpastian yang tidak ditangkap tren (skala log). 0,30 kira-kira berarti "
             "puncak bisa meleset sekitar 35% ke atas atau ke bawah.")
    if dp.sumber_ath:
        st.caption(f"ATH sebelumnya terisi dari data {dp.sumber_ath}: harga tertinggi "
                   f"US$ {_id(f'{dp.ath_usd:,.0f}')}.")
    else:
        st.caption(f"Data ATH real-time tidak tersedia; memakai angka bawaan "
                   f"US$ {_id(f'{ATH_BAWAAN:,.0f}')}. Cek dan ubah bila perlu.")

    ps = ParameterSiklus(ath_lama=float(ath_lama), laju_pelemahan=float(laju),
                         sigma_struktur=float(sigma))
    masalah = periksa_siklus(ps)
    if masalah:
        for m in masalah:
            st.error(m)
        return

    @st.cache_data(max_entries=16, show_spinner=False)
    def hitung(param: ParameterSiklus) -> dict:
        return simulasi_puncak_siklus(param)

    h = hitung(ps)
    q = h["q_ath"]
    halving = date(ps.halving_tahun, ps.halving_bulan, 1)
    puncak_median = nama_bulan(h["bulan_median"], halving)

    m = st.columns(4)
    m[0].metric("Median ATH", usd(round(q[2], -3)))
    m[1].metric("Rentang 90% (P5 - P95)", f"{usd_rb(q[0])} - {usd_rb(q[4])}")
    m[2].metric("Peluang tembus ATH lama", persen(h["p_tembus"], 0),
                help="Peluang puncak siklus ini lebih tinggi dari ATH sebelumnya. "
                     "Kalau tidak, ATH tetap yang lama.")
    m[3].metric("Median waktu puncak", puncak_median,
                help=f"{h['bulan_median']} bulan setelah halving "
                     f"{nama_bulan(0, halving)}. Sejarah: 12, 17, 18, dan 18 bulan.")
    if dp.kurs is not None:
        st.caption(f"Median ATH dalam rupiah dengan kurs sekarang (Rp {_id(f'{dp.kurs:,.0f}')}): "
                   f"{rupiah(q[2] * dp.kurs)} per BTC. Kurs saat itu pasti berbeda.")

    kiri, kanan = st.columns(2)
    with kiri:
        st.subheader("Sebaran ATH")
        frak, tepi = h["hist"]
        tengah = (tepi[:-1] + tepi[1:]) / 2 / 1000
        fig = go.Figure()
        fig.add_bar(x=tengah, y=frak * 100, marker_color=WARNA["permanen"], opacity=0.75,
                    name="Simulasi", hovertemplate="US$ %{x:,.0f} rb: %{y:.2f}%<extra></extra>")
        fig.add_vline(x=ps.ath_lama / 1000, line_dash="dash", line_color="#898781",
                      annotation_text="ATH lama", annotation_position="top left")
        fig.add_vline(x=q[2] / 1000, line_color="#0c447c",
                      annotation_text="median", annotation_position="top right")
        fig.update_layout(xaxis_title="ATH (ribu US$)", yaxis_title="% simulasi",
                          xaxis_tickformat=",.0f", showlegend=False, bargap=0.02)
        _tampil(fig)
        st.caption(f"Batang tinggi di ATH lama ({persen(1 - h['p_tembus'], 0)} simulasi) adalah siklus yang "
                   "gagal menembus puncak sebelumnya, sehingga ATH-nya tetap yang lama.")
    with kanan:
        st.subheader("Kapan puncaknya")
        bulan = list(range(9, 25))
        fig = go.Figure()
        fig.add_bar(x=[nama_bulan(k, halving) for k in bulan], y=h["waktu"] * 100,
                    marker_color=WARNA["dasar"], name="Simulasi",
                    hovertemplate="%{x}: %{y:.1f}%<extra></extra>")
        fig.update_layout(yaxis_title="% simulasi", showlegend=False)
        fig.update_xaxes(tickangle=-45)
        _tampil(fig)
        st.caption("Peluang puncak per tahun: " + ", ".join(
            f"{t} {persen(v, 0)}" for t, v in h["p_tahun"].items() if v >= 0.005) + ".")

    kiri, kanan = st.columns(2)
    with kiri:
        st.subheader("Peluang melewati")
        st.dataframe(pd.DataFrame({
            "ATH lebih dari (US$)": [_id(f"{k:,.0f}") for k in h["ambang"]],
            "Peluang": [persen(v) for v in h["ambang"].values()]}), hide_index=True)
    with kanan:
        st.subheader("Kalau laju pelemahan berbeda")
        st.dataframe(pd.DataFrame({
            "Laju": [_id(f"{l:.2f}") + (" (dipakai)" if abs(l - round(h["laju"], 2)) < 1e-9 else "")
                     for l, *_ in h["sensitivitas"]],
            "P5": [usd_rb(a) for _, a, _, _ in h["sensitivitas"]],
            "Median": [usd_rb(b) for _, _, b, _ in h["sensitivitas"]],
            "P95": [usd_rb(c_) for _, _, _, c_ in h["sensitivitas"]]}), hide_index=True)

    harga_ref = float(st.session_state["c_harga"])   # isian di bagian "menabung" di bawah
    if harga_ref < ps.ath_lama:
        st.subheader("Dari harga sekarang")
        n_bulan = (ps.halving_tahun * 12 + ps.halving_bulan - 1 + h["bulan_median"]
                   - (date.today().year * 12 + date.today().month - 1))
        baris = []
        for nama, v in (("P5", q[0]), ("Median", q[2]), ("P95", q[4])):
            kali = v / harga_ref
            cagr = kali ** (12 / n_bulan) - 1 if n_bulan > 0 else None
            baris.append({"": nama, "ATH (US$)": _id(f"{v:,.0f}"),
                          "Kelipatan dari harga sekarang": _id(f"{kali:.2f}") + "x",
                          f"Setara per tahun sampai {puncak_median}":
                              persen(cagr) if cagr is not None else "-"})
        st.dataframe(pd.DataFrame(baris), hide_index=True)
        asal = f" ({dp.sumber_btc})" if dp.btc_usd == harga_ref and dp.sumber_btc else ""
        contoh = (" Harga ini hanya contoh karena data real-time tidak tersedia; "
                  "isi harga sebenarnya." if dp.btc_usd is None else "")
        st.caption(f"Harga BTC sekarang US$ {_id(f'{harga_ref:,.0f}')}{asal}, "
                   f"sesuai isian di bagian \"Kalau kamu menabung\" di bawah.{contoh}")

    st.subheader("Kalau kamu menabung sampai puncak")
    c2 = st.columns(2)
    bulan_lalu = c2[0].number_input(
        "Sudah menyetor berapa bulan", min_value=0, max_value=120, step=1, key="c_bulan_lalu",
        help="Setoran yang sudah berjalan. Dianggap dibeli di harga dan kurs sekarang.")
    harga = c2[1].number_input(
        "Harga BTC sekarang (US$)", min_value=1_000, max_value=10_000_000, step=1_000,
        key="c_harga",
        help="Terisi dari harga real-time. Ubah kalau mau mencoba harga lain.")
    if dp.btc_usd is None:
        st.caption("Harga BTC real-time tidak tersedia, jadi angka di atas hanya contoh. "
                   "Isi harga yang sebenarnya.")
    pt = ParameterTabungan(
        setoran_bulanan=dasar.setoran_bulanan, bulan_lalu=int(bulan_lalu),
        harga_btc_usd=float(harga), kurs_awal=dasar.kurs_awal,
        pelemahan_rupiah=dasar.pelemahan_rupiah, volatilitas_btc=dasar.volatilitas_btc,
        volatilitas_kurs=dasar.volatilitas_kurs, inflasi=dasar.inflasi)
    masalah_tab = periksa_tabungan(pt, ps)
    if masalah_tab:
        for m_ in masalah_tab:
            st.error(m_)
    else:
        @st.cache_data(max_entries=16, show_spinner="Menghitung tabungan...")
        def hitung_tabungan(a: ParameterSiklus, b: ParameterTabungan, hari: date) -> dict:
            return simulasi_tabungan_ke_ath(a, b, hari)

        tb = hitung_tabungan(ps, pt, date.today())
        qn = tb["q_nilai"]
        m = st.columns(4)
        m[0].metric("Total disetor", rupiah(tb["total_setor"]),
                    help=f"{tb['n_setoran']} setoran x {rupiah(pt.setoran_bulanan)}, "
                         f"{pt.bulan_lalu} sudah berjalan dan sisanya sampai bulan puncak.")
        m[1].metric("Nilai di puncak (median)", rupiah(qn[2]))
        m[2].metric("Rentang 90% (P5 - P95)", f"{rupiah(qn[0])} - {rupiah(qn[4])}")
        m[3].metric("Kelipatan setoran", _id(f"{tb['kali_median']:.1f}") + "x")
        btc_txt = _id(format(tb["btc_median"], ".4f"))
        st.caption(
            f"{tb['n_setoran']} setoran sampai {puncak_median} ({tb['bulan_ke_puncak']} bulan lagi), "
            f"terkumpul sekitar {btc_txt} BTC. "
            f"Nilai riil dengan daya beli hari ini (inflasi {persen(pt.inflasi, 0)}): "
            f"{rupiah(tb['median_riil'])}. "
            f"Kalau harga baru naik tajam di akhir: median {rupiah(tb['median_rally_akhir'])}. "
            f"Peluang nilainya di bawah total setoran: {persen(tb['p_rugi'])}.")
        st.caption("Ini nilai tepat di titik puncak; menjual beberapa bulan sesudahnya bisa jauh "
                   "lebih rendah. Puncaknya diundi tanpa memandang harga sekarang, padahal "
                   "kalau harga sekarang rendah, puncaknya pun bisa lebih rendah.")

    with st.expander("Data historis dan asumsi"):
        puncak = deret_puncak(ps.ath_lama)
        d_hist = h["d_hist"]
        st.dataframe(pd.DataFrame({
            "Siklus": [nama for nama, _, _ in PUNCAK_SIKLUS],
            "Puncak (US$)": [_id(f"{v:,.0f}") for v in puncak],
            "Kelipatan dari puncak sebelumnya": ["-"] + [_id(f"{v:.1f}") + "x"
                                                         for v in np.exp(h["rl"])],
            "Faktor pelemahan": ["-", "-"] + [_id(f"{v:.2f}") for v in d_hist],
            "Bulan setelah halving": [str(m) if m else "-" for _, _, m in PUNCAK_SIKLUS]}),
            hide_index=True)
        st.markdown("\n".join([
            "- **Model:** ln(puncak baru / ATH lama) = ln(puncak 2025 / puncak 2021) x faktor "
            "pelemahan + galat. Faktor pelemahan diundi dari sebaran historisnya, galat dari "
            "sebaran di luar tren. ATH tidak turun walau siklus gagal tembus.",
            "- **Hanya empat siklus.** Rentang di atas lebih sempit daripada ketidakpastian "
            "sebenarnya. Geser laju pelemahan untuk melihat seberapa sensitif hasilnya.",
            "- **Angka puncak lama adalah perkiraan** dan halving berikutnya diperkirakan "
            "April 2028. Pola siklus yang berulang empat kali belum tentu terulang lagi.",
            "- **Tidak dimodelkan:** ETF, likuiditas global, regulasi, dan makroekonomi.",
            "- Ini alat hitung, bukan saran investasi.",
        ]))


def app() -> None:
    import plotly.graph_objects as go
    import streamlit as st

    st.set_page_config(page_title="Simulasi DCA Bitcoin", layout="wide")
    st.title("Simulasi DCA Bitcoin")
    halaman = st.radio("Halaman", (HAL_DCA, HAL_SIKLUS), horizontal=True,
                       label_visibility="collapsed", key="halaman")
    d = Parameter()
    sb = st.sidebar

    # --- Data real-time ------------------------------------------------------
    # Nilai slider yang punya data pasar disimpan di session_state (kunci vol, k0,
    # kp, kv). Mengisinya harus terjadi SEBELUM slider dibuat, jadi blok ini ada di
    # paling atas. Setelah itu pengguna bebas mengubah slider; angka real-time
    # baru menimpanya lagi hanya saat tombol "Perbarui" ditekan.
    @st.cache_data(ttl=120, show_spinner=False)
    def data_pasar() -> DataPasar:
        return ambil_data_pasar()

    def isi_dari_data(dp: DataPasar) -> None:
        q = terapkan_data(d, dp)
        st.session_state.update(
            vol=int(round(q.volatilitas_btc * 100)), k0=int(q.kurs_awal),
            kp=round(q.pelemahan_rupiah * 100, 1), kv=round(q.volatilitas_kurs * 100, 1))
        if dp.ath_usd is not None:                  # halaman siklus: ATH lama dari data
            st.session_state["c_ath"] = int(max(ATH_BAWAAN, round(dp.ath_usd)))
        if dp.btc_usd is not None:                  # dan harga BTC sekarang
            st.session_state["c_harga"] = int(round(dp.btc_usd))

    sb.header("Data real-time")
    segarkan = sb.button("Perbarui data real-time",
                         help="Ambil ulang harga BTC dan kurs USD/IDR, lalu isi ulang "
                              "kurs awal, volatilitas, dan pelemahan rupiah.")
    if segarkan or "data_pasar" not in st.session_state:
        if segarkan:
            data_pasar.clear()
        with st.spinner("Mengambil harga BTC dan kurs USD/IDR ..."):
            st.session_state["data_pasar"] = data_pasar()
        isi_dari_data(st.session_state["data_pasar"])
    dp: DataPasar = st.session_state["data_pasar"]
    for kunci, nilai in (("vol", int(round(d.volatilitas_btc * 100))),
                         ("k0", int(d.kurs_awal)),
                         ("kp", round(d.pelemahan_rupiah * 100, 1)),
                         ("kv", round(d.volatilitas_kurs * 100, 1))):
        st.session_state.setdefault(kunci, nilai)   # angka bawaan bila data gagal diambil
    # Isian halaman siklus. Slider yang tidak digambar pada satu putaran dilupakan
    # Streamlit; menugaskan ulang nilainya menjaga isiannya saat pindah halaman.
    for kunci, nilai in (("c_ath", int(ATH_BAWAAN)),
                         ("c_laju", round(float(faktor_pelemahan(ATH_BAWAAN)[1].mean()), 2)),
                         ("c_sigma", ParameterSiklus().sigma_struktur),
                         ("c_bulan_lalu", ParameterTabungan().bulan_lalu),
                         ("c_harga", int(ParameterTabungan().harga_btc_usd))):
        st.session_state[kunci] = st.session_state.get(kunci, nilai)

    if dp.kurs is None and dp.btc_usd is None:
        sb.error("Data real-time tidak terjangkau. Memakai angka bawaan.")
    else:
        sb.caption(f"Diambil {waktu_wib(dp.waktu)}. Kurs awal, volatilitas BTC, "
                   "pelemahan rupiah, dan volatilitas kurs terisi dari data ini; "
                   "boleh diubah.")
    for c in dp.catatan:
        sb.warning(c)

    sb.header("Parameter DCA")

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
        vol = st.slider("Volatilitas BTC per tahun (%)", 0, 120, key="vol",
                        help="Terisi dari volatilitas realisasi 365 hari terakhir.")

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
                             max_value=200_000, step=50, key="k0",
                             help="Terisi dari kurs USD/IDR terbaru.")
        kp = st.slider("Pelemahan rupiah per tahun (%)", -5.0, 15.0, step=0.1, key="kp",
                       help="Negatif berarti rupiah menguat. Terisi dari rata-rata "
                            "10 tahun terakhir.")
        kv = st.slider("Volatilitas kurs per tahun (%)", 0.0, 40.0, step=0.5, key="kv",
                       help="Terisi dari volatilitas realisasi 10 tahun terakhir.")

    with sb.expander("Lainnya"):
        inf = st.slider("Inflasi per tahun (%)", 0.0, 20.0, d.inflasi * 100, step=0.5)
        nj = st.select_slider("Jumlah jalur", options=[1_000, 5_000, 10_000, 20_000, 50_000],
                              value=d.jumlah_jalur)
        seed = st.number_input("Seed acak", min_value=0, max_value=2**31 - 1,
                               value=d.seed, step=1,
                               help="Ganti angka ini untuk melihat undian acak yang lain.")

    if halaman == HAL_SIKLUS:
        halaman_puncak_siklus(dp, replace(
            d, setoran_bulanan=float(setoran), kurs_awal=float(k0),
            pelemahan_rupiah=kp / 100, volatilitas_btc=vol / 100,
            volatilitas_kurs=kv / 100, inflasi=inf / 100))
        st.stop()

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

    # --- Data pasar saat ini -------------------------------------------------
    m = st.columns(4)
    m[0].metric("Harga BTC",
                usd(dp.btc_usd) if dp.btc_usd is not None else "-",
                delta=(persen(dp.perubahan_btc_1th).replace("%", "% setahun")
                       if dp.perubahan_btc_1th is not None else None),
                help=f"Sumber: {dp.sumber_btc}." if dp.sumber_btc else None)
    m[1].metric("Kurs USD/IDR",
                "Rp " + _id(f"{dp.kurs:,.0f}") if dp.kurs is not None else "-",
                help=f"Sumber: {dp.sumber_kurs}." if dp.sumber_kurs else None)
    if dp.btc_usd is not None and dp.kurs is not None:
        harga_rp = dp.btc_usd * dp.kurs
        m[2].metric("Harga BTC dalam rupiah", rupiah(harga_rp))
        m[3].metric("Setoran bulan ini setara", _id(f"{p.setoran_bulanan / harga_rp:.6f}") + " BTC")
    else:
        m[2].metric("Harga BTC dalam rupiah", "-")
        m[3].metric("Setoran bulan ini setara", "-")

    # --- Tombol jalankan -----------------------------------------------------
    # Simulasi tidak jalan sendiri tiap slider digeser. Parameter yang dipakai
    # disimpan saat tombol ditekan, jadi hasilnya tetap tampil walau slider
    # atau pilihan grafik di bawah diubah.
    if st.button("Jalankan simulasi", type="primary"):
        st.session_state["p_jalan"] = p
    p_jalan = st.session_state.get("p_jalan")
    if p_jalan is None:
        st.info("Atur parameter di sidebar, lalu tekan **Jalankan simulasi**. "
                "Kurs awal dan volatilitas sudah terisi dari data real-time.")
        st.stop()
    if p_jalan != p:
        st.warning("Parameter sudah berubah sejak simulasi terakhir. "
                   "Hasil di bawah masih memakai parameter lama; "
                   "tekan **Jalankan simulasi** untuk memperbaruinya.")
    p = p_jalan

    h = hitung(p)
    r = h["ringkasan"]
    awal = date.today().year

    tampil = _tampil

    # --- Ringkasan -----------------------------------------------------------
    jadwal = h["jadwal_jackpot"]
    teks_jp = (", ".join(nama_bulan(a) for a in jadwal) if jadwal
               else "tidak ada yang selesai di dalam horizon")
    st.caption(f"{rupiah(p.setoran_bulanan)}/bulan selama {p.lama_setor_tahun} tahun, "
               f"horizon {p.horizon_tahun} tahun, {_id(f'{p.jumlah_jalur:,}')} jalur. "
               f"Kurs awal Rp {_id(f'{p.kurs_awal:,.0f}')}, volatilitas BTC "
               f"{persen(p.volatilitas_btc, 0)}. "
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
        cli(live="--live" in sys.argv[1:])
