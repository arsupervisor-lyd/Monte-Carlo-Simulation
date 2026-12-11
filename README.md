# Simulasi DCA Bitcoin

Simulasi Monte Carlo untuk menabung rupiah tetap setiap bulan ke Bitcoin, lengkap dengan:

- CAGR dan volatilitas BTC (dalam USD)
- jackpot berkala (bull run), versi permanen atau diikuti crash
- pelemahan rupiah terhadap USD yang ikut acak
- inflasi untuk nilai riil
- **puncak bull run 2028-2029**: simulasi Monte Carlo ATH siklus berikutnya, di halaman kedua aplikasi
- **data real-time**: harga BTC, kurs USD/IDR, volatilitas, dan pelemahan rupiah diambil langsung dari API publik (tanpa kunci)

## Menjalankan

```bash
pip install -r requirements.txt
streamlit run simulasi_dca_btc.py     # aplikasi dengan slider dan grafik
python simulasi_dca_btc.py            # tabel hasil di terminal
```

Angka default ada di kelas `Parameter` di bagian atas `simulasi_dca_btc.py`.

## Puncak bull run 2028-2029

Pilih halaman **Puncak bull run 2028-2029** di bagian atas aplikasi. Halaman ini menjawab: seberapa tinggi ATH siklus berikutnya, dan kapan?

Kelipatan puncak tiap siklus terhadap puncak sebelumnya menyusut (2017: 17x, 2021: 3,5x, 2025: 1,8x). Model meneruskan pola itu dengan 200.000 undian:

- `ln(puncak baru / ATH lama) = ln(puncak 2025 / puncak 2021) x faktor pelemahan + galat`
- faktor pelemahan diundi dari sebaran historisnya (rata-rata sekitar 0,57), galat dari sebaran di luar tren
- ATH tidak turun: kalau siklus gagal menembus puncak lama, ATH tetap yang lama
- waktu puncak = 12-18 bulan setelah halving April 2028, dari sejarah

Keluarannya: median dan rentang ATH, peluang melewati US$ 150 rb sampai 500 rb, sebaran waktu puncak, sensitivitas terhadap laju pelemahan, dan kelipatan dari harga BTC sekarang. ATH lama terisi otomatis dari harga tertinggi di data Binance (1000 hari) atau Kraken (720 hari).

### Kalau kamu menabung sampai puncak

Di bagian bawah halaman yang sama: berapa nilai tabunganmu (rupiah) tepat di puncak siklus? Isi **berapa bulan sudah menyetor** dan **harga BTC sekarang** (terisi otomatis dari Binance); setoran per bulan, kurs, pelemahan rupiah, volatilitas, dan inflasi diambil dari sidebar.

Tiap jalur mengundi ATH dan bulan puncak, lalu harga BTC bergerak dari harga sekarang ke ATH (jembatan Brownian dengan volatilitas dari sidebar, tidak melewati ATH). Setoran dibeli di awal tiap bulan dari bulan ini sampai bulan puncak. Setoran yang sudah berjalan dianggap dibeli di harga dan kurs sekarang. Keluarannya: total disetor, nilai median dan rentang 90%, kelipatan setoran, BTC terkumpul, nilai riil, dan versi "naik tajam di akhir".

Ini nilai tepat di titik puncak; menjual sesudahnya bisa jauh lebih rendah.

Data historisnya hanya empat siklus, jadi rentangnya lebih sempit daripada ketidakpastian sebenarnya. Angka puncak lama di `PUNCAK_SIKLUS` adalah perkiraan; cek ulang bila perlu. Ini bukan ramalan.

## Data real-time

Saat aplikasi dibuka, data pasar diambil otomatis dan mengisi slider berikut. Semuanya masih bisa kamu ubah.

| Parameter | Diisi dari | Sumber (urutan coba) |
|---|---|---|
| Kurs awal | kurs USD/IDR terbaru | open.er-api.com, Frankfurter (BCE) |
| Volatilitas BTC | volatilitas realisasi 365 hari terakhir | Binance (cadangan: Kraken, CoinGecko) |
| Pelemahan rupiah | rata-rata 10 tahun terakhir | Frankfurter (BCE) |
| Volatilitas kurs | volatilitas realisasi 10 tahun terakhir | Frankfurter (BCE) |
| ATH sebelumnya (halaman puncak) | harga tertinggi di data | Binance (1000 hari), cadangan Kraken (720 hari) |

Harga BTC terkini ikut ditampilkan di bagian atas, termasuk berapa BTC yang setara dengan setoran bulananmu.

- **Perbarui data real-time** (sidebar) mengambil ulang datanya.
- **Jalankan simulasi** (halaman utama) menjalankan simulasi dengan parameter yang sedang terpasang. Menggeser slider tidak memicu simulasi ulang; hasil lama tetap tampil dengan peringatan sampai tombol ditekan lagi.
- Kalau sebuah sumber gagal, sumber berikutnya dicoba. Kalau semuanya gagal, angka bawaan dipakai dan ada pesan di sidebar.
- CAGR BTC tetap asumsi kamu. Data historis tidak bisa meramalkannya.

Mode terminal juga bisa memakai data real-time:

```bash
python simulasi_dca_btc.py --live
```

## Deploy ke Streamlit Community Cloud

1. Buka https://share.streamlit.io dan masuk dengan akun GitHub.
2. Pilih **Create app**, lalu repo ini, branch `main`, dan file utama `simulasi_dca_btc.py`.
3. Klik **Deploy**.

Ini alat hitung, bukan saran investasi.
