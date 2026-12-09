# Simulasi DCA Bitcoin

Simulasi Monte Carlo untuk menabung rupiah tetap setiap bulan ke Bitcoin, lengkap dengan:

- CAGR dan volatilitas BTC (dalam USD)
- jackpot berkala (bull run), versi permanen atau diikuti crash
- pelemahan rupiah terhadap USD yang ikut acak
- inflasi untuk nilai riil
- **data real-time**: harga BTC, kurs USD/IDR, volatilitas, dan pelemahan rupiah diambil langsung dari API publik (tanpa kunci)

## Menjalankan

```bash
pip install -r requirements.txt
streamlit run simulasi_dca_btc.py     # aplikasi dengan slider dan grafik
python simulasi_dca_btc.py            # tabel hasil di terminal
```

Angka default ada di kelas `Parameter` di bagian atas `simulasi_dca_btc.py`.

## Data real-time

Saat aplikasi dibuka, data pasar diambil otomatis dan mengisi slider berikut. Semuanya masih bisa kamu ubah.

| Parameter | Diisi dari | Sumber (urutan coba) |
|---|---|---|
| Kurs awal | kurs USD/IDR terbaru | open.er-api.com, Frankfurter (BCE) |
| Volatilitas BTC | volatilitas realisasi 365 hari terakhir | Binance (cadangan: Kraken, CoinGecko) |
| Pelemahan rupiah | rata-rata 10 tahun terakhir | Frankfurter (BCE) |
| Volatilitas kurs | volatilitas realisasi 10 tahun terakhir | Frankfurter (BCE) |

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
