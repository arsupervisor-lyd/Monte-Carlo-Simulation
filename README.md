# Simulasi DCA Bitcoin

Simulasi Monte Carlo untuk menabung rupiah tetap setiap bulan ke Bitcoin, lengkap dengan:

- CAGR dan volatilitas BTC (dalam USD)
- jackpot berkala (bull run), versi permanen atau diikuti crash
- pelemahan rupiah terhadap USD yang ikut acak
- inflasi untuk nilai riil

## Menjalankan

```bash
pip install -r requirements.txt
streamlit run simulasi_dca_btc.py     # aplikasi dengan slider dan grafik
python simulasi_dca_btc.py            # tabel hasil di terminal
```

Angka default ada di kelas `Parameter` di bagian atas `simulasi_dca_btc.py`.

## Deploy ke Streamlit Community Cloud

1. Buka https://share.streamlit.io dan masuk dengan akun GitHub.
2. Pilih **Create app**, lalu repo ini, branch `main`, dan file utama `simulasi_dca_btc.py`.
3. Klik **Deploy**.

Ini alat hitung, bukan saran investasi.
