# MBG Insight

Platform analisis sentimen opini publik terhadap Program Makan Bergizi Gratis (MBG) di media sosial X. Proyek ini membandingkan Machine Learning klasik, RNN family, dan Transformer, lalu menyajikan model terbaik lewat aplikasi web Streamlit.

**Demo:** https://mbg-insight-nkt9eyyog5ubpjahxfhlwd.streamlit.app/

## Ringkasan

- **Masalah:** mengklasifikasikan tweet tentang MBG ke tiga sentimen: negatif, netral, positif.
- **Data:** 840 tweet mentah dari X (7 Oktober sampai 18 November 2026). Data berlabel untuk Transformer dan aplikasi berjumlah 836 tweet: negatif 217, netral 442, positif 177.
- **Pembagian data:** stratified 70% Train, 15% Validation, 15% Test, seed 42.
- **Metrik utama:** Macro F1, karena kelas tidak seimbang (netral sekitar 53%).
- **Model terbaik:** IndoBERT tuned (learning rate 3e-5, max length 160, 4 epoch, batch 8).

## Hasil

| Peringkat dan model | Macro F1 Val | Macro F1 Test | Accuracy Test |
| --- | --- | --- | --- |
| 1. IndoBERT | 0,8223 | 0,7603 | 0,7698 |
| 2. BiLSTM | 0,7847 | 0,7257 | 0,7381 |
| 3. IndoBERTweet | 0,7610 | 0,7112 | 0,7222 |
| 4. LinearSVC + TF-IDF | 0,6801 | 0,6933 | 0,7345 |
| 5. Naive Bayes + TF-IDF | 0,6953 | 0,6863 | 0,7168 |
| 6. Logistic Regression + TF-IDF | 0,7050 | 0,6805 | 0,7080 |
| 7. XLM-RoBERTa | 0,6917 | 0,6605 | 0,6587 |
| 8. Simple RNN | 0,3340 | 0,3329 | 0,3413 |
| 9. LSTM | 0,2175 | 0,2175 | 0,4841 |

F1 per kelas IndoBERT pada data Test: negatif 0,746, netral 0,794, positif 0,741.

Target internal Macro F1 dan Accuracy minimal 0,80 belum tercapai. Penyebab utama: data kecil (Test 126 tweet), kelas tidak seimbang, label ambigu antara netral dan negatif, serta overfitting.

Catatan: tiap pendekatan memakai versi pembersihan data yang sedikit berbeda (klasik 747, RNN 840, Transformer 836 tweet), sehingga perbandingan antar pendekatan bersifat indikatif.

## Fitur aplikasi

- **Dashboard:** statistik dataset berlabel (jumlah per sentimen, tren harian, kata kunci, post terbaru).
- **Analisis satu post:** label sentimen, confidence, dan probabilitas tiga kelas.
- **Analisis batch CSV:** unggah CSV (pemisah koma atau titik koma), pilih kolom teks, unduh hasil.
- **Riwayat analisis:** disimpan di Supabase, dapat difilter dan diunduh sebagai CSV.

Aplikasi menjalankan IndoBERT di CPU dengan panjang token maksimum 128. Input teks 10 sampai 5.000 karakter.

## Struktur proyek

- `app.py`, `persistence.py`, dan `test_*.py`: aplikasi, penyimpanan riwayat, dan pengujian.
- `notebooks/`: notebook analisis dan pelatihan.
- `data/`: dataset.
- `model_terbaik_indobert/` dan `model_rnn/`: model yang digunakan atau dihasilkan proyek.
- `hasil_eksperimen/`, `hasil_transformer/`, dan `visualisasi_data/`: keluaran eksperimen dan grafik.

## Menjalankan secara lokal

```bash
git clone https://github.com/awan68-rgb/mbg-insight.git
cd mbg-insight
pip install -r requirements.txt
streamlit run app.py
```

Konfigurasi Supabase diatur melalui `.streamlit/secrets.toml`. Tanpa konfigurasi tersebut, riwayat analisis bersama tidak tersimpan.

## Metodologi

- **ML klasik:** TF-IDF dengan GridSearchCV 5-fold (metrik Macro F1) untuk Naive Bayes, SVM (LinearSVC), dan Logistic Regression.
- **RNN family:** Simple RNN, LSTM, dan BiLSTM dengan embedding dilatih dari awal, tokenizer dari data Train saja, padding 100 token, class weight, dan Early Stopping.
- **Transformer:** fine-tuning IndoBERT, IndoBERTweet, dan XLM-RoBERTa dengan teks hampir mentah, class weight pada loss, dan Early Stopping berdasarkan Validation.
- Data Test hanya dipakai untuk evaluasi akhir, tidak untuk tuning.

## Keterbatasan

- Data kecil dan hanya mewakili pengguna X pada periode pengumpulan data.
- Label belum diaudit oleh dua anotator (Cohen's Kappa).
- Model hanya mendukung bahasa Indonesia. Teks bahasa lain tetap diberi label tetapi tidak akurat.
- Confidence model cenderung tinggi walau prediksi salah (overfitting), sehingga hasil sebaiknya ditinjau manusia.
- Aplikasi merupakan prototype untuk demonstrasi, bukan sistem produksi.

## Pengembangan selanjutnya

- Menambah data berlabel, terutama kelas positif.
- Menyamakan versi label dan indeks split antar pendekatan.
- Mengaudit label dengan dua anotator.
- Menguji pretrained embedding untuk RNN.
- Mengevaluasi model pada tweet baru.
