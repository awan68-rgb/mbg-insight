
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ==================================================
# 1. MEMUAT MODEL DAN TOKENIZER
# ==================================================

model_path = "model_terbaik_indobert"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)

model.eval()

print("Model berhasil dimuat!")
print("Tokenizer berhasil dimuat!")
print("Label:", model.config.id2label)


# ==================================================
# 2. DAFTAR TEKS YANG AKAN DIUJI
# ==================================================

daftar_teks = [
    "mbg bikin orang sukses tapi bohong",
    "Program MBG justru menimbulkan banyak masalah dan merugikan masyarakat.",
    "Program MBG sangat membantu masyarakat."
]

# ==================================================
# 3. PROSES PREDIKSI
# ==================================================

for nomor, teks in enumerate(daftar_teks, start=1):

    # Tokenisasi teks
    inputs = tokenizer(
        teks,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    # Melakukan prediksi
    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)

    # Mengambil hasil prediksi
    prediksi = torch.argmax(probabilities, dim=1).item()
    hasil_sentimen = model.config.id2label[prediksi]

    # Menampilkan hasil
    print("\n========================================")
    print(f"             PENGUJIAN {nomor}")
    print("========================================")

    print("Teks:", teks)
    print("Prediksi Sentimen:", hasil_sentimen)

    print("\nProbabilitas Setiap Kelas:")

    for i, prob in enumerate(probabilities[0]):
        label = model.config.id2label[i]
        persentase = prob.item() * 100

        print(f"{label}: {persentase:.2f}%")

print("\n========================================")
print("SELURUH PENGUJIAN SELESAI")
print("========================================")
