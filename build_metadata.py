import os
import csv

# 👉 УКАЖИ СВОЙ ПУТЬ К ДАТАСЕТУ
DATASET_ROOT = "/mnt/c/Users/Регина Исламова/OneDrive/Рабочий стол/archive/final_dataset"
REAL_DIR = os.path.join(DATASET_ROOT, "Real")
FAKE_DIR = os.path.join(DATASET_ROOT, "Fake")

OUTPUT_FILE = "metadata.tsv"

# --- соответствие алгоритмов ---
ALG_INFO = {
    "1": ("TTS.4", "Multi-Tacotron-Voice-Cloning"),
    "2": ("TTS.4", "gTTS"),
    "3": ("TTS.4", "ЦРТ API"),
    "4": ("TTS.1", "eSpeak"),
    "5": ("TTS.3", "RHVoice"),
    "6": ("TTS.5", "MMS-TTS"),
    "7": ("TTS.4", "СберСалют"),
    "8": ("VC.2", "Respeecher"),
    "9": ("VC.2", "RVC"),
    "10": ("TTS.2", "Festival"),
}

rows = []

# --- REAL ---
print("Processing REAL...")
for fname in os.listdir(REAL_DIR):
    if not fname.endswith(".wav"):
        continue

    rows.append({
        "filepath": f"Real/{fname}",
        "filename": fname,
        "label_bin": 0,
        "class_name": "real",
        "algorithm_id": "real",
        "algorithm_name": "Real speech",
        "split": "",
        "text": "",
        "duration_sec": ""
    })

# --- FAKE ---
print("Processing FAKE...")
for fname in os.listdir(FAKE_DIR):
    if not fname.endswith(".wav"):
        continue

    try:
        # alg_1_123.wav
        parts = fname.replace(".wav", "").split("_")
        alg_id = parts[1]  # номер алгоритма

        class_name, alg_name = ALG_INFO.get(alg_id, ("unknown", "unknown"))

        rows.append({
            "filepath": f"Fake/{fname}",
            "filename": fname,
            "label_bin": 1,
            "class_name": class_name,
            "algorithm_id": f"alg{alg_id}",
            "algorithm_name": alg_name,
            "split": "",
            "text": "",
            "duration_sec": ""
        })

    except Exception as e:
        print(f"Ошибка с файлом {fname}: {e}")

# --- Сохранение ---
print(f"Saving {len(rows)} rows...")

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "filepath",
            "filename",
            "label_bin",
            "class_name",
            "algorithm_id",
            "algorithm_name",
            "split",
            "text",
            "duration_sec"
        ],
        delimiter="\t"
    )

    writer.writeheader()
    writer.writerows(rows)

print(f"Готово! Файл сохранен как {OUTPUT_FILE}")
