import os
import csv
import random
from datetime import datetime
from collections import Counter

import librosa
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

from pyara.config import CFG
from pyara.model import MFCCModel
from pyara.audio_prepare import MFCC_spec, cut_if_necessary, right_pad_if_necessary


DATASET_ROOT = "/mnt/c/Users/Регина Исламова/OneDrive/Рабочий стол/archive/final_dataset"
METADATA_FILE = "metadata_split.tsv"
OUTPUT_DIR = "training_runs"

NUM_EPOCHS = 8
BATCH_SIZE = 16
LEARNING_RATE = 1e-4

MAX_TRAIN_SAMPLES = 20000
MAX_VAL_SAMPLES = 4000

SEED = 42
NUM_WORKERS = 0

USE_AUGMENTATION = True
USE_WEIGHTED_SAMPLER = True


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_metrics_csv(csv_path: str, rows: list[dict]):
    fieldnames = [
        "epoch",
        "train_loss",
        "train_acc",
        "train_precision",
        "train_recall",
        "train_f1",
        "train_roc_auc",
        "val_loss",
        "val_acc",
        "val_precision",
        "val_recall",
        "val_f1",
        "val_roc_auc",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_metadata(metadata_file: str):
    with open(metadata_file, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        return list(reader)


def select_split(rows, split_name: str):
    return [row for row in rows if row["split"] == split_name]


def compute_metrics(y_true, y_pred, y_prob):
    acc = sum(int(t == p) for t, p in zip(y_true, y_pred)) / len(y_true)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    try:
        roc_auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        roc_auc = 0.0

    return {
        "acc": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
    }


def augment_audio(audio_np: np.ndarray, sr: int) -> np.ndarray:
    """Легкая аугментация только для train."""
    x = audio_np.copy()

    # Случайный gain
    if random.random() < 0.5:
        gain = random.uniform(0.8, 1.2)
        x = x * gain

    # Слабый шум
    if random.random() < 0.5:
        noise_scale = random.uniform(0.0005, 0.003)
        noise = np.random.randn(len(x)) * noise_scale
        x = x + noise

    # Небольшой циклический сдвиг
    if random.random() < 0.3 and len(x) > 100:
        shift = random.randint(0, min(len(x) // 10, sr // 5))
        x = np.roll(x, shift)

    # Pitch shift: редко, чтобы не тормозить слишком сильно
    if random.random() < 0.2:
        steps = random.uniform(-1.0, 1.0)
        x = librosa.effects.pitch_shift(x, sr=sr, n_steps=steps)

    # Обрезаем амплитуду в допустимый диапазон
    x = np.clip(x, -1.0, 1.0).astype(np.float32)
    return x


class AudioDataset(Dataset):
    def __init__(self, metadata_rows, root_dir, augment=False):
        self.rows = metadata_rows
        self.root_dir = root_dir
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]

        relative_path = row["filepath"]
        label = int(row["label_bin"])
        full_path = os.path.join(self.root_dir, relative_path)

        audio_np, _ = librosa.load(full_path, sr=CFG.SAMPLE_RATE)

        if self.augment:
            audio_np = augment_audio(audio_np, CFG.SAMPLE_RATE)

        signal = torch.from_numpy(audio_np).float().unsqueeze(0)

        spec = MFCC_spec(signal)
        spec = cut_if_necessary(spec, CFG.width)
        spec = right_pad_if_necessary(spec, CFG.width)

        return spec, torch.tensor(label, dtype=torch.long)


def build_weighted_sampler(rows):
    """
    Веса по algorithm_id:
    редкие алгоритмы получают больший вес.
    """
    algo_counts = Counter(row["algorithm_id"] for row in rows)
    sample_weights = []

    for row in rows:
        algo = row["algorithm_id"]
        weight = 1.0 / algo_counts[algo]
        sample_weights.append(weight)

    sample_weights = torch.DoubleTensor(sample_weights)

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )
    return sampler


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()

    total_loss = 0.0
    total_samples = 0

    all_true = []
    all_pred = []
    all_prob = []

    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()

        logits = model(batch_x)
        loss = criterion(logits, batch_y)

        loss.backward()
        optimizer.step()

        probs = torch.softmax(logits, dim=1)[:, 1]
        preds = torch.argmax(logits, dim=1)

        total_loss += loss.item() * batch_x.size(0)
        total_samples += batch_x.size(0)

        all_true.extend(batch_y.cpu().numpy().tolist())
        all_pred.extend(preds.cpu().numpy().tolist())
        all_prob.extend(probs.detach().cpu().numpy().tolist())

    avg_loss = total_loss / total_samples
    metrics = compute_metrics(all_true, all_pred, all_prob)
    metrics["loss"] = avg_loss
    return metrics


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_true = []
    all_pred = []
    all_prob = []

    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        logits = model(batch_x)
        loss = criterion(logits, batch_y)

        probs = torch.softmax(logits, dim=1)[:, 1]
        preds = torch.argmax(logits, dim=1)

        total_loss += loss.item() * batch_x.size(0)
        total_samples += batch_x.size(0)

        all_true.extend(batch_y.cpu().numpy().tolist())
        all_pred.extend(preds.cpu().numpy().tolist())
        all_prob.extend(probs.detach().cpu().numpy().tolist())

    avg_loss = total_loss / total_samples
    metrics = compute_metrics(all_true, all_pred, all_prob)
    metrics["loss"] = avg_loss
    return metrics


def main():
    set_seed(SEED)

    device = CFG.device
    print(f"Using device: {device}")

    rows = read_metadata(METADATA_FILE)
    train_rows = select_split(rows, "train")
    val_rows = select_split(rows, "val")

    random.shuffle(train_rows)
    random.shuffle(val_rows)

    train_rows = train_rows[:MAX_TRAIN_SAMPLES]
    val_rows = val_rows[:MAX_VAL_SAMPLES]

    print("Train label distribution:", Counter(row["label_bin"] for row in train_rows))
    print("Val label distribution:", Counter(row["label_bin"] for row in val_rows))
    print("Train algorithm distribution:", Counter(row["algorithm_id"] for row in train_rows))
    print("Val algorithm distribution:", Counter(row["algorithm_id"] for row in val_rows))

    print(f"Train samples: {len(train_rows)}")
    print(f"Val samples: {len(val_rows)}")

    train_dataset = AudioDataset(train_rows, DATASET_ROOT, augment=USE_AUGMENTATION)
    val_dataset = AudioDataset(val_rows, DATASET_ROOT, augment=False)

    sampler = build_weighted_sampler(train_rows) if USE_WEIGHTED_SAMPLER else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    model = MFCCModel().to(device)

    # Бинарные классы у нас почти сбалансированы, поэтому обычный NLLLoss пока ок
    criterion = nn.NLLLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    run_name = datetime.now().strftime("run_improved_%Y%m%d_%H%M%S")
    run_dir = os.path.join(OUTPUT_DIR, run_name)
    ensure_dir(run_dir)

    metrics_rows = []
    best_val_loss = float("inf")
    best_model_path = os.path.join(run_dir, "best_model.pt")
    last_model_path = os.path.join(run_dir, "last_model.pt")
    metrics_csv_path = os.path.join(run_dir, "metrics.csv")

    for epoch in range(1, NUM_EPOCHS + 1):
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch}/{NUM_EPOCHS} | "
            f"train_loss={train_metrics['loss']:.4f} "
            f"train_acc={train_metrics['acc']:.4f} "
            f"train_f1={train_metrics['f1']:.4f} "
            f"train_auc={train_metrics['roc_auc']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['acc']:.4f} "
            f"val_f1={val_metrics['f1']:.4f} "
            f"val_auc={val_metrics['roc_auc']:.4f}"
        )

        metrics_rows.append({
            "epoch": epoch,
            "train_loss": round(train_metrics["loss"], 6),
            "train_acc": round(train_metrics["acc"], 6),
            "train_precision": round(train_metrics["precision"], 6),
            "train_recall": round(train_metrics["recall"], 6),
            "train_f1": round(train_metrics["f1"], 6),
            "train_roc_auc": round(train_metrics["roc_auc"], 6),
            "val_loss": round(val_metrics["loss"], 6),
            "val_acc": round(val_metrics["acc"], 6),
            "val_precision": round(val_metrics["precision"], 6),
            "val_recall": round(val_metrics["recall"], 6),
            "val_f1": round(val_metrics["f1"], 6),
            "val_roc_auc": round(val_metrics["roc_auc"], 6),
        })
        save_metrics_csv(metrics_csv_path, metrics_rows)

        torch.save(model.state_dict(), last_model_path)

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(model.state_dict(), best_model_path)
            print(f"Saved best model -> {best_model_path}")

    print("\nImproved training finished.")
    print(f"Metrics CSV: {metrics_csv_path}")
    print(f"Best model:  {best_model_path}")
    print(f"Last model:  {last_model_path}")


if __name__ == "__main__":
    main()
