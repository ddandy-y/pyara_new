import os
import csv
from collections import defaultdict, Counter

import librosa
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from pyara.config import CFG
from pyara.model import MFCCModel
from pyara.audio_prepare import MFCC_spec, cut_if_necessary, right_pad_if_necessary


DATASET_ROOT = "/mnt/c/Users/Регина Исламова/OneDrive/Рабочий стол/archive/final_dataset"
METADATA_FILE = "metadata_split.tsv"

# Укажи свой путь к лучшей модели:
MODEL_PATH = "training_runs/run_improved_20260412_140625/best_model.pt"

BATCH_SIZE = 16
NUM_WORKERS = 0


class AudioDataset(Dataset):
    def __init__(self, metadata_rows, root_dir):
        self.rows = metadata_rows
        self.root_dir = root_dir

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]

        relative_path = row["filepath"]
        label = int(row["label_bin"])
        full_path = os.path.join(self.root_dir, relative_path)

        audio_np, _ = librosa.load(full_path, sr=CFG.SAMPLE_RATE)
        signal = torch.from_numpy(audio_np).float().unsqueeze(0)

        spec = MFCC_spec(signal)
        spec = cut_if_necessary(spec, CFG.width)
        spec = right_pad_if_necessary(spec, CFG.width)

        return spec, torch.tensor(label, dtype=torch.long), row["class_name"], row["algorithm_id"]


def read_metadata(metadata_file: str):
    with open(metadata_file, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        return list(reader)


def select_split(rows, split_name: str):
    return [row for row in rows if row["split"] == split_name]


def safe_roc_auc(y_true, y_prob):
    try:
        return roc_auc_score(y_true, y_prob)
    except ValueError:
        return None


def compute_metrics(y_true, y_pred, y_prob):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": safe_roc_auc(y_true, y_prob),
    }


@torch.no_grad()
def evaluate_model(model, loader, device):
    model.eval()

    all_true = []
    all_pred = []
    all_prob = []

    class_data = defaultdict(lambda: {"y_true": [], "y_pred": [], "y_prob": []})
    algo_data = defaultdict(lambda: {"y_true": [], "y_pred": [], "y_prob": []})

    for batch_x, batch_y, batch_class_name, batch_algorithm_id in loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        logits = model(batch_x)
        probs = torch.softmax(logits, dim=1)[:, 1]
        preds = torch.argmax(logits, dim=1)

        y_true = batch_y.cpu().numpy().tolist()
        y_pred = preds.cpu().numpy().tolist()
        y_prob = probs.cpu().numpy().tolist()

        all_true.extend(y_true)
        all_pred.extend(y_pred)
        all_prob.extend(y_prob)

        for i in range(len(y_true)):
            class_name = batch_class_name[i]
            algorithm_id = batch_algorithm_id[i]

            class_data[class_name]["y_true"].append(y_true[i])
            class_data[class_name]["y_pred"].append(y_pred[i])
            class_data[class_name]["y_prob"].append(y_prob[i])

            algo_data[algorithm_id]["y_true"].append(y_true[i])
            algo_data[algorithm_id]["y_pred"].append(y_pred[i])
            algo_data[algorithm_id]["y_prob"].append(y_prob[i])

    overall_metrics = compute_metrics(all_true, all_pred, all_prob)

    per_class_metrics = {}
    for class_name, values in class_data.items():
        per_class_metrics[class_name] = compute_metrics(
            values["y_true"], values["y_pred"], values["y_prob"]
        )

    per_algo_metrics = {}
    for algorithm_id, values in algo_data.items():
        per_algo_metrics[algorithm_id] = compute_metrics(
            values["y_true"], values["y_pred"], values["y_prob"]
        )

    return overall_metrics, per_class_metrics, per_algo_metrics, Counter(all_true), Counter(all_pred)


def print_metrics(title, metrics_dict):
    print(f"\n=== {title} ===")
    for key, value in metrics_dict.items():
        if value is None:
            print(f"{key}: None")
        else:
            print(f"{key}: {value:.4f}")


def print_group_metrics(title, metrics_by_group):
    print(f"\n=== {title} ===")
    for group_name in sorted(metrics_by_group.keys()):
        m = metrics_by_group[group_name]
        roc_auc = "None" if m["roc_auc"] is None else f"{m['roc_auc']:.4f}"
        print(
            f"{group_name:>6} | "
            f"acc={m['accuracy']:.4f} "
            f"prec={m['precision']:.4f} "
            f"rec={m['recall']:.4f} "
            f"f1={m['f1']:.4f} "
            f"auc={roc_auc}"
        )


def main():
    device = CFG.device
    print(f"Using device: {device}")

    rows = read_metadata(METADATA_FILE)
    test_rows = select_split(rows, "test")

    print(f"Test samples: {len(test_rows)}")
    print("Test label distribution:", Counter(row["label_bin"] for row in test_rows))
    print("Test class distribution:", Counter(row["class_name"] for row in test_rows))
    print("Test algorithm distribution:", Counter(row["algorithm_id"] for row in test_rows))

    test_dataset = AudioDataset(test_rows, DATASET_ROOT)
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    model = MFCCModel().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    overall_metrics, per_class_metrics, per_algo_metrics, y_true_dist, y_pred_dist = evaluate_model(
        model, test_loader, device
    )

    print("\nTrue label distribution:", y_true_dist)
    print("Pred label distribution:", y_pred_dist)

    print_metrics("Overall test metrics", overall_metrics)
    print_group_metrics("Per-class metrics", per_class_metrics)
    print_group_metrics("Per-algorithm metrics", per_algo_metrics)


if __name__ == "__main__":
    main()
