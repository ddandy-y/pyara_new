import csv
import random
from collections import defaultdict, Counter

INPUT_FILE = "metadata.tsv"
OUTPUT_FILE = "metadata_split.tsv"

TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

SEED = 42

random.seed(SEED)


def read_tsv(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        return list(reader), reader.fieldnames


def write_tsv(path, rows, fieldnames):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            delimiter="\t",
            quoting=csv.QUOTE_MINIMAL
        )
        writer.writeheader()
        writer.writerows(rows)

def split_group(rows, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1):
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-8

    rows = rows[:]
    random.shuffle(rows)
    n = len(rows)

    if n == 1:
        rows[0]["split"] = "train"
        return rows

    if n == 2:
        rows[0]["split"] = "train"
        rows[1]["split"] = "test"
        return rows

    if n < 10:
        n_train = max(1, round(n * train_ratio))
        n_val = max(1, round(n * val_ratio)) if n >= 3 else 0
        if n_train + n_val >= n:
            n_val = max(0, n - n_train - 1)
        n_test = n - n_train - n_val
    else:
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        n_test = n - n_train - n_val

        if n_val == 0:
            n_val = 1
            n_train -= 1
        if n_test == 0:
            n_test = 1
            n_train -= 1

    train_rows = rows[:n_train]
    val_rows = rows[n_train:n_train + n_val]
    test_rows = rows[n_train + n_val:]

    for row in train_rows:
        row["split"] = "train"
    for row in val_rows:
        row["split"] = "val"
    for row in test_rows:
        row["split"] = "test"

    return train_rows + val_rows + test_rows


def print_stats(rows):
    print("\n=== Общая статистика по split ===")
    split_counts = Counter(row["split"] for row in rows)
    for split, count in sorted(split_counts.items()):
        print(f"{split}: {count}")

    print("\n=== Статистика по algorithm_id и split ===")
    algo_split_counts = defaultdict(Counter)
    for row in rows:
        algo_split_counts[row["algorithm_id"]][row["split"]] += 1

    for algorithm_id in sorted(algo_split_counts.keys()):
        c = algo_split_counts[algorithm_id]
        total = sum(c.values())
        print(
            f"{algorithm_id:>6} | total={total:<6} "
            f"train={c['train']:<6} val={c['val']:<6} test={c['test']:<6}"
        )

    print("\n=== Статистика по class_name и split ===")
    class_split_counts = defaultdict(Counter)
    for row in rows:
        class_split_counts[row["class_name"]][row["split"]] += 1

    for class_name in sorted(class_split_counts.keys()):
        c = class_split_counts[class_name]
        total = sum(c.values())
        print(
            f"{class_name:>6} | total={total:<6} "
            f"train={c['train']:<6} val={c['val']:<6} test={c['test']:<6}"
        )


def main():
    rows, fieldnames = read_tsv(INPUT_FILE)

    if "split" not in fieldnames:
        fieldnames = fieldnames + ["split"]

    grouped = defaultdict(list)
    for row in rows:
        algorithm_id = row["algorithm_id"].strip()
        grouped[algorithm_id].append(row)

    result_rows = []
    for algorithm_id, group_rows in grouped.items():
        split_rows = split_group(
            group_rows,
            train_ratio=TRAIN_RATIO,
            val_ratio=VAL_RATIO,
            test_ratio=TEST_RATIO,
        )
        result_rows.extend(split_rows)

    write_tsv(OUTPUT_FILE, result_rows, fieldnames)
    print(f"Готово: {OUTPUT_FILE}")
    print_stats(result_rows)


if __name__ == "__main__":
    main()
