#!/usr/bin/env python3

import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "gelu_errors.csv"
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "plots_errors"

METHOD_STYLE = {
    "gelu_naive": {"color": "C0", "marker": "o", "ls": "-"},
    "gelu_ub": {"color": "C1", "marker": "s", "ls": "--"},
}


def load_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    if not os.path.isfile(CSV_PATH):
        print("Файл не найден: " + CSV_PATH, file=sys.stderr)
        return 1
    os.makedirs(OUT_DIR, exist_ok=True)

    rows = load_rows(CSV_PATH)
    if not rows:
        print("Пустой файл: " + CSV_PATH, file=sys.stderr)
        return 1

    all_n = sorted({int(row["N"]) for row in rows})

    for field, ylabel, fname in [
        ("max_abs_err", "Максимальная абсолютная ошибка", "gelu_abs_err"),
        ("max_rel_err", "Максимальная относительная ошибка", "gelu_rel_err"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 6))
        for method, style in METHOD_STYLE.items():
            method_rows = sorted(
                (row for row in rows if row["method"] == method),
                key=lambda row: int(row["N"]),
            )
            if not method_rows:
                continue
            xs = [int(row["N"]) for row in method_rows]
            ys = [float(row[field]) for row in method_rows]
            ax.plot(xs, ys, marker=style["marker"], color=style["color"],
                    ls=style["ls"], label=method)

        ax.set_xscale("log", base=2)
        ax.set_xticks(all_n)
        ax.set_xticklabels([str(n) for n in all_n])
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Длина вектора N")
        ax.set_title("Gelu: " + ylabel)
        ax.grid(True, which="both", ls=":", alpha=0.5)
        ax.legend()
        fig.tight_layout()
        out_path = os.path.join(OUT_DIR, fname + ".png")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print("saved " + out_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
