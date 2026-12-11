#!/usr/bin/env python3

import os
import sys

import pandas as pd
import matplotlib.pyplot as plt

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "matmul_errors.csv"
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "plots_errors"

# Те же версии, что в graphs.py: naive, OMP (1, 2, 4), OMP+vectorization, CUDA.
VERSION_ORDER = [
    "naive",
    "omp_1t",
    "omp_2t",
    "omp_4t",
    "omp_simd_1t",
    "omp_simd_2t",
    "omp_simd_4t",
    "cuda_naive",
    "cuda_shared",
    "cuda_register",
]
SELECT = set(VERSION_ORDER)

METHOD_STYLE = {
    "naive": {"color": "black", "ls": "-", "marker": "o"},
    "omp": {"color": "C0", "ls": "-", "marker": "o"},
    "omp_simd": {"color": "C1", "ls": "--", "marker": "s"},
    "cuda_naive": {"color": "C3", "ls": ":", "marker": "^"},
    "cuda_shared": {"color": "C2", "ls": "-.", "marker": "D"},
    "cuda_register": {"color": "C4", "ls": ":", "marker": "v"},
}

FLT_EPSILON = 1.19e-7


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["threads"] = df["threads"].astype(int)
    df["M"] = df["M"].astype(int)
    df["N"] = df["N"].astype(int)
    for c in ("max_abs_err", "max_rel_err"):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    def mk_label(r):
        if r["method"].startswith("cuda"):
            return r["method"]
        return "{}_{}t".format(r["method"], r["threads"])

    df["label"] = df.apply(mk_label, axis=1)
    return df


def ordered_labels(labels):
    return sorted(
        labels,
        key=lambda s: VERSION_ORDER.index(s) if s in VERSION_ORDER else 99,
    )


def plot_metric(df, y_field, ylabel, out_path):
    sub = df[df["label"].isin(SELECT)]
    fig, ax = plt.subplots(figsize=(11, 6.5))

    for label in ordered_labels(sub["label"].unique()):
        g = sub[sub["label"] == label].sort_values("N")
        if g.empty:
            continue
        method = g["method"].iloc[0]
        style = METHOD_STYLE.get(method, {"color": "grey", "ls": "-", "marker": "x"})
        ax.plot(g["N"], g[y_field], marker=style["marker"], color=style["color"],
                linestyle=style["ls"], label=label)

    if y_field == "max_rel_err":
        ax.axhline(FLT_EPSILON, color="grey", lw=0.8, ls=":", label="FLT_EPSILON (2^-23)")

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    xs = sorted(sub["N"].unique())
    ax.set_xticks(xs)
    ax.set_xticklabels([str(v) for v in xs])

    ax.set_xlabel("N (размер квадратной матрицы N x N x N)")
    ax.set_ylabel(ylabel)
    ax.set_title("Matmul: " + ylabel)
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend(ncol=4, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print("  saved " + out_path)


def main() -> int:
    if not os.path.isfile(CSV_PATH):
        print("Файл не найден: " + CSV_PATH, file=sys.stderr)
        return 1
    os.makedirs(OUT_DIR, exist_ok=True)

    df = load_csv(CSV_PATH)
    print("Загружено {} строк из {}".format(len(df), CSV_PATH))

    plot_metric(
        df, "max_abs_err", "Максимальная абсолютная ошибка",
        os.path.join(OUT_DIR, "matmul_abs_err.png"),
    )
    plot_metric(
        df, "max_rel_err", "Максимальная относительная ошибка",
        os.path.join(OUT_DIR, "matmul_rel_err.png"),
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())