#!/usr/bin/env python3

import os
import sys
import pandas as pd
import matplotlib.pyplot as plt

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "softmax_errors.csv"
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "plots_errors"

METHOD_STYLE = {
    "naive": {"color": "black", "ls": "-", "marker": "o"},
    "omp": {"color": "C0", "ls": "-", "marker": "o"},
    "omp_simd": {"color": "C1", "ls": "--", "marker": "s"},
    "cuda_naive": {"color": "C3", "ls": ":", "marker": "^"},
    "cuda_stride": {"color": "C2", "ls": "-.", "marker": "D"},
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


def plot_metric(df, group, x_field, y_field, ylabel, out_path):
    sub = df[df["group"] == group]
    fig, ax = plt.subplots(figsize=(11, 6.5))

    labels = sorted(
        sub["label"].unique(),
        key=lambda s: (
            [
                "naive",
                "omp_1t",
                "omp_2t",
                "omp_4t",
                "omp_10t",
                "omp_12t",
                "omp_simd_1t",
                "omp_simd_2t",
                "omp_simd_4t",
                "omp_simd_10t",
                "omp_simd_12t",
                "cuda_naive",
                "cuda_stride",
            ].index(s)
            if s
            in [
                "naive",
                "omp_1t",
                "omp_2t",
                "omp_4t",
                "omp_10t",
                "omp_12t",
                "omp_simd_1t",
                "omp_simd_2t",
                "omp_simd_4t",
                "omp_simd_10t",
                "omp_simd_12t",
                "cuda_naive",
                "cuda_stride",
            ]
            else 99
        ),
    )

    for label in labels:
        g = sub[sub["label"] == label].sort_values(x_field)
        if g.empty:
            continue
        method = g["method"].iloc[0]
        style = METHOD_STYLE.get(method, {"color": "grey", "ls": "-", "marker": "x"})
        alpha = 0.30 if method in ("omp", "omp_simd") and "1t" not in label else 1.0
        ax.plot(
            g[x_field],
            g[y_field],
            marker=style["marker"],
            color=style["color"],
            linestyle=style["ls"],
            alpha=alpha,
            label=label,
        )

    if y_field == "max_rel_err":
        ax.axhline(
            FLT_EPSILON, color="grey", lw=0.8, ls=":", label="FLT_EPSILON (2^-23)"
        )

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    xs = sorted(sub[x_field].unique())
    ax.set_xticks(xs)
    ax.set_xticklabels([str(v) for v in xs])

    xlabel = "N (длина строки)" if x_field == "N" else "M (число строк)"
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(group + ": " + ylabel)
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend(ncol=3, fontsize=8, loc="best")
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
    print("Группы: {}".format(sorted(df["group"].unique())))

    for group in sorted(df["group"].unique()):
        x_field = "N" if group.startswith("Fixed_M") else "M"

        plot_metric(
            df,
            group,
            x_field,
            "max_abs_err",
            "Максимальная абсолютная ошибка",
            os.path.join(OUT_DIR, group + "_abs_err.png"),
        )
        plot_metric(
            df,
            group,
            x_field,
            "max_rel_err",
            "Максимальная относительная ошибка",
            os.path.join(OUT_DIR, group + "_rel_err.png"),
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
