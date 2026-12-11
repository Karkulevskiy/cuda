#!/usr/bin/env python3

import os
import sys

import pandas as pd
import matplotlib.pyplot as plt

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "matmul_metrics.csv"
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "plots"

# Размеры для графика масштабируемости OpenMP (1.6.7, График 4).
# small / medium / large среди квадратных размеров N x N x N.
SCALING_SIZES = [256, 1024, 4096]

# По спеке (раздел 4): naive, OMP (1, 2, 4), OMP+vectorization, CUDA.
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


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["threads"] = df["threads"].astype(int)
    df["M"] = df["M"].astype(int)
    df["N"] = df["N"].astype(int)
    for c in ("time_ms", "speedup", "gflops", "gbps"):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    def mk_label(r):
        if r["method"].startswith("cuda"):
            return r["method"]
        if r["method"] == "naive":
            return "naive"
        return "{}_{}t".format(r["method"], r["threads"])

    df["label"] = df.apply(mk_label, axis=1)
    return df


def ordered_labels(labels):
    return sorted(
        labels,
        key=lambda s: VERSION_ORDER.index(s) if s in VERSION_ORDER else 99,
    )


def plot_vs_size(df, y_field, ylabel, out_path):
    """Графики 1-3: зависимость метрики от размера N (квадратные N x N x N)."""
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

    ax.set_xscale("log", base=2)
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


def plot_scaling(df, out_path):
    """График 4: масштабируемость OpenMP, ускорение от числа потоков."""
    omp = df[df["method"].isin(("omp", "omp_simd"))]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), sharey=True)

    for ax, method in zip(axes, ("omp", "omp_simd")):
        sub = omp[omp["method"] == method]
        title = method if method == "omp" else "omp_simd"
        for n in SCALING_SIZES:
            g = sub[sub["N"] == n].sort_values("threads")
            if g.empty:
                continue
            base = g["time_ms"].iloc[0]  # время при 1 потоке
            speedup = base / g["time_ms"]
            ax.plot(g["threads"], speedup, marker="o", label="N = {}".format(n))
        ax.set_title(title)
        ax.set_xlabel("Число потоков OpenMP")
        ax.grid(True, ls=":", alpha=0.5)
        ax.legend(fontsize=9)

    axes[0].set_ylabel("Ускорение (относительно 1 потока)")
    fig.suptitle("Масштабируемость OpenMP (ускорение от числа потоков)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print("  saved " + out_path)


def tables_md(df, out_path):
    """Таблицы 1.6.6: время / GFLOPS / GB/s / ускорение (строки=размеры, столбцы=версии)."""
    sub = df[df["label"].isin(SELECT)].copy()
    cols = {"time_ms": "Время t (мс)", "gflops": "GFLOPS", "gbps": "GB/s",
            "speedup": "Ускорение S"}

    def row_for_size(n, field):
        row = sub[sub["N"] == n]
        vals = {}
        for label in VERSION_ORDER:
            v = row.loc[row["label"] == label, field]
            vals[label] = v.iloc[0] if not v.empty else float("nan")
        return vals

    sizes = sorted(sub["N"].unique())
    with open(out_path, "w") as f:
        f.write("# Таблицы замеров (Matmul, 1.6.6)\n\n")
        for field, caption in cols.items():
            f.write("### Таблица: {}\n\n".format(caption))
            f.write("| Размер N |" + " | ".join(VERSION_ORDER) + " |\n")
            f.write("|---:|" + "---|" * len(VERSION_ORDER) + "\n")
            for n in sizes:
                vals = row_for_size(n, field)
                cells = ["{:g}".format(vals[l]) if vals[l] == vals[l] else "-"
                         for l in VERSION_ORDER]
                f.write("| {} | ".format(n) + " | ".join(cells) + " |\n")
            f.write("\n\n")
    print("  saved " + out_path)


def main() -> int:
    if not os.path.isfile(CSV_PATH):
        print("Файл не найден: " + CSV_PATH, file=sys.stderr)
        return 1
    os.makedirs(OUT_DIR, exist_ok=True)

    df = load_csv(CSV_PATH)
    print("Загружено {} строк из {}".format(len(df), CSV_PATH))

    plot_vs_size(df, "gflops", "Производительность (GFLOPS)",
                 os.path.join(OUT_DIR, "matmul_gflops.png"))
    plot_vs_size(df, "gbps", "Пропускная способность (GB/s)",
                 os.path.join(OUT_DIR, "matmul_gbps.png"))
    plot_vs_size(df, "time_ms", "Время выполнения (мс)",
                 os.path.join(OUT_DIR, "matmul_time.png"))
    plot_scaling(df, os.path.join(OUT_DIR, "matmul_omp_scalability.png"))
    tables_md(df, os.path.join(OUT_DIR, "tables_1_6_6.md"))

    return 0


if __name__ == "__main__":
    sys.exit(main())