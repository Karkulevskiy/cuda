#!/usr/bin/env python3
import os
import sys
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "gelu_metrics.csv"
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "plots"

METHOD_STYLE = {
    "gelu_naive": {"color": "C0", "marker": "o", "ls": "-", "label": "gelu_naive"},
    "gelu_ub": {"color": "C1", "marker": "s", "ls": "--", "label": "gelu_ub"},
    "gelu_builtin": {
        "color": "C2",
        "marker": "^",
        "ls": ":",
        "label": "gelu_builtin (ref)",
    },
}


def load_rows(path: str):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_net_time(rows, out_path):
    fig, ax = plt.subplots(figsize=(10, 6))
    for method, style in METHOD_STYLE.items():
        method_rows = sorted(
            (r for r in rows if r["method"] == method), key=lambda r: int(r["N"])
        )
        if not method_rows:
            continue
        t0 = float(method_rows[0]["time_ms"])  # t при N=64
        xs = [int(r["N"]) for r in method_rows]
        ys = [float(r["time_ms"]) - t0 for r in method_rows]
        ax.plot(
            xs,
            ys,
            marker=style["marker"],
            color=style["color"],
            ls=style["ls"],
            label=style["label"],
        )

    all_n = sorted({int(r["N"]) for r in rows})
    ax.set_xscale("log", base=2)
    ax.set_xticks(all_n)
    ax.set_xticklabels([str(n) for n in all_n])
    ax.set_ylabel("t(N) − t(N=64), мс")
    ax.set_xlabel("Длина вектора N")
    ax.set_title("Gelu: чистое время обработки (без фикс. overhead симулятора)")
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print("saved " + out_path)


def plot_metric(rows, field: str, ylabel: str, out_path: str):
    fig, ax = plt.subplots(figsize=(10, 6))
    for method, style in METHOD_STYLE.items():
        method_rows = sorted(
            (r for r in rows if r["method"] == method), key=lambda r: int(r["N"])
        )
        if not method_rows:
            continue
        xs = [int(r["N"]) for r in method_rows]
        ys = [float(r[field]) for r in method_rows]
        ax.plot(
            xs,
            ys,
            marker=style["marker"],
            color=style["color"],
            ls=style["ls"],
            label=style["label"],
        )

    all_n = sorted({int(r["N"]) for r in rows})
    ax.set_xscale("log", base=2)
    ax.set_xticks(all_n)
    ax.set_xticklabels([str(n) for n in all_n])
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Длина вектора N")
    ax.set_title("Gelu: " + ylabel)
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print("saved " + out_path)


def main() -> int:
    if not os.path.isfile(CSV_PATH):
        print("Файл не найден: " + CSV_PATH, file=sys.stderr)
        return 1
    os.makedirs(OUT_DIR, exist_ok=True)

    rows = load_rows(CSV_PATH)
    if not rows:
        print("Пустой файл: " + CSV_PATH, file=sys.stderr)
        return 1

    plot_metric(
        rows, "time_ms", "Время выполнения (мс)", os.path.join(OUT_DIR, "gelu_time.png")
    )

    plot_metric(
        rows,
        "gflops",
        "Производительность (GFLOPS)",
        os.path.join(OUT_DIR, "gelu_gflops.png"),
    )

    plot_metric(
        rows,
        "gbps",
        "Пропускная способность (GB/s)",
        os.path.join(OUT_DIR, "gelu_gbps.png"),
    )

    plot_metric(rows, "speedup", "Ускорение", os.path.join(OUT_DIR, "gelu_speedup.png"))

    plot_net_time(rows, os.path.join(OUT_DIR, "gelu_time_net.png"))

    return 0


if __name__ == "__main__":
    sys.exit(main())
