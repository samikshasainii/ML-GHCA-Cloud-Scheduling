# ============================================================
# PLOT_RESULTS.PY
# Generates all graphs needed for the paper
# 4 graphs total
# ============================================================

import csv
import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs("results", exist_ok=True)

# --- LOAD DATA ---
def load_results():
    problems = []
    baseline_oct, ghca_oct, ml_oct = [], [], []
    baseline_lb, ghca_lb, ml_lb = [], [], []
    baseline_cost, ghca_cost, ml_cost = [], [], []
    pct_improvement = []

    with open("results/benchmark_results.csv", "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            problems.append(row["Problem"])
            baseline_oct.append(float(row["Baseline_OCT"]))
            ghca_oct.append(float(row["GHCA_OCT"]))
            ml_oct.append(float(row["MLGHCA_OCT"]))
            baseline_lb.append(float(row["Baseline_LB"]))
            ghca_lb.append(float(row["GHCA_LB"]))
            ml_lb.append(float(row["MLGHCA_LB"]))
            baseline_cost.append(float(row["Baseline_Cost"]))
            ghca_cost.append(float(row["GHCA_Cost"]))
            ml_cost.append(float(row["MLGHCA_Cost"]))
            pct_improvement.append(float(row["Pct_Improvement"]))

    return (problems, baseline_oct, ghca_oct, ml_oct,
            baseline_lb, ghca_lb, ml_lb,
            baseline_cost, ghca_cost, ml_cost,
            pct_improvement)


def plot_all():
    (problems, baseline_oct, ghca_oct, ml_oct,
     baseline_lb, ghca_lb, ml_lb,
     baseline_cost, ghca_cost, ml_cost,
     pct_improvement) = load_results()

    x = np.arange(len(problems))

    # --------------------------------------------------------
    # GRAPH 1 — OCT Comparison across 40 problems
    # Line graph like Figures 7-10 in base paper
    # --------------------------------------------------------
    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(x, baseline_oct, 's-', color='black',
            label='Baseline', linewidth=1.5, markersize=4)
    ax.plot(x, ghca_oct, 'o-', color='blue',
            label='GHCA', linewidth=1.5, markersize=4)
    ax.plot(x, ml_oct, '^-', color='green',
            label='ML-GHCA (Ours)', linewidth=1.5, markersize=4)

    ax.set_xlabel("Problem Number", fontsize=12)
    ax.set_ylabel("Operational Completion Time (OCT)", fontsize=12)
    ax.set_title("OCT Comparison: Baseline vs GHCA vs ML-GHCA", fontsize=13)
    ax.set_xticks(x[::4])
    ax.set_xticklabels(problems[::4], rotation=45)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/graph1_oct_comparison.png", dpi=150)
    plt.close()
    print("Graph 1 saved — OCT comparison")

    # --------------------------------------------------------
    # GRAPH 2 — Load Balance Score across 40 problems
    # Lower is better — shows our load balancing contribution
    # --------------------------------------------------------
    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(x, baseline_lb, 's-', color='black',
            label='Baseline', linewidth=1.5, markersize=4)
    ax.plot(x, ghca_lb, 'o-', color='blue',
            label='GHCA', linewidth=1.5, markersize=4)
    ax.plot(x, ml_lb, '^-', color='green',
            label='ML-GHCA (Ours)', linewidth=1.5, markersize=4)

    ax.set_xlabel("Problem Number", fontsize=12)
    ax.set_ylabel("Load Balance Score (Std Dev)", fontsize=12)
    ax.set_title("Load Balance Comparison: Baseline vs GHCA vs ML-GHCA",
                 fontsize=13)
    ax.set_xticks(x[::4])
    ax.set_xticklabels(problems[::4], rotation=45)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/graph2_load_balance.png", dpi=150)
    plt.close()
    print("Graph 2 saved — Load balance comparison")

    # --------------------------------------------------------
    # GRAPH 3 — Combined Cost comparison (bar chart)
    # Shows all three methods side by side clearly
    # --------------------------------------------------------
    fig, ax = plt.subplots(figsize=(14, 5))

    width = 0.25
    ax.bar(x - width, baseline_cost, width, label='Baseline',
           color='black', alpha=0.7)
    ax.bar(x, ghca_cost, width, label='GHCA',
           color='blue', alpha=0.7)
    ax.bar(x + width, ml_cost, width, label='ML-GHCA (Ours)',
           color='green', alpha=0.7)

    ax.set_xlabel("Problem Number", fontsize=12)
    ax.set_ylabel("Combined Cost (0.7×OCT + 0.3×LB)", fontsize=12)
    ax.set_title("Combined Cost Comparison across 40 Benchmark Problems",
                 fontsize=13)
    ax.set_xticks(x[::4])
    ax.set_xticklabels(problems[::4], rotation=45)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig("results/graph3_combined_cost.png", dpi=150)
    plt.close()
    print("Graph 3 saved — Combined cost bar chart")

    # --------------------------------------------------------
    # GRAPH 4 — Percentage improvement across problems
    # Shows how much our method improves over baseline
    # --------------------------------------------------------
    fig, ax = plt.subplots(figsize=(14, 5))

    colors = ['green' if p >= 15 else 'orange' if p >= 10
              else 'red' for p in pct_improvement]

    ax.bar(x, pct_improvement, color=colors, alpha=0.8, edgecolor='black',
           linewidth=0.5)
    ax.axhline(y=np.mean(pct_improvement), color='blue',
               linestyle='--', linewidth=2,
               label=f'Average: {round(np.mean(pct_improvement), 2)}%')

    ax.set_xlabel("Problem Number", fontsize=12)
    ax.set_ylabel("Improvement over Baseline (%)", fontsize=12)
    ax.set_title("Percentage Improvement of ML-GHCA over Baseline",
                 fontsize=13)
    ax.set_xticks(x[::4])
    ax.set_xticklabels(problems[::4], rotation=45)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig("results/graph4_improvement.png", dpi=150)
    plt.close()
    print("Graph 4 saved — Percentage improvement")

    print("\nAll graphs saved to results/ folder")
    print("Files:")
    print("  results/graph1_oct_comparison.png")
    print("  results/graph2_load_balance.png")
    print("  results/graph3_combined_cost.png")
    print("  results/graph4_improvement.png")


if __name__ == "__main__":
    plot_all()