# ============================================================
# MAIN.PY
# Runs all 40 benchmark problems
# Compares Baseline, GHCA, and ML-GHCA
# Saves results to CSV for paper
# ============================================================

import random
import copy
import csv
from scheduler import generate_problem, calculate_oct, calculate_load_balance, combined_cost
from genetic_algorithm import genetic_algorithm
from ml_layer import train_model, ml_ghca

# --- 40 BENCHMARK PROBLEMS ---
# Varying job counts and operation counts
# Similar to paper's Table 7 structure
# Seeds are fixed so results are reproducible

benchmarks = [
    # (problem_id, n_jobs, ops_per_job, seed)
    ("P1",  3, 2, 1),  ("P2",  3, 3, 2),  ("P3",  3, 4, 3),  ("P4",  3, 5, 4),
    ("P5",  4, 2, 5),  ("P6",  4, 3, 6),  ("P7",  4, 4, 7),  ("P8",  4, 5, 8),
    ("P9",  5, 2, 9),  ("P10", 5, 3, 10), ("P11", 5, 4, 11), ("P12", 5, 5, 12),
    ("P13", 6, 2, 13), ("P14", 6, 3, 14), ("P15", 6, 4, 15), ("P16", 6, 5, 16),
    ("P17", 7, 2, 17), ("P18", 7, 3, 18), ("P19", 7, 4, 19), ("P20", 7, 5, 20),
    ("P21", 8, 2, 21), ("P22", 8, 3, 22), ("P23", 8, 4, 23), ("P24", 8, 5, 24),
    ("P25", 9, 2, 25), ("P26", 9, 3, 26), ("P27", 9, 4, 27), ("P28", 9, 5, 28),
    ("P29", 10, 2, 29), ("P30", 10, 3, 30), ("P31", 10, 4, 31), ("P32", 10, 5, 32),
    ("P33", 11, 2, 33), ("P34", 11, 3, 34), ("P35", 11, 4, 35), ("P36", 11, 5, 36),
    ("P37", 12, 2, 37), ("P38", 12, 3, 38), ("P39", 12, 4, 39), ("P40", 12, 5, 40),
]


def run_all_benchmarks():
    # train ML model once before running all problems
    print("Training ML model...")
    model = train_model()
    print("ML model ready.\n")

    results = []

    for prob_id, n_jobs, ops_per_job, seed in benchmarks:
        ops = generate_problem(n_jobs=n_jobs, ops_per_job=ops_per_job, seed=seed)

        # baseline — no algorithm
        baseline_oct = calculate_oct(ops)
        baseline_lb = calculate_load_balance(ops)
        baseline_cost = combined_cost(ops)

        # GHCA — HC + GA
        ghca_seq, ghca_cost = genetic_algorithm(ops)
        ghca_oct = calculate_oct(ghca_seq)
        ghca_lb = calculate_load_balance(ghca_seq)

        # ML-GHCA — our method
        ml_seq, ml_cost = ml_ghca(ops, model)
        ml_oct = calculate_oct(ml_seq)
        ml_lb = calculate_load_balance(ml_seq)

        # percentage improvement of ML-GHCA over baseline
        pct_improvement = round((baseline_cost - ml_cost) / baseline_cost * 100, 2)

        results.append({
            "Problem": prob_id,
            "Jobs": n_jobs,
            "Ops": ops_per_job,
            "Baseline_OCT": baseline_oct,
            "Baseline_LB": baseline_lb,
            "Baseline_Cost": baseline_cost,
            "GHCA_OCT": ghca_oct,
            "GHCA_LB": ghca_lb,
            "GHCA_Cost": ghca_cost,
            "MLGHCA_OCT": ml_oct,
            "MLGHCA_LB": ml_lb,
            "MLGHCA_Cost": ml_cost,
            "Pct_Improvement": pct_improvement,
        })

        print(f"{prob_id:<6} | Baseline: {baseline_cost:<8} | GHCA: {round(ghca_cost,2):<8} | ML-GHCA: {round(ml_cost,2):<8} | Improvement: {pct_improvement}%")

    # save to CSV
    import os
    os.makedirs("results", exist_ok=True)

    with open("results/benchmark_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to results/benchmark_results.csv")

    # summary statistics
    avg_baseline = sum(r["Baseline_Cost"] for r in results) / len(results)
    avg_ghca = sum(r["GHCA_Cost"] for r in results) / len(results)
    avg_ml = sum(r["MLGHCA_Cost"] for r in results) / len(results)
    avg_improvement = sum(r["Pct_Improvement"] for r in results) / len(results)

    print(f"\n{'='*50}")
    print(f"SUMMARY ACROSS 40 PROBLEMS")
    print(f"{'='*50}")
    print(f"Avg Baseline Cost:  {round(avg_baseline, 2)}")
    print(f"Avg GHCA Cost:      {round(avg_ghca, 2)}")
    print(f"Avg ML-GHCA Cost:   {round(avg_ml, 2)}")
    print(f"Avg Improvement:    {round(avg_improvement, 2)}%")


if __name__ == "__main__":
    run_all_benchmarks()