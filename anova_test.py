# ============================================================
# ANOVA_TEST.PY
# Statistical validation of results
# Mirrors Section 5 of base paper exactly
# Uses Friedman test + two-way ANOVA like the paper
# ============================================================

import csv
import numpy as np
from scipy import stats

# --- LOAD RESULTS FROM CSV ---
def load_results():
    baseline_costs = []
    ghca_costs = []
    ml_costs = []

    with open("results/benchmark_results.csv", "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            baseline_costs.append(float(row["Baseline_Cost"]))
            ghca_costs.append(float(row["GHCA_Cost"]))
            ml_costs.append(float(row["MLGHCA_Cost"]))

    return baseline_costs, ghca_costs, ml_costs


# --- FRIEDMAN TEST ---
# Non-parametric test — does not assume normal distribution
# Same test used in base paper Section 5.1
# Tests if at least one method is significantly different

def friedman_test(baseline, ghca, ml):
    print("=" * 55)
    print("FRIEDMAN TEST")
    print("=" * 55)
    print("H0: All three methods have same distribution")
    print("H1: At least two methods differ significantly")
    print(f"Significance level: 0.05\n")

    stat, p_value = stats.friedmanchisquare(baseline, ghca, ml)

    print(f"Friedman statistic: {round(stat, 4)}")
    print(f"P-value:            {round(p_value, 6)}")

    if p_value < 0.05:
        print(f"\nResult: REJECT null hypothesis (p < 0.05)")
        print(f"Conclusion: Significant difference exists")
        print(f"between at least two methods.")
    else:
        print(f"\nResult: FAIL TO REJECT null hypothesis")
        print(f"Conclusion: No significant difference found.")

    return stat, p_value


# --- TWO WAY ANOVA ---
# Same structure as base paper Section 5.2
# Factor 1 (treatments) = algorithms (3 methods)
# Factor 2 (blocks) = benchmark problems (40 problems)

def two_way_anova(baseline, ghca, ml):
    print("\n" + "=" * 55)
    print("TWO-WAY ANOVA")
    print("=" * 55)

    n = len(baseline)   # number of problems = 40
    k = 3               # number of algorithms = 3

    # combine all data
    all_data = np.array([baseline, ghca, ml])  # shape (3, 40)

    # grand total
    G = np.sum(all_data)

    # correction factor
    CF = (G ** 2) / (n * k)

    # total sum of squares
    TSS = np.sum(all_data ** 2) - CF

    # treatment sum of squares (between algorithms)
    treatment_totals = np.sum(all_data, axis=1)  # sum per algorithm
    SST = np.sum(treatment_totals ** 2) / n - CF

    # block sum of squares (between problems)
    block_totals = np.sum(all_data, axis=0)      # sum per problem
    SSB = np.sum(block_totals ** 2) / k - CF

    # error sum of squares
    SSE = TSS - SST - SSB

    # degrees of freedom
    df_treatment = k - 1        # 2
    df_block = n - 1            # 39
    df_error = df_treatment * df_block  # 78

    # mean squares
    MST = SST / df_treatment
    MSB = SSB / df_block
    MSE = SSE / df_error

    # F ratios
    F_treatment = MST / MSE
    F_block = MSB / MSE

    # critical values at alpha = 0.05
    F_crit_treatment = stats.f.ppf(0.95, df_treatment, df_error)
    F_crit_block = stats.f.ppf(0.95, df_block, df_error)

    # p values
    p_treatment = 1 - stats.f.cdf(F_treatment, df_treatment, df_error)
    p_block = 1 - stats.f.cdf(F_block, df_block, df_error)

    print(f"\n{'Source':<20} {'SS':<12} {'DF':<6} {'MS':<12} {'F':<10} {'F_crit':<10} {'p':<10}")
    print("-" * 80)
    print(f"{'Treatments(Algo)':<20} {round(SST,2):<12} {df_treatment:<6} {round(MST,2):<12} {round(F_treatment,3):<10} {round(F_crit_treatment,3):<10} {round(p_treatment,4):<10}")
    print(f"{'Blocks(Problems)':<20} {round(SSB,2):<12} {df_block:<6} {round(MSB,2):<12} {round(F_block,3):<10} {round(F_crit_block,3):<10} {round(p_block,4):<10}")
    print(f"{'Error':<20} {round(SSE,2):<12} {df_error:<6} {round(MSE,2):<12}")
    print(f"{'Total':<20} {round(TSS,2):<12} {n*k - 1:<6}")

    print(f"\n--- DECISIONS ---")

    if F_treatment > F_crit_treatment:
        print(f"Treatments: F({round(F_treatment,3)}) > F_crit({round(F_crit_treatment,3)})")
        print(f"REJECT H0 — significant difference between algorithms")
    else:
        print(f"Treatments: F({round(F_treatment,3)}) < F_crit({round(F_crit_treatment,3)})")
        print(f"FAIL TO REJECT H0 — no significant difference between algorithms")

    if F_block > F_crit_block:
        print(f"\nBlocks: F({round(F_block,3)}) > F_crit({round(F_crit_block,3)})")
        print(f"REJECT H0 — significant difference between problems")
    else:
        print(f"\nBlocks: F({round(F_block,3)}) < F_crit({round(F_crit_block,3)})")
        print(f"FAIL TO REJECT H0 — no significant difference between problems")

    return F_treatment, F_block, p_treatment, p_block


# --- DESCRIPTIVE STATISTICS ---
def descriptive_stats(baseline, ghca, ml):
    print("\n" + "=" * 55)
    print("DESCRIPTIVE STATISTICS")
    print("=" * 55)
    print(f"\n{'Metric':<20} {'Baseline':<12} {'GHCA':<12} {'ML-GHCA':<12}")
    print("-" * 56)
    print(f"{'Mean':<20} {round(np.mean(baseline),2):<12} {round(np.mean(ghca),2):<12} {round(np.mean(ml),2):<12}")
    print(f"{'Std Dev':<20} {round(np.std(baseline),2):<12} {round(np.std(ghca),2):<12} {round(np.std(ml),2):<12}")
    print(f"{'Min':<20} {round(np.min(baseline),2):<12} {round(np.min(ghca),2):<12} {round(np.min(ml),2):<12}")
    print(f"{'Max':<20} {round(np.max(baseline),2):<12} {round(np.max(ghca),2):<12} {round(np.max(ml),2):<12}")
    print(f"{'Median':<20} {round(np.median(baseline),2):<12} {round(np.median(ghca),2):<12} {round(np.median(ml),2):<12}")


# --- RUN ALL TESTS ---
if __name__ == "__main__":
    baseline, ghca, ml = load_results()

    descriptive_stats(baseline, ghca, ml)
    friedman_test(baseline, ghca, ml)
    two_way_anova(
        np.array(baseline),
        np.array(ghca),
        np.array(ml)
    )