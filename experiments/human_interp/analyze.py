"""
analyze.py

Analyzes responses.csv produced by app.py.

Primary question: are "good" features (by the model's own alignment score)
actually judged by humans as more cross-model-similar than "bad" features?

Dependent variable per trial: chose_a (1 if participant picked the position
holding A, i.e. the same-feature-id triangle from the other model; 0 if they
picked B, the random foil). Chance level is 0.5 by construction (a_position
was randomized per trial).

If you included a control condition (model pair not supposed to be aligned),
responses.csv will also have a "condition" column ("aligned" / "control").
We combine "condition" and "group" into a single 3-level "cell":
    control        -- unaligned model pair, no quality split (chance ~ 0.5 expected)
    aligned_bad    -- aligned model pair, low alignment-score features
    aligned_good   -- aligned model pair, high alignment-score features
and treat "cell" as the fixed effect of interest everywhere below, with
"control" as the reference level so every other coefficient is a contrast
against the no-alignment baseline.

Analyses:
  1. Descriptive: P(choose A) per cell, with a cluster (by participant)
     bootstrap 95% CI.
  2. Mixed-effects logistic regression with crossed random effects for
     participant and feature_id, fixed effect of cell (vs control).
     This is the primary inferential test -- it accounts for repeated
     measurements from the same participants and the same features.
  3. Participant-level paired comparisons (mean accuracy per participant
     per cell) with paired bootstrap CIs on:
       - aligned_good - control
       - aligned_bad  - control
       - aligned_good - aligned_bad   (the core "good vs bad" hypothesis)
     as a robustness check that doesn't rely on the GLMM's assumptions.
  4. A bar plot with 95% CIs, saved as a PNG.

If you did NOT run a control condition, "condition" will just be a single
constant value (or absent) and everything below still works -- "cell" will
simply reduce to "good"/"bad".

Usage:
    python analyze.py --data experiment_data
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM


def cluster_bootstrap_ci(df, group_col_value, group_col="cell", value_col="chose_a",
                          cluster_col="participant_id", n_boot=5000, seed=0, alpha=0.05):
    """Resample participants (with replacement), recompute the mean accuracy
    within `group_col_value`, to get a CI that accounts for participant-level
    clustering rather than treating every trial as independent."""
    rng = np.random.default_rng(seed)
    sub = df[df[group_col] == group_col_value]
    participants = sub[cluster_col].unique()

    boot_means = []
    for _ in range(n_boot):
        sampled = rng.choice(participants, size=len(participants), replace=True)
        rows = pd.concat([sub[sub[cluster_col] == p] for p in sampled])
        boot_means.append(rows[value_col].mean())

    boot_means = np.array(boot_means)
    lo, hi = np.percentile(boot_means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return sub[value_col].mean(), lo, hi


def paired_participant_bootstrap(df, cell_a, cell_b, n_boot=5000, seed=0, alpha=0.05):
    """Per-participant accuracy in cell_a vs cell_b, paired bootstrap over
    participants, on the (cell_a - cell_b) difference. Only participants who
    have at least one trial in both cells are included."""
    per_participant = (
        df.groupby(["participant_id", "cell"])["chose_a"].mean().unstack("cell")
    )
    per_participant = per_participant.dropna(subset=[cell_a, cell_b])
    diffs = per_participant[cell_a] - per_participant[cell_b]

    rng = np.random.default_rng(seed)
    n = len(diffs)
    if n == 0:
        return None, None, None, None, per_participant

    boot_diffs = []
    idx = diffs.index.to_numpy()
    for _ in range(n_boot):
        sampled = rng.choice(idx, size=n, replace=True)
        boot_diffs.append(diffs.loc[sampled].mean())
    boot_diffs = np.array(boot_diffs)
    lo, hi = np.percentile(boot_diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    # two-sided p-value via bootstrap: proportion of resamples on the other side of 0
    p_boot = 2 * min((boot_diffs < 0).mean(), (boot_diffs > 0).mean())
    return diffs.mean(), lo, hi, p_boot, per_participant


def fit_mixed_logit(df, reference_cell="control"):
    """Crossed random effects for participant and feature_id, fixed effect
    for cell (condition x group, e.g. control / aligned_bad / aligned_good).
    Also controls for ref_model in case there's a base-model asymmetry (e.g.
    one model's top-3 triangle is just easier to match regardless of
    alignment quality). "control" is the reference level by default so every
    other coefficient is a contrast against the no-alignment baseline; if you
    have no control condition, pass reference_cell="bad" instead."""
    data = df.copy()
    data["chose_a"] = data["chose_a"].astype(int)

    if reference_cell not in data["cell"].unique():
        reference_cell = sorted(data["cell"].unique())[0]

    random_effects = {
        "participant": "0 + C(participant_id)",
        "feature": "0 + C(feature_id)",
    }
    formula = f"chose_a ~ C(cell, Treatment(reference='{reference_cell}')) + C(ref_model)"
    model = BinomialBayesMixedGLM.from_formula(formula, random_effects, data)
    result = model.fit_vb()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="experiment_data")
    parser.add_argument("--n_boot", type=int, default=5000)
    args = parser.parse_args()

    csv_path = os.path.join(args.data, "responses.csv")
    df = pd.read_csv(csv_path)

    # chose_a may be saved as python bool -> string "True"/"False"
    if df["chose_a"].dtype == object:
        df["chose_a"] = df["chose_a"].astype(str).str.lower().map({"true": 1, "false": 0})
    df["chose_a"] = df["chose_a"].astype(int)

    # Build the combined "cell": control has no good/bad split, aligned does.
    if "condition" not in df.columns:
        df["condition"] = "aligned"
    df["cell"] = np.where(
        df["condition"] == "control", "control", "aligned_" + df["group"].astype(str)
    )
    cells_present = list(df["cell"].unique())

    print(f"Loaded {len(df)} trials from {df['participant_id'].nunique()} participants")
    print(df.groupby("cell")["chose_a"].agg(["mean", "count"]))
    print()

    print("=== 1. Descriptive accuracy per cell (cluster bootstrap 95% CI) ===")
    summary_rows = []
    for cell in cells_present:
        mean, lo, hi = cluster_bootstrap_ci(df, cell, n_boot=args.n_boot)
        print(f"{cell:14s}  P(choose A) = {mean:.3f}   95% CI [{lo:.3f}, {hi:.3f}]")
        summary_rows.append({"cell": cell, "mean": mean, "lo": lo, "hi": hi})
    print()
    print("Expectation: 'control' should sit near 0.5 (no real alignment to detect).")
    print("'aligned_good' should sit furthest above 0.5; 'aligned_bad' somewhere between.")
    print()

    print("=== 2. Mixed-effects logistic regression (crossed random effects) ===")
    reference_cell = "control" if "control" in cells_present else "aligned_bad"
    result = fit_mixed_logit(df, reference_cell=reference_cell)
    print(result.summary())
    print()
    print(f"Interpretation: coefficients are log-odds of choosing A relative to the")
    print(f"'{reference_cell}' reference level. Positive & 95% CI excluding 0 means that")
    print("cell shows more reliable cross-model alignment than the reference.")
    print()
    
    if "aligned_good" in cells_present and "aligned_bad" in cells_present:
        print("=== 2b. Direct good-vs-bad contrast (same GLMM, reference = aligned_bad) ===")
        result_gvb = fit_mixed_logit(df, reference_cell="aligned_bad")
        print(result_gvb.summary())
        print()
        print("Interpretation: the 'aligned_good' row here is the log-odds of choosing A")
        print("for good features relative to bad features directly (the core hypothesis),")
        print("using every trial with proper crossed random effects -- this has more power")
        print("than the participant-level paired bootstrap in section 3 below, which")
        print("collapses each participant to a single mean per cell first.")
        print()

    print("=== 3. Paired per-participant bootstrap comparisons ===")
    comparisons = []
    if "control" in cells_present and "aligned_good" in cells_present:
        comparisons.append(("aligned_good", "control"))
    if "control" in cells_present and "aligned_bad" in cells_present:
        comparisons.append(("aligned_bad", "control"))
    if "aligned_good" in cells_present and "aligned_bad" in cells_present:
        comparisons.append(("aligned_good", "aligned_bad"))

    for cell_a, cell_b in comparisons:
        diff, lo, hi, p_boot, _ = paired_participant_bootstrap(df, cell_a, cell_b, n_boot=args.n_boot)
        if diff is None:
            print(f"{cell_a} vs {cell_b}: no participants with trials in both cells, skipped")
            continue
        print(f"{cell_a} - {cell_b}: mean diff = {diff:.3f}   95% CI [{lo:.3f}, {hi:.3f}]   "
              f"bootstrap p = {p_boot:.4f}")
    print()

    # 4. Plot
    order = [c for c in ("control", "aligned_bad", "aligned_good") if c in cells_present]
    colors = {"control": "#7f8c8d", "aligned_bad": "#c0392b", "aligned_good": "#27ae60"}
    row_by_cell = {r["cell"]: r for r in summary_rows}

    fig, ax = plt.subplots(figsize=(5, 4))
    means = [row_by_cell[c]["mean"] for c in order]
    los = [row_by_cell[c]["mean"] - row_by_cell[c]["lo"] for c in order]
    his = [row_by_cell[c]["hi"] - row_by_cell[c]["mean"] for c in order]
    ax.bar(order, means, yerr=[los, his], capsize=6, color=[colors[c] for c in order])
    ax.axhline(0.5, linestyle="--", color="gray", linewidth=1)
    ax.set_ylim(0, 1)
    ax.set_ylabel("P(choose A) -- i.e. cross-model 'same feature' chosen over foil")
    ax.set_title("Human-judged cross-model feature alignment")
    fig.tight_layout()
    out_png = os.path.join(args.data, "accuracy_by_group.png")
    fig.savefig(out_png, dpi=150)
    print(f"Saved plot to {out_png}")


if __name__ == "__main__":
    main()