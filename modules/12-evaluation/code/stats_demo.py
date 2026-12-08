"""Why one or two generated answers are not evidence (Lesson 12.3). CPU only, no model, a few seconds.

1. Wilson 95% intervals for small and large n.
2. Simulation: model B is truly 2 or 5 points better than model A. How often does an evaluation with n items
   even rank them correctly, and how often is the difference statistically significant (exact McNemar)?
3. Sample size needed for a given CI half-width.

Run:  python modules/12-evaluation/code/stats_demo.py
"""
from __future__ import annotations

import argparse
import random

from evalkit import mcnemar_exact, sample_size_for_margin, wilson_ci


def simulate(p_a: float, p_b: float, n: int, trials: int, rho: float, rng: random.Random) -> tuple[float, float]:
    """Items are paired: with probability rho both models share the same outcome draw (models agree on most
    items in practice: easy items are easy for both). Returns (P[B ranked strictly above A], P[McNemar p < 0.05 and B > A])."""
    right = sig = 0
    for _ in range(trials):
        a, b = [], []
        for _ in range(n):
            u = rng.random()
            if rng.random() < rho:
                v = u                      # shared difficulty
            else:
                v = rng.random()
            a.append(u < p_a); b.append(v < p_b)
        if sum(b) > sum(a):
            right += 1
            sig += mcnemar_exact(a, b)["p_value"] < 0.05
    return right / trials, sig / trials


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    print("1) Wilson 95% confidence intervals")
    for k, n in [(1, 1), (2, 2), (7, 10), (14, 20), (70, 100), (140, 200), (700, 1000)]:
        lo, hi = wilson_ci(k, n)
        print(f"   {k:>4}/{n:<5} = {k / n:5.1%}   95% CI [{lo:5.1%}, {hi:5.1%}]   width {100 * (hi - lo):4.1f} pts")

    print("\n2) Paired simulation (rho=0.8 shared item difficulty), A=60% true accuracy")
    print(f"   {'B true':>7} {'n items':>8} {'P(B ranked above A)':>21} {'P(B>A and McNemar p<.05)':>26}")
    for p_b in (0.62, 0.65):
        for n in (2, 20, 100, 500, 2000):
            r, s = simulate(0.60, p_b, n, args.trials, 0.8, rng)
            print(f"   {p_b:>7.0%} {n:>8} {r:>21.1%} {s:>26.1%}")

    print("\n3) Items needed for a 95% CI half-width of ... (accuracy near 60%)")
    for m in (0.10, 0.05, 0.03, 0.02, 0.01):
        print(f"   +/-{100 * m:4.1f} pts -> n = {sample_size_for_margin(0.6, m):,}")


if __name__ == "__main__":
    main()
