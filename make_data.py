"""Build the two input tables used by the notebook.

1. data/behaviour_profiles.csv
   Every combination of the seven behavioural factors at three levels
   (3**7 = 2,187 profiles), labelled with a food-waste behaviour (FWB) level.

2. data/policy_weights.csv
   Expert priority weights for five policy areas, for each factor and level.

The labelling rule and the policy weights come from Kamran et al. (2026),
Food Policy 138, 103032 (Appendix C and Tables 7-9).

Run from the repository root:
    python make_data.py
"""

from itertools import product
from pathlib import Path

import pandas as pd

FACTORS = ["SR", "LRR", "PR", "EH", "PN", "PBC", "GA"]
LEVELS = [1, 2, 3]  # 1 = low, 2 = moderate, 3 = high
POLICIES = ["EI", "RM", "IEC", "BR", "MA"]

# FWB thresholds on the mean factor level.
# FWB 1 = very high waste ... 5 = very low waste (higher is better).
FWB_THRESHOLDS = [1.4, 1.8, 2.2, 2.6]

# Expert weights (1-5) for each factor at levels 1 and 2, in POLICIES order.
# At level 3 every weight is 1: current behaviour needs no new intervention.
WEIGHTS = {
    1: {
        "SR": [4, 4, 5, 5, 5],
        "LRR": [4, 1, 5, 3, 5],
        "PR": [2, 1, 5, 5, 5],
        "EH": [1, 1, 5, 1, 4],
        "PN": [3, 3, 5, 3, 4],
        "PBC": [2, 1, 5, 1, 3],
        "GA": [2, 1, 5, 2, 5],
    },
    2: {
        "SR": [2, 3, 4, 4, 4],
        "LRR": [3, 1, 5, 3, 5],
        "PR": [1, 1, 4, 3, 4],
        "EH": [1, 1, 4, 1, 3],
        "PN": [2, 2, 4, 2, 3],
        "PBC": [1, 1, 4, 1, 2],
        "GA": [1, 1, 4, 1, 3],
    },
    3: {factor: [1, 1, 1, 1, 1] for factor in FACTORS},
}


def fwb_level(mean_level: float) -> int:
    """Map the mean factor level (1-3) to an FWB level (1-5)."""
    return 1 + sum(mean_level >= t for t in FWB_THRESHOLDS)


def build_profiles() -> pd.DataFrame:
    profiles = pd.DataFrame(list(product(LEVELS, repeat=len(FACTORS))), columns=FACTORS)
    profiles["FWB"] = [fwb_level(m) for m in profiles[FACTORS].mean(axis=1)]
    return profiles


def build_weights() -> pd.DataFrame:
    rows = [
        (factor, level, policy, weight)
        for level, table in WEIGHTS.items()
        for factor, weights in table.items()
        for policy, weight in zip(POLICIES, weights)
    ]
    return pd.DataFrame(rows, columns=["factor", "level", "policy", "weight"])


def main() -> None:
    out = Path("data")
    out.mkdir(exist_ok=True)

    profiles = build_profiles()
    weights = build_weights()

    # Worked example from the source paper: SR=1, LRR=1, PR=2, EH=1, PN=2, PBC=3, GA=2
    # scores EI 14, RM 11, IEC 28, BR 16, MA 25.
    example = dict(zip(FACTORS, [1, 1, 2, 1, 2, 3, 2]))
    lookup = weights.set_index(["policy", "factor", "level"])["weight"]
    scores = [sum(lookup[(p, f, l)] for f, l in example.items()) for p in POLICIES]
    assert scores == [14, 11, 28, 16, 25], scores
    assert len(profiles) == 3 ** 7 and len(weights) == 7 * 3 * 5

    profiles.to_csv(out / "behaviour_profiles.csv", index=False)
    weights.to_csv(out / "policy_weights.csv", index=False)
    print(f"Wrote {len(profiles)} profiles and {len(weights)} policy weights to {out}/")
    print(profiles["FWB"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
