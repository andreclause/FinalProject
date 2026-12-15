"""
check_results.py — run the project's gates and print what passed.

    python code/check_results.py
"""

import numpy as np
import pandas as pd

import pipeline
from quantlab import fit_garch11, narrate_checked, simulate_garch
from quantlab.settings import PRESETS, SAMPLE_PAIRS


def main() -> None:
    """Print one line per gate."""
    bundle = pipeline.build(pipeline.SAMPLE)
    truth = pd.read_csv("data/universe_sample.csv").set_index("ticker")
    gaps = []
    for ticker, prepared in bundle["prepared_map"].items():
        gaps.append(abs(prepared["params"]["alpha"] - truth.loc[ticker, "alpha"]))
    print(f"Fit: median alpha error vs known truth {np.median(gaps):.3f}")
    fitted = fit_garch11(simulate_garch(5000, 2e-6, 0.08, 0.90, seed=1))
    print(f"Known-answer fit: alpha {fitted['alpha']:.3f} (true 0.080)")
    bad = 0
    for ticker in bundle["prices"].columns:
        analysis = pipeline.analyze_for(bundle, ticker)["analysis"]
        assert analysis["guards"]["truncation_passed"], ticker
        for question in PRESETS:
            bad += not narrate_checked(analysis, question)["verification"]["ok"]
    print(f"Look-ahead test passed for every ticker; {bad} explanations failed "
          "the number check.")
    option = pipeline.options_for(pipeline.analyze_for(bundle, "SIM-A"))["analysis"]
    print(f"Options: Black-Scholes inside the Monte Carlo interval: "
          f"{option['bs_inside_ci']}")
    for first, second in SAMPLE_PAIRS.values():
        pair = pipeline.pairs_for(pipeline.SAMPLE, first, second)["analysis"]
        print(f"Pair {first}/{second}: {pair['headline']}, look-ahead test "
              f"{'passed' if pair['guards']['truncation_passed'] else 'FAILED'}")
    company = pipeline.fundamentals_for(pipeline.SAMPLE, "EXAMPLE")["analysis"]
    flags = [w["code"] for w in company["warnings"]]
    print(f"Fundamentals sample: {company['latest']['fiscal_year']}, flags {flags}")


if __name__ == "__main__":
    main()
