"""Recompute the backend decisions and timing claims from the public aggregates."""
import json
from pathlib import Path
from statistics import median


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    evidence = json.loads(Path(__file__).with_name("evidence.json").read_text())
    coefficients = {
        key: median(row[key] for row in evidence["calibration"])
        for key in evidence["frozen_coefficients"]
    }
    require(coefficients == evidence["frozen_coefficients"], "Calibration mismatch")
    calls_per_update = evidence["train_cap"] - 1

    def training_gap(updates):
        return coefficients["warmup_gap_s"] - (
            coefficients["saved_s_per_call"] * calls_per_update * updates
        )

    for case in evidence["cases"]:
        updates = case["updates"]
        require(case["observed_calls"] <= calls_per_update * updates, "Budget exceeded")
        endpoints = case["training_endpoints_s"]
        require(len(endpoints) == updates, "Incomplete training endpoints")
        gaps = [row["managed"] - row["explicit"] for row in endpoints]
        first = next((i for i, gap in enumerate(gaps, 1) if gap < 0), None)
        sustained = next(
            (i for i in range(1, updates + 1) if max(gaps[i - 1:]) < 0), None
        )
        predicted_first = next(
            (i for i in range(1, updates + 1) if training_gap(i) < 0), None
        )
        predicted = training_gap(updates) + coefficients["final_phase_gap_s"]
        walls = case["full_wall_s"]
        actual = walls["managed"] - walls["explicit"]
        choices = {
            "selector": "managed" if predicted < 0 else "explicit",
            "always_explicit": "explicit",
            "always_managed": "managed",
            "update_26": "managed" if updates >= 26 else "explicit",
        }
        regret = {rule: round(walls[arm] - min(walls.values()), 2) for rule, arm in choices.items()}
        print(f'{updates} updates, {case["order"]}')
        print(f"  {choices['selector']} selected; predicted/observed gap {predicted:+.2f}/{actual:+.2f} s")
        print(f"  forecast error {predicted - actual:+.2f} s")
        print(f"  crossover forecast/first/sustained {predicted_first}/{first}/{sustained}")
        print(f"  regret (s) {regret}")

    long_case, = (case for case in evidence["cases"] if case["updates"] == 64)
    for arm, phases in evidence["long_phases"].items():
        full = phases["full_s"]
        phase_total = sum(
            phases[key] for key in ("setup_through_warmup_s", "steady_training_s", "evaluation_s")
        )
        # The outer wall timer also covers small transitions between phases.
        tps = phases["timed_accepted_tokens"] / phases["steady_training_s"]
        require(0 <= full - phase_total < 0.01, "Phase sum mismatch")
        require(abs(tps - phases["steady_accepted_tps"]) < 1e-6, "Throughput mismatch")
        require(full == long_case["full_wall_s"][arm], "Full-wall summary mismatch")
        print(f"64 updates, {arm}: {full:.2f} s full wall, {tps:.2f} accepted tokens/s")


if __name__ == "__main__":
    main()
