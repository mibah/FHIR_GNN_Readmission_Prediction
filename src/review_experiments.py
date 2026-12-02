import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

STEPS = ["models", "gnn_tuning", "search", "downstream", "stats"]
STEPS_EXTRA = ["late_codes", "split_tests", "inserts", "extra", "fig_descriptives", "pca"]
MODULES = {"inserts": "review.make_inserts", "extra": "review.extra_analyses", "fig_descriptives": "review.fig_descriptives",
           "late_codes": "review.exp_late_codes", "pca": "review.exp_pca"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--quick", action="store_true", help="1 split seed, few bootstraps/epochs (smoke test)")
    ap.add_argument("--seeds", default=None, help="comma list of split/init seeds, overrides PARAMS")
    args = ap.parse_args()

    from review import common
    if args.quick:
        common.PARAMS.update(split_seeds=[42], n_bootstraps=200, tuning_budget_trees=3, tuning_budget_gin=0)
        common.PARAMS["gin"]["num_epochs"] = 3
    if args.seeds:
        common.PARAMS["split_seeds"] = [int(s) for s in args.seeds.split(",")]

    ctx = {}
    for step in args.steps.split(","):
        step = step.strip()
        if step not in STEPS + STEPS_EXTRA:
            raise SystemExit(f"unknown step {step}")
        t = time.time()
        print(f"\n===== {step} =====")
        mod = __import__(MODULES.get(step, f"review.exp_{step}"), fromlist=["run"])
        mod.run(ctx)
        print(f"===== {step} done in {time.time() - t:.0f}s =====")


if __name__ == "__main__":
    main()
