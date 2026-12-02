import importlib
import sys
from pathlib import Path

SCRIPT = "fancy_new_clean_readable_all_heatmaps"


def run(ctx=None):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    m = importlib.import_module(SCRIPT)
    base = dict(m.PARAMS)
    m.main(dict(base, input_dir="review_outputs/figures_section_b", output_dir="review_outputs/pca"))
