"""Two fresh 60-epoch main pretrains, followed by 60-epoch downstream runs."""
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.main_region_pretraining import PROTOCOL60


def make_runner():
    spec = importlib.util.spec_from_file_location('_main_region_60_protocol', ROOT/'scripts/run_main_region_pretraining.py')
    r = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r)
    r.VERSION = PROTOCOL60
    r.EPOCHS = r.SCHEDULER_EPOCHS = 60
    r.CONFIG = Path('configs/main_region_60')
    r.PROTOCOL_DOC = 'docs/main_region_60.md'
    historical_budget = r.original_budget

    def budget():
        original = historical_budget()
        return dict(original, historical_reference_epochs=original['epochs'],
                    historical_reference_processed_batches=original['processed_batches'],
                    epochs=60, processed_batches=60*r.BATCHES, scheduler_T_max=60,
                    note='Both NEW arms use 60 full epochs; historical 19-epoch runs are not equal-budget controls. Equal batches, not equal FLOPs or AMP updates.')
    r.original_budget = budget
    return r


if __name__ == '__main__':
    make_runner().main()
