"""Only AT removed: one fresh 60-epoch pretrain, two 60-epoch downstream runs."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_relation_modules_60 import make_runner as relation_runner
from utils.relation_module_ablation import NO_AT_PROTOCOL


def make_runner():
    return relation_runner(arms=('no_at',), version=NO_AT_PROTOCOL,
        config_dir='configs/no_at_60', protocol_doc='docs/no_at_60.md',
        pack_note='Only AT removed; PI, PT, AG and AP retained. Fresh 60-epoch main pretraining + 60-epoch downstream on GPU1. Compare with the existing full 60-epoch control; no warmup, no reuse of the other ablation checkpoints. Equal batches, not equal FLOPs.')


if __name__ == '__main__': make_runner().main()
