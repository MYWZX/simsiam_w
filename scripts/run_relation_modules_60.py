"""Three 60-epoch PI/AG/AT ablations; pretrain and downstream match on GPU1."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_main_region_60 import make_runner as sixty_runner
from utils.relation_module_ablation import PROTOCOL, VERSION, OPTION, REMOVED, IDS, MODULES
ARMS = ('no_pi', 'no_ag', 'no_ag_at')


def expected_record(arm):
    return dict(version=VERSION, variant=arm, removed=list(REMOVED[arm]),
                replacement='parameter_free_identity', pi_l2_normalization_retained=True,
                surviving_modules=[k for k in MODULES if k not in REMOVED[arm]], signature=IDS[arm])


def make_runner(*, arms=ARMS, version=PROTOCOL, config_dir='configs/relation_modules_60',
                protocol_doc='docs/relation_modules_60.md', pack_note=None):
    if not arms or len(set(arms)) != len(arms) or any(a not in REMOVED for a in arms):
        raise ValueError('Specify unique supported relation ablation arms')
    r = sixty_runner()
    r.VERSION = version
    r.ARMS = tuple(arms)
    r.GPU = 1
    r.CONFIG = Path(config_dir)
    r.PROTOCOL_DOC = protocol_doc
    r.PACK_NOTE = pack_note or 'Three independent removals from the 60-epoch control: no_pi, no_ag, no_ag_at. No joint-region pretraining, no warmup; compare with the existing 60-epoch control, not historical 19-epoch scores. Equal batches, not equal FLOPs.'
    original_budget = r.original_budget
    def budget():
        return dict(original_budget(), note=r.PACK_NOTE)
    r.original_budget = budget
    original_stages = r.stages
    def stages(arms, phase):
        if phase == 'all':
            return [(a, 'pretrain') for a in arms]+[(a, ds) for a in arms for ds in r.DATASETS]
        return original_stages(arms, phase)
    r.stages = stages
    template = sixty_runner()
    template.VERSION = version
    original_config = template.expected_config

    def expected_config(arm, stage):
        if arm not in r.ARMS: raise ValueError('Unknown PI/AG/AT ablation for this protocol')
        c = original_config('control', stage)
        c['model'][OPTION] = dict(version=VERSION, variant=arm)
        for k in ('run_id', 'output_dir', 'results_csv'):
            c[k] = c[k].replace('_control_', '_'+arm+'_')
        if stage != 'pretrain':
            c['train']['pretrained_checkpoint'] = c['train']['pretrained_checkpoint'].replace('_control_', '_'+arm+'_')
        return c
    r.expected_config = expected_config
    original_pretrain = r.pretrain_artifacts

    def pretrain_artifacts(arm):
        fp = original_pretrain(arm)
        d, _ = r.paths(arm, 'pretrain')
        actual = r.base.read_json(d/'main_pretraining_initialization.json').get(OPTION)
        if actual != expected_record(arm):
            raise ValueError('Missing actual module-removal initialization evidence')
        fp[OPTION] = actual
        return fp
    r.pretrain_artifacts = pretrain_artifacts
    original_downstream = r.downstream_artifacts

    def downstream_artifacts(arm, ds, fp):
        original_downstream(arm, ds, fp)
        d, _ = r.paths(arm, ds)
        actual = r.base.read_json(d/'run_metadata.json').get(OPTION)
        if actual != expected_record(arm) or fp.get(OPTION) != actual:
            raise ValueError('Pretraining/downstream module removal mismatch')
    r.downstream_artifacts = downstream_artifacts
    return r


if __name__ == '__main__': make_runner().main()
