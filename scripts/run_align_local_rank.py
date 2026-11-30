"""Single-factor ablation: retain .01 local rank, remove .01 final-score rank."""
import argparse
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys

os.environ['HF_HUB_OFFLINE'] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yaml
from utils import semantic_training as training

VERSION = 'projection_only_v1_v2_align_local_rank_v1'
DEFAULT_PAIRS = Path('run_logs/semantic_train_pairs_ai_review_v1')


def load_protocol(name):
    spec=importlib.util.spec_from_file_location(name, ROOT/'scripts/run_align_semantic_repair.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def make_runner(pairs_root=DEFAULT_PAIRS):
    """Isolated module namespaces keep every historical runner/default intact."""
    previous=load_protocol('_previous_dual_rank_protocol')
    r=load_protocol('_local_only_rank_protocol')
    r.VERSION=VERSION;r.VARIANTS=('rank',);r.DEFAULT_PAIRS=Path(pairs_root)
    r.PROTOCOL_DOC='docs/align_local_rank.md'
    original_config=r.config
    def config(variant,dataset,pairs_root=pairs_root):
        if variant!='rank':raise ValueError('Only the independent local-only rank arm is supported')
        c=original_config(variant,dataset,pairs_root)
        c['train']['semantic_pair_rank'].update(version=training.LOCAL_RANK_VERSION,weight=.01)
        return c
    r.config=config

    def control(dataset,unused_models_file=None):
        previous.ROOT=r.ROOT
        d,table=previous.verify('rank',dataset,pairs_root)
        cfg=yaml.safe_load((d/'launch_config.yaml').read_text())
        expected=previous.config('rank',dataset,pairs_root)
        if cfg!=expected:raise ValueError('Previous dual-rank configuration changed')
        current=config('rank',dataset,pairs_root)
        # Prove that this is exactly the requested deletion, not another tuning
        # run, source, augmentation, label bank or optimization experiment.
        comparable=copy.deepcopy(current)
        for key in ('run_id','output_dir','results_csv'):comparable[key]=cfg[key]
        comparable['train']['semantic_pair_rank'].update(version=training.RANK_VERSION,weight=.02)
        if comparable!=cfg:raise ValueError('Unexpected change beyond deleting the final pair-ranking term')
        metadata=r.diagnostics.read_json(d/'run_metadata.json')
        manifest=r.diagnostics.read_json(d/'semantic_quality.json')
        return dict(spec=dict(dataset=dataset,role='previous_dual_rank',run_id=d.name,run_dir=str(d)),
            cfg=cfg,metadata=metadata,table=str(table),checkpoint=str(d/'semantic_quality.pth'),
            sha256=manifest['sha256'])
    r.control=control

    original_verify=r.verify
    def verify(variant,dataset,pairs_root_arg=pairs_root):
        if Path(pairs_root_arg)!=Path(pairs_root):
            raise ValueError('Runner must use the same sealed pair root as its declared dual-rank control')
        d,table=original_verify(variant,dataset,pairs_root_arg)
        m=r.diagnostics.read_json(d/'run_metadata.json')
        record=m.get('semantic_training_pairs',{})
        expected=dict(outputs=['s_align_patch'],local_coefficient=.01,final_coefficient=0.,margin=.02)
        if record.get('version')!=training.LOCAL_RANK_VERSION or record.get('objective')!=expected:
            raise ValueError('Missing local-only ranking objective evidence')
        old=control(dataset)
        reference=r.diagnostics.read_json(d/'control_reference.json')
        if (reference['run_id']!=old['spec']['run_id'] or reference['checkpoint_sha256']!=old['sha256']
                or reference['csv_sha256']!=r.file_digest(old['table'])):
            raise ValueError('Local-only run is not bound to the declared previous dual-rank control')
        old_dir=Path(old['spec']['run_dir'])
        a=r.diagnostics.read_json(d/'data_split_manifest.json')
        b=r.diagnostics.read_json(old_dir/'data_split_manifest.json')
        if any(a[k]!=b[k] for k in ('indices','dataset_ids_sha256','test_ids_sha256')):
            raise ValueError('Local/dual actual split membership differs')
        if (r.file_digest(d/'semantic_training_pairs.json')!=r.file_digest(old_dir/'semantic_training_pairs.json')
                or m['semantic_training_pairs']['pairs_sha256']!=old['metadata']['semantic_training_pairs']['pairs_sha256']):
            raise ValueError('Local/dual reviewed TRAIN supervision differs')
        return d,table
    r.verify=verify

    original_pack=r.pack
    def pack(variants,datasets,pairs_root_arg,destination):
        controls={}
        for ds in datasets:
            old=control(ds);d=Path(old['spec']['run_dir'])
            controls[ds]=dict(run_id=d.name,csv_sha256=r.file_digest(old['table']),
                completion_sha256=r.file_digest(d/'completion_manifest.json'),
                launch_config_sha256=r.file_digest(d/'launch_config.yaml'),
                selected_weights={p:r.diagnostics.read_json(d/f'semantic_{p}.json')['sha256'] for p in ('quality','joint')})
        proof=dict(version=VERSION,source_sha256=training.SOURCE_SHA,
            old_objective='.01*L_pair_final + .01*L_pair_local',new_objective='.01*L_pair_local',
            old_version=training.RANK_VERSION,new_version=training.LOCAL_RANK_VERSION,
            local_coefficient=.01,removed_final_coefficient=.01,margin=.02,
            pretraining_repeated=False,initialization='fresh pinned pretraining; never downstream resume',
            epochs_each=60,train_seed=42,split_seed=42,controls=controls,
            note='No new pairs, parameters, scorer, temperature, NSS, LR, optimizer groups or training budget. '
                 'Main MOS losses still train all baseline paths; local auxiliary gradients still reach shared upstream features.')
        return original_pack(variants,datasets,pairs_root_arg,destination,
            extra_records={'local_rank_protocol.json':proof})
    r.pack=pack;r.previous=previous
    return r


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('check-configs','preflight','run','status','pack'))
    p.add_argument('--dataset',choices=('agiqa3k','aigciqa2023'))
    p.add_argument('--pairs-root',type=Path,default=DEFAULT_PAIRS)
    p.add_argument('--continue',dest='continue_completed',action='store_true')
    p.add_argument('--dry-run',action='store_true');p.add_argument('--output',type=Path)
    a=p.parse_args();os.chdir(ROOT)
    if a.dry_run and a.action not in ('check-configs','preflight','run'):p.error('--dry-run only applies to a run plan')
    if a.continue_completed and a.action not in ('preflight','run'):p.error('--continue only applies to run/preflight')
    if a.output and a.action!='pack':p.error('--output only applies to pack')
    r=make_runner(a.pairs_root);datasets=r.DATASETS if a.dataset is None else (a.dataset,)
    if a.action in ('check-configs','preflight','run'):
        r.run(('rank',),datasets,a.pairs_root,None,a.continue_completed,
              a.dry_run or a.action=='check-configs',a.action=='preflight')
    elif a.action=='status':
        for ds in datasets:
            d,t=r.paths('rank',ds)
            if not d.exists() and not t.exists():print(ds,'pending');continue
            try:r.verify('rank',ds,a.pairs_root);print(ds,'complete and verified')
            except Exception as error:print(ds,'blocked/interrupted:',str(error))
    else:
        suffix='' if a.dataset is None else '_'+a.dataset
        r.pack(('rank',),datasets,a.pairs_root,a.output or ROOT/(VERSION+suffix+'_results.tar.gz'))


if __name__=='__main__':main()
