"""RichHF-only 20-epoch local warmup matching the actual tau=.1 lexical-mean route."""
import copy
import importlib.util
import math
import os
from pathlib import Path
import sys
os.environ['HF_HUB_OFFLINE']='1'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_protected_local as old
from scripts import run_align_fixed_temperature as fixed

VERSION='projection_only_v1_v2_matched_local_warmup_v1'


def config(variant='warmup',dataset='richhf'):
    if (variant,dataset)!=('warmup','richhf'):raise ValueError('Matched local warmup is RichHF-only')
    c=copy.deepcopy(old.config('warmup','richhf'))
    c['model']['align_evidence']=copy.deepcopy(fixed.make_runner().config('tau010','agiqa3k')['model']['align_evidence'])
    c['train']['matched_local_warmup']=VERSION
    name=f'richhf_{VERSION}_train42_split42'
    c.update(run_id=name,output_dir='outputs/'+name,results_csv='outputs/'+name+'.csv')
    return c


def make_runner():
    spec=importlib.util.spec_from_file_location('_matched_local_warmup',ROOT/'scripts/run_protected_local.py')
    r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
    r.VERSION=VERSION;r.ROOT=ROOT;r.config=config;r.TRAINER_SCRIPT='scripts/train_matched_local_warmup.py'
    from scripts.semantic_repair_offline import check_text_cache
    r.text_cache=check_text_cache
    def dependencies(v,ds):
        if (v,ds)!=('warmup','richhf'):raise ValueError('Matched warmup source is RichHF-only')
        return dict(r.source(),original_text_cache=r.text_cache(config(v,ds)))
    r.dependencies=dependencies
    files=r.local_files
    r.local_files=lambda v:(*files(v),'matched_warmup_budget.json')
    original_verify=r.verify
    def verify(v,ds):
        result=original_verify(v,ds)
        d,t=r.paths(v,ds);budget=r.base.read_json(d/'matched_warmup_budget.json')
        if budget['epochs']!=20 or budget['train_batches']<1 or budget['val_batches']<1 or budget['test_evaluated'] is not False:
            raise ValueError('Wrong matched local warmup budget')
        updates=0
        for event,m,epoch in r.read_rows(t):
            if event=='epoch' and (m.get('train_processed_steps')!=budget['train_batches']
                    or m.get('train_optimizer_updates',-1)<0 or m.get('train_amp_skipped_steps',-1)<0
                    or m['train_optimizer_updates']+m['train_amp_skipped_steps']!=budget['train_batches']):
                raise ValueError('Actual matched warmup step/update budget differs')
            if event=='epoch':
                if (not math.isfinite(m.get('val_val_align_SROCC',float('nan')))
                        or not math.isfinite(m.get('train_train_loss',float('nan')))):
                    raise ValueError('Nonfinite/missing matched warmup loss or validation correlation')
                expected_lr=1e-6+(1e-4-1e-6)*(1+math.cos(math.pi*epoch/20))/2
                if not math.isclose(m.get('lr_align',float('nan')),expected_lr,rel_tol=1e-10,abs_tol=1e-12):
                    raise ValueError('Matched warmup cosine schedule differs')
                updates+=m['train_optimizer_updates']
        if updates<1:raise ValueError('Matched warmup had no successful optimizer update')
        official=r.base.read_json(d/'official_split_manifest.json')
        for group in official['csv_sha256'].values():
            for path,sha in group.items():
                if r.base.digest(path)!=sha:raise ValueError('RichHF label source changed')
        return result
    r.verify=verify
    return r


if __name__=='__main__':
    import argparse,json
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('check-configs','run','status'))
    p.add_argument('--continue',dest='continue_completed',action='store_true');a=p.parse_args();os.chdir(ROOT)
    r=make_runner()
    if a.action=='check-configs':print(json.dumps(config(),indent=2))
    elif a.action=='run':r.run('warmup','richhf',a.continue_completed)
    else:
        r.verify('warmup','richhf');print('matched RichHF warmup complete and verified')
