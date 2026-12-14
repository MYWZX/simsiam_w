"""Fixed-mass four-relation ratio search; reuse verified original60 control, GPU0."""
import argparse
import copy
import csv
import io
import json
import math
import os
from pathlib import Path
import sys
import tarfile
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_main_region_60 import make_runner as sixty_runner
from scripts.run_align_tuning import verify_selection_records
from utils.simsiam_ratio_search import PROTOCOL,KEYS,NAMES,WEIGHTS,BASE,MASS,effective_weights,record
CONTROL_SHA='88466f0b07e9c932404b316c33ef1a3facb09aaf03d1f7ec3a8576a09ff35814'
CONTROL_COMPLETION='a9e811d2bc4deb980213b675be847f04626960bebcb497658d1d6453c16c8a51'


def rank_validation(records):
    """Only four validation SROCCs determine the cross-dataset winner."""
    arms=sorted({x['arm'] for x in records});rank=[]
    for arm in arms:
        rows=[x for x in records if x['arm']==arm]
        if {x['dataset'] for x in rows}!={'agiqa3k','aigciqa2023'} or len(rows)!=2:
            raise ValueError('Both validation datasets required for each ratio')
        values=[x[k] for x in rows for k in ('val_quality_SROCC','val_align_SROCC')]
        if not all(math.isfinite(v) for v in values):raise ValueError('Nonfinite validation score')
        rank.append(dict(arm=arm,validation_mean_srocc=sum(values)/4,weights=dict(zip(NAMES,WEIGHTS[arm]))))
    rank.sort(key=lambda x:(-x['validation_mean_srocc'],0 if x['arm']=='control' else 1,x['arm']))
    return rank


def make_runner():
    r=sixty_runner();r.VERSION=PROTOCOL;r.ARMS=tuple(WEIGHTS);r.GPU=0
    r.CONFIG=Path('configs/simsiam_ratio60');r.PROTOCOL_DOC='docs/simsiam_ratio60.md'
    r.PACK_NOTE='Coefficient sum fixed0.65, six neighboring ratio candidates. Reuse the pinned completed original60 pretrain control; only original-path downstream controls are new. Candidate selection uses mean validation Quality/Alignment SROCC across 3K and2023, not test scores. No claim of a global optimum or equal gradient magnitudes.'
    reference=sixty_runner();r.reference_runner=reference
    budget=r.original_budget;r.original_budget=lambda:dict(budget(),note=r.PACK_NOTE)
    template=sixty_runner();template.VERSION=PROTOCOL
    def expected_config(arm,stage):
        if arm not in WEIGHTS or stage not in r.STAGES:raise ValueError('Unknown ratio arm/stage')
        if arm=='control' and stage=='pretrain':return copy.deepcopy(reference.config('control','pretrain'))
        if stage=='pretrain':
            c=template.expected_config('control','pretrain');c['train'].update(dict(zip(KEYS,WEIGHTS[arm])))
        else:
            c=yaml.safe_load((r.ROOT/f'configs/current_tuning_reference/{stage}.yaml').read_text())
            c['train'].update(record_split_manifest=True,record_optimizer_initialization=True)
            directory=reference.config('control','pretrain')['output_dir'] if arm=='control' else f'outputs/richhf18k_{PROTOCOL}_{arm}_seed42'
            c['train']['pretrained_checkpoint']=directory+'/best_component_anchor_pretrain.pth'
        name=f'richhf18k_{PROTOCOL}_{arm}_seed42' if stage=='pretrain' else f'{stage}_{PROTOCOL}_{arm}_train42_split42'
        c.update(run_id=name,output_dir='outputs/'+name,results_csv='outputs/'+name+'.csv')
        return c
    r.expected_config=expected_config
    original_pretrain=r.pretrain_artifacts
    def pretrain_artifacts(arm):
        if arm=='control':raise ValueError('Control pretraining is read-only reuse, never newly sealed')
        fp=original_pretrain(arm);d,t=r.paths(arm,'pretrain');init=r.base.read_json(d/'main_pretraining_initialization.json')
        if init.get('simsiam_relation_weights')!=dict(zip(NAMES,WEIGHTS[arm])):raise ValueError('Wrong actual initialization ratio')
        c=r.config(arm,'pretrain')
        if effective_weights(c['train'])!=WEIGHTS[arm]:raise ValueError('Wrong effective relation weights')
        for row in r.rows(t):
            if row['event']!='epoch':continue
            m=json.loads(row['metrics_json'])
            if not math.isclose(m.get('train_relation_weight_total',-1),MASS,abs_tol=1e-12):raise ValueError('Wrong effective coefficient mass')
            for name,raw,w in zip(NAMES,('img','img_answer','img_prompt','prompt_answer'),WEIGHTS[arm]):
                if (not math.isclose(m.get('train_relation_weight_'+name,-1),w,abs_tol=1e-12)
                        or not math.isclose(m.get('train_relation_weighted_'+name,float('nan')),w*m['train_'+raw],rel_tol=1e-8,abs_tol=1e-10)):
                    raise ValueError('Wrong actual relation contribution: '+name)
        fp['simsiam_relation_weights']=record(c['train']);fp['control_pretraining_reused']=False
        return fp
    r.pretrain_artifacts=pretrain_artifacts
    old_source=r.source
    def reference_source():
        fp=reference.source('control')
        if (fp['sha256']!=CONTROL_SHA or fp['completion_sha256']!=CONTROL_COMPLETION or fp['selected_epoch']!=9
                or fp['budget']['epochs']!=60 or effective_weights(reference.config('control','pretrain')['train'])!=BASE):
            raise ValueError('Wrong/missing pinned original60 control; preserve source, no automatic retraining')
        return dict(fp,simsiam_relation_weights=dict(zip(NAMES,BASE)),control_pretraining_reused=True)
    r.reference_source=reference_source
    r.source=lambda arm:reference_source() if arm=='control' else old_source(arm)
    def downstream_artifacts(arm,ds,fp):
        common=r.downstream_runner();common.verify_selection_records=verify_selection_records;common.verify(arm,ds,None,fp)
        if fp.get('simsiam_relation_weights')!=dict(zip(NAMES,WEIGHTS[arm])):raise ValueError('Wrong selected ratio source')
        d,t=r.paths(arm,ds);meta=r.base.read_json(d/'run_metadata.json');rr=r.rows(t)
        from scripts.run_align_40plus20 import verify_lrs,verify_step_budget
        verify_lrs(rr,meta['optimizer_initialization']);verify_step_budget(rr,r.base.read_json(d/'data_split_manifest.json'))
        for peer in r.ARMS:
            if peer==arm:continue
            pd,_=r.paths(peer,ds)
            if (pd/'completion_manifest.json').is_file():
                a=r.base.read_json(pd/'data_split_manifest.json');b=r.base.read_json(d/'data_split_manifest.json')
                if any(a[k]!=b[k] for k in ('indices','dataset_ids_sha256')):raise ValueError('Ratio candidates have different actual memberships')
    r.downstream_artifacts=downstream_artifacts
    old_preflight=r.preflight
    def preflight(plan,skip_complete=False):
        reference_source() # Require existing control before any candidate begins.
        return old_preflight(plan,skip_complete)
    r.preflight=preflight
    def summary():
        records=[]
        for arm in r.ARMS:
            for ds in r.DATASETS:
                r.verify(arm,ds);_,t=r.paths(arm,ds);rr=r.rows(t)
                v=next(x for x in rr if x['event']=='best_val');test=next(x for x in rr if x['event']=='best_test')
                if v['epoch']!=test['epoch']:raise ValueError('Selected validation/test epochs differ')
                val=json.loads(v['metrics_json']);tt=json.loads(test['metrics_json'])
                rec=dict(arm=arm,dataset=ds,selected_epoch=int(v['epoch']))
                for prefix,data in [('val',val),('test',tt)]:
                    for task in ('quality','align'):
                        for metric in ('SROCC','PLCC'):rec[f'{prefix}_{task}_{metric}']=data[f'{prefix}_{task}_{metric}']
                records.append(rec)
        ranking=rank_validation(records)
        return dict(version=PROTOCOL,criterion='mean of four selected-epoch validation SROCCs',
                    validation_ranking=ranking,best_observed_ratio=ranking[0],
                    no_global_optimum_claim=True,test_used_for_selection=False,records=records)
    r.summarize=summary
    def pack(arms,destination):
        if tuple(arms)!=r.ARMS:raise ValueError('Pack all ratios including control for an auditable comparison')
        summary_record=r.summarize();files=set();sources={}
        for arm,stage in r.stages(arms,'all'):
            sources[arm]=r.verify(arm,stage);d,t=r.paths(arm,stage);files.add(t)
            files.update(p for p in d.iterdir() if p.is_file() and p.suffix in ('.json','.yaml','.jsonl','.log'))
        files.update((r.ROOT/r.CONFIG).glob('*/*.yaml'));files.add(r.ROOT/r.PROTOCOL_DOC)
        files.update(r.ROOT/'docs'/name for name in ('current_tuning_reference.json','current_tuning_reference.md'))
        proof=dict(version=PROTOCOL,sources=sources,gpu=0,candidate_pretrains=6,reused_pretrains=1,downstream_runs=14,
                   pretrain_epochs=60,downstream_epochs=60,coefficient_mass=MASS,note=r.PACK_NOTE)
        if any(p.is_symlink() for p in files):raise ValueError('Symlinked results refused')
        with Path(destination).open('xb') as f,tarfile.open(fileobj=f,mode='w:gz') as tar:
            for p in sorted(files):tar.add(p,arcname=str(p.relative_to(r.ROOT)),recursive=False)
            csv_stream=io.StringIO();writer=csv.DictWriter(csv_stream,fieldnames=list(summary_record['records'][0]));writer.writeheader();writer.writerows(summary_record['records'])
            for name,obj in [('simsiam_ratio_protocol.json',proof),('validation_ratio_ranking.json',summary_record),('comparison.csv',csv_stream.getvalue())]:
                data=(obj if isinstance(obj,str) else json.dumps(obj,indent=2,allow_nan=False)).encode();info=tarfile.TarInfo(name);info.size=len(data);tar.addfile(info,io.BytesIO(data))
        print(destination)
    r.pack=pack
    return r


def main():
    r=make_runner();p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('check-configs','preflight','run','status','summarize','pack'))
    p.add_argument('--arm',choices=(*r.ARMS,'all'),default='all')
    p.add_argument('--stage',choices=('pretrain','downstream','all'),default='all')
    p.add_argument('--continue',dest='skip_complete',action='store_true')
    p.add_argument('--output',type=Path)
    a=p.parse_args();os.chdir(r.ROOT);arms=r.ARMS if a.arm=='all' else (a.arm,)
    if a.output and a.action not in ('pack','summarize'):p.error('--output requires pack or summarize')
    if a.action=='check-configs':
        print(json.dumps(dict(version=PROTOCOL,training_started=False,stages=[dict(arm=x,stage=s,config=r.config(x,s)) for x,s in r.stages(arms,a.stage)]),indent=2));return
    if a.action=='summarize':
        data=json.dumps(r.summarize(),indent=2,allow_nan=False)
        if a.output:
            with a.output.open('x') as f:f.write(data)
        print(data);return
    if a.action=='pack':
        if a.stage!='all' or a.arm!='all':p.error('Pack requires all ratios and stages')
        r.pack(arms,a.output or r.ROOT/(PROTOCOL+'_results.tar.gz'));return
    if a.action=='status':
        n=0;plan=r.stages(arms,a.stage)
        for arm,stage in plan:
            d,t=r.paths(arm,stage)
            if not d.exists() and not t.exists():print(arm,stage,'pending');continue
            if not (d/'completion_manifest.json').exists():print(arm,stage,'incomplete; outputs preserved');continue
            r.verify(arm,stage);n+=1;print(arm,stage,'verified (reused)' if arm=='control' and stage=='pretrain' else 'verified')
        print('Verified:',n,'/',len(plan));return
    r.run(arms,a.stage,a.skip_complete,a.action=='preflight')


if __name__=='__main__':main()
