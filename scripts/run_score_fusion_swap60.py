"""Swap one task's score fusion at a time, fresh pretraining and matched downstream."""
import json
import os
from pathlib import Path
import sys
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_main_region_60 import make_runner as sixty_runner
from scripts.run_align_tuning import verify_selection_records
from utils.score_fusion_swap import VERSION,PROTOCOL,OPTION,SIGNATURE,IDS
GPUS={'quality_dynamic':0,'align_scalar':1}


def make_runner():
    r=sixty_runner();r.VERSION=PROTOCOL;r.ARMS=tuple(IDS);r.GPU=dict(GPUS)
    r.CONFIG=Path('configs/score_fusion_swap60');r.PROTOCOL_DOC='docs/score_fusion_swap60.md'
    r.PACK_NOTE='Independent swaps: quality_dynamic on GPU0; align_scalar on GPU1. Fresh 60-epoch pretraining then original-path 3K/2023 downstream60. Only score fusion changes; encoders/representations transfer; heads, matching projections and fusion parameters reset downstream. Historical 19-epoch-source results are not equal-budget controls.'
    old_budget=r.original_budget;r.original_budget=lambda:dict(old_budget(),note=r.PACK_NOTE)
    template=sixty_runner();template.VERSION=PROTOCOL
    def expected_config(arm,stage):
        if arm not in IDS or stage not in r.STAGES:raise ValueError('Unknown fusion-swap arm/stage')
        if stage=='pretrain':c=template.expected_config('control',stage)
        else:
            c=yaml.safe_load((r.ROOT/f'configs/current_tuning_reference/{stage}.yaml').read_text())
            c['train'].update(record_split_manifest=True,record_optimizer_initialization=True)
            c['train']['pretrained_checkpoint']=f'outputs/richhf18k_{PROTOCOL}_{arm}_seed42/best_component_anchor_pretrain.pth'
        c['model'][OPTION]=dict(version=VERSION,variant=arm)
        name=f'richhf18k_{PROTOCOL}_{arm}_seed42' if stage=='pretrain' else f'{stage}_{PROTOCOL}_{arm}_train42_split42'
        c.update(run_id=name,output_dir='outputs/'+name,results_csv='outputs/'+name+'.csv')
        return c
    r.expected_config=expected_config
    original_pretrain=r.pretrain_artifacts
    def check_record(rec,arm,stage,c):
        if (rec.get('version')!=VERSION or rec.get('variant')!=arm or rec.get('signature')!=IDS[arm]
                or rec.get('stage')!=stage or rec.get('reset_at_downstream') is not True
                or rec.get('quality_uses_text') is not False or rec.get('preserve_other_initialization_and_rng') is not True):
            raise ValueError('Missing/wrong actual score-fusion configuration/reset record')
        width=c['model']['fusion']['embed_dim'];hidden=c['model'].get('align_gate',{}).get('gate_hidden_dim',c['model']['heads']['mlp_hidden_dim'])
        shapes=({'quality_dynamic_gate.0.weight':[hidden,2*width+2],'quality_dynamic_gate.0.bias':[hidden],
                 'quality_dynamic_gate.3.weight':[1,hidden],'quality_dynamic_gate.3.bias':[1]}
                if arm=='quality_dynamic' else {'align_score_mix_logit':[]})
        params=rec.get('parameters',[])
        if (len(params)!=len(shapes) or {p['name']:p['shape'] for p in params}!=shapes
                or any(len(p.get('sha256',''))!=64 for p in params)):
            raise ValueError('Wrong score-fusion learned parameter shapes/fingerprints')
    r.check_fusion_record=check_record
    def pretrain_artifacts(arm):
        import torch
        fp=original_pretrain(arm);d,table=r.paths(arm,'pretrain')
        init=r.base.read_json(d/'main_pretraining_initialization.json');rec=init.get(OPTION,{})
        check_record(rec,arm,'pretrain',r.config(arm,'pretrain'))
        owners={n:g for g in init['optimizer'] for n in g['parameters']}
        group,lr=('iqa_heads',1e-4) if arm=='quality_dynamic' else ('align_gate',1e-5)
        for p in rec['parameters']:
            owner=owners.get('iqa.'+p['name'],{})
            if owner.get('name')!=group or owner.get('lr')!=lr:raise ValueError('Wrong fusion optimizer ownership/LR')
        if arm=='quality_dynamic' and 'iqa.quality_mix_logit' in owners:raise ValueError('Unused quality scalar still optimized')
        if arm=='align_scalar' and any(n.startswith('iqa.align_gate.') for n in owners):raise ValueError('Unused dynamic align gate still optimized')
        for row in r.rows(table):
            if row['event']=='epoch':
                m=json.loads(row['metrics_json'])
                if m.get('train_score_fusion_swap_code')!=IDS[arm] or m.get('train_score_fusion_clean_calls')!=r.BATCHES:
                    raise ValueError('Fusion swap not executed for all Clean View training batches')
        p=torch.load(fp['checkpoint'],map_location='cpu',weights_only=False);state=p['model'];sig=state.get('iqa.'+SIGNATURE)
        if (not isinstance(sig,torch.Tensor) or sig.dtype!=torch.int64 or sig.ndim!=0 or int(sig)!=IDS[arm]
                or any(k.startswith(('iqa.quality_dynamic_gate.','iqa.align_score_mix_logit','iqa.align_gate.')) for k in state)):
            raise ValueError('Wrong fusion signature or leaked reset-only fusion parameters')
        fp[OPTION]=dict(version=VERSION,variant=arm,signature=IDS[arm],reset_fusion_at_downstream=True)
        return fp
    r.pretrain_artifacts=pretrain_artifacts
    def downstream_artifacts(arm,ds,fp):
        common=r.downstream_runner();common.verify_selection_records=verify_selection_records;common.verify(arm,ds,None,fp)
        d,t=r.paths(arm,ds);meta=r.base.read_json(d/'run_metadata.json');rec=meta.get(OPTION,{})
        check_record(rec,arm,'downstream',r.config(arm,ds))
        if fp.get(OPTION)!=dict(version=VERSION,variant=arm,signature=IDS[arm],reset_fusion_at_downstream=True):
            raise ValueError('Wrong fusion pretraining source variant')
        rr=r.rows(t)
        if [json.loads(x['metrics_json']) for x in rr if x['event']=='score_fusion_swap_initialization']!=[rec]:raise ValueError('Initialization event/runtime mismatch')
        from scripts.run_align_40plus20 import verify_lrs,verify_step_budget
        verify_lrs(rr,meta['optimizer_initialization']);verify_step_budget(rr,r.base.read_json(d/'data_split_manifest.json'))
        for row in rr:
            if row['event']=='epoch' and json.loads(row['metrics_json']).get('train_train_score_fusion_swap_code')!=IDS[arm]:
                raise ValueError('Wrong actual downstream fusion mode')
        for peer in r.ARMS:
            if peer==arm:continue
            pd,_=r.paths(peer,ds)
            if (pd/'completion_manifest.json').exists():
                a=r.base.read_json(pd/'data_split_manifest.json');b=r.base.read_json(d/'data_split_manifest.json')
                if any(a[k]!=b[k] for k in ('indices','dataset_ids_sha256')):raise ValueError('Different paired downstream membership')
    r.downstream_artifacts=downstream_artifacts
    original_run=r.run
    def run(arms,phase,skip_complete=False,preflight_only=False):
        if len(arms)!=1:raise ValueError('Choose --arm quality_dynamic (GPU0) or align_scalar (GPU1) for training')
        r.GPU=GPUS[arms[0]]
        return original_run(arms,phase,skip_complete,preflight_only)
    r.run=run
    original_pack=r.pack
    def pack(arms,destination):
        r.GPU=GPUS[arms[0]] if len(arms)==1 else dict(GPUS)
        return original_pack(arms,destination)
    r.pack=pack
    return r


if __name__=='__main__':make_runner().main()
