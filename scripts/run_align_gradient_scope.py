"""Auxiliary gradient routing controls and an independently budgeted matched RichHF warmup."""
import argparse
import copy
import io
import json
import os
from pathlib import Path
import sys
import tarfile
os.environ['HF_HUB_OFFLINE']='1'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import yaml
from scripts import run_align_local_rank as local_rank
from scripts import run_matched_local_warmup as warmup
from utils import semantic_training as training
from utils import matched_local_warmup as transfer

VERSION='projection_only_v1_v2_align_gradient_scope_v1'
ARMS=('head','local','warm')
DEFAULT_PAIRS=local_rank.DEFAULT_PAIRS
DEFAULT_MODELS=Path('run_logs/semantic_capture_plan_v1/models.json')


def make_runner(arm,pairs_root=DEFAULT_PAIRS,models_file=DEFAULT_MODELS):
    if arm not in ARMS:raise ValueError('Unknown gradient scope/warm arm')
    r=local_rank.load_protocol('_gradient_scope_'+arm)
    r.VERSION=VERSION+'_'+arm;r.PROTOCOL_DOC='docs/align_gradient_scope.md'
    internal='warm' if arm=='warm' else 'rank';r.VARIANTS=(internal,)
    old=local_rank.make_runner(pairs_root)
    original_config=r.config;capture_control=r.control
    def config(v,ds,pairs=pairs_root):
        if v!=internal:raise ValueError('Wrong internal arm')
        if arm!='warm':
            c=original_config(v,ds,pairs)
            c['train']['semantic_pair_rank'].update(version=training.ROUTED_RANK_VERSION,weight=.01,gradient_scope=arm)
        else:
            c=copy.deepcopy(r.parent.make_runner().config('tau010',ds))
            name=f'{ds}_{r.VERSION}_{v}_train42_split42'
            c.update(run_id=name,output_dir='outputs/'+name,results_csv='outputs/'+name+'.csv')
            c['train']['export_semantic_snapshots']='semantic_selected_v1'
            w=warmup.make_runner();d,_=w.paths('warmup','richhf')
            manifest=d/'local_checkpoint_manifest.json'
            sha=r.diagnostics.read_json(manifest)['sha256'] if manifest.is_file() else None
            c['train']['local_warm_start']=dict(version=transfer.VERSION,checkpoint=str((d/'best_local.pth').relative_to(ROOT)),sha256=sha)
        return c
    r.config=config
    def control(ds,models=models_file):
        if arm=='warm':return capture_control(ds,models or DEFAULT_MODELS)
        old.ROOT=r.ROOT
        d,t=old.verify('rank',ds,pairs_root)
        prior=yaml.safe_load((d/'launch_config.yaml').read_text());candidate=config(internal,ds,pairs_root)
        comparable=copy.deepcopy(candidate)
        for k in ('run_id','output_dir','results_csv'):comparable[k]=prior[k]
        comparable['train']['semantic_pair_rank'].pop('gradient_scope')
        comparable['train']['semantic_pair_rank']['version']=training.LOCAL_RANK_VERSION
        if comparable!=prior:raise ValueError('Routing arm changed more than the declared auxiliary gradient scope')
        m=r.diagnostics.read_json(d/'run_metadata.json');s=r.diagnostics.read_json(d/'semantic_quality.json')
        return dict(spec=dict(run_id=d.name,run_dir=str(d),dataset=ds,role='previous_local_rank'),
                    cfg=prior,metadata=m,table=str(t),checkpoint=str(d/'semantic_quality.pth'),sha256=s['sha256'])
    r.control=control
    original_verify=r.verify
    def verify(v,ds,pairs=pairs_root):
        d,t=original_verify(v,ds,pairs)
        m=r.diagnostics.read_json(d/'run_metadata.json');c=config(v,ds,pairs)
        if arm!='warm':
            record=m.get('semantic_training_pairs',{});route=record.get('gradient_routing',{})
            prefixes=list(training.ROUTING_PREFIXES[arm]);normal=route.get('normal_trainable_parameters',[])
            if (record.get('version')!=training.ROUTED_RANK_VERSION
                    or record.get('objective')!=dict(outputs=['s_align_patch'],local_coefficient=.01,final_coefficient=0.,margin=.02)
                    or route.get('version')!=training.ROUTED_RANK_VERSION or route.get('scope')!=arm
                    or route.get('prefixes')!=prefixes or route.get('cached_visual_detached') is not True
                    or route.get('auxiliary_autocast_weight_cache') is not False
                    or route.get('main_mos_routing')!='unchanged' or not normal
                    or route.get('parameters')!=[n for n in normal if n.startswith(tuple(prefixes))]
                    or any(not any(n.startswith(p) for n in route.get('parameters',[])) for p in prefixes)):
                raise ValueError('Missing/incorrect auxiliary gradient routing proof')
        reference=r.diagnostics.read_json(d/'control_reference.json');ctl=control(ds)
        if (reference['run_id']!=ctl['spec']['run_id'] or reference['checkpoint_sha256']!=ctl['sha256']
                or reference['csv_sha256']!=r.file_digest(ctl['table'])):
            raise ValueError('Wrong bound control for this gradient scope/warm experiment')
        if arm!='warm':
            cd=Path(ctl['spec']['run_dir'])
            if r.file_digest(d/'semantic_training_pairs.json')!=r.file_digest(cd/'semantic_training_pairs.json'):
                raise ValueError('Routing arm changed the sealed TRAIN pairs')
        return d,t
    r.verify=verify;r.internal=internal;r.arm=arm
    original_run=r.run
    def run(variants,datasets,pairs,models,continue_completed=False,dry_run=False,preflight_only=False):
        if arm=='warm' and not dry_run:
            # Verify the complete selected warm source before creating a new
            # downstream directory or starting its trainer, not just at load.
            for ds in datasets:transfer.source_payload(config(internal,ds,pairs))
        return original_run(variants,datasets,pairs,models,continue_completed,dry_run,preflight_only)
    r.run=run
    return r


def warm_preflight():
    w=warmup.make_runner();w.source()
    c=w.config('warmup','richhf')
    from scripts.semantic_repair_offline import check_text_cache
    check_text_cache(c)
    from datasets import build_dataloaders
    from train_cm_iqa import unpack_loaders
    from utils.pretrain_refit import dataset_manifest
    cfg=copy.deepcopy(c);cfg['loader'].update(num_workers=0,pin_memory=False)
    loaders=unpack_loaders(build_dataloaders(cfg))
    raw=(loaders[0].dataset.datasets[0].dataset,loaders[1].dataset.datasets[0],loaders[2].dataset.datasets[0])
    manifest=dataset_manifest(raw)
    print('Matched warmup official memberships verified:',manifest['counts'])
    return w


def stages(queue,datasets):
    arms=('head','local') if queue=='direct' else ('warm',) if queue=='warm-chain' else ARMS if queue=='all' else (queue,)
    result=[]
    if queue in ('warmup','warm-chain','all'):result.append(('warmup','richhf'))
    if queue=='warmup':return result
    result.extend((arm,ds) for arm in arms for ds in datasets)
    return result


def preflight(plan,pairs_root,models,continue_completed):
    has_warm=any(a in ('warmup','warm') for a,_ in plan)
    w=warm_preflight() if has_warm else None
    warm_ready=False
    if w is not None:
        d,t=w.paths('warmup','richhf')
        if d.exists() or t.exists():
            if not continue_completed:raise FileExistsError('Preserve existing warmup: '+str(d))
            w.verify('warmup','richhf');warm_ready=True
        elif not any(a=='warmup' for a,_ in plan):
            raise FileNotFoundError('Complete the matched RichHF warmup before standalone warm downstream')
    for arm,ds in plan:
        if arm=='warmup':continue
        r=make_runner(arm,pairs_root,models)
        if arm=='warm' and not warm_ready:
            # No fictional SHA or completion is supplied. Validate the existing
            # control, actual cohort and output paths now; exact source/tensor
            # checks happen after the pending warmup completes, before launch.
            ctl=r.control(ds,models);c=r.config(r.internal,ds,pairs_root)
            d,t=r.paths(r.internal,ds)
            if d.exists() or t.exists():raise FileExistsError('Warm source pending but downstream artifacts already exist; preserve: '+str(d))
            c['train'].pop('local_warm_start')
            _,split=r.loaders_and_split(c);old=ctl['metadata']['data_split']
            if split['dataset_ids_sha256']!=old['dataset_ids_sha256'] or r.digest(split['indices'])!=old['split_indices_sha256']:
                raise ValueError('Pending warm downstream actual cohort differs from its capture control')
            print('Pending matched warm source; final SHA/transfer checks deferred:',ds)
        else:r.run((r.internal,),(ds,),pairs_root,models,continue_completed,preflight_only=True)


def run(queue,datasets,pairs_root,models,continue_completed=False,dry_run=False,only_preflight=False):
    plan=stages(queue,datasets)
    if dry_run:
        configs=[warmup.config() if a=='warmup' else make_runner(a,pairs_root).config('warm' if a=='warm' else 'rank',ds,pairs_root) for a,ds in plan]
        print(json.dumps(dict(version=VERSION,training_started=False,plan=plan,configs=configs,
            note='Null SHAs are pending sources, never permission to train without verification. Extra RichHF budget=20 epochs.'),indent=2));return
    preflight(plan,pairs_root,models,continue_completed)
    if only_preflight:return
    for arm,ds in plan:
        if arm=='warmup':warmup.make_runner().run('warmup','richhf',continue_completed)
        else:
            r=make_runner(arm,pairs_root,models)
            r.run((r.internal,),(ds,),pairs_root,models,continue_completed)


def pack(datasets,pairs_root,models,destination,arms=ARMS):
    files=set();controls={}
    for arm in arms:
        r=make_runner(arm,pairs_root,models)
        for ds in datasets:
            d,t=r.verify(r.internal,ds,pairs_root);files.add(t)
            files.update(p for p in d.iterdir() if p.is_file() and p.suffix in ('.json','.jsonl','.yaml','.log'))
            ctl=r.control(ds,models);ct=Path(ctl['table']);cd=Path(ctl['spec']['run_dir']);files.add(ct)
            files.update(cd/n for n in ('config_snapshot.yaml','run_metadata.json','semantic_quality.json','semantic_joint.json') if (cd/n).is_file())
            controls[arm+'/'+ds]=dict(run_id=ctl['spec']['run_id'],csv_sha256=r.file_digest(ct),selected_quality_sha256=ctl['sha256'])
    if 'warm' in arms:
        w=warmup.make_runner();w.verify('warmup','richhf');d,t=w.paths('warmup','richhf');files.add(t)
        files.update(p for p in d.iterdir() if p.is_file() and p.suffix in ('.json','.yaml','.log'))
    files.update([ROOT/'docs/align_gradient_scope.md',ROOT/'docs/current_tuning_reference.json'])
    proof=dict(version=VERSION,source_sha256=training.SOURCE_SHA,arms=list(arms),controls=controls,
        auxiliary_objective='.01*local pair hinge, margin .02 for head/local arms only',
        head_prefixes=list(training.ROUTING_PREFIXES['head']),local_prefixes=list(training.ROUTING_PREFIXES['local']),
        main_mos_routing='baseline all-task training unchanged',downstream_epochs_each=60,datasets=list(datasets),
        additional_richhf_warmup_epochs=20 if 'warm' in arms else 0,warm_downstream_pair_rank=False,
        task_gradient_probe_enabled=False,
        warm_transfer='only region-word projections; RichHF score head explicitly discarded',
        note=('Warm has additional pretraining cost; no equal-total-budget claim. ' if 'warm' in arms else 'Matched original pretraining and 60-epoch downstream budget. ')
             +'No new human labels or independent test-set inference.')
    if any(p.is_symlink() for p in files):raise ValueError('Symlinked result artifact refused')
    with Path(destination).open('xb') as stream,tarfile.open(fileobj=stream,mode='w:gz') as tar:
        for p in sorted(files):tar.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
        data=json.dumps(proof,indent=2).encode();entry=tarfile.TarInfo('gradient_scope_protocol.json');entry.size=len(data);tar.addfile(entry,io.BytesIO(data))
    print(destination)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('head','local','warmup','warm','direct','warm-chain','all','check-configs','preflight','status','pack'))
    p.add_argument('--queue',choices=('direct','warm-chain','all'),default='all')
    p.add_argument('--dataset',choices=('agiqa3k','aigciqa2023'));p.add_argument('--pairs-root',type=Path,default=DEFAULT_PAIRS)
    p.add_argument('--models',type=Path,default=DEFAULT_MODELS);p.add_argument('--continue',dest='continue_completed',action='store_true')
    p.add_argument('--dry-run',action='store_true');p.add_argument('--output',type=Path)
    a=p.parse_args();os.chdir(ROOT);datasets=('agiqa3k','aigciqa2023') if a.dataset is None else (a.dataset,)
    if a.output and a.action!='pack':p.error('--output only applies to pack')
    if a.dry_run and a.action in ('status','pack'):p.error('--dry-run only applies to configuration/preflight/run plans')
    if a.action=='pack':
        arms=('head','local') if a.queue=='direct' else ('warm',) if a.queue=='warm-chain' else ARMS
        suffix='' if a.queue=='all' else '_'+a.queue
        pack(datasets,a.pairs_root,a.models,a.output or ROOT/(VERSION+suffix+'_results.tar.gz'),arms);return
    if a.action=='status':
        for arm,ds in stages(a.queue,datasets):
            r=warmup.make_runner() if arm=='warmup' else make_runner(arm,a.pairs_root,a.models)
            internal='warmup' if arm=='warmup' else r.internal;d,t=r.paths(internal,ds)
            if not d.exists() and not t.exists():print(arm,ds,'pending');continue
            if not (d/'completion_manifest.json').is_file():
                print(arm,ds,'incomplete (running or interrupted; inspect console.log)');continue
            try:
                r.verify(internal,ds) if arm=='warmup' else r.verify(internal,ds,a.pairs_root)
                print(arm,ds,'complete and verified')
            except Exception as e:print(arm,ds,'blocked/interrupted:',str(e))
        return
    queue=a.queue if a.action in ('preflight','check-configs') else a.action
    run(queue,datasets,a.pairs_root,a.models,a.continue_completed,a.dry_run or a.action=='check-configs',a.action=='preflight')


if __name__=='__main__':main()
