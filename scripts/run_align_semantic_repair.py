"""Independent residual-scoring / reviewed-TRAIN-ranking downstream controls."""
import argparse
import copy
import csv
import html
import io
import json
import math
import os
os.environ['HF_HUB_OFFLINE'] = '1'
from pathlib import Path
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
import yaml
from PIL import Image
from scripts import run_align_fixed_temperature as parent
from scripts import run_align_tuning as protocol
from scripts.run_align_representation import verify_comparison
from scripts.run_align_40plus20 import verify_lrs, verify_step_budget
from utils import semantic_training as training, semantic_diagnostics as diagnostics
from utils.refit_protocol import digest, file_digest, split_manifest, image_identity_order
from scripts.semantic_repair_offline import check_text_cache

VERSION = 'projection_only_v1_v2_align_semantic_repair_v1'
DATASETS = ('agiqa3k', 'aigciqa2023')
VARIANTS = ('stats', 'rank')
DEFAULT_PAIRS = Path('run_logs/semantic_train_pairs_v1')
DEFAULT_MODELS = Path('run_logs/semantic_capture_plan_v1/models.json')
PROTOCOL_DOC = 'docs/align_semantic_repair.md'


def write_json(path, value):
    with Path(path).open('x') as f:json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def config(variant, dataset, pairs_root=DEFAULT_PAIRS):
    if variant not in VARIANTS or dataset not in DATASETS:
        raise ValueError('Only independent stats/rank arms on 3K/2023')
    c = copy.deepcopy(parent.make_runner().config('tau010', dataset))
    name = f'{dataset}_{VERSION}_{variant}_train42_split42'
    c.update(run_id=name, output_dir='outputs/' + name, results_csv='outputs/' + name + '.csv')
    c['train']['export_semantic_snapshots'] = 'semantic_selected_v1'
    if variant == 'stats':
        c['model']['align_match_residual'] = {'version': 'match_statistics_residual_v1'}
    else:
        folder = Path(pairs_root) / dataset
        manifest = folder / 'review_manifest.json'
        sha = diagnostics.read_json(manifest)['pairs_sha256'] if manifest.is_file() else None
        c['train']['semantic_pair_rank'] = dict(version=training.RANK_VERSION,
            pairs_file=str(folder / 'reviewed_pairs.json'), pairs_sha256=sha, weight=.02, margin=.02)
    return c


def loaders_and_split(c):
    from datasets import build_dataloaders
    from train_cm_iqa import unpack_loaders
    cfg = copy.deepcopy(c);cfg['loader'].update(num_workers=0, pin_memory=False)
    loaders = unpack_loaders(build_dataloaders(cfg))
    return loaders, split_manifest(*loaders)


def prepare(dataset, pairs_root, limit):
    c = config('stats', dataset, pairs_root)
    loaders, split = loaders_and_split(c)
    ds = loaders[0].dataset.dataset;paths = image_identity_order(ds)
    from scripts.alignment_semantic_diagnostics import original_prompt
    folder = Path(pairs_root) / dataset
    folder.mkdir(parents=True, exist_ok=False);(folder / 'assets').mkdir()
    cases=[];cards=[]
    # Limit sampled TRAIN images, not hand-picked model successes/failures.
    for i in split['indices']['train'][:limit]:
        prompt = original_prompt(ds, i);edits = diagnostics.replacements(prompt)
        if not edits:continue
        sha = file_digest(paths[i]);asset = f'image_{i}.jpg'
        with Image.open(paths[i]) as im:
            thumb=im.convert('RGB');thumb.thumbnail((320,320));thumb.save(folder/'assets'/asset, quality=80)
        for edit in edits:
            cases.append(dict(case_id=f'{i}_{edit["category"]}', row_index=i, image_path=paths[i], image_sha256=sha,
                original_prompt=prompt, review_status='candidate', reviewer='', review_note='', **edit))
        cards.append(f'<section><h2>TRAIN row {i}</h2><img src="assets/{asset}"><p>{html.escape(prompt)}</p>'
            + ''.join(f'<p>{i}_{e["category"]}: {html.escape(e["edited_prompt"])}</p>' for e in edits) + '</section>')
    doc=dict(version=training.PAIR_FORMAT, dataset=dataset, split='train', source_checkpoint_sha256=training.SOURCE_SHA,
        dataset_ids_sha256=split['dataset_ids_sha256'], split_indices_sha256=digest(split['indices']),
        training_indices=split['indices']['train'], cases=cases,
        review_provenance={'method':'unreviewed_lexical_candidates','human_review_completed':False})
    write_json(folder/'pairs.json',doc)
    (folder/'review.html').write_text('<!doctype html><meta charset="utf-8"><h1>TRAIN candidate review — no automatic negative labels</h1>'
        '<p>Edit pairs.json: confirm original is more faithful than the edit using the image; record reviewer and review_note. '
        'Set review_provenance to the actual review method. Candidates/equivalent/rejected pairs are not ordering supervision. '
        'These are not the previous validation diagnostic cases.</p>'+''.join(cards))
    print(dataset, 'TRAIN candidates:',len(cases),folder/'pairs.json')


def seal(dataset, pairs_root):
    folder=Path(pairs_root)/dataset
    doc, cases, raw, sha=training.read_pairs(folder/'pairs.json')
    if doc['dataset']!=dataset:raise ValueError('Wrong reviewed dataset')
    loaders,_=loaders_and_split(config('stats',dataset,pairs_root))
    training.validate_memberships(doc,loaders)
    if (folder/'reviewed_pairs.json').exists() or (folder/'review_manifest.json').exists():
        raise FileExistsError('Preserve existing sealed supervision; use a new pairs-root for another study')
    with (folder/'reviewed_pairs.json').open('xb') as f:f.write(raw)
    write_json(folder/'review_manifest.json',dict(version=training.PAIR_FORMAT,dataset=dataset,split='train',
        pairs_sha256=sha,confirmed_pairs=len(cases),unique_images=len({c['image_path'] for c in cases}),
        dataset_ids_sha256=doc['dataset_ids_sha256'],split_indices_sha256=doc['split_indices_sha256'],
        review_provenance=doc.get('review_provenance')))
    print('Sealed:',folder/'review_manifest.json')


def control(dataset, models_file):
    from scripts.alignment_semantic_diagnostics import specs
    candidates=[x for x in specs(models_file) if x['dataset']==dataset and x['role']=='region_tau01']
    if len(candidates)!=1:raise ValueError('One exact region_tau01 capture control required per dataset')
    record=diagnostics.snapshot_evidence(ROOT,candidates[0])
    # Actual recorded members and physical checkpoint SHA, not run-name/seed inference.
    diagnostics.validation_cohort(record['cfg'],record['spec']['run_dir'],record['metadata'])
    return record


def paths(variant,dataset):
    name=f'{dataset}_{VERSION}_{variant}_train42_split42'
    return ROOT/'outputs'/name,ROOT/'outputs'/(name+'.csv')


def audit_training_probe(c,directory):
    """Diagnostic activation follows the actual launch configuration.

    This study inherits fixed-temperature configs WITHOUT task_gradient_probe.
    Forward evidence statistics are distinct and remain mandatory in the CSV.
    """
    path=Path(directory)/'task_gradient_probe.jsonl'
    configured=c['train'].get('task_gradient_probe')
    if not configured:
        if path.exists():
            raise ValueError('Unexpected task gradient file for a disabled probe; preserve and inspect provenance')
        return dict(version='semantic_repair_gradient_audit_v1',enabled=False,status='not_enabled',
            reason='Launch config did not enable task_gradient_probe; no task gradient measurements were requested.',
            raw_file=None,raw_sha256=None,gradient_conflict_assessable=False)
    if configured!={'version':'same_forward_v1','epochs':[1,10,30,60],'batches':2}:
        raise ValueError('Unsupported configured task gradient schedule')
    if not path.is_file():
        raise ValueError('Enabled task gradient probe file is missing; no records will be reconstructed')
    from utils.task_gradient_audit import audit_probe_records
    audit=audit_probe_records([json.loads(x) for x in path.read_text().splitlines()],'aregionword')
    if audit['unavailable_group_records']:
        print('[DIAGNOSTIC WARNING] Raw unavailable gradients retained; results verified separately:',audit['unavailable_group_records'])
    return dict(version='semantic_repair_gradient_audit_v1',enabled=True,status=audit['diagnostics_status'],
        raw_file=path.name,raw_sha256=file_digest(path),observations=audit,
        gradient_conflict_assessable=audit['diagnostics_status']=='complete')


def verify(variant,dataset,pairs_root=DEFAULT_PAIRS):
    d,table=paths(variant,dataset)
    if not (d/'completion_manifest.json').is_file():
        raise RuntimeError('Pending/interrupted experiment; preserve all outputs: '+str(d))
    done=diagnostics.read_json(d/'completion_manifest.json')
    for name,sha in done['files_sha256'].items():
        if not (d/name).is_file():raise ValueError('Completed artifact missing: '+name)
        if file_digest(d/name)!=sha:raise ValueError('Completed artifact changed: '+name)
    if file_digest(table)!=done['csv_sha256']:raise ValueError('Completed CSV changed')
    c=config(variant,dataset,pairs_root)
    if yaml.safe_load((d/'launch_config.yaml').read_text())!=c:raise ValueError('Launched config changed')
    protocol.base.require_subset(c,yaml.safe_load((d/'config_snapshot.yaml').read_text()))
    launch=diagnostics.read_json(d/'launch_manifest.json')
    if (launch.get('version')!=VERSION or launch.get('variant')!=variant or launch.get('dataset')!=dataset
            or launch['source']['sha256']!=training.SOURCE_SHA
            or launch['config_sha256']!=file_digest(d/'launch_config.yaml')):
        raise ValueError('Launch identity/source mismatch')
    m=diagnostics.read_json(d/'run_metadata.json');groups=m['optimizer_initialization']
    if m['checkpoint']['sha256']!=training.SOURCE_SHA or not m['checkpoint_verified_after_load']:
        raise ValueError('Wrong/unverified source')
    rows=parent.read_rows(table);epochs=verify_comparison(c,rows,groups)
    parent.verify_initialization(c,m);parent.verify_diagnostics(c,rows);verify_lrs(rows,groups)
    split=diagnostics.read_json(d/'data_split_manifest.json');verify_step_budget(rows,split)
    if (m['seed']!=42 or m['split_seed']!=42 or split['train_seed']!=42 or split['split_seed']!=42
            or m['data_split']!={k:v for k,v in split.items() if k!='indices'}):
        raise ValueError('Actual split/seed metadata mismatch')
    expected=protocol.expected_group_lrs(c)
    for group in groups:
        if not math.isclose(group['lr'],expected[group['name']],rel_tol=1e-12) or group['weight_decay']!=.002:
            raise ValueError('Optimizer policy changed')
    if variant=='stats':
        record=m.get('match_residual_initialization',{})
        params=record.get('parameters',[])
        if (record.get('version')!='match_statistics_residual_v1' or record.get('initial_logit_delta')!=0
                or len(params)!=4 or sum(math.prod(p['shape']) for p in params)!=129
                or m.get('semantic_training_pairs')):raise ValueError('Stats initialization/independence missing')
    elif variant=='rank':
        options=c['train']['semantic_pair_rank'];document,cases,_,sha=training.read_pairs(options['pairs_file'],options['pairs_sha256'])
        if (file_digest(d/'semantic_training_pairs.json')!=sha
                or m.get('semantic_training_pairs',{}).get('pairs_sha256')!=sha
                or m.get('match_residual_initialization') or document['dataset']!=dataset
                or document['dataset_ids_sha256']!=split['dataset_ids_sha256']
                or document['split_indices_sha256']!=split['split_indices_sha256']
                or document['training_indices']!=split['indices']['train']
                or any(case['row_index'] not in split['indices']['train'] for case in document['cases'])):
            raise ValueError('Training pair provenance/independence mismatch')
    elif variant=='warm':
        from utils.matched_local_warmup import verify_transfer_record
        verify_transfer_record(c,m.get('local_warm_start'))
        if m.get('semantic_training_pairs') or m.get('match_residual_initialization'):
            raise ValueError('Warm projection control must have no paired ranking or residual scorer')
    else:raise ValueError('Unsupported semantic experiment variant')
    total_pair_coverage=0.0
    for row in epochs:
        metrics=json.loads(row['metrics_json']);t=c['train'];p='train_train_'
        expected_loss=sum(weight*metrics[p+key] for key,weight in (
            ('quality',t['lambda_quality']),('align',t['lambda_align']),('align_global',t['lambda_align_aux']),
            ('align_patch',t['lambda_align_aux']),('rank_quality',t['lambda_rank_quality']),
            ('rank_align',t['lambda_rank_align']),('srocc_quality',t['lambda_srocc_quality']),
            ('srocc_align',t['lambda_srocc_align']),('pert',t['lambda_pert'])))
        if variant=='rank':
            raw=metrics[p+'semantic_pair_rank'];weighted=metrics[p+'weighted_semantic_pair_rank']
            if not math.isclose(weighted,t['semantic_pair_rank']['weight']*raw,rel_tol=1e-3,abs_tol=1e-7):raise ValueError('Ranking weight mismatch')
            expected_loss+=weighted
            coverage=metrics[p+'semantic_pair_coverage']
            if not math.isfinite(coverage) or not 0<=coverage<=1:raise ValueError('Invalid reviewed TRAIN coverage')
            if coverage==0 and (raw!=0 or weighted!=0):raise ValueError('Ranking loss claimed without matched training pairs')
            total_pair_coverage+=coverage
        elif any('semantic_pair_rank' in key for key in metrics):raise ValueError('Stats arm unexpectedly used semantic ranking')
        if not math.isclose(metrics[p+'loss'],expected_loss,rel_tol=1e-3,abs_tol=1e-6):raise ValueError('Effective training objective mismatch')
    if variant=='rank' and total_pair_coverage<=0:
        raise ValueError('No actual reviewed TRAIN pairs used in any epoch')
    for policy in ('quality','joint'):
        manifest=diagnostics.read_json(d/f'semantic_{policy}.json')
        selected=json.loads(next(r['metrics_json'] for r in rows if r['event']=='final'))['selection_policies'][policy]
        if (manifest.get('format')!='semantic_selected_v1' or manifest['run_id']!=c['run_id']
                or manifest['last_epoch']!=60 or manifest['epoch']!=selected['best_epoch']
                or manifest['selection_policy']!=policy or manifest['selection_metric']!=selected['selection_metric']
                or file_digest(d/f'semantic_{policy}.pth')!=manifest['sha256'] or manifest['source_sha256']!=training.SOURCE_SHA):
            raise ValueError('Complete selected snapshot fingerprint mismatch')
    control_record=diagnostics.read_json(d/'control_reference.json')
    if any(control_record[k]!=split[k] for k in ('dataset_ids_sha256','split_indices_sha256')):
        raise ValueError('Candidate/control actual memberships differ')
    if control_record['region_word_initialization']!=m['region_word_initialization']:
        raise ValueError('Initial region projections differ from the diagnosed tau=.1 control')
    original_groups={g['name']:g for g in control_record['optimizer_initialization']}
    if len(groups)!=len(original_groups):raise ValueError('Optimizer group membership changed')
    for group in groups:
        old=original_groups[group['name']]
        extra=129 if variant=='stats' and group['name']=='align' else 0
        if (group['parameter_count']!=old['parameter_count']+extra or group['lr']!=old['lr']
                or group['weight_decay']!=old['weight_decay']):raise ValueError('Existing optimizer membership/LR changed')
    audit=audit_training_probe(c,d)
    if not audit['enabled']:
        print('[TASK GRADIENT] not_enabled:',c['run_id'],'(training/results verified separately)')
    return d,table


def run(variants,datasets,pairs_root,models_file,continue_completed=False,dry_run=False,preflight_only=False):
    if dry_run:
        print(json.dumps({'version':VERSION,'configs':[config(v,ds,pairs_root) for v in variants for ds in datasets],
            'note':'No training. Null ranking SHA means review/seal is still required. Both arms start at pinned pretraining, not saved downstream models.'},indent=2));return
    fingerprint=protocol.source();pending=[];controls={}
    # All requested sources, labels, splits and output paths before ANY launch.
    for ds in datasets:
        controls[ds]=control(ds,models_file)
        for variant in variants:
            c=config(variant,ds,pairs_root);training.validate_configuration(c)
            d,table=paths(variant,ds)
            if d.exists() or table.exists():
                if not continue_completed:raise FileExistsError('Preserve existing outputs: '+str(d))
                verify(variant,ds,pairs_root);print('Verified complete; skip:',variant,ds);continue
            loaders,split=loaders_and_split(c)
            current=controls[ds]['metadata']['data_split']
            if (split['dataset_ids_sha256']!=current['dataset_ids_sha256']
                    or digest(split['indices'])!=current['split_indices_sha256']):raise ValueError('Actual source control split changed')
            if variant=='rank':training.ReviewedTrainPairs(c,loaders)
            pending.append((variant,ds,c,split))
    if pending:
        cache = check_text_cache(pending[0][2])
        print('[OFFLINE CLIP CACHE]', json.dumps(cache))
    if preflight_only:
        print('Preflight passed; no trainer started. Pending:',[(v,ds) for v,ds,_,_ in pending]);return
    if pending and not torch.cuda.is_available():raise RuntimeError('CUDA server required; cloud CPU training refused')
    for variant,ds,c,split in pending:
        d,table=paths(variant,ds);d.mkdir(parents=True,exist_ok=False)
        with (d/'launch_config.yaml').open('x') as f:yaml.safe_dump(c,f,sort_keys=False)
        write_json(d/'source_fingerprint.json',fingerprint)
        ctl=controls[ds]
        write_json(d/'control_reference.json',dict(run_id=ctl['spec']['run_id'],checkpoint_sha256=ctl['sha256'],
            csv_sha256=file_digest(ctl['table']),table=ctl['table'],checkpoint=ctl['checkpoint'],
            optimizer_initialization=ctl['metadata']['optimizer_initialization'],
            region_word_initialization=ctl['metadata']['region_word_initialization'],
            dataset_ids_sha256=split['dataset_ids_sha256'],split_indices_sha256=digest(split['indices'])))
        write_json(d/'launch_manifest.json',dict(version=VERSION,variant=variant,dataset=ds,
            source=fingerprint,config_sha256=file_digest(d/'launch_config.yaml'),original_text_cache=cache))
        command=[sys.executable,'-u','train_cm_iqa.py','--config',str(d/'launch_config.yaml')]
        with (d/'console.log').open('x') as log:
            process=subprocess.Popen(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
            for line in process.stdout:log.write(line);log.flush();print(line,end='',flush=True)
            code = process.wait()
            if code != 0:
                raise RuntimeError(f'Trainer exited {code}; inspect {d / "console.log"}; outputs preserved: {d}')
        # Derived metadata/logs only; weight hashes live in snapshot manifests.
        files=[p for p in d.iterdir() if p.is_file() and p.suffix in ('.json','.jsonl','.yaml','.log')]
        write_json(d/'completion_manifest.json',dict(version=VERSION,files_sha256={p.name:file_digest(p) for p in files},csv_sha256=file_digest(table)))
        verify(variant,ds,pairs_root)


def pack(variants,datasets,pairs_root,destination,extra_records=None):
    files=set();probe_reports={}
    for v in variants:
        for ds in datasets:
            d,table=verify(v,ds,pairs_root);files.add(table)
            probe_reports[config(v,ds,pairs_root)['run_id']]=audit_training_probe(config(v,ds,pairs_root),d)
            files.update(p for p in d.iterdir() if p.is_file() and p.suffix in ('.json','.jsonl','.yaml','.log'))
            control_record=diagnostics.read_json(d/'control_reference.json');ct=Path(control_record['table'])
            if file_digest(ct)!=control_record['csv_sha256']:raise ValueError('Control CSV changed')
            files.add(ct)
            cd=ROOT/'outputs'/control_record['run_id']
            files.update(cd/name for name in ('config_snapshot.yaml','run_metadata.json','semantic_quality.json') if (cd/name).is_file())
    files.update([ROOT/PROTOCOL_DOC,ROOT/'docs/current_tuning_reference.json'])
    with Path(destination).open('xb') as stream,tarfile.open(fileobj=stream,mode='w:gz') as tar:
        for p in sorted(files):
            if p.is_symlink():raise ValueError('Refuse symlinked result artifacts')
            tar.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
        data=json.dumps(dict(version='semantic_repair_gradient_audit_v1',runs=probe_reports,
            note='Training results, source, selection, optimizer, loss, split, budget and selected weight SHA were verified independently. '
                 'not_enabled is not a zero gradient or evidence of no conflict; no records were fabricated.'),
            ensure_ascii=False,indent=2,allow_nan=False).encode()
        entry=tarfile.TarInfo('task_gradient_audit.json');entry.size=len(data);tar.addfile(entry,io.BytesIO(data))
        for name,record in (extra_records or {}).items():
            if Path(name).name != name or not name.endswith('.json') or name == 'task_gradient_audit.json':
                raise ValueError('Extra protocol records must be unique root JSON files')
            data=json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False).encode()
            entry=tarfile.TarInfo(name);entry.size=len(data);tar.addfile(entry,io.BytesIO(data))
    print(destination)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('check-configs','prepare-pairs','seal-pairs','pack-pairs','preflight','run','status','pack'))
    p.add_argument('--variant',choices=(*VARIANTS,'all'),default='all');p.add_argument('--dataset',choices=DATASETS)
    p.add_argument('--pairs-root',type=Path,default=DEFAULT_PAIRS);p.add_argument('--models',type=Path,default=DEFAULT_MODELS)
    p.add_argument('--limit',type=int,default=128);p.add_argument('--output',type=Path)
    p.add_argument('--dry-run',action='store_true');p.add_argument('--continue',dest='continue_completed',action='store_true')
    a=p.parse_args();os.chdir(ROOT)
    if a.limit<1:p.error('Positive candidate image limit required')
    if a.dry_run and a.action not in ('check-configs','run','preflight'):p.error('--dry-run only applies to configuration/run plans')
    if a.continue_completed and a.action not in ('run','preflight'):p.error('--continue only applies to run/preflight')
    if a.output is not None and a.action not in ('pack','pack-pairs'):p.error('--output only applies to packaging')
    datasets=DATASETS if a.dataset is None else (a.dataset,);variants=VARIANTS if a.variant=='all' else (a.variant,)
    if a.action in ('check-configs','run','preflight'):
        run(variants,datasets,a.pairs_root,a.models,a.continue_completed,a.dry_run or a.action=='check-configs',a.action=='preflight')
    elif a.action=='prepare-pairs':
        for ds in datasets:prepare(ds,a.pairs_root,a.limit)
    elif a.action=='seal-pairs':
        for ds in datasets:seal(ds,a.pairs_root)
    elif a.action=='pack-pairs':
        if a.dataset is None or a.output is None:p.error('pack-pairs needs --dataset and --output (small separate review packs)')
        folder=a.pairs_root/a.dataset
        files=[x for x in folder.rglob('*') if x.is_file() and x.suffix in ('.json','.html','.jpg','.jpeg','.png')]
        if not (folder/'pairs.json').is_file():raise ValueError('Prepare TRAIN candidates before review packaging')
        if any(x.is_symlink() for x in files):raise ValueError('Refuse symlinked review artifacts')
        with a.output.open('xb') as stream,tarfile.open(fileobj=stream,mode='w:gz') as tar:
            for item in sorted(files):tar.add(item,arcname=str(Path(a.dataset)/item.relative_to(folder)),recursive=False)
        print(a.output)
    elif a.action=='status':
        for ds in datasets:
            for v in variants:
                d,t=paths(v,ds)
                if not d.exists() and not t.exists():print(v,ds,'pending');continue
                try:verify(v,ds,a.pairs_root);print(v,ds,'complete and verified')
                except Exception as error:print(v,ds,'blocked/interrupted:',str(error))
    else:
        scope=('' if a.variant=='all' else '_'+a.variant)+('' if a.dataset is None else '_'+a.dataset)
        pack(variants,datasets,a.pairs_root,a.output or ROOT/(VERSION+scope+'_results.tar.gz'))


if __name__=='__main__':main()
