"""Frozen inference on the original reviewed TRAIN and sealed VAL pairs. Never train."""
import argparse
import copy
import csv
import gc
import html
import json
import os
from pathlib import Path
import sys
import tarfile

os.environ['HF_HUB_OFFLINE'] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
import yaml
from PIL import Image
from scripts import run_align_semantic_repair as study
from scripts.alignment_semantic_diagnostics import validate_cohort_cases
from utils import semantic_diagnostics as diag, semantic_snapshot as snapshot
from utils import semantic_rank_diagnostics as metrics


def csv_rows(path):
    csv.field_size_limit(50_000_000)
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def canonical(cfg):
    c = copy.deepcopy(cfg); c.pop('source_config', None)
    return c


def selected_record(directory, dataset, role, policy):
    """Verify the physical selected weight, never substitute a pretrain/log-only model."""
    d = Path(directory)
    cfg = yaml.safe_load((d/'config_snapshot.yaml').read_text())
    meta = diag.read_json(d/'run_metadata.json')
    table = d.parent/(d.name+'.csv'); rows = csv_rows(table)
    study.verify_comparison(cfg, rows, meta['optimizer_initialization'])
    result = next(json.loads(r['metrics_json']) for r in rows if r['event']=='final')['selection_policies'][policy]
    manifest_path = d/f'semantic_{policy}.json'; weight = d/f'semantic_{policy}.pth'
    manifest = diag.read_json(manifest_path)
    source = study.training.SOURCE_SHA
    if (manifest.get('format') != snapshot.FORMAT or manifest.get('run_id') != d.name
            or manifest.get('epoch') != result['best_epoch'] or manifest.get('last_epoch') != 60
            or manifest.get('selection_policy') != policy or manifest.get('selection_metric') != result['selection_metric']
            or manifest.get('source_sha256') != source or meta['checkpoint']['sha256'] != source
            or not meta.get('checkpoint_verified_after_load') or manifest.get('checkpoint') != weight.name
            or manifest.get('config_sha256') != snapshot.config_digest(canonical(cfg))
            or manifest.get('sha256') != diag.digest(weight)):
        raise ValueError('Selected weight identity/source/policy/SHA mismatch: '+str(d))
    return dict(dataset=dataset, role=role, policy=policy, run_id=d.name, run_dir=str(d), cfg=cfg,
                metadata=meta, selected=result, checkpoint=str(weight), sha256=manifest['sha256'],
                manifest=str(manifest_path), manifest_sha256=diag.digest(manifest_path), csv_sha256=diag.digest(table))


def load_model(record, device):
    """Full strict load including nonpersistent buffers; skip all online initialization."""
    path = Path(record['checkpoint'])
    if diag.digest(path) != record['sha256']:
        raise ValueError('Selected weights changed before loading')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if diag.digest(path) != record['sha256']:
        raise ValueError('Selected weights changed while loading')
    if (payload.get('run_id') != record['run_id'] or payload.get('epoch') != record['selected']['best_epoch']
            or payload.get('selection_policy') != record['policy']
            or payload.get('selection_metric') != record['selected']['selection_metric']
            or payload.get('best_val') != record['selected']['best_val']
            or payload.get('best_test') != record['selected']['best_test']
            or payload.get('source', {}).get('sha256') != study.training.SOURCE_SHA
            or payload.get('config_sha256') != snapshot.config_digest(payload['cfg'])
            or canonical(payload['cfg']) != canonical(record['cfg'])):
        raise ValueError('Full snapshot payload/config differs from completed-run evidence')
    from train_cm_iqa import build_iqa_model
    cfg = copy.deepcopy(payload['cfg']); cfg['train']['pretrained_load_scope'] = 'full'
    model = build_iqa_model(cfg, str(path))
    snapshot.load_strict(model, payload)
    del payload
    return model.to(device).eval()


def validation_input(directory, dataset, control_run):
    folder = Path(directory)
    if folder.name == 'report.json': folder = folder.parent
    report_path = folder/'report.json'; cases_path = folder/'input_cases.json'
    report = diag.read_json(report_path); document = diag.read_json(cases_path)
    if (report.get('version') != 'semantic_diagnostics_v1' or report.get('training_started') is not False
            or report.get('split') != 'val' or report.get('input_cases_sha256') != diag.digest(cases_path)):
        raise ValueError('Validation input must match a previously completed diagnostic report fingerprint')
    diag.validate_cases(document)
    if document['dataset'] != dataset or document.get('cohort_anchor') != control_run:
        raise ValueError('Foreign validation dataset/capture anchor')
    cases = [c for c in document['cases'] if c['review_status']=='confirmed_original_better']
    if not cases:
        raise ValueError('No reviewed directional validation pairs; never auto-label candidates')
    return dict(document=document, cases=cases, path=str(cases_path), sha256=diag.digest(cases_path),
                prior_report=str(report_path), prior_report_sha256=diag.digest(report_path))


def discover_validation(root, explicit, dataset, control_run):
    if explicit is not None:
        return validation_input(explicit, dataset, control_run)
    matches = {}
    for p in sorted(Path(root).rglob('report.json')):
        try: item = validation_input(p.parent, dataset, control_run)
        except (OSError, ValueError, KeyError, TypeError): continue
        matches[item['sha256']] = item
    if len(matches) != 1:
        raise ValueError(f'{dataset}: expected one unique previously sealed VAL pair document, found {len(matches)}. '
                         'Pass --validation-3k or --validation-2023 with the old diagnostic directory containing report.json/input_cases.json.')
    return next(iter(matches.values()))


def require_disjoint(train, val):
    if ({c['row_index'] for c in train} & {c['row_index'] for c in val}
            or {c['image_sha256'] for c in train} & {c['image_sha256'] for c in val}):
        raise ValueError('TRAIN/VAL reviewed images overlap; no generalization comparison permitted')


def preflight(datasets, policies, pairs_root, models, validation_root, explicit):
    records = []; inputs = {}
    for ds in datasets:
        # Existing runner verifies the completed rank trajectory, all snapshots,
        # original optimizer/objective, sealed train labels, and its exact control.
        d,_ = study.verify('rank', ds, pairs_root)
        control = study.control(ds, models)
        reference = diag.read_json(d/'control_reference.json')
        if (reference['run_id'] != control['spec']['run_id'] or reference['checkpoint_sha256'] != control['sha256']
                or reference['csv_sha256'] != diag.digest(control['table'])):
            raise ValueError('Declared control differs from the control pinned by the rank experiment')
        cfg = yaml.safe_load((d/'launch_config.yaml').read_text())
        train_path = d/'semantic_training_pairs.json'
        document, train, _, train_sha = study.training.read_pairs(train_path, cfg['train']['semantic_pair_rank']['pairs_sha256'])
        loaders, split = study.loaders_and_split(cfg)
        study.training.validate_memberships(document, loaders)
        val = discover_validation(validation_root, explicit.get(ds), ds, control['spec']['run_id'])
        meta = diag.read_json(d/'run_metadata.json')
        validate_cohort_cases(val['document'], cfg, d, meta)
        require_disjoint(document['cases'], val['document']['cases'])
        inputs[ds] = dict(train=dict(document=document,cases=train,path=str(train_path),sha256=train_sha), val=val)
        for role, directory in (('control',control['spec']['run_dir']), ('rank',d)):
            for policy in policies:
                record = selected_record(directory, ds, role, policy)
                data = record['metadata']['data_split']
                if (data['dataset_ids_sha256'] != split['dataset_ids_sha256']
                        or data['split_indices_sha256'] != study.digest(split['indices'])):
                    raise ValueError('Model actual cohort differs from the reviewed TRAIN/VAL cohort')
                records.append(record)
    return records, inputs


def public_records(records):
    return [{k:v for k,v in r.items() if k not in ('cfg','metadata','selected')} |
            {'selected_epoch':r['selected']['best_epoch']} for r in records]


def check_inputs(inputs):
    for data in inputs.values():
        for split, item in data.items():
            if diag.digest(item['path']) != item['sha256']:
                raise ValueError('Reviewed pair file changed during inference')
            if split == 'val' and diag.digest(item['prior_report']) != item['prior_report_sha256']:
                raise ValueError('Previous validation report changed during inference')
            for case in item['cases']:
                if diag.digest(case['image_path']) != case['image_sha256']:
                    raise ValueError('Reviewed image changed during inference')


def write_csv(path, rows):
    if not rows: raise ValueError('No diagnostic rows')
    with Path(path).open('x', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def render(output, summary, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={'control':'#93b9df','rank':'#efb36b'}
    groups=sorted({(r['dataset'],r['selection']) for r in rows})
    fig, axes=plt.subplots(len(groups),2,figsize=(13,3.1*len(groups)),squeeze=False,layout='constrained')
    for axes_row,(ds,policy) in zip(axes,groups):
        for ax,split in zip(axes_row,('train','val')):
            for i,model in enumerate(('control','rank')):
                item=next(x for x in summary if (x['dataset'],x['selection'],x['split'],x['model'],x['category'])==(ds,policy,split,model,'all'))
                bars=ax.bar([j+(.19 if i else -.19) for j in range(3)],
                    [item[b]['win_rate'] for b in metrics.BRANCHES],.36,color=colors[model],label=model)
                for bar,b in zip(bars,metrics.BRANCHES):
                    ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.02,
                            f"{item[b]['wins']}/{item['N']}",ha='center',fontsize=8)
            ax.set(xticks=range(3),xticklabels=['Global','Local','Final'],ylim=(0,1.17),ylabel='Reviewed pair win rate',
                   title=f'{ds} / {policy} selection / {split.upper()}')
            ax.legend(loc='upper left',fontsize=8);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Frozen paired inference — descriptive, model-assisted review',fontsize=14)
    fig.savefig(output/'win_rates.png',dpi=320);fig.savefig(output/'win_rates.pdf');plt.close(fig)
    fig, axes=plt.subplots(len(groups),2,figsize=(13,3.1*len(groups)),squeeze=False,layout='constrained')
    for axes_row,(ds,policy) in zip(axes,groups):
        for ax,split in zip(axes_row,('train','val')):
            for model in ('control','rank'):
                selected=[r for r in rows if (r['dataset'],r['selection'],r['split'],r['model'])==(ds,policy,split,model)]
                ax.scatter([r['delta_local'] for r in selected],[r['delta_final'] for r in selected],
                           c=colors[model],label=model,alpha=.8,s=28)
            ax.axhline(0,c='#999999',lw=.8);ax.axvline(0,c='#999999',lw=.8)
            ax.set(xlabel='Local score: original − edited',ylabel='Final score: original − edited',
                   title=f'{ds} / {policy} / {split.upper()}');ax.legend(fontsize=8)
    fig.suptitle('Lower-right quadrant: local ordering correct, final ordering reversed',fontsize=13)
    fig.savefig(output/'local_final_deltas.png',dpi=320);fig.savefig(output/'local_final_deltas.pdf');plt.close(fig)


def run(records, inputs, output, device):
    if output.exists(): raise FileExistsError('Preserve existing diagnostic directory: '+str(output))
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('Requested CUDA unavailable; no inference started')
    from datasets.multi_iqa_dataset import IQAImageTransform
    check_inputs(inputs)
    output.mkdir(parents=True, exist_ok=False)
    rows=[]
    for record in records:
        print('Frozen inference:',record['dataset'],record['role'],record['policy'],flush=True)
        model=load_model(record,device)
        transform=IQAImageTransform(record['cfg']['dataset']['input_size'],train=False)
        with torch.inference_mode():
            for split,item in inputs[record['dataset']].items():
                for case in item['cases']:
                    with Image.open(case['image_path']) as im:image=transform(im.convert('RGB')).unsqueeze(0).to(device)
                    a=diag.infer(model,image,case['original_prompt'])
                    b=diag.infer(model,image,case['edited_prompt'])
                    rows.append(metrics.score_row(record['dataset'],record['role'],record['policy'],split,case,a,b))
        if model.training or any(p.requires_grad or p.grad is not None for p in model.parameters()):
            raise ValueError('Model did not remain frozen/eval')
        if diag.digest(record['checkpoint']) != record['sha256']:
            raise ValueError('Selected weight changed during inference')
        del model;gc.collect()
        if device.startswith('cuda'):torch.cuda.empty_cache()
    check_inputs(inputs)
    summary=metrics.summarize(rows); comparisons=metrics.compare_models(rows)
    write_csv(output/'scores.csv',rows);write_csv(output/'paired_changes.csv',comparisons)
    write_csv(output/'fit_gaps.csv',metrics.fit_gaps(summary))
    flat=[]
    for item in summary:
        for branch in metrics.BRANCHES:
            flat.append({k:v for k,v in item.items() if k not in metrics.BRANCHES} | {'branch':branch} | item[branch])
    write_csv(output/'summary.csv',flat)
    for ds,data in inputs.items():
        for split,item in data.items():
            (output/f'{ds}_{split}_pairs.json').write_bytes(Path(item['path']).read_bytes())
    render(output,summary,rows)
    report=dict(version=metrics.VERSION,training_started=False,epsilon=metrics.EPSILON,
                models=public_records(records),summary=summary,fit_gaps=metrics.fit_gaps(summary),
                inputs={ds:{split:{k:v for k,v in item.items() if k not in ('document','cases')} |
                    {'confirmed_order_pairs':len(item['cases']),'review_provenance':item['document'].get('review_provenance')}
                    for split,item in data.items()} for ds,data in inputs.items()},
                notes=['TRAIN is in-sample fitting; VAL is an already inspected exploratory diagnostic, not a new test benchmark.',
                       'Only previously confirmed_original_better pairs count; candidates/equivalents/rejected pairs are excluded.',
                       'Model-assisted labels are not independent human ground truth; labels concern the changed attribute, not whole-prompt MOS.',
                       'Same deterministic whole-image eval transform for both splits; this is not reconstruction of augmented training losses.',
                       'Both selection policies are fixed in advance; never pick policy using diagnostic or test outcomes.',
                       'Positive delta is original minus edited; ties use epsilon=1e-6. Margin hit uses the original training margin .02.',
                       'Local-positive/final-negative is an observed sign reversal, not proof that the gate caused it.',
                       'Pair-weighted and image-balanced win rates are both reported; related pairs are not independent observations.',
                       'TRAIN/VAL fit gaps describe different small cohorts/category mixtures; they are not statistical proof of overfitting.',
                       'No optimizer, training, online bootstrap, altered scorer or test-split inference.'])
    diag.write_json(output/'report.json',report)
    (output/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>Rank fit diagnostics</title>'
        '<h1>Frozen TRAIN / VAL pair diagnostics</h1><p>'+html.escape(' '.join(report['notes']))+'</p>'
        '<img src="win_rates.png" style="max-width:100%"><img src="local_final_deltas.png" style="max-width:100%">'
        '<pre>'+html.escape(json.dumps(summary,ensure_ascii=False,indent=2))+'</pre>')
    diag.write_json(output/'completion_manifest.json',dict(version=metrics.VERSION,
        files_sha256={p.name:diag.digest(p) for p in output.iterdir() if p.is_file()}))
    print('Complete:',output/'report.html')


def pack(directory, destination):
    if directory.is_symlink() or (directory/'completion_manifest.json').is_symlink():
        raise ValueError('Symlinked diagnostic source refused')
    done=diag.read_json(directory/'completion_manifest.json')
    if done.get('version') != metrics.VERSION:raise ValueError('Wrong diagnostic version')
    report=diag.read_json(directory/'report.json')
    if report.get('version') != metrics.VERSION or report.get('training_started') is not False:
        raise ValueError('Complete frozen report required')
    if not {'report.json','scores.csv','summary.csv','paired_changes.csv','fit_gaps.csv','report.html',
            'win_rates.png','local_final_deltas.png'}.issubset(done['files_sha256']):
        raise ValueError('Incomplete diagnostic artifact manifest')
    files=[]
    for name,sha in done['files_sha256'].items():
        path=directory/name
        if Path(name).name != name or path.is_symlink() or path.suffix not in ('.json','.csv','.html','.png','.pdf'):
            raise ValueError('Unsafe/weight artifact in diagnostic package')
        if diag.digest(path) != sha:raise ValueError('Diagnostic artifact changed: '+name)
        files.append(path)
    files.append(directory/'completion_manifest.json')
    with destination.open('xb') as stream,tarfile.open(fileobj=stream,mode='w:gz') as tar:
        for path in sorted(files):tar.add(path,arcname=path.name,recursive=False)
    print(destination)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('audit','run','pack'))
    p.add_argument('--dataset',choices=(*diag.DATASETS,'all'),default='all')
    p.add_argument('--selection',choices=('quality','joint','all'),default='all')
    p.add_argument('--pairs-root',type=Path,default=Path('run_logs/semantic_train_pairs_ai_review_v1'))
    p.add_argument('--models',type=Path,default=study.DEFAULT_MODELS)
    p.add_argument('--validation-root',type=Path,default=Path('run_logs'))
    p.add_argument('--validation-3k',type=Path);p.add_argument('--validation-2023',type=Path)
    p.add_argument('--device',default='cuda')
    p.add_argument('--output',type=Path,default=Path('run_logs')/metrics.VERSION)
    p.add_argument('--input',type=Path,default=Path('run_logs')/metrics.VERSION)
    a=p.parse_args();os.chdir(ROOT)
    if a.action=='pack':
        pack(a.input,a.output if a.output!=Path('run_logs')/metrics.VERSION else Path(metrics.VERSION+'_results.tar.gz'));return
    datasets=diag.DATASETS if a.dataset=='all' else (a.dataset,)
    policies=('quality','joint') if a.selection=='all' else (a.selection,)
    records,inputs=preflight(datasets,policies,a.pairs_root,a.models,a.validation_root,
                            dict(agiqa3k=a.validation_3k,aigciqa2023=a.validation_2023))
    if a.action=='audit':
        print(json.dumps(dict(version=metrics.VERSION,training_started=False,inference_started=False,
              models=public_records(records),pairs={ds:{s:len(item['cases']) for s,item in data.items()}
              for ds,data in inputs.items()}),indent=2));return
    run(records,inputs,a.output,a.device)


if __name__=='__main__':main()
