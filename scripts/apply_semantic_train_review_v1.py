"""Apply the uploaded TRAIN preview review to NEW files; never seal or train."""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.semantic_training import read_pairs
from utils.refit_protocol import digest,file_digest

BUNDLE=ROOT/'run_logs/semantic_train_visual_review_v1.json'
SOURCE=Path('run_logs/semantic_train_pairs_v1')
OUTPUT=Path('run_logs/semantic_train_pairs_ai_review_v1')
REASON_CATALOG='semantic_train_review_reasons_v1'
# Generic explanations only. Image-specific decisions/identities are delivered
# in the conversation's local JSON, never encoded in this repository.
REASONS={
    'color':'可见相关目标或区域为{original}或相近色调，比{edited}更符合；只确认颜色，不确认原句数量、身份或文字等其余内容。',
    'bluegray':'目标呈蓝灰或冷蓝色调而非红色，原描述相对更符合，不声称为纯蓝色，也不据此确认整句完全正确。',
    'entity':'可辨认目标类别与{original}相符，{edited}较不匹配；不确认原句未改动的属性。',
    'character':'该AI生成角色的人物呈现与原{original}描述较相符；仅针对虚构角色描述，不判断真实人物性别身份。',
    'count':'可辨认相关目标数量为{original}，比{edited}更符合；不额外确认未改动的身份、颜色或文字。',
    'above':'所述参照对象的可见上下关系与{original}较相符，{edited}较不符合；不确认未改动的其余描述。',
    'front':'所述参照对象的可见前后关系与{original}较相符，{edited}较不符合；不确认未改动的其余描述。',
    'unclear_color':'目标本身、照明或周围颜色混杂，不能可靠确认{original}比{edited}更符合，保留待复核。',
    'unclear_role':'生成角色外观、面部或形体模糊/畸变，不能可靠确认{original}与{edited}的相对关系，保留待复核。',
    'unclear_entity':'仅见局部或结构复杂，相关实体或属性区域不够清楚，不能可靠确认{original}优于{edited}。',
    'unclear_reference':'参照对象、目标边界或前后/数量关系不唯一，不能可靠确认原描述更好，保留待复核。',
    'missing_target':'没有清楚呈现本次所指目标，不能把背景或其他对象当作该目标的证据；两种表述均缺少可靠对应，排除。',
    'proper_name':'被替换词属于人名/犬种等专名或类别名称，不是普通颜色属性，排除词法误替换。',
    'grammar':'替换引入重复措辞或语法混淆，不能作为独立的语义负例，排除。',
    'bad_count':'原数量缺少可靠图像支持，候选数量亦不符或引入语法混淆，不默认原描述为真，排除。',
    'edited_better':'所指目标更符合候选{edited}，不能用作原描述更好的监督；排除该配对，不倒置原Prompt。',
    'original_unsupported':'原{original}缺少清楚图像支持，不能确认比{edited}更好，排除该配对。',
}


def apply(source,output,bundle_path=BUNDLE,datasets=None,dry_run=False):
    source,output=Path(source).resolve(),Path(output).resolve()
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('Use disjoint source/output roots; preserve original candidates')
    bundle_raw=Path(bundle_path).read_bytes();bundle=json.loads(bundle_raw)
    bundle_sha=hashlib.sha256(bundle_raw).hexdigest()
    if (bundle.get('version')!='semantic_train_visual_review_bundle_v1'
            or bundle.get('human_review_completed') is not False):
        raise ValueError('Expected the explicitly model-assisted review bundle')
    selected=tuple(bundle['datasets']) if datasets is None else tuple(datasets)
    prepared=[]
    # Check ALL requested documents/previews and destinations before writing.
    for ds in selected:
        expected=bundle['datasets'][ds];folder=source/ds;target=output/ds
        if target.exists():raise FileExistsError('Preserve existing reviewed output: '+str(target))
        document,_,raw,sha=read_pairs(folder/'pairs.json',expected['source_pairs_sha256'],require_review=False)
        if (document['dataset']!=ds or document['dataset_ids_sha256']!=expected['dataset_ids_sha256']
                or document['split_indices_sha256']!=expected['split_indices_sha256']
                or {c['case_id'] for c in document['cases']}!=set(expected['decisions'])):
            raise ValueError('Uploaded candidate identity/split differs: '+ds)
        train=set(document['training_indices'])
        if any(c['row_index'] not in train for c in document['cases']):
            raise ValueError('Non-TRAIN row found in candidate document')
        assets=folder/'assets'
        actual_previews={}
        names={f'image_{c["row_index"]}.jpg' for c in document['cases']}
        for name in sorted(names):
            path=assets/name
            if path.is_symlink() or not path.resolve().is_relative_to(assets.resolve()):
                raise ValueError('Reviewed preview changed: '+str(path))
            actual_previews[name]=file_digest(path)
        if digest(actual_previews)!=expected['previews_digest']:
            raise ValueError('Reviewed preview collection changed: '+ds)
        reviewed=copy.deepcopy(document)
        for case in reviewed['cases']:
            decision=dict(expected['decisions'][case['case_id']])
            if set(decision)=={'review_status','reason_id'}:
                reason=decision.pop('reason_id')
                if bundle.get('reason_catalog')!=REASON_CATALOG or reason not in REASONS:
                    raise ValueError('Unknown compact review reason catalog')
                decision['review_note']='AI目视初审：'+REASONS[reason].format(original=case['focus_original'],edited=case['focus_edited'])
            if (set(decision)!={'review_status','review_note'}
                    or decision['review_status'] not in ('confirmed_original_better','candidate','rejected')
                    or not decision['review_note'].strip()):
                raise ValueError('Invalid explicit review decision')
            case.update(decision,reviewer=bundle['reviewer'])
        reviewed['review_provenance']=dict(method=bundle['method'],human_review_completed=False,
            reviewer=bundle['reviewer'],review_date=bundle['review_date'],source_pairs_sha256=sha,
            review_bundle_sha256=bundle_sha,reviewed_previews_sha256=expected['previews_digest'],
            evidence='Uploaded 320px JPEG training previews; no model scores or validation/test outcomes used.',
            label_scope='Relative changed-attribute faithfulness only; original whole Prompt may still be mismatched.',
            independent_human_ground_truth=False,
            limitations='Conservative model-assisted preliminary review; small selected training subset, not a full semantic benchmark.')
        if not any(c['review_status']=='confirmed_original_better' for c in reviewed['cases']):
            raise ValueError('No confirmed training relations in review; no files written')
        prepared.append((ds,document,reviewed,raw,sha))
    for ds,original,reviewed,raw,sha in prepared:
        counts={s:sum(c['review_status']==s for c in reviewed['cases']) for s in ('confirmed_original_better','candidate','rejected')}
        print(ds,counts)
        if dry_run:continue
        target=output/ds;target.mkdir(parents=True,exist_ok=False)
        path=target/'pairs.json'
        with path.open('x') as stream:json.dump(reviewed,stream,ensure_ascii=False,indent=2,allow_nan=False)
        read_pairs(path)  # Valid version/reviewer/provenance and nonempty ordering set.
        with (target/'review_records.csv').open('x',newline='',encoding='utf-8-sig') as stream:
            fields=('case_id','row_index','category','review_status','reviewer','review_note')
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
            writer.writerows({k:c[k] for k in fields} for c in reviewed['cases'])
        audit=dict(version=bundle['version'],training_started=False,sealed_by_this_command=False,source_pairs_sha256=sha,
            reviewed_pairs_sha256=file_digest(path),review_bundle_sha256=bundle_sha,counts=counts,
            confirmed_unique_images=len({c['row_index'] for c in reviewed['cases'] if c['review_status']=='confirmed_original_better'}),
            confirmed_by_category={cat:sum(c['category']==cat and c['review_status']=='confirmed_original_better' for c in reviewed['cases'])
                                   for cat in ('entity','color','count','spatial')},human_review_completed=False)
        with (target/'review_audit.json').open('x') as stream:json.dump(audit,stream,ensure_ascii=False,indent=2)
        if (source/ds/'pairs.json').read_bytes()!=raw:
            raise ValueError('Original candidate document changed while applying review')
        print('Created:',path)
    if dry_run:print('Dry run only; no files written.')
    else:print('Original candidates preserved. No sealing or training started.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root',type=Path,default=SOURCE);p.add_argument('--output-root',type=Path,default=OUTPUT)
    p.add_argument('--review-bundle',type=Path,default=BUNDLE,help='Local review JSON delivered in conversation; never stored in GitHub')
    p.add_argument('--dataset',choices=('agiqa3k','aigciqa2023'));p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    source=a.source_root if a.source_root.is_absolute() else ROOT/a.source_root
    output=a.output_root if a.output_root.is_absolute() else ROOT/a.output_root
    bundle=a.review_bundle if a.review_bundle.is_absolute() else ROOT/a.review_bundle
    apply(source,output,bundle,datasets=(a.dataset,) if a.dataset else None,dry_run=a.dry_run)


if __name__=='__main__':main()
