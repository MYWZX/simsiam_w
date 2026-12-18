"""Validation-guided local ratio refinement; reuse six completed stages, GPU0."""
import copy
import csv
import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_simsiam_ratio60 as previous
from utils.simsiam_ratio_search import FINE_PROTOCOL, FINE_WEIGHTS, NAMES, MASS

REFERENCES='docs/simsiam_ratio60_fine_references.json'
REFERENCES_SHA='a83b34c832ce4ea8b46e21484674621063277caef195d7a2e0850d825b93f9e3'
REUSED=('control','answer225')


def make_runner():
    # A separate module namespace keeps the existing runner/metadata unchanged.
    spec=importlib.util.spec_from_file_location('_simsiam_ratio60_fine',ROOT/'scripts/run_simsiam_ratio60.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.PROTOCOL=FINE_PROTOCOL;module.WEIGHTS=FINE_WEIGHTS
    r=module.make_runner();r.CONFIG=Path('configs/simsiam_ratio60_fine')
    r.PROTOCOL_DOC='docs/simsiam_ratio60_fine.md'
    r.PACK_NOTE='Refine I-Answer versus I-Prompt around the previous validation winner. Fix I-I=.15, Prompt-Answer=.05 and total=.65. Reuse both complete control and answer225 (pretrain and downstream). Three fresh 60-epoch pretrains and six fresh 60-epoch downstream runs, no warmup. Rank only the mean four validation SROCCs; tests report only. No automatic baseline replacement.'
    r.reference_ratio=previous.make_runner()
    if r.base.digest(ROOT/REFERENCES)!=REFERENCES_SHA:raise ValueError('Pinned previous-result reference changed')
    r.reused_references=r.base.read_json(ROOT/REFERENCES)
    expected=r.expected_config
    def expected_config(arm,stage):
        if arm in REUSED:return copy.deepcopy(r.reference_ratio.config(arm,stage))
        return expected(arm,stage)
    r.expected_config=expected_config

    def verify_reused(arm,stage):
        fp=r.reference_ratio.verify(arm,stage)
        d,t=r.reference_ratio.paths(arm,stage);pin=r.reused_references[arm]
        if (r.base.digest(d/'completion_manifest.json')!=pin[stage]['completion_sha256']
                or r.base.digest(t)!=pin[stage]['csv_sha256']
                or fp['sha256']!=pin['source_sha256']
                or fp['run_id']!=pin[stage]['source_run_id']
                or fp['simsiam_relation_weights']!=dict(zip(NAMES,FINE_WEIGHTS[arm]))):
            raise ValueError('Previous ratio source/results differ; preserve outputs, no automatic retraining')
        return fp
    r.verify_reused=verify_reused
    source=r.source;verify=r.verify;artifacts=r.pretrain_artifacts
    r.source=lambda arm:r.verify_reused(arm,'pretrain') if arm in REUSED else source(arm)
    r.verify=lambda arm,stage:r.verify_reused(arm,stage) if arm in REUSED else verify(arm,stage)
    def pretrain_artifacts(arm):
        if arm in REUSED:raise ValueError('All reference stages are read-only; never reseal')
        return artifacts(arm)
    r.pretrain_artifacts=pretrain_artifacts
    preflight=r.preflight
    def fine_preflight(plan,skip_complete=False):
        for arm in REUSED:
            for stage in r.STAGES:r.verify_reused(arm,stage)
        return preflight(plan,skip_complete)
    r.preflight=fine_preflight
    rank=module.rank_validation
    def rank_validation(records):
        result=rank(records)
        result.sort(key=lambda x:(-x['validation_mean_srocc'],0 if x['arm']=='control' else 1 if x['arm']=='answer225' else 2,x['arm']))
        return result
    module.rank_validation=rank_validation;r.rank_validation=rank_validation

    def pack(arms,destination):
        if tuple(arms)!=r.ARMS:raise ValueError('Pack all fine ratios and both reused references')
        summary=r.summarize();files=set();sources={}
        for arm,stage in r.stages(arms,'all'):
            sources[arm]=r.verify(arm,stage);d,t=r.paths(arm,stage);files.add(t)
            files.update(p for p in d.iterdir() if p.is_file() and p.suffix in ('.json','.yaml','.jsonl','.log'))
        files.update((r.ROOT/r.CONFIG).glob('*/*.yaml'));files.add(r.ROOT/r.PROTOCOL_DOC);files.add(r.ROOT/REFERENCES)
        files.update(r.ROOT/'docs'/n for n in ('current_tuning_reference.json','current_tuning_reference.md'))
        proof=dict(version=FINE_PROTOCOL,sources=sources,gpu=0,candidate_pretrains=3,reused_pretrains=2,
                   new_downstream_runs=6,reused_downstream_runs=4,total_stages=15,
                   pretrain_epochs=60,downstream_epochs=60,coefficient_mass=MASS,
                   reused_references=r.reused_references,references_sha256=REFERENCES_SHA,note=r.PACK_NOTE)
        if any(p.is_symlink() for p in files):raise ValueError('Symlinked results refused')
        with Path(destination).open('xb') as f,tarfile.open(fileobj=f,mode='w:gz') as tar:
            for p in sorted(files):tar.add(p,arcname=str(p.relative_to(r.ROOT)),recursive=False)
            stream=io.StringIO();w=csv.DictWriter(stream,fieldnames=list(summary['records'][0]));w.writeheader();w.writerows(summary['records'])
            for name,obj in [('simsiam_ratio_protocol.json',proof),('validation_ratio_ranking.json',summary),('comparison.csv',stream.getvalue())]:
                data=(obj if isinstance(obj,str) else json.dumps(obj,indent=2,allow_nan=False)).encode();info=tarfile.TarInfo(name);info.size=len(data);tar.addfile(info,io.BytesIO(data))
        print(destination)
    r.pack=pack
    module.make_runner=lambda:r
    r.main=module.main
    return r


if __name__=='__main__':make_runner().main()
