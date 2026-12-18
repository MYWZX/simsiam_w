"""Fine ratio protocol: real objectives, pinned reuse, fresh artifacts and packaging."""
import contextlib
import copy
import csv
import io
import json
import math
from pathlib import Path
import shutil
import tempfile
import tarfile
import unittest
from unittest.mock import patch
import torch
import yaml

from scripts import run_simsiam_ratio60_fine as study
from scripts import run_simsiam_ratio60 as previous
from utils.simsiam_ratio_search import FINE_PROTOCOL,FINE_WEIGHTS,PROTOCOL,WEIGHTS,KEYS,NAMES,effective_weights
from utils.main_region_pretraining import record_initialization
from train_cm_pretrain import build_optimizer,_extract_representation_state
from test_score_fusion_swap60 import cfg as old_cfg
from test_main_region_pretraining import make
import test_simsiam_ratio60 as original_tests
import test_align_tuning as downstream_fixture


def cfg(arm='answer2125'):
    c=old_cfg(None);c['train']['main_pretraining_protocol']=FINE_PROTOCOL
    c['train'].update(dict(zip(KEYS,FINE_WEIGHTS[arm])));return c


class FineRatioTests(unittest.TestCase):
    def test_isolated_fifteen_configs_and_only_declared_weight_changes(self):
        r=study.make_runner();old=previous.make_runner()
        self.assertEqual(len(r.stages(r.ARMS,'all')),15);self.assertEqual(r.GPU,0)
        self.assertEqual(previous.PROTOCOL,PROTOCOL);self.assertEqual(len(previous.WEIGHTS),7)
        self.assertEqual(old.config('answer225','pretrain')['train']['main_pretraining_protocol'],PROTOCOL)
        for arm in r.ARMS:
            for stage in r.STAGES:
                c=r.config(arm,stage)
                if arm in study.REUSED:
                    self.assertEqual(c,old.config(arm,stage));continue
                expected=copy.deepcopy(old.config('answer225',stage))
                for k in ('run_id','output_dir','results_csv'):expected[k]=c[k]
                if stage=='pretrain':
                    expected['train'].update(dict(zip(KEYS,FINE_WEIGHTS[arm])),main_pretraining_protocol=FINE_PROTOCOL)
                    self.assertNotIn('pretrained_checkpoint',c['train'])
                    self.assertEqual(effective_weights(c['train']),FINE_WEIGHTS[arm])
                else:expected['train']['pretrained_checkpoint']=c['train']['pretrained_checkpoint']
                self.assertEqual(c,expected);self.assertEqual(c['train']['epochs'],60)
        with patch('torch.cuda.is_available',return_value=False),patch.object(r,'preflight') as pre:
            with self.assertRaisesRegex(RuntimeError,'GPU0'):r.run(r.ARMS,'all',True)
            pre.assert_not_called()
        for update in ({'lambda_quality_view_siam':.15},{'lambda_img_answer':.3},{'lambda_img_siam':.16,'lambda_img_prompt':.2275}):
            c=cfg();c['train'].update(update)
            with self.assertRaises(ValueError):effective_weights(c['train'])

    def test_real_fine_objectives_and_parameter_gradient_changes(self):
        # Reuse the actual forward/autograd/PCGrad check with this study's weights.
        with patch.object(original_tests,'WEIGHTS',FINE_WEIGHTS),patch.object(original_tests,'PROTOCOL',FINE_PROTOCOL):
            case=original_tests.RatioMathTests('test_real_four_relation_objectives_and_pre_pcgrad_gradients')
            case.setUp()
            try:case.test_real_four_relation_objectives_and_pre_pcgrad_gradients()
            finally:case.doCleanups()

    def test_reuse_pins_actual_file_digests_and_never_reseals(self):
        r=study.make_runner()
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);d=root/'reference';d.mkdir();table=d.with_suffix('.csv')
            (d/'completion_manifest.json').write_text('completed');table.write_text('verified CSV')
            fp=dict(sha256='source',run_id='original-pretrain',simsiam_relation_weights=dict(zip(NAMES,FINE_WEIGHTS['answer225'])))
            pin=dict(completion_sha256=r.base.digest(d/'completion_manifest.json'),csv_sha256=r.base.digest(table),source_run_id=fp['run_id'])
            r.reused_references['answer225']={'source_sha256':'source',**{s:pin for s in r.STAGES}}
            with patch.object(r.reference_ratio,'verify',return_value=fp) as verify,patch.object(r.reference_ratio,'paths',return_value=(d,table)):
                self.assertEqual(r.verify('answer225','agiqa3k'),fp);verify.assert_called_with('answer225','agiqa3k')
                self.assertEqual(r.source('answer225'),fp)
                table.write_text('changed')
                with self.assertRaisesRegex(ValueError,'differ'):r.verify_reused('answer225','agiqa3k')
            for arm in study.REUSED:
                with self.assertRaisesRegex(ValueError,'read-only'):r.pretrain_artifacts(arm)
        with patch.object(r,'verify_reused',side_effect=FileNotFoundError('previous weights missing')),patch.object(r,'original_cache') as cache:
            with self.assertRaises(FileNotFoundError):r.preflight([('answer2375','pretrain')],True)
            cache.assert_not_called()

    def test_validation_only_ranking_and_ties_keep_incumbent(self):
        r=study.make_runner();records=[]
        for arm in r.ARMS:
            for ds in r.DATASETS:records.append(dict(arm=arm,dataset=ds,val_quality_SROCC=.8,val_align_SROCC=.7,test_quality_SROCC=1.))
        rank=r.rank_validation(records);self.assertEqual(rank[0]['arm'],'control')
        for x in records:
            x['test_quality_SROCC']=-999
            if x['arm']=='control':x['val_align_SROCC']=.6
        self.assertEqual(r.rank_validation(records)[0]['arm'],'answer225')
        for x in records:
            if x['arm']=='answer2375':x['val_align_SROCC']=.71
        self.assertEqual(r.rank_validation(records)[0]['arm'],'answer2375')
        with self.assertRaises(ValueError):r.rank_validation(records[:-1])

    def test_fresh_selected_pretrain_and_logged_effective_weights(self):
        r=study.make_runner();arm='answer2125'
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);d=root/'outputs'/'fresh';d.mkdir(parents=True)
            c=cfg();c.update(run_id='fresh',output_dir=str(d),results_csv=str(d)+'.csv');c['dataset']={}
            model=make(c)
            with contextlib.redirect_stdout(io.StringIO()):opt=build_optimizer(c,model)
            record_initialization(model,opt,c);init=r.base.read_json(d/'main_pretraining_initialization.json')
            self.assertEqual(init['version'],FINE_PROTOCOL);self.assertEqual(init['simsiam_relation_weights'],dict(zip(NAMES,FINE_WEIGHTS[arm])))
            snapshot=copy.deepcopy(c);snapshot['dataset']['pretrain_development_manifest']={}
            for n,obj in [('launch_config.yaml',c),('config_snapshot.yaml',snapshot)]:(d/n).write_text(yaml.safe_dump(obj))
            r.base.write_new(d/'launch_manifest.json',dict(version=FINE_PROTOCOL,variant=arm,dataset='pretrain',split_seed=42,source=None,config_sha256=r.base.digest(d/'launch_config.yaml')))
            r.base.write_new(d/'official_split_manifest.json',{})
            torch.save(dict(model=_extract_representation_state(model.state_dict()),cfg=snapshot,epoch=5,run_id='fresh',checkpoint_scope='representation',selection_metric='val_component_anchor_SROCC',selection_value=.8),d/'best_component_anchor_pretrain.pth')
            rr=[]
            for e in range(1,61):
                m=dict(train_processed_steps=1976,train_optimizer_updates=1976,train_amp_skipped_steps=0,val_component_anchor_SROCC=.8 if e==5 else .6,train_relation_weight_total=.65)
                for name,raw,w in zip(NAMES,('img','img_answer','img_prompt','prompt_answer'),FINE_WEIGHTS[arm]):m.update({'train_'+raw:-.5,'train_relation_weight_'+name:w,'train_relation_weighted_'+name:-.5*w})
                for g in init['optimizer']:m['lr_'+g['name']]=1e-6+(g['lr']-1e-6)*(1+math.cos(math.pi*e/60))/2
                rr.append(dict(event='epoch',epoch=e,metrics_json=json.dumps(m)))
            rr.append(dict(event='final',epoch=60,metrics_json=json.dumps(dict(last_epoch=60,planned_training_epochs=60,fixed_training_budget=True,selection_metric='val_component_anchor_SROCC',best_component_anchor_epoch=5,best_component_anchor_selection_value=.8))))
            def write():
                with Path(c['results_csv']).open('w') as f:w=csv.DictWriter(f,fieldnames=rr[0]);w.writeheader();w.writerows(rr)
            write()
            with patch.object(r,'ROOT',root),patch.object(r,'config',return_value=c):
                fp=r.pretrain_artifacts(arm);self.assertEqual(fp['simsiam_relation_weights'],dict(zip(NAMES,FINE_WEIGHTS[arm])))
                m=json.loads(rr[0]['metrics_json']);m['train_relation_weighted_image_answer']=.1;rr[0]['metrics_json']=json.dumps(m);write()
                with self.assertRaisesRegex(ValueError,'contribution'):r.pretrain_artifacts(arm)

    def test_six_new_downstreams_and_ten_record_summary(self):
        r=study.make_runner();common=r.downstream_runner()
        with patch.object(downstream_fixture,'r',common):
            f=downstream_fixture.RunnerTests();f.setUp()
            try:
                r.ROOT=f.root;(f.root/'scripts').mkdir();shutil.copy(study.ROOT/'scripts/run_align_tuning.py',f.root/'scripts/run_align_tuning.py')
                shutil.copytree(study.ROOT/'configs/simsiam_ratio60_fine',f.root/'configs/simsiam_ratio60_fine')
                sources={}
                for arm in r.ARMS:
                    fp={'sha256':'pinned','simsiam_relation_weights':dict(zip(NAMES,FINE_WEIGHTS[arm]))};sources[arm]=fp;f.source=fp
                    for ds in r.DATASETS:
                        d,t=f.fake(arm,ds);evidence=json.loads((d/'data_split_manifest.json').read_text());evidence['train_batches']=1;(d/'data_split_manifest.json').write_text(json.dumps(evidence))
                        meta=json.loads((d/'run_metadata.json').read_text());meta['data_split']={k:v for k,v in evidence.items() if k!='indices'};(d/'run_metadata.json').write_text(json.dumps(meta))
                        with t.open() as stream:rr=list(csv.DictReader(stream))
                        for row in rr:
                            m=json.loads(row['metrics_json'])
                            if row['event']=='epoch':
                                e=int(row['epoch']);m.update(train_processed_steps=1,train_optimizer_updates=1,train_amp_skipped_steps=0)
                                for g in meta['optimizer_initialization']:m['lr_'+g['name']]=1e-6+(g['lr']-1e-6)*(1+math.cos(math.pi*e/60))/2
                            if row['event'] in ('best_val','best_test'):
                                prefix='val' if row['event']=='best_val' else 'test'
                                m.update({prefix+'_quality_SROCC':.8,prefix+'_quality_PLCC':.85,prefix+'_align_SROCC':.7,prefix+'_align_PLCC':.75})
                            row['metrics_json']=json.dumps(m)
                        last=next(x for x in rr if x['event']=='final');m=json.loads(last['metrics_json']);m['best_test']=json.loads(next(x for x in rr if x['event']=='best_test')['metrics_json']);last['metrics_json']=json.dumps(m)
                        with t.open('w') as stream:w=csv.DictWriter(stream,fieldnames=rr[0]);w.writeheader();w.writerows(rr)
                        f.seal(d,t)
                        if arm not in study.REUSED:r.downstream_artifacts(arm,ds,fp)
                with patch.object(r,'source',side_effect=lambda a:sources[a]),patch.object(r,'verify_reused',side_effect=lambda a,s:sources[a]):
                    summary=r.summarize();self.assertEqual(len(summary['records']),10);self.assertFalse(summary['test_used_for_selection']);self.assertEqual(summary['best_observed_ratio']['arm'],'control')
            finally:f.doCleanups()

    def test_partial_outputs_and_packing_reused_evidence_without_weights(self):
        r=study.make_runner();fp=dict(sha256=previous.CONTROL_SHA,completion_sha256=previous.CONTROL_COMPLETION,selected_epoch=9,budget={'epochs':60})
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'docs').mkdir()
            for name in ('simsiam_ratio60_fine.md','simsiam_ratio60_fine_references.json','current_tuning_reference.md','current_tuning_reference.json'):(root/'docs'/name).write_text('evidence')
            artifacts={}
            for arm,stage in r.stages(r.ARMS,'all'):
                d=root/'outputs'/f'{arm}_{stage}';d.mkdir(parents=True);t=d.with_suffix('.csv');t.write_text('csv');(d/'model.pth').write_bytes(b'not packed');artifacts[arm,stage]=(d,t)
            records=[dict(arm=a,dataset=ds,val_quality_SROCC=.8,val_align_SROCC=.7) for a in r.ARMS for ds in r.DATASETS]
            with patch.object(r,'ROOT',root),patch.object(r,'paths',side_effect=lambda a,s:artifacts[a,s]),patch.object(r,'verify',return_value={'sha256':'pinned'}),patch.object(r,'summarize',return_value=dict(records=records)):
                dest=root/'fine.tar.gz';r.pack(r.ARMS,dest)
                with self.assertRaises(FileExistsError):r.pack(r.ARMS,dest)
                with tarfile.open(dest) as t:
                    self.assertEqual(sum(n.endswith('.csv') for n in t.getnames()),16);self.assertFalse(any(n.endswith('.pth') for n in t.getnames()))
                    proof=json.load(t.extractfile('simsiam_ratio_protocol.json'));self.assertEqual(proof['candidate_pretrains'],3);self.assertEqual(proof['new_downstream_runs'],6);self.assertEqual(proof['total_stages'],15)
                    self.assertIn(study.REFERENCES,t.getnames())
            d=root/'partial';d.mkdir()
            with patch.object(r.reference_runner,'source',return_value=fp),patch.object(r,'verify_reused',return_value=fp),patch.object(r,'original_budget'),patch.object(r,'original_cache'),patch.object(r,'paths',return_value=(d,d.with_suffix('.csv'))):
                with self.assertRaises(FileExistsError):r.preflight([('answer2375','pretrain')])
                with self.assertRaises(FileNotFoundError):r.preflight([('answer2375','pretrain')],True)
            self.assertTrue(d.exists())


if __name__=='__main__':unittest.main()
