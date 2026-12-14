"""Fixed-mass relation ratios, real objective/gradient checks and read-only control reuse."""
import contextlib
import copy
import csv
import io
import json
import math
import tempfile
from pathlib import Path
import tarfile
import unittest
from unittest.mock import patch
import torch
import yaml
from scripts import run_simsiam_ratio60 as study
from utils.simsiam_ratio_search import PROTOCOL,KEYS,NAMES,WEIGHTS,BASE,MASS,effective_weights
from utils.main_region_pretraining import record_initialization
from train_cm_pretrain import _extract_representation_state,build_optimizer,train_one_epoch
import train_cm_pretrain as trainer
from test_score_fusion_swap60 import cfg as old_cfg,rich_batch
from test_main_region_pretraining import make
import test_align_tuning as downstream_fixture
import shutil


def cfg(arm='ii125',protocol=True):
    c=old_cfg(None);c['train']['main_pretraining_protocol']=PROTOCOL if protocol else 'historical-default'
    c['train'].update(dict(zip(KEYS,WEIGHTS[arm])));return c


class RatioMathTests(unittest.TestCase):
    def setUp(self):
        rng=torch.random.get_rng_state();self.addCleanup(torch.random.set_rng_state,rng);torch.manual_seed(42)

    def test_positive_fixed_mass_and_old_effective_defaults(self):
        self.assertEqual(len(WEIGHTS),7)
        for values in WEIGHTS.values():
            self.assertAlmostEqual(sum(values),MASS,places=12);self.assertTrue(all(v>0 for v in values))
        self.assertEqual(effective_weights({}),(1.,1.,1.,.5))
        self.assertEqual(effective_weights({'lambda_img_siam':.2,'lambda_quality_view_siam':.3})[0],.3)
        for update in [{'lambda_img_siam':.2},{'lambda_quality_view_siam':.15},{'lambda_img_answer':float('nan')},{'lambda_prompt_answer':0}]:
            t=dict(cfg()['train']);t.update(update)
            with self.assertRaises(ValueError):effective_weights(t)

    def test_real_four_relation_objectives_and_pre_pcgrad_gradients(self):
        b=rich_batch();base_config=cfg('control',False);torch.manual_seed(42);base=make(base_config)
        target_names=('iqa.backbone.fusion.semantic_proj.weight','image_predictor.3.weight','text_predictor.3.weight')
        def execute(c):
            model=copy.deepcopy(base);captured={};original_pair=trainer.simsiam_pair_loss;original_img=trainer._quality_view_simsiam_loss;original_forward=model.forward_views;original_backward=trainer._pcgrad_backward
            def forward(*args,**kwargs):
                out=original_forward(*args,**kwargs);captured['out']=out;return out
            def img(*args,**kwargs):
                loss=original_img(*args,**kwargs);captured['image_image']=loss;return loss
            def pair(*args,**kwargs):
                loss=original_pair(*args,**kwargs);o=captured['out']
                if args[0] is o['clean_p'] and args[1] is o['answer_z']:captured['image_answer']=loss
                if args[0] is o['clean_p'] and args[1] is o['prompt_z']:captured['image_prompt']=loss
                if args[0] is o['prompt_p'] and args[1] is o['answer_z']:captured['prompt_answer']=loss
                return loss
            def backward(q,a,m,opt,scaler):
                params=[dict(m.named_parameters())[k] for k in target_names]
                def grad(loss):
                    gs=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
                    return torch.cat([(torch.zeros_like(p) if g is None else g).flatten() for p,g in zip(params,gs)])
                captured['task_values']=torch.stack([q.detach(),a.detach()]);captured['total_grad']=grad(q+a)
                captured['raw_values']=torch.stack([captured[n].detach() for n in NAMES])
                captured['raw_grads']=[grad(captured[n]) for n in NAMES]
                original_backward(q,a,m,opt,scaler)
            torch.manual_seed(121)
            with patch.object(model,'forward_views',side_effect=forward),patch.object(trainer,'_quality_view_simsiam_loss',side_effect=img),patch.object(trainer,'simsiam_pair_loss',side_effect=pair),patch.object(trainer,'_pcgrad_backward',side_effect=backward),contextlib.redirect_stdout(io.StringIO()):
                opt=build_optimizer(c,model);result=train_one_epoch(model,[b],opt,torch.amp.GradScaler('cpu',enabled=False),torch.device('cpu'),c,1)
            return captured,result
        reference,old_metrics=execute(base_config)
        self.assertNotIn('relation_weight_total',old_metrics)
        for gradient in reference['raw_grads']:
            self.assertTrue(torch.isfinite(gradient).all());self.assertGreater(gradient.norm().item(),0)
        for arm in list(WEIGHTS)[1:]:
            c=cfg(arm);got,metrics=execute(c)
            torch.testing.assert_close(got['raw_values'],reference['raw_values'],rtol=0,atol=0)
            delta=torch.tensor(WEIGHTS[arm])-torch.tensor(BASE)
            expected_tasks=torch.stack([delta[0]*reference['raw_values'][0],(delta[1:]*reference['raw_values'][1:]).sum()])
            torch.testing.assert_close(got['task_values']-reference['task_values'],expected_tasks,atol=1e-6,rtol=1e-5)
            expected_gradient=sum(float(d)*g for d,g in zip(delta,reference['raw_grads']))
            torch.testing.assert_close(got['total_grad']-reference['total_grad'],expected_gradient,atol=2e-5,rtol=1e-3)
            self.assertEqual(metrics['optimizer_updates'],1)
            for name,w in zip(NAMES,WEIGHTS[arm]):self.assertEqual(metrics['relation_weight_'+name],w)
            self.assertAlmostEqual(metrics['relation_weight_total'],MASS)

    def test_validation_ranking_never_uses_test_fields_and_ties_keep_control(self):
        records=[]
        for arm in WEIGHTS:
            for ds in ('agiqa3k','aigciqa2023'):
                records.append(dict(arm=arm,dataset=ds,val_quality_SROCC=.8,val_align_SROCC=.7,test_quality_SROCC=1.,test_align_SROCC=-1.))
        before=study.rank_validation(records);self.assertEqual(before[0]['arm'],'control')
        for i,x in enumerate(records):x['test_quality_SROCC']=i;x['test_align_SROCC']=-i
        self.assertEqual(study.rank_validation(records),before)
        for x in records:
            if x['arm']=='pa025':x['val_align_SROCC']=.71
        self.assertEqual(study.rank_validation(records)[0]['arm'],'pa025')
        with self.assertRaises(ValueError):study.rank_validation(records[:-1])


class ProtocolTests(unittest.TestCase):
    def test_twentyone_configs_and_exact_reused_pretrain(self):
        r=study.make_runner();self.assertEqual(r.GPU,0);self.assertEqual(len(r.stages(r.ARMS,'all')),21)
        for arm in r.ARMS:
            for stage in r.STAGES:
                c=r.config(arm,stage)
                if arm=='control' and stage=='pretrain':
                    self.assertEqual(c,r.reference_runner.config('control','pretrain'));continue
                self.assertEqual(c['train']['epochs'],60);self.assertNotIn('align_region_word',c['model'])
                if stage=='pretrain':self.assertEqual(effective_weights(c['train']),WEIGHTS[arm]);self.assertNotIn('pretrained_checkpoint',c['train'])
                else:
                    expected=yaml.safe_load((r.ROOT/f'configs/current_tuning_reference/{stage}.yaml').read_text())
                    for k in ('run_id','output_dir','results_csv'):expected[k]=c[k]
                    expected['train'].update(pretrained_checkpoint=c['train']['pretrained_checkpoint'],record_split_manifest=True,record_optimizer_initialization=True)
                    self.assertEqual(c,expected)
        fp=dict(sha256=study.CONTROL_SHA,completion_sha256=study.CONTROL_COMPLETION,selected_epoch=9,budget={'epochs':60})
        with patch.object(r.reference_runner,'source',return_value=fp):
            self.assertTrue(r.source('control')['control_pretraining_reused'])
        with patch.object(r.reference_runner,'source',return_value=dict(fp,sha256='wrong')):
            with self.assertRaises(ValueError):r.reference_source()
        with patch.object(r.reference_runner,'source',side_effect=FileNotFoundError('missing')),patch.object(r,'original_cache') as cache:
            with self.assertRaises(FileNotFoundError):r.preflight([('ii125','pretrain')])
            cache.assert_not_called()
        with patch('torch.cuda.is_available',return_value=False),patch.object(r,'preflight') as pre:
            with self.assertRaisesRegex(RuntimeError,'GPU0'):r.run(r.ARMS,'all')
            pre.assert_not_called()

    def test_real_selected_candidate_source_and_weight_contribution_audit(self):
        r=study.make_runner()
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);d=root/'outputs'/'synthetic';d.mkdir(parents=True)
            c=cfg();c.update(run_id='synthetic',output_dir=str(d),results_csv=str(d)+'.csv');c['dataset']={}
            model=make(c)
            with contextlib.redirect_stdout(io.StringIO()):opt=build_optimizer(c,model)
            record_initialization(model,opt,c);init=r.base.read_json(d/'main_pretraining_initialization.json')
            snapshot=copy.deepcopy(c);snapshot['dataset']['pretrain_development_manifest']={}
            for n,obj in [('launch_config.yaml',c),('config_snapshot.yaml',snapshot)]: (d/n).write_text(yaml.safe_dump(obj))
            r.base.write_new(d/'launch_manifest.json',dict(version=PROTOCOL,variant='ii125',dataset='pretrain',split_seed=42,source=None,config_sha256=r.base.digest(d/'launch_config.yaml')))
            r.base.write_new(d/'official_split_manifest.json',{})
            torch.save(dict(model=_extract_representation_state(model.state_dict()),cfg=snapshot,epoch=5,run_id='synthetic',checkpoint_scope='representation',selection_metric='val_component_anchor_SROCC',selection_value=.8),d/'best_component_anchor_pretrain.pth')
            rows=[]
            for e in range(1,61):
                m=dict(train_processed_steps=1976,train_optimizer_updates=1975,train_amp_skipped_steps=1,val_component_anchor_SROCC=.8 if e==5 else .6,train_relation_weight_total=MASS)
                for name,raw,w in zip(NAMES,('img','img_answer','img_prompt','prompt_answer'),WEIGHTS['ii125']):
                    m['train_'+raw]=-.5;m['train_relation_weight_'+name]=w;m['train_relation_weighted_'+name]=-.5*w
                for g in init['optimizer']:m['lr_'+g['name']]=1e-6+(g['lr']-1e-6)*(1+math.cos(math.pi*e/60))/2
                rows.append(dict(event='epoch',epoch=e,metrics_json=json.dumps(m)))
            rows.append(dict(event='final',epoch=60,metrics_json=json.dumps(dict(last_epoch=60,planned_training_epochs=60,fixed_training_budget=True,selection_metric='val_component_anchor_SROCC',best_component_anchor_epoch=5,best_component_anchor_selection_value=.8))))
            t=Path(c['results_csv'])
            def write():
                with t.open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
            write()
            with patch.object(r,'ROOT',root),patch.object(r,'config',return_value=c):
                fp=r.pretrain_artifacts('ii125');self.assertFalse(fp['control_pretraining_reused'])
                self.assertEqual(fp['simsiam_relation_weights'],dict(zip(NAMES,WEIGHTS['ii125'])))
                m=json.loads(rows[0]['metrics_json']);m['train_relation_weighted_image_prompt']=.1;rows[0]['metrics_json']=json.dumps(m);write()
                with self.assertRaisesRegex(ValueError,'contribution'):r.pretrain_artifacts('ii125')

    def test_fourteen_downstream_records_and_validation_only_summary(self):
        r=study.make_runner();common=r.downstream_runner()
        with patch.object(downstream_fixture,'r',common):
            f=downstream_fixture.RunnerTests();f.setUp()
            try:
                r.ROOT=f.root;(f.root/'scripts').mkdir();shutil.copy(study.ROOT/'scripts/run_align_tuning.py',f.root/'scripts/run_align_tuning.py')
                shutil.copytree(study.ROOT/'configs/simsiam_ratio60',f.root/'configs/simsiam_ratio60')
                sources={}
                for arm in WEIGHTS:
                    fp={'sha256':'pinned','simsiam_relation_weights':dict(zip(NAMES,WEIGHTS[arm]))};sources[arm]=fp;f.source=fp
                    for ds in r.DATASETS:
                        d,t=f.fake(arm,ds);evidence=json.loads((d/'data_split_manifest.json').read_text());evidence['train_batches']=1;(d/'data_split_manifest.json').write_text(json.dumps(evidence))
                        meta=json.loads((d/'run_metadata.json').read_text());meta['data_split']={k:v for k,v in evidence.items() if k!='indices'};(d/'run_metadata.json').write_text(json.dumps(meta))
                        with t.open() as stream:rows=list(csv.DictReader(stream))
                        for row in rows:
                            m=json.loads(row['metrics_json'])
                            if row['event']=='epoch':
                                e=int(row['epoch']);m.update(train_processed_steps=1,train_optimizer_updates=1,train_amp_skipped_steps=0)
                                for g in meta['optimizer_initialization']:m['lr_'+g['name']]=1e-6+(g['lr']-1e-6)*(1+math.cos(math.pi*e/60))/2
                            if row['event'] in ('best_val','best_test'):
                                prefix='val' if row['event']=='best_val' else 'test'
                                m.update({prefix+'_quality_SROCC':.8,prefix+'_quality_PLCC':.85,prefix+'_align_SROCC':.7,prefix+'_align_PLCC':.75})
                            row['metrics_json']=json.dumps(m)
                        last=next(x for x in rows if x['event']=='final');m=json.loads(last['metrics_json']);m['best_test']=json.loads(next(x for x in rows if x['event']=='best_test')['metrics_json']);last['metrics_json']=json.dumps(m)
                        with t.open('w') as stream:w=csv.DictWriter(stream,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
                        f.seal(d,t);r.downstream_artifacts(arm,ds,fp)
                with patch.object(r,'source',side_effect=lambda a:sources[a]):
                    summary=r.summarize();self.assertEqual(summary['best_observed_ratio']['arm'],'control');self.assertFalse(summary['test_used_for_selection']);self.assertEqual(len(summary['records']),14)
            finally:f.doCleanups()

    def test_partial_preservation_and_weight_free_pack_including_report(self):
        r=study.make_runner()
        fp=dict(sha256=study.CONTROL_SHA,completion_sha256=study.CONTROL_COMPLETION,selected_epoch=9,budget={'epochs':60})
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'docs').mkdir()
            for name in ('simsiam_ratio60.md','current_tuning_reference.json','current_tuning_reference.md'):(root/'docs'/name).write_text('protocol')
            artifacts={}
            for arm,stage in r.stages(r.ARMS,'all'):
                d=root/'outputs'/f'{arm}_{stage}';d.mkdir(parents=True);t=d.with_suffix('.csv');t.write_text('csv');(d/'model.pth').write_bytes(b'excluded');artifacts[arm,stage]=(d,t)
            records=[dict(arm=a,dataset=ds,val_quality_SROCC=.8,val_align_SROCC=.7) for a in WEIGHTS for ds in r.DATASETS]
            summ=dict(records=records,validation_ranking=study.rank_validation(records),best_observed_ratio=study.rank_validation(records)[0])
            with patch.object(r,'ROOT',root),patch.object(r,'paths',side_effect=lambda a,s:artifacts[a,s]),patch.object(r,'verify',return_value={'sha256':'pinned'}),patch.object(r,'summarize',return_value=summ):
                p=root/'pack.tar.gz';r.pack(r.ARMS,p)
                with self.assertRaises(FileExistsError):r.pack(r.ARMS,p)
                with tarfile.open(p) as t:
                    self.assertEqual(sum(n.endswith('.csv') for n in t.getnames()),22)
                    self.assertIn('validation_ratio_ranking.json',t.getnames());self.assertFalse(any(n.endswith('.pth') for n in t.getnames()))
            d=root/'partial';d.mkdir()
            with patch.object(r.reference_runner,'source',return_value=fp),patch.object(r,'original_budget'),patch.object(r,'original_cache'),patch.object(r,'paths',return_value=(d,d.with_suffix('.csv'))):
                with self.assertRaises(FileExistsError):r.preflight([('ii125','pretrain')])
                with self.assertRaises(FileNotFoundError):r.preflight([('ii125','pretrain')],True)
            self.assertTrue(d.exists())


if __name__=='__main__':unittest.main()
