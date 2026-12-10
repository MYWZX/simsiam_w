"""Fresh matched GLA pretraining, strict signature transfer and 60-epoch protocol."""
import contextlib
import copy
import csv
import io
import json
import math
from pathlib import Path
import shutil
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import torch
import yaml
import test_align_tuning as downstream_fixture
from scripts import run_gla_gate_pretrain60 as study
from scripts.run_main_region_60 import make_runner as control_runner
from utils.alignment_gate_inputs import PRETRAIN_PROTOCOL, SIGNATURE, MODES, initialization_record
from utils.main_region_pretraining import record_initialization
from train_cm_pretrain import build_optimizer, train_one_epoch, _extract_representation_state
from models.two_stage_models import load_pretrained_backbone
from test_main_region_pretraining import cfg as tiny, make
from test_dual_quality_representation import batch, views


def cfg(arm='local', pretrain=True):
    c=tiny(False)
    real=study.make_runner().config(arm,'pretrain' if pretrain else 'agiqa3k')
    c['train']=copy.deepcopy(real['train']);c['train']['amp']=False
    c['model']['align_gate']=copy.deepcopy(real['model']['align_gate'])
    c['model']['align_adapter']=dict(enabled=True,adapt_text=True,hidden_dim=16,dropout=0.,residual_scale=.1)
    return c


class ModelTests(unittest.TestCase):
    def setUp(self):
        state=torch.random.get_rng_state();self.addCleanup(torch.random.set_rng_state,state);torch.manual_seed(42)

    def test_clean_view_scores_train_gate_and_four_relations_quality_preserved(self):
        base=cfg();base['model']['align_gate'].pop('pretrain_protocol');base['model']['align_gate'].pop('input_mode')
        torch.manual_seed(42);old=make(base).eval();rng=torch.random.get_rng_state();b=batch();original=views(old,b)
        for arm in study.VARIANTS:
            c=cfg(arm);torch.manual_seed(42);m=make(c).eval()
            torch.testing.assert_close(torch.random.get_rng_state(),rng,rtol=0,atol=0)
            out=views(m,b)
            for k in ('quality_clean_z','quality_pred_clean','quality_global_clean_z','quality_local_clean_z','img1_z','img1_p','img2_z','img2_p','prompt_z','prompt_p','answer_z','answer_p'):
                torch.testing.assert_close(out[k],original[k],rtol=0,atol=0)
            gradient=torch.autograd.grad(torch.nn.functional.mse_loss(out['align_pred_clean'],b['align_score']),m.iqa.align_gate[0].weight)[0]
            self.assertGreater(gradient.abs().sum(),0);self.assertTrue(torch.isfinite(gradient).all())
            self.assertEqual(initialization_record(m.iqa)['stage'],'pretrain')
            for key in ('misalignment_map1','misalignment_map2','misalignment_map_clean'):b[key]=torch.zeros(3,1,16,16)
            b['misalignment_map_valid']=torch.ones(3)
            b['prompt_word_labels']=['[1]']*3
            before=m.iqa.align_gate[0].weight.detach().clone()
            with contextlib.redirect_stdout(io.StringIO()):
                opt=build_optimizer(c,m)
                result=train_one_epoch(m,[b],opt,torch.amp.GradScaler('cpu',enabled=False),torch.device('cpu'),c,1)
            self.assertEqual(result['gla_gate_forward_calls'],1)
            self.assertEqual(result['gla_gate_input_dim'],m.iqa.align_gate[0].in_features)
            self.assertEqual(result['gla_gate_mode_code'],MODES[study.VARIANTS[arm]])
            self.assertFalse(torch.equal(before,m.iqa.align_gate[0].weight))
            owners={id(p):g for g in opt.param_groups for p in g['params']}
            self.assertEqual(owners[id(m.iqa.align_gate[0].weight)]['name'],'align_gate')
            self.assertEqual(owners[id(m.iqa.align_gate[0].weight)]['lr'],1e-5)

    def test_complete_same_mode_transfer_resets_gate_heads_and_matching_projections(self):
        sources={}
        for arm in study.VARIANTS:
            c=cfg(arm);pre=make(c).eval();state=_extract_representation_state(pre.state_dict())
            self.assertIn('iqa.'+SIGNATURE,state)
            self.assertFalse(any(k.startswith(('iqa.align_gate.','iqa.align_patch_img_proj.','iqa.align_patch_txt_proj.')) for k in state))
            sources[arm]=dict(model=state,cfg=c,checkpoint_scope='representation',selection_metric='val_component_anchor_SROCC')
        for arm in study.VARIANTS:
            target=make(cfg(arm,False),False).eval()
            reset={k:v.clone() for k,v in target.state_dict().items() if k.startswith(('align_gate.','align_global_head.','align_patch_head.','align_patch_img_proj.','align_patch_txt_proj.'))}
            with patch('torch.load',return_value=sources[arm]),contextlib.redirect_stdout(io.StringIO()):load_pretrained_backbone(target,'source.pth',load_scope='representation')
            for k,v in sources[arm]['model'].items():torch.testing.assert_close(target.state_dict()[k.removeprefix('iqa.')],v,rtol=0,atol=0)
            for k,v in reset.items():torch.testing.assert_close(target.state_dict()[k],v,rtol=0,atol=0)
            other='scores' if arm=='local' else 'local'
            with patch('torch.load',return_value=sources[other]),self.assertRaises(ValueError):load_pretrained_backbone(target,'wrong.pth',load_scope='representation')
            old=copy.deepcopy(sources[arm]);del old['model']['iqa.'+SIGNATURE]
            with patch('torch.load',return_value=old),self.assertRaises((ValueError,RuntimeError)):load_pretrained_backbone(target,'old.pth',load_scope='representation')
            old_target=cfg(arm,False);old_target['model']['align_gate'].pop('pretrain_protocol');old_target=make(old_target,False)
            with patch('torch.load',return_value=sources[arm]),self.assertRaises(ValueError):load_pretrained_backbone(old_target,'versioned.pth',load_scope='representation')

    def test_invalid_old_resume_and_budget_configs_rejected(self):
        for key,value in [('epochs',50),('fixed_training_epochs',19),('pretrained_checkpoint','old.pth'),('resume','last.pth'),('human_supervision_view','augmented')]:
            c=cfg();c['train'][key]=value
            with self.assertRaises(ValueError):make(c)
        c=cfg();c['model']['align_gate']['pretrain_protocol']='unknown'
        with self.assertRaises(ValueError):make(c)


class ProtocolTests(unittest.TestCase):
    def test_all_four_downstream_artifact_verifiers_with_matched_modes(self):
        r=study.make_runner();common=r.downstream_runner()
        with patch.object(downstream_fixture,'r',common):
            f=downstream_fixture.RunnerTests();f.setUp()
            try:
                r.ROOT=f.root
                (f.root/'scripts').mkdir()
                shutil.copy(study.ROOT/'scripts/run_align_tuning.py',f.root/'scripts/run_align_tuning.py')
                shutil.copytree(study.ROOT/'configs/gla_gate_pretrain60',f.root/'configs/gla_gate_pretrain60')
                for arm in r.ARMS:
                    for ds in r.DATASETS:
                        fp={'sha256':'pinned','gla_gate_mode':study.VARIANTS[arm]};f.source=fp
                        d,t=f.fake(arm,ds)
                        record=dict(mode=study.VARIANTS[arm],signature=MODES[study.VARIANTS[arm]],
                            input_dim=study.DIMS[arm],stage='downstream',pretrain_protocol=PRETRAIN_PROTOCOL,
                            gate_weights_transferred=False,initialization='seeded_new_downstream_gate_not_transferred')
                        evidence=json.loads((d/'data_split_manifest.json').read_text());evidence['train_batches']=1
                        (d/'data_split_manifest.json').write_text(json.dumps(evidence))
                        meta=json.loads((d/'run_metadata.json').read_text());meta['align_gate_initialization']=record
                        meta['data_split']={k:v for k,v in evidence.items() if k!='indices'}
                        (d/'run_metadata.json').write_text(json.dumps(meta))
                        with t.open() as stream:rr=list(csv.DictReader(stream))
                        rr.insert(1,dict(event='align_gate_initialization',epoch='0',metrics_json=json.dumps(record)))
                        for row in rr:
                            if row['event']!='epoch':continue
                            e=int(row['epoch']);m=json.loads(row['metrics_json'])
                            m.update(train_processed_steps=1,train_optimizer_updates=1,train_amp_skipped_steps=0,
                                train_train_align_gate_input_dim=study.DIMS[arm],train_train_align_gate_mode_code=MODES[study.VARIANTS[arm]])
                            for g in meta['optimizer_initialization']:
                                m['lr_'+g['name']]=1e-6+(g['lr']-1e-6)*(1+math.cos(math.pi*e/60))/2
                            row['metrics_json']=json.dumps(m)
                        with t.open('w') as stream:w=csv.DictWriter(stream,fieldnames=rr[0]);w.writeheader();w.writerows(rr)
                        f.seal(d,t);r.downstream_artifacts(arm,ds,fp)
            finally:f.doCleanups()

    def test_six_pinned_configs_no_regionword_and_original_downstream(self):
        r=study.make_runner();self.assertEqual(len(r.stages(r.ARMS,'all')),6);self.assertEqual(r.GPU,1)
        for arm in r.ARMS:
            for stage in r.STAGES:
                c=r.config(arm,stage);self.assertEqual(c['model']['align_gate']['pretrain_protocol'],PRETRAIN_PROTOCOL)
                self.assertEqual(c['model']['align_gate']['input_mode'],study.VARIANTS[arm])
                self.assertNotIn('align_region_word',c['model'])
                if stage=='pretrain':
                    original=control_runner().config('control',stage)
                    for k in ('run_id','output_dir','results_csv'):original[k]=c[k]
                    original['train']['main_pretraining_protocol']=PRETRAIN_PROTOCOL
                    original['model']['align_gate']=c['model']['align_gate']
                    self.assertEqual(c,original);self.assertNotIn('pretrained_checkpoint',c['train'])
                else:
                    original=yaml.safe_load((r.ROOT/f'configs/current_tuning_reference/{stage}.yaml').read_text())
                    for k in ('run_id','output_dir','results_csv'):original[k]=c[k]
                    original['train'].update(pretrained_checkpoint=c['train']['pretrained_checkpoint'],record_split_manifest=True,record_optimizer_initialization=True)
                    original['model']['align_gate']=c['model']['align_gate'];self.assertEqual(c,original)

    def test_actual_selected_pretrain_checkpoint_and_gate_call_budget_verified(self):
        r=study.make_runner()
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out=root/'outputs'/'synthetic';out.mkdir(parents=True)
            c=cfg();c.update(run_id='synthetic',output_dir=str(out),results_csv=str(out)+'.csv');c['dataset']={}
            model=make(c)
            with contextlib.redirect_stdout(io.StringIO()):opt=build_optimizer(c,model)
            record_initialization(model,opt,c)
            official={'counts':{'train':10,'val':3,'test':3}}
            snapshot=copy.deepcopy(c);snapshot['dataset']['pretrain_development_manifest']=official
            for name,obj in [('launch_config.yaml',c),('config_snapshot.yaml',snapshot)]: (out/name).write_text(yaml.safe_dump(obj))
            r.base.write_new(out/'launch_manifest.json',dict(version=r.VERSION,variant='local',dataset='pretrain',split_seed=42,source=None,config_sha256=r.base.digest(out/'launch_config.yaml')))
            r.base.write_new(out/'official_split_manifest.json',official)
            payload=dict(model=_extract_representation_state(model.state_dict()),cfg=snapshot,epoch=5,run_id='synthetic',checkpoint_scope='representation',selection_metric='val_component_anchor_SROCC',selection_value=.8)
            torch.save(payload,out/'best_component_anchor_pretrain.pth')
            init=r.base.read_json(out/'main_pretraining_initialization.json');rr=[]
            for e in range(1,61):
                m=dict(train_processed_steps=1976,train_optimizer_updates=1975,train_amp_skipped_steps=1,val_component_anchor_SROCC=.8 if e==5 else .6,
                       train_gla_gate_forward_calls=1976,train_gla_gate_input_dim=model.iqa.align_gate[0].in_features,train_gla_gate_mode_code=1)
                for g in init['optimizer']:m['lr_'+g['name']]=1e-6+(g['lr']-1e-6)*(1+math.cos(math.pi*e/60))/2
                rr.append(dict(event='epoch',epoch=e,metrics_json=json.dumps(m)))
            rr.append(dict(event='final',epoch=60,metrics_json=json.dumps(dict(last_epoch=60,planned_training_epochs=60,fixed_training_budget=True,selection_metric='val_component_anchor_SROCC',best_component_anchor_epoch=5,best_component_anchor_selection_value=.8))))
            table=Path(c['results_csv'])
            with table.open('w') as f:w=csv.DictWriter(f,fieldnames=rr[0]);w.writeheader();w.writerows(rr)
            with patch.object(r,'ROOT',root),patch.object(r,'config',return_value=c),patch.object(study,'DIMS',{'local':model.iqa.align_gate[0].in_features,'scores':2}):
                fp=r.pretrain_artifacts('local');self.assertEqual(fp['gla_gate_mode'],study.VARIANTS['local'])
                r.base.write_new(out/'selected_source.json',fp);r.seal(out,table)
                self.assertEqual(r.source('local')['sha256'],fp['sha256'])
                # Wrong runtime call counts must fail even with readable checkpoint/config.
                m=json.loads(rr[0]['metrics_json']);m['train_gla_gate_forward_calls']=0;rr[0]['metrics_json']=json.dumps(m)
                with table.open('w') as f:w=csv.DictWriter(f,fieldnames=rr[0]);w.writeheader();w.writerows(rr)
                with self.assertRaisesRegex(ValueError,'Clean View'):r.pretrain_artifacts('local')

    def test_gpu1_cpu_refusal_partial_preservation_and_exclusive_six_stage_pack(self):
        r=study.make_runner()
        with patch('torch.cuda.is_available',return_value=False),patch.object(r,'preflight') as pre:
            with self.assertRaisesRegex(RuntimeError,'GPU1'):r.run(r.ARMS,'all')
            pre.assert_not_called()
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'docs').mkdir();(root/'docs/gla_gate_pretrain60.md').write_text('protocol')
            artifacts={}
            for arm,stage in r.stages(r.ARMS,'all'):
                d=root/'outputs'/f'{arm}_{stage}';d.mkdir(parents=True);t=d.with_suffix('.csv');t.write_text('csv')
                (d/'completion_manifest.json').write_text('{}');(d/'weights.pth').write_bytes(b'excluded');artifacts[arm,stage]=(d,t)
            with patch.object(r,'ROOT',root),patch.object(r,'paths',side_effect=lambda a,s:artifacts[a,s]),patch.object(r,'verify',return_value={'sha256':'same'}):
                dest=root/'results.tar.gz';r.pack(r.ARMS,dest)
                with self.assertRaises(FileExistsError):r.pack(r.ARMS,dest)
                with tarfile.open(dest) as t:
                    self.assertEqual(sum(n.endswith('.csv') for n in t.getnames()),6)
                    self.assertFalse(any(n.endswith('.pth') for n in t.getnames()))
            d=root/'partial';d.mkdir()
            with patch.object(r,'original_budget'),patch.object(r,'original_cache'),patch.object(r,'paths',return_value=(d,d.with_suffix('.csv'))):
                with self.assertRaises(FileExistsError):r.preflight([('local','pretrain')])
                with self.assertRaises(FileNotFoundError):r.preflight([('local','pretrain')],True)
            self.assertTrue(d.exists())


if __name__=='__main__':unittest.main()
