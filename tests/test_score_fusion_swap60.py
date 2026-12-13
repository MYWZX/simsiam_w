"""Two independent score-fusion swaps: formulas, gradients, migration, GPU queues."""
import contextlib
import copy
import csv
import io
import json
import math
import shutil
import subprocess
import os
from pathlib import Path
import tempfile
import tarfile
import unittest
from unittest.mock import patch
import torch
import yaml
import test_align_tuning as downstream_fixture
from torch import nn
from scripts import run_score_fusion_swap60 as study
from utils.score_fusion_swap import VERSION,PROTOCOL,OPTION,SIGNATURE,IDS,record
from models.two_stage_models import load_pretrained_backbone
from train_cm_pretrain import _extract_representation_state,build_optimizer,train_one_epoch
from train_cm_iqa import build_optimizer as down_optimizer,train_one_epoch as down_epoch
from utils.main_region_pretraining import record_initialization
from test_gla_gate_pretrain60 import cfg as old_cfg
from test_main_region_pretraining import make
from test_dual_quality_representation import batch,views


def cfg(arm=None,pre=True):
    c=old_cfg('local',pre);c['model']['align_gate'].pop('input_mode');c['model']['align_gate'].pop('pretrain_protocol')
    c['model']['quality_adapter']['mode']='residual_feature'
    if arm:
        c['model'][OPTION]=dict(version=VERSION,variant=arm)
        if pre:c['train']['main_pretraining_protocol']=PROTOCOL
    return c


def rich_batch():
    b=batch()
    for key in ('misalignment_map1','misalignment_map2','misalignment_map_clean'):b[key]=torch.zeros(3,1,16,16)
    b['misalignment_map_valid']=torch.ones(3);b['prompt_word_labels']=['[1]']*3
    return b


class ModelTests(unittest.TestCase):
    def setUp(self):
        rng=torch.random.get_rng_state();self.addCleanup(torch.random.set_rng_state,rng);torch.manual_seed(42)

    def test_independent_changes_preserve_other_initialization_and_relations(self):
        torch.manual_seed(42);base=make(cfg()).eval();rng=torch.random.get_rng_state();b=batch();old=views(base,b)
        for arm in IDS:
            torch.manual_seed(42);m=make(cfg(arm)).eval();self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
            new=m.state_dict()
            for k,v in base.state_dict().items():
                if arm=='align_scalar' and k.startswith('iqa.align_gate.'):self.assertNotIn(k,new)
                else:torch.testing.assert_close(new[k],v,rtol=0,atol=0)
            out=views(m,b)
            for k in ('quality_clean_z','quality_global_clean_z','quality_local_clean_z','img1_p','img2_p','prompt_p','answer_p'):
                torch.testing.assert_close(out[k],old[k],rtol=0,atol=0)
            unchanged='align_pred' if arm=='quality_dynamic' else 'quality_pred'
            torch.testing.assert_close(out[unchanged],old[unchanged],rtol=0,atol=0)
            if arm=='quality_dynamic':
                self.assertFalse(m.iqa.quality_mix_logit.requires_grad)
                for p,q in zip(m.iqa.quality_dynamic_gate.parameters(),m.iqa.align_gate.parameters()):
                    self.assertNotEqual(p.data_ptr(),q.data_ptr());torch.testing.assert_close(p,q,rtol=0,atol=0)
            else:self.assertIsInstance(m.iqa.align_gate,nn.Identity)

    def test_exact_quality_dynamic_formula_features_and_no_text_dependency(self):
        m=make(cfg('quality_dynamic',False),False).eval();image=torch.randn(3,3,16,16)
        inputs=[];h=m.global_quality_head.register_forward_pre_hook(lambda mod,args:inputs.append(args[0]))
        out=m.forward_single(image,['cat']*3);h.remove();d=m.backbone.fused_dim;x=out['quality_score_gate_input']
        torch.testing.assert_close(x[:,:d],inputs[0],rtol=0,atol=0)
        torch.testing.assert_close(x[:,d:2*d],out['quality_local_feature'],rtol=0,atol=0)
        torch.testing.assert_close(x[:,-2],out['s_quality_global']);torch.testing.assert_close(x[:,-1],out['s_quality_patch'])
        weight=torch.sigmoid(m.quality_dynamic_gate(x).squeeze(-1))
        torch.testing.assert_close(out['s_quality'],weight*out['s_quality_global']+(1-weight)*out['s_quality_patch'])
        torch.testing.assert_close(out['quality_mix'],1-weight)
        other=m.forward_single(image,['different prompt']*3)
        torch.testing.assert_close(other['s_quality'],out['s_quality'],rtol=0,atol=0)
        loss=torch.nn.functional.mse_loss(out['s_quality'],torch.tensor([.1,.5,.9]))
        g=torch.autograd.grad(loss,m.quality_dynamic_gate[0].weight)[0];self.assertGreater(g.abs().sum(),0)

    def test_alignment_scalar_trainable_shared_beta_and_original_quality_unchanged(self):
        m=make(cfg('align_scalar',False),False).eval();image=torch.randn(3,3,16,16)
        for logit in (0.,1.3,-1.3):
            with torch.no_grad():m.align_score_mix_logit.fill_(logit)
            out=m.forward_single(image,['cat']*3);beta=torch.sigmoid(m.align_score_mix_logit)
            torch.testing.assert_close(out['s_align'],beta*out['s_align_patch']+(1-beta)*out['s_align_global'])
            torch.testing.assert_close(out['align_gate'],(1-beta).expand(3))
            self.assertEqual(out['align_gate'].std().item(),0.)
        loss=torch.nn.functional.mse_loss(out['s_align'],torch.tensor([.1,.5,.9]))
        g=torch.autograd.grad(loss,m.align_score_mix_logit)[0];self.assertGreater(g.abs(),0)
        self.assertNotEqual(m.quality_mix_logit.data_ptr(),m.align_score_mix_logit.data_ptr())

    def test_real_pretraining_and_downstream_steps_own_fusion_params_correctly(self):
        for arm in IDS:
            c=cfg(arm);m=make(c);b=rich_batch();prefix='quality_dynamic_gate.' if arm=='quality_dynamic' else 'align_score_mix_logit'
            before={n:p.detach().clone() for n,p in m.iqa.named_parameters() if n.startswith(prefix)}
            with contextlib.redirect_stdout(io.StringIO()):
                opt=build_optimizer(c,m);result=train_one_epoch(m,[b],opt,torch.amp.GradScaler('cpu',enabled=False),torch.device('cpu'),c,1)
            self.assertEqual(result['score_fusion_clean_calls'],1);self.assertEqual(result['score_fusion_swap_code'],IDS[arm])
            owners={id(p):g for g in opt.param_groups for p in g['params']}
            for n,p in m.iqa.named_parameters():
                if n.startswith(prefix):
                    self.assertFalse(torch.equal(before[n],p));self.assertEqual(owners[id(p)]['name'],'iqa_heads' if arm=='quality_dynamic' else 'align_gate')
                    self.assertEqual(owners[id(p)]['lr'],1e-4 if arm=='quality_dynamic' else 1e-5)
            c=cfg(arm,False);down=make(c,False);opt=down_optimizer(c,down)
            owners={id(p):g for g in opt.param_groups for p in g['params']}
            for n,p in down.named_parameters():
                if n.startswith(prefix):self.assertEqual(owners[id(p)]['name'],'quality' if arm=='quality_dynamic' else 'align');self.assertEqual(owners[id(p)]['lr'],1e-4)
            if arm=='quality_dynamic':self.assertNotIn(id(down.quality_mix_logit),owners)
            data={'image':b['image_clean'],'prompt':b['prompt'],'quality_score':b['quality_score'],'align_score':b['align_score'],'score':b['quality_score']}
            with contextlib.redirect_stdout(io.StringIO()):r=down_epoch(down,[data],opt,torch.amp.GradScaler('cpu',enabled=False),torch.device('cpu'),c,1)
            self.assertEqual(r['train_score_fusion_swap_code'],IDS[arm])

    def test_matched_signature_transfer_complete_and_fusion_resets_cross_modes_rejected(self):
        sources={}
        for arm in IDS:
            c=cfg(arm);m=make(c);state=_extract_representation_state(m.state_dict())
            self.assertIn('iqa.'+SIGNATURE,state)
            self.assertFalse(any(k.startswith(('iqa.quality_dynamic_gate.','iqa.align_score_mix_logit','iqa.align_gate.')) for k in state))
            sources[arm]=dict(model=state,cfg=c,checkpoint_scope='representation',selection_metric='val_component_anchor_SROCC')
        for arm in IDS:
            target=make(cfg(arm,False),False);before={k:v.clone() for k,v in target.state_dict().items() if 'head' in k or k.startswith(('quality_dynamic_gate.','align_score_mix_logit'))}
            with patch('torch.load',return_value=sources[arm]),contextlib.redirect_stdout(io.StringIO()):load_pretrained_backbone(target,'matched.pth',load_scope='representation')
            for k,v in sources[arm]['model'].items():torch.testing.assert_close(target.state_dict()[k.removeprefix('iqa.')],v,rtol=0,atol=0)
            for k,v in before.items():torch.testing.assert_close(target.state_dict()[k],v,rtol=0,atol=0)
            other='align_scalar' if arm=='quality_dynamic' else 'quality_dynamic'
            with patch('torch.load',return_value=sources[other]),self.assertRaises(ValueError):load_pretrained_backbone(target,'wrong.pth',load_scope='representation')
            old=make(cfg(None,False),False)
            with patch('torch.load',return_value=sources[arm]),self.assertRaises(ValueError):load_pretrained_backbone(old,'wrong.pth',load_scope='representation')

    def test_unsupported_combinations_fail(self):
        for key in ('version','pretrained','quality_only','sample_gate'):
            c=cfg('quality_dynamic')
            if key=='version':c['model'][OPTION]['version']='bad'
            elif key=='pretrained':c['train']['pretrained_checkpoint']='old.pth'
            elif key=='quality_only':c['train']['quality_only']=True
            else:c['model']['quality_sample_gate']={'enabled':True}
            with self.assertRaises(ValueError):make(c)


class ProtocolTests(unittest.TestCase):
    def test_real_shell_pins_the_requested_gpu_without_starting_a_trainer(self):
        root=study.ROOT;logs=root/'run_logs';existed=logs.exists()
        locks=[logs/'align_gate_inputs_gpu0.lock',logs/'relation_modules_60_gpu1.lock']
        present={p:p.exists() for p in locks}
        try:
            with tempfile.TemporaryDirectory() as td:
                fake=Path(td)/'python';fake.write_text('#!/usr/bin/env bash\nprintf "GPU=%s\\n" "$CUDA_VISIBLE_DEVICES"\n');fake.chmod(0o755)
                for arm,gpu in study.GPUS.items():
                    env=dict(os.environ,ABLATION_PYTHON=str(fake),CUDA_VISIBLE_DEVICES='7')
                    done=subprocess.run(['bash','scripts/run_score_fusion_swap60.sh','preflight','--arm',arm],cwd=root,env=env,text=True,capture_output=True)
                    self.assertEqual(done.returncode,0,done.stderr);self.assertEqual(done.stdout.strip(),'GPU='+str(gpu))
                done=subprocess.run(['bash','scripts/run_score_fusion_swap60.sh','run'],cwd=root,env=env,text=True,capture_output=True)
                self.assertEqual(done.returncode,2)
        finally:
            for p in locks:
                if not present[p] and p.exists():p.unlink()
            if not existed and logs.exists():logs.rmdir()

    def test_four_downstream_verifiers_and_actual_mode_metadata(self):
        r=study.make_runner();common=r.downstream_runner()
        with patch.object(downstream_fixture,'r',common):
            f=downstream_fixture.RunnerTests();f.setUp()
            try:
                r.ROOT=f.root;(f.root/'scripts').mkdir()
                shutil.copy(study.ROOT/'scripts/run_align_tuning.py',f.root/'scripts/run_align_tuning.py')
                shutil.copytree(study.ROOT/'configs/score_fusion_swap60',f.root/'configs/score_fusion_swap60')
                for arm in IDS:
                    for ds in r.DATASETS:
                        fp={'sha256':'pinned',OPTION:dict(version=VERSION,variant=arm,signature=IDS[arm],reset_fusion_at_downstream=True)};f.source=fp
                        d,t=f.fake(arm,ds)
                        shapes=({'quality_dynamic_gate.0.weight':[256,514],'quality_dynamic_gate.0.bias':[256],
                                 'quality_dynamic_gate.3.weight':[1,256],'quality_dynamic_gate.3.bias':[1]}
                                if arm=='quality_dynamic' else {'align_score_mix_logit':[]})
                        rec=dict(version=VERSION,variant=arm,signature=IDS[arm],stage='downstream',reset_at_downstream=True,
                                 quality_uses_text=False,preserve_other_initialization_and_rng=True,
                                 parameters=[dict(name=k,shape=v,sha256='a'*64) for k,v in shapes.items()])
                        evidence=json.loads((d/'data_split_manifest.json').read_text());evidence['train_batches']=1
                        (d/'data_split_manifest.json').write_text(json.dumps(evidence))
                        meta=json.loads((d/'run_metadata.json').read_text());meta[OPTION]=rec;meta['data_split']={k:v for k,v in evidence.items() if k!='indices'}
                        (d/'run_metadata.json').write_text(json.dumps(meta))
                        with t.open() as stream:rr=list(csv.DictReader(stream))
                        rr.insert(1,dict(event='score_fusion_swap_initialization',epoch='0',metrics_json=json.dumps(rec)))
                        for row in rr:
                            if row['event']!='epoch':continue
                            e=int(row['epoch']);m=json.loads(row['metrics_json'])
                            m.update(train_processed_steps=1,train_optimizer_updates=1,train_amp_skipped_steps=0,train_train_score_fusion_swap_code=IDS[arm])
                            for g in meta['optimizer_initialization']:m['lr_'+g['name']]=1e-6+(g['lr']-1e-6)*(1+math.cos(math.pi*e/60))/2
                            row['metrics_json']=json.dumps(m)
                        with t.open('w') as stream:w=csv.DictWriter(stream,fieldnames=rr[0]);w.writeheader();w.writerows(rr)
                        f.seal(d,t);r.downstream_artifacts(arm,ds,fp)
            finally:f.doCleanups()

    def test_six_configs_one_factor_and_gpu_routing_refusal(self):
        r=study.make_runner();self.assertEqual(len(r.stages(r.ARMS,'all')),6)
        from scripts.run_main_region_60 import make_runner as baseline
        for arm in IDS:
            for stage in r.STAGES:
                c=r.config(arm,stage)
                if stage=='pretrain':
                    old=baseline().config('control',stage);old['train']['main_pretraining_protocol']=PROTOCOL
                else:
                    old=yaml.safe_load((r.ROOT/f'configs/current_tuning_reference/{stage}.yaml').read_text());old['train'].update(pretrained_checkpoint=c['train']['pretrained_checkpoint'],record_split_manifest=True,record_optimizer_initialization=True)
                for k in ('run_id','output_dir','results_csv'):old[k]=c[k]
                old['model'][OPTION]=c['model'][OPTION];self.assertEqual(c,old)
            with patch('torch.cuda.is_available',return_value=False),patch.object(r,'preflight') as pre:
                with self.assertRaisesRegex(RuntimeError,'GPU'+str(study.GPUS[arm])):r.run((arm,),'all')
                pre.assert_not_called()
        with self.assertRaises(ValueError):r.run(tuple(IDS),'all')

    def test_fresh_pretrain_source_artifact_budget_and_runtime_mode_checks(self):
        for arm in IDS:
            r=study.make_runner()
            with tempfile.TemporaryDirectory() as td:
                root=Path(td);d=root/'outputs'/'synthetic';d.mkdir(parents=True)
                c=cfg(arm);c.update(run_id='synthetic',output_dir=str(d),results_csv=str(d)+'.csv');c['dataset']={}
                m=make(c)
                with contextlib.redirect_stdout(io.StringIO()):opt=build_optimizer(c,m)
                record_initialization(m,opt,c);init=r.base.read_json(d/'main_pretraining_initialization.json')
                snapshot=copy.deepcopy(c);snapshot['dataset']['pretrain_development_manifest']={}
                for name,obj in [('launch_config.yaml',c),('config_snapshot.yaml',snapshot)]: (d/name).write_text(yaml.safe_dump(obj))
                r.base.write_new(d/'launch_manifest.json',dict(version=PROTOCOL,variant=arm,dataset='pretrain',split_seed=42,source=None,config_sha256=r.base.digest(d/'launch_config.yaml')))
                r.base.write_new(d/'official_split_manifest.json',{})
                torch.save(dict(model=_extract_representation_state(m.state_dict()),cfg=snapshot,epoch=5,run_id='synthetic',checkpoint_scope='representation',selection_metric='val_component_anchor_SROCC',selection_value=.8),d/'best_component_anchor_pretrain.pth')
                rr=[]
                for e in range(1,61):
                    metrics=dict(train_processed_steps=1976,train_optimizer_updates=1975,train_amp_skipped_steps=1,val_component_anchor_SROCC=.8 if e==5 else .6,train_score_fusion_swap_code=IDS[arm],train_score_fusion_clean_calls=1976)
                    for g in init['optimizer']:metrics['lr_'+g['name']]=1e-6+(g['lr']-1e-6)*(1+math.cos(math.pi*e/60))/2
                    rr.append(dict(event='epoch',epoch=e,metrics_json=json.dumps(metrics)))
                rr.append(dict(event='final',epoch=60,metrics_json=json.dumps(dict(last_epoch=60,planned_training_epochs=60,fixed_training_budget=True,selection_metric='val_component_anchor_SROCC',best_component_anchor_epoch=5,best_component_anchor_selection_value=.8))))
                t=Path(c['results_csv'])
                with t.open('w') as f:w=csv.DictWriter(f,fieldnames=rr[0]);w.writeheader();w.writerows(rr)
                with patch.object(r,'ROOT',root),patch.object(r,'config',return_value=c):
                    fp=r.pretrain_artifacts(arm);self.assertEqual(fp[OPTION]['variant'],arm)
                    rr[0]['metrics_json']=json.dumps(dict(train_processed_steps=1976,train_optimizer_updates=1975,train_amp_skipped_steps=1,val_component_anchor_SROCC=.6,**{'lr_'+g['name']:1e-6+(g['lr']-1e-6)*(1+math.cos(math.pi/60))/2 for g in init['optimizer']}))
                    with t.open('w') as f:w=csv.DictWriter(f,fieldnames=rr[0]);w.writeheader();w.writerows(rr)
                    with self.assertRaisesRegex(ValueError,'Clean View'):r.pretrain_artifacts(arm)

    def test_partial_preservation_and_weight_free_pack(self):
        r=study.make_runner()
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'docs').mkdir();(root/'docs/score_fusion_swap60.md').write_text('protocol');artifacts={}
            for arm,stage in r.stages(r.ARMS,'all'):
                d=root/'outputs'/f'{arm}_{stage}';d.mkdir(parents=True);t=d.with_suffix('.csv');t.write_text('csv');(d/'weights.pth').write_bytes(b'excluded');artifacts[arm,stage]=(d,t)
            with patch.object(r,'ROOT',root),patch.object(r,'paths',side_effect=lambda a,s:artifacts[a,s]),patch.object(r,'verify',return_value={'sha256':'pinned'}):
                dest=root/'results.tar.gz';r.pack(r.ARMS,dest)
                with self.assertRaises(FileExistsError):r.pack(r.ARMS,dest)
                with tarfile.open(dest) as t:self.assertEqual(sum(n.endswith('.csv') for n in t.getnames()),6);self.assertFalse(any(n.endswith('.pth') for n in t.getnames()))
            d=root/'partial';d.mkdir()
            with patch.object(r,'original_budget'),patch.object(r,'original_cache'),patch.object(r,'paths',return_value=(d,d.with_suffix('.csv'))):
                with self.assertRaises(FileExistsError):r.preflight([('quality_dynamic','pretrain')])
                with self.assertRaises(FileNotFoundError):r.preflight([('quality_dynamic','pretrain')],True)
            self.assertTrue(d.exists())


if __name__=='__main__':unittest.main()
