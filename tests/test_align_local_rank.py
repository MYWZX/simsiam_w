"""Local-rank coefficient, actual gradient path, frozen controls and runner proof."""
import contextlib
import copy
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
import yaml
from utils import semantic_training as training
from utils.refit_protocol import file_digest,image_identity_order
from scripts import run_align_local_rank as study
from scripts import run_align_semantic_repair as old_study
from train_cm_iqa import compute_losses
from test_align_semantic_repair import pair_fixture,small_model,basic_batch


class Outputs(nn.Module):
    def __init__(self):
        super().__init__()
        self.local=nn.Parameter(torch.tensor([.3,.4]))
        self.final=nn.Parameter(torch.tensor([.5,.7]))
        self._semantic_pair_bank=type('Bank',(),{'select':lambda self,b,e:[(0,{})]})()
    def alignment_from_cached_image(self,out,indices,prompts):
        return {'s_align_patch':self.local,'s_align':self.final}


class Objective(unittest.TestCase):
    def config(self,local):
        return {'train':{'semantic_pair_rank':dict(version=training.LOCAL_RANK_VERSION if local else training.RANK_VERSION,
                                                 weight=.01 if local else .02,margin=.02)}}
    def test_exact_legacy_coefficient_and_deletion_of_final_gradient(self):
        batch={'prompt':['a']}
        for local in (False,True):
            model=Outputs().train()
            model._semantic_pair_bank.select=lambda b,e:[(0,{'original_prompt':'a','edited_prompt':'b'})]
            cfg=self.config(local)
            raw,n=training.pair_ranking_loss(model,{'s_align':torch.zeros(1)},batch,cfg,1)
            weighted=cfg['train']['semantic_pair_rank']['weight']*raw
            expected=.01*torch.relu(.02-model.local[0]+model.local[1])
            if not local:expected=expected+.01*torch.relu(.02-model.final[0]+model.final[1])
            torch.testing.assert_close(weighted,expected,atol=1e-9,rtol=1e-6)
            self.assertEqual(n,1);weighted.backward()
            torch.testing.assert_close(model.local.grad,torch.tensor([-.01,.01]),atol=0,rtol=0)
            if local:self.assertIsNone(model.final.grad)
            else:torch.testing.assert_close(model.final.grad,torch.tensor([-.01,.01]),atol=0,rtol=0)

    def test_local_version_does_not_read_final_pair_prediction(self):
        model=Outputs();model._semantic_pair_bank.select=lambda b,e:[(0,{'original_prompt':'a','edited_prompt':'b'})]
        with patch.object(model,'alignment_from_cached_image',return_value={'s_align_patch':model.local}):
            raw,_=training.pair_ranking_loss(model,{'s_align':torch.zeros(1)}, {},self.config(True),1)
        self.assertTrue(torch.isfinite(raw))

    def test_validation_preserves_old_defaults_and_refuses_local_retuning(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg,loaders,_,_,_=pair_fixture(Path(tmp))
            training.validate_configuration(cfg)
            cfg['train']['semantic_pair_rank'].update(version=training.LOCAL_RANK_VERSION,weight=.01)
            bank=training.ReviewedTrainPairs(cfg,loaders)
            self.assertEqual(bank.record['version'],training.LOCAL_RANK_VERSION)
            self.assertEqual(bank.record['objective'],dict(outputs=['s_align_patch'],local_coefficient=.01,final_coefficient=0.,margin=.02))
            for key,value in [('weight',.02),('margin',.01),('version','unknown')]:
                bad=copy.deepcopy(cfg);bad['train']['semantic_pair_rank'][key]=value
                with self.assertRaises(ValueError):training.validate_configuration(bad)

    def test_real_small_model_auxiliary_does_not_train_final_heads_or_change_main_mos_rng_bn(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg,loaders,_,_,_=pair_fixture(Path(tmp))
            cfg['train']['semantic_pair_rank'].update(version=training.LOCAL_RANK_VERSION,weight=.01)
            baseline=copy.deepcopy(cfg);baseline['train'].pop('semantic_pair_rank')
            torch.manual_seed(42);a=small_model(baseline).train()
            torch.manual_seed(42);b=small_model(cfg).train()
            b._semantic_pair_bank=training.ReviewedTrainPairs(cfg,loaders)
            batch=basic_batch(['a']*4);batch['image']=torch.rand(4,3,16,16)
            batch['path']=image_identity_order(loaders[0].dataset.dataset)[:4]
            before=torch.random.get_rng_state()
            out_a,loss_a=compute_losses(a,batch,'cpu',baseline,epoch=1);after=torch.random.get_rng_state()
            torch.random.set_rng_state(before)
            with patch.object(b.backbone.global_encoder,'forward',wraps=b.backbone.global_encoder.forward) as visual:
                out_b,loss_b=compute_losses(b,batch,'cpu',cfg,epoch=1)
            self.assertEqual(visual.call_count,1)
            torch.testing.assert_close(after,torch.random.get_rng_state(),atol=0,rtol=0)
            for key in ('s_quality','s_align','s_align_patch'):torch.testing.assert_close(out_a[key],out_b[key],atol=0,rtol=0)
            torch.testing.assert_close(loss_a['loss_quality_task'],loss_b['loss_quality_task'],atol=0,rtol=0)
            torch.testing.assert_close(loss_b['loss']-loss_a['loss'],loss_b['weighted_semantic_pair_rank'],atol=1e-7,rtol=1e-4)
            for (name,x),(_,y) in zip(a.named_buffers(),b.named_buffers()):torch.testing.assert_close(x,y,atol=0,rtol=0)
            raw,n=training.pair_ranking_loss(b,out_b,batch,cfg,1);self.assertEqual(n,1);(.01*raw).backward(retain_graph=True)
            self.assertIsNotNone(b.align_patch_head[0].weight.grad)
            self.assertIsNotNone(b.backbone.global_encoder.backbone.conv1.weight.grad)
            self.assertIsNotNone(b.backbone.text_encoder.context_vectors.grad)
            for name in ('align_global_head','align_gate','global_quality_head','patch_quality_head'):
                self.assertTrue(all(p.grad is None for p in getattr(b,name).parameters()),name)
            b.zero_grad(set_to_none=True)
            loss_b['loss_align_task'].backward()
            self.assertIsNotNone(b.align_global_head[0].weight.grad)


class Protocol(unittest.TestCase):
    def test_config_changes_only_version_weight_and_run_identity(self):
        r=study.make_runner()
        for ds in r.DATASETS:
            a=old_study.config('rank',ds,study.DEFAULT_PAIRS);b=r.config('rank',ds)
            self.assertNotEqual(a['run_id'],b['run_id'])
            for k in ('run_id','output_dir','results_csv'):b[k]=a[k]
            b['train']['semantic_pair_rank'].update(version=training.RANK_VERSION,weight=.02)
            self.assertEqual(a,b)
        self.assertEqual(old_study.VERSION,'projection_only_v1_v2_align_semantic_repair_v1')
        self.assertEqual(old_study.VARIANTS,('stats','rank'))
        with self.assertRaises(ValueError):r.config('stats','agiqa3k')

    def test_dry_run_no_sources_gpu_pairs_download_or_training(self):
        r=study.make_runner()
        with patch.object(r.protocol,'source',side_effect=AssertionError('no sources')), \
                patch.object(r,'check_text_cache',side_effect=AssertionError('no cache lookup')), \
                patch('subprocess.Popen',side_effect=AssertionError('no trainer')), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            r.run(('rank',),r.DATASETS,study.DEFAULT_PAIRS,None,dry_run=True)
        self.assertIn(training.LOCAL_RANK_VERSION,out.getvalue())

    def test_review_templates_match_runner_and_contain_no_private_pair_fingerprints(self):
        r=study.make_runner()
        for ds in r.DATASETS:
            c=yaml.safe_load((study.ROOT/f'configs/align_local_rank/{ds}.yaml').read_text())
            expected=r.config('rank',ds)
            expected['train']['semantic_pair_rank']['pairs_sha256']=None
            self.assertEqual(c,expected)
            self.assertIsNone(c['train']['semantic_pair_rank']['pairs_sha256'])


class Completed(unittest.TestCase):
    def setUp(self):
        from test_semantic_repair_artifacts import Artifacts
        self.fixture=Artifacts();self.fixture.setUp();self.addCleanup(self.fixture.doCleanups)
        self.root=self.fixture.root;self.pairs=self.fixture.pairs
        shutil.copy(study.ROOT/'docs/align_local_rank.md',self.root/'docs/align_local_rank.md')
        self.r=study.make_runner(self.pairs);self.r.ROOT=self.root
        quiet=contextlib.redirect_stdout(io.StringIO());quiet.__enter__()
        self.addCleanup(quiet.__exit__,None,None,None)

    def artifact(self,ds):
        old,old_table=self.fixture.artifact('rank',ds)
        cfg=self.r.config('rank',ds,self.pairs);d,table=self.r.paths('rank',ds)
        shutil.copytree(old,d)
        for name in ('launch_config.yaml','config_snapshot.yaml'):(d/name).write_text(yaml.safe_dump(cfg))
        m=json.loads((d/'run_metadata.json').read_text())
        m['semantic_training_pairs'].update(version=training.LOCAL_RANK_VERSION,
            objective=dict(outputs=['s_align_patch'],local_coefficient=.01,final_coefficient=0.,margin=.02))
        (d/'run_metadata.json').write_text(json.dumps(m))
        launch=json.loads((d/'launch_manifest.json').read_text());launch.update(version=study.VERSION,config_sha256=file_digest(d/'launch_config.yaml'))
        (d/'launch_manifest.json').write_text(json.dumps(launch))
        ref=json.loads((d/'control_reference.json').read_text())
        ref.update(run_id=old.name,table=str(old_table),checkpoint=str(old/'semantic_quality.pth'),
                   checkpoint_sha256=file_digest(old/'semantic_quality.pth'),csv_sha256=file_digest(old_table))
        (d/'control_reference.json').write_text(json.dumps(ref))
        rows=old_study.parent.read_rows(old_table)
        for row in rows:
            if row['event']=='epoch':
                metrics=json.loads(row['metrics_json']);metrics['train_train_weighted_semantic_pair_rank']=.0001
                metrics['train_train_loss']-=.0001;row['metrics_json']=json.dumps(metrics)
        self.fixture.write_rows(table,rows)
        for policy in ('quality','joint'):
            p=d/f'semantic_{policy}.json';v=json.loads(p.read_text());v['run_id']=cfg['run_id'];p.write_text(json.dumps(v))
        self.fixture.seal_result(d,table)
        return d,table,old,old_table

    def test_completed_both_verified_and_pack_preserves_old_and_excludes_weights(self):
        old_bytes={}
        for ds in self.r.DATASETS:
            d,t,old,ot=self.artifact(ds)
            old_bytes.update({p:p.read_bytes() for p in [*old.iterdir(),ot]})
            self.r.verify('rank',ds,self.pairs)
        out=self.root/'results.tar.gz'
        with contextlib.redirect_stdout(io.StringIO()):self.r.pack(('rank',),self.r.DATASETS,self.pairs,out)
        with tarfile.open(out) as tar:
            proof=json.loads(tar.extractfile('local_rank_protocol.json').read())
            self.assertEqual(proof['local_coefficient'],.01);self.assertEqual(proof['epochs_each'],60)
            self.assertEqual(len(proof['controls']),2)
            self.assertEqual(sum(p.endswith('.csv') for p in tar.getnames()),4)
            self.assertFalse(any(p.endswith(('.pth','.pt','.bin')) for p in tar.getnames()))
            self.assertIn('docs/align_local_rank.md',tar.getnames())
        for p,content in old_bytes.items():self.assertEqual(p.read_bytes(),content)
        with self.assertRaises(FileExistsError):self.r.pack(('rank',),self.r.DATASETS,self.pairs,out)

    def test_wrong_objective_binding_and_weight_are_rejected(self):
        d,t,old,_=self.artifact('agiqa3k')
        for change in ('objective','control','weight'):
            originals={p:p.read_bytes() for p in d.iterdir()};table=t.read_bytes()
            if change=='objective':
                p=d/'run_metadata.json';m=json.loads(p.read_text());m['semantic_training_pairs']['objective']['final_coefficient']=.01;p.write_text(json.dumps(m))
            elif change=='control':
                p=d/'control_reference.json';m=json.loads(p.read_text());m['run_id']='foreign-control';p.write_text(json.dumps(m))
            else:
                rows=old_study.parent.read_rows(t);e=next(x for x in rows if x['event']=='epoch');m=json.loads(e['metrics_json'])
                m['train_train_weighted_semantic_pair_rank']=.0002;e['metrics_json']=json.dumps(m);self.fixture.write_rows(t,rows)
            self.fixture.seal_result(d,t)
            with self.assertRaises(ValueError):self.r.verify('rank','agiqa3k',self.pairs)
            for p,content in originals.items():p.write_bytes(content)
            t.write_bytes(table)

    def test_preflight_all_before_launch_and_partial_outputs_preserved(self):
        _,_,old,_=self.artifact('agiqa3k')
        # Treat the already constructed new result as interrupted, never overwrite it.
        d,_=self.r.paths('rank','agiqa3k');(d/'completion_manifest.json').unlink()
        with patch.object(self.r.protocol,'source',return_value={'sha256':training.SOURCE_SHA}), \
                patch('subprocess.Popen',side_effect=AssertionError('no trainer')):
            with self.assertRaisesRegex(RuntimeError,'Pending/interrupted'):
                self.r.run(('rank',),('agiqa3k',),self.pairs,None,continue_completed=True,preflight_only=True)
        self.assertTrue((old/'completion_manifest.json').is_file())

    def test_completed_runs_skip_without_data_loading_cache_or_training(self):
        before={}
        for ds in self.r.DATASETS:
            d,t,_,_=self.artifact(ds);before[t]=t.read_bytes()
        with patch.object(self.r.protocol,'source',return_value={'sha256':training.SOURCE_SHA}), \
                patch.object(self.r,'loaders_and_split',side_effect=AssertionError('completed runs must skip')), \
                patch.object(self.r,'check_text_cache',side_effect=AssertionError('no pending models')), \
                patch('subprocess.Popen',side_effect=AssertionError('no trainer')):
            self.r.run(('rank',),self.r.DATASETS,self.pairs,None,continue_completed=True,preflight_only=True)
        for p,content in before.items():self.assertEqual(p.read_bytes(),content)

    def test_valid_pending_preflight_and_cpu_guard_create_no_output_directories(self):
        splits={}
        for ds in self.r.DATASETS:
            d,t,old,_=self.artifact(ds)
            splits[ds]=json.loads((old/'data_split_manifest.json').read_text())
            shutil.rmtree(d);t.unlink()
        def loaders(c):
            ds='agiqa3k' if c['run_id'].startswith('agiqa3k') else 'aigciqa2023'
            return None,splits[ds]
        with patch.object(self.r.protocol,'source',return_value={'sha256':training.SOURCE_SHA}), \
                patch.object(self.r,'loaders_and_split',side_effect=loaders), \
                patch.object(training,'ReviewedTrainPairs'), \
                patch.object(self.r,'check_text_cache',return_value={'synthetic':True}), \
                patch('torch.cuda.is_available',return_value=False), \
                patch('subprocess.Popen',side_effect=AssertionError('no trainer')):
            self.r.run(('rank',),self.r.DATASETS,self.pairs,None,preflight_only=True)
            with self.assertRaisesRegex(RuntimeError,'cloud CPU training refused'):
                self.r.run(('rank',),self.r.DATASETS,self.pairs,None)
        for ds in self.r.DATASETS:
            d,t=self.r.paths('rank',ds);self.assertFalse(d.exists());self.assertFalse(t.exists())


class Launcher(unittest.TestCase):
    def test_background_launch_only_after_successful_preflight(self):
        import os
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'scripts').mkdir()
            shutil.copy(study.ROOT/'scripts/launch_align_local_rank_background.sh',root/'scripts')
            (root/'scripts/run_align_local_rank.sh').write_text('#!/usr/bin/env bash\n[[ "$HF_HUB_OFFLINE" == 1 ]] || exit 99\nprintf "%s\\n" "$*" >> "$TRACE"\nif [[ "$1" == preflight && "$REJECT" == 1 ]]; then exit 2; fi\n')
            env=dict(os.environ,TRACE=str(root/'trace'),REJECT='1')
            command=['bash',str(root/'scripts/launch_align_local_rank_background.sh'),'--dataset','agiqa3k']
            result=subprocess.run(command,env=env,capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0);self.assertFalse((root/'run_logs').exists())
            self.assertIn('preflight --continue --dataset agiqa3k',(root/'trace').read_text())
            env['REJECT']='0';result=subprocess.run(command,env=env,capture_output=True,text=True)
            self.assertEqual(result.returncode,0);self.assertIn('PID=',result.stdout)


if __name__=='__main__':unittest.main()
