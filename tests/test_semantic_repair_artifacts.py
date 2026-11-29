"""Completed synthetic protocol evidence, tamper rejection, packaging and launcher."""
import copy
import csv
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml
from scripts import run_align_semantic_repair as study
from utils import semantic_training as training
from utils.refit_protocol import digest,file_digest

ROOT=Path(__file__).resolve().parents[1]


class Artifacts(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup);self.root=Path(temp.name)
        p=patch.object(study,'ROOT',self.root);p.start();self.addCleanup(p.stop)
        (self.root/'docs').mkdir()
        for name in ('align_semantic_repair.md','current_tuning_reference.json'):
            shutil.copy(ROOT/'docs'/name,self.root/'docs'/name)
        self.pairs=self.root/'pairs'

    def seal_result(self,d,table):
        record={'files_sha256':{p.name:file_digest(p) for p in d.iterdir() if p.is_file() and p.suffix in ('.json','.jsonl','.yaml','.log') and p.name!='completion_manifest.json'},'csv_sha256':file_digest(table)}
        (d/'completion_manifest.json').write_text(json.dumps(record))

    def artifact(self,variant,dataset):
        order=torch.randperm(10,generator=torch.Generator().manual_seed(42)).tolist()
        indices={'train':order[:7],'val':order[7:8],'test':order[8:]}
        split=dict(indices=indices,train_seed=42,split_seed=42,split_sizes={'train':7,'val':1,'test':2},train_batches=1,
            dataset_ids_sha256='dataset',test_ids_sha256='test',split_indices_sha256=digest(indices))
        if variant=='rank':
            folder=self.pairs/dataset;folder.mkdir(parents=True)
            document=dict(version=training.PAIR_FORMAT,dataset=dataset,split='train',source_checkpoint_sha256=training.SOURCE_SHA,
                dataset_ids_sha256='dataset',split_indices_sha256=digest(indices),training_indices=indices['train'],
                review_provenance={'method':'synthetic','human_review_completed':False},
                cases=[dict(case_id='synthetic',row_index=indices['train'][0],original_prompt='red',edited_prompt='blue',
                    focus_original='red',focus_edited='blue',review_status='confirmed_original_better',reviewer='synthetic',review_note='fixture')])
            (folder/'reviewed_pairs.json').write_text(json.dumps(document))
            (folder/'review_manifest.json').write_text(json.dumps({'pairs_sha256':file_digest(folder/'reviewed_pairs.json')}))
        c=study.config(variant,dataset,self.pairs);d,table=study.paths(variant,dataset);d.mkdir(parents=True)
        for name in ('launch_config.yaml','config_snapshot.yaml'):(d/name).write_text(yaml.safe_dump(c))
        (d/'console.log').write_text('Synthetic completed evidence; no real training')
        (d/'source_fingerprint.json').write_text(json.dumps({'sha256':training.SOURCE_SHA}))
        groups=[dict(name=name,lr=lr,weight_decay=.002,parameter_count=1) for name,lr in study.protocol.expected_group_lrs(c).items()]
        original=copy.deepcopy(groups)
        if variant=='stats':next(g for g in groups if g['name']=='align')['parameter_count']+=129
        region=[dict(name='align_region_word.'+name+'.weight',shape=shape,initialization='new_random',sha256=sha*64)
            for name,shape,sha in [('image_projection',[256,1024],'a'),('text_projection',[256,768],'b')]]
        metadata=dict(seed=42,split_seed=42,checkpoint={'sha256':training.SOURCE_SHA},checkpoint_verified_after_load=True,
            optimizer_initialization=groups,data_split={k:v for k,v in split.items() if k!='indices'},
            alignment_evidence_initialization={'version':'align_evidence_v1','parameters':[],'config':c['model']['align_evidence']},
            region_word_version='clip_region_word_v1',region_word_initialization=region)
        if variant=='stats':
            metadata['match_residual_initialization']=dict(version='match_statistics_residual_v1',initial_logit_delta=0.,parameters=[
                {'name':name,'shape':shape,'sha256':'c'*64} for name,shape in [('hidden.weight',[16,6]),('hidden.bias',[16]),('out.weight',[1,16]),('out.bias',[1])]])
        else:
            metadata['semantic_training_pairs']={'pairs_sha256':c['train']['semantic_pair_rank']['pairs_sha256']}
            (d/'semantic_training_pairs.json').write_bytes((self.pairs/dataset/'reviewed_pairs.json').read_bytes())
        (d/'run_metadata.json').write_text(json.dumps(metadata));(d/'data_split_manifest.json').write_text(json.dumps(split))
        ctl=self.root/f'control_{dataset}.csv';ctl.write_text('completed control fixture')
        (d/'control_reference.json').write_text(json.dumps(dict(run_id='control_'+dataset,table=str(ctl),csv_sha256=file_digest(ctl),
            optimizer_initialization=original,region_word_initialization=region,dataset_ids_sha256='dataset',split_indices_sha256=digest(indices))))
        (d/'launch_manifest.json').write_text(json.dumps(dict(version=study.VERSION,variant=variant,dataset=dataset,
            source={'sha256':training.SOURCE_SHA},config_sha256=file_digest(d/'launch_config.yaml'))))
        records=[]
        for ep in (1,10,30,60):
            for batch in (1,2):
                records.append(dict(version='same_forward_v1',epoch=ep,batch=batch,model_mode='train',groups={
                    name:dict(status='ok',quality_norm=1.,align_norm=0. if name=='resnet_local' else 1.,
                        cosine=None if name=='resnet_local' else 0.,shared_tensors=0,align_only_tensors=0)
                    for name in ('clip_visual','resnet_local','global_projection')}))
        (d/'task_gradient_probe.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in records))
        def diag(prefix):return {prefix+'evidence_'+k:v for k,v in dict(temperature=.1,spatial_entropy=.8,spatial_max=.1,prompt_truncated=0.,s_align_MAE=.1,s_align_global_MAE=.1,s_align_patch_MAE=.1,token_match_mean=.2,token_match_min=-.1).items()}
        rows=[dict(event='optimizer_initialization',epoch=0,metrics_json=json.dumps({'groups':groups}))]
        for ep in range(1,61):
            values=dict(quality=.02,align=.03,align_global=.04,align_patch=.05,rank_quality=.1,rank_align=.2,srocc_quality=.3,srocc_align=.4,pert=.01)
            t=c['train'];total=sum(w*values[k] for k,w in [('quality',t['lambda_quality']),('align',t['lambda_align']),('align_global',t['lambda_align_aux']),('align_patch',t['lambda_align_aux']),('rank_quality',t['lambda_rank_quality']),('rank_align',t['lambda_rank_align']),('srocc_quality',t['lambda_srocc_quality']),('srocc_align',t['lambda_srocc_align']),('pert',t['lambda_pert'])])
            if variant=='rank':values.update(semantic_pair_rank=.01,weighted_semantic_pair_rank=.0002,semantic_pair_coverage=.1);total+=.0002
            m={'train_train_'+k:v for k,v in values.items()};m.update(train_train_loss=total,
                val_val_quality_SROCC=1-abs(ep-40)/100,val_val_align_SROCC=1-abs(ep-30)/100,
                val_val_align_N=10,val_val_quality_loss=.02,train_processed_steps=1,train_optimizer_updates=1,train_amp_skipped_steps=0,**diag('val_val_'))
            for group in groups:m['lr_'+group['name']]=1e-6+(group['lr']-1e-6)*(1+math.cos(math.pi*ep/60))/2
            rows.append(dict(event='epoch',epoch=ep,metrics_json=json.dumps(m)))
        selections={}
        for policy,key in c['train']['selection_policies'].items():
            ep=40 if policy=='quality' else 30
            result=dict(best_epoch=ep,selection_metric=key,best_selection_value=1 if policy=='quality' else .95,
                best_val=dict(val_quality_SROCC=1 if policy=='quality' else .9,val_align_SROCC=.9 if policy=='quality' else 1,**diag('val_')),
                best_test=dict(test_quality_SROCC=.8,test_align_SROCC=.7,**diag('test_')))
            selections[policy]=result;rows.append(dict(event=policy+'_selected',epoch=ep,metrics_json=json.dumps(result)))
            weight=d/f'semantic_{policy}.pth';weight.write_bytes(b'synthetic-protocol-fixture-'+policy.encode())
            (d/f'semantic_{policy}.json').write_text(json.dumps(dict(format='semantic_selected_v1',run_id=c['run_id'],last_epoch=60,epoch=ep,
                selection_policy=policy,selection_metric=key,source_sha256=training.SOURCE_SHA,sha256=file_digest(weight))))
        rows.append(dict(event='final',epoch=60,metrics_json=json.dumps(dict(last_epoch=60,comparison_complete=True,selection_policies=selections))))
        self.write_rows(table,rows);self.seal_result(d,table)
        return d,table

    def write_rows(self,path,rows):
        with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=['event','epoch','metrics_json']);w.writeheader();w.writerows(rows)

    def test_all_four_completed_verified_and_pack_excludes_weights(self):
        for ds in study.DATASETS:
            for v in study.VARIANTS:self.artifact(v,ds);study.verify(v,ds,self.pairs)
        path=self.root/'results.tar.gz';study.pack(study.VARIANTS,study.DATASETS,self.pairs,path)
        with tarfile.open(path) as tar:
            names=tar.getnames();self.assertEqual(sum(x.endswith('.csv') for x in names),6)
            self.assertTrue(any(x.endswith('semantic_training_pairs.json') for x in names));self.assertFalse(any(x.endswith(('.pth','.pt','.bin')) for x in names))
        with self.assertRaises(FileExistsError):study.pack(study.VARIANTS,study.DATASETS,self.pairs,path)

    def test_resealed_objective_optimizer_and_snapshot_tampering_are_rejected(self):
        d,t=self.artifact('stats','agiqa3k');original=(d/'run_metadata.json').read_bytes()
        m=json.loads(original);next(g for g in m['optimizer_initialization'] if g['name']=='align')['parameter_count']+=1
        (d/'run_metadata.json').write_text(json.dumps(m));self.seal_result(d,t)
        with self.assertRaises(ValueError):study.verify('stats','agiqa3k',self.pairs)
        (d/'run_metadata.json').write_bytes(original)
        rows=study.parent.read_rows(t);raw=copy.deepcopy(rows);row=next(x for x in rows if x['event']=='epoch');v=json.loads(row['metrics_json']);v['train_train_loss']+=.1;row['metrics_json']=json.dumps(v)
        self.write_rows(t,rows);self.seal_result(d,t)
        with self.assertRaisesRegex(ValueError,'objective'):study.verify('stats','agiqa3k',self.pairs)
        self.write_rows(t,raw);manifest=json.loads((d/'semantic_quality.json').read_text());manifest['epoch']=1
        (d/'semantic_quality.json').write_text(json.dumps(manifest));self.seal_result(d,t)
        with self.assertRaisesRegex(ValueError,'snapshot'):study.verify('stats','agiqa3k',self.pairs)

    def test_zero_pair_epoch_is_valid_but_no_pair_in_entire_run_is_rejected(self):
        d,t=self.artifact('rank','agiqa3k');rows=study.parent.read_rows(t)
        def clear(row):
            m=json.loads(row['metrics_json']);m['train_train_loss']-=m['train_train_weighted_semantic_pair_rank']
            for key in ('semantic_pair_rank','weighted_semantic_pair_rank','semantic_pair_coverage'):m['train_train_'+key]=0.
            row['metrics_json']=json.dumps(m)
        clear(next(row for row in rows if row['event']=='epoch'))
        self.write_rows(t,rows);self.seal_result(d,t);study.verify('rank','agiqa3k',self.pairs)
        for row in rows:
            if row['event']=='epoch':clear(row)
        self.write_rows(t,rows);self.seal_result(d,t)
        with self.assertRaisesRegex(ValueError,'No actual'):study.verify('rank','agiqa3k',self.pairs)


class Launcher(unittest.TestCase):
    def test_background_launch_happens_only_after_successful_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'scripts').mkdir();(root/'bin').mkdir()
            shutil.copy(ROOT/'scripts/launch_align_semantic_repair_background.sh',root/'scripts')
            python=root/'bin/python';python.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "$TRACE"\nif [[ "$*" == *preflight* && "${REJECT:-0}" == 1 ]]; then exit 2; fi\n');python.chmod(0o755)
            env=dict(os.environ,ABLATION_PYTHON=str(python),TRACE=str(root/'trace'),CUDA_VISIBLE_DEVICES='0',REJECT='1')
            command=['bash',str(root/'scripts/launch_align_semantic_repair_background.sh'),'rank']
            result=subprocess.run(command,env=env,capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0);self.assertFalse((root/'run_logs').exists())
            self.assertEqual(len((root/'trace').read_text().splitlines()),1)
            # Test successful launch wiring without any real training process.
            (root/'trace').unlink();env['REJECT']='0'
            result=subprocess.run(command,env=env,capture_output=True,text=True)
            self.assertEqual(result.returncode,0);self.assertIn('PID=',result.stdout);self.assertIn('GPU=0',result.stdout)
            # The tiny background stub is already detached; read its output via
            # the created log rather than starting a Python trainer.
            logs=list((root/'run_logs').glob('*/console.log'));self.assertEqual(len(logs),1)


if __name__=='__main__':unittest.main()
