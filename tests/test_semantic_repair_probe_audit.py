"""Probe activation and missing diagnostics are distinct from result integrity."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from scripts import run_align_semantic_repair as study


class ProbeAuditTests(unittest.TestCase):
    def records(self):
        return [dict(version='same_forward_v1',epoch=e,batch=b,model_mode='train',groups={
            name:dict(status='ok',quality_norm=1.,align_norm=0. if name=='resnet_local' else 1.,
                cosine=None if name=='resnet_local' else 0.,shared_tensors=0,align_only_tensors=0)
            for name in ('clip_visual','resnet_local','global_projection')})
            for e in (1,10,30,60) for b in (1,2)]

    def enabled(self):
        return {'train':{'task_gradient_probe':{'version':'same_forward_v1','epochs':[1,10,30,60],'batches':2}}}

    def write(self,root,records):
        (root/'task_gradient_probe.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in records))

    def test_actual_four_configs_disable_probe_and_missing_file_reports_not_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for ds in study.DATASETS:
                for variant in study.VARIANTS:
                    c=study.config(variant,ds)
                    self.assertFalse(c['train'].get('task_gradient_probe'))
                    result=study.audit_training_probe(c,root)
                    self.assertEqual(result['status'],'not_enabled');self.assertFalse(result['enabled'])
                    self.assertIsNone(result['raw_sha256']);self.assertNotIn('observations',result)
            self.assertEqual(list(root.iterdir()),[])

    def test_enabled_probe_missing_invalid_schedule_and_malformed_records_still_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);c=self.enabled()
            with self.assertRaisesRegex(ValueError,'Enabled.*missing'):study.audit_training_probe(c,root)
            bad=copy.deepcopy(c);bad['train']['task_gradient_probe']['epochs']=[1]
            with self.assertRaisesRegex(ValueError,'schedule'):study.audit_training_probe(bad,root)
            self.write(root,[])
            with self.assertRaisesRegex(ValueError,'Missing or repeated'):study.audit_training_probe(c,root)
            (root/'task_gradient_probe.jsonl').write_text('invalid JSON')
            with self.assertRaises(json.JSONDecodeError):study.audit_training_probe(c,root)

    def test_finite_records_and_partial_nonfinite_are_preserved_and_reported_separately(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);records=self.records();self.write(root,records)
            result=study.audit_training_probe(self.enabled(),root)
            self.assertEqual(result['status'],'complete');self.assertEqual(result['observations']['valid_group_records'],24)
            records[0]['groups']['clip_visual']={'status':'nonfinite','quality_norm':None,'align_norm':None,'cosine':None,'align_over_quality':None}
            self.write(root,records);before=(root/'task_gradient_probe.jsonl').read_bytes()
            result=study.audit_training_probe(self.enabled(),root)
            self.assertEqual(result['status'],'partial');self.assertEqual(result['observations']['unavailable_group_records'],1)
            self.assertFalse(result['gradient_conflict_assessable'])
            self.assertEqual((root/'task_gradient_probe.jsonl').read_bytes(),before)

    def test_disabled_probe_unexpected_file_is_not_silently_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.write(root,self.records())
            with self.assertRaisesRegex(ValueError,'Unexpected'):study.audit_training_probe({'train':{}},root)


if __name__=='__main__':unittest.main()
