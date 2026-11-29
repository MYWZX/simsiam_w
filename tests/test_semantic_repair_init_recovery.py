"""No networks, CUDA, model construction or real training in these tests."""
import csv
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml
from scripts import recover_semantic_repair_init as recovery
from scripts import semantic_repair_offline as offline

study = recovery.study


class Recovery(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for target, name, value in ((study, 'ROOT', self.root), (recovery, 'require_idle', None),
                                    (study, 'check_text_cache', {'sha256': 'original-fixture'})):
            p = patch.object(target, name, return_value=value) if name != 'ROOT' else patch.object(target, name, value)
            p.start(); self.addCleanup(p.stop)
        self.pairs = self.root / 'pairs'
        quiet = contextlib.redirect_stdout(io.StringIO()); quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def artifact(self, variant):
        d, table = study.paths(variant, 'aigciqa2023'); d.mkdir(parents=True)
        c = study.config(variant, 'aigciqa2023', self.pairs)
        (d / 'launch_config.yaml').write_text(yaml.safe_dump(c))
        source = {'sha256': study.training.SOURCE_SHA}
        (d / 'source_fingerprint.json').write_text(json.dumps(source))
        (d / 'launch_manifest.json').write_text(json.dumps(dict(version=study.VERSION,
            variant=variant, dataset='aigciqa2023', source=source,
            config_sha256=study.file_digest(d / 'launch_config.yaml'))))
        (d / 'run_metadata.json').write_text(json.dumps(dict(checkpoint=source, checkpoint_verified_after_load=False)))
        (d / 'console.log').write_text('FrozenCLIPTextEncoder\nRuntimeError: Failed to download weights '
            'open_clip_pytorch_model.bin timm/vit_large_patch14_clip_224.openai')
        with table.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['event', 'epoch', 'run_id']); w.writeheader()
            w.writerow(dict(event='run_start', epoch=0, run_id=c['run_id']))
        return d, table

    def test_read_only_then_preserves_both_and_never_touches_3k(self):
        paths = [self.artifact(v) for v in study.VARIANTS]
        old = self.root / 'outputs/agiqa3k_existing'; old.mkdir(); (old / 'weight.pth').write_bytes(b'old')
        originals = {p: p.read_bytes() for d,t in paths for p in [*d.iterdir(), t]}
        with patch('subprocess.Popen', side_effect=AssertionError('no trainer')):
            result = recovery.recover(study.VARIANTS, self.pairs)
            self.assertEqual(len(result['failures']), 2)
            for p, data in originals.items(): self.assertEqual(p.read_bytes(), data)
            result = recovery.recover(study.VARIANTS, self.pairs, True)
        for r in result['failures']:
            self.assertFalse(Path(r['directory']).exists())
            self.assertTrue(Path(r['preserved_directory']).is_dir())
            self.assertTrue(Path(r['preserved_csv']).is_file())
        self.assertEqual((old/'weight.pth').read_bytes(), b'old')

    def test_cache_miss_moves_nothing(self):
        d,t = self.artifact('stats')
        with patch.object(study, 'check_text_cache', side_effect=RuntimeError('cache missing')):
            with self.assertRaisesRegex(RuntimeError, 'cache missing'):
                recovery.recover(('stats',), self.pairs, True)
        self.assertTrue(d.is_dir()); self.assertTrue(t.is_file())

    def test_invalid_second_arm_moves_neither(self):
        first,_ = self.artifact('stats'); second,_ = self.artifact('rank')
        (second/'console.log').write_text('CUDA out of memory')
        with self.assertRaisesRegex(ValueError, 'Not a proven'):
            recovery.recover(study.VARIANTS, self.pairs, True)
        self.assertTrue(first.is_dir()); self.assertTrue(second.is_dir())

    def test_trained_completed_unexpected_refused(self):
        for name in ('completion_manifest.json', 'semantic_quality.pth', 'optimizer.pth', 'unknown.json'):
            with self.subTest(name=name):
                d,_ = self.artifact('stats'); p=d/name; p.write_text('preserve')
                with self.assertRaises(ValueError): recovery.inspect('stats', self.pairs)
                import shutil
                shutil.rmtree(d); study.paths('stats','aigciqa2023')[1].unlink()

    def test_epoch_and_loaded_model_refused(self):
        d,t = self.artifact('stats')
        with t.open('a') as f: f.write('epoch,1,' + study.config('stats','aigciqa2023',self.pairs)['run_id'] + '\n')
        with self.assertRaisesRegex(ValueError, 'CSV'): recovery.inspect('stats', self.pairs)
        t.write_text('event,epoch,run_id\nrun_start,0,' + study.config('stats','aigciqa2023',self.pairs)['run_id']+'\n')
        m=json.loads((d/'run_metadata.json').read_text());m['checkpoint_verified_after_load']=True
        (d/'run_metadata.json').write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError, 'Loaded-model'): recovery.inspect('stats', self.pairs)

    def test_changed_launch_config_and_active_process_refused(self):
        d,_=self.artifact('stats'); (d/'launch_config.yaml').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'configuration'): recovery.inspect('stats',self.pairs)
        with patch.object(recovery,'require_idle',side_effect=RuntimeError('Active runner')):
            with self.assertRaisesRegex(RuntimeError, 'Active runner'):
                recovery.recover(('stats',),self.pairs,True)

    def test_symlink_refused(self):
        d,_=self.artifact('stats'); target=self.root/'outside'; target.write_text('preserve')
        (d/'data_split_manifest.json').symlink_to(target)
        with self.assertRaises(ValueError): recovery.inspect('stats',self.pairs)
        self.assertEqual(target.read_text(),'preserve')


class Cache(unittest.TestCase):
    def test_offline_environment_must_precede_hub_import(self):
        from huggingface_hub import constants
        with patch.object(constants,'HF_HUB_OFFLINE',False):
            with self.assertRaisesRegex(RuntimeError,'Restart this command'):
                offline.check_text_cache(study.config('stats','aigciqa2023'))

    def test_exact_original_resolver_offline_and_hash(self):
        from huggingface_hub import constants
        import open_clip.pretrained as pretrained
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'original.bin'; p.write_bytes(b'synthetic-original')
            with patch.object(constants,'HF_HUB_OFFLINE',True), \
                    patch.object(pretrained,'get_pretrained_cfg',return_value={'hf_hub':'org/exact/'}), \
                    patch.object(pretrained,'download_pretrained_from_hf',return_value=str(p)) as resolve:
                result=offline.check_text_cache(study.config('stats','aigciqa2023'))
                resolve.assert_called_once_with('org/exact',filename=None)
                self.assertEqual(result['pretrained'],'openai');self.assertEqual(result['sha256'],study.file_digest(p))

    def test_cache_miss_has_no_random_or_project_fallback(self):
        from huggingface_hub import constants
        import open_clip.pretrained as pretrained
        with patch.object(constants,'HF_HUB_OFFLINE',True), \
                patch.object(pretrained,'get_pretrained_cfg',return_value={'hf_hub':'org/exact/'}), \
                patch.object(pretrained,'download_pretrained_from_hf',side_effect=FileNotFoundError('not cached')) as resolve:
            with self.assertRaisesRegex(RuntimeError,'No training started'):
                offline.check_text_cache(study.config('stats','aigciqa2023'))
            self.assertEqual(resolve.call_count,1)


if __name__ == '__main__': unittest.main()
