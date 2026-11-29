"""Read-only by default; preserve only proven pre-epoch CLIP bootstrap failures."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import uuid

os.environ['HF_HUB_OFFLINE'] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yaml
from scripts import run_align_semantic_repair as study


def require_idle():
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            args = (proc / 'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        names = {Path(os.fsdecode(arg)).name for arg in args if arg}
        if names.intersection({'run_align_semantic_repair.py', 'train_cm_iqa.py'}):
            raise RuntimeError(f'Active runner/trainer PID={proc.name}; no recovery while training is running')


def inspect(variant, pairs_root):
    dataset = 'aigciqa2023'  # Never touch the completed 3K runs.
    d, table = study.paths(variant, dataset)
    if not d.exists() and not table.exists():
        return None
    if not d.is_dir() or not table.is_file() or d.is_symlink() or table.is_symlink():
        raise ValueError(f'Incomplete/unsafe paths; preserve and inspect manually: {d}')
    allowed = {'launch_config.yaml', 'source_fingerprint.json', 'control_reference.json',
               'launch_manifest.json', 'console.log', 'config_snapshot.yaml',
               'run_metadata.json', 'data_split_manifest.json'}
    if any(p.name not in allowed or not p.is_file() or p.is_symlink() for p in d.iterdir()):
        raise ValueError(f'Completed, trained or unexpected artifacts present; refusing: {d}')
    c = study.config(variant, dataset, pairs_root)
    if yaml.safe_load((d / 'launch_config.yaml').read_text()) != c:
        raise ValueError('Launch configuration differs from this exact study')
    manifest = study.diagnostics.read_json(d / 'launch_manifest.json')
    if (manifest.get('version') != study.VERSION or manifest.get('variant') != variant
            or manifest.get('dataset') != dataset
            or manifest.get('source', {}).get('sha256') != study.training.SOURCE_SHA
            or manifest.get('config_sha256') != study.file_digest(d / 'launch_config.yaml')
            or study.diagnostics.read_json(d / 'source_fingerprint.json').get('sha256') != study.training.SOURCE_SHA):
        raise ValueError('Launch/source identity mismatch')
    log = (d / 'console.log').read_text()
    if not all(x in log for x in ('FrozenCLIPTextEncoder', 'Failed to download weights',
                                 'open_clip_pytorch_model.bin', 'timm/vit_large_patch14_clip_224.openai')):
        raise ValueError(f'Not a proven frozen-text bootstrap download failure: {d}')
    if any(x in log for x in ('Epoch [', 'Epoch 1:', '[Selection:', 'Evaluating the selected')):
        raise ValueError('Training/selection evidence present; refusing initialization recovery')
    with table.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if (not rows or rows[0].get('event') != 'run_start'
            or any(r.get('event') not in ('run_start', 'data_split')
                   or float(r.get('epoch', -1)) != 0
                   or r.get('run_id') != c['run_id'] for r in rows)):
        raise ValueError('CSV contains training or unrecognized records')
    metadata = study.diagnostics.read_json(d / 'run_metadata.json')
    if (metadata.get('checkpoint', {}).get('sha256') != study.training.SOURCE_SHA
            or metadata.get('checkpoint_verified_after_load') is not False
            or 'optimizer_initialization' in metadata):
        raise ValueError('Loaded-model/optimizer evidence or wrong source; preserve manually')
    return dict(variant=variant, directory=str(d), csv=str(table),
                files_sha256={p.name: study.file_digest(p) for p in d.iterdir()},
                csv_sha256=study.file_digest(table), reason='original_frozen_text_bootstrap_download_failed_before_epoch_1')


def recover(variants, pairs_root, execute=False):
    require_idle()
    records = [r for v in variants if (r := inspect(v, pairs_root)) is not None]
    # Resolve the exact original weight BEFORE moving either failure directory.
    cache = study.check_text_cache(study.config('stats', 'aigciqa2023', pairs_root))
    result = dict(version='semantic_repair_init_recovery_v1', training_started=False,
                  execute=execute, original_clip_cache=cache, failures=records)
    if execute and records:
        require_idle()
        # Recheck both cases before any mutation.
        if [inspect(r['variant'], pairs_root) for r in records] != records:
            raise RuntimeError('Artifacts changed during preflight; nothing moved')
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_' + uuid.uuid4().hex[:8]
        logroot = study.ROOT / 'run_logs'; logroot.mkdir(exist_ok=True)
        journal = logroot / f'semantic_repair_init_recovery_{stamp}.json'
        for r in records:
            r['preserved_directory'] = r['directory'] + '.failed_init_' + stamp
            r['preserved_csv'] = r['csv'] + '.failed_init_' + stamp
        study.write_json(journal, result)
        for r in records:
            for old, new in ((r['directory'], r['preserved_directory']), (r['csv'], r['preserved_csv'])):
                if Path(new).exists():
                    raise FileExistsError(new)
                Path(old).rename(new)
                print('Preserved:', new)
        print('Recovery record:', journal)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=(*study.VARIANTS, 'all'), default='all')
    parser.add_argument('--pairs-root', type=Path, default=study.DEFAULT_PAIRS)
    parser.add_argument('--execute', action='store_true', help='Rename proven initialization failures; never train/delete')
    args = parser.parse_args(); os.chdir(study.ROOT)
    recover(study.VARIANTS if args.variant == 'all' else (args.variant,), args.pairs_root, args.execute)


if __name__ == '__main__':
    main()
