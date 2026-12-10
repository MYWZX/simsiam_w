"""Matched GLA gate modes in fresh 60-epoch pretraining and 60-epoch downstream."""
import json
from pathlib import Path
import sys
import yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_main_region_60 import make_runner as sixty_runner
from scripts.run_align_tuning import verify_selection_records
from utils.alignment_gate_inputs import PRETRAIN_PROTOCOL, SIGNATURE, MODES
from scripts.run_align_gate_inputs import VARIANTS, DIMS, INPUTS


def make_runner():
    r = sixty_runner();r.VERSION = PRETRAIN_PROTOCOL;r.ARMS = tuple(VARIANTS);r.GPU = 1
    r.CONFIG = Path('configs/gla_gate_pretrain60');r.PROTOCOL_DOC = 'docs/gla_gate_pretrain60.md'
    r.PACK_NOTE = 'Original GLA already scores Clean View. Two matched gate modes now train in fresh main pretraining, then original-path downstream; complete representation transfer, matching projections/heads/gate reset. 60 epochs each, no extra warmup. Historical 19-epoch-source results are not equal pretraining-budget controls.'
    old_budget = r.original_budget
    r.original_budget = lambda: dict(old_budget(), note=r.PACK_NOTE)
    template = sixty_runner();template.VERSION = PRETRAIN_PROTOCOL

    def expected_config(arm, stage):
        if arm not in VARIANTS or stage not in r.STAGES:raise ValueError('Unknown GLA gate arm/stage')
        if stage == 'pretrain':
            c = template.expected_config('control', stage)
        else:
            c = yaml.safe_load((r.ROOT/f'configs/current_tuning_reference/{stage}.yaml').read_text())
            c['train'].update(record_split_manifest=True, record_optimizer_initialization=True)
            c['train']['pretrained_checkpoint'] = f'outputs/richhf18k_{PRETRAIN_PROTOCOL}_{arm}_seed42/best_component_anchor_pretrain.pth'
        c['model']['align_gate'].update(input_mode=VARIANTS[arm], pretrain_protocol=PRETRAIN_PROTOCOL)
        name = f'richhf18k_{PRETRAIN_PROTOCOL}_{arm}_seed42' if stage == 'pretrain' else f'{stage}_{PRETRAIN_PROTOCOL}_{arm}_train42_split42'
        c.update(run_id=name, output_dir='outputs/'+name, results_csv='outputs/'+name+'.csv')
        return c
    r.expected_config = expected_config
    original_pretrain = r.pretrain_artifacts

    def pretrain_artifacts(arm):
        import torch
        fp = original_pretrain(arm)
        d, table = r.paths(arm, 'pretrain')
        init = r.base.read_json(d/'main_pretraining_initialization.json')
        gate = init.get('gla_gate', {})
        if (gate.get('mode') != VARIANTS[arm] or gate.get('input_dim') != DIMS[arm]
                or gate.get('pretrain_protocol') != PRETRAIN_PROTOCOL or gate.get('stage') != 'pretrain'
                or gate.get('initialization') != 'fresh_main_pretraining_gate'
                or gate.get('inputs') != INPUTS[arm]):
            raise ValueError('Missing/wrong GLA main-pretrain initialization')
        owners = {name: group for group in init['optimizer'] for name in group['parameters']}
        for p in gate['parameters']:
            owner = owners.get('iqa.'+p['name'], {})
            if owner.get('name') != 'align_gate' or owner.get('lr') != 1e-5:
                raise ValueError('Pretraining gate missing from original align_gate optimizer group')
        for row in r.rows(table):
            if row['event'] != 'epoch':continue
            m = json.loads(row['metrics_json'])
            if (m.get('train_gla_gate_forward_calls') != r.BATCHES
                    or m.get('train_gla_gate_input_dim') != DIMS[arm]
                    or m.get('train_gla_gate_mode_code') != MODES[VARIANTS[arm]]):
                raise ValueError('GLA gate not executed with intended inputs on every Clean View batch')
        payload = torch.load(fp['checkpoint'], map_location='cpu', weights_only=False)
        state = payload['model'];sig = state.get('iqa.'+SIGNATURE)
        if (not isinstance(sig, torch.Tensor) or sig.dtype != torch.int64 or sig.ndim != 0
                or int(sig) != MODES[VARIANTS[arm]]
                or any(k.startswith(('iqa.align_gate.', 'iqa.align_patch_img_proj.', 'iqa.align_patch_txt_proj.')) for k in state)):
            raise ValueError('Wrong GLA mode signature or leaked reset-only module in compact source')
        fp['gla_gate_mode'] = VARIANTS[arm];fp['gla_gate_signature'] = int(sig)
        fp['transfer_policy'] = 'complete_representation_reset_matching_heads_gate'
        return fp
    r.pretrain_artifacts = pretrain_artifacts

    def downstream_artifacts(arm, ds, fp):
        common = r.downstream_runner()
        common.verify_selection_records = verify_selection_records
        common.verify(arm, ds, None, fp)
        d, table = r.paths(arm, ds)
        meta = r.base.read_json(d/'run_metadata.json')
        record = meta.get('align_gate_initialization', {})
        if (record.get('mode') != VARIANTS[arm] or record.get('signature') != MODES[VARIANTS[arm]]
                or record.get('input_dim') != DIMS[arm] or record.get('stage') != 'downstream'
                or record.get('pretrain_protocol') != PRETRAIN_PROTOCOL
                or record.get('gate_weights_transferred') is not False
                or record.get('initialization') != 'seeded_new_downstream_gate_not_transferred'
                or fp.get('gla_gate_mode') != VARIANTS[arm]):
            raise ValueError('Downstream GLA mode/source/reset policy mismatch')
        rr = r.rows(table)
        if [json.loads(x['metrics_json']) for x in rr if x['event'] == 'align_gate_initialization'] != [record]:
            raise ValueError('Gate initialization event/runtime mismatch')
        from scripts.run_align_40plus20 import verify_lrs, verify_step_budget
        verify_lrs(rr, meta['optimizer_initialization']);verify_step_budget(rr, r.base.read_json(d/'data_split_manifest.json'))
        for row in rr:
            if row['event'] == 'epoch':
                m = json.loads(row['metrics_json'])
                if (m.get('train_train_align_gate_input_dim') != DIMS[arm]
                        or m.get('train_train_align_gate_mode_code') != MODES[VARIANTS[arm]]):
                    raise ValueError('Wrong effective downstream GLA gate')
        for peer_arm in r.ARMS:
            if peer_arm == arm:continue
            peer, _ = r.paths(peer_arm, ds)
            if (peer/'completion_manifest.json').is_file():
                a = r.base.read_json(peer/'data_split_manifest.json');b = r.base.read_json(d/'data_split_manifest.json')
                if any(a[k] != b[k] for k in ('indices', 'dataset_ids_sha256')):raise ValueError('Paired downstream memberships differ')
    r.downstream_artifacts = downstream_artifacts
    return r


if __name__ == '__main__':make_runner().main()
