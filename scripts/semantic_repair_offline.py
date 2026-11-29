"""Resolve the original CLIP bootstrap offline, without constructing a model."""
import os
from pathlib import Path


def check_text_cache(config):
    # Must be set before importing huggingface_hub (its constants are cached).
    os.environ['HF_HUB_OFFLINE'] = '1'
    from huggingface_hub import constants
    if not constants.HF_HUB_OFFLINE:
        raise RuntimeError('Restart this command with HF_HUB_OFFLINE=1 before Python starts')
    from open_clip.pretrained import get_pretrained_cfg, download_pretrained_from_hf
    from utils.refit_protocol import file_digest
    text = config['model']['text_encoder']
    model = text.get('clip_model_name', 'ViT-B-16')
    tag = text.get('clip_pretrained', 'openai')
    spec = get_pretrained_cfg(model, tag)
    hub = spec.get('hf_hub', '')
    if not hub:
        raise ValueError(f'No exact HF cache specification for {model}/{tag}; no alternate source permitted')
    repo, filename = os.path.split(hub)
    try:
        path = Path(download_pretrained_from_hf(repo, filename=filename or None))
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
    except Exception as error:
        raise RuntimeError(
            f'Original CLIP cache unavailable offline: {model}/{tag}, {repo}/'
            f'{filename or "open_clip_pytorch_model.bin"}. Restore/download this exact original '
            'weight into the current user HF cache first. No training started; no random or project-weight fallback.'
        ) from error
    return dict(model=model, pretrained=tag, hf_repo=repo, path=str(path), sha256=file_digest(path))
