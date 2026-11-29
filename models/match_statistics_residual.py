"""Opt-in all-token statistics residual on the existing local alignment logit."""
import torch
from torch import nn
from torch.nn import functional as F

VERSION = 'match_statistics_residual_v1'
STATISTICS = ('mean', 'softmin', 'minimum', 'maximum', 'variance', 'pooled_cosine')


class MatchStatisticsResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, match, mask, evidence, text):
        # Every valid BPE piece participates; no focus/label input exists here.
        x = match.float()
        if x.shape != mask.shape or not bool(mask.any(-1).all()):
            raise ValueError('Matching statistics require nonempty actual content masks')
        count = mask.sum(-1)
        mean = x.masked_fill(~mask, 0).sum(-1) / count
        variance = ((x - mean[:, None]).square().masked_fill(~mask, 0)).sum(-1) / count
        softmin = -.1 * (torch.logsumexp((-x / .1).masked_fill(~mask, -torch.inf), -1) - count.float().log())
        minimum = x.masked_fill(~mask, torch.inf).min(-1).values
        maximum = x.masked_fill(~mask, -torch.inf).max(-1).values
        pooled = F.cosine_similarity(evidence.float(), text.float(), dim=-1)
        stats = torch.stack((mean, softmin, minimum, maximum, variance, pooled), -1)
        if not bool(torch.isfinite(stats).all()):
            raise ValueError('Nonfinite matching statistics')
        delta = .5 * torch.tanh(self.net(stats).squeeze(-1))
        return delta, stats
