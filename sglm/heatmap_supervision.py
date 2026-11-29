"""Training-only soft heatmap targets. Original inference modules stay unchanged."""
import hashlib
import numpy as np
import torch
import torch.nn.functional as F
from .model import sample_windows
from .local_interaction import fixed_supervision
from .window_oracle import support_hits, mask_valid_at


@torch.no_grad()
def sample_packet(output, index, source, centers, masks, matrix):
    """Frozen tokens/candidates and nominal labels; never used by inference."""
    optical_mask, sar_mask = masks
    q, _, source_valid = sample_windows(output['optical_fine'][index:index+1].float(), source.float(), 0, optical_mask[index:index+1])
    k, delta, valid = sample_windows(output['sar_fine'][index:index+1].float(), centers.float(), 3, sar_mask[index:index+1])
    truth, visible, coordinate = fixed_supervision(source, centers, matrix, sar_mask[index], optical_mask[index])
    safe = valid.any(-1) & source_valid[:, 0]
    positions = centers[:, None].float() + 2 * delta[None]
    hit = support_hits(truth.cpu().numpy(), positions.cpu().numpy(), valid.cpu().numpy(), source_valid[:, 0].cpu().numpy(),
                       mask_valid_at(truth, sar_mask[index]))
    distribution = torch.as_tensor(hit, device=source.device) & safe
    return dict(q=q[:, 0].detach(), k=k.detach(), delta=delta, valid=valid, safe=safe, centers=centers,
                positions=positions, source=source, truth=truth, visible=visible, coordinate=coordinate & safe,
                distribution=distribution)


def read_packet(local, packet):
    """Same math/shapes as original LocalCorrelation, plus training log probability."""
    q = F.normalize(local.project(packet['q']).float(), dim=-1)
    k = F.normalize(local.project(packet['k']).float(), dim=-1)
    logits = (q[:, None] * k).sum(-1) / local.log_temperature.exp().clamp(.02, .5)
    fallback = packet['valid'].clone()
    fallback[~packet['safe'], fallback.shape[1] // 2] = True
    logits = logits.masked_fill(~fallback, -torch.inf)
    heatmap = logits.softmax(-1)
    return dict(target=packet['centers'] + 2 * (heatmap @ packet['delta']), heatmap=heatmap,
                log_probability=logits.log_softmax(-1), valid=packet['safe'])


@torch.no_grad()
def soft_target(positions, truth, valid, supervised, sigma_px):
    """Continuous Gaussian, conditional on original valid grid. No edge clamping."""
    if sigma_px <= 0:
        raise ValueError('Positive sigma required')
    if (supervised & ~valid.any(-1)).any():
        raise ValueError('Supervised window has no valid support')
    target = torch.zeros(valid.shape, device=positions.device, dtype=torch.float32)
    if supervised.any():
        logits = -(positions[supervised].float() - truth[supervised, None].float()).square().sum(-1) / (2 * sigma_px**2)
        target[supervised] = logits.masked_fill(~valid[supervised], -torch.inf).softmax(-1)
    return target


def packet_losses(prediction, packet, sigma_px):
    target = soft_target(packet['positions'], packet['truth'], packet['valid'], packet['distribution'], sigma_px)
    zero = prediction['target'].sum() * 0
    coordinate = F.smooth_l1_loss(prediction['target'][packet['coordinate']].float(), packet['truth'][packet['coordinate']].float()) if packet['coordinate'].any() else zero
    if packet['distribution'].any():
        q = target[packet['distribution']]
        logp = prediction['log_probability'][packet['distribution']]
        # Never form 0*(-inf): invalid positions carry exactly zero label mass.
        logp = torch.where(q > 0, logp, torch.zeros_like(logp))
        kl = (q * (q.clamp_min(torch.finfo(q.dtype).tiny).log() - logp)).sum(-1).mean()
    else:
        kl = zero
    return coordinate, kl, target


def frozen_digest(model):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if not name.startswith('local.'):
            h.update(name.encode()); h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def gradient_norm(loss, parameters):
    gradients = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    return float(sum(g.float().square().sum() for g in gradients if g is not None).sqrt())


def packet_statistics(packet, prediction, target):
    """Train-only audit, no candidate decisions based on these quantities."""
    with torch.no_grad():
        hit = packet['distribution']; count = int(hit.sum())
        if not count:
            return dict(count=0, error_sum=0., mass_sum=0., peak_error_sum=0., entropy_sum=0.)
        p = prediction['heatmap'][hit].float(); positions = packet['positions'][hit]; truth = packet['truth'][hit]
        valid = packet['valid'][hit]; n, width = p.shape; side = int(width**.5)
        distance = (positions - truth[:, None]).square().sum(-1).masked_fill(~valid, torch.inf)
        nearest = distance.argmin(-1); locations = torch.arange(width, device=p.device)
        neighborhood = valid & ((locations[None] // side - nearest[:, None] // side).abs() <= 1) & ((locations[None] % side - nearest[:, None] % side).abs() <= 1)
        peak = p.masked_fill(~valid, -torch.inf).argmax(-1)
        entropy = -(p * p.clamp_min(1e-30).log()).sum(-1) / valid.sum(-1).clamp_min(2).float().log()
        return dict(count=count, error_sum=float(torch.linalg.vector_norm(prediction['target'][hit] - truth, dim=-1).sum()),
                    mass_sum=float((p * neighborhood).sum()), peak_error_sum=float(torch.linalg.vector_norm(positions[torch.arange(n, device=p.device), peak] - truth, dim=-1).sum()),
                    entropy_sum=float(entropy.sum()))
