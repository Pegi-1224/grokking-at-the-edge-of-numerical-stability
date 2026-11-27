import math
import torch
from utils import softmax_cross_entropy
from sc_experiment.interventions import detect_zero_gradients_fp32


def _logit_gradient(logits, targets, dtype):
    # Isolated graph: never updates model parameters.
    with torch.enable_grad():
        z = logits.detach().to(torch.float32).clone().requires_grad_(True)
        loss = softmax_cross_entropy(z, targets, dtype=dtype)
        gradient = torch.autograd.grad(loss, z)[0]
    return gradient.detach().to(torch.float64)


def _collapse_rate(logits, dtype):
    # Matches the rounding test in the original logger.py.
    with torch.no_grad():
        z = logits.detach().to(dtype)
        shifted = z - z.amax(dim=1, keepdim=True)
        sum_exp = torch.exp(shifted).sum(dim=1)
        return (sum_exp == 1).float().mean().item()


def compute_diagnostics(logits, targets):
    """Return scalar diagnostics for the current model output."""
    if logits.ndim != 2 or targets.ndim != 1:
        raise ValueError("Expected logits [N, classes] and targets [N].")
    if logits.shape[0] != targets.shape[0]:
        raise ValueError("Mismatched number of examples.")
    if logits.dtype != torch.float32:
        raise ValueError("This experiment assumes float32 model logits.")

    g32 = _logit_gradient(logits, targets, torch.float32)
    g64 = _logit_gradient(logits, targets, torch.float64)

    # Use the SAME detection rule as the actual FP64M intervention.
    mask = detect_zero_gradients_fp32(logits, targets)
    mask_matrix = torch.zeros_like(g64, dtype=torch.bool)
    mask_matrix.scatter_(1, targets.long()[:, None], mask[:, None])

    g64m = g64.masked_fill(mask_matrix, 0.0)
    removed_nonzero = mask & (g64.gather(1, targets.long()[:, None]).squeeze(1) != 0)

    # Both g32 and g64 are calculated using mean CE. The RMS normalization
    def rms_distance(a, b):
        return ((a - b).square().sum() / a.shape[0]).sqrt().item()

    return {
        "d32": rms_distance(g32, g64),
        "dm": rms_distance(g64m, g64),
        "d_remaining": rms_distance(g32, g64m),
        "mask_rate": mask.float().mean().item(),
        "effective_mask_rate": removed_nonzero.float().mean().item(),
        "sc32_rate": _collapse_rate(logits, torch.float32),
        "sc64_rate": _collapse_rate(logits, torch.float64),
    }