import torch
from utils import softmax_cross_entropy

def detect_zero_gradients_fp32(logits, labels):
    """
    Return boolean mask of shape(batch_size)
    True: if correct class gradient is zero(under fp32)
    """
    fp32_logits = (logits.detach().to(torch.float32)).requires_grad_(True)
    loss = softmax_cross_entropy(fp32_logits, labels, dtype=torch.float32)
    grad = torch.autograd.grad(loss, fp32_logits)[0]
    correct_grad = grad.gather(1, labels.long().view(-1, 1)).squeeze(1)
    return correct_grad == 0

def apply_fp64m(logits, labels):
    """
    Apply fp64m intervention to logits
    return:
        logits: original 
        zero_grad_mask: boolean mask of shape(batch_size)
    """
    zero_grad_mask = detect_zero_gradients_fp32(logits, labels)
    gradient_mask = torch.ones_like(logits)
    rows = torch.where(zero_grad_mask)[0]
    cols = labels[rows].long()
    gradient_mask[rows, cols] = 0.0
    logits.register_hook(lambda grad: grad * gradient_mask)
    return logits, zero_grad_mask

