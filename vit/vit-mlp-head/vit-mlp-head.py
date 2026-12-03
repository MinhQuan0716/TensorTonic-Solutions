import torch

def classification_head(encoder_output: torch.Tensor,
                        W_head: torch.Tensor) -> torch.Tensor:
    """
    Returns class logits with shape (B, C) and the dtype of encoder_output.
    """
    h = encoder_output[:, 0, :]
    mu = h.mean(dim = -1, keepdim = True)
    var = h.var(dim = -1, keepdim = True, unbiased = False)
    eps = 1e-6
    h_hat = torch.where(
        var == 0,
        torch.zeros_like(h),
        (h - mu) / torch.sqrt(var + eps),
    )
    logits = h_hat @ W_head
    return logits
