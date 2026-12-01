import torch
def bn(z, gamma, beta, eps = 1e-5):
    mu = z.mean(dim=0, keepdim=True)
    var = z.var(dim=0, unbiased=False, keepdim=True)
    z_hat = torch.where(
     var == 0,
     torch.zeros_like(z),
     (z - mu) / torch.sqrt(var + eps),
    )
    return gamma * z_hat + beta
def batch_norm_block(
    x: torch.Tensor,
    W1: torch.Tensor,
    W2: torch.Tensor,
    gamma1: torch.Tensor,
    beta1: torch.Tensor,
    gamma2: torch.Tensor,
    beta2: torch.Tensor,
    mode: str,
) -> dict:
    """
    Returns a dictionary with output, a tensor with the shape and dtype of x, and mode, the supplied string.
    """
    if mode == "pre":
       h = bn(x,gamma1,beta1)
       h = torch.relu(h)
       h = h @ W1
       h = bn(h,gamma2,beta2)
       h = torch.relu(h)
       h = h @ W2
       out = h + x
    elif mode == "post":
        h = bn(x @ W1,gamma1,beta1)
        h = torch.relu(h)
        h = h @ W2
        h = bn(h, gamma2,beta2)
        h = h + x
        out = torch.relu(h)
    else:
        raise ValueError(f"Unsupported mode: {mode}")
    return {"output": out.to(dtype=x.dtype), "mode": mode}
