import math
import torch
def vit_encoder_block(x: torch.Tensor, num_heads: int,
                      Wq: torch.Tensor, Wk: torch.Tensor, Wv: torch.Tensor,
                      Wo: torch.Tensor, W1: torch.Tensor, W2: torch.Tensor) -> torch.Tensor:
    """
    Returns the output of one pre-normalized ViT encoder block with shape (B, N, D) and the dtype of x.
    """
    normalized = torch.nn.functional.layer_norm(x, (x.shape[-1],), eps=1e-6)
    head_width = x.shape[2] // num_heads
    B,N,D = x.shape
    Q = (normalized @ Wq).reshape(x.shape[0],x.shape[1],num_heads,head_width).transpose(1,2)
    K = (normalized @ Wk).reshape(x.shape[0],x.shape[1],num_heads,head_width).transpose(1,2)
    V = (normalized @ Wv).reshape(x.shape[0],x.shape[1],num_heads,head_width).transpose(1,2)
    A = torch.nn.functional.softmax((Q @ K.transpose(-2,-1))/ math.sqrt(head_width), dim = -1) @ V
    attn_out = A.transpose(1, 2).reshape(B, N, D)
    y = x + attn_out @ Wo
    norm_y = torch.nn.functional.layer_norm(y,(y.shape[-1],),eps = 1e-6)
    hidden = norm_y @ W1
    z = y + torch.nn.functional.gelu(hidden, approximate="tanh") @ W2
    return z
    
def vit_forward(image: torch.Tensor, patch_size: int, num_heads: int,
                W_patch: torch.Tensor, patch_bias: torch.Tensor,
                cls_token: torch.Tensor, pos_embed: torch.Tensor,
                encoder_weights: list, W_head: torch.Tensor) -> torch.Tensor:
    """
    Returns Vision Transformer logits with shape (B, C) and the dtype of image.
    """
    # Split image into patches phase:
    H = image.shape[1]
    W = image.shape[2]
    B = image.shape[0]
    C = image.shape[-1]
    grid_h = H // patch_size
    grid_w = W // patch_size
    n = image[:, :grid_h * patch_size, : grid_w * patch_size, :]
    n = n.reshape(B, grid_h, patch_size ,grid_w, patch_size,C)
    n = n.permute(0,1,3,2,4,5)
    n = n.reshape(B, grid_h * grid_w, patch_size * patch_size * C)
    # Linear Projection of flatten patches
    token = n @ W_patch + patch_bias
    D = token.shape[-1]
    cls = cls_token.reshape(1, 1, D).expand(B, 1, D)
    x = torch.cat([cls, token], dim=1)
    x = x + pos_embed
    #Transformer block:
    for w in encoder_weights:
        x = vit_encoder_block(
        x,
        num_heads,
        w["Wq"],
        w["Wk"],
        w["Wv"],
        w["Wo"],
        w["W1"],
        w["W2"],
    )
    # Classification Head:
    h = x[:, 0, :]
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