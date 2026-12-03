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