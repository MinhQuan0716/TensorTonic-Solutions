import torch

def patch_embed(image: torch.Tensor, patch_size: int,
                W_proj: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """
    Returns patch embeddings with shape (B, N, D) and the dtype of image.
    """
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
    print(n.shape)
    z = n @ W_proj + bias
    return z