import torch

def prepend_class_token(patches: torch.Tensor,
                        cls_token: torch.Tensor) -> torch.Tensor:
    """
    Returns the sequence with shape (B, N + 1, D) and the dtype of patches, with the class token at position zero.
    """
    expanded_token = cls_token.expand(patches.shape[0],-1,-1)
    cat_dim = torch.cat([expanded_token, patches], dim = 1)
    return cat_dim