import torch
def bn(z,gamma = 1.0,beta = 0.0, eps = 1e-5):
    mu = z.mean(dim = 0, keepdim = True) 
    var = z.var(dim = 0, keepdim = True, unbiased = False)
    z_hat = torch.where(
         var == 0,
         torch.zeros_like(z),
         (z - mu) / torch.sqrt(var + eps),
     )
    return gamma * z_hat + beta
def resnet_forward(
    x: torch.Tensor,
    conv1: torch.Tensor,
    W1_b1: torch.Tensor,
    W2_b1: torch.Tensor,
    W1_b2: torch.Tensor,
    W2_b2: torch.Tensor,
    Ws_b2: torch.Tensor,
    fc: torch.Tensor,
) -> torch.Tensor:
    """
    Returns the logits with shape (B, C) and the dtype of x.
    """
    h_0 = torch.relu(bn(x @ conv1))
    
    # First neural network
    h_1 = bn(h_0 @ W1_b1)
    h_1 = torch.relu(h_1)
    h_1 = h_1 @ W2_b1
    h_1 = bn(h_1)
    h_1 = torch.relu(h_1 + h_0)
    
    #Second neural network:
    h_2 = bn(h_1 @ W1_b2)
    h_2 = torch.relu(h_2)
    h_2 = h_2 @ W2_b2
    h_2 = bn(h_2)
    h_2 = torch.relu(h_2 + bn(h_1 @ Ws_b2))
    
    #Calculate logits
    logits = h_2 @ fc
    return logits
