import torch

def neuron_backward(inputs: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, upstream_gradient: torch.Tensor) -> tuple:
    """
    Returns a tuple of tensors: output, input gradients, weight gradients, bias gradient.
    """
    a = torch.sum(weights*inputs)
    a = a + bias
    y = torch.tanh(a)
    chain_rule = upstream_gradient * (1 - torch.square(y))
    weight_gradients = chain_rule * inputs
    input_gradients = chain_rule * weights
    bias_gradients = chain_rule
    return(y,input_gradients,weight_gradients,bias_gradients)
