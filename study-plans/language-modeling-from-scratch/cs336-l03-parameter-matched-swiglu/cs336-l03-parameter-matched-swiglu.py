import torch
import math
def parameter_matched_swiglu(
    x: torch.Tensor, w_g: torch.Tensor, w_v: torch.Tensor,
    w_o: torch.Tensor, base_params: int,
) -> dict:
    """
    Returns output, hidden_width, and parameter_count in a dictionary.
    """
    d = x.shape[-1]
    H = w_g.shape[1]
    raw_h = math.floor(base_params / (3 *d) + 0.5)
    h = min(H, max(1, raw_h))
    parameter_count = 3 * d * h
    compute_dtype = x.dtype if x.is_floating_point() else torch.float32
    x_work = x.to(device=x.device, dtype=compute_dtype)
    slice_wg = w_g[:, :h].to(device=x.device, dtype=compute_dtype)
    slice_wv = w_v[:, :h].to(device=x.device, dtype=compute_dtype)
    slice_wo = w_o[:h, :].to(device=x.device, dtype=compute_dtype)
    gate = torch.nn.functional.silu(x @ slice_wg)
    result = (gate  * (x @ slice_wv)) @ slice_wo
    return {"output": result.to(device=x.device, dtype=x.dtype), "hidden_width": h,"parameter_count": parameter_count}
