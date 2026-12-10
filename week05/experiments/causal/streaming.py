"""What makes the encoder streaming: the attention mask and the time convolution (homework, part 1).

Encoder frames are 40 ms. With chunk = C, frame t may only use frames up to the end of its chunk
(and at most `left` frames before the start of the chunk); chunk = 0 is the offline model.
Frame t covers audio [0.04 t, 0.04 t + 0.04) but, because of the subsampling convolutions and the mel window,
needs audio up to 0.04 t + 0.08 s, i.e. 40 ms after its own end.
"""

import torch
import torch.nn.functional as F
from torch import nn


def attention_mask(T: int, chunk: int, left: int, device=None) -> torch.Tensor:
    """[T, T] bool, True = query t may attend to key s."""
    if chunk == 0:
        return torch.ones(T, T, dtype=torch.bool, device=device)
    
    t = torch.arange(T, device=device)
    start = (t // chunk) * chunk
    s = t[None, :]

    return ((s >= (start - left)[:, None]) & (s < (start + chunk)[:, None]))


# def depthwise_conv(x: torch.Tensor, conv: nn.Conv1d, chunk: int) -> torch.Tensor:
#     """Depthwise conv over time, x [B, d, T]. Offline (chunk = 0): symmetric 'same' conv."""
#     k = conv.kernel_size[0]
#     if chunk == 0:
#         return F.conv1d(x, conv.weight, conv.bias, padding=k // 2, groups=conv.groups)
    
#     B, d, T = x.shape
#     r = k // 2
#     if T == 0:
#         return x
    
#     n = (T + chunk - 1) // chunk
#     extra = n * chunk - T
#     windows = F.pad(x, (r, extra)).unfold(2, r + chunk, chunk)
#     windows = windows.permute(0, 2, 1, 3).reshape(B * n, d, r + chunk)
#     windows = F.pad(windows, (0, r))
#     y = F.conv1d(windows, conv.weight, conv.bias, groups=conv.groups)

#     return y.reshape(B, n, d, chunk).permute(0, 2, 1, 3).reshape(B, d, n * chunk)[..., :T]

def depthwise_conv(x, conv, chunk):
    k = conv.kernel_size[0]

    if chunk == 0:
        return F.conv1d(
            x,
            conv.weight,
            conv.bias,
            padding=k // 2,
            groups=conv.groups
        )

    x = F.pad(x, (k - 1, 0))

    return F.conv1d(
        x,
        conv.weight,
        conv.bias,
        groups=conv.groups
    )