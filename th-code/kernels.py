"""
kernels.py -- NNGP kernels and activation functions for the one-hidden-layer theory.

The kernels follow the conventions of deepbays.kernels (kernel(cxx, cxy, cyy) acting on the entries of
C = X X^T / (l0 N0)):
    erf  : K = (2/pi) arcsin( 2 C_xy / sqrt((1 + 2 C_xx)(1 + 2 C_yy)) )
    relu : K = sqrt(C_xx C_yy) / (2 pi) * ( sin(theta) + (pi - theta) cos(theta) ),  cos(theta) = C_xy / sqrt(C_xx C_yy)
           (arc-cosine kernel of order one: the non-centred second moment <phi phi> under the prior).
The activations are returned as torch functions together with their first and second derivative, which the
condensed sector needs (Hebbian rule and curvature of the reward).
"""
import math

import numpy as np
import torch


# ------------------------------------------------------------------------------------------------------------
# kernels (numpy)
# ------------------------------------------------------------------------------------------------------------
def kernel_erf(cxx, cxy, cyy):
    arg = (2 * cxy) / np.sqrt((1 + 2 * cxx) * (1 + 2 * cyy))
    return (2 / np.pi) * np.arcsin(np.clip(arg, -1.0, 1.0))


def kernel_relu(cxx, cxy, cyy):
    u = np.clip(cxy / np.sqrt(cxx * cyy), -1.0, 1.0)
    kappa = (1 / (2 * np.pi)) * (u * (np.pi - np.arccos(u)) + np.sqrt(1 - u ** 2))
    return np.sqrt(cxx * cyy) * kappa


def kernel_linear(cxx, cxy, cyy):
    return cxy + 0.0 * (cxx + cyy)


def get_kernel(act):
    return {"erf": kernel_erf, "relu": kernel_relu, "linear": kernel_linear}[act]


def computeKmatrix(C, kernel):
    """K from the matrix C (as deepbays.kernels.computeKmatrix)."""
    diagonal = np.diag(C)
    return kernel(diagonal[:, None], C, diagonal[None, :])


def computeKmatrix_inplace(C, kernel, chunk=1024):
    """Same as computeKmatrix, but C is overwritten row block by row block (no second P x P array)."""
    diagonal = np.diag(C).copy()
    for i0 in range(0, C.shape[0], chunk):
        i1 = min(i0 + chunk, C.shape[0])
        C[i0:i1] = kernel(diagonal[i0:i1, None], C[i0:i1], diagonal[None, :])
    return C


# ------------------------------------------------------------------------------------------------------------
# activations (torch): sigma, sigma', sigma'', and whether sigma is odd
# ------------------------------------------------------------------------------------------------------------
_C1 = 2.0 / math.sqrt(math.pi)


def get_activation(act):
    """Returns (sigma, dsigma, d2sigma, is_odd)."""
    if act == "erf":
        return (torch.erf,
                lambda h: _C1 * torch.exp(-h * h),
                lambda h: -2.0 * _C1 * h * torch.exp(-h * h),
                True)
    if act == "relu":
        return (torch.relu,
                lambda h: (h > 0).to(h.dtype),
                lambda h: torch.zeros_like(h),
                False)
    if act == "linear":
        return (lambda h: h,
                lambda h: torch.ones_like(h),
                lambda h: torch.zeros_like(h),
                True)
    raise ValueError(f"activation {act} not implemented (erf, relu, linear)")
