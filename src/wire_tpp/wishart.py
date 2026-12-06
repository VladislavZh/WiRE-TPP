"""Wishart draws, the parameterization of their mean matrix, and the principal square root
of many small matrices with a stable backward pass."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

CHOLESKY_FLOOR = 0.0001
OMEGA_FLOOR = 1e-4


def stable_cholesky(matrix: Tensor) -> Tensor:
    """Cholesky factor with a deterministic eigenvalue floor against roundoff failures."""
    symmetric = 0.5 * (matrix + matrix.transpose(-1, -2))
    dimension = symmetric.shape[-1]
    scale = symmetric.detach().abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1.0)
    jitter = torch.finfo(symmetric.dtype).eps * 10.0 * dimension * scale
    identity = torch.eye(dimension, device=symmetric.device, dtype=symmetric.dtype)
    regularized = symmetric + jitter * identity
    factor, info = torch.linalg.cholesky_ex(regularized)
    if bool(torch.all(info == 0)):
        return factor
    values, vectors = torch.linalg.eigh(regularized)
    floor = jitter.squeeze(-1)
    stabilized = vectors * values.clamp_min(floor).unsqueeze(-2) @ vectors.transpose(-1, -2)
    stabilized = 0.5 * (stabilized + stabilized.transpose(-1, -2))
    straight_through = regularized + (stabilized - regularized).detach()
    return torch.linalg.cholesky(straight_through)


def sample_wishart(
    mean: Tensor, degrees_of_freedom: Tensor, samples: int, generator: torch.Generator
) -> Tensor:
    """Pathwise Bartlett draws (..., samples, C, C) of W(nu, mean / nu), so E W = mean."""
    dimension = mean.shape[-1]
    offsets = torch.arange(dimension, device=mean.device, dtype=mean.dtype)
    concentration = 0.5 * (degrees_of_freedom[..., None] - offsets)
    concentration = concentration[..., None, :].expand(*mean.shape[:-2], samples, dimension)
    diagonal = (
        (2.0 * torch._standard_gamma(concentration, generator=generator))
        .clamp_min(torch.finfo(mean.dtype).tiny)
        .sqrt()
    )
    gaussian = torch.randn(
        (*mean.shape[:-2], samples, dimension, dimension),
        device=mean.device,
        dtype=mean.dtype,
        generator=generator,
    )
    bartlett = torch.tril(gaussian, diagonal=-1) + torch.diag_embed(diagonal)
    scale_root = stable_cholesky(mean) / degrees_of_freedom.sqrt()[..., None, None]
    draw_root = torch.einsum("...ij,...sjh->...sih", scale_root, bartlett)
    draws = draw_root @ draw_root.transpose(-1, -2)
    return 0.5 * (draws + draws.transpose(-1, -2))


def _inverse_softplus(value: Tensor) -> Tensor:
    return value + torch.log(-torch.expm1(-value))


def _spd_from_raw(raw: Tensor) -> Tensor:
    diagonal = torch.nn.functional.softplus(raw.diagonal(dim1=-2, dim2=-1)) + CHOLESKY_FLOOR
    cholesky = torch.tril(raw, diagonal=-1) + torch.diag_embed(diagonal)
    matrix = cholesky @ cholesky.transpose(-1, -2)
    return 0.5 * (matrix + matrix.transpose(-1, -2))


def _raw_from_spd(matrix: Tensor) -> Tensor:
    cholesky = torch.linalg.cholesky(0.5 * (matrix + matrix.transpose(-1, -2)))
    diagonal = _inverse_softplus(
        (cholesky.diagonal(dim1=-2, dim2=-1) - CHOLESKY_FLOOR).clamp_min(1e-08)
    )
    return torch.tril(cholesky, diagonal=-1) + torch.diag_embed(diagonal)


def omega_from_raw(raw: Tensor) -> Tensor:
    """Positive definite matrices of trace C: a Cholesky map, normalized, with a small floor."""
    matrix = _spd_from_raw(raw)
    dimension = matrix.shape[-1]
    normalized = matrix * (dimension / matrix.diagonal(dim1=-2, dim2=-1).sum(-1))[..., None, None]
    identity = torch.eye(dimension, device=matrix.device, dtype=matrix.dtype)
    return (1 - OMEGA_FLOOR) * normalized + OMEGA_FLOOR * identity


def raw_from_omega(omega: Tensor) -> Tensor:
    """Inverse of omega_from_raw for a matrix of trace C."""
    identity = torch.eye(omega.shape[-1], device=omega.device, dtype=omega.dtype)
    return _raw_from_spd((omega - OMEGA_FLOOR * identity) / (1 - OMEGA_FLOOR))


EIGENVALUE_FLOOR = 1e-10
EIGH_CHUNK = 1 << 15  # cuSOLVER's batched eigensolver rejects 65536 small matrices at once


def small_matmul(a: Tensor, b: Tensor) -> Tensor:
    """a @ b as a sum of C rank-one updates: cuBLAS pads a batch of tiny products to large
    tiles, C fused elementwise kernels do not."""
    columns, rows = a.unbind(-1), b.unbind(-2)
    out = columns[0][..., :, None] * rows[0][..., None, :]
    for column, row in zip(columns[1:], rows[1:]):
        out = torch.addcmul(out, column[..., :, None], row[..., None, :])
    return out


def _conjugate(vectors: Tensor, middle: Tensor) -> Tensor:
    """V M V^T."""
    return small_matmul(small_matmul(vectors, middle), vectors.transpose(-1, -2))


def _loewner_coefficients(values: Tensor, roots: Tensor) -> Tensor:
    """Divided differences of sqrt(max(lambda, floor)), finite at repeated eigenvalues."""
    active = values >= EIGENVALUE_FLOOR
    left_active, right_active = active.unsqueeze(-1), active.unsqueeze(-2)
    root_sums = roots.unsqueeze(-1) + roots.unsqueeze(-2)
    result = torch.where(
        left_active & right_active, root_sums.reciprocal(), torch.zeros_like(root_sums)
    )
    crossing = left_active ^ right_active
    high = torch.maximum(values.unsqueeze(-1), values.unsqueeze(-2))
    low = torch.minimum(values.unsqueeze(-1), values.unsqueeze(-2))
    gaps = torch.where(crossing, high - low, torch.ones_like(high))
    high_root = torch.maximum(roots.unsqueeze(-1), roots.unsqueeze(-2))
    floor_root = values.new_tensor(EIGENVALUE_FLOOR).sqrt()
    mixed = ((high - EIGENVALUE_FLOOR) / gaps) / (high_root + floor_root)
    return torch.where(crossing, mixed, result)


class _PrincipalRoot(torch.autograd.Function):
    """The backward differentiates the matrix function, not its eigenvectors, so it stays
    finite when eigenvalues coincide."""

    @staticmethod
    def forward(context, matrix: Tensor) -> Tensor:
        symmetric = (0.5 * (matrix + matrix.transpose(-1, -2))).reshape(-1, *matrix.shape[-2:])
        pairs = [
            torch.linalg.eigh(symmetric[start : start + EIGH_CHUNK])
            for start in range(0, len(symmetric), EIGH_CHUNK)
        ]
        values = torch.cat([v for v, _ in pairs]).reshape(matrix.shape[:-1])
        vectors = torch.cat([w for _, w in pairs]).reshape(matrix.shape)
        roots = values.clamp_min(EIGENVALUE_FLOOR).sqrt()
        context.save_for_backward(values, vectors, roots)
        return small_matmul(vectors * roots.unsqueeze(-2), vectors.transpose(-1, -2))

    @staticmethod
    @once_differentiable
    def backward(context, gradient: Tensor):
        values, vectors, roots = context.saved_tensors
        rotated = _conjugate(
            vectors.transpose(-1, -2), 0.5 * (gradient + gradient.transpose(-1, -2))
        )
        result = _conjugate(vectors, _loewner_coefficients(values, roots) * rotated)
        return 0.5 * (result + result.transpose(-1, -2))


def principal_root(matrix: Tensor) -> Tensor:
    """Symmetric square root S with S S = W, eigenvalues floored at EIGENVALUE_FLOOR."""
    if not torch.isfinite(matrix).all():
        raise FloatingPointError("nonfinite matrices for the principal root")
    return _PrincipalRoot.apply(matrix)
