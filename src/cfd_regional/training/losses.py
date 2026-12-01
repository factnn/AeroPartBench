"""Area-weighted pressure guidance on a selected surface component."""

import torch


def regional_pressure_loss(predicted_cp, reference_cp, cell_area, region_mask, *, valid_mask=None):
    """Mean regional pressure RMSE divided by whole-surface reference pressure RMS.

    Inputs are tensors of shape [cells] or [vehicles, cells] on one device.
    Pressure is expressed as the coefficient Cp. Masks are boolean. Use
    ``valid_mask`` for padding or deliberately excluded cells. Cells with
    nonpositive or nonfinite area are excluded. Each vehicle in the batch must
    contain at least one valid cell in the selected region.
    """
    shape = predicted_cp.shape
    if predicted_cp.ndim not in (1, 2) or predicted_cp.numel() == 0:
        raise ValueError("Pressure tensors must have shape [cells] or [vehicles, cells].")
    if any(tensor.shape != shape for tensor in (reference_cp, cell_area, region_mask)):
        raise ValueError("Pressure, cell area and region mask must have identical shapes.")
    if not (predicted_cp.is_floating_point() and reference_cp.is_floating_point()):
        raise ValueError("Pressure coefficients must be floating point.")
    if region_mask.dtype != torch.bool:
        raise ValueError("region_mask must be a boolean tensor.")
    if valid_mask is not None and (valid_mask.shape != shape or valid_mask.dtype != torch.bool):
        raise ValueError("valid_mask must be a boolean tensor with the pressure shape.")

    dtype = torch.promote_types(torch.promote_types(predicted_cp.dtype, reference_cp.dtype), cell_area.dtype)
    dtype = torch.promote_types(dtype, torch.float32)
    area = cell_area.to(dtype)
    valid = torch.isfinite(area) & (area > 0)
    if valid_mask is not None:
        valid = valid & valid_mask
    region = valid & region_mask
    surface_area = torch.where(valid, area, 0.0)
    regional_area = torch.where(region, area, 0.0)
    regional_mass = regional_area.sum(dim=-1)
    if (regional_mass <= 0).any():
        raise ValueError("Every vehicle must contain a valid cell in the selected region.")

    reference_cp = reference_cp.to(dtype)
    reference = torch.where(valid, reference_cp, 0.0)
    error = torch.where(region, predicted_cp.to(dtype) - reference_cp, 0.0)
    reference_mean_square = (surface_area * reference.square()).sum(dim=-1) / surface_area.sum(dim=-1)
    regional_mean_error = (regional_area * error.square()).sum(dim=-1) / regional_mass
    return (torch.sqrt(regional_mean_error + 1e-12) / torch.sqrt(reference_mean_square + 1e-12)).mean()
