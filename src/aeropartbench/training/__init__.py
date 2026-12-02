"""Differentiable training objectives for PyTorch aerodynamic predictors."""

from .losses import regional_pressure_loss

__all__ = ["regional_pressure_loss"]
