from typing import Callable

import torch


def drop_labels(
    labels: torch.Tensor | None,
    num_classes: int,
    drop_prob: float,
    training: bool,
) -> torch.Tensor | None:
    """Randomly replace class labels with null token `num_classes` during training."""
    if labels is None or not training or drop_prob <= 0.0:
        return labels
    drop_mask = torch.rand(labels.shape[0], device=labels.device) < drop_prob
    return torch.where(drop_mask, torch.full_like(labels, num_classes), labels)


def apply_cfg(
    velocity_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor | None], torch.Tensor],
    x_t: torch.Tensor,
    t_tensor: torch.Tensor,
    labels: torch.Tensor | None,
    null_label: int,
    guidance_scale: float = 1.0,
    guidance_interval: tuple[float, float] = (0.0, 1.0),
) -> torch.Tensor:
    """Apply Classifier-Free Guidance on velocity predictions within `guidance_interval`.

    Outside `guidance_interval` (or when guidance_scale <= 1.0 or labels is None),
    runs a single conditional/unconditional forward pass with zero overhead.
    """
    t_val = float(t_tensor[0].item())
    lo, hi = float(guidance_interval[0]), float(guidance_interval[1])
    use_cfg = labels is not None and guidance_scale > 1.0 and (lo <= t_val <= hi)
    if not use_cfg:
        return velocity_fn(x_t, t_tensor, labels)

    null_labels = torch.full_like(labels, null_label)
    x_cat = torch.cat([x_t, x_t], dim=0)
    t_cat = torch.cat([t_tensor, t_tensor], dim=0)
    y_cat = torch.cat([labels, null_labels], dim=0)
    u_cond, u_uncond = velocity_fn(x_cat, t_cat, y_cat).chunk(2, dim=0)
    return u_uncond + guidance_scale * (u_cond - u_uncond)


def make_sample_labels(
    num_images: int,
    num_classes: int,
    device: torch.device | str,
    balanced: bool = True,
    offset: int = 0,
) -> torch.Tensor:
    """Generate class labels for sampling: deterministic cyclic/balanced or uniform random."""
    if balanced:
        return ((torch.arange(num_images, device=device) + offset) % num_classes).long()
    return torch.randint(0, num_classes, (num_images,), device=device, dtype=torch.long)
