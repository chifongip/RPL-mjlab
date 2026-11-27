"""Released per-terrain DAgger loss reduction."""

import torch


def compute_per_terrain_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    terrain_idx: torch.Tensor,
    loss_type: str,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[int, float]]:
    """Compute per-terrain loss breakdown plus an overall scalar loss."""
    error = predictions - targets
    tid = terrain_idx.squeeze(-1).long()

    domain_ids, inverse, counts = torch.unique(tid, sorted=True, return_inverse=True, return_counts=True)
    terrain_losses: dict[int, float] = {}
    for terrain_id in domain_ids:
        mask = tid == terrain_id
        terr_pred = predictions[mask]
        terr_tgt = targets[mask]
        terr_err = error[mask]
        if loss_type == "l1_norm":
            tl = terr_err.abs().sum(dim=-1).mean()
        elif loss_type == "l2_norm":
            tl = torch.sqrt((terr_err**2).sum(dim=-1)).mean()
        elif loss_type in ("mse", "mse_domain"):
            tl = (terr_err**2).mean()
        elif loss_type == "mae":
            tl = terr_err.abs().mean()
        elif loss_type == "bce":
            tl = torch.nn.functional.binary_cross_entropy_with_logits(terr_pred, terr_tgt)
        else:
            raise ValueError(f"Unsupported loss type: {loss_type}")
        terrain_losses[terrain_id.item()] = tl.item()

    if loss_type == "l1_norm":
        overall = error.abs().sum(dim=-1).mean()
    elif loss_type == "l2_norm":
        overall = torch.sqrt((error**2).sum(dim=-1)).mean()
    elif loss_type == "mse":
        overall = (error**2).mean()
    elif loss_type == "mae":
        overall = error.abs().mean()
    elif loss_type == "bce":
        overall = torch.nn.functional.binary_cross_entropy_with_logits(predictions, targets)
    elif loss_type == "mse_domain":
        per_sample = (error**2).mean(dim=1)
        k = domain_ids.numel()
        sums = torch.zeros(k, device=per_sample.device, dtype=per_sample.dtype)
        sums.scatter_add_(0, inverse, per_sample)
        domain_means = sums / (counts.to(per_sample.dtype) + eps)
        overall = domain_means.mean()
    else:
        raise ValueError(f"Unsupported loss type: {loss_type}")

    return overall, terrain_losses
