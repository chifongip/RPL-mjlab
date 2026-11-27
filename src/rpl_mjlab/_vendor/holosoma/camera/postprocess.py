"""Pinned Holosoma camera processing and inverse intrinsics."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import warp as wp


def resize_depth(
    depth: torch.Tensor,
    size: tuple[int, int],
    mode: str = "bicubic",
    antialias: bool = True,
) -> torch.Tensor:
    """Resize ``(N, C, H, W)`` depth images to ``size = (h, w)``.

    Equivalent to ``torchvision.transforms.Resize(size, interpolation=mode)``
    applied to a float tensor (torchvision >= 0.17 defaults to
    ``antialias=True`` for tensors), which is what FAR-FALCON-Terrains uses.
    """
    align_corners = False if mode in ("linear", "bilinear", "bicubic", "trilinear") else None
    return F.interpolate(
        depth,
        size=size,
        mode=mode,
        align_corners=align_corners,
        antialias=antialias and mode in ("bilinear", "bicubic"),
    )


class DepthProcessing:
    """The published post-processing methods used by the RPL preset."""

    def _rebuild_K_inv_array(self) -> None:  # noqa: N802
        """Vectorised K_inv computation from the current ``_fov_rad`` tensor."""
        W, H = float(self.ray_width), float(self.ray_height)
        u_0, v_0 = W / 2.0, H / 2.0

        fov_half = self._fov_rad / 2.0
        tan_half = torch.tan(fov_half)
        alpha_u = u_0 / tan_half
        f = (W / 2.0) / tan_half
        vfov = 2.0 * torch.atan(H / (2.0 * f))
        alpha_v = v_0 / torch.tan(vfov / 2.0)

        N, S = self._fov_rad.shape
        K = torch.zeros(N, S, 4, 4, device=self.device, dtype=torch.float32)
        K[..., 0, 0] = alpha_u
        K[..., 0, 2] = u_0
        K[..., 1, 1] = alpha_v
        K[..., 1, 2] = v_0
        K[..., 2, 2] = 1.0
        K[..., 3, 3] = 1.0

        K_inv = torch.linalg.inv(K)  # (N, S, 4, 4)
        self._K_inv_array = K_inv.reshape(N, S, 16).contiguous()
        self._wp_K_inv_array = wp.from_torch(self._K_inv_array, dtype=wp.float32)

    def _update_processed(self) -> None:
        """Clip -> resize the captured frame and push it into the delay buffer."""
        frame = self.depth_buffer.clamp(self.props.near_clip, self.props.far_clip)
        if self._use_resize:
            frame = resize_depth(
                frame, (self.out_height, self.out_width), mode=self._resize_mode, antialias=self._resize_antialias
            )
        self.processed_buffer[:] = frame
        if self._use_delay:
            # Shift older frames towards higher indices; index 0 is the latest.
            self.delay_buffer[:, 1:] = self.delay_buffer[:, :-1].clone()
            self.delay_buffer[:, 0] = frame

    def _apply_noise(self) -> None:
        std_mul = self.noise_cfg.get("std_multiplier", 0.01)
        dropout_prob = self.noise_cfg.get("dropout_prob", 0.01)
        dropout_val = self.noise_cfg.get("dropout_value", 0.0)

        self.depth_buffer[:] = torch.normal(
            mean=self.depth_buffer,
            std=std_mul * self.depth_buffer.abs(),
        )
        drop_mask = torch.bernoulli(torch.full_like(self.depth_buffer, dropout_prob)).bool()
        self.depth_buffer[drop_mask] = dropout_val

    def _setup_occlusion(self) -> None:
        box = list(self.occlusion_cfg.get("box", [0, 0, 0, 0]))
        diff = int(self.occlusion_cfg.get("diff", 20))
        x_scale = self.ray_width / float(self.props.width)
        y_scale = self.ray_height / float(self.props.height)
        self._occl_x1 = max(0, min(self.ray_width, round(box[0] * x_scale)))
        self._occl_x2 = max(0, min(self.ray_width, round(box[1] * x_scale)))
        self._occl_y1 = max(0, min(self.ray_height, round(box[2] * y_scale)))
        self._occl_y2 = max(0, min(self.ray_height, round(box[3] * y_scale)))
        self._occl_diff_x = round(diff * x_scale)

        mask_list = list(self.occlusion_cfg.get("mask", []))
        type_names = list(getattr(self._terrain_state, "terrain_type_names", []))
        num_terrain_types = max(1, len(type_names))
        all_idx = set(range(num_terrain_types))
        occluded_idx = sorted(i for i in mask_list if 0 <= i < num_terrain_types)
        unoccluded_idx = sorted(all_idx - set(occluded_idx))
        self._occl_occluded_idx = torch.tensor(
            occluded_idx,
            dtype=torch.long,
            device=self.device,
        )
        self._occl_unoccluded_idx = torch.tensor(
            unoccluded_idx,
            dtype=torch.long,
            device=self.device,
        )

    def _apply_random_depth_occlusion(self) -> None:
        depth = self.depth_buffer
        N, S, H, W = depth.shape
        device = depth.device

        terrain_idx = getattr(self._terrain_state, "terrain_type_idx", None)
        if terrain_idx is None:
            terrain_idx = torch.zeros(N, dtype=torch.long, device=device)
        else:
            terrain_idx = terrain_idx.to(device=device, dtype=torch.long)

        prob = float(self.occlusion_cfg.get("prob", 0.0))
        bias = float(self.occlusion_cfg.get("terrain_bias", 0.0))
        p_none_base = float(self.occlusion_cfg.get("p_none", 0.1))
        p_small_base = float(self.occlusion_cfg.get("p_small", 0.45))
        p_large_base = float(self.occlusion_cfg.get("p_large", 0.45))

        p_none = torch.full((N,), p_none_base, device=device)
        p_small = torch.full((N,), p_small_base, device=device)
        p_large = torch.full((N,), p_large_base, device=device)

        if self._occl_occluded_idx.numel() > 0:
            occluded_mask = torch.isin(terrain_idx, self._occl_occluded_idx)
            p_small[occluded_mask] -= bias
            p_large[occluded_mask] += bias
        if self._occl_unoccluded_idx.numel() > 0:
            unoccluded_mask = torch.isin(terrain_idx, self._occl_unoccluded_idx)
            p_small[unoccluded_mask] += bias
            p_large[unoccluded_mask] -= bias

        rand_vals = torch.rand(N, device=device)
        mode_small = (rand_vals >= p_none) & (rand_vals < p_none + p_small)
        mode_large = rand_vals >= (p_none + p_small)
        apply_occlusion = torch.rand(N, device=device) < prob

        x1, x2, y1, y2 = self._occl_x1, self._occl_x2, self._occl_y1, self._occl_y2
        # FALCON draws one (N, 1, H, W) image shared by all cameras of an env.
        img_s = 1 if self.occlusion_cfg.get("share_across_cameras", False) else S
        random_depth = self.props.near_clip + (self.props.far_clip - self.props.near_clip) * torch.rand(
            N, img_s, H, W, device=device
        )

        large_flags = mode_large & apply_occlusion
        if large_flags.any():
            if y1 > 0:
                depth[large_flags, :, :y1, :] = random_depth[large_flags, :, :y1, :]
            if y2 > 0:
                depth[large_flags, :, H - y2 : H, :] = random_depth[large_flags, :, H - y2 : H, :]
            if x1 > 0:
                depth[large_flags, :, :, :x1] = random_depth[large_flags, :, :, :x1]
            if x2 > 0:
                depth[large_flags, :, :, W - x2 : W] = random_depth[large_flags, :, :, W - x2 : W]

        small_flags = mode_small & apply_occlusion
        if small_flags.any():
            x1_small = max(0, x1 - self._occl_diff_x)
            x2_small = max(0, x2 - self._occl_diff_x)
            if x1_small > 0:
                depth[small_flags, :, :, :x1_small] = random_depth[small_flags, :, :, :x1_small]
            if x2_small > 0:
                depth[small_flags, :, :, W - x2_small : W] = random_depth[small_flags, :, :, W - x2_small : W]
