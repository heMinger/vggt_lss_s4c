import math

import torch
import torch.nn.functional as F
from torch import profiler

from models.common.model.layers import ssim


def compute_errors_l1ssim(img0, img1, mask=None):
    n, pc, h, w, nv, c = img0.shape
    img1 = img1.expand(img0.shape)
    img0 = img0.permute(0, 1, 4, 5, 2, 3).reshape(-1, c, h, w)
    img1 = img1.permute(0, 1, 4, 5, 2, 3).reshape(-1, c, h, w)
    errors = .85 * torch.mean(ssim(img0, img1, pad_reflection=False, gaussian_average=True, comp_mode=True), dim=1) + .15 * torch.mean(torch.abs(img0 - img1), dim=1)
    errors = errors.view(n, pc, nv, h, w).permute(0, 1, 3, 4, 2).unsqueeze(-1)
    if mask is not None: return errors, mask
    else: return errors


def edge_aware_smoothness(gt_img, depth, mask=None):
    n, pc, h, w = depth.shape
    gt_img = gt_img.permute(0, 1, 4, 5, 2, 3).reshape(-1, 3, h, w)
    depth = 1 / depth.reshape(-1, 1, h, w).clamp(1e-3, 80)
    depth = depth / torch.mean(depth, dim=[2, 3], keepdim=True)

    gt_img = F.interpolate(gt_img, (h, w))

    d_dx = torch.abs(depth[:, :, :, :-1] - depth[:, :, :, 1:])
    d_dy = torch.abs(depth[:, :, :-1, :] - depth[:, :, 1:, :])

    i_dx = torch.mean(torch.abs(gt_img[:, :, :, :-1] - gt_img[:, :, :, 1:]), 1, keepdim=True)
    i_dy = torch.mean(torch.abs(gt_img[:, :, :-1, :] - gt_img[:, :, 1:, :]), 1, keepdim=True)

    d_dx *= torch.exp(-i_dx)
    d_dy *= torch.exp(-i_dy)

    errors = F.pad(d_dx, pad=(0, 1), mode='constant', value=0) + F.pad(d_dy, pad=(0, 0, 0, 1), mode='constant', value=0)
    errors = errors.view(n, pc, h, w)
    return errors


class ReconstructionLoss:
    def __init__(self, config, use_automasking=False) -> None:
        super().__init__()
        self.criterion_str = config.get("criterion", "l2")
        if self.criterion_str == "l2":
            self.rgb_coarse_crit = torch.nn.MSELoss(reduction="none")
            self.rgb_fine_crit = torch.nn.MSELoss(reduction="none")
        elif self.criterion_str == "l1":
            self.rgb_coarse_crit = torch.nn.L1Loss(reduction="none")
            self.rgb_fine_crit = torch.nn.L1Loss(reduction="none")
        elif self.criterion_str == "l1+ssim":
            self.rgb_coarse_crit = compute_errors_l1ssim
            self.rgb_fine_crit = compute_errors_l1ssim
        self.invalid_policy = config.get("invalid_policy", "strict")
        assert self.invalid_policy in ["strict", "weight_guided", "weight_guided_diverse", None, "none"]
        self.ignore_invalid = self.invalid_policy is not None and self.invalid_policy != "none"

        # Depth GT validity thresholds (in meters). Used for DA3/LiDAR supervision.
        # Keep conservative defaults: ignore zeros/near-zeros and cap beyond evaluation range.
        self.depth_gt_min = float(config.get("depth_gt_min", 0.1) or 0.1)
        self.depth_gt_max = float(config.get("depth_gt_max", 80.0) or 80.0)
        self.lambda_coarse = config.get("lambda_coarse", 1)
        self.lambda_fine = config.get("lambda_fine", 1)
        self.lambda_segmentation = config.get("lambda_segmentation", 1)
        self.segmentation_class_weights = config.get("segmentation_class_weights", None)

        if self.segmentation_class_weights is not None:
            self.segmentation_class_weights = torch.tensor(list(config.get("segmentation_class_weights", None).values()))

        self.use_automasking = use_automasking

        self.lambda_entropy = config.get("lambda_entropy", 0)
        # Optional: apply ray-entropy regularization only where the ray likely
        # contains a surface/object (i.e., non-trivial opacity/accumulated weight).
        # This helps avoid regularizing empty rays.
        self.ray_entropy_object_only = bool(config.get("ray_entropy_object_only", False))
        self.ray_entropy_object_tau = float(config.get("ray_entropy_object_tau", 0.0) or 0.0)
        self.ray_entropy_object_thresh = float(config.get("ray_entropy_object_thresh", 0.01) or 0.0)
        self.lambda_density_entropy = config.get("lambda_density_entropy", 0)
        self.lambda_depth_reg = config.get("lambda_depth_reg", 0)
        self.lambda_alpha_reg = config.get("lambda_alpha_reg", 0)
        self.lambda_surfaceness_reg = config.get("lambda_surfaceness_reg", 0)
        self.lambda_edge_aware_smoothness = config.get("lambda_edge_aware_smoothness", 0)
        self.lambda_depth_smoothness = config.get("lambda_depth_smoothness", 0)
        self.lambda_depth_scale_reg = float(config.get("lambda_depth_scale_reg", 0.0) or 0.0)

        # Direct supervision for VGGT depth-bin distribution (from projected LiDAR depth).
        # Expects data["dep_pred"] (B, Nenc, D, H, W) and sparse depths in data["depths"].
        self.lambda_depth_supervision = float(config.get("lambda_depth_supervision", 0) or 0)

        # Optional: additional metric-depth regression loss using LiDAR depth maps.
        # By default we regress expected depth from the depth-bin distribution (dep_pred)
        # to avoid ambiguity about which rendered view corresponds to the available depth GT.
        # We compute the loss in log space: |log(pred) - log(gt)| (a common SiLog-like simplification).
        self.lambda_depth_l1 = float(config.get("lambda_depth_l1", 0) or 0)

        # Unsupervised distillation losses for explicit SSC head via rendering.
        # - render_depth: supervise rendered depth using DA3 depth (scaled by learnable gamma)
        # - render_semantic: supervise rendered semantics using 2D segmentation teacher (labels)
        self.lambda_render_depth = float(config.get("lambda_render_depth", 0.0) or 0.0)
        self.lambda_render_semantic = float(config.get("lambda_render_semantic", 0.0) or 0.0)

        self.median_thresholding = config.get("median_thresholding", False)

        self.alpha_reg_reduction = config.get("alpha_reg_reduction", "ray")
        self.alpha_reg_fraction = config.get("alpha_reg_fraction", 1/8)

        if self.alpha_reg_reduction not in ("ray", "slice"):
            raise ValueError(f"Unknown reduction for alpha regularization: {self.alpha_reg_reduction}")

    @staticmethod
    def get_loss_metric_names():
        return [
            "loss",
            "loss_rgb_coarse",
            "loss_rgb_fine",
            "loss_ray_entropy",
            "loss_depth_reg",
            "loss_depth_supervision",
            "loss_depth_l1",
            "loss_render_depth",
            "loss_render_semantic",
            "depth_supervision_valid_ratio",
        ]

    @staticmethod
    def _depth_bin_nll(dep_pred, depth_gt, dbound):
        """Compute masked NLL of depth bins.

        dep_pred: (B, D, H, W) probability distribution over depth bins.
        depth_gt: (B, 1, Hgt, Wgt) sparse depth in meters (0 == invalid).
        dbound: [d_min, d_max, d_step]
        """
        if dep_pred.ndim != 4:
            raise ValueError(f"Expected dep_pred (B,D,H,W) but got {tuple(dep_pred.shape)}")
        if depth_gt.ndim != 4:
            raise ValueError(f"Expected depth_gt (B,1,H,W) but got {tuple(depth_gt.shape)}")

        d_min, d_max, d_step = [float(x) for x in dbound]
        b, d, h, w = dep_pred.shape

        # Resize prediction to match GT resolution if needed, then renormalize along D.
        if (h, w) != tuple(depth_gt.shape[-2:]):
            dep_pred = F.interpolate(dep_pred, size=depth_gt.shape[-2:], mode="bilinear", align_corners=False)
            dep_pred = dep_pred / dep_pred.sum(dim=1, keepdim=True).clamp_min(1e-6)

        depth = depth_gt.squeeze(1)
        valid = (depth > 0) & (depth >= d_min) & (depth < d_max)

        # Map metric depth to discrete bin index.
        # Bin i covers [d_min + i*d_step, d_min + (i+1)*d_step).
        idx = torch.floor((depth - d_min) / d_step).long().clamp_(0, d - 1)

        # Gather per-pixel probabilities.
        # dep_pred: (B,D,H,W) -> (B,H,W,D) for gather convenience.
        probs = dep_pred.permute(0, 2, 3, 1).contiguous()
        p = probs.gather(dim=-1, index=idx.unsqueeze(-1)).squeeze(-1)

        if valid.any():
            nll = (-torch.log(p.clamp_min(1e-8)))[valid].mean()
            valid_ratio = valid.float().mean()
        else:
            nll = torch.tensor(0.0, device=dep_pred.device)
            valid_ratio = torch.tensor(0.0, device=dep_pred.device)

        return nll, valid_ratio

    @staticmethod
    def _depth_bin_expectation(dep_pred, dbound):
        """Expected metric depth (meters) from depth-bin distribution.

        dep_pred: (B, D, H, W) probabilities over depth bins.
        dbound: [d_min, d_max, d_step]
        """
        if dep_pred.ndim != 4:
            raise ValueError(f"Expected dep_pred (B,D,H,W) but got {tuple(dep_pred.shape)}")
        d_min, d_max, d_step = [float(x) for x in dbound]
        b, d, h, w = dep_pred.shape
        # Bin centers: d_min + (i + 0.5) * d_step
        centers = (d_min + (torch.arange(d, device=dep_pred.device, dtype=dep_pred.dtype) + 0.5) * d_step)
        centers = centers.view(1, d, 1, 1)
        return (dep_pred * centers).sum(dim=1, keepdim=True)  # (B,1,H,W)

    def __call__(self, data):
        with profiler.record_function("loss_computation"):
            n_scales = len(data["coarse"])

            has_segmentation = bool(data.get("segmentation"))

            loss_dict = {}

            loss_coarse_all = 0
            loss_fine_all = 0
            loss_segmentation = 0
            loss = 0

            coarse_0 = data["coarse"][0]
            fine_0 = data["fine"][0]
            invalid_coarse = coarse_0["invalid"]
            invalid_fine = fine_0["invalid"]

            weights_coarse = coarse_0["weights"]
            weights_fine = fine_0["weights"]

            if has_segmentation:
                segmentation_0 = data["segmentation"][0]
                invalid_segmentation = segmentation_0["invalid"]
                weights_segmentation = segmentation_0["weights"]
            else:
                segmentation_0 = None
                invalid_segmentation = None
                weights_segmentation = None

            if self.invalid_policy == "strict":
                # Consider all rays invalid where there is at least one invalidly sampled color
                invalid_coarse = torch.all(torch.any(invalid_coarse > .5, dim=-2), dim=-1).unsqueeze(-1)
                invalid_fine = torch.all(torch.any(invalid_fine > .5, dim=-2), dim=-1).unsqueeze(-1)
                if invalid_segmentation is not None:
                    invalid_segmentation = torch.all(torch.any(invalid_segmentation > .5, dim=-2), dim=-1).unsqueeze(-1)
            elif self.invalid_policy == "weight_guided":
                # Integrate invalid indicator function over the weights. It is invalid if > 90% of the mass is invalid. (Arbitrary threshold)
                invalid_coarse = torch.all((invalid_coarse.to(torch.float32) * weights_coarse.unsqueeze(-1)).sum(-2) > .9, dim=-1, keepdim=True)
                invalid_fine = torch.all((invalid_fine.to(torch.float32) * weights_fine.unsqueeze(-1)).sum(-2) > .9, dim=-1, keepdim=True)
                if invalid_segmentation is not None:
                    invalid_segmentation = torch.all(
                        (invalid_segmentation.to(torch.float32) * weights_segmentation.unsqueeze(-1)).sum(-2) > .9,
                        dim=-1,
                        keepdim=True,
                    )
            elif self.invalid_policy == "weight_guided_diverse":
                # We now also consider, whether there is enough variance in the ray colors to give a meaningful supervision signal.
                rgb_samps_c = coarse_0["rgb_samps"]
                rgb_samps_f = fine_0["rgb_samps"]
                ray_std_c = torch.std(rgb_samps_c, dim=-3).mean(-1)
                ray_std_f = torch.std(rgb_samps_f, dim=-3).mean(-1)

                # Integrate invalid indicator function over the weights. It is invalid if > 90% of the mass is invalid. (Arbitrary threshold)
                invalid_coarse = torch.all(((invalid_coarse.to(torch.float32) * weights_coarse.unsqueeze(-1)).sum(-2) > .9) | (ray_std_c < 0.01), dim=-1, keepdim=True)
                invalid_fine = torch.all(((invalid_fine.to(torch.float32) * weights_fine.unsqueeze(-1)).sum(-2) > .9) | (ray_std_f < 0.01), dim=-1, keepdim=True)

                # for now we just do the weight guided invalids for the segmentation
                if invalid_segmentation is not None:
                    invalid_segmentation = torch.all(
                        (invalid_segmentation.to(torch.float32) * weights_segmentation.unsqueeze(-1)).sum(-2) > .9,
                        dim=-1,
                        keepdim=True,
                    )
            elif self.invalid_policy == "none":
                invalid_coarse = torch.zeros_like(torch.all(torch.any(invalid_coarse > .5, dim=-2), dim=-1).unsqueeze(-1), dtype=torch.bool)
                invalid_fine = torch.zeros_like(torch.all(torch.any(invalid_fine > .5, dim=-2), dim=-1).unsqueeze(-1), dtype=torch.bool)
                if invalid_segmentation is not None:
                    invalid_segmentation = torch.zeros_like(
                        torch.all(torch.any(invalid_segmentation > .5, dim=-2), dim=-1).unsqueeze(-1),
                        dtype=torch.bool,
                    )
            else:
                raise NotImplementedError

            # Optional learnable depth scale (from model) to align DA3 pseudo depth with metric poses.
            depth_scale = data.get("depth_scale", None)
            if depth_scale is None:
                depth_scale = torch.tensor(1.0, device=invalid_fine.device)
            else:
                if not torch.is_tensor(depth_scale):
                    depth_scale = torch.as_tensor(depth_scale, device=invalid_fine.device, dtype=invalid_fine.dtype)
                # Clamp only for learnable scale. Fixed scales should remain exact.
                if bool(getattr(depth_scale, "requires_grad", False)):
                    ds_min = float(data.get("depth_scale_min", 0.5) or 0.5)
                    ds_max = float(data.get("depth_scale_max", 2.0) or 2.0)
                    if not (ds_min < ds_max):
                        ds_min, ds_max = 0.5, 2.0
                    depth_scale = torch.clamp(depth_scale, ds_min, ds_max)

            loss_depth_reg = torch.tensor(0.0, device=invalid_fine.device)
            loss_alpha_reg = torch.tensor(0.0, device=invalid_fine.device)
            loss_surfaceness_reg = torch.tensor(0.0, device=invalid_fine.device)
            loss_eas = torch.tensor(0.0, device=invalid_fine.device)
            loss_depth_smoothness = torch.tensor(0.0, device=invalid_fine.device)
            loss_depth_supervision = torch.tensor(0.0, device=invalid_fine.device)
            depth_supervision_valid_ratio = torch.tensor(0.0, device=invalid_fine.device)
            loss_depth_l1 = torch.tensor(0.0, device=invalid_fine.device)
            loss_render_depth = torch.tensor(0.0, device=invalid_fine.device)
            loss_render_semantic = torch.tensor(0.0, device=invalid_fine.device)

            for scale in range(n_scales):
                coarse = data["coarse"][scale]
                fine = data["fine"][scale]
                segmentation = data["segmentation"][scale] if has_segmentation and scale < len(data["segmentation"]) else None

                rgb_coarse = coarse["rgb"]
                rgb_fine = fine["rgb"]
                rgb_gt = data["rgb_gt"]

                # Segmentation supervision is optional depending on dataset/config.
                if self.lambda_segmentation > 0 and segmentation is not None and ("segmentation_gt" in data):
                    bs, n_patch, ph, pw, n_classes = segmentation["segs"].shape
                    seg_gt = data["segmentation_gt"]
                    # Handle sparse tensors (can occur depending on dataloader/collate).
                    if hasattr(seg_gt, "is_sparse") and seg_gt.is_sparse:
                        seg_gt = seg_gt.to_dense()

                    # Normalize seg_gt to shape (B, n_patch, ph, pw)
                    if seg_gt.dim() == 5:
                        # Common cases: (B,1,n_patch,ph,pw) or (B,n_patch,ph,pw,1)
                        if seg_gt.shape[1] == 1:
                            seg_gt = seg_gt[:, 0]
                        elif seg_gt.shape[-1] == 1:
                            seg_gt = seg_gt[..., 0]
                        else:
                            # Fallback: take the first channel-like dim if present.
                            seg_gt = seg_gt[:, 0]
                    elif seg_gt.dim() == 4:
                        # (B, n_patch, H, W) expected
                        pass
                    elif seg_gt.dim() == 3:
                        # (B, H, W) -> treat as single patch
                        seg_gt = seg_gt.unsqueeze(1)
                    else:
                        raise RuntimeError(f"Unexpected segmentation_gt shape: {tuple(seg_gt.shape)}")

                    # Resize to match patch resolution if needed (nearest for labels)
                    if tuple(seg_gt.shape[-2:]) != (ph, pw):
                        seg_gt_rs = seg_gt.reshape(bs * seg_gt.shape[1], 1, seg_gt.shape[-2], seg_gt.shape[-1]).float()
                        seg_gt_rs = F.interpolate(seg_gt_rs, size=(ph, pw), mode="nearest")
                        seg_gt = seg_gt_rs.reshape(bs, -1, ph, pw).long()
                    else:
                        seg_gt = seg_gt.long()

                    # Flatten patches
                    segmentation_gt = seg_gt.view(-1, ph, pw)

                    if self.segmentation_class_weights is not None:
                        class_w = self.segmentation_class_weights.to(segmentation_gt.device).float()
                    else:
                        class_w = None
                    cp_loss_fn = torch.nn.NLLLoss(weight=class_w)

                    log_segmentation = torch.log(segmentation["segs"] + 1e-5).reshape(-1, ph, pw, n_classes).permute(0, 3, 1, 2)

                    # Account for invalid rays/pixels
                    invalid_seg = invalid_segmentation.squeeze(-1).to(torch.float32).reshape(-1, ph, pw)
                    cp_inp = ((1 - invalid_seg).unsqueeze(1) * log_segmentation).float().contiguous()
                    cp_tgt = ((1 - invalid_seg) * segmentation_gt).long().contiguous()
                    cp_loss = cp_loss_fn(cp_inp, cp_tgt)

                    loss_segmentation += self.lambda_segmentation * cp_loss.item()
                    loss += self.lambda_segmentation * cp_loss

                if self.use_automasking:
                    thresh_gt = rgb_gt[..., -1:]
                    rgb_coarse = rgb_coarse[..., :-1]
                    rgb_fine = rgb_fine[..., :-1]
                    rgb_gt = rgb_gt[..., :-1]

                rgb_coarse = rgb_coarse
                rgb_fine = rgb_fine
                rgb_gt = rgb_gt.unsqueeze(-2)

                using_fine = len(fine) > 0

                b, pc, h, w, nv, c = rgb_coarse.shape

                # Take minimum across all reconstructed views
                rgb_loss = self.rgb_coarse_crit(rgb_coarse, rgb_gt)
                rgb_loss = rgb_loss.amin(-2)

                if self.use_automasking:
                    rgb_loss = torch.min(rgb_loss, thresh_gt)

                if self.ignore_invalid:
                    rgb_loss = rgb_loss * (1 - invalid_coarse.to(torch.float32))

                if self.median_thresholding:
                    threshold = torch.median(rgb_loss.view(b, -1), dim=-1)[0].view(-1, 1, 1, 1, 1)
                    rgb_loss = rgb_loss[rgb_loss <= threshold]

                rgb_loss = rgb_loss.mean()

                rgb_loss = rgb_loss * self.lambda_coarse
                loss_coarse_all += rgb_loss.item()
                if using_fine:
                    fine_loss = self.rgb_fine_crit(rgb_fine, rgb_gt)
                    fine_loss = fine_loss.amin(-2)

                    if self.use_automasking:
                        fine_loss = torch.min(fine_loss, thresh_gt)

                    if self.ignore_invalid:
                        fine_loss = fine_loss * (1 - invalid_fine.to(torch.float32))

                    if self.median_thresholding:
                        threshold = torch.median(fine_loss.view(b, -1), dim=-1)[0].view(-1, 1, 1, 1, 1)
                        fine_loss = fine_loss[fine_loss <= threshold]

                    fine_loss = fine_loss.mean()
                    fine_loss = fine_loss * self.lambda_fine
                    rgb_loss = rgb_loss + fine_loss
                    loss_fine_all += fine_loss.item()
                else:
                    loss_dict["loss_rgb_fine"] = 0

                loss += rgb_loss

                # Rendering Depth Loss (Rendered Depth vs DA3 * Gamma)
                # Requires data["depth_gt"] produced by ray samplers.
                if self.lambda_render_depth > 0 and ("depth_gt" in data) and (data["depth_gt"] is not None):
                    depth_gt = data["depth_gt"]
                    if hasattr(depth_gt, "is_sparse") and depth_gt.is_sparse:
                        depth_gt = depth_gt.to_dense()

                    # depth_gt expected shapes:
                    # - patch sampler: (B, pc, ph, pw, 1)
                    # - image sampler: (B, v_in, H, W, 1)
                    # - random sampler: (B, n_pts, 1)
                    depth_gt_scaled = depth_gt.to(torch.float32) * depth_scale.to(torch.float32)

                    depth_pred = fine.get("depth", None)
                    if depth_pred is None:
                        depth_pred = coarse.get("depth", None)

                    if depth_pred is not None:
                        depth_pred = depth_pred.to(torch.float32)
                        eps = 1e-3

                        # Build a valid mask from GT depth and invalid rays (if available).
                        valid = (depth_gt_scaled > self.depth_gt_min) & (depth_gt_scaled <= self.depth_gt_max)
                        inv = invalid_fine if using_fine else invalid_coarse
                        if inv is not None:
                            # inv shapes:
                            # - strict/weight-guided: (B, pc, ph, pw, 1) for patch/image mode
                            # - random: (B, n_pts, 1)
                            valid = valid & (~inv.to(torch.bool))

                        if valid.any():
                            pred_v = depth_pred[valid.squeeze(-1)].clamp_min(eps)
                            gt_v = depth_gt_scaled[valid].clamp_min(eps)
                            # log-space L1 is more scale-robust.
                            loss_d = torch.abs(torch.log(pred_v) - torch.log(gt_v)).mean()
                            loss_render_depth = loss_render_depth + loss_d
                            loss = loss + self.lambda_render_depth * loss_d

                # Rendering Semantic Loss (Rendered Semantics vs 2D Seg Prediction)
                # Uses labels sampled from 2D teacher and stored in data["segmentation_gt"].
                if self.lambda_render_semantic > 0 and segmentation is not None and ("segmentation_gt" in data):
                    bs, n_patch, ph, pw, n_classes = segmentation["segs"].shape
                    seg_gt = data["segmentation_gt"]
                    if hasattr(seg_gt, "is_sparse") and seg_gt.is_sparse:
                        seg_gt = seg_gt.to_dense()

                    # Normalize seg_gt to shape (B, n_patch, ph, pw)
                    if seg_gt.dim() == 5:
                        if seg_gt.shape[1] == 1:
                            seg_gt = seg_gt[:, 0]
                        elif seg_gt.shape[-1] == 1:
                            seg_gt = seg_gt[..., 0]
                        else:
                            seg_gt = seg_gt[:, 0]
                    elif seg_gt.dim() == 4:
                        pass
                    elif seg_gt.dim() == 3:
                        seg_gt = seg_gt.unsqueeze(1)
                    else:
                        raise RuntimeError(f"Unexpected segmentation_gt shape: {tuple(seg_gt.shape)}")

                    # Resize labels if needed
                    if tuple(seg_gt.shape[-2:]) != (ph, pw):
                        seg_gt_rs = seg_gt.reshape(bs * seg_gt.shape[1], 1, seg_gt.shape[-2], seg_gt.shape[-1]).float()
                        seg_gt_rs = F.interpolate(seg_gt_rs, size=(ph, pw), mode="nearest")
                        seg_gt = seg_gt_rs.reshape(bs, -1, ph, pw).long()
                    else:
                        seg_gt = seg_gt.long()

                    segmentation_gt = seg_gt.view(-1, ph, pw)
                    log_segmentation = torch.log(segmentation["segs"] + 1e-5).reshape(-1, ph, pw, n_classes).permute(0, 3, 1, 2)

                    invalid_seg = invalid_segmentation.squeeze(-1).to(torch.float32).reshape(-1, ph, pw)
                    cp_inp = ((1 - invalid_seg).unsqueeze(1) * log_segmentation).float().contiguous()
                    cp_tgt = ((1 - invalid_seg) * segmentation_gt).long().contiguous()
                    cp_loss_fn = torch.nn.NLLLoss()
                    cp_loss = cp_loss_fn(cp_inp, cp_tgt)

                    loss_render_semantic = loss_render_semantic + cp_loss
                    loss = loss + self.lambda_render_semantic * cp_loss

                # Optional direct supervision for VGGT depth-bin distribution.
                if self.lambda_depth_supervision > 0:
                    dep_pred_all = data.get("dep_pred", None)
                    depths_list = data.get("depths", [])
                    dbound = data.get("lss_dbound", None)
                    ids_encoder = data.get("ids_encoder", None)

                    if dep_pred_all is not None and dbound is not None and isinstance(depths_list, (list, tuple)) and len(depths_list) > 0:
                        # dep_pred_all: (B, Nenc, D, H, W)
                        if dep_pred_all.ndim == 5:
                            b0, nenc, d0, _, _ = dep_pred_all.shape
                            enc_ids = ids_encoder if isinstance(ids_encoder, (list, tuple)) and len(ids_encoder) == nenc else list(range(nenc))
                            nll_acc = torch.tensor(0.0, device=dep_pred_all.device)
                            ratio_acc = torch.tensor(0.0, device=dep_pred_all.device)
                            count = 0

                            for j, frame_id in enumerate(enc_ids):
                                if not (0 <= frame_id < len(depths_list)):
                                    continue
                                depth_gt = depths_list[frame_id]
                                if depth_gt is None:
                                    continue

                                depth_gt_scaled = depth_gt * depth_scale
                                nll_j, ratio_j = self._depth_bin_nll(dep_pred_all[:, j], depth_gt_scaled, dbound)
                                nll_acc = nll_acc + nll_j
                                ratio_acc = ratio_acc + ratio_j
                                count += 1

                            if count > 0:
                                nll = nll_acc / count
                                ratio = ratio_acc / count
                                loss_depth_supervision = loss_depth_supervision + nll
                                depth_supervision_valid_ratio = ratio
                                loss = loss + self.lambda_depth_supervision * nll

                # Optional metric-depth supervision from LiDAR depth maps (log-space L1).
                # We regress expected metric depth from dep_pred to the LiDAR-projected depth.
                # This provides a direct scale-anchoring signal without relying on median scaling.
                if self.lambda_depth_l1 > 0:
                    dep_pred_all = data.get("dep_pred", None)
                    depths_list = data.get("depths", [])
                    dbound = data.get("lss_dbound", None)
                    ids_encoder = data.get("ids_encoder", None)

                    if dep_pred_all is not None and dbound is not None and isinstance(depths_list, (list, tuple)) and len(depths_list) > 0:
                        if dep_pred_all.ndim == 5:
                            b0, nenc, _, _, _ = dep_pred_all.shape
                            enc_ids = ids_encoder if isinstance(ids_encoder, (list, tuple)) and len(ids_encoder) == nenc else list(range(nenc))

                            l1_acc = torch.tensor(0.0, device=dep_pred_all.device)
                            count = 0

                            d_min, d_max, _ = [float(x) for x in dbound]

                            for j, frame_id in enumerate(enc_ids):
                                if not (0 <= frame_id < len(depths_list)):
                                    continue
                                depth_gt = depths_list[frame_id]
                                if depth_gt is None:
                                    continue

                                depth_gt_scaled = depth_gt * depth_scale

                                # Expected depth from bins -> (B,1,H,W)
                                depth_pred = self._depth_bin_expectation(dep_pred_all[:, j], dbound)

                                # Resize pred to GT resolution.
                                if tuple(depth_pred.shape[-2:]) != tuple(depth_gt_scaled.shape[-2:]):
                                    depth_pred = F.interpolate(depth_pred, size=depth_gt_scaled.shape[-2:], mode="bilinear", align_corners=False)

                                # Valid mask: LiDAR depth is sparse; ignore zeros and out-of-range.
                                depth = depth_gt_scaled
                                if depth.ndim == 3:
                                    depth = depth.unsqueeze(1)

                                # [CRITICAL FIX]
                                # Do NOT clamp the supervision mask to [d_min, d_max).
                                # When GT depth is beyond the depth-bin support (e.g., > d_max),
                                # excluding it makes those pixels fully unsupervised and can cause
                                # arbitrary predictions in eval ranges (e.g., up to 80m).
                                # Even if the model can only represent [d_min, d_max), we still want
                                # the gradient to push predictions toward the nearest boundary bin.
                                valid = (depth > self.depth_gt_min) & (depth <= self.depth_gt_max)

                                if valid.any():
                                    eps = 1e-3
                                    # Mask first (LiDAR is sparse), then apply log to avoid log(0) / -inf issues.
                                    pred_v = depth_pred.to(torch.float32)[valid].clamp_min(eps)
                                    gt_v = depth.to(torch.float32)[valid].clamp_min(eps)
                                    log_l1 = torch.abs(torch.log(pred_v) - torch.log(gt_v)).mean()
                                    l1_acc = l1_acc + log_l1
                                    count += 1

                            if count > 0:
                                l1_mean = l1_acc / count
                                loss_depth_l1 = loss_depth_l1 + l1_mean
                                loss = loss + self.lambda_depth_l1 * l1_mean

                if self.lambda_depth_reg > 0:
                    depths = coarse["depth"]
                    diffs_x = depths[:, :, 1:, :] - depths[:, :, :-1, :]
                    diffs_y = depths[:, :, :, 1:] - depths[:, :, :, :-1]
                    loss_depth_reg_s = (diffs_x ** 2).mean() + (diffs_y ** 2).mean()
                    loss_depth_reg += loss_depth_reg_s # * self.lambda_depth_reg
                    loss += loss_depth_reg_s * self.lambda_depth_reg

                if self.lambda_alpha_reg > 0:
                    alphas = coarse["alphas"]
                    n_smps = alphas.shape[-1]

                    # alphas = alphas[..., :-1].sum(-1)
                    # loss_alpha_reg_s = (alphas - (n_smps * self.alpha_reg_fraction)).clamp_min(0)
                    # if self.ignore_invalid:
                    #     loss_alpha_reg_s = loss_alpha_reg_s * (1 - invalid_coarse.squeeze(-1).to(torch.float32))

                    alpha_sum = alphas[..., :-1].sum(-1)
                    min_cap = torch.ones_like(alpha_sum) * (n_smps * self.alpha_reg_fraction)

                    if self.ignore_invalid:
                        alpha_sum = alpha_sum * (1 - invalid_coarse.squeeze(-1).to(torch.float32))
                        min_cap = min_cap * (1 - invalid_coarse.squeeze(-1).to(torch.float32))

                    if self.alpha_reg_reduction == "ray":
                        loss_alpha_reg_s = (alpha_sum - min_cap).clamp_min(0)
                    elif self.alpha_reg_reduction == "slice":
                        loss_alpha_reg_s = (alpha_sum.sum(dim=-1) - min_cap.sum(dim=-1)).clamp_min(0) / alpha_sum.shape[-1]

                    # alphas = alphas[..., :-n_smps//16]
                    # alpha_deltas = alphas[..., 1:] - alphas[..., :-1]
                    # The sum of deltas should be zero. This means that the number of peaks (ie objects) is not limited, but there needs to be free space afterwards again.
                    # We don't consider the last 1/16 samples. They are likely background.
                    # loss_alpha_reg_s = alpha_deltas.sum(-1).clamp_min(0)

                    loss_alpha_reg_s = loss_alpha_reg_s.mean()

                    loss_alpha_reg += loss_alpha_reg_s
                    loss += loss_alpha_reg_s * self.lambda_alpha_reg

                if self.lambda_surfaceness_reg > 0:
                    alphas = coarse["alphas"]
                    n_smps = alphas.shape[-1]

                    p = -torch.log(torch.exp(-alphas.abs()) + torch.exp(-(1 - alphas).abs()))
                    p = p.mean(-1)

                    if self.ignore_invalid:
                        p = p * (1 - invalid_coarse.squeeze(-1).to(torch.float32))

                    loss_surfaceness_reg_s = p.mean()

                    loss_surfaceness_reg += loss_surfaceness_reg_s
                    loss += loss_surfaceness_reg_s * self.lambda_surfaceness_reg

                if self.lambda_edge_aware_smoothness > 0:
                    gt_img = rgb_gt
                    depths = coarse["depth"]
                    loss_eas_s = edge_aware_smoothness(gt_img, depths)

                    if self.ignore_invalid:
                        invalid_scale = torch.ceil(F.interpolate(invalid_coarse.squeeze(-1).to(torch.float32), size=(depths.shape[-2:])))
                        loss_eas_s = loss_eas_s * (1 - invalid_scale)

                    loss_eas_s = loss_eas_s.mean()

                    loss_eas += loss_eas_s
                    loss += loss_eas_s * self.lambda_edge_aware_smoothness / (2 ** scale)

                if self.lambda_depth_smoothness > 0:
                    depths = coarse["depth"]
                    loss_depth_smoothness_s = ((depths[..., :-1, :] - depths[..., 1:, :]) ** 2).mean() + ((depths[..., :, :-1] - depths[..., :, 1:]) ** 2).mean()

                    loss_depth_smoothness += loss_depth_smoothness_s
                    loss += loss_depth_smoothness_s * self.lambda_depth_smoothness

            # Regularize the learnable depth scale toward identity to prevent collapse.
            # Only apply when depth_scale is trainable (requires_grad), so fixed scales
            # don't add a useless constant term to the loss.
            if (
                self.lambda_depth_scale_reg > 0
                and torch.is_tensor(depth_scale)
                and bool(getattr(depth_scale, "requires_grad", False))
            ):
                loss = loss + self.lambda_depth_scale_reg * (depth_scale - 1.0).pow(2)

            loss = loss / n_scales

            loss_ray_entropy = torch.tensor(0.0, device=loss.device)
            if self.lambda_entropy > 0:
                alphas = coarse_0["alphas"]
                alphas = alphas + 1e-5

                ray_density = alphas / alphas.sum(dim=-1, keepdim=True)
                ray_entropy = -(ray_density * torch.log(ray_density)).sum(-1) / (math.log2(alphas.shape[-1]))
                valid_mask = torch.ones_like(ray_entropy)
                if self.ignore_invalid:
                    valid_mask = (1 - invalid_coarse.squeeze(-1).to(torch.float32))
                ray_entropy = ray_entropy * valid_mask

                if self.ray_entropy_object_only:
                    # Use accumulated weight (opacity proxy) as objectness.
                    # weights_coarse: (B, n_rays, n_samples) -> opacity: (B, n_rays)
                    opacity = weights_coarse.sum(dim=-1)
                    if self.ray_entropy_object_tau > 0:
                        # Safety-valve style smooth gating in [0, 1].
                        gate = (opacity / float(self.ray_entropy_object_tau)).clamp(0.0, 1.0)
                    else:
                        gate = (opacity > float(self.ray_entropy_object_thresh)).to(ray_entropy.dtype)
                    mask = valid_mask * gate
                    loss_ray_entropy = (ray_entropy * gate).sum() / mask.sum().clamp_min(1.0)
                else:
                    loss_ray_entropy = ray_entropy.mean()

            loss = loss + loss_ray_entropy * self.lambda_entropy

            # add density entropy loss
            loss_density_entropy = torch.tensor(0.0, device=loss.device)

            if self.lambda_density_entropy > 0:
                alphas = coarse_0["alphas"]
                alphas = alphas + 1e-5
                density_entropy = (1 - alphas)*alphas
                loss_density_entropy = torch.mean(density_entropy) * self.lambda_density_entropy

            loss = loss + loss_density_entropy

        loss_dict["loss_rgb_coarse"] = loss_coarse_all
        loss_dict["loss_rgb_fine"] = loss_fine_all
        loss_dict["loss_segmentation"] = loss_segmentation
        loss_dict["loss_ray_entropy"] = loss_ray_entropy.item()
        loss_dict["loss_density_entropy"] = loss_density_entropy.item()
        loss_dict["loss_depth_reg"] = loss_depth_reg.item()
        loss_dict["loss_depth_supervision"] = loss_depth_supervision.item()
        loss_dict["depth_supervision_valid_ratio"] = depth_supervision_valid_ratio.item()
        loss_dict["loss_depth_l1"] = loss_depth_l1.item()
        loss_dict["loss_render_depth"] = loss_render_depth.item()
        loss_dict["loss_render_semantic"] = loss_render_semantic.item()
        loss_dict["depth_scale"] = depth_scale.item() if torch.is_tensor(depth_scale) else float(depth_scale)
        loss_dict["loss_alpha_reg"] = loss_alpha_reg.item()
        loss_dict["loss_eas"] = loss_eas.item()
        loss_dict["loss_depth_smoothness"] = loss_depth_smoothness.item()
        loss_dict["loss_invalid_ratio"] = invalid_coarse.float().mean().item()
        loss_dict["loss"] = loss.item()

        return loss, loss_dict
