"""
Main model implementation
"""

import torch
import torch.autograd.profiler as profiler
import torch.nn.functional as F
from torch import nn

from models.common.backbones.backbone_util import make_backbone
from models.common.model.code import PositionalEncoding
from models.common.model.mlp_util import make_mlp, make_intercept_model, make_segnet

from .ssc_head import SSCHead

EPS = 1e-3


class BTSNet(torch.nn.Module):
    def __init__(self, conf):
        super().__init__()

        from vggt.vggt.models.vggt import VGGT
        freeze_vggt_aggregator = bool(conf.get("freeze_vggt_aggregator", True))
        self.vggt = VGGT.from_pretrained(
            "/home/lmh/.cache/huggingface/hub/models--facebook--VGGT-1B/snapshots/fake-commit",
            freeze_aggregator=freeze_vggt_aggregator,
        )

        # Learnable global depth scale to reconcile DA3 pseudo depth with metric camera poses.
        # Can be overridden by a fixed value via conf["fixed_depth_scale"].
        self.depth_scale_gamma = nn.Parameter(torch.tensor(1.0))

        # Clamp bounds for depth scale (gamma). Defaults are conservative.
        self.depth_scale_min = float(conf.get("depth_scale_min", 0.5) or 0.5)
        self.depth_scale_max = float(conf.get("depth_scale_max", 2.0) or 2.0)
        if not (self.depth_scale_min < self.depth_scale_max):
            raise ValueError(
                f"depth_scale_min must be < depth_scale_max, got {self.depth_scale_min} and {self.depth_scale_max}"
            )

        # Fixed depth scale is checkpoint-compatible:
        # - always register buffers so old/new checkpoints can be loaded
        # - if configured via Hydra, config wins over checkpoint values
        self.register_buffer("fixed_depth_scale", torch.tensor(1.0), persistent=True)
        self.register_buffer("fixed_depth_scale_enabled", torch.tensor(False), persistent=True)

        fixed_depth_scale = conf.get("fixed_depth_scale", None)
        self._fixed_depth_scale_forced_by_config = fixed_depth_scale is not None
        self._fixed_depth_scale_config_value = float(fixed_depth_scale) if fixed_depth_scale is not None else None
        if fixed_depth_scale is not None:
            self.fixed_depth_scale.copy_(torch.tensor(float(fixed_depth_scale)))
            self.fixed_depth_scale_enabled.copy_(torch.tensor(True))

        self._apply_fixed_depth_scale_settings(remind=True)

        self.d_min = conf.get("z_near")
        self.d_max = conf.get("z_far")

        self.learn_empty = conf.get("learn_empty", True)
        self.empty_empty = conf.get("empty_empty", False)
        self.inv_z = conf.get("inv_z", True)

        self.color_interpolation = conf.get("color_interpolation", "bilinear")
        self.code_mode = conf.get("code_mode", "z")
        if self.code_mode not in ["z", "distance"]:
            raise NotImplementedError(f"Unknown mode for positional encoding: {self.code_mode}")

        # 1
        # self.encoder = make_backbone(conf["encoder"])
        # self.code_xyz = PositionalEncoding.from_conf(conf["code"], d_in=3)

        self.flip_augmentation = conf.get("flip_augmentation", False)

        self.return_sample_depth = conf.get("return_sample_depth", False)

        self.sample_color = conf.get("sample_color", True)

        # 1
        # d_in = self.encoder.latent_size + self.code_xyz.d_out
        # d_out = 1 if self.sample_color else 4

        # 1
        # self._d_in = d_in
        # self._d_out = d_out

        # 1
        # self.mlp_coarse = make_mlp(conf["mlp_coarse"], d_in, d_out=d_out)
        # self.mlp_fine = make_mlp(conf["mlp_fine"], d_in, d_out=d_out, allow_empty=True)

        # MLP for segmentation classes
        # TODO: Find the output dimensions automatically
        self.segmentation_mode = conf.get('segmentation_mode', None)
        # Choose how LSS builds its 2D context before lifting to 3D.
        #   vggt_features (default): use VGGT encoder feature maps.
        #   legacy_rgb_seg: use the previous RGB+segmentation+sigma stacking.
        self.lss_context_mode = conf.get("lss_context_mode", "vggt_features")
        # 1
        # if self.segmentation_mode == 'KITTI-360':
        #     self.mlp_segmentation = make_mlp(conf["mlp_coarse"], d_in, d_out=21)
        #     # self.mlp_segmentation = make_segnet(d_in=d_in, d_out=21, d_hidden_list=[64])
        # elif self.segmentation_mode == 'panoptic_deeplab':
        #     # self.mlp_segmentation = make_mlp(conf["mlp_coarse"], d_in, d_out=19)
        #     self.mlp_segmentation = make_segnet(d_in=d_in, d_out=19, d_hidden_list=[64])
        # # self.mlp_segmentation = make_intercept_model(d_in, d_out=21)

        if self.learn_empty:
            self.empty_feature = nn.Parameter(torch.randn((self.encoder.latent_size,), requires_grad=True))

        self._scale = 0

        self.grid_config = {
            'xbound': [0, 51.2, 0.2],   # [min, max, step]
            'ybound': [-25.6, 25.6, 0.2],
            'zbound': [-2, 4.4, 0.2],   # OccFormer 需要关注 Z 轴范围
            # 'dbound': [0.0, 51.2, 0.2], # 深度估计范围
            'dbound': [2.0, 54.0, 0.5]
        }

        # If enabled, we will only lift depth probability mass that falls into the xyz bounds
        # (based on geometry) and renormalize the depth distribution per pixel.
        # This keeps the S4C bounds unchanged but reduces wasted mass outside the voxel grid.
        self.lss_mask_inbounds = bool(conf.get("lss_mask_inbounds", False))

        # Safety valve for Scheme B: smoothly blend between masked (no renorm) and renormalized
        # (conditional) depth distributions based on per-pixel in-bounds mass.
        # tau=0 disables blending and preserves the previous behavior.
        self.lss_mask_inbounds_tau = float(conf.get("lss_mask_inbounds_tau", 0.0))

        # Explicit SSC head (3D U-Net) over the lifted voxel grid.
        # Default ON for the feature-lifting design: LSS lifts 2D features; SSCHead predicts sigma + semantics.
        self.use_ssc_head = bool(conf.get("use_ssc_head", True))
        if self.use_ssc_head:
            if self.segmentation_mode == "KITTI-360":
                default_num_classes = 21
            else:
                default_num_classes = 19

            self.ssc_in_channels = conf.get("ssc_in_channels", None)
            self.ssc_num_classes = int(conf.get("ssc_num_classes", default_num_classes))
            self.ssc_base_channels = int(conf.get("ssc_base_channels", 32))

            # Lazily initialize in encode() once feature_3d is available.
            self.ssc_head = None
        else:
            self.ssc_head = None

        self.ssc_in_channels = getattr(self, "ssc_in_channels", None)
        self.ssc_num_classes = getattr(self, "ssc_num_classes", None)
        self.ssc_base_channels = getattr(self, "ssc_base_channels", None)

        self.sigma_logits_3d = None
        self.sem_logits_3d = None

    def _apply_fixed_depth_scale_settings(self, remind: bool = False) -> None:
        """Apply enable/disable state to depth_scale_gamma (freeze/copy) and optionally print a reminder."""
        enabled = bool(self.fixed_depth_scale_enabled.item())
        if enabled:
            with torch.no_grad():
                self.depth_scale_gamma.copy_(self.fixed_depth_scale)
            self.depth_scale_gamma.requires_grad_(False)
        else:
            self.depth_scale_gamma.requires_grad_(True)

        if not remind:
            return

        try:
            import ignite.distributed as idist  # local import to avoid hard dependency at module import time
            _rank = int(idist.get_rank())
        except Exception:
            _rank = 0
        if _rank != 0:
            return

        if enabled:
            v = float(self.fixed_depth_scale.item())
            print(
                f"[fixed_depth_scale] Using fixed depth scale={v}. "
                f"This bypasses clamping (depth_scale_min={self.depth_scale_min}, depth_scale_max={self.depth_scale_max}) "
                f"and freezes depth_scale_gamma."
            )
            if v < self.depth_scale_min or v > self.depth_scale_max:
                print(
                    "[fixed_depth_scale] NOTE: fixed_depth_scale is outside depth_scale_min/max; "
                    "still using the exact fixed value (no clamp)."
                )

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

        # Backward/forward compatibility:
        # - Older checkpoints won't have these buffers (avoid missing key failure)
        # - Some checkpoints/configs may not use fixed scale (avoid unexpected key failure)
        for k in ("fixed_depth_scale", "fixed_depth_scale_enabled"):
            key = prefix + k
            if key in missing_keys:
                missing_keys.remove(key)
            if key in unexpected_keys:
                unexpected_keys.remove(key)

        # If user explicitly set fixed_depth_scale in config, keep it (config wins over checkpoint).
        if getattr(self, "_fixed_depth_scale_forced_by_config", False):
            v = float(getattr(self, "_fixed_depth_scale_config_value", 1.0))
            self.fixed_depth_scale.copy_(torch.tensor(v, device=self.fixed_depth_scale.device))
            self.fixed_depth_scale_enabled.copy_(torch.tensor(True, device=self.fixed_depth_scale_enabled.device))

        # Apply freeze/copy semantics after loading.
        self._apply_fixed_depth_scale_settings(remind=False)

    def set_scale(self, scale):
        self._scale = scale

    def get_scale(self):
        return self._scale

    def compute_grid_transforms(self, *args, **kwargs):
        pass

    def encode(self, data, vggt_inputs, images, Ks, poses_c2w, ids_encoder=None, ids_render=None, images_alt=None, combine_ids=None):
        # torch.inverse does not support float16; under autocast poses_c2w can become Half.
        # Invert poses in float32 for numerical stability and AMP compatibility.
        poses_w2c = torch.inverse(poses_c2w.float())

        if ids_encoder is None:
            vggt_encoder = vggt_inputs
            images_encoder = images
            Ks_encoder = Ks
            poses_w2c_encoder = poses_w2c
            ids_encoder = list(range(len(images)))
        else:
            vggt_encoder = vggt_inputs[:, ids_encoder]
            images_encoder = images[:, ids_encoder]
            Ks_encoder = Ks[:, ids_encoder]
            poses_w2c_encoder = poses_w2c[:, ids_encoder]

        if images_alt is not None:
            images = images_alt
        else:
            images = images * .5 + .5

        if ids_render is None:
            vggt_render = vggt_inputs
            images_render = images
            Ks_render = Ks
            poses_w2c_render = poses_w2c
            ids_render = list(range(len(images)))
        else:
            vggt_render = vggt_inputs[:, ids_render]
            images_render = images[:, ids_render]
            Ks_render = Ks[:, ids_render]
            poses_w2c_render = poses_w2c[:, ids_render]

        if combine_ids is not None:
            combine_ids = list(list(group) for group in combine_ids)
            get_combined = set(sum(combine_ids, []))
            for i in range(images.shape[1]):
                if i not in get_combined:
                    combine_ids.append((i,))
            remap_encoder = {v: i for i, v in enumerate(ids_encoder)}
            remap_render = {v: i for i, v in enumerate(ids_render)}
            comb_encoder = [[remap_encoder[i] for i in group if i in ids_encoder] for group in combine_ids]
            comb_render = [[remap_render[i] for i in group if i in ids_render] for group in combine_ids]
            comb_encoder = [group for group in comb_encoder if len(group) > 0]
            comb_render = [group for group in comb_render if len(group) > 0]
        else:
            comb_encoder = None
            comb_render = None

        n, nv, c, h, w = images_encoder.shape
        # 1
        # c_l = self.encoder.latent_size

        # Expose depth scale to downstream losses.
        # If fixed_depth_scale is configured, this becomes a constant (no gradients).
        data["depth_scale_min"] = self.depth_scale_min
        data["depth_scale_max"] = self.depth_scale_max
        if bool(getattr(self, "fixed_depth_scale_enabled", torch.tensor(False)).item()):
            # User request: fixed depth scale should be exact (no clamping).
            data["depth_scale"] = self.fixed_depth_scale.to(device=poses_w2c.device)
        else:
            data["depth_scale"] = torch.clamp(self.depth_scale_gamma, self.depth_scale_min, self.depth_scale_max)

        if self.flip_augmentation and self.training:
            do_flip = (torch.rand(1) > .5).item()
        else:
            do_flip = False

        if do_flip:
            images_encoder = torch.flip(images_encoder, dims=(-1, ))

        # 1
        # image_latents_ms = self.encoder(images_encoder.view(n * nv, c, h, w))

        predictions = self.vggt(vggt_encoder)
        feat, feat_conf = predictions["features"], predictions["features_conf"]
        _, _, h_, w_, cf = feat.shape
        feat = feat.view(n * nv, h_, w_, cf).permute(0, 3, 1, 2)
        feat = F.interpolate(
            feat, 
            size=(h, w), 
            mode='bilinear', 
            align_corners=False
        )
        # 3. 【关键】构建多尺度输出字典，以兼容 S4C 接口
        # --- Scale 0 (主特征) ---
        # 这是真正用于渲染的高质量特征
        vggt_pred_feats = [feat.view(n * nv, cf, h, w)] 
        
        # --- Scale 1, 2, 3 (伪造的粗糙特征) ---
        # 如果你的 S4C 代码里有 multiscale loss，这能防止报错
        # 如果没有 multiscale loss，这部分可以删掉，只返回 Scale 0
        for scale in range(1, 4):
            # 每次长宽缩小一半
            # mode='area' 或 'bilinear' 都可以
            scaled_feat = F.interpolate(
                feat, 
                scale_factor=1 / (2 ** scale), 
                mode='bilinear', 
                align_corners=False
            )
            vggt_pred_feats.append(scaled_feat)
        
        _, _, h_, w_ = vggt_pred_feats[0].shape
        vggt_pred_feats = [F.interpolate(vggt_pred, (h_, w_)).view(n, nv, cf, h_, w_) for vggt_pred in vggt_pred_feats]

        # 1
        # if do_flip:
        #     image_latents_ms = [torch.flip(il, dims=(-1, )) for il in image_latents_ms]

        # 1
        # _, _, h_, w_ = image_latents_ms[0].shape
        # image_latents_ms = [F.interpolate(image_latents, (h_, w_)).view(n, nv, c_l, h_, w_) for image_latents in image_latents_ms]

        # 1
        # if torch.any(torch.isnan(torch.stack(image_latents_ms))):
        #     self.encoder(images_encoder.view(n * nv, c, h, w))
        #     # raise Exception("NaN in encoded features.")

        # len=4; [0].shape=(1, 1, 64, 192, 640)
        # self.grid_f_features = image_latents_ms
        self.grid_f_features = vggt_pred_feats
        self.grid_f_Ks = Ks_encoder
        self.grid_f_poses_w2c = poses_w2c_encoder
        self.grid_f_combine = comb_encoder

        self.grid_c_imgs = images_render
        self.grid_c_Ks = Ks_render
        self.grid_c_poses_w2c = poses_w2c_render
        self.grid_c_combine = comb_render

        ## Minghe
        ## LSS方式得到3D volume feature
        dep, dep_conf = predictions["dep"], predictions["dep_conf"]
        seg_pred, seg_conf = predictions["seg"], predictions["seg_conf"]
        rgb_pred, rgb_conf_pred = predictions["rgb"], predictions["rgb_conf"]

        # VGGT heads are returned as (B, N, H, W, C). Convert to channel-first.
        dep = dep.permute(0, 1, 4, 2, 3)          # (B, N, D, H0, W0)
        seg_pred = seg_pred.permute(0, 1, 4, 2, 3)  # (B, N, Cseg, H0, W0)
        rgb_pred = rgb_pred.permute(0, 1, 4, 2, 3)  # (B, N, Crgb, H0, W0)

        B, N, D, H0, W0 = dep.shape
        _, _, Cseg, _, _ = seg_pred.shape
        _, _, Crgb, _, _ = rgb_pred.shape

        # Resize all heads to match the encoder image resolution (keeps geometry consistent).
        dep = F.interpolate(dep.reshape(B * N, D, H0, W0), size=(h, w), mode="bilinear", align_corners=False)
        seg_pred = F.interpolate(seg_pred.reshape(B * N, Cseg, H0, W0), size=(h, w), mode="bilinear", align_corners=False)
        rgb_pred = F.interpolate(rgb_pred.reshape(B * N, Crgb, H0, W0), size=(h, w), mode="bilinear", align_corners=False)

        dep = dep.reshape(B, N, D, h, w)
        seg_pred = seg_pred.reshape(B, N, Cseg, h, w)
        rgb_pred = torch.sigmoid(rgb_pred).reshape(B, N, Crgb, h, w)

        # Distributions
        dep = F.softmax(dep, dim=2)
        seg_pred = F.softmax(seg_pred, dim=2)

        context_mode = str(getattr(self, "lss_context_mode", "vggt_features")).lower()
        if context_mode == "vggt_features":
            # LSS lifts VGGT encoder features into a 3D voxel grid (current default).
            context_2d = self._get_lss_feature_context(self.grid_f_features, target_hw=(h, w))
        elif context_mode in ("legacy_rgb_seg", "rgb_seg_sigma"):
            # Legacy path: stack RGB, segmentation probs, and sigma map as context.
            rgb = rgb_pred[:, :, :3]
            sigma_2d = rgb_pred[:, :, 3:4] if Crgb >= 4 else torch.ones_like(rgb[:, :, :1])
            rgb_w = rgb * sigma_2d
            seg_w = seg_pred * sigma_2d
            context_2d = torch.cat([rgb_w, seg_w, sigma_2d], dim=2)
        else:
            raise ValueError(f"Unsupported lss_context_mode: {context_mode}")

        feature_3d = self.LSS(
            data,
            poses_w2c_encoder,
            dep=dep,
            dep_conf=dep_conf,
            context=context_2d,
        )
        self.feature_3d = feature_3d

        # Store predicted RGB maps so forward() can optionally sample them instead of GT images.
        # (B, N, 3, H, W)
        self.grid_c_rgb_pred = rgb_pred[:, :, :3]

        # Default path: SSCHead predicts sigma + semantic logits in 3D.
        if self.use_ssc_head:
            if self.ssc_head is None:
                in_ch = int(feature_3d.shape[1]) if self.ssc_in_channels is None else int(self.ssc_in_channels)
                num_classes = int(self.ssc_num_classes) if self.ssc_num_classes is not None else int(seg_pred.shape[2])
                base_ch = int(self.ssc_base_channels) if self.ssc_base_channels is not None else 32
                self.ssc_head = SSCHead(
                    in_channels=in_ch,
                    num_classes=num_classes,
                    base_channels=base_ch,
                    out_density_channels=1,
                ).to(feature_3d.device)

            self.sigma_logits_3d, self.sem_logits_3d = self.ssc_head(feature_3d)
        else:
            self.sigma_logits_3d, self.sem_logits_3d = None, None

        self.seg_pred = seg_pred
        self.rgb_pred = rgb_pred
        self.dep_pred = dep
        # self.sigma_3d = sigma_3d

    def _get_lss_feature_context(self, features, target_hw):
        """Return a (B, N, C, H, W) tensor to be used as LSS context.

        The repo stores image features as a multi-scale list; LSS expects a single tensor.
        """
        if isinstance(features, (list, tuple)):
            if len(features) == 0:
                raise ValueError("grid_f_features is empty")
            features = features[0]

        if not torch.is_tensor(features):
            raise TypeError(f"Expected tensor or list/tuple of tensors, got {type(features)}")

        if features.dim() != 5:
            raise ValueError(f"Expected (B,N,C,H,W) feature tensor, got shape {tuple(features.shape)}")

        B, N, C, H, W = features.shape
        th, tw = target_hw
        if (H, W) != (th, tw):
            features_bn = features.reshape(B * N, C, H, W)
            features_bn = F.interpolate(features_bn, size=(th, tw), mode="bilinear", align_corners=False)
            features = features_bn.reshape(B, N, C, th, tw)
        return features
        
    def LSS(self, data, poses_w2c_encoder, dep, dep_conf, context):
        B, N, D, H, W = dep.shape
        _, _, C, _, _ = context.shape

        device = dep.device

        dep_bn = dep.view(B * N, D, H, W)
        context_bn = context.view(B * N, C, H, W)

        debug = bool(data.get("debug_train_diagnostics", False))

        # Splat
        input_size = (H, W)
        frustum = self.create_frustum(self.grid_config, input_size, downsample=1, D=D)

        # Use camera-to-world for geometry (poses_w2c_encoder is world-to-camera).
        poses_c2w_encoder = torch.inverse(poses_w2c_encoder)
        rots = poses_c2w_encoder[..., :3, :3].to(device)
        trans = poses_c2w_encoder[..., :3, 3].to(device)

        # Use the same intrinsics as the renderer/grid sampling.
        intrins = getattr(self, "grid_f_Ks", None)
        if intrins is None:
            raise RuntimeError("Missing intrinsics for LSS: expected self.grid_f_Ks to be set in encode().")
        intrins = intrins.to(device)

        bda = torch.eye(3).view(1, 3, 3).repeat(B, 1, 1).to(device) # 或者 4x4
        # 没有图像增强操作 => post_rots: I; post_trans: zeros
        post_rots = torch.eye(3, device=device).view(1, 1, 3, 3).repeat(B, N, 1, 1) # (B, N, 3, 3)
        post_trans = torch.zeros((B, N, 3), device=device) # (B, N, 3)

        # 4. 计算几何坐标 (Geometry)
        # 这一步计算视锥体中每个点对应的 3D 坐标 (Ego/World frame)
        # 输入参数需对应 batch 维度
        geom = self.get_geometry(
            frustum, rots, trans, intrins, post_rots, post_trans, bda
        )

        if self.lss_mask_inbounds:
            # Convert geometry to voxel axis convention used by grid_config.
            # KITTI camera coords: (x=right, y=down, z=forward)
            # grid_config expects: (x=forward, y=lateral, z=up)
            # Map (x, y, z) -> (x_fwd, y_lat, z_up) = (z, x, -y)
            geom_voxel = torch.stack((geom[..., 2], geom[..., 0], -geom[..., 1]), dim=-1)

            x0, x1, _ = self.grid_config['xbound']
            y0, y1, _ = self.grid_config['ybound']
            z0, z1, _ = self.grid_config['zbound']

            in_bounds = (
                (geom_voxel[..., 0] >= x0) & (geom_voxel[..., 0] < x1) &
                (geom_voxel[..., 1] >= y0) & (geom_voxel[..., 1] < y1) &
                (geom_voxel[..., 2] >= z0) & (geom_voxel[..., 2] < z1)
            ).to(dep.dtype)

            dep_bnd = dep_bn.view(B, N, D, H, W)
            dep_masked = dep_bnd * in_bounds
            mass = dep_masked.sum(dim=2, keepdim=True)

            # Scheme B conditionalization (renormalization) can amplify noise if the in-bounds
            # probability mass is tiny. Add a continuous safety valve controlled by tau.
            eps = 1e-6
            dep_renorm = dep_masked / mass.clamp_min(eps)
            if self.lss_mask_inbounds_tau > 0:
                # alpha in [0, 1]: 0 -> no renorm; 1 -> full renorm
                alpha = (mass / float(self.lss_mask_inbounds_tau)).clamp(0.0, 1.0)
                dep_bnd = alpha * dep_renorm + (1.0 - alpha) * dep_masked
            else:
                dep_bnd = torch.where(mass > 0, dep_renorm, dep_masked)
            dep_bn = dep_bnd.view(B * N, D, H, W)

            if debug:
                self.debug_stats = {
                    **getattr(self, "debug_stats", {}),
                    "dep_inbounds_tau": float(self.lss_mask_inbounds_tau),
                    "dep_inbounds_mass_mean": float(mass.detach().mean().item()),
                    "dep_inbounds_mass_p10": float(torch.quantile(mass.detach().float(), torch.tensor(0.10, device=mass.device)).item()),
                    "dep_inbounds_mass_p50": float(torch.quantile(mass.detach().float(), torch.tensor(0.50, device=mass.device)).item()),
                    "dep_inbounds_mass_p90": float(torch.quantile(mass.detach().float(), torch.tensor(0.90, device=mass.device)).item()),
                    "dep_inbounds_frac_mass_lt_tau": float((mass.detach().float() < float(self.lss_mask_inbounds_tau)).float().mean().item()) if self.lss_mask_inbounds_tau > 0 else 0.0,
                }

        # Lift
        volume = dep_bn.unsqueeze(1) * context_bn.unsqueeze(2)
        volume = volume.view(B, N, -1, D, H, W)
        volume = volume.permute(0, 1, 3, 4, 5, 2)

        # 5. 进行体素池化 (Splat)
        # 输入: volume 必须调整为 (B, N, D, H, W, C) 以匹配代码内部的 reshape 操作

        # 调用 ViewTransformerLSSVoxel 中的 voxel_pooling
        voxel_feature_3d = self.voxel_pooling(geom, volume, self.grid_config, debug=debug)

        # ## 对dep进行voxel pooling, 作为sigma的预测结果
        # frustum_dep = dep.squeeze(1).squeeze(-1) # (B, 1, D, H, W, 1)
        # voxel_dep = self.voxel_pooling(geom, frustum_dep, grid_config)

        # 输出 voxel_feature_3d 即为你需要的 3D Volume
        # 维度通常为 (B, C, X, Y, Z) 或 (B, C, Z, X, Y)，取决于该文件的具体 permute
        # print(voxel_feature_3d.shape) #, voxel_dep.shape)
        return voxel_feature_3d #, voxel_dep
    
    def create_frustum(self, grid_config, input_size, downsample=16, D=None):
        """
        生成视锥体网格 (Frustum Grid)
        Args:
            grid_config: 包含 'dbound': [min, max, step]
            input_size: (H, W) 原始图像大小
            downsample: 特征图下采样倍率 (默认16)
        Returns:
            frustum: (D, H_feat, W_feat, 3) 包含 (u, v, d)
        """
        ogfH, ogfW = input_size
        fH, fW = ogfH // downsample, ogfW // downsample
        
        # 深度网格
        dbound = grid_config['dbound']
        if D is None:
            ds = torch.arange(dbound[0], dbound[1], dbound[2], dtype=torch.float)
        else:
            ds = torch.linspace(dbound[0], dbound[1], int(D), dtype=torch.float)
        ds = ds.view(-1, 1, 1).expand(-1, fH, fW)
        D, _, _ = ds.shape

        # Image grid in normalized [-1, 1] coordinates (matches normalized intrinsics used elsewhere).
        xs = torch.linspace(-1.0, 1.0, fW, dtype=torch.float).view(1, 1, fW).expand(D, fH, fW)
        ys = torch.linspace(-1.0, 1.0, fH, dtype=torch.float).view(1, fH, 1).expand(D, fH, fW)

        # 堆叠 -> (D, H, W, 3)
        frustum = torch.stack((xs, ys, ds), -1)
        return frustum

    def get_geometry(self, frustum, rots, trans, intrins, post_rots=None, post_trans=None, bda=None):
        """
        计算点云几何坐标
        Args:
            frustum: (D, H, W, 3) 来自 create_frustum
            rots: (B, N, 3, 3) 相机外参旋转
            trans: (B, N, 3) 相机外参平移
            intrins: (B, N, 3, 3) 相机内参
            post_rots: (B, N, 3, 3) 可选, 图像增强旋转
            post_trans: (B, N, 3) 可选, 图像增强平移
            bda: (B, 3, 3) or (B, 4, 4) 可选, BEV增强
        Returns:
            points: (B, N, D, H, W, 3) 3D坐标
        """
        B, N, _ = trans.shape
        device = rots.device
        D, H, W, _ = frustum.shape
        
        # 移动 frustum 到 GPU 并扩展 Batch 和 View 维度
        # (D, H, W, 3) -> (B, N, D, H, W, 3)
        points = frustum.to(device).view(1, 1, D, H, W, 3).repeat(B, N, 1, 1, 1, 1)

        # 处理可选参数 (默认无增强)
        if post_rots is None:
            post_rots = torch.eye(3, device=device).view(1, 1, 3, 3).repeat(B, N, 1, 1)
        if post_trans is None:
            post_trans = torch.zeros((B, N, 3), device=device)
        if bda is None:
            bda = torch.eye(3, device=device).view(1, 3, 3).repeat(B, 1, 1)

        # 1. 撤销 2D 数据增强
        points = points - post_trans.view(B, N, 1, 1, 1, 3)
        points = torch.inverse(post_rots).view(B, N, 1, 1, 1, 3, 3).matmul(points.unsqueeze(-1))

        # 2. 图像坐标 (u,v,d) -> 相机坐标 (x,y,z)
        # 变换: x = u*d, y = v*d, z = d
        points = torch.cat((points[:, :, :, :, :, :2] * points[:, :, :, :, :, 2:3],
                            points[:, :, :, :, :, 2:3]), 5)

        # 3. 相机坐标 -> Ego/World 坐标
        # 结合内参逆矩阵和外参矩阵
        inv_intrins = torch.inverse(intrins)
        combine = rots.matmul(inv_intrins)
        # combine = rots.matmul(torch.inverse(intrins))
        points = combine.view(B, N, 1, 1, 1, 3, 3).matmul(points).squeeze(-1)
        points += trans.view(B, N, 1, 1, 1, 3)

        # 4. 应用 BEV 空间增强 (如果有)
        if bda.shape[-1] == 4:
            points = torch.cat((points, torch.ones_like(points[..., :1])), dim=-1)
            points = bda.view(B, 1, 1, 1, 1, 4, 4).matmul(points.unsqueeze(-1)).squeeze(-1)
            points = points[..., :3]
        else:
            points = bda.view(B, 1, 1, 1, 1, 3, 3).matmul(points.unsqueeze(-1)).squeeze(-1)

        return points

    def voxel_pooling(self, geom_feats, x, grid_config, debug: bool = False):
        """
        将特征 splat 到体素网格中 (纯 PyTorch 实现)
        Args:
            geom_feats: (B, N, D, H, W, 3) 3D 坐标
            x: (B, N, D, H, W, C) 特征 Volume
            grid_config: 包含 xbound, ybound, zbound
        Returns:
            final: (B, C, X, Y, Z) 体素特征
        """
        B, N, D, H, W, C = x.shape
        
        # 解析 Grid 参数
        xbound, ybound, zbound = grid_config['xbound'], grid_config['ybound'], grid_config['zbound']
        dx = torch.tensor([row[2] for row in [xbound, ybound, zbound]], device=x.device)
        bx = torch.tensor([row[0] + row[2]/2.0 for row in [xbound, ybound, zbound]], device=x.device)
        nx = torch.tensor([(row[1] - row[0]) / row[2] for row in [xbound, ybound, zbound]], device=x.device).long()

        # 1. 调整特征维度并 Flatten (B, N, D, H, W, C) -> Flatten
        Nprime = B * N * D * H * W
        x = x.reshape(Nprime, C)

        # 2. 将物理坐标转换为网格索引
        # geom_feats: (Nprime, 3)
        geom_flat_raw = geom_feats.view(Nprime, 3)
        # Coordinate convention alignment:
        # KITTI camera coords: (x=right, y=down, z=forward)
        # grid_config expects: (x=forward, y=lateral, z=up)
        # Map (x_cam, y_cam, z_cam) -> (x_fwd, y_lat, z_up) = (z_cam, x_cam, -y_cam)
        geom_flat = torch.stack((geom_flat_raw[:, 2], geom_flat_raw[:, 0], -geom_flat_raw[:, 1]), dim=1)

        if debug:
            gx, gy, gz = geom_flat[:, 0], geom_flat[:, 1], geom_flat[:, 2]
            # Percentiles help distinguish sign flips vs FOV/scale issues.
            try:
                q = torch.tensor([0.01, 0.5, 0.99], device=gz.device)
                gz_q = torch.quantile(gz.float(), q).tolist()
                gy_q = torch.quantile(gy.float(), q).tolist()
                gx_q = torch.quantile(gx.float(), q).tolist()
            except Exception:
                gz_q = gy_q = gx_q = None
            self.debug_stats = {
                **getattr(self, "debug_stats", {}),
                "geom_x_min": float(gx.min().item()),
                "geom_x_max": float(gx.max().item()),
                "geom_y_min": float(gy.min().item()),
                "geom_y_max": float(gy.max().item()),
                "geom_z_min": float(gz.min().item()),
                "geom_z_max": float(gz.max().item()),
                "geom_x_q01_q50_q99": [float(v) for v in gx_q] if gx_q is not None else None,
                "geom_y_q01_q50_q99": [float(v) for v in gy_q] if gy_q is not None else None,
                "geom_z_q01_q50_q99": [float(v) for v in gz_q] if gz_q is not None else None,
                "geom_in_x_ratio": float(((gx >= xbound[0]) & (gx < xbound[1])).float().mean().item()),
                "geom_in_y_ratio": float(((gy >= ybound[0]) & (gy < ybound[1])).float().mean().item()),
                "geom_in_z_ratio": float(((gz >= zbound[0]) & (gz < zbound[1])).float().mean().item()),
            }

        geom_feats = ((geom_flat - (bx - dx / 2.)) / dx).long()
        
        # 3. 构造 Batch 索引并拼接到 geom_feats 前面
        # geom_feats 变成 (batch_idx, x_idx, y_idx, z_idx)
        batch_ix = torch.cat([torch.full([Nprime // B, 1], ix, device=x.device, dtype=torch.long) for ix in range(B)])
        geom_feats = torch.cat((batch_ix, geom_feats), 1)

        # 4. 过滤越界点
        kept = (geom_feats[:, 1] >= 0) & (geom_feats[:, 1] < nx[0]) \
            & (geom_feats[:, 2] >= 0) & (geom_feats[:, 2] < nx[1]) \
            & (geom_feats[:, 3] >= 0) & (geom_feats[:, 3] < nx[2])

        if debug:
            out_x = (geom_feats[:, 1] < 0) | (geom_feats[:, 1] >= nx[0])
            out_y = (geom_feats[:, 2] < 0) | (geom_feats[:, 2] >= nx[1])
            out_z = (geom_feats[:, 3] < 0) | (geom_feats[:, 3] >= nx[2])
            total = int(kept.numel())
            kept_ratio = float(kept.float().mean().item()) if kept.numel() > 0 else 0.0
            self.debug_stats = {
                **getattr(self, "debug_stats", {}),
                "lss_points_total": int(kept.numel()),
                "lss_points_kept": int(kept.sum().item()),
                "lss_kept_ratio": kept_ratio,
                "lss_out_x_ratio": float(out_x.float().mean().item()) if total else 0.0,
                "lss_out_y_ratio": float(out_y.float().mean().item()) if total else 0.0,
                "lss_out_z_ratio": float(out_z.float().mean().item()) if total else 0.0,
                "lss_out_any_ratio": float((out_x | out_y | out_z).float().mean().item()) if total else 0.0,
            }
        
        x = x[kept]
        geom_feats = geom_feats[kept]

        # 5. 特征聚合 (Splat)
        # 计算扁平化索引: index = b*Vol + x*Area + y*Depth + z
        indices = geom_feats[:, 0] * (nx[0] * nx[1] * nx[2]) \
                + geom_feats[:, 1] * (nx[1] * nx[2]) \
                + geom_feats[:, 2] * (nx[2]) \
                + geom_feats[:, 3]
        
        # 初始化输出张量
        final_flat = torch.zeros((B * nx[0] * nx[1] * nx[2], C), device=x.device, dtype=x.dtype)
        # 累加特征
        final_flat.index_add_(0, indices, x)

        if debug:
            try:
                self.debug_stats = {
                    **getattr(self, "debug_stats", {}),
                    "lss_unique_voxels": int(torch.unique(indices).numel()),
                }
            except Exception:
                pass
        
        # 6. Reshape 回 3D Volume
        # (B, X, Y, Z, C)
        final = final_flat.view(B, int(nx[0]), int(nx[1]), int(nx[2]), C)

        # print(final.max().item()) 
        # print(final.min().item())
        
        # 变换为 (B, C, X, Y, Z) 输出
        final = final.permute(0, 4, 1, 2, 3)

        return final


    def sample_features(self, xyz, use_single_featuremap=True):
        n, n_pts, _ = xyz.shape
        n, nv, c, h, w = self.grid_f_features[self._scale].shape

        # if use_single_featuremap:
        #     nv = 1

        xyz = xyz.unsqueeze(1)  # (n, 1, pts, 3)
        ones = torch.ones_like(xyz[..., :1])
        xyz = torch.cat((xyz, ones), dim=-1)
        xyz_projected = ((self.grid_f_poses_w2c[:, :nv, :3, :]) @ xyz.permute(0, 1, 3, 2))
        distance = torch.norm(xyz_projected, dim=-2).unsqueeze(-1)
        xyz_projected = (self.grid_f_Ks[:, :nv] @ xyz_projected).permute(0, 1, 3, 2)
        xy = xyz_projected[:, :, :, [0, 1]]
        z = xyz_projected[:, :, :, 2:3]

        xy = xy / z.clamp_min(EPS)
        invalid = (z <= EPS) | (xy[:, :, :, :1] < -1) | (xy[:, :, :, :1] > 1) | (xy[:, :, :, 1:2] < -1) | (xy[:, :, :, 1:2] > 1)

        if self.code_mode == "z":
            # Get z into [-1, 1] range
            if self.inv_z:
                z = (1 / z.clamp_min(EPS) - 1 / self.d_max) / (1 / self.d_min - 1 / self.d_max)
            else:
                z = (z - self.d_min) / (self.d_max - self.d_min)
            z = 2 * z - 1
            xyz_projected = torch.cat((xy, z), dim=-1)
        elif self.code_mode == "distance":
            if self.inv_z:
                distance = (1 / distance.clamp_min(EPS) - 1 / self.d_max) / (1 / self.d_min - 1 / self.d_max)
            else:
                distance = (distance - self.d_min) / (self.d_max - self.d_min)
            distance = 2 * distance - 1
            xyz_projected = torch.cat((xy, distance), dim=-1)
        xyz_code = self.code_xyz(xyz_projected.view(n * nv * n_pts, -1)).view(n, nv, n_pts, -1)

        feature_map = self.grid_f_features[self._scale][:, :nv]
        # These samples are from different scales
        if self.learn_empty:
            empty_feature_expanded = self.empty_feature.view(1, 1, 1, c).expand(n, nv, n_pts, c)

        sampled_features = F.grid_sample(feature_map.view(n * nv, c, h, w), xy.view(n * nv, 1, -1, 2), mode="bilinear", padding_mode="border", align_corners=False).view(n, nv, c, n_pts).permute(0, 1, 3, 2)

        if self.learn_empty:
            sampled_features[invalid.expand(-1, -1, -1, c)] = empty_feature_expanded[invalid.expand(-1, -1, -1, c)]

        sampled_features = torch.cat((sampled_features, xyz_code), dim=-1)

        # If there are multiple frames with predictions, reduce them.
        # TODO: Technically, this implementations should be improved if we use multiple frames.
        # The reduction should only happen after we perform the unprojection.

        if self.grid_f_combine is not None:
            invalid_groups = []
            sampled_features_groups = []

            for group in self.grid_f_combine:
                if len(group) == 1:
                    invalid_groups.append(invalid[:, group])
                    sampled_features_groups.append(sampled_features[:, group])

                invalid_to_combine = invalid[:, group]
                features_to_combine = sampled_features[:, group]

                indices = torch.min(invalid_to_combine, dim=1, keepdim=True)[1]
                invalid_picked = torch.gather(invalid_to_combine, dim=1, index=indices)
                features_picked = torch.gather(features_to_combine, dim=1, index=indices.expand(-1, -1, -1, features_to_combine.shape[-1]))

                invalid_groups.append(invalid_picked)
                sampled_features_groups.append(features_picked)

            invalid = torch.cat(invalid_groups, dim=1)
            sampled_features = torch.cat(sampled_features_groups, dim=1)

        if use_single_featuremap:
            sampled_features = sampled_features.mean(dim=1)
            invalid = torch.any(invalid, dim=1)

        return sampled_features, invalid

    def sample_colors(self, xyz, imgs=None):
        n, n_pts, _ = xyz.shape
        if imgs is None:
            imgs = self.grid_c_imgs
        n, nv, c, h, w = imgs.shape
        xyz = xyz.unsqueeze(1)                      # (n, 1, pts, 3)
        ones = torch.ones_like(xyz[..., :1])
        xyz = torch.cat((xyz, ones), dim=-1)
        xyz_projected = ((self.grid_c_poses_w2c[:, :, :3, :]) @ xyz.permute(0, 1, 3, 2))
        distance = torch.norm(xyz_projected, dim=-2).unsqueeze(-1)
        xyz_projected = (self.grid_c_Ks @ xyz_projected).permute(0, 1, 3, 2)
        xy = xyz_projected[:, :, :, [0, 1]]
        z = xyz_projected[:, :, :, 2:3]

        # This scales the x-axis into the right range.
        xy = xy / z.clamp_min(EPS)
        invalid = (z <= EPS) | (xy[:, :, :, :1] < -1) | (xy[:, :, :, :1] > 1) | (xy[:, :, :, 1:2] < -1) | (xy[:, :, :, 1:2] > 1)

        sampled_colors = F.grid_sample(imgs.view(n * nv, c, h, w), xy.view(n * nv, 1, -1, 2), mode=self.color_interpolation, padding_mode="border", align_corners=False).view(n, nv, c, n_pts).permute(0, 1, 3, 2)
        assert not torch.any(torch.isnan(sampled_colors))

        if self.grid_c_combine is not None:
            invalid_groups = []
            sampled_colors_groups = []

            for group in self.grid_c_combine:
                if len(group) == 1:
                    invalid_groups.append(invalid[:, group])
                    sampled_colors_groups.append(sampled_colors[:, group])
                    continue

                invalid_to_combine = invalid[:, group]
                colors_to_combine = sampled_colors[:, group]

                indices = torch.min(invalid_to_combine, dim=1, keepdim=True)[1]
                invalid_picked = torch.gather(invalid_to_combine, dim=1, index=indices)
                colors_picked = torch.gather(colors_to_combine, dim=1, index=indices.expand(-1, -1, -1, colors_to_combine.shape[-1]))

                invalid_groups.append(invalid_picked)
                sampled_colors_groups.append(colors_picked)

            invalid = torch.cat(invalid_groups, dim=1)
            sampled_colors = torch.cat(sampled_colors_groups, dim=1)

        if self.return_sample_depth:
            distance = distance.view(n, nv, n_pts, 1)
            sampled_colors = torch.cat((sampled_colors, distance), dim=-1)

        return sampled_colors, invalid

    def forward(self, xyz, coarse=True, viewdirs=None, far=False, only_density=False, predict_segmentation=False):
        """
        Predict (r, g, b, sigma) at world space points xyz.
        Please call encode first!
        :param xyz (B, 3)
        B is batch of points (in rays)
        :param predict_segmentation, if true also return the segmentation distribution for all the points
        :return (B, 4) r g b sigma
        """

        with profiler.record_function("model_inference"):
            n, n_pts, _ = xyz.shape # n = 1, n_pts = 200000, _ = 3
            nv = self.grid_c_imgs.shape[1] # nv = 4

            if self.grid_c_combine is not None:
                nv = len(self.grid_c_combine)

            # (B, C, X, Y, Z) -> (B, C, Z, Y, X)
            B, C_raw, X, Y, Z = self.feature_3d.shape
            x_min, x_max, y_min, y_max, z_min, z_max = self.grid_config['xbound'][0], self.grid_config['xbound'][1], \
                                                        self.grid_config['ybound'][0], self.grid_config['ybound'][1], \
                                                        self.grid_config['zbound'][0], self.grid_config['zbound'][1], \
                                                        
            
            # Coordinate convention alignment:
            # KITTI camera coords: (x=right, y=down, z=forward)
            # grid_config uses (x=forward, y=lateral, z=up)
            # Map (x_cam, y_cam, z_cam) -> (x_fwd, y_lat, z_up) = (z_cam, x_cam, -y_cam)
            xyz_voxel = torch.stack((xyz[..., 2], xyz[..., 0], -xyz[..., 1]), dim=-1)
            grid = xyz_voxel.clone()
            # 归一化公式: 2 * (val - min) / (max - min) - 1
            # grid[..., 0] 是 x，对应 Volume 的最后一维 (Width)
            # grid[..., 1] 是 y，对应 Volume 的倒数第二维 (Height)
            # grid[..., 2] 是 z，对应 Volume 的倒数第三维 (Depth)
            grid[..., 0] = 2 * (grid[..., 0] - x_min) / (x_max - x_min) - 1
            grid[..., 1] = 2 * (grid[..., 1] - y_min) / (y_max - y_min) - 1
            grid[..., 2] = 2 * (grid[..., 2] - z_min) / (z_max - z_min) - 1
            
            grid = grid.view(B, 1, 1, -1, 3)

            # Semantic + density source:
            # - If SSCHead is enabled and available: sample (sigma, sem) from SSC volumes.
            # - Otherwise (v2-style): recover (sigma, seg) directly from the LSS voxel grid channels
            #   when using legacy context that stores [rgb*sigma, seg*sigma, sigma].
            use_ssc = bool(getattr(self, "use_ssc_head", False)) and (self.sigma_logits_3d is not None) and (self.sem_logits_3d is not None)
            if use_ssc:
                volume_sigma = self.sigma_logits_3d.permute(0, 1, 4, 3, 2)
                sampled_sigma_logits = F.grid_sample(volume_sigma, grid, align_corners=True, padding_mode='zeros')
                sampled_sigma_logits = sampled_sigma_logits.view(B, 1, -1).permute(0, 2, 1)
                sigma = F.softplus(sampled_sigma_logits)

                volume_sem = self.sem_logits_3d.permute(0, 1, 4, 3, 2)
                c_sem = volume_sem.shape[1]
                sampled_sem_logits = F.grid_sample(volume_sem, grid, align_corners=True, padding_mode='zeros')
                sampled_sem_logits = sampled_sem_logits.view(B, c_sem, -1).permute(0, 2, 1)
                segs = F.softmax(sampled_sem_logits, dim=2)
            else:
                # Fallback path requires feature_3d channels to be [rgb*sigma, seg*sigma, sigma].
                # If you want this behavior, set:
                #   model_conf.lss_context_mode=legacy_rgb_seg (or rgb_seg_sigma)
                #   model_conf.use_ssc_head=false
                volume_feat_raw = self.feature_3d.permute(0, 1, 4, 3, 2)
                sampled_raw = F.grid_sample(volume_feat_raw, grid, align_corners=True, padding_mode='zeros')
                sampled_raw = sampled_raw.view(B, C_raw, -1).permute(0, 2, 1)
                eps = 1e-6
                raw_density = sampled_raw[..., -1:]
                denom = raw_density + eps

                # Determine semantic channel count from the stored 2D head if available.
                seg_pred = getattr(self, "seg_pred", None)
                num_classes = int(seg_pred.shape[2]) if isinstance(seg_pred, torch.Tensor) and seg_pred.ndim == 5 else None

                if num_classes is None:
                    # Best-effort: assume [rgb*sigma (3), seg*sigma (C), sigma (1)]
                    num_classes = max(int(C_raw) - 4, 0)

                expected = 3 + num_classes + 1
                if int(C_raw) < expected or num_classes <= 0:
                    raise RuntimeError(
                        "SSCHead outputs are missing/disabled, but voxel features do not contain [rgb*sigma, seg*sigma, sigma] channels. "
                        "Enable SSCHead (model_conf.use_ssc_head=true) or use legacy LSS context (model_conf.lss_context_mode=legacy_rgb_seg)."
                    )

                raw_segs = sampled_raw[..., 3:3 + num_classes] / denom
                segs = torch.clamp(raw_segs, 0.0, 1.0)
                sigma = F.softplus(raw_density)
            
            """
            检查采样点是否在 Volume 定义的物理边界内。
            pts: (B, n_pts, 3) 世界坐标
            Return: invalid (B, n_pts, 1) Boolean Tensor
            """
            x, y, z = xyz_voxel[..., 0], xyz_voxel[..., 1], xyz_voxel[..., 2]

            # 判断是否出界
            # 逻辑: 只要有一个轴超出范围，该点就是 invalid
            is_out_x = (x < x_min) | (x > x_max)
            is_out_y = (y < y_min) | (y > y_max)
            is_out_z = (z < z_min) | (z > z_max)

            invalid_voxel = (is_out_x | is_out_y | is_out_z).unsqueeze(-1)

            if not only_density:
                # RGB is either sampled from GT images (S4C-style) or from the predicted RGB maps.
                if self.sample_color:
                    rgb_views, invalid_colors = self.sample_colors(xyz)
                else:
                    rgb_src = getattr(self, "grid_c_rgb_pred", None)
                    if rgb_src is None:
                        raise RuntimeError("Missing grid_c_rgb_pred; call encode() before forward().")
                    rgb_views, invalid_colors = self.sample_colors(xyz, imgs=rgb_src)

                # (n, nv, pts, 3) -> (n, pts, nv*3)
                rgb = rgb_views.permute(0, 2, 1, 3).reshape(n, n_pts, nv * 3)
                invalid_colors = invalid_colors.permute(0, 2, 1, 3).reshape(n, n_pts, nv)

                # Combine voxel-bounds invalid with projection invalid
                invalid = (invalid_colors | invalid_voxel).to(rgb.dtype)
            else:
                rgb = torch.zeros((n, n_pts, nv * 3), device=sigma.device)
                invalid = invalid_voxel.to(sigma.dtype)

            # if self.grid_c_combine is not None:
            #     nv = len(self.grid_c_combine)

            # # Sampled features all has shape: scales [n, n_pts, c + xyz_code]
            # # sampled_features: [1, 200000, 103]
            # # invalid_features: [1, 200000, 1]
            # sampled_features, invalid_features = self.sample_features(xyz, use_single_featuremap=not only_density)                  # invalid features (n, n_pts, 1)
            # sampled_features = sampled_features.reshape(n * n_pts, -1)

            # # [1, 200000, 103]
            # mlp_input = sampled_features.view(n, n_pts, -1)

            # # Camera frustum culling stuff, currently disabled
            # combine_index = None
            # dim_size = None

            # # Run main NeRF network
            # if coarse or self.mlp_fine is None:
            #     # [1, 200000, 1]
            #     mlp_output = self.mlp_coarse(
            #         mlp_input,
            #         combine_inner_dims=(n_pts,),
            #         combine_index=combine_index,
            #         dim_size=dim_size,
            #     )
            # else:
            #     mlp_output = self.mlp_fine(
            #         mlp_input,
            #         combine_inner_dims=(n_pts,),
            #         combine_index=combine_index,
            #         dim_size=dim_size,
            #     )

            # segs = None
            # if predict_segmentation:
            #     # [1, 200000, 19]
            #     segs = self.mlp_segmentation(mlp_input)
            #     # print(next(self.mlp_segmentation.parameters()))
            #     # softmax to get a class distribution
            #     # [1, 200000, 19]
            #     segs = F.softmax(segs, dim=2)
            # # (n, pts, c) -> (n, n_pts, c)
            # # [1, 200000, 1]
            # mlp_output = mlp_output.reshape(n, n_pts, self._d_out)

            # if self.sample_color:
            #     sigma = mlp_output[..., :1]
            #     sigma = F.softplus(sigma)
            #     rgb, invalid_colors = self.sample_colors(xyz)                               # (n, nv, pts, 3)
            # else:
            #     sigma = mlp_output[..., :1]
            #     sigma = F.relu(sigma)
            #     rgb = mlp_output[..., 1:4].reshape(n, 1, n_pts, 3)
            #     rgb = F.sigmoid(rgb)
            #     invalid_colors = invalid_features.unsqueeze(-2)
            #     nv = 1

            # if self.empty_empty:
            #     sigma[invalid_features[..., 0]] = 0
            # # TODO: Think about this!
            # # Since we don't train the colors directly, lets use softplus instead of relu

            # if not only_density:
            #     _, _, _, c = rgb.shape
            #     rgb = rgb.permute(0, 2, 1, 3).reshape(n, n_pts, nv * c)         # (n, pts, nv * 3)
            #     invalid_colors = invalid_colors.permute(0, 2, 1, 3).reshape(n, n_pts, nv)

            #     invalid = invalid_colors | invalid_features                 # Invalid features gets broadcasted to (n, n_pts, nv)
            #     invalid = invalid.to(rgb.dtype)
            # else:
            #     rgb = torch.zeros((n, n_pts, nv * 3), device=sigma.device)
            #     invalid = invalid_features.to(sigma.dtype)

        if predict_segmentation:
            return rgb, invalid, sigma, segs
        return rgb, invalid, sigma
