import math
from copy import copy
from pathlib import Path

import ignite.distributed as idist
import torch
from ignite.contrib.handlers import TensorboardLogger
from ignite.engine import Engine
from matplotlib import pyplot as plt
import numpy as np
from torch import nn
from torch import optim
from torch.nn import functional as F
from torch import profiler
from torchvision.utils import make_grid
import skimage.metrics

import lpips

from datasets.data_util import make_datasets
from datasets.kitti_odom.kitti_odometry_dataset import KittiOdometryDataset
from datasets.kitti_raw.kitti_raw_dataset import KittiRawDataset
from models.common.model.scheduler import make_scheduler
from models.common.render import NeRFRenderer
from models.bts.model.image_processor import make_image_processor, RGBProcessor
from models.bts.model.loss import ReconstructionLoss, compute_errors_l1ssim
from models.bts.model.models_bts import BTSNet
from models.bts.model.ray_sampler import ImageRaySampler, PatchRaySampler, RandomRaySampler
from scripts.inference_setup import render_profile, render_segmentation_profile
from utils.base_trainer import base_training
from utils.metrics import MeanMetric
from utils.plotting import color_tensor, color_segmentation_tensor
from utils.projection_operations import distance_to_z


class BTSWrapper(nn.Module):
    def __init__(self, renderer, config, eval_nvs=False) -> None:
        super().__init__()

        self.renderer = renderer

        self.z_near = config["z_near"]
        self.z_far = config["z_far"]
        self.ray_batch_size = config["ray_batch_size"]
        frames_render = config.get("n_frames_render", 2)
        self.frame_sample_mode = config.get("frame_sample_mode", "default")
        self.loss_from_single_img = config.get("loss_from_single_img", False)

        self.sample_mode = config.get("sample_mode", "random")
        self.patch_size = config.get("patch_size", 16)
        self.use_scales = config.get("use_scales", False)
        self.use_automasking = config.get("use_automasking", False)

        self.prediction_mode = config.get("prediction_mode", "multiscale")

        # If segmentation_mode is None, the pipeline should run in RGB/depth-only mode.
        # This is useful for sweep-style evaluations where segmentation rendering can be expensive.
        self.segmentation_mode = config.get("segmentation_mode", None)


        # Optional depth scaling used for depth *metrics* (not training loss).
        # Useful to avoid degenerate a1/a2/a3 when depth has global scale ambiguity.
        # Supported: None | "median" | "l2" | "learned".
        self.depth_scaling = config.get("depth_scaling", None)
        self._printed_depth_scaling = False

        self.alternating_ratio = config.get("alternating_ratio", None)

        cfg_ip = config.get("image_processor", {})
        self.train_image_processor = make_image_processor(cfg_ip)
        self.val_image_processor = RGBProcessor()

        if type(frames_render) == int:
            self.frames_render = list(range(frames_render))
        else:
            self.frames_render = frames_render
        self.frames = self.frames_render

        if self.sample_mode == "random":
            self.train_sampler = RandomRaySampler(self.ray_batch_size, self.z_near, self.z_far, channels=self.train_image_processor.channels)
        elif self.sample_mode == "patch":
            self.train_sampler = PatchRaySampler(self.ray_batch_size, self.z_near, self.z_far, self.patch_size, channels=self.train_image_processor.channels)
        elif self.sample_mode == "image":
            self.train_sampler = ImageRaySampler(self.z_near, self.z_far, channels=self.train_image_processor.channels)
        else:
            raise NotImplementedError

        if self.use_automasking:
            self.train_sampler.channels += 1

        self.val_sampler = ImageRaySampler(self.z_near, self.z_far)

        self.eval_nvs = eval_nvs
        if self.eval_nvs:
            self.lpips = lpips.LPIPS(net="alex")

        self._counter = 0

    @staticmethod
    def get_loss_metric_names():
        return ["loss", "loss_l2", "loss_mask", "loss_temporal"]

    def forward(self, data):
        data = dict(data)
        images = torch.stack(data["imgs"], dim=1)                           # n, v, c, h, w
        poses = torch.stack(data["poses"], dim=1)                           # n, v, 4, 4 w2c
        projs = torch.stack(data["projs"], dim=1)                           # n, v, 4, 4 (-1, 1)

        depths_list = data.get("depths", [])
        if isinstance(depths_list, (list, tuple)) and len(depths_list) > 0:
            try:
                depths_all = torch.stack(depths_list, dim=1)  # (n, v, 1, h, w)
            except Exception:
                depths_all = None
        else:
            depths_all = None

        do_segmentation = self.segmentation_mode is not None
        if do_segmentation and data.get("segs_gt"):
            segs = torch.stack(data["segs_gt"], dim=1)                      # n, n_segs, h, w
            n_segs = segs.shape[1]
        else:
            segs = None
            n_segs = 0
        vggt_inputs = data["vggt_inputs"]

        n, v, c, h, w = images.shape
        device = images.device

        # Use first frame as keyframe
        to_base_pose = torch.inverse(poses[:, :1, :, :])
        poses = to_base_pose.expand(-1, v, -1, -1) @ poses

        if self.training and self.alternating_ratio is not None:
            step = self._counter % (self.alternating_ratio + 1)
            if step < self.alternating_ratio:
                for params in self.renderer.net.encoder.parameters(True):
                    params.requires_grad_(True)
                for params in self.renderer.net.mlp_coarse.parameters(True):
                    params.requires_grad_(False)
            else:
                for params in self.renderer.net.encoder.parameters(True):
                    params.requires_grad_(False)
                for params in self.renderer.net.mlp_coarse.parameters(True):
                    params.requires_grad_(True)

        if self.training:
            frame_perm = torch.randperm(v)
        else:
            frame_perm = torch.arange(v)

        ids_encoder = [0]
        ids_render = torch.sort(frame_perm[[i for i in self.frames_render if i < v]]).values

        combine_ids = None

        if self.training:
            if self.frame_sample_mode == "only":
                ids_loss = [0]
                ids_render = ids_render[ids_render != 0]
            elif self.frame_sample_mode == "not":
                frame_perm = torch.randperm(v-1) + 1
                ids_loss = torch.sort(frame_perm[[i for i in self.frames_render if i < v-1]]).values
                ids_render = [i for i in range(v) if i not in ids_loss]
            elif self.frame_sample_mode == "stereo":
                if frame_perm[0] < v // 2:
                    ids_loss = list(range(v // 2))
                    ids_render = list(range(v // 2, v))
                else:
                    ids_loss = list(range(v // 2, v))
                    ids_render = list(range(v // 2))
            elif self.frame_sample_mode == "mono":
                split_i = v // 2
                if frame_perm[0] < v // 2:
                    ids_loss = list(range(0, split_i, 2)) + list(range(split_i+1, v, 2))
                    ids_render = list(range(1, split_i, 2)) + list(range(split_i, v, 2))
                else:
                    ids_loss = list(range(1, split_i, 2)) + list(range(split_i, v, 2))
                    ids_render = list(range(0, split_i, 2)) + list(range(split_i + 1, v, 2))
            elif self.frame_sample_mode == "kitti360-mono":
                steps = v // 4
                start_from = 0 if frame_perm[0] < v // 2 else 1

                ids_loss = []
                ids_render = []

                for cam in range(4):
                    ids_loss += [cam * steps + i for i in range(start_from, steps, 2)]
                    ids_render += [cam * steps + i for i in range(1 - start_from, steps, 2)]
                    start_from = 1 - start_from
            elif self.frame_sample_mode.startswith("waymo"):
                num_views = int(self.frame_sample_mode.split("-")[-1])
                steps = v // num_views
                split = steps // 2

                # Predict features from half-left, center, half-right
                ids_encoder = [0, steps, steps * 2]

                # Combine all frames half-left, center, half-right for efficiency reasons
                combine_ids = [(i, steps + i, steps * 2 + i) for i in range(steps)]

                if self.training:
                    step_perm = torch.randperm(steps)
                else:
                    step_perm = torch.arange(steps)
                step_perm = step_perm.tolist()

                ids_loss = sum([[i + j * steps for j in range(num_views)] for i in step_perm[:split]], [])
                ids_render = sum([[i + j * steps for j in range(num_views)] for i in step_perm[split:]], [])

            elif self.frame_sample_mode == "default":
                ids_loss = frame_perm[[i for i in range(v) if frame_perm[i] not in ids_render]]
            else:
                raise NotImplementedError
        else:
            ids_loss = torch.arange(v)
            ids_render = [0]

            if self.frame_sample_mode.startswith("waymo"):
                num_views = int(self.frame_sample_mode.split("-")[-1])
                steps = v // num_views
                split = steps // 2
                # Predict features from half-left, center, half-right
                ids_encoder = [0, steps, steps * 2]
                ids_render = [0, steps, steps * 2]
                combine_ids = [(i, steps + i, steps * 2 + i) for i in range(steps)]

        if self.loss_from_single_img:
            ids_loss = ids_loss[:1]

        ip = self.train_image_processor if self.training else self.val_image_processor

        images_ip = ip(images)
        if self.training and self.use_automasking:
            with profiler.record_function("trainer_automasking"):
                reference_imgs = images_ip.permute(0, 1, 3, 4, 2).view(n, v, h, w, 1, c).expand(-1, -1, -1, -1, len(ids_render), -1) * .5
                render_imgs = images_ip[:, ids_loss].permute(0, 3, 4, 1, 2).view(n, 1, h, w, len(ids_render), c).expand(-1, v, -1, -1, -1, -1) * .5
                errors = compute_errors_l1ssim(reference_imgs, render_imgs).mean(-2).squeeze(-1).unsqueeze(2)
                images_ip = torch.cat((images_ip, errors), dim=2)

        with profiler.record_function("trainer_encode-grid"):
            self.renderer.net.compute_grid_transforms(projs[:, ids_encoder], poses[:, ids_encoder])
            self.renderer.net.encode(data, vggt_inputs, images, projs, poses, ids_encoder=ids_encoder, ids_render=ids_render, images_alt=images_ip, combine_ids=combine_ids)

        # Expose VGGT/LSS depth distribution for optional direct depth supervision.
        # dep_pred is a probability distribution over D depth bins with shape (B, Nenc, D, H, W).
        if hasattr(self.renderer.net, "dep_pred"):
            data["dep_pred"] = self.renderer.net.dep_pred
        data["ids_encoder"] = ids_encoder
        if hasattr(self.renderer.net, "grid_config"):
            data["lss_dbound"] = self.renderer.net.grid_config.get("dbound", None)

        sampler = self.train_sampler if self.training else self.val_sampler

        with profiler.record_function("trainer_sample-rays"):
            if depths_all is not None:
                all_rays, all_rgb_gt, all_depth_gt = sampler.sample(
                    images_ip[:, ids_loss],
                    poses[:, ids_loss],
                    projs[:, ids_loss],
                    depths=depths_all[:, ids_loss],
                )
            else:
                all_rays, all_rgb_gt = sampler.sample(images_ip[:, ids_loss], poses[:, ids_loss], projs[:, ids_loss])
                all_depth_gt = None

        if do_segmentation:
            # Rendering segmentation for *all* frames can be extremely memory heavy in eval/vis
            # because ImageRaySampler will generate rays for every pixel in every frame.
            # For visualization we only need a single-view semantic rendering.
            # Match legacy S4C behavior: in eval/vis, use all sampled views for segmentation.
            # This keeps seg_acc_front/seg_acc_side meaningful for multi-view datasets.
            ids_loss_seg = ids_loss

            with profiler.record_function("trainer_sample_segmentation-rays"):
                # If dataset provides segmentation GT, use it. Otherwise, distill from VGGT 2D seg prediction.
                if segs is None and hasattr(self.renderer.net, "seg_pred"):
                    seg_pred = self.renderer.net.seg_pred  # (n, v, C, h, w)
                    if seg_pred.ndim == 5:
                        segs = torch.argmax(seg_pred[:, ids_loss_seg], dim=2)
                        n_segs = segs.shape[1]

                if segs is not None and segs.ndim == 4:
                    # Align GT/pseudo segs with the frames we sample.
                    try:
                        segs = segs[:, ids_loss_seg]
                        n_segs = segs.shape[1]
                    except Exception:
                        pass

                if segs is not None and n_segs > 0:
                    if depths_all is not None:
                        segmentation_rays, seg_rgb_gt, segmentation_gt, patch_to_image, _ = sampler.sample(
                            images_ip[:, ids_loss_seg],
                            poses[:, ids_loss_seg],
                            projs[:, ids_loss_seg],
                            segs,
                            sample_segs=True,
                            depths=depths_all[:, ids_loss_seg],
                        )
                    else:
                        segmentation_rays, seg_rgb_gt, segmentation_gt, patch_to_image = sampler.sample(
                            images_ip[:, ids_loss_seg],
                            poses[:, ids_loss_seg],
                            projs[:, ids_loss_seg],
                            segs,
                            sample_segs=True,
                        )
                else:
                    segmentation_rays, seg_rgb_gt, segmentation_gt, patch_to_image = None, None, None, None
            data["patch_to_image"] = patch_to_image
        else:
            segmentation_rays, seg_rgb_gt, segmentation_gt = None, None, None
            data["patch_to_image"] = None
        data["fine"] = []
        data["coarse"] = []
        data["segmentation"] = []

        if self.prediction_mode == "multiscale":
            for scale in self.renderer.net.encoder.scales:
                self.renderer.net.set_scale(scale)

                using_fine = self.renderer.renderer.using_fine
                if scale != 0 and using_fine:
                    self.renderer.renderer.using_fine = False
                render_dict = self.renderer(all_rays, want_weights=True, want_alphas=True, want_rgb_samps=True)
                if scale != 0 and using_fine:
                    self.renderer.renderer.using_fine = True

                if "fine" not in render_dict:
                    render_dict["fine"] = dict(render_dict["coarse"])

                render_dict["rgb_gt"] = all_rgb_gt
                render_dict["depth_gt"] = all_depth_gt
                render_dict["rays"] = all_rays

                render_dict = sampler.reconstruct(render_dict)

                data["fine"].append(render_dict["fine"])
                data["coarse"].append(render_dict["coarse"])
                data["rgb_gt"] = render_dict["rgb_gt"]
                data["depth_gt"] = render_dict.get("depth_gt", None)
                data["rays"] = render_dict["rays"]
        else:
            with profiler.record_function("trainer_render"):
                render_dict = self.renderer(all_rays, want_weights=True, want_alphas=True, want_rgb_samps=True)

            if do_segmentation and segmentation_rays is not None:
                with profiler.record_function("trainer_segmentation_render"):
                    render_segmentation_dict = self.renderer(
                        segmentation_rays,
                        want_weights=True,
                        want_alphas=True,
                        want_rgb_samps=True,
                        predict_segmentation=True,
                    )
            else:
                render_segmentation_dict = None

            if "fine" not in render_dict:
                render_dict["fine"] = dict(render_dict["coarse"])
                if render_segmentation_dict is not None:
                    render_segmentation_dict["fine"] = dict(render_segmentation_dict["coarse"])

            render_dict["rgb_gt"] = all_rgb_gt
            render_dict["depth_gt"] = all_depth_gt
            render_dict["rays"] = all_rays

            if render_segmentation_dict is not None:
                render_segmentation_dict["rgb_gt"] = seg_rgb_gt
                render_segmentation_dict["segmentation_gt"] = segmentation_gt
                render_segmentation_dict["segmentation_rays"] = segmentation_rays

                with profiler.record_function("trainer_reconstruct_segmentation"):
                    render_segmentation_dict = sampler.reconstruct(render_segmentation_dict, reconstruct_segmentation=True)

            with profiler.record_function("trainer_reconstruct"):
                render_dict = sampler.reconstruct(render_dict)

            data["fine"].append(render_dict["fine"])
            data["coarse"].append(render_dict["coarse"])
            data["rgb_gt"] = render_dict["rgb_gt"]
            data["depth_gt"] = render_dict.get("depth_gt", None)
            data["rays"] = render_dict["rays"]
            if render_segmentation_dict is not None:
                data["segmentation"].append(render_segmentation_dict["coarse"])
                data["segmentation_rays"] = render_segmentation_dict["segmentation_rays"]
                data["segmentation_gt"] = render_segmentation_dict["segmentation_gt"]
                data["segmentation_rgb_gt"] = render_segmentation_dict["rgb_gt"]

        data["z_near"] = torch.tensor(self.z_near, device=images.device)
        data["z_far"] = torch.tensor(self.z_far, device=images.device)

        # check if we are in evaluation mode
        if self.training is False:
            # TODO: Look at for production/prediction
            data["coarse"][0]["depth"] = distance_to_z(data["coarse"][0]["depth"], projs)
            data["fine"][0]["depth"] = distance_to_z(data["fine"][0]["depth"], projs)

            if do_segmentation and hasattr(self.renderer.net, "seg_pred"):
                data["seg_pred"] = self.renderer.net.seg_pred

                # segmentation metrics
                data.update(self.compute_segmentation_metrics(data))

            # normal metrics
            if len(data["depths"]) > 0:
                data.update(self.compute_depth_metrics(data))
            if self.eval_nvs:
                data.update(self.compute_nvs_metrics(data))

            # TODO: Move this to initialization (this is only for KITTI-360 currently)
            cam_incl_adjust = torch.tensor(
                [[1.0000000, 0.0000000, 0.0000000, 0],
                 [0.0000000, 0.9961947, -0.0871557, 0],
                 [0.0000000, 0.0871557, 0.9961947, 0],
                 [0.0000000, 000000000, 0.0000000, 1]
                 ],
                dtype=torch.float32).view(1, 4, 4)

            # predict the profiles
            data["profiles"] = [render_profile(self.renderer.net, cam_incl_adjust=cam_incl_adjust)]
            if do_segmentation:
                data["segmentation_profiles"] = [render_segmentation_profile(self.renderer.net, cam_incl_adjust)]

        if self.training:
            self._counter += 1

        return data


    def compute_segmentation_metrics(self, data):
        segs_gt_list = data.get("segs_gt", None)
        if not isinstance(segs_gt_list, (list, tuple)) or len(segs_gt_list) == 0:
            z = torch.tensor(0.0)
            return {
                "seg_acc": z.view(1),
                "seg_acc_front": z.view(1),
                "seg_acc_side": z.view(1),
                "seg_acc_kitti_vs_gt": z.view(1),
                "seg_acc_kitti_vs_pred": z.view(1),
            }

        segs_gt = torch.stack(segs_gt_list, dim=1)

        # Most semantic segmentation labelers (KITTI-360 trainId, panoptic-deeplab) use 255 as ignore/void.
        # Metrics should exclude these pixels; otherwise seg_acc can look artificially near-random.
        ignore_label = 255

        # Match S4C behavior when possible: use rendered segmentation (volumetric) for metrics.
        # If eval/vis renders only 1 view (memory-saving), fall back to per-view 2D seg_pred.
        segs_pred = None
        segmentation_list = data.get("segmentation", None)
        num_classes = None
        if isinstance(segmentation_list, (list, tuple)) and len(segmentation_list) > 0:
            segs_pred_proba = segmentation_list[0].get("segs", None)
            if isinstance(segs_pred_proba, torch.Tensor):
                try:
                    # Expected shape after reconstruct: (B, V, H, W, C)
                    if segs_pred_proba.ndim == 5:
                        num_classes = int(segs_pred_proba.shape[-1])
                    segs_pred_render = torch.argmax(segs_pred_proba, dim=-1)
                    if segs_pred_render.ndim == 4:
                        segs_pred = segs_pred_render
                except Exception:
                    segs_pred = None

        seg_pred = data.get("seg_pred", None)
        if isinstance(seg_pred, torch.Tensor) and seg_pred.ndim == 5:
            num_classes = int(seg_pred.shape[2])
            segs_pred_2d = torch.argmax(seg_pred, dim=2)  # (B, V, H, W)
            if segs_pred is None or (segs_pred.ndim == 4 and segs_pred.shape[1] < segs_gt.shape[1]):
                segs_pred = segs_pred_2d

        if segs_pred is None:
            z = torch.tensor(0.0)
            return {
                "seg_acc": z.view(1),
                "seg_acc_front": z.view(1),
                "seg_acc_side": z.view(1),
                "seg_acc_kitti_vs_gt": z.view(1),
                "seg_acc_kitti_vs_pred": z.view(1),
            }

        segs_kitti_gt_list = data.get("segs_kitti_gt", None)
        if isinstance(segs_kitti_gt_list, (list, tuple)) and len(segs_kitti_gt_list) > 0:
            segs_kitti_gt = torch.stack(segs_kitti_gt_list, dim=1)
        else:
            segs_kitti_gt = None

        # Align view dimension if needed.
        if segs_pred.ndim == 4 and segs_gt.ndim == 4 and segs_pred.shape[1] != segs_gt.shape[1]:
            v_min = min(segs_pred.shape[1], segs_gt.shape[1])
            segs_pred = segs_pred[:, :v_min]
            segs_gt = segs_gt[:, :v_min]

        # Compute masked accuracy (ignore void/unlabeled pixels and any out-of-range labels).
        if num_classes is None:
            # Fallback: infer from prediction values.
            try:
                num_classes = int(segs_pred.max().detach().item()) + 1
            except Exception:
                num_classes = None

        valid = (segs_gt != ignore_label)
        if num_classes is not None:
            valid = valid & (segs_gt >= 0) & (segs_gt < num_classes)

        # standard accuracy
        if valid.any():
            acc = segs_pred.eq(segs_gt)[valid].float().mean()
        else:
            acc = torch.tensor(0.0, device=segs_pred.device)

        # front and side separation
        # Notes:
        # - Some datasets return 8 views (2 perspective stereo + 2 fisheye stereo, each with frame_count=2),
        #   where the canonical split is first 4 (front/perspective) vs last 4 (side/fisheye).
        # - KITTI-360 is commonly trained with 4 views (one stereo side disabled), where the natural split
        #   is first 2 (perspective) vs last 2 (fisheye). Previously acc_side stayed 0 in that case.
        n_segs = segs_pred.shape[1]
        n_kitti = segs_kitti_gt.shape[1] if segs_kitti_gt is not None else 0

        if n_segs == 4:
            front_n = 2
        else:
            front_n = min(4, n_segs)

        valid_front = valid[:, :front_n]
        if valid_front.any():
            acc_front = segs_pred[:, :front_n].eq(segs_gt[:, :front_n])[valid_front].float().mean()
        else:
            acc_front = torch.tensor(0.0, device=segs_pred.device)

        if n_segs > front_n:
            valid_side = valid[:, front_n:]
            if valid_side.any():
                acc_side = segs_pred[:, front_n:].eq(segs_gt[:, front_n:])[valid_side].float().mean()
            else:
                acc_side = torch.tensor(0.0, device=segs_pred.device)
        else:
            acc_side = torch.tensor(0.0, device=segs_pred.device)

        # denoising metrics (only if KITTI-360 GT is present)
        if segs_kitti_gt is not None and n_kitti > 0:
            valid_kitti = (segs_kitti_gt != ignore_label)
            if num_classes is not None:
                valid_kitti = valid_kitti & (segs_kitti_gt >= 0) & (segs_kitti_gt < num_classes)

            valid_kitti_vs_gt = valid_kitti & (segs_gt[:, :n_kitti] != ignore_label)
            if valid_kitti_vs_gt.any():
                acc_kitti_vs_gt = segs_kitti_gt.eq(segs_gt[:, :n_kitti])[valid_kitti_vs_gt].float().mean()
            else:
                acc_kitti_vs_gt = torch.tensor(0.0, device=segs_pred.device)

            valid_kitti_vs_pred = valid_kitti
            if valid_kitti_vs_pred.any():
                acc_kitti_vs_pred = segs_kitti_gt.eq(segs_pred[:, :n_kitti])[valid_kitti_vs_pred].float().mean()
            else:
                acc_kitti_vs_pred = torch.tensor(0.0, device=segs_pred.device)
        else:
            acc_kitti_vs_gt = torch.tensor(0.0, device=segs_pred.device)
            acc_kitti_vs_pred = torch.tensor(0.0, device=segs_pred.device)

        metrics_dict = {
            "seg_acc": acc.view(1),
            "seg_acc_front": acc_front.view(1),
            "seg_acc_side": acc_side.view(1),
            "seg_acc_kitti_vs_gt": acc_kitti_vs_gt.view(1),
            "seg_acc_kitti_vs_pred": acc_kitti_vs_pred.view(1)
        }

        return metrics_dict

    def compute_depth_metrics(self, data):
        # TODO: This is only correct for batchsize 1!
        depth_gt = data["depths"][0]
        depth_pred_raw = data["fine"][0]["depth"][:, :1]

        depth_pred_raw = F.interpolate(depth_pred_raw, depth_gt.shape[-2:])

        def _compute(depth_gt_flat, depth_pred_flat):
            thresh = torch.maximum((depth_gt_flat / depth_pred_flat), (depth_pred_flat / depth_gt_flat))
            a1 = (thresh < 1.25).to(torch.float).mean()
            a2 = (thresh < 1.25 ** 2).to(torch.float).mean()
            a3 = (thresh < 1.25 ** 3).to(torch.float).mean()

            rmse = (depth_gt_flat - depth_pred_flat) ** 2
            rmse = rmse.mean() ** 0.5

            rmse_log = (torch.log(depth_gt_flat) - torch.log(depth_pred_flat)) ** 2
            rmse_log = rmse_log.mean() ** 0.5

            abs_rel = torch.mean(torch.abs(depth_gt_flat - depth_pred_flat) / depth_gt_flat)
            sq_rel = torch.mean(((depth_gt_flat - depth_pred_flat) ** 2) / depth_gt_flat)

            return {
                "abs_rel": abs_rel,
                "sq_rel": sq_rel,
                "rmse": rmse,
                "rmse_log": rmse_log,
                "a1": a1,
                "a2": a2,
                "a3": a3,
            }

        # Absolute (no scaling) metrics
        depth_pred_abs = torch.clamp(depth_pred_raw, 1e-3, 80)
        mask = depth_gt != 0

        if not mask.any():
            z = torch.tensor(0.0, device=depth_gt.device)
            return {
                # Legacy keys
                "abs_rel": z.view(1),
                "sq_rel": z.view(1),
                "rmse": z.view(1),
                "rmse_log": z.view(1),
                "a1": z.view(1),
                "a2": z.view(1),
                "a3": z.view(1),
                # Explicit keys
                "abs_rel_abs": z.view(1),
                "sq_rel_abs": z.view(1),
                "rmse_abs": z.view(1),
                "rmse_log_abs": z.view(1),
                "a1_abs": z.view(1),
                "a2_abs": z.view(1),
                "a3_abs": z.view(1),
                "abs_rel_scaled": z.view(1),
                "sq_rel_scaled": z.view(1),
                "rmse_scaled": z.view(1),
                "rmse_log_scaled": z.view(1),
                "a1_scaled": z.view(1),
                "a2_scaled": z.view(1),
                "a3_scaled": z.view(1),
            }

        depth_gt_flat = depth_gt[mask]
        depth_pred_abs_flat = depth_pred_abs[mask]
        m_abs = _compute(depth_gt_flat, depth_pred_abs_flat)

        # Optional scale alignment for metrics (same spirit as models/bts/evaluator.py).
        scaling_value = None
        depth_gt_scaled = depth_gt
        if self.depth_scaling in ("median", "l2", "learned"):
            mask_scale = depth_gt > 0
            if mask_scale.any():
                if self.depth_scaling == "learned":
                    # Use the model-provided learnable depth scale (gamma) if present.
                    # This keeps metrics consistent with losses/visualizations that use data["depth_scale"].
                    ds = data.get("depth_scale", None)
                    if ds is not None and torch.isfinite(ds).all():
                        scaling_value = ds.detach()
                        depth_gt_scaled = depth_gt * ds
                        depth_pred_scaled_raw = depth_pred_raw
                elif self.depth_scaling == "median":
                    denom = torch.median(depth_pred_raw[mask_scale])
                    if torch.isfinite(denom) and denom.abs() > 0:
                        scaling = torch.median(depth_gt[mask_scale]) / denom
                        scaling_value = scaling.detach()
                        depth_pred_scaled_raw = scaling * depth_pred_raw
                elif self.depth_scaling == "l2":
                    depth_gt_ = depth_gt[mask_scale]
                    depth_pred_ = depth_pred_raw[mask_scale]
                    depth_pred_ = torch.stack((depth_pred_, torch.ones_like(depth_pred_)), dim=-1)
                    x = torch.linalg.lstsq(
                        depth_pred_.to(torch.float32),
                        depth_gt_.unsqueeze(-1).to(torch.float32),
                    ).solution.squeeze()
                    scaling_value = x.detach()
                    depth_pred_scaled_raw = depth_pred_raw * x[0] + x[1]
        else:
            depth_pred_scaled_raw = depth_pred_raw

        if scaling_value is None:
            depth_pred_scaled_raw = depth_pred_raw

        # Print scaling once (rank 0 only) to confirm scale ambiguity magnitude.
        if (
            (self.depth_scaling in ("median", "l2", "learned"))
            and (scaling_value is not None)
            and (not self._printed_depth_scaling)
            and (idist.get_rank() == 0)
        ):
            if self.depth_scaling == "learned":
                try:
                    print(f"[depth_scaling=learned] gamma={float(scaling_value.item()):.6f}")
                except Exception:
                    print("[depth_scaling=learned] gamma=<unprintable>")
            elif self.depth_scaling == "median":
                try:
                    print(f"[depth_scaling=median] scale={float(scaling_value.item()):.6f}")
                except Exception:
                    print("[depth_scaling=median] scale=<unprintable>")
            else:
                # l2 returns x=[a,b] for depth_pred' = a*depth_pred + b
                try:
                    a = float(scaling_value[0].item())
                    b = float(scaling_value[1].item())
                    print(f"[depth_scaling=l2] a={a:.6f} b={b:.6f}")
                except Exception:
                    print("[depth_scaling=l2] params=<unprintable>")
            self._printed_depth_scaling = True

        # Scaled metrics (if scaling is disabled/unavailable, equals absolute metrics)
        depth_pred_scaled = torch.clamp(depth_pred_scaled_raw, 1e-3, 80)
        depth_pred_scaled_flat = depth_pred_scaled[mask]
        depth_gt_scaled_flat = depth_gt_scaled[mask]
        m_scaled = _compute(depth_gt_scaled_flat, depth_pred_scaled_flat)

        # Legacy keys: scaled if configured and available, else absolute.
        # Include "learned" so metrics (a1/a2/a3) match evaluator.py and exp configs.
        legacy = m_scaled if (self.depth_scaling in ("median", "l2", "learned") and scaling_value is not None) else m_abs

        return {
            # Legacy keys
            "abs_rel": legacy["abs_rel"].view(1),
            "sq_rel": legacy["sq_rel"].view(1),
            "rmse": legacy["rmse"].view(1),
            "rmse_log": legacy["rmse_log"].view(1),
            "a1": legacy["a1"].view(1),
            "a2": legacy["a2"].view(1),
            "a3": legacy["a3"].view(1),
            # Explicit absolute
            "abs_rel_abs": m_abs["abs_rel"].view(1),
            "sq_rel_abs": m_abs["sq_rel"].view(1),
            "rmse_abs": m_abs["rmse"].view(1),
            "rmse_log_abs": m_abs["rmse_log"].view(1),
            "a1_abs": m_abs["a1"].view(1),
            "a2_abs": m_abs["a2"].view(1),
            "a3_abs": m_abs["a3"].view(1),
            # Explicit scaled
            "abs_rel_scaled": m_scaled["abs_rel"].view(1),
            "sq_rel_scaled": m_scaled["sq_rel"].view(1),
            "rmse_scaled": m_scaled["rmse"].view(1),
            "rmse_log_scaled": m_scaled["rmse_log"].view(1),
            "a1_scaled": m_scaled["a1"].view(1),
            "a2_scaled": m_scaled["a2"].view(1),
            "a3_scaled": m_scaled["a3"].view(1),
        }

    def compute_nvs_metrics(self, data):
        # TODO: This is only correct for batchsize 1!
        # Following tucker et al. and others, we crop 5% on all sides

        # idx of stereo frame (the target frame is always the "stereo" frame).
        sf_id = data["rgb_gt"].shape[1] // 2

        imgs_gt = data["rgb_gt"][:1, sf_id:sf_id+1]
        imgs_pred = data["fine"][0]["rgb"][:1, sf_id:sf_id+1]

        imgs_gt = imgs_gt.squeeze(0).permute(0, 3, 1, 2)
        imgs_pred = imgs_pred.squeeze(0).squeeze(-2).permute(0, 3, 1, 2)

        n, c, h, w = imgs_gt.shape
        y0 = int(math.ceil(0.05 * h))
        y1 = int(math.floor(0.95 * h))
        x0 = int(math.ceil(0.05 * w))
        x1 = int(math.floor(0.95 * w))

        imgs_gt = imgs_gt[:, :, y0:y1, x0:x1]
        imgs_pred = imgs_pred[:, :, y0:y1, x0:x1]

        imgs_gt_np = imgs_gt.detach().squeeze().permute(1, 2, 0).cpu().numpy()
        imgs_pred_np = imgs_pred.detach().squeeze().permute(1, 2, 0).cpu().numpy()

        ssim_score = skimage.metrics.structural_similarity(imgs_pred_np, imgs_gt_np, multichannel=True, data_range=1)
        psnr_score = skimage.metrics.peak_signal_noise_ratio(imgs_pred_np, imgs_gt_np, data_range=1)
        lpips_score = self.lpips(imgs_pred, imgs_gt, normalize=False).mean()

        metrics_dict = {
            "ssim": torch.tensor([ssim_score], device=imgs_gt.device),
            "psnr": torch.tensor([psnr_score], device=imgs_gt.device),
            "lpips": torch.tensor([lpips_score], device=imgs_gt.device)
        }
        return metrics_dict


def training(local_rank, config):
    return base_training(local_rank, config, get_dataflow, initialize, get_metrics, visualize)


def get_dataflow(config, logger=None):
    # - Get train/test datasets
    if idist.get_local_rank() > 0:
        # Ensure that only local rank 0 download the dataset
        # Thus each node will download a copy of the dataset
        idist.barrier()

    mode = config.get("mode", "depth")

    train_dataset, test_dataset = make_datasets(config["data"])
    vis_dataset = copy(test_dataset)

    # Optionally enable depth loading during training.
    # Needed for:
    # - depth supervision losses (lambda_depth_supervision, lambda_depth_l1)
    # - rendering depth distillation (lambda_render_depth)
    loss_cfg = config.get("loss", {}) or {}
    depth_sup_w = float(loss_cfg.get("lambda_depth_supervision", 0) or 0)
    depth_l1_w = float(loss_cfg.get("lambda_depth_l1", 0) or 0)
    render_depth_w = float(loss_cfg.get("lambda_render_depth", 0) or 0)
    if (depth_sup_w > 0 or depth_l1_w > 0 or render_depth_w > 0) and hasattr(train_dataset, "return_depth"):
        train_dataset.return_depth = True

    # Change eval dataset to only use a single prediction and to return gt depth.
    test_dataset.frame_count = 1 if isinstance(train_dataset, KittiRawDataset) or isinstance(train_dataset, KittiOdometryDataset) else 2
    test_dataset._left_offset = 0
    # commented out as if not we only get the left half for our validation
    # test_dataset.return_stereo = mode == "nvs"
    test_dataset.return_depth = True
    test_len_cap = int(config.get("test_length", 256))
    test_dataset.length = min(test_len_cap, test_dataset.length)

    # Change visualisation dataset
    vis_dataset.length = 1
    vis_dataset._skip = 12 if isinstance(train_dataset, KittiRawDataset) or isinstance(train_dataset, KittiOdometryDataset) else 50
    vis_dataset.return_depth = True

    if idist.get_local_rank() == 0:
        # Ensure that only local rank 0 download the dataset
        idist.barrier()

    # Setup data loader also adapted to distributed config: nccl, gloo, xla-tpu
    train_loader = idist.auto_dataloader(train_dataset, batch_size=config["batch_size"], num_workers=config["num_workers"], shuffle=True, drop_last=True)
    test_loader = idist.auto_dataloader(test_dataset, batch_size=1, num_workers=config["num_workers"], shuffle=False)
    vis_loader = idist.auto_dataloader(vis_dataset, batch_size=1, num_workers=config["num_workers"], shuffle=False)

    return train_loader, test_loader, vis_loader


def get_metrics(config, device):
    names = ["abs_rel", "sq_rel", "rmse", "rmse_log", "a1", "a2", "a3"]
    names += [
        "abs_rel_abs",
        "sq_rel_abs",
        "rmse_abs",
        "rmse_log_abs",
        "a1_abs",
        "a2_abs",
        "a3_abs",
        "abs_rel_scaled",
        "sq_rel_scaled",
        "rmse_scaled",
        "rmse_log_scaled",
        "a1_scaled",
        "a2_scaled",
        "a3_scaled",
    ]
    if config.get("mode", "depth") == "nvs":
        names += ["ssim", "psnr", "lpips"]

    if config.get("segmentation_mode", None):
        names += ["seg_acc", "seg_acc_front", "seg_acc_side", "seg_acc_kitti_vs_gt", "seg_acc_kitti_vs_pred"]

    metrics = {name: MeanMetric((lambda n: lambda x: x["output"][n])(name), device) for name in names}
    return metrics


def initialize(config: dict, logger=None):
    arch = config["model_conf"].get("arch", "BTSNet")
    net = globals()[arch](config["model_conf"])
    renderer = NeRFRenderer.from_conf(config["renderer"])
    renderer = renderer.bind_parallel(net, gpus=None).eval()

    mode = config.get("mode", "depth")

    model = BTSWrapper(
        renderer,
        config["model_conf"],
        mode == "nvs"
    )

    model = idist.auto_model(model)

    optimizer = optim.Adam(model.parameters(), lr=config["learning_rate"])
    optimizer = idist.auto_optim(optimizer)

    lr_scheduler = make_scheduler(config.get("scheduler", {}), optimizer)

    criterion = ReconstructionLoss(config["loss"], config["model_conf"].get("use_automasking", False))

    return model, optimizer, criterion, lr_scheduler


def visualize(engine: Engine, logger: TensorboardLogger, step: int, tag: str):
    print("Visualizing")

    data = engine.state.output["output"]
    writer = logger.writer

    images = torch.stack(data["imgs"], dim=1).detach()[0]
    recon_imgs = data["fine"][0]["rgb"].detach()[0]
    recon_depths = [f["depth"].detach()[0] for f in data["fine"]]

    # Optional: visualize DA3 pseudo depth (scaled by learnable gamma) next to rendered depth.
    depth_scale = data.get("depth_scale", None)
    if depth_scale is None:
        depth_scale = torch.tensor(1.0, device=recon_depths[0].device)
    try:
        depth_scale_value = float(depth_scale.detach().item())
    except Exception:
        depth_scale_value = None

    depths_list = data.get("depths", [])
    if isinstance(depths_list, (list, tuple)) and len(depths_list) > 0:
        try:
            depths_full = torch.stack(depths_list, dim=1).detach()[0]  # (v, 1, h, w)
        except Exception:
            depths_full = None
    else:
        depths_full = None

    # depth_profile = data["coarse"][0]["weights"].detach()[0]
    depth_profile = data["coarse"][0]["alphas"].detach()[0]
    alphas = data["coarse"][0]["alphas"].detach()[0]
    invalids = data["coarse"][0]["invalid"].detach()[0]

    z_near = data["z_near"]
    z_far = data["z_far"]

    take_n = min(images.shape[0], 12)

    _, c, h, w = images.shape
    nv = recon_imgs.shape[0]

    images = images[:take_n]
    images = images * .5 + .5

    recon_imgs = recon_imgs.view(nv, h, w, -1, c)
    recon_imgs = recon_imgs[:take_n]
    # Aggregate recon_imgs by taking the mean
    recon_imgs = recon_imgs.mean(dim=-2).permute(0, 3, 1, 2)

    recon_mse = (((images - recon_imgs) ** 2) / 2).mean(dim=1).clamp(0, 1)
    recon_mse = color_tensor(recon_mse, cmap="plasma").permute(0, 3, 1, 2)

    recon_depths = [(1 / d[:take_n].clamp_min(1e-6) - 1 / z_far) / (1 / z_near - 1 / z_far) for d in recon_depths]
    recon_depths = [color_tensor(d.squeeze(1).clamp(0, 1), cmap="plasma").permute(0, 3, 1, 2) for d in recon_depths]

    if depths_full is not None:
        da3_depth = depths_full[:take_n]
        da3_depth_scaled = da3_depth * depth_scale
        # Visualize in the same inverse-depth normalization used for rendered depth.
        da3_depth_vis = (1 / da3_depth_scaled.clamp_min(1e-6) - 1 / z_far) / (1 / z_near - 1 / z_far)
        # Mask invalid DA3 depths (zeros) to 0 for stable visualization.
        da3_depth_vis = torch.where(da3_depth > 0, da3_depth_vis, torch.zeros_like(da3_depth_vis))
        da3_depth_vis = color_tensor(da3_depth_vis.squeeze(1).clamp(0, 1), cmap="plasma").permute(0, 3, 1, 2)
    else:
        da3_depth_vis = None

    depth_profile = depth_profile[:take_n][:, [h//4, h//2, 3*h//4], :, :].view(take_n*3, w, -1).permute(0, 2, 1)
    depth_profile = depth_profile.clamp_min(0) / depth_profile.max()
    depth_profile = color_tensor(depth_profile, cmap="plasma").permute(0, 3, 1, 2)

    alphas = alphas[:take_n]

    alphas += 1e-5

    ray_density = alphas / alphas.sum(dim=-1, keepdim=True)
    ray_entropy = -(ray_density * torch.log(ray_density)).sum(-1) / (math.log2(alphas.shape[-1]))
    ray_entropy = color_tensor(ray_entropy, cmap="plasma").permute(0, 3, 1, 2)

    alpha_sum = (alphas.sum(dim=-1) / alphas.shape[-1]).clamp(-1)
    alpha_sum = color_tensor(alpha_sum, cmap="plasma").permute(0, 3, 1, 2)

    invalids = invalids[:take_n]
    if not invalids.is_floating_point():
        invalids = invalids.float()
    invalids = invalids.mean(-2).mean(-1)
    invalids = color_tensor(invalids, cmap="plasma").permute(0, 3, 1, 2)

    # Write images
    nrow = int(take_n ** .5)

    # Segmentation plotting (optional; can be missing in depth-only configs)
    has_seg_gt = isinstance(data.get("segs_gt", None), (list, tuple)) and (len(data.get("segs_gt", [])) > 0)
    has_seg_pred = isinstance(data.get("segmentation", None), (list, tuple)) and (len(data.get("segmentation", [])) > 0)
    has_profiles = ("profiles" in data) and isinstance(data.get("profiles"), (list, tuple)) and (len(data.get("profiles", [])) > 0)
    has_seg_profiles = ("segmentation_profiles" in data) and isinstance(data.get("segmentation_profiles"), (list, tuple)) and (len(data.get("segmentation_profiles", [])) > 0)

    seg_horizontal_density = torch.stack([make_grid(depth_profile[i * 3:(i + 1) * 3], nrow=1) for i in range(take_n)], dim=0)

    if has_seg_pred:
        if has_seg_gt:
            segmentation_gt = torch.stack(data["segs_gt"], dim=0).detach().squeeze(1)  # (n, h, w)
        else:
            segmentation_gt = None
        segs_kitti_gt = data.get("segs_kitti_gt", [])
        if isinstance(segs_kitti_gt, (list, tuple)) and len(segs_kitti_gt) > 0:
            segmentation_kitti_gt = torch.stack(segs_kitti_gt, dim=0).detach().squeeze(1)  # (n, h, w)
        else:
            segmentation_kitti_gt = None

        segmentation = (data["segmentation"][0]["segs"].detach()[0]).permute(0, 3, 1, 2)  # (n, n_classes, h, w)
        n_seg = segmentation.shape[0]
        segmentation = torch.argmax(segmentation, dim=1)  # (n, h, w)

        segmentation = torch.tensor(color_segmentation_tensor(segmentation)).permute(0, 3, 1, 2)
        if segmentation_gt is not None:
            segmentation_gt = torch.tensor(color_segmentation_tensor(segmentation_gt)).permute(0, 3, 1, 2)
        if segmentation_kitti_gt is not None:
            segmentation_kitti_gt = torch.tensor(color_segmentation_tensor(segmentation_kitti_gt)).permute(0, 3, 1, 2)

        n_row_seg = max(int(n_seg ** .5), 1)
        segmentation_grid = make_grid(segmentation, nrow=n_row_seg)
        seg_horizontal_density_grid = make_grid(seg_horizontal_density, nrow=n_row_seg)

        if segmentation_gt is not None:
            segmentation_gt_grid = make_grid(segmentation_gt, nrow=n_row_seg)
            writer.add_image(f"{tag}/segmentation_gt", segmentation_gt_grid.cpu(), global_step=step)
        if segmentation_kitti_gt is not None:
            segmentation_kitti_gt_grid = make_grid(segmentation_kitti_gt, nrow=n_row_seg)
            writer.add_image(f"{tag}/segmentation_kitti_gt", segmentation_kitti_gt_grid.cpu(), global_step=step)
        # Required comparison: SSCHead-rendered semantics.
        writer.add_image(f"{tag}/rendered_semantics", segmentation_grid.cpu(), global_step=step)
        writer.add_image(f"{tag}/segmentation_horizontal_density", seg_horizontal_density_grid.cpu(), global_step=step)

    if has_profiles:
        profiles = torch.stack(data["profiles"], dim=0)
        profiles = color_tensor(profiles, cmap="magma", norm=True)
        profiles_grid = make_grid(profiles).permute(2, 0, 1)
        writer.add_image(f"{tag}/profiles", profiles_grid.cpu(), global_step=step)

    if has_seg_profiles:
        segmentation_profiles = torch.stack(data["segmentation_profiles"], dim=0)
        segmentation_profiles = torch.tensor(color_segmentation_tensor(segmentation_profiles))
        segmentation_profiles_grid = make_grid(segmentation_profiles).permute(2, 0, 1)
        writer.add_image(f"{tag}/profiles_segmentation", segmentation_profiles_grid.cpu(), global_step=step)

    images_grid = make_grid(images, nrow=nrow)
    recon_imgs_grid = make_grid(recon_imgs, nrow=nrow)
    recon_depths_grid = [make_grid(d, nrow=nrow) for d in recon_depths]
    depth_profile_grid = make_grid(depth_profile, nrow=nrow)
    ray_entropy_grid = make_grid(ray_entropy, nrow=nrow)
    alpha_sum_grid = make_grid(alpha_sum, nrow=nrow)
    recon_mse_grid = make_grid(recon_mse, nrow=nrow)
    invalids_grid = make_grid(invalids, nrow=nrow)

    writer.add_image(f"{tag}/input_im", images_grid.cpu(), global_step=step)
    writer.add_image(f"{tag}/recon_im", recon_imgs_grid.cpu(), global_step=step)
    for i, d in enumerate(recon_depths_grid):
        # Required comparison: SSCHead-rendered depth.
        name = "rendered_depth" if i == 0 else f"rendered_depth_{i}"
        writer.add_image(f"{tag}/{name}", d.cpu(), global_step=step)

    if da3_depth_vis is not None:
        da3_depth_grid = make_grid(da3_depth_vis, nrow=nrow)
        # Use a stable tag name so TensorBoard shows a single evolving panel.
        # The current gamma is already logged as a scalar (`loss-train/depth_scale`).
        writer.add_image(f"{tag}/scaled_da3_depth", da3_depth_grid.cpu(), global_step=step)
    writer.add_image(f"{tag}/depth_profile", depth_profile_grid.cpu(), global_step=step)
    writer.add_image(f"{tag}/ray_entropy", ray_entropy_grid.cpu(), global_step=step)
    writer.add_image(f"{tag}/alpha_sum", alpha_sum_grid.cpu(), global_step=step)
    writer.add_image(f"{tag}/recon_mse", recon_mse_grid.cpu(), global_step=step)
    writer.add_image(f"{tag}/invalids", invalids_grid.cpu(), global_step=step)
