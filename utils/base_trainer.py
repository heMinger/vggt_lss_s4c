import json
import math
import os
import shlex
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Union

from omegaconf import OmegaConf

import ignite
import ignite.distributed as idist
import torch
from ignite.contrib.engines import common
from ignite.contrib.handlers import TensorboardLogger
from ignite.contrib.handlers.base_logger import BaseHandler
from ignite.engine import Engine, Events, EventEnum
from ignite.handlers import Checkpoint, DiskSaver, global_step_from_engine
from ignite.handlers.terminate_on_nan import TerminateOnNan
from ignite.utils import manual_seed, setup_logger
from torch.cuda.amp import autocast, GradScaler

from utils.array_operations import to
from utils.metrics import MeanMetric



def base_training(local_rank, config, get_dataflow, initialize, get_metrics, visualize):

    # Optional autograd anomaly detection (very slow). Enable only for debugging.
    torch.autograd.set_detect_anomaly(bool(config.get("detect_anomaly", False)))

    # copy the segmentation mode to the data and model_conf part of the config
    config['data']['segmentation_mode'] = config.get("segmentation_mode", None)
    config['model_conf']['segmentation_mode'] = config.get("segmentation_mode", None)

    rank = idist.get_rank()
    manual_seed(config["seed"] + rank)
    device = idist.device()

    logger = setup_logger(name=config["name"])

    log_basic_info(logger, config)

    output_path = config["output_path"]
    if rank == 0:
        if config["stop_iteration"] is None:
            now = datetime.now().strftime("%Y%m%d-%H%M%S")
        else:
            now = f"stop-on-{config['stop_iteration']}"

        folder_name = f"{config['name']}_backend-{idist.backend()}-{idist.get_world_size()}_{now}"
        output_path = Path(output_path) / folder_name
        if not output_path.exists():
            output_path.mkdir(parents=True)
        config["output_path"] = output_path.as_posix()
        logger.info(f"Output path: {config['output_path']}")

        if "cuda" in device.type:
            config["cuda device name"] = torch.cuda.get_device_name(local_rank)

    # Setup dataflow, model, optimizer, criterion
    loaders = get_dataflow(config, logger)
    if len(loaders) == 2:
        train_loader, test_loader = loaders
        vis_loader = None
    else:
        train_loader, test_loader, vis_loader = loaders

    if hasattr(train_loader, "dataset"):
        logger.info(f"Dataset length: Train: {len(train_loader.dataset)}, Test: {len(test_loader.dataset)}")

    config["num_iters_per_epoch"] = len(train_loader)
    model, optimizer, criterion, lr_scheduler = initialize(config, logger)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params

    logger.info(f"Model parameters: {total_params}")
    logger.info(
        f"Trainable parameters: {trainable_params}"
        + (f" ({(trainable_params / total_params):.2%})" if total_params > 0 else "")
    )
    logger.info(f"Frozen parameters: {frozen_params}")

    # Let's now setup evaluator engine to perform model's validation and compute metrics
    metrics = get_metrics(config, device)
    metrics_loss = {k: MeanMetric((lambda y: lambda x: x["loss_dict"][y])(k)) for k in criterion.get_loss_metric_names()}

    loss_during_validation = config.get("loss_during_validation", True)
    if loss_during_validation:
        eval_metrics = {**metrics, **metrics_loss}
    else:
        eval_metrics = metrics

    # Create trainer for current task
    trainer = create_trainer(model, optimizer, criterion, lr_scheduler, train_loader.sampler if hasattr(train_loader, "sampler") else None, config, logger, metrics={})

    # We define two evaluators as they wont have exactly similar roles:
    # - `evaluator` will save the best model based on validation score
    evaluator = create_evaluator(model, metrics=eval_metrics, criterion=criterion if loss_during_validation else None, config=config)

    if vis_loader is not None:
        visualizer = create_evaluator(model, metrics=eval_metrics, criterion=criterion if loss_during_validation else None, config=config)
    else:
        visualizer = None

    def run_validation(engine):
        epoch = trainer.state.epoch
        state = evaluator.run(test_loader)
        log_metrics(logger, epoch, state.times["COMPLETED"], "Test", state.metrics)

    def run_visualization(engine):
        epoch = trainer.state.epoch
        state = visualizer.run(vis_loader)
        log_metrics(logger, epoch, state.times["COMPLETED"], "Vis", state.metrics)

    def _unique_path(path: Path) -> Path:
        if not path.exists():
            return path
        stem = path.stem
        suffix = path.suffix
        parent = path.parent
        for i in range(1, 10_000):
            cand = parent / f"{stem}_{i}{suffix}"
            if not cand.exists():
                return cand
        raise RuntimeError(f"Unable to find a free filename for: {path.as_posix()}")

    if rank == 0:
        # Persist the exact launch command and the resolved config next to checkpoints.
        # Hydra writes into its own run dir, but we also keep a copy in the
        # checkpoint/output folder for portability when moving or syncing runs.
        out_dir = Path(config["output_path"])

        def _shlex_join(argv: list[str]) -> str:
            if hasattr(shlex, "join"):
                return shlex.join(argv)
            return " ".join(shlex.quote(a) for a in argv)

        try:
            cmd = _shlex_join(sys.argv)
        except Exception:
            cmd = " ".join(map(str, sys.argv))

        cmd_fp = _unique_path(out_dir / "run_command.txt")
        cmd_fp.write_text(cmd + "\n", encoding="utf-8")

        argv_fp = _unique_path(out_dir / "run_argv.json")
        argv_fp.write_text(json.dumps({"argv": sys.argv}, indent=2), encoding="utf-8")

        cfg_container = OmegaConf.to_container(config, resolve=True)
        cfg_json_fp = _unique_path(out_dir / "run_config_resolved.json")
        cfg_json_fp.write_text(json.dumps(cfg_container, indent=2), encoding="utf-8")

        cfg_yaml_fp = _unique_path(out_dir / "run_config_resolved.yaml")
        cfg_yaml_fp.write_text(OmegaConf.to_yaml(config, resolve=True), encoding="utf-8")

    eval_use_iters = config.get("eval_use_iters", False)
    vis_use_iters = config.get("vis_use_iters", False)

    run_validation_on_completed = config.get("run_validation_on_completed", True)
    run_visualization_on_completed = config.get("run_visualization_on_completed", True)

    if not eval_use_iters:
        if run_validation_on_completed:
            trainer.add_event_handler(Events.EPOCH_COMPLETED(every=config["validate_every"]) | Events.COMPLETED, run_validation)
        else:
            trainer.add_event_handler(Events.EPOCH_COMPLETED(every=config["validate_every"]), run_validation)
    else:
        if run_validation_on_completed:
            trainer.add_event_handler(Events.ITERATION_COMPLETED(every=config["validate_every"]) | Events.COMPLETED, run_validation)
        else:
            trainer.add_event_handler(Events.ITERATION_COMPLETED(every=config["validate_every"]), run_validation)

    if visualizer:
        if not vis_use_iters:
            if run_visualization_on_completed:
                trainer.add_event_handler(Events.EPOCH_COMPLETED(every=config["visualize_every"]) | Events.COMPLETED, run_visualization)
            else:
                trainer.add_event_handler(Events.EPOCH_COMPLETED(every=config["visualize_every"]), run_visualization)
        else:
            if run_visualization_on_completed:
                trainer.add_event_handler(Events.ITERATION_COMPLETED(every=config["visualize_every"]) | Events.COMPLETED, run_visualization)
            else:
                trainer.add_event_handler(Events.ITERATION_COMPLETED(every=config["visualize_every"]), run_visualization)

    if rank == 0:
        # Setup TensorBoard logging on trainer and evaluators. Logged values are:
        #  - Training metrics, e.g. running average loss values
        #  - Learning rate
        #  - Evaluation train/test metrics

        trainer_timer = IterationTimeHandler()
        trainer_timer_data = DataloaderTimeHandler()
        trainer.add_event_handler(Events.ITERATION_STARTED, trainer_timer.start_iteration)
        trainer.add_event_handler(Events.ITERATION_COMPLETED, trainer_timer.end_iteration)
        trainer.add_event_handler(Events.GET_BATCH_STARTED, trainer_timer_data.start_get_batch)
        trainer.add_event_handler(Events.GET_BATCH_COMPLETED, trainer_timer_data.end_get_batch)

        evaluator_timer = IterationTimeHandler()
        evaluator_timer_data = DataloaderTimeHandler()
        evaluator.add_event_handler(Events.ITERATION_STARTED, evaluator_timer.start_iteration)
        evaluator.add_event_handler(Events.ITERATION_COMPLETED, evaluator_timer.end_iteration)
        evaluator.add_event_handler(Events.GET_BATCH_STARTED, evaluator_timer_data.start_get_batch)
        evaluator.add_event_handler(Events.GET_BATCH_COMPLETED, evaluator_timer_data.end_get_batch)

        if visualizer:
            visualizer_timer = IterationTimeHandler()
            visualizer_timer_data = DataloaderTimeHandler()
            visualizer.add_event_handler(Events.ITERATION_STARTED, visualizer_timer.start_iteration)
            visualizer.add_event_handler(Events.ITERATION_COMPLETED, visualizer_timer.end_iteration)
            visualizer.add_event_handler(Events.GET_BATCH_STARTED, visualizer_timer_data.start_get_batch)
            visualizer.add_event_handler(Events.GET_BATCH_COMPLETED, visualizer_timer_data.end_get_batch)

        gst = lambda engine, event_name: trainer.state.epoch
        gst_it_epoch = lambda engine, event_name: (trainer.state.epoch - 1) * engine.state.epoch_length + engine.state.iteration - 1
        eval_gst_it_iters = lambda engine, event_name: (((trainer.state.epoch - 1) * trainer.state.epoch_length + trainer.state.iteration) // config["validate_every"]) * engine.state.epoch_length + engine.state.iteration - 1
        vis_gst_it_iters =  lambda engine, event_name: (((trainer.state.epoch - 1) * trainer.state.epoch_length + trainer.state.iteration) // config["visualize_every"]) * engine.state.epoch_length + engine.state.iteration - 1

        eval_gst_ep_iters = lambda engine, event_name: (((trainer.state.epoch - 1) * trainer.state.epoch_length + trainer.state.iteration) // config["validate_every"])
        vis_gst_ep_iters = lambda engine, event_name: (((trainer.state.epoch - 1) * trainer.state.epoch_length + trainer.state.iteration) // config["visualize_every"])

        eval_gst_it = eval_gst_it_iters if eval_use_iters else gst_it_epoch
        vis_gst_it = vis_gst_it_iters if vis_use_iters else gst_it_epoch

        eval_gst_ep = eval_gst_ep_iters if eval_use_iters else gst
        vis_gst_ep = vis_gst_ep_iters if vis_use_iters else gst

        tb_logger = TensorboardLogger(log_dir=output_path)
        tb_logger.attach(trainer, MetricLoggingHandler("train", optimizer), Events.ITERATION_COMPLETED(every=config.get("log_every_iters", 1)))
        tb_logger.attach(evaluator, MetricLoggingHandler("val", log_loss=False, global_step_transform=eval_gst_ep), Events.EPOCH_COMPLETED)
        if visualizer:
            tb_logger.attach(visualizer, MetricLoggingHandler("vis", log_loss=False, global_step_transform=vis_gst_ep), Events.EPOCH_COMPLETED)

        # Plot config to tensorboard
        config_json = json.dumps(OmegaConf.to_container(config, resolve=True), indent=2)
        config_json = "".join("\t" + line for line in config_json.splitlines(True))
        tb_logger.writer.add_text("config", text_string=config_json, global_step=0)

        if visualize is not None:
            train_log_interval = config.get("log_tb_train_every_iters", -1)
            val_log_interval = config.get("log_tb_val_every_iters", train_log_interval)
            vis_log_interval = config.get("log_tb_vis_every_iters", 1)

            if train_log_interval > 0:
                tb_logger.attach(
                    trainer,
                    VisualizationHandler(tag="training", visualizer=visualize),
                    Events.ITERATION_COMPLETED(every=train_log_interval))
            if val_log_interval > 0:
                tb_logger.attach(
                    evaluator,
                    VisualizationHandler(tag="val", visualizer=visualize, global_step_transform=eval_gst_it),
                    Events.ITERATION_COMPLETED(every=val_log_interval))
            if visualizer and vis_log_interval > 0:
                tb_logger.attach(
                    visualizer,
                    VisualizationHandler(tag="vis", visualizer=visualize, global_step_transform=vis_gst_it),
                    Events.ITERATION_COMPLETED(every=vis_log_interval))

    if "save_best" in config:
        # Store 2 best models by validation accuracy starting from num_epochs / 2:
        save_best_config = config["save_best"]
        metric_name = save_best_config["metric"]
        sign = save_best_config.get("sign", 1.0)

        best_model_handler = Checkpoint(
            {"model": model},
            get_save_handler(config),
            filename_prefix="best",
            # Do not remove older checkpoints (user constraint: never delete files).
            n_saved=None,
            global_step_transform=global_step_from_engine(trainer),
            score_name=metric_name,
            score_function=Checkpoint.get_default_score_fn(metric_name, score_sign=sign),
        )
        evaluator.add_event_handler(
            Events.COMPLETED(lambda *_: trainer.state.epoch > config["num_epochs"] // 2), best_model_handler
        )

    # In order to check training resuming we can stop training on a given iteration
    if config["stop_iteration"] is not None:

        @trainer.on(Events.ITERATION_COMPLETED(once=config["stop_iteration"]))
        def _():
            logger.info(f"Stop training on {trainer.state.iteration} iteration")
            trainer.terminate()

    # Always save a final checkpoint at the end of training.
    # This guarantees we have a .pt checkpoint even for short runs where
    # iteration-based checkpointing may not align with stop conditions.
    if idist.get_rank() == 0:
        out_dir = Path(config["output_path"])

        def _save_final_checkpoint(engine: Engine):
            it = int(engine.state.iteration)
            fp = out_dir / f"training_checkpoint_{it}_final.pt"
            fp = _unique_path(fp)
            checkpoint = {}
            for k, obj in {
                "trainer": engine,
                "model": model,
                "optimizer": optimizer,
                "lr_scheduler": lr_scheduler,
            }.items():
                if obj is None:
                    continue
                state_dict = getattr(obj, "state_dict", None)
                if callable(state_dict):
                    checkpoint[k] = state_dict()
            torch.save(checkpoint, fp.as_posix())

        trainer.add_event_handler(Events.COMPLETED, _save_final_checkpoint)

    epoch_length = config.get("train_epoch_length", None)
    if epoch_length is not None:
        epoch_length = int(epoch_length)
        if epoch_length <= 0:
            raise ValueError(f"train_epoch_length must be positive, got {epoch_length}")

    try:
        trainer.run(train_loader, max_epochs=config["num_epochs"], epoch_length=epoch_length)
    except Exception as e:
        logger.exception("")
        raise e

    if rank == 0:
        tb_logger.close()


def log_metrics(logger, epoch, elapsed, tag, metrics):
    metrics_output = "\n".join([f"\t{k}: {v}" for k, v in metrics.items()])
    logger.info(f"\nEpoch {epoch} - Evaluation time (seconds): {elapsed:.2f} - {tag} metrics:\n {metrics_output}")


def log_basic_info(logger, config):
    logger.info(f"Run {config['name']}")
    logger.info(f"- PyTorch version: {torch.__version__}")
    logger.info(f"- Ignite version: {ignite.__version__}")
    if torch.cuda.is_available():
        # explicitly import cudnn as
        # torch.backends.cudnn can not be pickled with hvd spawning procs
        from torch.backends import cudnn

        logger.info(f"- GPU Device: {torch.cuda.get_device_name(idist.get_local_rank())}")
        logger.info(f"- CUDA version: {torch.version.cuda}")
        logger.info(f"- CUDNN version: {cudnn.version()}")

    logger.info("\n")
    logger.info("Configuration:")
    for key, value in config.items():
        logger.info(f"\t{key}: {value}")
    logger.info("\n")

    if idist.get_world_size() > 1:
        logger.info("\nDistributed setting:")
        logger.info(f"\tbackend: {idist.backend()}")
        logger.info(f"\tworld size: {idist.get_world_size()}")
        logger.info("\n")


def create_trainer(model, optimizer, criterion, lr_scheduler, train_sampler, config, logger, metrics={}):

    device = idist.device()

    # Setup Ignite trainer:
    # - let's define training step
    # - add other common handlers:
    #    - TerminateOnNan,
    #    - handler to setup learning rate scheduling,
    #    - ModelCheckpoint
    #    - RunningAverage` on `train_step` output
    #    - Two progress bars on epochs and optionally on iterations

    with_amp = config["with_amp"]
    scaler = GradScaler(enabled=with_amp)

    grad_accum_steps = int(config.get("grad_accum_steps", 1) or 1)
    if grad_accum_steps < 1:
        raise ValueError(f"grad_accum_steps must be >= 1, got {grad_accum_steps}")

    # Track whether we've accumulated gradients that haven't been stepped yet.
    _accum_has_grads = {"value": False}

    def _optimizer_step_if_needed(force: bool = False) -> None:
        if not _accum_has_grads["value"]:
            return
        if not force:
            return
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        _accum_has_grads["value"] = False

    def train_step(engine, data: dict):
        if "t__get_item__" in data:
            timing = {"t__get_item__": torch.mean(data["t__get_item__"]).item()}
        else:
            timing = {}

        _start_time = time.time()

        data = to(data, device)

        timing["t_to_gpu"] = time.time() - _start_time

        model.train()

        _start_time = time.time()

        # Zero grad at the start of an accumulation window.
        if grad_accum_steps == 1 or (engine.state.iteration - 1) % grad_accum_steps == 0:
            optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=with_amp):
            data = model(data)

        timing["t_forward"] = time.time() - _start_time

        _start_time = time.time()
        loss, loss_metrics = criterion(data)
        timing["t_loss"] = time.time() - _start_time

        _start_time = time.time()
        loss_to_backprop = loss / float(grad_accum_steps)
        scaler.scale(loss_to_backprop).backward()
        _accum_has_grads["value"] = True

        # Step optimizer at the end of the accumulation window.
        if grad_accum_steps == 1 or engine.state.iteration % grad_accum_steps == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            _accum_has_grads["value"] = False

        timing["t_backward"] = time.time() - _start_time

        return {
            "loss": loss,
            "output": data,
            "loss_dict": loss_metrics,
            "timings_dict": timing,
            "metrics_dict": {}
        }

    trainer = Engine(train_step)
    trainer.logger = logger

    # Flush any pending gradient accumulation at epoch/fit end.
    def _flush_pending(engine):
        _optimizer_step_if_needed(force=True)

    trainer.add_event_handler(Events.EPOCH_COMPLETED, _flush_pending)
    trainer.add_event_handler(Events.COMPLETED, _flush_pending)

    for name, metric in metrics.items():
        metric.attach(trainer, name)

    to_save = {"trainer": trainer, "model": model, "optimizer": optimizer, "lr_scheduler": lr_scheduler}

    common.setup_common_training_handlers(
        trainer=trainer,
        train_sampler=train_sampler,
        to_save=to_save,
        save_every_iters=config["checkpoint_every"],
        save_handler=get_save_handler(config),
        lr_scheduler=lr_scheduler,
        output_names=None,
        with_pbars=False,
        clear_cuda_cache=False,
        log_every_iters=config.get("log_every_iters", 100),
        stop_on_nan=False,
        # Never delete older checkpoints (user requirement: don't delete files).
        n_saved=None,
    )

    # Always save a final checkpoint, even if stop_iteration ends between
    # periodic checkpoint intervals.
    if idist.get_rank() == 0 and int(config.get("checkpoint_every", 0) or 0) > 0:
        final_checkpoint_handler = Checkpoint(
            to_save=to_save,
            save_handler=get_save_handler(config),
            filename_prefix="training",
            n_saved=None,
            filename_pattern="{filename_prefix}_{name}_{global_step}_final.{ext}",
            global_step_transform=lambda engine, _: engine.state.iteration,
        )
        trainer.add_event_handler(Events.COMPLETED, final_checkpoint_handler)

    # Add an additional, disambiguated filename for training checkpoints.
    # We keep the original Ignite-produced filename (e.g., training_checkpoint_44000.pt)
    # for backward compatibility, and create a hardlink/symlink with a suffix that includes
    # loss.lambda_depth_l1 (e.g., training_checkpoint_44000_l1-10p0.pt).
    if idist.get_rank() == 0:
        checkpoint_every = int(config.get("checkpoint_every", 0) or 0)
        loss_cfg = config.get("loss", {}) or {}
        lambda_depth_l1 = loss_cfg.get("lambda_depth_l1", None)

        def _fmt_float_for_filename(v) -> str:
            if v is None:
                return "na"
            try:
                fv = float(v)
            except Exception:
                s = str(v)
                return "".join(ch if ch.isalnum() else "_" for ch in s)
            if not math.isfinite(fv):
                return "nonfinite"
            # Compact but stable; 10.0 -> "10", 0.1 -> "0p1", 1e-4 -> "1e-04"
            s = f"{fv:g}"
            s = s.replace("-", "m").replace(".", "p")
            return s

        l1_tag = _fmt_float_for_filename(lambda_depth_l1)
        out_dir = Path(config["output_path"])

        def _link_checkpoint(engine: Engine):
            it = int(engine.state.iteration)
            src = out_dir / f"training_checkpoint_{it}.pt"
            dst = out_dir / f"training_checkpoint_{it}_l1-{l1_tag}.pt"
            if not src.exists() or dst.exists():
                return
            try:
                os.link(src, dst)
            except OSError:
                try:
                    # Use a relative symlink so that moving the whole folder keeps links valid.
                    os.symlink(src.name, dst)
                except OSError:
                    # If linking isn't possible, silently skip to avoid surprising large copies.
                    return

        if checkpoint_every > 0:
            trainer.add_event_handler(Events.ITERATION_COMPLETED(every=checkpoint_every), _link_checkpoint)
            trainer.add_event_handler(Events.COMPLETED, _link_checkpoint)

    # Add NaN/Inf safety check but restrict it to the scalar loss tensor.
    # This avoids Ignite's default behavior of traversing the entire (nested) output dict,
    # which may include non-numeric values (e.g., None) depending on dataset/model options.
    trainer.add_event_handler(Events.ITERATION_COMPLETED, TerminateOnNan(output_transform=lambda out: out["loss"]))

    def _maybe_init_lazy_modules_from_checkpoint(model_obj, checkpoint_obj):
        """Initialize lazily-created submodules before strict checkpoint load.

        Some models (e.g., BTSNet) create modules like `ssc_head` lazily inside the
        first forward/encode call. When resuming, Ignite loads weights before any
        forward pass, so those modules must be instantiated ahead of time.
        """

        def _unwrap(m):
            return m.module if hasattr(m, "module") else m

        model_unwrapped = _unwrap(model_obj)

        renderer = getattr(model_unwrapped, "renderer", None)
        net = getattr(renderer, "net", None) if renderer is not None else None
        if net is None:
            return

        if not bool(getattr(net, "use_ssc_head", False)):
            return
        if getattr(net, "ssc_head", None) is not None:
            return

        # Extract model state_dict from checkpoint.
        if not isinstance(checkpoint_obj, dict):
            return
        state_dict = checkpoint_obj.get("model", checkpoint_obj)
        if not isinstance(state_dict, dict):
            return

        def _find_tensor_key(suffix: str):
            for k, v in state_dict.items():
                if not isinstance(k, str):
                    continue
                if k.endswith(suffix) and torch.is_tensor(v):
                    return k, v
            return None, None

        k_in, w_in = _find_tensor_key("ssc_head.in_block.net.0.weight")
        k_out, w_out = _find_tensor_key("ssc_head.out_sem.weight")
        if w_in is None or w_out is None:
            return

        try:
            base_channels = int(w_in.shape[0])
            in_channels = int(w_in.shape[1])
            num_classes = int(w_out.shape[0])
        except Exception:
            return

        try:
            from models.bts.model.ssc_head import SSCHead
        except Exception:
            return

        try:
            device = next(model_unwrapped.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

        net.ssc_in_channels = in_channels
        net.ssc_num_classes = num_classes
        net.ssc_base_channels = base_channels
        net.ssc_head = SSCHead(
            in_channels=in_channels,
            num_classes=num_classes,
            base_channels=base_channels,
            out_density_channels=1,
        ).to(device)
        logger.info(
            "Initialized lazy SSCHead from checkpoint: "
            f"in_channels={in_channels}, base_channels={base_channels}, num_classes={num_classes} "
            f"(keys: {k_in}, {k_out})"
        )

    resume_from = config["resume_from"]

    model_only_from = config.get("model_only_from", None)
    if model_only_from is not None:
        assert resume_from is None, "Set only one of resume_from or model_only_from"


    if resume_from is not None:
        checkpoint_fp = Path(resume_from)
        assert checkpoint_fp.exists(), f"Checkpoint '{checkpoint_fp.as_posix()}' is not found"
        logger.info(f"Resume from a checkpoint: {checkpoint_fp.as_posix()}")
        checkpoint = torch.load(checkpoint_fp.as_posix(), map_location="cpu")

        # Ensure lazily-created modules exist before strict load.
        _maybe_init_lazy_modules_from_checkpoint(model, checkpoint)
        Checkpoint.load_objects(to_load=to_save, checkpoint=checkpoint)

        if config.get("override_lr_on_resume", False):
            new_lr = float(config["learning_rate"])
            for param_group in optimizer.param_groups:
                param_group["lr"] = new_lr
                # Some schedulers rely on initial_lr
                param_group["initial_lr"] = new_lr

            if lr_scheduler is not None and hasattr(lr_scheduler, "base_lrs"):
                try:
                    lr_scheduler.base_lrs = [new_lr for _ in lr_scheduler.base_lrs]
                except Exception:
                    pass

            logger.info(f"Override LR on resume: set optimizer lr to {new_lr}")

    # Load only model weights from a checkpoint (no trainer/optimizer state).
    # This is useful for eval sweeps where we want deterministic behavior and do not
    # want the checkpoint's iteration counters to affect stop_iteration.
    if model_only_from is not None:
        checkpoint_fp = Path(model_only_from)
        assert checkpoint_fp.exists(), f"Checkpoint '{checkpoint_fp.as_posix()}' is not found"
        logger.info(f"Load model weights from checkpoint (model_only_from): {checkpoint_fp.as_posix()}")
        checkpoint = torch.load(checkpoint_fp.as_posix(), map_location="cpu")
        state_dict = checkpoint.get("model", checkpoint)
        model.load_state_dict(state_dict, strict=False)

    # train from backbone
    if config["name"] == "kitti_360" and config.get("use_backbone", False):
        assert (resume_from is None) and (model_only_from is None), \
            f"You are trying to load a model from '{checkpoint_fp.as_posix()}', whilst also using the backbone." \
            f" Only one of the two is possible at the same time!"
        cp_path = Path(f"out/kitti_360/pretrained")
        cp_path = next(cp_path.glob("training*.pt"))

        # TODO: Add the device back in
        cp = torch.load(cp_path)

        model.load_state_dict(cp["model"], strict=False)

    return trainer


def create_evaluator(model, metrics, criterion, config, tag="val"):
    with_amp = config["with_amp"]
    device = idist.device()

    @torch.no_grad()
    def evaluate_step(engine: Engine, data):
        model.eval()
        if "t__get_item__" in data:
            timing = {"t__get_item__": torch.mean(data["t__get_item__"]).item()}
        else:
            timing = {}

        data = to(data, device)

        with autocast(enabled=with_amp):
            data = model(data)

        # Only reduce metrics that are actually produced by the model.
        # When loss_during_validation=True, `metrics` also includes loss keys which live in `loss_dict`,
        # not in `data`.
        for name in metrics.keys():
            if name in data and torch.is_tensor(data[name]):
                data[name] = data[name].mean()

        if criterion is not None:
            loss, loss_metrics = criterion(data)
        else:
            loss_metrics = {}

        return {
            "output": data,
            "loss_dict": loss_metrics,
            "timings_dict": timing,
            "metrics_dict": {}
        }

    evaluator = Engine(evaluate_step)

    for name, metric in metrics.items():
        metric.attach(evaluator, name)

    if idist.get_rank() == 0 and (not config.get("with_clearml", False)):
        common.ProgressBar(desc=f"Evaluation ({tag})", persist=False).attach(evaluator)

    return evaluator


def get_save_handler(config):
    return DiskSaver(config["output_path"], require_empty=False)


class MetricLoggingHandler(BaseHandler):
    def __init__(self, tag, optimizer=None, log_loss=True, log_metrics=True, log_timings=True, global_step_transform=None):
        self.tag = tag
        self.optimizer = optimizer
        self.log_loss = log_loss
        self.log_metrics = log_metrics
        self.log_timings = log_timings
        self.gst = global_step_transform
        super(MetricLoggingHandler, self).__init__()

    def __call__(self, engine: Engine, logger: TensorboardLogger, event_name: Union[str, EventEnum]):
        if not isinstance(logger, TensorboardLogger):
            raise RuntimeError("Handler 'MetricLoggingHandler' works only with TensorboardLogger")

        if self.gst is None:
            gst = global_step_from_engine(engine)
        else:
            gst = self.gst
        global_step = gst(engine, event_name)  # type: ignore[misc]

        if not isinstance(global_step, int):
            raise TypeError(
                f"global_step must be int, got {type(global_step)}."
                " Please check the output of global_step_transform."
            )

        writer = logger.writer

        # Optimizer parameters
        if self.optimizer is not None:
            params = {
                k: float(param_group["lr"]) for k, param_group in enumerate(self.optimizer.param_groups)
            }

            for k, param in params.items():
                writer.add_scalar(f"lr-{self.tag}/{k}", param, global_step)

        if self.log_loss:
            # Plot losses
            loss_dict = engine.state.output["loss_dict"]
            for k, v in loss_dict.items():
                writer.add_scalar(f"loss-{self.tag}/{k}", v, global_step)

        if self.log_metrics:
            # Plot metrics
            metrics_dict = engine.state.metrics
            metrics_dict_custom = engine.state.output["metrics_dict"]

            for k, v in metrics_dict.items():
                writer.add_scalar(f"metrics-{self.tag}/{k}", v, global_step)
            for k, v in metrics_dict_custom.items():
                writer.add_scalar(f"metrics-{self.tag}/{k}", v, global_step)

        if self.log_timings:
            # Plot timings
            timings_dict = engine.state.times
            timings_dict_custom = engine.state.output["timings_dict"]
            for k, v in timings_dict.items():
                if k == "COMPLETED":
                    continue
                writer.add_scalar(f"timing-{self.tag}/{k}", v, global_step)
            for k, v in timings_dict_custom.items():
                writer.add_scalar(f"timing-{self.tag}/{k}", v, global_step)


class IterationTimeHandler:
    def __init__(self):
        self._start_time = None

    def start_iteration(self, engine):
        self._start_time = time.time()

    def end_iteration(self, engine):
        if self._start_time is None:
            t_diff = 0
            iters_per_sec = 0
        else:
            t_diff = max(time.time() - self._start_time, 1e-6)
            iters_per_sec = 1 / t_diff
        if not hasattr(engine.state, "times"):
            engine.state.times = {}
        else:
            engine.state.times["secs_per_iter"] = t_diff
            engine.state.times["iters_per_sec"] = iters_per_sec


class DataloaderTimeHandler:
    def __init__(self):
        self._start_time = None

    def start_get_batch(self, engine):
        self._start_time = time.time()

    def end_get_batch(self, engine):
        if self._start_time is None:
            t_diff = 0
            iters_per_sec = 0
        else:
            t_diff = max(time.time() - self._start_time, 1e-6)
            iters_per_sec = 1 / t_diff
        if not hasattr(engine.state, "times"):
            engine.state.times = {}
        else:
            engine.state.times["get_batch_secs"] = t_diff


class VisualizationHandler(BaseHandler):
    def __init__(self, tag, visualizer, global_step_transform=None):
        self.tag = tag
        self.visualizer = visualizer
        self.gst = global_step_transform
        super(VisualizationHandler, self).__init__()

    def __call__(self, engine: Engine, logger: TensorboardLogger, event_name: Union[str, EventEnum]) -> None:

        if not isinstance(logger, TensorboardLogger):
            raise RuntimeError("Handler 'VisualizationHandler' works only with TensorboardLogger")

        if self.gst is None:
            gst = global_step_from_engine(engine)
        else:
            gst = self.gst
        global_step = gst(engine, event_name)  # type: ignore[misc]

        if not isinstance(global_step, int):
            raise TypeError(
                f"global_step must be int, got {type(global_step)}."
                " Please check the output of global_step_transform."
            )

        self.visualizer(engine, logger, global_step, self.tag)
