import csv
import logging
import math
import random
import shutil
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from omegaconf import DictConfig
from tqdm import tqdm

from cmbml.core import Split, Asset
from cmbml.core.asset_handlers import AppendingCsvHandler, Config, NumpyMap
from cmbml.torch.pytorch_model_handler import PyTorchModel  # Import for typing hint
from cmbml.sims.random_seed_manager import SeedFactory
from deepsphere_unet.dataset import PreprocessedTrainCMBMapDataset
from .pytorch_model_base_executor import BaseDeepSphereModelExecutor


logger = logging.getLogger(__name__)


class DeterministicTrainingExecutor(BaseDeepSphereModelExecutor):
    loss_headers = ["Epoch", "Training Loss", "Validation Loss",
                    "Optimization Loss", "Learning Rate", "Optimizer Steps",
                    "Elapsed Seconds"]

    def __init__(self, cfg: DictConfig, stage_str="train") -> None:
        super().__init__(cfg, stage_str=stage_str)

        # ------------------------------------------------------------------
        # Outputs
        # ------------------------------------------------------------------
        self.out_model: Asset = self.assets_out["model"]
        self.out_best_epoch: Asset = self.assets_out["best_epoch"]
        self.out_loss_record: Asset = self.assets_out["loss_record"]
        out_model_handler: PyTorchModel
        best_epoch_handler: Config
        out_loss_record_handler: AppendingCsvHandler

        # ------------------------------------------------------------------
        # Inputs
        # ------------------------------------------------------------------
        self.in_model: Asset = self.assets_in["model"]
        self.in_initial_model: Asset = self.assets_in["initial_model"]
        self.in_cmb_asset: Asset = self.assets_in["cmb_map"]
        self.in_obs_assets: Asset = self.assets_in["obs_maps"]
        in_model_handler: PyTorchModel
        in_initial_model_handler: PyTorchModel
        in_cmb_map_handler: NumpyMap
        in_obs_maps_handler: NumpyMap
        # Statistics and Laplacian assets are declared in the base constructor.

        # ------------------------------------------------------------------
        # Training config
        # ------------------------------------------------------------------
        self.model_num = cfg.model_num
        train = cfg.model.train
        self.device_cfg = train.device
        self.optimizer_name = train.optimizer
        self.dtype = self.dtype_mapping["float"]
        self.gradient_checkpointing = train.gradient_checkpointing
        self.show_mem_stats = train.show_mem_stats
        if train.mixed_precision or train.distributed:
            raise ValueError("Standardized deterministic training requires FP32 and one device.")
        if train.loss != "L1Loss" or self.optimizer_name != "Adam":
            raise ValueError("Standardized deterministic training requires L1Loss and Adam.")
        if train.start_valid != 0:
            raise ValueError("Standardized training evaluates validation every epoch (start_valid=0).")
        if self.scaling not in ("meanstdv_global", "minmax_global"):
            raise ValueError("DeepSphere currently supports global normalization only.")
        self.num_workers = train.num_loader_workers
        self.lr_init = float(train.learning_rate)
        self.lr_final = float(train.learning_rate_min)
        self.scheduler_kind = train.scheduler
        self.n_epochs = int(train.n_epochs)
        self.batch_size = int(train.batch_size)
        self.checkpoint = int(train.checkpoint_every)
        self.extra_check = set(train.extra_check)
        self.restart_epoch = train.restart_epoch
        self.train_seed = SeedFactory(train.seed_template).get_seed(model_num=self.model_num)
        self.eval_seed = SeedFactory(train.eval_seed_template).get_seed(model_num=self.model_num)
        if self.n_epochs < 1 or self.batch_size < 1 or self.checkpoint < 1 or self.lr_init <= 0:
            raise ValueError("Epochs, batch size, checkpoint interval and learning rate must be positive.")
        if self.scheduler_kind not in (None, "none", "exponential"):
            raise ValueError(f"Unknown scheduler: {self.scheduler_kind!r}")
        if self.scheduler_kind == "exponential" and self.lr_final <= 0:
            raise ValueError("Final learning rate must be positive for exponential decay.")

    def make_loaders(self):
        self.feature_transform, self.target_transform = self.build_transforms()
        train_split = self.splits.get("train")
        valid_split = self.splits.get("valid")
        if train_split is None or valid_split is None:
            raise ValueError("Both Train and Valid splits must be configured.")
        train_dataset = self.set_up_dataset(train_split)
        valid_dataset = self.set_up_dataset(valid_split)
        if not len(train_dataset) or not len(valid_dataset):
            raise ValueError("Training and validation splits must both be nonempty.")
        # A fixed subset, independent of the training shuffle and batch size.
        generator = torch.Generator().manual_seed(self.eval_seed)
        count = min(len(train_dataset), len(valid_dataset))
        indices = torch.randperm(len(train_dataset), generator=generator)[:count].tolist()
        self.train_eval_indices = sorted(indices)
        train_eval = Subset(train_dataset, self.train_eval_indices)
        self.shuffle_generator = torch.Generator()
        common = dict(batch_size=self.batch_size, num_workers=self.num_workers)
        logger.info("Training: %d; training evaluation: %d; validation: %d simulations.",
                    len(train_dataset), len(train_eval), len(valid_dataset))
        return (
            DataLoader(train_dataset, shuffle=True, generator=self.shuffle_generator, **common),
            DataLoader(train_eval, shuffle=False, **common),
            DataLoader(valid_dataset, shuffle=False, **common),
        )

    def one_pass(self, model, loader, loss_function, optimizer=None, desc="Evaluation"):
        training = optimizer is not None
        model.train(training)
        total_loss, total_samples = 0.0, 0
        context = torch.enable_grad() if training else torch.inference_mode()
        with context, tqdm(loader, desc=desc, leave=False) as pbar:
            for features, target in pbar:
                features = features.to(device=self.device, dtype=self.dtype)
                target = target.to(device=self.device, dtype=self.dtype)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                output = model(features)
                # DeepSphere expects [B, Npix, C] and returns [B, 1, Npix].
                if output.shape != target.shape:
                    raise ValueError(f"Expected output shape {tuple(target.shape)}, got {tuple(output.shape)}.")
                loss = loss_function(output, target)
                value = loss.item()
                if not math.isfinite(value):
                    raise FloatingPointError(f"Nonfinite {desc} loss: {value}")
                if training:
                    loss.backward()
                    optimizer.step()
                count = features.shape[0]
                total_loss += value * count
                total_samples += count
                pbar.set_postfix(loss=value)
        return total_loss / total_samples

    def save_checkpoint(self, model, epoch, best_loss, optimizer=None, scheduler=None):
        with self.name_tracker.set_context("epoch", epoch):
            self.out_model.write(model=model, epoch=epoch, optimizer=optimizer,
                                 scheduler=scheduler, best_loss=best_loss)

    def backup_loss_record(self, path):
        # Keep every previous backup, including when numbering has gaps.
        prefix = path.name + ".bak."
        counters = [int(p.name[len(prefix):])
                    for p in path.parent.glob(prefix + "*")
                    if p.name[len(prefix):].isdigit()]
        backup = path.with_name(prefix + str(max(counters, default=0) + 1))
        # Exclusive creation prevents overwriting an existing backup.
        with path.open("rb") as source, backup.open("xb") as dest:
            shutil.copyfileobj(source, dest)
        logger.warning("Backed up loss record to %s", backup)
        return backup

    def reconcile_loss_record(self, epoch):
        path = self.out_loss_record.path
        if not path.exists():
            logger.warning("No loss record found; starting a new record at epoch %d. "
                           "Previous elapsed time is unavailable.", epoch + 1)
            self.out_loss_record.write(data=self.loss_headers)
            return 0.0

        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            if reader.fieldnames != self.loss_headers:
                raise ValueError("Incompatible loss record; use a new working directory.")
        try:
            epochs = [int(row["Epoch"]) for row in rows]
            for row in rows:
                if None in row or any(not math.isfinite(float(row[key])) for key in self.loss_headers):
                    raise ValueError("Invalid loss record row.")
                if int(row["Optimizer Steps"]) < 0 or float(row["Elapsed Seconds"]) < 0:
                    raise ValueError("Negative optimizer steps or elapsed time.")
        except (TypeError, ValueError, KeyError) as exc:
            raise ValueError("Malformed loss record; reconcile it before resuming.") from exc
        if any(e < 1 for e in epochs) or any(a >= b for a, b in zip(epochs, epochs[1:])):
            raise ValueError("Loss record epochs must be positive and strictly increasing.")

        retained = [row for row, e in zip(rows, epochs) if e <= epoch]
        retained_epochs = [int(row["Epoch"]) for row in retained]
        if len(retained) != len(rows):
            logger.warning("Loss record extends beyond checkpoint %d; removing %d later rows.",
                           epoch, len(rows) - len(retained))
            self.backup_loss_record(path)
            # Write beside the original, then replace only after a successful write.
            tmp_path = None
            try:
                with NamedTemporaryFile(mode="w", newline="", dir=path.parent,
                                        prefix=path.name + ".", delete=False) as f:
                    tmp_path = Path(f.name)
                    writer = csv.DictWriter(f, fieldnames=self.loss_headers)
                    writer.writeheader()
                    writer.writerows(retained)
                tmp_path.replace(path)
            finally:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
        if retained_epochs != list(range(1, epoch + 1)):
            logger.warning("Loss history is incomplete through checkpoint epoch %d; "
                           "preserving gaps and resuming at epoch %d.", epoch, epoch + 1)
        if not retained_epochs or retained_epochs[-1] != epoch:
            logger.warning("Elapsed time through checkpoint is unavailable; "
                           "using last recorded time (or zero) as a lower bound.")
        self.out_loss_record.start()
        return float(retained[-1]["Elapsed Seconds"]) if retained else 0.0

    def resume(self, model, optimizer, scheduler):
        epoch = self.restart_epoch
        if not isinstance(epoch, int) or isinstance(epoch, bool) or not 0 < epoch < self.n_epochs:
            raise ValueError("restart_epoch must be a numbered checkpoint before n_epochs.")
        # Load checkpoint state before making any changes to diagnostics.
        with self.name_tracker.set_context("epoch", epoch):
            info = self.in_model.read(model=model, optimizer=optimizer, scheduler=scheduler,
                                      strict=True, map_location=self.device)
        best_loss = info["best_loss"]
        if info["epoch"] != epoch or best_loss is None or not math.isfinite(best_loss):
            raise ValueError("Invalid checkpoint epoch or best validation loss.")
        # Adam records the step count in each initialized parameter's state.
        counts = [int(state["step"]) for state in optimizer.state.values() if "step" in state]
        if not counts:
            raise ValueError("Checkpoint has no Adam step state; cannot resume optimization.")
        steps = max(counts)
        with self.name_tracker.set_context("epoch", "best"):
            best_path = self.out_model.path
        if not best_path.is_file():
            logger.warning("Best-model file missing; checkpoint best loss remains authoritative. "
                           "Restore the best-model file manually if needed.")
        else:
            best_info = torch.load(best_path, map_location="cpu", weights_only=True)
            if best_info.get("best_loss") != best_loss:
                logger.warning("Best-model file does not match checkpoint best loss; "
                               "it may come from a later epoch. Leaving it unchanged; "
                               "reconcile manually if needed.")
            del best_info
        elapsed = self.reconcile_loss_record(epoch)
        return epoch, best_loss, steps, elapsed

    def execute(self) -> None:
        self.choose_device(self.device_cfg)
        if torch.device(self.device).type == "mps":  # Sparse models do not support MPS.
            logger.info("MPS is not supported for sparse models. Using CPU.")
            self.choose_device("cpu")
        logger.info("%s, lr=%g, scheduler=%s, batch size=%d, epochs=%d",
                    self.optimizer_name, self.lr_init, self.scheduler_kind, self.batch_size, self.n_epochs)
        random.seed(self.train_seed)
        np.random.seed(self.train_seed)
        torch.manual_seed(self.train_seed)
        train_loader, train_eval_loader, valid_loader = self.make_loaders()
        model = self.make_model()
        if self.restart_epoch is None:
            if self.out_loss_record.path.exists():
                raise FileExistsError(f"Existing loss record: {self.out_loss_record.path}. Use a new working_dir or resume explicitly.")
            # Restore sparse Laplacian buffers and weights on CPU before GPU transfer.
            with self.name_tracker.set_context("model_num", self.model_num):
                self.in_initial_model.read(model=model, strict=True)
        model = model.to(device=self.device, dtype=self.dtype)
        # Reset only after the model transfer initializes the CUDA allocator.
        if self.show_mem_stats and torch.device(self.device).type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        if self.gradient_checkpointing:
            model.enable_gradient_checkpointing()
            logger.info("Gradient checkpointing is enabled.")
        loss_function = torch.nn.L1Loss(reduction="mean")
        optimizer = self.build_optimizer(model)
        scheduler = None
        if self.scheduler_kind == "exponential":
            gamma = (self.lr_final / self.lr_init) ** (1 / self.n_epochs)
            scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)

        if self.restart_epoch is None:
            self.save_checkpoint(model, "init", None)
            self.out_loss_record.write(data=self.loss_headers)
            start_epoch, best_loss, steps, elapsed = 0, float("inf"), 0, 0.0
        else:
            start_epoch, best_loss, steps, elapsed = self.resume(model, optimizer, scheduler)

        start_time = time.perf_counter()
        for epoch in range(start_epoch + 1, self.n_epochs + 1):
            # Epoch-specific shuffle also makes the order reproducible on resume.
            self.shuffle_generator.manual_seed(self.train_seed + epoch)
            lr = optimizer.param_groups[0]["lr"]
            optimization_loss = self.one_pass(model, train_loader, loss_function, optimizer, "Training")
            steps += len(train_loader)
            train_loss = self.one_pass(model, train_eval_loader, loss_function, desc="Training evaluation")
            valid_loss = self.one_pass(model, valid_loader, loss_function, desc="Validation")
            improved = valid_loss < best_loss
            if improved:
                best_loss = valid_loss
                self.save_checkpoint(model, "best", best_loss)
                # Retain the existing best-epoch metadata asset for downstream users.
                self.out_best_epoch.write(data={"best_epoch": epoch, "best_loss": best_loss})
            logger.info("Epoch %d/%d: optimization %.6g, train %.6g, validation %.6g%s",
                        epoch, self.n_epochs, optimization_loss, train_loss, valid_loss,
                        " *" if improved else "")
            row = [epoch, train_loss, valid_loss, optimization_loss,
                   lr, steps, elapsed + time.perf_counter() - start_time]
            self.out_loss_record.append(row)
            if self.show_mem_stats and torch.device(self.device).type == "cuda":
                logger.info("CUDA peak memory: %.2f GiB allocated, %.2f GiB reserved",
                            torch.cuda.max_memory_allocated(self.device) / 1024**3,
                            torch.cuda.max_memory_reserved(self.device) / 1024**3)
            if scheduler is not None:
                scheduler.step()
            if epoch in self.extra_check or epoch % self.checkpoint == 0 or epoch == self.n_epochs:
                self.save_checkpoint(model, epoch, best_loss, optimizer, scheduler)
        self.save_checkpoint(model, "final", best_loss)

    def set_up_dataset(
        self,
        split: Split,
    ):
        label_path_template = self.make_fn_template(
            split,
            self.in_cmb_asset,
        )

        feature_path_template = self.make_fn_template(
            split,
            self.in_obs_assets,
        )

        params = dict(
            n_sims=split.n_sims,
            freqs=list(self.instrument.dets.keys()),
            label_path_template=label_path_template,
            label_handler=self.in_cmb_asset.handler,
            feature_path_template=feature_path_template,
            feature_handler=self.in_obs_assets.handler,
            feature_transform=self.feature_transform,
            target_transform=self.target_transform,
        )

        logger.info("Dataset %s: %d simulations, frequencies %s",
                    split.name, split.n_sims, params["freqs"])

        return PreprocessedTrainCMBMapDataset(**params)

    def build_optimizer(self, model):
        optimizer = torch.optim.Adam(
            [param for param in model.parameters() if param.requires_grad],
            lr=self.lr_init,
        )
        logger.info("Optimizer: Adam, lr=%g", self.lr_init)
        return optimizer
