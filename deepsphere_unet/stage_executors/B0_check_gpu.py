"""Production-resolution DeepSphere memory check without writing model assets."""
import logging
import math
import time

import torch
from omegaconf import DictConfig

from .pytorch_model_base_executor import BaseDeepSphereModelExecutor


logger = logging.getLogger(__name__)


class CheckGPULoadExecutor(BaseDeepSphereModelExecutor):
    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg, stage_str="check_model_size")
        train = cfg.model.train
        self.device_cfg = train.device
        self.batch_size = int(train.batch_size)
        self.lr = float(train.learning_rate)
        self.gradient_checkpointing = train.gradient_checkpointing
        self.optimizer_steps = int(cfg.model.gpu_check.optimizer_steps)
        if train.mixed_precision or train.distributed or train.optimizer != "Adam" or train.loss != "L1Loss":
            raise ValueError("GPU check requires the standardized FP32, single-device Adam/MAE configuration.")
        if self.batch_size < 1 or self.optimizer_steps < 2:
            raise ValueError("GPU check requires a positive batch size and at least two optimizer steps.")

    def execute(self) -> None:
        self.choose_device(self.device_cfg)
        device = torch.device(self.device)
        if device.type != "cuda":
            raise RuntimeError(f"GPU load check requires CUDA, got {device}.")
        torch.cuda.set_device(device if device.index is not None else torch.cuda.current_device())
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        model = self.make_model().to(device=device, dtype=torch.float32)
        if self.gradient_checkpointing:
            model.enable_gradient_checkpointing()
        model.train()
        npix = 12 * self.nside**2
        features = torch.randn(self.batch_size, npix, self.model_dict["input_channels"], device=device)
        target = torch.randn(self.batch_size, 1, npix, device=device)
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=self.lr)

        def report_memory(label):
            torch.cuda.synchronize(device)
            logger.info("%s: %.2f GiB allocated, %.2f GiB reserved; peak %.2f GiB allocated, %.2f GiB reserved",
                        label, torch.cuda.memory_allocated(device) / 1024**3,
                        torch.cuda.memory_reserved(device) / 1024**3,
                        torch.cuda.max_memory_allocated(device) / 1024**3,
                        torch.cuda.max_memory_reserved(device) / 1024**3)

        def checked_loss(output):
            if output.shape != target.shape:
                raise ValueError(f"Expected {tuple(target.shape)}, got {tuple(output.shape)}.")
            loss = torch.nn.functional.l1_loss(output, target)
            if not math.isfinite(loss.item()):
                raise FloatingPointError("Nonfinite synthetic MAE.")
            return loss

        logger.info("GPU: %s; FP32; gradient checkpointing: %s", torch.cuda.get_device_name(device), self.gradient_checkpointing)
        logger.info("Input shape: %s; target shape: %s", tuple(features.shape), tuple(target.shape))
        report_memory("Memory before training")
        # Step 1 allocates Adam state. Step 2 measures memory with that state resident.
        for step in range(1, self.optimizer_steps + 1):
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            output = model(features)
            loss = checked_loss(output)
            report_memory(f"Step {step}: after forward")
            loss.backward()
            report_memory(f"Step {step}: after backward")
            optimizer.step()
            report_memory(f"Step {step}: after Adam update")
            logger.info("Step %d: MAE %.6g, %.3f seconds", step, loss.item(), time.perf_counter() - start)
            del output, loss
        if not optimizer.state:
            raise RuntimeError("Adam did not initialize optimizer state.")
        model.eval()
        start = time.perf_counter()
        with torch.inference_mode():
            loss = checked_loss(model(features))
        report_memory("After inference-mode evaluation")
        logger.info("Evaluation: MAE %.6g, %.3f seconds", loss.item(), time.perf_counter() - start)
        logger.info("GPU LOAD CHECK PASSED")
