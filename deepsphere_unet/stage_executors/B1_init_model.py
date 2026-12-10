import logging
import random

import numpy as np
import torch
from omegaconf import DictConfig

from cmbml.core import Asset
from cmbml.torch.pytorch_model_handler import PyTorchModel
from cmbml.sims.random_seed_manager import SeedFactory

from .pytorch_model_base_executor import BaseDeepSphereModelExecutor


logger = logging.getLogger(__name__)


class ModelInitExecutor(BaseDeepSphereModelExecutor):
    def __init__(self, cfg: DictConfig, stage_str="model_init") -> None:
        super().__init__(cfg, stage_str=stage_str)

        self.out_model: Asset = self.assets_out["model"]
        out_model_handler: PyTorchModel

        self.model_seed_template = cfg.model.model_seed
        self.model_iter = cfg.model_num
        self.seed_factory = SeedFactory(self.model_seed_template)

    def execute(self) -> None:
        logger.debug(f"Running {self.__class__.__name__} execute()")

        context = dict(
            model_num=self.model_iter,
        )

        with self.name_tracker.set_contexts(context):
            if self.out_model.path.exists():
                logger.warning("Model already created. Skipping!")
                return

        seed = self.seed_factory.get_seed(model_num=self.model_iter)

        logger.info(
            f"Initializing model {self.model_iter} with seed {seed}."
        )

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        model = self.make_model()

        with self.name_tracker.set_contexts(context):
            self.out_model.write(
                model=model,
                epoch="init",
            )
