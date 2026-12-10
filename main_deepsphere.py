"""
This script runs a pipeline for training and prediction of the cleaned
CMB signal using DeepSphere.

Usage:
    python main_deepsphere.py
"""

import logging

import hydra

from cmbml.core import PipelineContext, LogMaker

from deepsphere_unet import (
    CheckGPULoadExecutor,
    ModelInitExecutor,
    DeterministicTrainingExecutor,
    PredictionExecutor,
)
from cmbml.sim_stats.ex import CheckPreprocessingExecutor
from cmbml.analysis.ex import (
    CommonRealPostExecutor,
    CommonPredPostExecutor,
    ShowSimsPostExecutor,
    PixelAnalysisExecutor,
    PixelSummaryExecutor,
    PixelSummaryFigsExecutor,
    MakePredPowerSpectrumExecutor,
    LossPlotExecutor,
    BundleTrueExecutor,
    BundlePredExecutor,
    GetPolyDegreeExecutor,
    BundleSmoothExecutor,
    MakeMeanSpectrumExecutor,
    GetPerEllMetricsExecutor,
    GetScalarMetricsExecutor,
    GetPerSimMetricsExecutor,
    GetScalarUncertaintyExecutor,
)


logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="cfg", config_name="config_deepsphere")
def run_deepsphere(cfg):
    logger.debug(f"Running {__name__} in {__file__}")

    if cfg.model.gpu_check.only:
        run(cfg, [CheckGPULoadExecutor])
        return

    pipes = [
        # Model preparation
        CheckPreprocessingExecutor,
        ModelInitExecutor,

        # Training and diagnostics
        DeterministicTrainingExecutor,
        LossPlotExecutor,

        # Inference (direct RING FITS output)
        PredictionExecutor,

        # Power spectrum generation (shared mask must already exist)
        # MaskCreatorExecutor,
        MakePredPowerSpectrumExecutor,

        # Power spectrum preparation (deferred)
        # BundleTrueExecutor,
        # BundlePredExecutor,
        # GetPolyDegreeExecutor,
        # BundleSmoothExecutor,

        # Power spectrum evaluation (deferred)
        # MakeMeanSpectrumExecutor,
        # GetPerEllMetricsExecutor,
        # GetScalarMetricsExecutor,
        # GetPerSimMetricsExecutor,
        # GetScalarUncertaintyExecutor,

        # Pixel-space analysis
        # CommonRealPostExecutor,
        CommonPredPostExecutor,
        # ShowSimsPostExecutor,
        # PixelAnalysisExecutor,
        # PixelSummaryExecutor,
        # PixelSummaryFigsExecutor,
    ]
    run(cfg, pipes)


def run(cfg, pipes):
    log_maker = LogMaker(cfg)
    log_maker.log_procedure_to_hydra(source_script=__file__)

    pipeline_context = PipelineContext(cfg, log_maker)
    for pipe in pipes:
        pipeline_context.add_pipe(pipe)

    pipeline_context.prerun_pipeline()
    try:
        pipeline_context.run_pipeline()
    except Exception as e:
        logger.exception("An exception occurred during the pipeline.", exc_info=e)
        raise
    finally:
        logger.info("Pipeline completed.")
        if not cfg.model.gpu_check.only:
            log_maker.copy_hydra_run_to_dataset_log()


if __name__ == "__main__":
    run_deepsphere()
