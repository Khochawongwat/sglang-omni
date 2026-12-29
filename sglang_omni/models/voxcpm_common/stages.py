# SPDX-License-Identifier: Apache-2.0
"""Stage factories shared by VoxCPM 1.x and VoxCPM2."""

from __future__ import annotations

from collections.abc import Mapping

from sglang_omni.models.voxcpm_common.engine_builder import VoxCPMEngineBuilder
from sglang_omni.models.voxcpm_common.engine_io import VoxCPMSGLangRequestData
from sglang_omni.models.voxcpm_common.reference_encode import (
    bind_preprocessing_thread_device,
    preprocess_voxcpm_payload,
)
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.threaded_simple_scheduler import ThreadedSimpleScheduler


def create_voxcpm_preprocessing_executor(
    model_path: str, *, variant: str
) -> ThreadedSimpleScheduler[StagePayload, StagePayload]:
    del model_path
    if variant not in {"voxcpm", "voxcpm2"}:
        raise ValueError(f"unsupported VoxCPM variant: {variant}")
    else:
        pass
    return ThreadedSimpleScheduler(
        lambda payload: preprocess_voxcpm_payload(payload, variant=variant),
        max_concurrency=8,
        thread_initializer=bind_preprocessing_thread_device,
    )


def create_voxcpm_tts_engine_executor(
    model_path: str,
    *,
    variant: str,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str = "bfloat16",
    server_args_overrides: Mapping[str, object] | None = None,
    total_gpu_memory_fraction: float | None = None,
) -> OmniScheduler[VoxCPMSGLangRequestData]:
    return VoxCPMEngineBuilder(
        variant=variant,
        total_gpu_memory_fraction=total_gpu_memory_fraction,
    ).build(
        model_path,
        device=device,
        gpu_id=gpu_id,
        dtype=dtype,
        server_args_overrides=server_args_overrides,
    )


__all__ = [
    "create_voxcpm_preprocessing_executor",
    "create_voxcpm_tts_engine_executor",
]
