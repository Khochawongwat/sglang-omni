# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from sglang_omni.models.voxcpm_common.audio_vae import AudioVAE, AudioVAEV2
from sglang_omni.models.voxcpm_common.engine_io import (
    ReferenceCacheKey,
    ReferenceLatentCache,
    decode_reference_samples,
    read_reference_source,
)
from sglang_omni.models.voxcpm_common.request_builders import build_voxcpm_state
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.pipeline_state import store_state


@dataclass(kw_only=True)
class VoxCPMPreprocessingContext:
    vae: AudioVAE | AudioVAEV2
    device: torch.device
    patch_size: int
    feat_dim: int
    reference_cache: ReferenceLatentCache
    encode_stream: torch.Stream
    single_encode_launch_thread: ThreadPoolExecutor


PREPROCESSING_CONTEXT: VoxCPMPreprocessingContext | None = None


def set_voxcpm_preprocessing_context(
    *,
    vae: AudioVAE | AudioVAEV2,
    device: torch.device,
    patch_size: int,
    feat_dim: int,
) -> None:
    global PREPROCESSING_CONTEXT
    PREPROCESSING_CONTEXT = VoxCPMPreprocessingContext(
        vae=vae,
        device=device,
        patch_size=patch_size,
        feat_dim=feat_dim,
        reference_cache=ReferenceLatentCache(),
        encode_stream=torch.cuda.Stream(device=device),
        single_encode_launch_thread=ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="voxcpm-reference-encode",
            initializer=torch.cuda.set_device,
            initargs=(device,),
        ),
    )


def bind_preprocessing_thread_device() -> None:
    context = PREPROCESSING_CONTEXT
    if context is not None:
        torch.cuda.set_device(context.device)
    else:
        pass


def queue_reference_encode_without_waiting(
    padded_samples: np.ndarray, context: VoxCPMPreprocessingContext
) -> tuple[torch.Tensor, torch.Event]:
    host_waveform = torch.as_tensor(padded_samples, dtype=torch.float32).pin_memory()
    encoded_event = torch.cuda.Event()
    with torch.cuda.stream(context.encode_stream):
        waveform = host_waveform.to(context.device, non_blocking=True).reshape(1, -1)
        with torch.inference_mode():
            flat = (
                context.vae.encode(waveform, int(context.vae.sample_rate))
                .transpose(1, 2)
                .reshape(-1, context.feat_dim)
                .float()
            )
        host_flat = torch.empty(flat.shape, dtype=torch.float32, pin_memory=True)
        host_flat.copy_(flat, non_blocking=True)
        encoded_event.record(context.encode_stream)
    return host_flat, encoded_event


def preprocess_voxcpm_payload(
    payload: StagePayload, *, variant: Literal["voxcpm", "voxcpm2"]
) -> StagePayload:
    state = build_voxcpm_state(payload, variant=variant)
    context = PREPROCESSING_CONTEXT
    if state.reference_audio is None or context is None:
        return store_state(payload, state)
    else:
        pass
    padding_modes: tuple[Literal["left", "right"], ...]
    if state.reference_mode == "ref_continuation":
        padding_modes = ("right", "left")
    elif state.reference_mode == "isolated":
        padding_modes = ("right",)
    else:
        padding_modes = ("left",)
    source = read_reference_source(state.reference_audio)
    digest = hashlib.sha256(source).hexdigest() if isinstance(source, bytes) else None
    align = context.patch_size * int(context.vae.encoder_chunk_size)
    samples: np.ndarray | None = None
    latents: dict[str, torch.Tensor] = {}
    for padding_mode in padding_modes:
        reference_key: ReferenceCacheKey | None = (
            None
            if digest is None
            else (digest, padding_mode, variant, context.patch_size, context.feat_dim)
        )
        cached = (
            None
            if reference_key is None
            else context.reference_cache.get(reference_key, torch.device("cpu"))
        )
        if cached is None:
            if samples is None:
                samples = decode_reference_samples(
                    source,
                    target_sample_rate=int(context.vae.sample_rate),
                    variant=variant,
                )
            else:
                pass
            padding = -len(samples) % align
            host_flat, encoded_event = context.single_encode_launch_thread.submit(
                queue_reference_encode_without_waiting,
                np.pad(
                    samples, (padding, 0) if padding_mode == "left" else (0, padding)
                ),
                context,
            ).result()
            encoded_event.synchronize()
            cached = (
                host_flat.reshape(-1, context.patch_size, context.feat_dim),
                host_flat,
            )
            if reference_key is not None:
                context.reference_cache.put(reference_key, cached)
            else:
                pass
        else:
            pass
        latents[padding_mode] = cached[0]
    state.reference_latents = latents[padding_modes[-1]]
    if state.reference_mode == "ref_continuation":
        state.isolated_latents = latents["right"]
    else:
        pass
    return store_state(payload, state)


__all__ = [
    "bind_preprocessing_thread_device",
    "preprocess_voxcpm_payload",
    "set_voxcpm_preprocessing_context",
]
