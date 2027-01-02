# SPDX-License-Identifier: Apache-2.0
"""In-process reference-audio encoding service for VoxCPM2 preprocessing."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch

from sglang_omni.models.voxcpm_common.audio_vae import AudioVAE
from sglang_omni.models.voxcpm_common.engine_io import (
    REFERENCE_LATENT_CACHE_CAPACITY,
    PaddingMode,
    assign_reference_latents,
    decode_reference_samples,
    encode_padded_waveform,
    pad_reference_samples,
    reference_padding_modes,
    resolve_reference_source,
)
from sglang_omni.models.voxcpm_common.request_builders import build_voxcpm_state
from sglang_omni.preprocessing.cache_key import hash_bytes
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.pipeline_state import store_state
from sglang_omni.scheduling.reference_encoder import (
    ReferenceEncodeService,
    TensorReferenceEncodeHook,
)
from sglang_omni.utils.cuda_staging import new_device_event

REFERENCE_PREPARE_CONCURRENCY_LIMIT = 8


@dataclass(kw_only=True)
class VoxCPMReferenceSnapshot:
    source: str | bytes
    content_key: str | None
    decoded_samples: np.ndarray | None = None


@dataclass(kw_only=True)
class VoxCPMPreparedReference:
    snapshot: VoxCPMReferenceSnapshot
    padding_mode: PaddingMode


class VoxCPMReferenceEncodeHook(
    TensorReferenceEncodeHook[VoxCPMPreparedReference, VoxCPMPreparedReference]
):
    model_id = "voxcpm"
    encoder_id = "audio_vae"
    artifact_kind = "reference_latents"
    storage_dtype = torch.float32
    output_dtype = torch.float32

    def __init__(
        self,
        *,
        vae: AudioVAE,
        device: torch.device,
        patch_size: int,
        feat_dim: int,
        model_revision: str,
    ) -> None:
        self.vae = vae
        self.device = device
        self.patch_size = patch_size
        self.feat_dim = feat_dim
        self.model_revision = model_revision
        self.encoder_config_hash = f"voxcpm2:{patch_size}:{feat_dim}"
        self.device_module = torch.get_device_module(device)
        self.encode_stream = self.device_module.Stream(device=device)
        self.encode_stream.wait_stream(self.device_module.current_stream(device))
        self.timeout_seconds: float | None = None
        self.encode_executor: ThreadPoolExecutor | None = None
        self.encode_done_event = new_device_event(device, blocking=True)

    def start(self, timeout_seconds: float) -> None:
        self.timeout_seconds = timeout_seconds
        self.encode_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="voxcpm-reference-encode"
        )
        try:
            self.encode_executor.submit(
                self.device_module.set_device, self.device
            ).result(timeout=timeout_seconds)
        except BaseException:
            self.encode_executor.shutdown(wait=False, cancel_futures=True)
            self.encode_executor = None
            raise

    def close(self) -> None:
        if self.encode_executor is not None:
            self.encode_executor.shutdown()
        else:
            pass

    def input_key(self, prepared_reference: VoxCPMPreparedReference) -> str | None:
        return prepared_reference.snapshot.content_key

    def options_key(self, prepared_reference: VoxCPMPreparedReference) -> str:
        return prepared_reference.padding_mode

    def encode_one(self, prepared_reference: VoxCPMPreparedReference) -> torch.Tensor:
        snapshot = prepared_reference.snapshot
        if snapshot.decoded_samples is None:
            snapshot.decoded_samples = decode_reference_samples(
                snapshot.source,
                target_sample_rate=int(self.vae.sample_rate),
                variant="voxcpm2",
            )
        else:
            pass
        padded_samples = pad_reference_samples(
            snapshot.decoded_samples,
            alignment_samples=self.patch_size * int(self.vae.encoder_chunk_size),
            padding_mode=prepared_reference.padding_mode,
        )
        assert self.encode_executor is not None
        assert self.timeout_seconds is not None
        future = self.encode_executor.submit(self.encode_waveform, padded_samples)
        try:
            return future.result(timeout=self.timeout_seconds)
        except TimeoutError:
            future.cancel()
            raise

    def encode_waveform(self, padded_samples: np.ndarray) -> torch.Tensor:
        waveform_tensor = torch.as_tensor(padded_samples, dtype=torch.float32)
        with self.device_module.stream(self.encode_stream):
            device_waveform = waveform_tensor.to(
                self.device, non_blocking=True
            ).reshape(1, -1)
            flat_latents = encode_padded_waveform(
                device_waveform,
                vae=self.vae,
                feat_dim=self.feat_dim,
            )
            self.encode_done_event.record(self.encode_stream)
        self.encode_done_event.synchronize()
        with self.device_module.stream(self.encode_stream):
            host_flat_latents = flat_latents.cpu()
        return host_flat_latents.reshape(-1, self.patch_size, self.feat_dim)


class VoxCPMReferenceEncoder:
    def __init__(
        self,
        *,
        vae: AudioVAE,
        device: torch.device,
        patch_size: int,
        feat_dim: int,
        model_revision: str,
    ) -> None:
        self.encode_hook = VoxCPMReferenceEncodeHook(
            vae=vae,
            device=device,
            patch_size=patch_size,
            feat_dim=feat_dim,
            model_revision=model_revision,
        )
        self.service: ReferenceEncodeService[
            VoxCPMPreparedReference,
            torch.Tensor,
            torch.Tensor,
            VoxCPMPreparedReference,
        ] = ReferenceEncodeService(
            self.encode_hook,
            max_items=REFERENCE_LATENT_CACHE_CAPACITY,
            log_prefix="VoxCPM reference cache",
        )
        self.reference_prepare_semaphore = threading.Semaphore(
            REFERENCE_PREPARE_CONCURRENCY_LIMIT
        )
        self.encode_hook.start(self.service.timeout_s)

    def close(self) -> None:
        self.service.close()

    def prepare(self, payload: StagePayload) -> StagePayload:
        state = build_voxcpm_state(payload, variant="voxcpm2")
        if state.reference_audio is None:
            return store_state(payload, state)
        else:
            pass
        with self.reference_prepare_semaphore:
            source = resolve_reference_source(state.reference_audio)
            snapshot = VoxCPMReferenceSnapshot(
                source=source,
                content_key=(
                    f"bytes:{hash_bytes(source)}" if isinstance(source, bytes) else None
                ),
            )
            latents_by_padding_mode: dict[PaddingMode, torch.Tensor] = {}
            for padding_mode in reference_padding_modes(state.reference_mode):
                latents_by_padding_mode[padding_mode] = self.service.get_or_encode(
                    VoxCPMPreparedReference(
                        snapshot=snapshot, padding_mode=padding_mode
                    ),
                    desc=f"VoxCPM reference (voxcpm2, {padding_mode})",
                )
        state.reference_latents, state.isolated_latents = assign_reference_latents(
            state.reference_mode, latents_by_padding_mode
        )
        state.reference_audio = None
        return store_state(payload, state)


__all__ = ["VoxCPMReferenceEncoder"]
