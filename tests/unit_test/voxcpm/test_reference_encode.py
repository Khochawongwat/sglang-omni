# SPDX-License-Identifier: Apache-2.0
"""VoxCPM reference preparation, cache ownership and scheduler handoff."""

from __future__ import annotations

import base64
import pickle
import threading
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import soundfile
import torch
from torch import nn

from sglang_omni.config.runtime import resolve_stage_factory_args
from sglang_omni.models.voxcpm2.config import VoxCPM2PipelineConfig
from sglang_omni.models.voxcpm_common import (
    audio_vae_arena,
    engine_builder,
    engine_io,
    reference_encode,
)
from sglang_omni.models.voxcpm_common.audio_vae import AudioVAEV2
from sglang_omni.models.voxcpm_common.payload_types import VoxCPMState
from sglang_omni.models.voxcpm_common.pipeline import (
    VOXCPM2_PREPROCESSING_CONCURRENCY,
    VoxCPMReferenceContext,
)
from sglang_omni.models.voxcpm_common.stages import (
    create_voxcpm_preprocessing_executor,
    create_voxcpm_tts_engine_executor,
)
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.scheduling.streaming_vocoder import vocoder_decode_stream_priority
from sglang_omni.serve.openai_errors import generation_error_status_code
from sglang_omni.utils.audio import AudioDecodeError
from tests.unit_test.fixtures.accelerator import require_cuda

PreprocessingStage = SimpleScheduler[StagePayload, StagePayload]


@pytest.fixture
def small_vae() -> AudioVAEV2:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        return AudioVAEV2(
            encoder_dim=32,
            encoder_rates=[2],
            latent_dim=4,
            decoder_dim=32,
            decoder_rates=[2, 2],
        ).eval()


@pytest.mark.parametrize("mode", ["isolated", "continuation"])
def test_v2_reference_alignment_uses_encoder_stride(
    mode: str, tmp_path: Path, small_vae: AudioVAEV2
) -> None:
    """Reference alignment and playback use different sample counts per latent frame."""
    vae = small_vae
    reference_path = tmp_path / "reference.wav"
    samples = torch.linspace(-0.5, 0.5, 19)
    soundfile.write(reference_path, samples.numpy(), 16000, subtype="FLOAT")
    padding = (0, 5) if mode == "isolated" else (5, 0)
    padded = torch.nn.functional.pad(samples, padding)
    expected = vae.encode(padded.unsqueeze(0), 16000).view(4, 3, 4).permute(1, 2, 0)
    patches, _ = engine_io.encode_reference(
        reference_path.read_bytes(),
        vae=vae,
        device=torch.device("cpu"),
        patch_size=4,
        feat_dim=4,
        padding_mode="right" if mode == "isolated" else "left",
        variant="voxcpm2",
    )
    torch.testing.assert_close(patches, expected, rtol=0, atol=0)


@pytest.fixture
def voice_path(tmp_path: Path, request: pytest.FixtureRequest) -> Path:
    path = tmp_path / "voice.wav"
    samples = np.linspace(-0.4, 0.4, getattr(request, "param", 19), dtype=np.float32)
    soundfile.write(path, samples, 16000, subtype="FLOAT")
    return path


def voice_request(
    source: str | bytes | None,
    mode: str = "isolated",
    request_id: str = "voice",
    stream: bool = False,
) -> StagePayload:
    params = {"ref_audio": source}
    if mode in ("continuation", "ref_continuation"):
        params.update(ref_text="prompt ", reference_mode=mode)
    else:
        pass
    return StagePayload(
        request_id=request_id,
        request=OmniRequest(
            inputs={"text": "hello"},
            params={"stream": stream},
            metadata={"tts_params": params},
        ),
        data={},
    )


@pytest.fixture
def encoder(
    request: pytest.FixtureRequest, small_vae: AudioVAEV2
) -> Iterator[reference_encode.VoxCPMReferenceEncoder]:
    if getattr(request, "param", "cpu") == "cuda":
        require_cuda()
        small_vae.cuda()
    else:
        request.getfixturevalue("streams")
    with closing(
        reference_encode.VoxCPMReferenceEncoder(
            vae=small_vae,
            device=next(small_vae.parameters()).device,
            patch_size=4,
            feat_dim=4,
            model_revision="/checkpoint/voxcpm2",
        )
    ) as reference_encoder:
        yield reference_encoder


@pytest.fixture
def stage(
    encoder: reference_encode.VoxCPMReferenceEncoder,
) -> Iterator[PreprocessingStage]:
    context = VoxCPMReferenceContext()
    scheduler = create_voxcpm_preprocessing_executor(
        "unused",
        variant="voxcpm2",
        max_concurrency=VOXCPM2_PREPROCESSING_CONCURRENCY,
        reference_context=context,
    )
    context.prepare_payload = encoder.prepare
    thread = threading.Thread(target=scheduler.start, daemon=True)
    thread.start()
    try:
        yield scheduler
    finally:
        scheduler.stop()
        thread.join(timeout=5)
        assert not thread.is_alive()


def run_stage(stage: PreprocessingStage, *requests: StagePayload) -> list[StagePayload]:
    for payload in requests:
        stage.enqueue(
            IncomingMessage(
                request_id=payload.request_id, type="new_request", data=payload
            )
        )
    results = []
    for _ in requests:
        message = stage.outbox.get(timeout=10)
        if message.type == "error":
            raise message.data
        else:
            pass
        assert message.type == "result"
        results.append(message.data)
    assert sorted(payload.request_id for payload in results) == sorted(
        payload.request_id for payload in requests
    )
    return results


@pytest.fixture
def streams(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    module = MagicMock()
    active = threading.local()
    module.bound_threads = []
    module.set_device.side_effect = lambda device: module.bound_threads.append(
        threading.current_thread()
    )

    @contextmanager
    def on_stream(stream: torch.Stream) -> Iterator[None]:
        active.stream = stream
        try:
            yield
        finally:
            active.stream = module.model_stream

    module.stream.side_effect = on_stream
    module.current_stream.side_effect = lambda device: getattr(
        active, "stream", module.model_stream
    )
    monkeypatch.setattr(torch, "get_device_module", lambda device: module)
    return module


def assert_no_latents(payload: StagePayload) -> None:
    assert not any(
        key.startswith(("isolated_latents", "reference_latents"))
        for key in payload.data
    )


@pytest.mark.parametrize(
    ("mode", "encoder", "voice_path"),
    [
        ("isolated", "cpu", 19),
        ("continuation", "cpu", 19),
        ("ref_continuation", "cpu", 19),
        ("none", "cpu", 19),
        pytest.param("ref_continuation", "cuda", 19, marks=pytest.mark.accelerator),
        pytest.param("ref_continuation", "cuda", 24, marks=pytest.mark.accelerator),
    ],
    indirect=["encoder", "voice_path"],
)
def test_prompt_and_terminal_payload(
    mode: str,
    encoder: reference_encode.VoxCPMReferenceEncoder,
    voice_path: Path,
    small_vae: AudioVAEV2,
    stage: PreprocessingStage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-encoded latents must match inline prompt tensors and drop after terminalization."""
    device = next(small_vae.parameters()).device
    model = nn.Linear(4, 4).to(device)
    model.model = SimpleNamespace(patch_size=4, feat_dim=4)
    tokenizer = MagicMock(eos_token_id=2)
    tokenizer.encode.side_effect = lambda text: list(text.encode())
    tokenizer.__len__.return_value = 256
    build, finish = engine_io.make_voxcpm_scheduler_adapters(
        model=model,
        tokenizer=tokenizer,
        vae=small_vae,
        variant="voxcpm2",
        reset_request=Mock(),
    )
    audio = voice_path.read_bytes()
    sources = {
        "isolated": str(voice_path),
        "continuation": audio,
        "ref_continuation": "data:audio/wav;base64,"
        + base64.b64encode(audio).decode("ascii"),
        "none": None,
    }
    source = sources[mode]
    fallback = create_voxcpm_preprocessing_executor(
        "unused",
        variant="voxcpm2",
        max_concurrency=VOXCPM2_PREPROCESSING_CONCURRENCY,
    )
    inline = build(fallback.fn(voice_request(source, mode)))
    assert (inline.initial_decode_context is not None) == (
        mode in ("continuation", "ref_continuation")
    )
    decode = Mock(wraps=engine_io.decode_reference_samples)
    monkeypatch.setattr(reference_encode, "decode_reference_samples", decode)
    monkeypatch.setattr(
        engine_io,
        "encode_reference",
        Mock(side_effect=AssertionError("re-encoded in builder")),
    )
    load = Mock(wraps=encoder.encode_hook.load_artifact)
    monkeypatch.setattr(encoder.encode_hook, "load_artifact", load)
    original = small_vae.encode

    def encode(waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
        assert encoder.encode_hook.encode_stream is not None
        assert (
            torch.get_device_module(device).current_stream(device)
            == encoder.encode_hook.encode_stream
        )
        return original(waveform, sample_rate)

    calls = Mock(side_effect=encode)
    monkeypatch.setattr(small_vae, "encode", calls)
    for stream in (True, False):
        payload = run_stage(stage, voice_request(source, mode, str(stream), stream))[0]
        if source is not None:
            assert "reference_audio" not in payload.data
            latents = payload.data["reference_latents"]
            assert latents.device.type == "cpu" and not latents.is_pinned()
            assert VoxCPMState.from_dict(payload.data).reference_latents is latents
        else:
            pass
        prepared = build(payload)
        assert_no_latents(payload)
        assert prepared.is_streaming == stream
        assert torch.equal(prepared.input_ids, inline.input_ids)
        assert torch.equal(prepared.feat_mask, inline.feat_mask)
        torch.testing.assert_close(prepared.feat, inline.feat, rtol=0, atol=0)
        expected = inline.initial_decode_context
        torch.testing.assert_close(
            prepared.initial_decode_context,
            None if expected is None else expected.cpu(),
            rtol=0,
            atol=0,
        )
        if stream:
            prepared.generated_pcm16 = [b"\x00\x00"]
        else:
            prepared.generated_audio = [torch.zeros(4)]
        assert_no_latents(finish(prepared))
        if source is not None and stream:
            latents.fill_(float("nan"))
        else:
            pass
    assert all(not call.args[0].is_pinned() for call in load.call_args_list)
    assert decode.call_count == int(source is not None)
    assert (
        calls.call_count
        == {"none": 0, "isolated": 1, "continuation": 1, "ref_continuation": 2}[mode]
    )


def test_changing_reference(
    voice_path: Path,
    small_vae: AudioVAEV2,
    stage: PreprocessingStage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A request keeps the clip it read, and caches only that clip, while its file changes and changes back."""
    original = voice_path.read_bytes()
    soundfile.write(
        voice_path,
        np.linspace(0.4, -0.4, 19, dtype=np.float32),
        16000,
        subtype="FLOAT",
    )
    other = voice_path.read_bytes()
    voice_path.write_bytes(original)

    def decode_while_file_changes(
        source: str | bytes,
        *,
        target_sample_rate: int,
        variant: Literal["voxcpm", "voxcpm2"],
    ) -> np.ndarray:
        voice_path.write_bytes(other)
        samples = engine_io.decode_reference_samples(
            source, target_sample_rate=target_sample_rate, variant=variant
        )
        voice_path.write_bytes(original)
        return samples

    def assert_latents(request_id: str, audio: bytes) -> None:
        payload = voice_request(str(voice_path), "ref_continuation", request_id)
        state = VoxCPMState.from_dict(run_stage(stage, payload)[0].data)
        for padding_mode, latents in (
            ("right", state.isolated_latents),
            ("left", state.reference_latents),
        ):
            expected, _ = engine_io.encode_reference(
                audio,
                vae=small_vae,
                device=torch.device("cpu"),
                patch_size=4,
                feat_dim=4,
                padding_mode=padding_mode,
            )
            assert torch.equal(latents, expected)

    with monkeypatch.context() as patch:
        patch.setattr(
            reference_encode, "decode_reference_samples", decode_while_file_changes
        )
        assert_latents("changing", original)
    assert_latents("cached", original)
    voice_path.write_bytes(other)
    assert_latents("replaced", other)


@pytest.mark.parametrize(
    ("mode", "encodes"), [("continuation", 1), ("ref_continuation", 2)]
)
def test_concurrent_requests(
    mode: str,
    encodes: int,
    voice_path: Path,
    small_vae: AudioVAEV2,
    streams: MagicMock,
    stage: PreprocessingStage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent requests for the same reference share one encode per padding mode on the worker thread."""
    concurrency = reference_encode.REFERENCE_PREPARE_CONCURRENCY_LIMIT
    barrier = threading.Barrier(concurrency, timeout=5)
    readers, decoders, workers = set(), [], []
    original = small_vae.encode
    original_resolve = reference_encode.resolve_reference_source

    def resolve_together(
        source: engine_io.ReferenceAudioInput,
    ) -> str | bytes:
        readers.add(threading.get_ident())
        barrier.wait()
        return original_resolve(source)

    def decode(
        source: str | bytes,
        *,
        target_sample_rate: int,
        variant: Literal["voxcpm", "voxcpm2"],
    ) -> np.ndarray:
        decoders.append(threading.get_ident())
        return engine_io.decode_reference_samples(
            source, target_sample_rate=target_sample_rate, variant=variant
        )

    def encode(waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
        workers.append(threading.get_ident())
        return original(waveform, sample_rate)

    monkeypatch.setattr(reference_encode, "resolve_reference_source", resolve_together)
    monkeypatch.setattr(reference_encode, "decode_reference_samples", decode)
    monkeypatch.setattr(small_vae, "encode", encode)
    requests = [
        voice_request(str(voice_path), mode, str(i)) for i in range(concurrency)
    ]
    results = run_stage(stage, *requests)
    assert len(readers) == concurrency
    assert set(decoders) <= readers
    assert 1 <= len(decoders) <= encodes
    assert len(workers) == encodes and len(set(workers)) == 1
    assert readers.isdisjoint(workers)
    assert streams.bound_threads[0].ident == workers[0]
    states = [VoxCPMState.from_dict(payload.data) for payload in results]
    assert states[0].reference_latents is not None
    assert (states[0].isolated_latents is not None) == (mode == "ref_continuation")
    for state in states[1:]:
        assert torch.equal(state.reference_latents, states[0].reference_latents)
        torch.testing.assert_close(
            state.isolated_latents, states[0].isolated_latents, rtol=0, atol=0
        )


def test_different_clips_encode_one_at_a_time(
    tmp_path: Path,
    small_vae: AudioVAEV2,
    stage: PreprocessingStage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Requests with different clips never encode together, and each gets the latents of its own clip."""
    expected = {}
    for index in range(reference_encode.REFERENCE_PREPARE_CONCURRENCY_LIMIT):
        path = tmp_path / f"voice-{index}.wav"
        samples = np.linspace(-0.4, 0.1 * index, 19, dtype=np.float32)
        soundfile.write(path, samples, 16000, subtype="FLOAT")
        expected[str(path)], _ = engine_io.encode_reference(
            str(path),
            vae=small_vae,
            device=torch.device("cpu"),
            patch_size=4,
            feat_dim=4,
            padding_mode="right",
        )
    original = small_vae.encode
    encoding = threading.Lock()

    def encode(waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
        assert encoding.acquire(blocking=False), "two clips encode at the same time"
        try:
            time.sleep(0.01)
            return original(waveform, sample_rate)
        finally:
            encoding.release()

    monkeypatch.setattr(small_vae, "encode", encode)
    results = run_stage(
        stage, *(voice_request(source, request_id=source) for source in expected)
    )
    for payload in results:
        latents = VoxCPMState.from_dict(payload.data).reference_latents
        assert torch.equal(latents, expected[payload.request_id])


def test_waits_before_publishing(
    streams: MagicMock,
    voice_path: Path,
    encoder: reference_encode.VoxCPMReferenceEncoder,
    stage: PreprocessingStage,
) -> None:
    """Results and cache entries stay hidden until the transfer completion event synchronizes."""
    entered, release = threading.Event(), threading.Event()
    event = streams.Event.return_value

    def synchronize() -> None:
        event.record.assert_called_once_with(streams.Stream.return_value)
        entered.set()
        assert release.wait(timeout=10)

    event.synchronize.side_effect = synchronize
    payload = voice_request(str(voice_path))
    stage.enqueue(
        IncomingMessage(request_id=payload.request_id, type="new_request", data=payload)
    )
    try:
        assert entered.wait(timeout=5)
        assert not len(encoder.service.cache)
        assert stage.outbox.empty()
    finally:
        release.set()
    assert stage.outbox.get(timeout=5).type == "result"
    assert len(encoder.service.cache) == 1


def test_cache_keeps_checkpoint_revisions_apart(
    encoder: reference_encode.VoxCPMReferenceEncoder,
    small_vae: AudioVAEV2,
) -> None:
    """Latents encoded with one checkpoint revision are not reused for another."""
    snapshot = reference_encode.VoxCPMReferenceSnapshot(
        source=b"audio", content_key="bytes:abc"
    )
    prepared = reference_encode.VoxCPMPreparedReference(
        snapshot=snapshot, padding_mode="left"
    )
    primary_key = encoder.encode_hook.cache_key(prepared)
    other_hook = reference_encode.VoxCPMReferenceEncodeHook(
        vae=small_vae,
        device=next(small_vae.parameters()).device,
        patch_size=4,
        feat_dim=4,
        model_revision="/checkpoint/voxcpm2-other",
    )
    other_key = other_hook.cache_key(prepared)
    assert primary_key is not None and other_key is not None
    assert primary_key.model_revision == "/checkpoint/voxcpm2"
    assert primary_key.to_string() != other_key.to_string()


def test_text_only_request_bypasses_reference_semaphore(
    voice_path: Path,
    stage: PreprocessingStage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Text-only requests must finish while the semaphore holds extra reference requests back."""
    limit = reference_encode.REFERENCE_PREPARE_CONCURRENCY_LIMIT
    entered_count = 0
    entered_lock = threading.Lock()
    all_entered = threading.Event()
    release_refs = threading.Event()
    original_resolve = reference_encode.resolve_reference_source

    def blocked_resolve(
        source: engine_io.ReferenceAudioInput,
    ) -> str | bytes:
        nonlocal entered_count
        with entered_lock:
            entered_count += 1
            if entered_count == limit:
                all_entered.set()
            else:
                pass
        assert release_refs.wait(timeout=5)
        return original_resolve(source)

    monkeypatch.setattr(reference_encode, "resolve_reference_source", blocked_resolve)
    for index in range(limit + 1):
        payload = voice_request(str(voice_path), "isolated", f"ref-{index}")
        stage.enqueue(
            IncomingMessage(
                request_id=payload.request_id, type="new_request", data=payload
            )
        )
    try:
        assert all_entered.wait(timeout=5)
        text_payload = voice_request(None, "isolated", "text-only")
        stage.enqueue(
            IncomingMessage(
                request_id=text_payload.request_id,
                type="new_request",
                data=text_payload,
            )
        )
        message = stage.outbox.get(timeout=5)
        assert message.type == "result"
        assert message.request_id == "text-only"
        with entered_lock:
            assert entered_count == limit
    finally:
        release_refs.set()
    remaining = [stage.outbox.get(timeout=5) for _ in range(limit + 1)]
    assert all(message.type == "result" for message in remaining)


@pytest.mark.parametrize(
    "case",
    [
        "shutdown",
        "build_failure",
        "init_failure",
        "split",
        "cpu",
        "voxcpm",
        "no_context",
    ],
)
def test_pipeline_lifecycle(
    case: str,
    streams: MagicMock,
    small_vae: AudioVAEV2,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Engine builder owns encoder startup, failure cleanup, shutdown, and eligibility guards."""
    config = VoxCPM2PipelineConfig(model_path="checkpoint")
    if case == "split":
        config.stage_named("preprocessing").process = "cpu"
    else:
        pass
    arguments = [resolve_stage_factory_args(stage, config) for stage in config.stages]
    preprocessing, engine = pickle.loads(pickle.dumps(arguments))
    assert preprocessing["max_concurrency"] == VOXCPM2_PREPROCESSING_CONCURRENCY
    context = engine.get("reference_context")
    assert context is preprocessing.get("reference_context")
    assert (context is None) == (case == "split")
    if case == "voxcpm":
        engine["variant"] = "voxcpm"
    elif case == "no_context":
        engine["reference_context"] = None
    else:
        pass
    monkeypatch.setattr(
        engine_builder.VoxCPMEngineBuilder, "build", lambda self, *args, **kwargs: self
    )
    builder = create_voxcpm_tts_engine_executor(**engine)
    builder.vae = small_vae
    builder.source_checkpoint_directory = "/checkpoint/voxcpm2"
    device = torch.device("cpu" if case == "cpu" else "cuda:0")
    model = SimpleNamespace(
        parameters=lambda: iter([SimpleNamespace(device=device)]),
        model=SimpleNamespace(patch_size=4, feat_dim=4),
    )
    try:
        if case == "init_failure":
            streams.set_device.side_effect = RuntimeError("device init failed")
            with pytest.raises(RuntimeError, match="device init failed"):
                builder.setup_runtime_resources(model, SimpleNamespace())
            assert context.prepare_payload is None
            return
        else:
            pass
        builder.setup_runtime_resources(model, SimpleNamespace())
        if case in ("split", "cpu", "voxcpm", "no_context"):
            streams.Stream.assert_not_called()
            assert not builder.extra_scheduler_callbacks()
            return
        else:
            pass
        assert builder.reference_encoder is not None
        assert builder.reference_encoder.encode_hook.vae is small_vae
        assert (
            builder.reference_encoder.encode_hook.model_revision
            == "/checkpoint/voxcpm2"
        )
        assert context.prepare_payload == builder.reference_encoder.prepare
        assert config.reference_context.prepare_payload is None
        streams.set_device.assert_called_once_with(device)
        streams.Stream.assert_called_once_with(device=device)
        if case == "shutdown":
            builder.extra_scheduler_callbacks()["shutdown_callback"]()
        else:
            builder.cleanup_build_failure()
        assert not streams.bound_threads[0].is_alive()
        assert context.prepare_payload is None
    finally:
        builder.cleanup_build_failure()


def test_recovers_after_failure(
    voice_path: Path,
    small_vae: AudioVAEV2,
    encoder: reference_encode.VoxCPMReferenceEncoder,
    stage: PreprocessingStage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failed encodes and missing files do not poison the cache, and corrupt bytes still map to HTTP 400."""
    with monkeypatch.context() as patch:
        fail = Mock(side_effect=RuntimeError("encode failed"))
        patch.setattr(small_vae, "encode", fail)
        for index in range(reference_encode.REFERENCE_PREPARE_CONCURRENCY_LIMIT):
            with pytest.raises(RuntimeError, match="encode failed"):
                run_stage(
                    stage,
                    voice_request(str(voice_path), request_id=f"fail-{index}"),
                )
        assert fail.call_count == reference_encode.REFERENCE_PREPARE_CONCURRENCY_LIMIT
        assert len(encoder.service.cache) == 0
    recovered = run_stage(stage, voice_request(str(voice_path), request_id="retry"))[0]
    assert VoxCPMState.from_dict(recovered.data).reference_latents is not None
    assert len(encoder.service.cache) == 1
    with pytest.raises(RuntimeError):
        run_stage(stage, voice_request(f"{voice_path}.missing", request_id="missing"))
    assert len(encoder.service.cache) == 1
    with pytest.raises(AudioDecodeError) as error:
        run_stage(stage, voice_request(b"not a wav", request_id="corrupt"))
    assert generation_error_status_code(error.value) == 400


def test_close_waits_for_inflight_encode(
    voice_path: Path,
    small_vae: AudioVAEV2,
    encoder: reference_encode.VoxCPMReferenceEncoder,
    stage: PreprocessingStage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Closing the encoder waits for an in-flight background encode to finish."""
    original = small_vae.encode
    started = threading.Event()
    release = threading.Event()
    encode_finished = threading.Event()
    close_observed_finished: list[bool] = []

    def blocked_encode(waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
        started.set()
        assert release.wait(timeout=10)
        encoded = original(waveform, sample_rate)
        encode_finished.set()
        return encoded

    monkeypatch.setattr(small_vae, "encode", blocked_encode)
    assert encoder.encode_hook.encode_executor is not None
    shutdown_entered = threading.Event()
    original_shutdown = encoder.encode_hook.encode_executor.shutdown

    def tracked_shutdown(wait: bool = True, *, cancel_futures: bool = False) -> None:
        shutdown_entered.set()
        original_shutdown(wait=wait, cancel_futures=cancel_futures)

    monkeypatch.setattr(
        encoder.encode_hook.encode_executor, "shutdown", tracked_shutdown
    )
    payload = voice_request(str(voice_path), request_id="inflight")
    stage.enqueue(
        IncomingMessage(request_id=payload.request_id, type="new_request", data=payload)
    )

    def close_encoder() -> None:
        encoder.close()
        close_observed_finished.append(encode_finished.is_set())

    close_thread = threading.Thread(target=close_encoder, daemon=True)
    try:
        assert started.wait(timeout=5)
        close_thread.start()
        assert shutdown_entered.wait(timeout=5)
        time.sleep(0)
        assert close_thread.is_alive()
        assert not encode_finished.is_set()
    finally:
        release.set()
    close_thread.join(timeout=10)
    assert not close_thread.is_alive()
    assert close_observed_finished == [True]
    assert stage.outbox.get(timeout=5).type == "result"
    with pytest.raises(RuntimeError, match="after shutdown"):
        encoder.prepare(voice_request(str(voice_path), "continuation", "late"))


def test_resolve_reference_source_handles_http_urls(
    voice_path: Path,
    small_vae: AudioVAEV2,
    stage: PreprocessingStage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Background and inline reference encoding must agree on HTTP URL inputs."""
    audio_bytes = voice_path.read_bytes()
    response = SimpleNamespace(content=audio_bytes, raise_for_status=Mock())
    monkeypatch.setattr(engine_io.httpx, "get", Mock(return_value=response))
    source = "http://example.invalid/voice.wav"
    inline_latents, _ = engine_io.encode_reference(
        source,
        vae=small_vae,
        device=torch.device("cpu"),
        patch_size=4,
        feat_dim=4,
        padding_mode="right",
        variant="voxcpm2",
    )
    payload = run_stage(stage, voice_request(source))[0]
    state = VoxCPMState.from_dict(payload.data)
    assert state.reference_latents is not None
    torch.testing.assert_close(state.reference_latents, inline_latents, rtol=0, atol=0)
    with pytest.raises(ValueError, match="unsupported VoxCPM reference mode"):
        engine_io.reference_padding_modes("none")
    with pytest.raises(ValueError, match="unsupported VoxCPM reference mode"):
        engine_io.assign_reference_latents("none", {})


@pytest.mark.parametrize(
    ("variant", "device", "expected"),
    [
        ("voxcpm2", torch.device("cuda:0"), True),
        ("voxcpm2", torch.device("cpu"), False),
        ("voxcpm", torch.device("cuda:0"), False),
    ],
)
def test_engine_builder_top_priority_stream_follows_resolved_device(
    variant: str,
    device: torch.device,
    expected: bool,
) -> None:
    """Top-priority stream hint uses the resolved device so CPU on a CUDA host stays off."""
    builder = engine_builder.VoxCPMEngineBuilder(variant=variant)
    builder.device = device
    assert (
        builder.extra_scheduler_kwargs()["should_run_top_priority_stream"] is expected
    )


def test_audio_vae_graph_runner_sets_stream_priority_on_cuda(
    streams: MagicMock,
) -> None:
    """AudioVAE graph runner requests elevated stream priority on CUDA only."""
    streams.Stream.priority_range.return_value = (0, -5)
    expected_priority = vocoder_decode_stream_priority(streams)
    for device_type in ("cuda", "cpu"):
        streams.Stream.reset_mock()
        arena = SimpleNamespace(
            storage=SimpleNamespace(
                device=torch.device(device_type), dtype=torch.float32
            )
        )
        backend = SimpleNamespace(graph_pool_handle=Mock())
        audio_vae_arena.AudioVAEGraphRunner(
            arena,
            batch_sizes=[],
            latent_dim=4,
            patch_size=4,
            audio_sample_count=16,
            backend=backend,
        )
        if device_type == "cuda":
            streams.Stream.assert_called_once_with(
                device=torch.device("cuda"), priority=expected_priority
            )
        else:
            streams.Stream.assert_called_once_with(device=torch.device("cpu"))
