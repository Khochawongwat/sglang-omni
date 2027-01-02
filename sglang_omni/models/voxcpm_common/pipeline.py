# SPDX-License-Identifier: Apache-2.0
"""Stage layout and serving capabilities shared by VoxCPM 1.x and 2."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar, Literal, Protocol

from sglang_omni.config.schema import (
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    StageConfig,
    stage_process_name,
)
from sglang_omni.proto.request import StagePayload

MODEL_PACKAGE = "sglang_omni.models.voxcpm_common"
DEFAULT_PREPROCESSING_CONCURRENCY = 8
VOXCPM2_PREPROCESSING_CONCURRENCY = 32


def default_stages(variant: Literal["voxcpm", "voxcpm2"]) -> list[StageConfig]:
    preprocessing_concurrency = (
        VOXCPM2_PREPROCESSING_CONCURRENCY
        if variant == "voxcpm2"
        else DEFAULT_PREPROCESSING_CONCURRENCY
    )
    return [
        StageConfig(
            name="preprocessing",
            process="pipeline",
            factory_path=f"{MODEL_PACKAGE}.stages.create_voxcpm_preprocessing_executor",
            factory=FactoryArgs(
                variant=variant, max_concurrency=preprocessing_concurrency
            ),
            next="tts_engine",
        ),
        EngineStageConfig(
            name="tts_engine",
            process="pipeline",
            factory_path=f"{MODEL_PACKAGE}.stages.create_voxcpm_tts_engine_executor",
            factory=FactoryArgs(variant=variant),
            gpu=0,
            terminal=True,
        ),
    ]


class ReferencePayloadPreparer(Protocol):
    def __call__(self, payload: StagePayload) -> StagePayload: ...


@dataclass(kw_only=True)
class VoxCPMReferenceContext:
    """Shared by the two stage factories in one worker process."""

    prepare_payload: ReferencePayloadPreparer | None = None


class VoxCPMPipelineBase(PipelineConfig):
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "tts_engine": EngineStageConfig
    }
    requires_model_capabilities: ClassVar[bool] = True

    @classmethod
    def mem_fraction_role_to_stage(cls) -> dict[str, str]:
        return {"talker": "tts_engine"}

    @classmethod
    def talker_sglang_role_to_stage(cls) -> dict[str, str]:
        return {"talker": "tts_engine"}

    @classmethod
    def generation_sglang_role_to_stage(cls) -> dict[str, str]:
        return {"generation": "tts_engine"}

    model_path: str

    @cached_property
    def reference_context(self) -> VoxCPMReferenceContext:
        return VoxCPMReferenceContext()

    def stage_factory_kwargs(
        self, stage_name: str
    ) -> dict[str, VoxCPMReferenceContext]:
        if (
            self.architecture == "voxcpm2"
            and stage_name in ("preprocessing", "tts_engine")
            and stage_process_name(self.stage_named("preprocessing"))
            == stage_process_name(self.stage_named("tts_engine"))
        ):
            return {"reference_context": self.reference_context}
        else:
            return {}

    def supports_uploaded_voice_references(self) -> bool:
        return True
