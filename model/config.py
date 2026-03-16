# Adapted from the UltraVox repository (MIT License)
# Original source: https://github.com/fixie-ai/ultravox/model/config.py
# Modifications: added hybrid loss between cross-entropy and KL divergence

import dataclasses
from enum import Enum
from typing import Any, Dict, List, Optional

import transformers
from transformers import PretrainedConfig


@dataclasses.dataclass
class LoraConfigSimplified:
    """
    Low Rank Approximation (LoRA) configuration.

    Used for language and audio models separately.
    """

    # The rank of the approximation
    r: int = 0
    lora_alpha: float = 8
    # Dropout applied on the LoRA branch (adapter input). Defaults to 0.0 for
    # backward compatibility when the field is absent in older configs.
    lora_dropout: float = 0.0
    target_modules: Optional[List[str]] = dataclasses.field(
        default_factory=lambda: ["k_proj", "q_proj", "linear_k", "linear_q"]
    )
    # A list of module names regex patterns to unfreeze. Only used if r == 0.
    unfreeze_layers: Optional[List[str]] = None


class LossMaskType(str, Enum):
    """Type of loss mask to use."""

    LAST_ASSISTANT = "last_assistant"
    """This applies the loss mask up until the last assistant token"""
    ALL = "all"  # This does not work with KL loss
    """No loss mask, all inputs are used for loss"""
    AFTER_AUDIO = "after_audio"
    """Applies the loss mask up until the audio token"""


class LossFunction(str, Enum):
    CrossEntropy = "ce"
    KL_Divergence = "kl"
    HybridCrossEntropyKL = "ce_kl"


@dataclasses.dataclass
class LossConfig:
    loss_function: LossFunction = LossFunction.CrossEntropy
    kl_temperature: float = 2.0
    # Number of tokens to ignore from the beginning of the sequence. Only used in LSM
    initial_tokens_to_ignore: int = 0
    # Weight for the EOT token KL loss
    eot_loss_weight: float = 1.0
    combo_ce_weight: float = 0.8

    @property
    def requires_alt_fields(self):
        return self.loss_function in (
            LossFunction.KL_Divergence,
            LossFunction.HybridCrossEntropyKL,
        )


class ModelConfig(PretrainedConfig):
    r"""
    This is the configuration class to store the configuration of a [`ContextAdapterSpeechLlmModel`]. It is used to instantiate an
    ContextAdapterSpeechLlm model according to the specified arguments, defining the model architecture.

    Configuration objects inherit from [`PretrainedConfig`] and can be used to control the model outputs. Read the
    documentation from [`PretrainedConfig`] for more information.

    Args:
        audio_config (`WhisperConfig`,  *optional*):
            Custom audio config or dict
        text_config (`Union[AutoConfig, dict]`, *optional*):
            The config object of the text backbone. Can be any of `LlamaConfig` or `MistralConfig`.
        ignore_index (`int`, *optional*, defaults to -100):
            The ignore index for the loss function.
        audio_token_index (`int`, *optional*, defaults to 32000):
            The audio token index to encode the audio prompt.
        stack_factor (`int`, *optional*, defaults to 8):
            Audio downsampling factor for the multimodal projector.
        norm_init (`float`, *optional*, defaults to 0.4):
            The initialization value for the layer normalization.
        projector_act (`str`, *optional*, defaults to `"swiglu"`):
            The activation function used by the multimodal projector.
        text_model_lora_config (`LoraConfigSimplified`, *optional*):
            The LoRA configuration for finetuning the text model.
        audio_model_lora_config (`LoraConfigSimplified`, *optional*):
            The LoRA configuration for finetuning the audio model.
    """

    model_type = "ultracontext"
    is_composition = False

    def __init__(
        self,
        audio_config: dict[str, Any] | transformers.PretrainedConfig | None = None,
        text_config: dict[str, Any] | transformers.PretrainedConfig | None = None,
        audio_model_id: str | None = None,
        text_model_id: str | None = None,
        llm_only_training: bool = False,
        # Context adapter toggle and basic knobs
        use_context_adapter: bool = False,
        context_adapter_num_heads: int = 4,
        context_adapter_num_slots: int = 8,
        context_adapter_conv_kernel: int = 3,
        context_adapter_conv_dropout: float = 0.1,
        context_adapter_attn_dropout: float = 0.2,
        ignore_index: int = -100,
        audio_token_index: int | None = None,
        hidden_size: int = 4096,
        stack_factor: int = 8,
        norm_init: float = 0.4,
        projector_act: str = "swiglu",
        projector_ln_mid: bool = False,
        text_model_lora_config: LoraConfigSimplified | None = None,
        audio_model_lora_config: LoraConfigSimplified | None = None,
        **kwargs,
    ):
        self.ignore_index = ignore_index

        self.audio_model_id = audio_model_id
        self.text_model_id = text_model_id

        self.audio_token_index = audio_token_index

        # Expose context adapter config (soft; model reads via getattr)
        self.use_context_adapter = use_context_adapter
        self.context_adapter_num_heads = context_adapter_num_heads
        self.context_adapter_num_slots = context_adapter_num_slots
        self.context_adapter_conv_kernel = context_adapter_conv_kernel
        self.context_adapter_conv_dropout = context_adapter_conv_dropout
        self.context_adapter_attn_dropout = context_adapter_attn_dropout

        self.hidden_size = hidden_size
        self.stack_factor = stack_factor
        self.norm_init = norm_init
        self.projector_act = projector_act
        self.projector_ln_mid = projector_ln_mid
        if text_model_id is not None:
            text_config = transformers.AutoConfig.from_pretrained(text_model_id)
        else:
            text_config = text_config or {}
            if isinstance(text_config, dict):
                text_config = transformers.CONFIG_MAPPING[
                    text_config.get("model_type", "llama")
                ](**text_config)

        if audio_model_id is not None:
            audio_config = transformers.AutoConfig.from_pretrained(audio_model_id)
        else:
            audio_config = audio_config or {}
            if isinstance(audio_config, dict):
                audio_config = transformers.CONFIG_MAPPING[
                    audio_config.get("model_type", "whisper")
                ](**audio_config)

        self.text_config = text_config
        self.audio_config = audio_config

        self.llm_only_training = llm_only_training
        self.text_model_lora_config = (
            text_model_lora_config
            if isinstance(text_model_lora_config, dict)
            else dataclasses.asdict(text_model_lora_config or LoraConfigSimplified())
        )
        self.audio_model_lora_config = (
            audio_model_lora_config
            if isinstance(audio_model_lora_config, dict)
            else dataclasses.asdict(audio_model_lora_config or LoraConfigSimplified())
        )

        if hasattr(text_config, "text_config"):
            text_config.vocab_size = text_config.text_config.vocab_size
            text_config.hidden_size = text_config.text_config.hidden_size

        self.vocab_size = text_config.vocab_size

        self.initializer_range = text_config.initializer_range

        super().__init__(**kwargs)

    def to_diff_dict(self) -> Dict[str, Any]:
        diff_dict = super().to_diff_dict()

        # remove text_config and audio_config if text_model_id and audio_model_id are present
        if self.text_model_id is not None:
            diff_dict.pop("text_config", None)
        elif "text_config" in diff_dict:
            diff_dict["text_config"].pop("_attn_implementation_autoset", None)

        if self.audio_model_id is not None:
            diff_dict.pop("audio_config", None)
        elif "audio_config" in diff_dict:
            diff_dict["audio_config"].pop("_attn_implementation_autoset", None)

        return diff_dict
