import logging
from typing import Optional, List, Union, Tuple
import torch
import data as datasets

import transformers

from inference import infer
from model import config as speech_llm_config
from model import model as speech_llm_model
from utils import processing as processing_module
from utils import device_helpers


class ModelInference(infer.LocalInference):
    def __init__(
        self,
        model_path: str,
        audio_processor_id: Optional[str] = None,
        tokenizer_id: Optional[str] = None,
        device: Optional[str] = None,
        data_type: Optional[str] = None,
        conversation_mode: bool = False,
        use_context_adapter: Optional[bool] = None,
        chat_template: Optional[str] = None,
        enable_thinking: bool = False,
        thinking_regex: Optional[str] = None,
    ):
        """
        Args:
            model_path: can refer to a HF hub model_id, a local path, or a W&B artifact
            audio_processor_id: model_id for the audio processor to use. If not provided, it will be inferred
            tokenizer_id: model_id for the tokenizer to use. If not provided, it will be inferred
            device: where to put the model and data
            data_type: data type to use for the model
            conversation_mode: if true, keep track of past messages in a conversation
            chat_template: template for formatting chat messages
            enable_thinking: if true, enable thinking tokens
            thinking_regex: regex pattern for extracting thinking content from responses
            use_context_adapter: optionally override context adapter toggle; otherwise use the checkpoint setting
        """

        device = device or device_helpers.default_device()
        dtype = device_helpers.get_dtype(data_type)

        # Removed DDP/prefetch logic as per plan
        # Removed file_utils.download_dir_if_needed logic - assuming path is handled by transformers or is local.

        tp_plan = None
        config = None
        if use_context_adapter is not None:
            config = speech_llm_config.ModelConfig.from_pretrained(
                model_path, use_context_adapter=use_context_adapter
            )

        logging.info(
            f"Loading model from {model_path} with dtype {dtype} on {device}"
        )
        model = speech_llm_model.Model.from_pretrained(
            model_path, dtype=dtype, config=config
        )
        model.merge_and_unload()

        # Removed ddp_utils.model_to_device logic - basic to() call
        model.to(device=device, dtype=dtype)

        tokenizer_id = tokenizer_id or model_path
        tokenizer = transformers.AutoTokenizer.from_pretrained(tokenizer_id)

        tokenizer.padding_side = "left"
        tokenizer.pad_token = tokenizer.eos_token

        # tincans-ai models don't set audio_model_id, instead audio_config._name_or_path has the
        # model name. A default value is added just as a precaution, but it shouldn't be needed.
        audio_processor = transformers.AutoProcessor.from_pretrained(
            audio_processor_id
            or model.config.audio_model_id
            or model.config.audio_config._name_or_path
            or "openai/whisper-tiny",
        )

        processor = processing_module.Processor(
            audio_processor,
            tokenizer=tokenizer,
            stack_factor=model.config.stack_factor,
            audio_context_size=model.audio_tower_context_length,
        )

        super().__init__(
            model=model,
            processor=processor,
            tokenizer=tokenizer,
            dtype=dtype,
            conversation_mode=conversation_mode,
            chat_template=chat_template,
            enable_thinking=enable_thinking,
            thinking_regex=thinking_regex,
        )

    @torch.inference_mode()
    def _generate(
        self,
        inputs: torch.Tensor,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        streamer: Optional[transformers.TextStreamer] = None,
        past_key_values: Optional[Union[tuple, transformers.cache_utils.Cache]] = None,
        return_dict_in_generate: Optional[bool] = True,
    ):
        sampling_args = {
            "temperature": temperature,
            "max_new_tokens": max_new_tokens or infer.MAX_NEW_TOKENS,
        }
        if temperature is not None and temperature > 0:
            sampling_args["do_sample"] = True
        else:
            sampling_args["do_sample"] = False
            sampling_args["top_p"] = None
            sampling_args["top_k"] = None

        terminators = [self.tokenizer.eos_token_id]
        if "<|eot_id|>" in self.tokenizer.added_tokens_encoder:
            terminators.append(self.tokenizer.convert_tokens_to_ids("<|eot_id|>"))

        return self.model.generate(
            **inputs,
            **sampling_args,
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=terminators,
            streamer=streamer,
            past_key_values=past_key_values,
            return_dict_in_generate=return_dict_in_generate,
            output_scores=True,
        )

    def infer_batch(
        self,
        samples: List[datasets.VoiceSample],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> List[infer.base.VoiceOutput]:
        assert not self.conversation_mode
        inputs = [self._dataproc(s) for s in samples]
        for input in inputs:
            for key, val in input.items():
                if not key.startswith("audio"):
                    input[key] = val.squeeze(0)

        tensors = self.data_collator(inputs)
        # Move non-None tensors to the same device as the model
        tensors = {
            k: v.to(self.model.device) if v is not None else v
            for k, v in tensors.items()
        }
        input_len = tensors["input_ids"].shape[1]
        
        # Use return_dict_in_generate=True to easily access scores
        output_batch = self._generate(
            tensors, max_tokens, temperature, return_dict_in_generate=True
        )
        
        output_texts = []
        # output_batch.sequences is the tensor of token ids
        sequences = output_batch.sequences
        
        for i, sequence in enumerate(sequences):
            output_tokens = sequence[input_len:]
            output_text = self.tokenizer.decode(output_tokens, skip_special_tokens=True)

            response_text, thinking_content = self._postprocess_response(output_text)
            output_len = len(output_tokens)
            
            metrics = {}
            # Compute logprob and entropy
            if hasattr(output_batch, "scores"):
                # output_batch.scores is a tuple of tensors (one per step), each tensor is (batch_size, vocab_size)
                # Stack to get (steps, batch_size, vocab_size) -> (batch_size, steps, vocab_size)
                # Note: scores contains raw logits
                scores = torch.stack(output_batch.scores, dim=1)
                
                # Check bounds - generated length might strictly match scores length
                
                # Slice scores to this sample index
                sample_logits = scores[i] # (steps, vocab_size)
                
                # Truncate if necessary (rare, but good for safety)
                valid_len = min(output_len, sample_logits.size(0))
                if valid_len > 0:
                    sample_logits = sample_logits[:valid_len]
                    sample_tokens = output_tokens[:valid_len]
                    
                    # Convert logits to logprobs
                    logprobs = torch.log_softmax(sample_logits, dim=-1)
                    probs = torch.exp(logprobs)
                    
                    # Entropy: -sum(p * log(p))
                    entropy = -(probs * logprobs).sum(dim=-1)
                    metrics["answer_entropy"] = entropy.mean().item()
                    
                    # Avg Logprob of selected tokens
                    selected_logprobs = logprobs[torch.arange(valid_len), sample_tokens]
                    metrics["avg_logprob"] = selected_logprobs.mean().item()

            gate_stats = None
            if hasattr(self.model, "gated_fusion") and self.model.gated_fusion:
                 gate_stats = self.model.gated_fusion.get_gate_stats()

            output_texts.append(
                infer.base.VoiceOutput(
                    response_text,
                    input_len,
                    output_len,
                    thinking_content=thinking_content,
                    metrics=metrics,
                    gate_stats=gate_stats,
                )
            )

        return output_texts
