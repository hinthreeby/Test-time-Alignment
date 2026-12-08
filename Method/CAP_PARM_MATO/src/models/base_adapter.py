import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from typing import Optional, Tuple, Any
from dataclasses import dataclass

@dataclass
class ModelOutputState:
    next_scores: torch.Tensor
    hidden: Optional[torch.Tensor]
    cache: Any

class BaseModelAdapter:
    def __init__(self, model_name_or_path: str,
                 device: str = "cuda" if torch.cuda.is_available() else "cpu",
                 load_in_4bit: bool = False):
        self.device = device
        self.load_in_4bit = bool(load_in_4bit)
        if self.load_in_4bit and not str(device).startswith("cuda"):
            raise RuntimeError("4-bit loading requires CUDA")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, local_files_only=True)
        dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
        quantization_config = None
        device_map = self.device
        if self.load_in_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            device_map = {"": 0}
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            device_map=device_map,
            torch_dtype=dtype,
            quantization_config=quantization_config,
            local_files_only=True
        )
        self.model.eval()

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> ModelOutputState:
        """Return next-token logits, hidden features, and KV cache."""
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
            output_hidden_states=True
        )
        next_scores = outputs.logits[:, -1, :]
        hidden = outputs.hidden_states[-1][:, -1, :] if outputs.hidden_states else None
        return ModelOutputState(
            next_scores=next_scores,
            hidden=hidden,
            cache=outputs.past_key_values
        )

    @torch.no_grad()
    def step(self, token_id: torch.Tensor, past_key_values: Any) -> ModelOutputState:
        """Advance one token and return logits/features/new cache."""
        # token_id shape should be (batch_size, 1)
        if token_id.dim() == 1:
            token_id = token_id.unsqueeze(-1)
            
        outputs = self.model(
            input_ids=token_id,
            past_key_values=past_key_values,
            use_cache=True,
            output_hidden_states=True
        )
        next_scores = outputs.logits[:, -1, :]
        hidden = outputs.hidden_states[-1][:, -1, :] if outputs.hidden_states else None
        return ModelOutputState(
            next_scores=next_scores,
            hidden=hidden,
            cache=outputs.past_key_values
        )
