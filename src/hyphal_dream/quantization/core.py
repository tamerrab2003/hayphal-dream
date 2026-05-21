"""
Quantization utilities: torchao + bitsandbytes support (2026).
"""
import torch
import torch.nn as nn
from typing import Optional, Dict, Any


class QuantizationConfig:
    """Configuration for model quantization."""

    def __init__(self, method: str = "int8", backend: str = "torchao"):
        self.method = method  # "int8", "int4", "fp8", "bnb_4bit"
        self.backend = backend  # "torchao", "bitsandbytes"

    def apply(self, model: nn.Module) -> nn.Module:
        """Apply quantization to model."""
        if self.backend == "torchao":
            return self._apply_torchao(model)
        elif self.backend == "bitsandbytes":
            return self._apply_bnb(model)
        else:
            raise ValueError(f"Unknown backend: {self.backend}")

    def _apply_torchao(self, model: nn.Module) -> nn.Module:
        try:
            from torchao.quantization import quantize_, int8_weight_only, int4_weight_only

            if self.method == "int8":
                quantize_(model, int8_weight_only())
            elif self.method == "int4":
                quantize_(model, int4_weight_only())
            else:
                raise ValueError(f"torchao method: {self.method}")

            print(f"[OK] Applied torchao {self.method} quantization")
            return model
        except ImportError:
            print("[WARN] torchao not available")
            return model

    def _apply_bnb(self, model: nn.Module) -> nn.Module:
        """Apply bitsandbytes quantization (HunyuanVideo 2026 pattern)."""
        try:
            from diffusers.quantizers import PipelineQuantizationConfig

            config = PipelineQuantizationConfig(
                quant_backend="bitsandbytes_4bit",
                quant_kwargs={
                    "load_in_4bit": True,
                    "bnb_4bit_quant_type": "nf4",
                    "bnb_4bit_compute_dtype": torch.bfloat16,
                },
                components_to_quantize="transformer",
            )

            # This is applied at pipeline loading time, not post-hoc
            print("[OK] bitsandbytes 4-bit config prepared (apply at pipeline load)")
            return model
        except ImportError:
            print("[WARN] bitsandbytes not available")
            return model


def get_quantization_config(method: str) -> Dict[str, Any]:
    """Get quantization config for diffusers pipeline loading."""
    configs = {
        "int8_torchao": {
            "torch_dtype": torch.bfloat16,
            "quantization_config": None,  # Applied post-load
        },
        "int4_bnb": {
            "torch_dtype": torch.bfloat16,
            "quantization_config": {
                "quant_backend": "bitsandbytes_4bit",
                "quant_kwargs": {
                    "load_in_4bit": True,
                    "bnb_4bit_quant_type": "nf4",
                    "bnb_4bit_compute_dtype": torch.bfloat16,
                },
                "components_to_quantize": "transformer",
            },
        },
        "fp8": {
            "torch_dtype": torch.float8_e4m3fn,
        },
    }
    return configs.get(method, {})
