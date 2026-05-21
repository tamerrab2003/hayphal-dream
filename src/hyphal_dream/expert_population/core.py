"""
Expert Population: Dynamic specialist model loading and attention routing.
"""
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Any
from pathlib import Path


class ExpertModel:
    """A specialist model (e.g., face expert, landscape expert)."""

    def __init__(self, name: str, model_path: str, trigger_keywords: List[str],
                 base_model: Any, lora_scale: float = 1.0):
        self.name = name
        self.model_path = model_path
        self.trigger_keywords = [k.lower() for k in trigger_keywords]
        self.lora_scale = lora_scale
        self.loaded = False
        self.base_model = base_model
        self.adapter = None

    def load(self, device: str = "cuda"):
        """Load LoRA adapter weights."""
        if self.loaded:
            return

        try:
            from peft import PeftModel
            self.adapter = PeftModel.from_pretrained(
                self.base_model, self.model_path
            )
            self.adapter.to(device)
            self.loaded = True
            print(f"[OK] Loaded expert: {self.name}")
        except Exception as e:
            print(f"[WARN] Could not load expert {self.name}: {e}")

    def unload(self):
        """Unload to free VRAM."""
        if self.adapter is not None:
            del self.adapter
            self.adapter = None
            torch.cuda.empty_cache()
            self.loaded = False

    def matches(self, prompt: str) -> float:
        """Score how well this expert matches the prompt."""
        prompt_lower = prompt.lower()
        scores = []
        for keyword in self.trigger_keywords:
            if keyword in prompt_lower:
                scores.append(1.0)
            else:
                # Check word similarity
                scores.append(0.0)
        return max(scores) if scores else 0.0


class ExpertPopulation:
    """
    Population of specialist models with dynamic loading.

    Strategy:
    1. Parse prompt for domain keywords
    2. Load matching experts (up to VRAM budget)
    3. Route attention to appropriate experts
    4. Unload experts when no longer needed
    """

    def __init__(self, base_model: Any, max_experts_loaded: int = 2,
                 vram_budget_gb: float = 12.0):
        self.base_model = base_model
        self.max_experts_loaded = max_experts_loaded
        self.vram_budget_gb = vram_budget_gb
        self.experts: Dict[str, ExpertModel] = {}
        self.loaded_experts: List[str] = []

    def register_expert(self, name: str, model_path: str,
                        trigger_keywords: List[str], lora_scale: float = 1.0):
        """Register a new expert."""
        expert = ExpertModel(
            name=name,
            model_path=model_path,
            trigger_keywords=trigger_keywords,
            base_model=self.base_model,
            lora_scale=lora_scale,
        )
        self.experts[name] = expert
        print(f"[OK] Registered expert: {name} (triggers: {trigger_keywords})")

    def select_experts(self, prompt: str, top_k: int = 2) -> List[ExpertModel]:
        """
        Select top-k experts matching the prompt.

        Args:
            prompt: Generation prompt
            top_k: Maximum experts to load

        Returns:
            List of selected ExpertModel instances
        """
        scores = []
        for name, expert in self.experts.items():
            score = expert.matches(prompt)
            if score > 0:
                scores.append((name, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        selected = []

        for name, score in scores[:top_k]:
            expert = self.experts[name]
            if not expert.loaded:
                # Check VRAM budget
                if len(self.loaded_experts) >= self.max_experts_loaded:
                    # Unload least recently used
                    self._unload_lru()
                expert.load()
                self.loaded_experts.append(name)
            selected.append(expert)

        return selected

    def route_attention(self, hidden_states: torch.Tensor,
                        prompt: str) -> torch.Tensor:
        """
        Route hidden states through selected experts.

        Args:
            hidden_states: Transformer hidden states
            prompt: Current prompt

        Returns:
            Modified hidden states
        """
        experts = self.select_experts(prompt)

        if not experts:
            return hidden_states

        # Blend outputs from all loaded experts
        # In practice, this would be more sophisticated (e.g., MoE routing)
        output = hidden_states
        weights = []

        for expert in experts:
            if expert.adapter is not None:
                # Apply expert transformation
                expert_out = expert.adapter(hidden_states)
                weight = expert.matches(prompt)
                weights.append(weight)
                output = output + expert.lora_scale * weight * (expert_out - hidden_states)

        # Normalize if multiple experts
        if len(weights) > 1 and sum(weights) > 0:
            output = output / sum(weights)

        return output

    def _unload_lru(self):
        """Unload least recently used expert."""
        if self.loaded_experts:
            to_unload = self.loaded_experts.pop(0)
            if to_unload in self.experts:
                self.experts[to_unload].unload()
                print(f"[INFO] Unloaded expert: {to_unload}")

    def unload_all(self):
        """Unload all experts."""
        for name in list(self.loaded_experts):
            if name in self.experts:
                self.experts[name].unload()
        self.loaded_experts.clear()
