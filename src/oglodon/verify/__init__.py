"""Model-agnostic behavioural verification of causal language models (Oglodon, Hugging Face, custom PyTorch)."""

from .adapter import CausalLMAdapter, adapt, extract_logits
from .checks import CATEGORIES, VREGISTRY
from .equivalence import verify_conversion
from .explain import Diagnosis, diagnose, format_diagnoses
from .runner import assert_causal_lm_ok, verify_causal_lm

__all__ = [
    "CATEGORIES",
    "VREGISTRY",
    "CausalLMAdapter",
    "Diagnosis",
    "assert_causal_lm_ok",
    "adapt",
    "diagnose",
    "extract_logits",
    "format_diagnoses",
    "verify_causal_lm",
    "verify_conversion",
]
