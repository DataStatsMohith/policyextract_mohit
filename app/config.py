"""Settings read from environment variables, with defaults.

The limit defaults are the free-tier figures this project works to. Change them
with environment variables, for example GEMINI_FLASH_RPD=50.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

USAGE_FILE = Path(__file__).resolve().parent.parent / "data" / "usage.json"

# tier -> (default model, requests per minute, tokens per minute, requests per day)
GEMINI_DEFAULTS = {
    "LITE": ("gemini-3.5-flash-lite", 15, 250_000, 500),
    "FLASH": ("gemini-3.8-flash", 5, 250_000, 20),
}


@dataclass(frozen=True)
class ModelLimits:
    rpm: int
    tpm: int
    rpd: int


@dataclass(frozen=True)
class GeminiSettings:
    lite_model: str
    flash_model: str
    limits: dict[str, ModelLimits]  # by model name
    thinking_level: str | None  # None leaves the model's own default
    usage_file: Path = USAGE_FILE


def _positive_int(env: Mapping, name: str, default: int) -> int:
    text = (env.get(name) or "").strip()
    if not text:
        return default
    if not text.isdigit() or int(text) < 1:
        raise ValueError(f"{name} must be a whole number above zero")
    return int(text)


def gemini_settings(env: Mapping) -> GeminiSettings:
    models, limits = {}, {}
    for tier, (default_model, rpm, tpm, rpd) in GEMINI_DEFAULTS.items():
        model = (env.get(f"GEMINI_MODEL_{tier}") or "").strip() or default_model
        models[tier] = model
        limits[model] = ModelLimits(
            rpm=_positive_int(env, f"GEMINI_{tier}_RPM", rpm),
            tpm=_positive_int(env, f"GEMINI_{tier}_TPM", tpm),
            rpd=_positive_int(env, f"GEMINI_{tier}_RPD", rpd),
        )
    return GeminiSettings(
        lite_model=models["LITE"],
        flash_model=models["FLASH"],
        limits=limits,
        thinking_level=(env.get("GEMINI_THINKING_LEVEL") or "").strip().lower() or None,
    )
