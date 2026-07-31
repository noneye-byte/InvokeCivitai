"""Translate InvokeAI generation metadata into the A1111 ``parameters`` string
that Civitai's uploader parses.

The target format is::

    <positive prompt>
    Negative prompt: <negative prompt>
    Steps: 30, Sampler: Euler a, Schedule type: Karras, CFG scale: 7.0, Seed: 1,
    Size: 512x768, Model hash: abc1234567, Model: myModel, Lora hashes: "a: 1234567890",
    Hashes: {"model": "abc1234567", "lora:a": "1234567890"}

Civitai keys off the hash fields to link an image to the resources used, so the
priority here is emitting correct AutoV2 hashes -- everything else is cosmetic.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Optional

# InvokeAI scheduler id -> (A1111 sampler name, uses karras sigma schedule)
SCHEDULER_MAP: dict[str, tuple[str, bool]] = {
    "ddim": ("DDIM", False),
    "ddpm": ("DDPM", False),
    "deis": ("DEIS", False),
    "deis_k": ("DEIS", True),
    "lms": ("LMS", False),
    "lms_k": ("LMS", True),
    "pndm": ("PLMS", False),
    "heun": ("Heun", False),
    "heun_k": ("Heun", True),
    "euler": ("Euler", False),
    "euler_k": ("Euler", True),
    "euler_a": ("Euler a", False),
    "euler_a_k": ("Euler a", True),
    "kdpm_2": ("DPM2", False),
    "kdpm_2_k": ("DPM2", True),
    "kdpm_2_a": ("DPM2 a", False),
    "kdpm_2_a_k": ("DPM2 a", True),
    "dpmpp_2s": ("DPM++ 2S a", False),
    "dpmpp_2s_k": ("DPM++ 2S a", True),
    "dpmpp_2m": ("DPM++ 2M", False),
    "dpmpp_2m_k": ("DPM++ 2M", True),
    "dpmpp_2m_sde": ("DPM++ 2M SDE", False),
    "dpmpp_2m_sde_k": ("DPM++ 2M SDE", True),
    "dpmpp_3m": ("DPM++ 3M SDE", False),
    "dpmpp_3m_k": ("DPM++ 3M SDE", True),
    "dpmpp_sde": ("DPM++ SDE", False),
    "dpmpp_sde_k": ("DPM++ SDE", True),
    "unipc": ("UniPC", False),
    "unipc_k": ("UniPC", True),
    "lcm": ("LCM", False),
    "tcd": ("TCD", False),
}

# HashResolver: given an InvokeAI model-identifier dict, return an AutoV2 hash
# (10 hex chars) or None. Injected so this module stays free of InvokeAI imports
# and remains unit-testable / usable from the standalone retag tool.
HashResolver = Callable[[dict[str, Any]], Optional[str]]


def _no_hashes(_: dict[str, Any]) -> Optional[str]:
    return None


def _quote(value: str) -> str:
    """Quote a value that may contain commas, so the A1111 parser keeps it whole."""
    return json.dumps(value, ensure_ascii=False)


def _fmt_number(value: Any) -> str:
    if isinstance(value, float):
        # 7.0 -> "7", 7.5 -> "7.5"
        return f"{value:g}"
    return str(value)


def _as_dict(value: Any) -> Optional[dict[str, Any]]:
    return value if isinstance(value, dict) else None


def _model_display_name(model: dict[str, Any]) -> str:
    name = model.get("name") or model.get("model_name") or model.get("key") or "unknown"
    return str(name)


def _iter_loras(metadata: dict[str, Any]):
    """Yield (name, weight, identifier_dict) for each LoRA in the metadata.

    InvokeAI has used a couple of shapes over time:
      loras: [{"lora": {...identifier...}, "weight": 0.75}]
      loras: [{"model": {...identifier...}, "weight": 0.75}]
    """
    loras = metadata.get("loras")
    if not isinstance(loras, list):
        return
    for entry in loras:
        if not isinstance(entry, dict):
            continue
        ident = _as_dict(entry.get("lora")) or _as_dict(entry.get("model")) or entry
        weight = entry.get("weight", 1.0)
        try:
            weight = float(weight)
        except (TypeError, ValueError):
            weight = 1.0
        yield _model_display_name(ident), weight, ident


def build_prompt_with_lora_tags(metadata: dict[str, Any]) -> str:
    """Positive prompt with ``<lora:name:weight>`` tags appended.

    Civitai also detects resources from these inline tags, which helps when a
    LoRA's file hash is unavailable (e.g. a diffusers-format LoRA).
    """
    prompt = str(metadata.get("positive_prompt") or "")
    tags = [f"<lora:{name}:{weight:g}>" for name, weight, _ in _iter_loras(metadata)]
    if not tags:
        return prompt
    joined = " ".join(tags)
    return f"{prompt} {joined}".strip()


def build_parameters(
    metadata: dict[str, Any],
    *,
    hash_resolver: HashResolver = _no_hashes,
    width: Optional[int] = None,
    height: Optional[int] = None,
    include_lora_tags: bool = True,
    extra_version: Optional[str] = None,
) -> str:
    """Render InvokeAI ``metadata`` as an A1111 ``parameters`` string.

    ``width``/``height`` override the metadata values -- pass the real pixel
    dimensions of the image being saved, since post-processing (upscale, crop)
    makes the metadata's size stale.
    """
    metadata = metadata or {}

    positive = (
        build_prompt_with_lora_tags(metadata)
        if include_lora_tags
        else str(metadata.get("positive_prompt") or "")
    )
    negative = str(metadata.get("negative_prompt") or "")

    parts: list[str] = []

    def add(key: str, value: Any) -> None:
        if value is None or value == "":
            return
        parts.append(f"{key}: {value}")

    add("Steps", metadata.get("steps"))

    scheduler = str(metadata.get("scheduler") or "").lower()
    sampler, karras = SCHEDULER_MAP.get(scheduler, (metadata.get("scheduler"), False))
    add("Sampler", sampler)
    if karras:
        add("Schedule type", "Karras")

    cfg = metadata.get("cfg_scale")
    if cfg is not None:
        add("CFG scale", _fmt_number(cfg))

    rescale = metadata.get("cfg_rescale_multiplier")
    if rescale:
        add("CFG rescale", _fmt_number(rescale))

    add("Seed", metadata.get("seed"))

    w = width if width is not None else metadata.get("width")
    h = height if height is not None else metadata.get("height")
    if w and h:
        add("Size", f"{int(w)}x{int(h)}")

    # ---- Resource hashes (the fields Civitai actually matches on) ----
    hashes: dict[str, str] = {}

    model = _as_dict(metadata.get("model"))
    if model:
        model_hash = hash_resolver(model)
        if model_hash:
            add("Model hash", model_hash)
            hashes["model"] = model_hash
        add("Model", _model_display_name(model))

    vae = _as_dict(metadata.get("vae"))
    if vae:
        vae_hash = hash_resolver(vae)
        if vae_hash:
            add("VAE hash", vae_hash)
            hashes["vae"] = vae_hash
        add("VAE", _model_display_name(vae))

    lora_hashes: list[str] = []
    for name, _weight, ident in _iter_loras(metadata):
        lora_hash = hash_resolver(ident)
        if lora_hash:
            lora_hashes.append(f"{name}: {lora_hash}")
            hashes[f"lora:{name}"] = lora_hash
    if lora_hashes:
        add("Lora hashes", _quote(", ".join(lora_hashes)))

    # ---- Optional / mode-specific fields ----
    clip_skip = metadata.get("clip_skip")
    if isinstance(clip_skip, (int, float)) and clip_skip > 0:
        # InvokeAI counts skipped layers; A1111 counts the layer used (off by one).
        add("Clip skip", int(clip_skip) + 1)

    denoising_start = metadata.get("denoising_start")
    if isinstance(denoising_start, (int, float)) and denoising_start > 0:
        add("Denoising strength", _fmt_number(round(1.0 - float(denoising_start), 4)))

    refiner = _as_dict(metadata.get("refiner_model"))
    if refiner:
        refiner_hash = hash_resolver(refiner)
        if refiner_hash:
            hashes["refiner"] = refiner_hash
        add("Refiner", _model_display_name(refiner))
        add("Refiner switch at", metadata.get("refiner_denoising_start"))

    for key, label in (
        ("positive_style_prompt", "SDXL style prompt"),
        ("negative_style_prompt", "SDXL negative style prompt"),
    ):
        value = metadata.get(key)
        if value and value != metadata.get(key.replace("_style", "")):
            add(label, _quote(str(value)))

    if hashes:
        add("Hashes", json.dumps(hashes, ensure_ascii=False, separators=(", ", ": ")))

    version = extra_version or metadata.get("app_version")
    if version:
        add("Version", f"InvokeAI {version}")

    lines = [positive]
    if negative:
        lines.append(f"Negative prompt: {negative}")
    lines.append(", ".join(parts))

    return "\n".join(line for line in lines if line).strip()
