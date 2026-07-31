"""Tests for the metadata translation and PNG round-trip.

Run with: python -m pytest tests/   (or: python tests/test_a1111.py)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image

from civitai_metadata.a1111 import build_parameters, build_prompt_with_lora_tags
from civitai_metadata.hashing import autov2, sha256_file
from civitai_metadata.png_text import inject_parameters, read_parameters, save_with_parameters

# A representative payload from InvokeAI's default SDXL text-to-image graph.
SAMPLE = {
    "app_version": "5.4.2",
    "generation_mode": "sdxl_txt2img",
    "positive_prompt": "a cinematic photo of a fox, golden hour",
    "negative_prompt": "blurry, watermark",
    "positive_style_prompt": "cinematic, film grain",
    "width": 1024,
    "height": 1024,
    "seed": 2147483647,
    "steps": 30,
    "cfg_scale": 7.5,
    "cfg_rescale_multiplier": 0,
    "scheduler": "dpmpp_2m_sde_k",
    "clip_skip": 1,
    "model": {
        "key": "aaaa-model",
        "hash": "blake3:deadbeef",
        "name": "MyCheckpointXL",
        "base": "sdxl",
        "type": "main",
    },
    "vae": {"key": "vvvv-vae", "name": "sdxl-vae-fp16-fix", "base": "sdxl", "type": "vae"},
    "loras": [
        {"lora": {"key": "l1", "name": "DetailTweaker"}, "weight": 0.8},
        {"lora": {"key": "l2", "name": "FilmGrain"}, "weight": 0.35},
    ],
}

FAKE_HASHES = {
    "aaaa-model": "0123456789",
    "vvvv-vae": "abcdefabcd",
    "l1": "1111111111",
    "l2": "2222222222",
}


def resolver(ident):
    return FAKE_HASHES.get(ident.get("key"))


def test_lora_tags_appended():
    prompt = build_prompt_with_lora_tags(SAMPLE)
    assert "<lora:DetailTweaker:0.8>" in prompt
    assert "<lora:FilmGrain:0.35>" in prompt
    assert prompt.startswith("a cinematic photo of a fox")


def test_parameters_structure():
    out = build_parameters(SAMPLE, hash_resolver=resolver)
    lines = out.split("\n")

    assert lines[0].startswith("a cinematic photo of a fox")
    assert lines[1] == "Negative prompt: blurry, watermark"

    params = lines[2]
    for expected in (
        "Steps: 30",
        "Sampler: DPM++ 2M SDE",
        "Schedule type: Karras",
        "CFG scale: 7.5",
        "Seed: 2147483647",
        "Size: 1024x1024",
        "Model hash: 0123456789",
        "Model: MyCheckpointXL",
        "VAE hash: abcdefabcd",
        "Clip skip: 2",  # InvokeAI 1 -> A1111 2
    ):
        assert expected in params, f"missing {expected!r} in: {params}"

    assert 'Lora hashes: "DetailTweaker: 1111111111, FilmGrain: 2222222222"' in params
    assert "CFG rescale" not in params  # zero -> omitted


def test_hashes_json_is_valid():
    out = build_parameters(SAMPLE, hash_resolver=resolver)
    blob = out.split("Hashes: ", 1)[1]
    # The Hashes JSON is the last field, but Version may follow it.
    depth, end = 0, len(blob)
    for i, ch in enumerate(blob):
        depth += (ch == "{") - (ch == "}")
        if depth == 0 and ch == "}":
            end = i + 1
            break
    hashes = json.loads(blob[:end])
    assert hashes == {
        "model": "0123456789",
        "vae": "abcdefabcd",
        "lora:DetailTweaker": "1111111111",
        "lora:FilmGrain": "2222222222",
    }


def test_size_override_wins():
    out = build_parameters(SAMPLE, hash_resolver=resolver, width=2048, height=2048)
    assert "Size: 2048x2048" in out
    assert "Size: 1024x1024" not in out


def test_missing_hashes_omit_fields():
    out = build_parameters(SAMPLE)  # default resolver returns None
    assert "Model hash" not in out
    assert "Lora hashes" not in out
    assert "Hashes:" not in out
    assert "Model: MyCheckpointXL" in out  # name still recorded


def test_img2img_denoising_strength():
    out = build_parameters({**SAMPLE, "denoising_start": 0.35}, hash_resolver=resolver)
    assert "Denoising strength: 0.65" in out


def test_empty_metadata_does_not_crash():
    assert build_parameters({}) == ""
    assert build_parameters(None) == ""


def test_png_roundtrip_preserves_invokeai_chunk(tmp_path: Path):
    path = tmp_path / "img.png"
    img = Image.new("RGB", (64, 48), "purple")
    save_with_parameters(img, path, "seed params", source_text={"invokeai_metadata": "{}"})

    params = build_parameters(SAMPLE, hash_resolver=resolver, width=64, height=48)
    inject_parameters(path, params)

    with Image.open(path) as reopened:
        text = dict(reopened.text)
        assert reopened.size == (64, 48)

    assert text["invokeai_metadata"] == "{}", "existing chunks must survive"
    assert text["parameters"] == params
    assert read_parameters(path) == params


def test_sha256_and_autov2(tmp_path: Path):
    target = tmp_path / "model.safetensors"
    target.write_bytes(b"hello world")
    digest = sha256_file(target, cache_dir=tmp_path)
    assert digest == "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"
    assert autov2(digest) == "b94d27b993"

    # Second call must hit the cache and agree.
    assert sha256_file(target, cache_dir=tmp_path) == digest
    assert (tmp_path / "civitai_hash_cache.json").is_file()

    assert sha256_file(tmp_path / "missing.safetensors", cache_dir=tmp_path) is None
    assert sha256_file(tmp_path, cache_dir=tmp_path) is None  # directory model
    assert autov2(None) is None


if __name__ == "__main__":
    import tempfile
    import traceback

    passed = failed = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        with tempfile.TemporaryDirectory() as td:
            try:
                if "tmp_path" in fn.__code__.co_varnames[: fn.__code__.co_argcount]:
                    fn(Path(td))
                else:
                    fn()
                print(f"PASS {name}")
                passed += 1
            except Exception:
                print(f"FAIL {name}")
                traceback.print_exc()
                failed += 1
    print(f"\n{passed} passed, {failed} failed")
    raise SystemExit(1 if failed else 0)
