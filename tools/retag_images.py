"""Add Civitai-readable metadata to InvokeAI images that were already generated.

The node pack only tags images as they are created. This script backfills a
folder of existing PNGs by reading their ``invokeai_metadata`` chunk and writing
an A1111 ``parameters`` chunk alongside it.

Model hashes cannot come from InvokeAI's database here, so pass ``--models-dir``
and files are matched by name against the checkpoints/LoRAs found there.

Usage::

    python tools/retag_images.py OUTPUTS_DIR --models-dir ~/invokeai/models
    python tools/retag_images.py OUTPUTS_DIR --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image  # noqa: E402

from civitai_metadata.a1111 import build_parameters  # noqa: E402
from civitai_metadata.hashing import autov2, sha256_file  # noqa: E402
from civitai_metadata.png_text import PARAMETERS_KEY, inject_parameters  # noqa: E402

MODEL_SUFFIXES = {".safetensors", ".ckpt", ".pt", ".bin", ".pth"}


def build_model_index(models_dir: Optional[Path]) -> dict[str, Path]:
    """Map lowercase model filename stem -> file path."""
    if models_dir is None:
        return {}
    index: dict[str, Path] = {}
    for path in models_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in MODEL_SUFFIXES:
            index.setdefault(path.stem.lower(), path)
    return index


def make_resolver(index: dict[str, Path], cache_dir: Optional[Path]):
    memo: dict[str, Optional[str]] = {}

    def resolve(identifier: dict[str, Any]) -> Optional[str]:
        name = str(identifier.get("name") or "")
        if not name:
            return None
        if name in memo:
            return memo[name]
        path = index.get(name.lower())
        result = autov2(sha256_file(path, cache_dir=cache_dir)) if path else None
        memo[name] = result
        return result

    return resolve


def read_invokeai_metadata(path: Path) -> tuple[Optional[dict], Optional[str], int, int]:
    """Return (metadata, existing parameters chunk, width, height)."""
    with Image.open(path) as img:
        text = dict(getattr(img, "text", {}) or {})
        size = (img.width, img.height)
    raw = text.get("invokeai_metadata")
    metadata = None
    if raw:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                metadata = parsed
        except ValueError:
            pass
    return metadata, text.get(PARAMETERS_KEY), size[0], size[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("directory", type=Path, help="Folder of PNGs to tag")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="InvokeAI models folder, used to compute AutoV2 hashes",
    )
    parser.add_argument("--recursive", action="store_true", help="Recurse into subfolders")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Retag images that already have a parameters chunk",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print, do not write")
    parser.add_argument(
        "--no-lora-tags",
        action="store_true",
        help="Do not append <lora:name:weight> tags to the prompt",
    )
    args = parser.parse_args()

    if not args.directory.is_dir():
        print(f"Not a directory: {args.directory}", file=sys.stderr)
        return 1

    models_dir = args.models_dir.expanduser() if args.models_dir else None
    if models_dir and not models_dir.is_dir():
        print(f"Not a directory: {models_dir}", file=sys.stderr)
        return 1
    if models_dir is None:
        print("No --models-dir given; hashes will be omitted and Civitai will not "
              "be able to link resources.", file=sys.stderr)

    index = build_model_index(models_dir)
    resolve = make_resolver(index, models_dir.parent if models_dir else None)

    pattern = "**/*.png" if args.recursive else "*.png"
    tagged = skipped = failed = 0

    for path in sorted(args.directory.glob(pattern)):
        try:
            metadata, existing, width, height = read_invokeai_metadata(path)
        except (OSError, ValueError) as exc:
            print(f"[fail] {path.name}: {exc}")
            failed += 1
            continue

        if metadata is None:
            print(f"[skip] {path.name}: no invokeai_metadata chunk")
            skipped += 1
            continue
        if existing and not args.overwrite:
            print(f"[skip] {path.name}: already tagged (use --overwrite)")
            skipped += 1
            continue

        parameters = build_parameters(
            metadata,
            hash_resolver=resolve,
            width=width,
            height=height,
            include_lora_tags=not args.no_lora_tags,
        )

        if args.dry_run:
            print(f"[dry ] {path.name}\n{parameters}\n")
        else:
            try:
                inject_parameters(path, parameters)
            except (OSError, ValueError) as exc:
                print(f"[fail] {path.name}: {exc}")
                failed += 1
                continue
            print(f"[ok  ] {path.name}")
        tagged += 1

    print(f"\ntagged={tagged} skipped={skipped} failed={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
