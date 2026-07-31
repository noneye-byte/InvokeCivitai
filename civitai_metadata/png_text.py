"""PNG text-chunk helpers.

InvokeAI's image service writes its own ``invokeai_metadata`` / ``invokeai_workflow``
chunks and offers no hook for adding others, so we rewrite the saved file in
place, carrying every existing chunk across and adding ``parameters``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from PIL import Image, PngImagePlugin

PARAMETERS_KEY = "parameters"


def _pnginfo_from(text: dict[str, str], extra: dict[str, str]) -> PngImagePlugin.PngInfo:
    info = PngImagePlugin.PngInfo()
    for key, value in {**text, **extra}.items():
        if value is None:
            continue
        info.add_text(str(key), str(value))
    return info


def inject_parameters(path: Path, parameters: str) -> None:
    """Add a ``parameters`` chunk to the PNG at ``path``, preserving other chunks.

    Written to a sibling temp file and atomically swapped in, so a failure part
    way through cannot leave a truncated image in the gallery.
    """
    path = Path(path)
    with Image.open(path) as img:
        img.load()
        existing = dict(getattr(img, "text", {}) or {})
        pnginfo = _pnginfo_from(existing, {PARAMETERS_KEY: parameters})
        tmp = path.with_name(path.name + ".civitai.tmp")
        img.save(tmp, format="PNG", pnginfo=pnginfo)

    os.replace(tmp, path)


def save_with_parameters(
    image: Image.Image,
    path: Path,
    parameters: str,
    source_text: Optional[dict[str, str]] = None,
) -> Path:
    """Save ``image`` to ``path`` as a PNG carrying a ``parameters`` chunk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pnginfo = _pnginfo_from(source_text or {}, {PARAMETERS_KEY: parameters})
    image.save(path, format="PNG", pnginfo=pnginfo)
    return path


def read_parameters(path: Path) -> Optional[str]:
    """Return the existing ``parameters`` chunk of a PNG, if any."""
    try:
        with Image.open(path) as img:
            return (getattr(img, "text", {}) or {}).get(PARAMETERS_KEY)
    except (OSError, ValueError):
        return None
