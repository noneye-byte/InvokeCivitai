"""InvokeAI invocations for saving images with Civitai-readable metadata."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

from invokeai.invocation_api import (
    BaseInvocation,
    ImageField,
    ImageOutput,
    InputField,
    InvocationContext,
    StringOutput,
    WithBoard,
    WithMetadata,
    invocation,
)

from .a1111 import build_parameters
from .hashing import autov2, sha256_file
from .png_text import inject_parameters, save_with_parameters

PLUGIN_VERSION = "1.0.0"

_SANITIZE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #


def _metadata_dict(metadata: Any) -> dict[str, Any]:
    """Unwrap a MetadataField (a pydantic RootModel over dict) into a plain dict."""
    if metadata is None:
        return {}
    root = getattr(metadata, "root", None)
    if isinstance(root, dict):
        return root
    if isinstance(metadata, dict):
        return metadata
    if hasattr(metadata, "model_dump"):
        dumped = metadata.model_dump()
        if isinstance(dumped, dict):
            return dumped
    return {}


def _models_dir(context: InvocationContext) -> Optional[Path]:
    try:
        return Path(context.config.get().models_path)
    except Exception:
        return None


def _make_hash_resolver(context: InvocationContext):
    """Build a resolver mapping an InvokeAI model identifier to an AutoV2 hash.

    Looks the model up in InvokeAI's record store to find its file on disk, then
    hashes it. InvokeAI's own ``hash`` field is BLAKE3 and cannot be used, but if
    a record ever carries an explicit ``sha256:`` prefix we honour it.
    """
    models_dir = _models_dir(context)
    cache_dir = models_dir.parent if models_dir else None
    memo: dict[str, Optional[str]] = {}

    def resolve(identifier: dict[str, Any]) -> Optional[str]:
        key = identifier.get("key")
        if not isinstance(key, str) or not key:
            return None
        if key in memo:
            return memo[key]

        result: Optional[str] = None
        try:
            config = context.models.get_config(key)

            raw_hash = str(getattr(config, "hash", "") or "")
            if raw_hash.lower().startswith("sha256:"):
                result = autov2(raw_hash.split(":", 1)[1])

            if result is None:
                path = Path(str(getattr(config, "path", "")))
                if path and not path.is_absolute() and models_dir is not None:
                    path = models_dir / path
                # Directory-format (diffusers) models have no single file to
                # hash; Civitai could not match such a hash anyway.
                if path.is_file():
                    result = autov2(sha256_file(path, cache_dir=cache_dir))
        except Exception:
            result = None

        memo[key] = result
        return result

    return resolve


def _render_parameters(
    context: InvocationContext,
    metadata: Any,
    width: Optional[int],
    height: Optional[int],
    include_lora_tags: bool,
) -> str:
    return build_parameters(
        _metadata_dict(metadata),
        hash_resolver=_make_hash_resolver(context),
        width=width,
        height=height,
        include_lora_tags=include_lora_tags,
        extra_version=None,
    )


def _format_filename(template: str, metadata: dict[str, Any], image_name: str) -> str:
    model = metadata.get("model") if isinstance(metadata.get("model"), dict) else {}
    fields = {
        "seed": metadata.get("seed", "0"),
        "model": model.get("name", "model"),
        "steps": metadata.get("steps", ""),
        "width": metadata.get("width", ""),
        "height": metadata.get("height", ""),
        "stem": Path(image_name).stem,
    }
    try:
        name = template.format(**fields)
    except (KeyError, IndexError, ValueError):
        name = Path(image_name).stem
    name = _SANITIZE.sub("_", name).strip() or Path(image_name).stem
    return name if name.lower().endswith(".png") else f"{name}.png"


# --------------------------------------------------------------------------- #
# Invocations
# --------------------------------------------------------------------------- #


@invocation(
    "civitai_save_image",
    title="Save Image (Civitai Metadata)",
    tags=["image", "metadata", "civitai", "save"],
    category="image",
    version=PLUGIN_VERSION,
)
class CivitaiSaveImageInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Save an image to the gallery with an A1111-style ``parameters`` chunk that
    Civitai can read, so uploads auto-link to the checkpoint and LoRAs used.

    Connect the same metadata you would give a normal Save Image node.
    """

    image: ImageField = InputField(description="The image to save")
    include_lora_tags: bool = InputField(
        default=True,
        description="Append <lora:name:weight> tags to the prompt (helps Civitai match LoRAs)",
    )
    export_directory: str = InputField(
        default="",
        description="Optional folder to also write a tagged copy into (blank = gallery only)",
    )
    filename_template: str = InputField(
        default="{stem}",
        description="Filename for the exported copy. Fields: {stem} {seed} {model} {steps} {width} {height}",
    )

    def invoke(self, context: InvocationContext) -> ImageOutput:
        image = context.images.get_pil(self.image.image_name)

        parameters = _render_parameters(
            context,
            self.metadata,
            width=image.width,
            height=image.height,
            include_lora_tags=self.include_lora_tags,
        )

        image_dto = context.images.save(
            image=image,
            board_id=self.board.board_id if self.board else None,
            metadata=self.metadata,
        )

        # InvokeAI has already written the file with its own chunks; add ours.
        try:
            inject_parameters(context.images.get_path(image_dto.image_name), parameters)
        except Exception as exc:
            context.logger.warning(
                f"Civitai metadata: could not tag gallery file "
                f"{image_dto.image_name}: {exc}"
            )

        if self.export_directory.strip():
            try:
                target = Path(self.export_directory.strip()) / _format_filename(
                    self.filename_template,
                    _metadata_dict(self.metadata),
                    image_dto.image_name,
                )
                save_with_parameters(image, target, parameters)
            except Exception as exc:
                context.logger.warning(f"Civitai metadata: export failed: {exc}")

        return ImageOutput.build(image_dto)


@invocation(
    "civitai_metadata_string",
    title="Civitai Metadata String",
    tags=["metadata", "civitai", "string"],
    category="metadata",
    version=PLUGIN_VERSION,
)
class CivitaiMetadataStringInvocation(BaseInvocation, WithMetadata):
    """Render InvokeAI metadata as an A1111 ``parameters`` string without saving.

    Useful for previewing exactly what Civitai will see, or for feeding the text
    into another node.
    """

    width: int = InputField(default=0, description="Image width (0 = use metadata)")
    height: int = InputField(default=0, description="Image height (0 = use metadata)")
    include_lora_tags: bool = InputField(
        default=True, description="Append <lora:name:weight> tags to the prompt"
    )

    def invoke(self, context: InvocationContext) -> StringOutput:
        return StringOutput(
            value=_render_parameters(
                context,
                self.metadata,
                width=self.width or None,
                height=self.height or None,
                include_lora_tags=self.include_lora_tags,
            )
        )
