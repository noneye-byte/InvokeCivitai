"""Civitai metadata nodes for InvokeAI.

Copy this folder into ``<invokeai_root>/nodes/`` and restart InvokeAI.

The node classes require InvokeAI to be importable. When it is not (the
standalone retag tool, tests), the pure-Python helpers in ``a1111``,
``hashing`` and ``png_text`` remain usable on their own.
"""

from importlib.util import find_spec

__all__ = []

if find_spec("invokeai") is not None:
    # Importing the module is what registers the invocations with InvokeAI.
    from .nodes import CivitaiMetadataStringInvocation, CivitaiSaveImageInvocation

    __all__ = ["CivitaiSaveImageInvocation", "CivitaiMetadataStringInvocation"]
