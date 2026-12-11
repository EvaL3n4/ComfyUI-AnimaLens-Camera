"""animalens-camera — deterministic camera/ISP emulation for ComfyUI.

Frontend-free extension: it registers two nodes and no JS. The pipeline lives in
``isp.py``, the rubric wiring and solver in ``grade.py``, and the graded node in
``graded.py``. This file only makes them importable under ComfyUI's loader,
which executes each custom-node directory as its own module.
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from graded import (  # noqa: E402
    NODE_CLASS_MAPPINGS as GRADED_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as GRADED_NODE_DISPLAY_NAME_MAPPINGS,
)
from isp import (  # noqa: E402
    NODE_CLASS_MAPPINGS as ISP_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as ISP_NODE_DISPLAY_NAME_MAPPINGS,
)

NODE_CLASS_MAPPINGS = {**ISP_NODE_CLASS_MAPPINGS, **GRADED_NODE_CLASS_MAPPINGS}
NODE_DISPLAY_NAME_MAPPINGS = {
    **ISP_NODE_DISPLAY_NAME_MAPPINGS,
    **GRADED_NODE_DISPLAY_NAME_MAPPINGS,
}

WEB_DIRECTORY = None
__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "WEB_DIRECTORY",
]
