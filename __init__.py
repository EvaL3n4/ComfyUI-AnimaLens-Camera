"""animalens-camera — deterministic camera/ISP emulation for ComfyUI.

Frontend-free extension: it registers one node and no JS. The pipeline lives in
``isp.py``; this file only makes it importable under ComfyUI's loader, which
executes each custom-node directory as its own module.
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from isp import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS  # noqa: E402

WEB_DIRECTORY = None
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
