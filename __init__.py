"""ModelPop AI — Official ComfyUI Custom Nodes (Dynamic Catalog Edition).

Dynamically discovers all live models from https://modelpop.dev/api/pricing with a
custom_model_id override for Day-1 launches, unified /v1/videos payload routing aligned
1:1 with ModelPop's production backend, ComfyUI IMAGE tensor wiring, and /content fallback.

No monthly subscription, $5 minimum prepaid USD pack, and no charge for failed generations.
https://modelpop.dev
"""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
