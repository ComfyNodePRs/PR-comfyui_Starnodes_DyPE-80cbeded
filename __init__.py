"""
ComfyUI Star DyPE - Dynamic Position Extrapolation for Ultra High Resolution
Enables FLUX models to generate 4K+ images with enhanced position encoding
"""

from .dype_nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']

# Version info
__version__ = "1.0.0"
__author__ = "Starnodes"
__description__ = "DyPE (Dynamic Position Extrapolation) for ultra-high resolution FLUX/QWEN/WAN image generation"

print(f"\033[92m✓ ComfyUI Star DyPE v{__version__} loaded successfully\033[0m")
print(f"  - DyPE Model Patcher: Enables 4K+ generation with FLUX models")
print(f"  - Methods: YARN (recommended), NTK, Base")
print(f"  - Aspect Ratios: 1:1, 3:4, 4:3, 5:7, 7:5, 16:9, 9:16")
