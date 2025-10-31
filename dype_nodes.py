"""
DyPE (Dynamic Position Extrapolation) Custom Nodes for ComfyUI
Enables ultra-high resolution image generation with FLUX models
"""

import torch
import torch.nn as nn
import math
import numpy as np
from typing import Tuple, Union, List, Optional, Dict, Any
import folder_paths
import comfy.model_patcher
import comfy.model_management


# ============================================================================
# DyPE Position Encoding Implementation
# ============================================================================

def find_correction_factor(num_rotations, dim, base, max_position_embeddings):
    """Calculate correction factor for position encoding."""
    return (dim * math.log(max_position_embeddings / (num_rotations * 2 * math.pi))) / (2 * math.log(base))


def find_correction_range(low_ratio, high_ratio, dim, base, ori_max_pe_len):
    """Find the correction range for NTK-by-parts interpolation."""
    low = np.floor(find_correction_factor(low_ratio, dim, base, ori_max_pe_len))
    high = np.ceil(find_correction_factor(high_ratio, dim, base, ori_max_pe_len))
    return max(low, 0), min(high, dim - 1)


def linear_ramp_mask(min_val, max_val, dim):
    """Create a linear ramp mask for interpolation."""
    if min_val == max_val:
        max_val += 0.001  # Prevent singularity
    linear_func = (torch.arange(dim, dtype=torch.float32) - min_val) / (max_val - min_val)
    ramp_func = torch.clamp(linear_func, 0, 1)
    return ramp_func


def find_newbase_ntk(dim, base, scale):
    """Calculate the new base for NTK-aware scaling."""
    return base * (scale ** (dim / (dim - 2)))


def get_1d_rotary_pos_embed_dype(
    dim: int,
    pos: Union[np.ndarray, int],
    theta: float = 10000.0,
    use_real=False,
    linear_factor=1.0,
    ntk_factor=1.0,
    repeat_interleave_real=True,
    freqs_dtype=torch.float32,
    yarn=False,
    max_pe_len=None,
    ori_max_pe_len=64,
    dype=False,
    current_timestep=1.0,
):
    """
    Enhanced rotary position embedding with DyPE support.
    """
    assert dim % 2 == 0

    if isinstance(pos, int):
        pos = torch.arange(pos)
    if isinstance(pos, np.ndarray):
        pos = torch.from_numpy(pos)

    device = pos.device

    if yarn and max_pe_len is not None and max_pe_len > ori_max_pe_len:
        if not isinstance(max_pe_len, torch.Tensor):
            max_pe_len = torch.tensor(max_pe_len, dtype=freqs_dtype, device=device)

        scale = torch.clamp_min(max_pe_len / ori_max_pe_len, 1.0)

        beta_0 = 1.25
        beta_1 = 0.75
        gamma_0 = 16
        gamma_1 = 2

        freqs_base = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=freqs_dtype, device=device) / dim))

        freqs_linear = 1.0 / torch.einsum(
            '..., f -> ... f',
            scale,
            (theta ** (torch.arange(0, dim, 2, dtype=freqs_dtype, device=device) / dim))
        )

        new_base = find_newbase_ntk(dim, theta, scale)
        if new_base.dim() > 0:
            new_base = new_base.view(-1, 1)
        freqs_ntk = 1.0 / torch.pow(
            new_base,
            (torch.arange(0, dim, 2, dtype=freqs_dtype, device=device) / dim)
        )
        if freqs_ntk.dim() > 1:
            freqs_ntk = freqs_ntk.squeeze()

        if dype:
            beta_0 = beta_0 ** (2.0 * (current_timestep ** 2.0))
            beta_1 = beta_1 ** (2.0 * (current_timestep ** 2.0))

        low, high = find_correction_range(beta_0, beta_1, dim, theta, ori_max_pe_len)
        low = max(0, low)
        high = min(dim // 2, high)

        freqs_mask = (1 - linear_ramp_mask(low, high, dim // 2).to(device).to(freqs_dtype))
        freqs = freqs_linear * (1 - freqs_mask) + freqs_ntk * freqs_mask

        if dype:
            gamma_0 = gamma_0 ** (2.0 * (current_timestep ** 2.0))
            gamma_1 = gamma_1 ** (2.0 * (current_timestep ** 2.0))

        low, high = find_correction_range(gamma_0, gamma_1, dim, theta, ori_max_pe_len)
        low = max(0, low)
        high = min(dim // 2, high)

        freqs_mask = (1 - linear_ramp_mask(low, high, dim // 2).to(device).to(freqs_dtype))
        freqs = freqs * (1 - freqs_mask) + freqs_base * freqs_mask

    else:
        theta_ntk = theta * ntk_factor
        freqs = 1.0 / (theta_ntk ** (torch.arange(0, dim, 2, dtype=freqs_dtype, device=device) / dim)) / linear_factor

    freqs = torch.outer(pos, freqs)

    if use_real and repeat_interleave_real:
        freqs_cos = freqs.cos().repeat_interleave(2, dim=1, output_size=freqs.shape[1] * 2).float()
        freqs_sin = freqs.sin().repeat_interleave(2, dim=1, output_size=freqs.shape[1] * 2).float()

        if yarn and max_pe_len is not None and max_pe_len > ori_max_pe_len:
            mscale = torch.where(scale <= 1., torch.tensor(1.0), 0.1 * torch.log(scale) + 1.0).to(scale)
            freqs_cos = freqs_cos * mscale
            freqs_sin = freqs_sin * mscale

        return freqs_cos, freqs_sin
    elif use_real:
        freqs_cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1).float()
        freqs_sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1).float()
        return freqs_cos, freqs_sin
    else:
        freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
        return freqs_cis


class DyPEPosEmbed(nn.Module):
    """Dynamic Position Embedding module for FLUX models."""
    
    def __init__(
        self,
        theta: int = 10000,
        axes_dim: List[int] = [16, 56, 56],
        method: str = 'yarn',
        dype: bool = True,
    ):
        super().__init__()
        self.theta = theta
        self.axes_dim = axes_dim
        self.base_resolution = 1024
        self.patch_size = 16
        self.base_patches = self.base_resolution // self.patch_size
        self.method = method
        self.dype = dype if method != 'base' else False
        self.current_timestep = 1.0

    def set_timestep(self, timestep: float):
        """Set current timestep for DyPE. Timestep normalized to [0, 1] where 1 is pure noise."""
        self.current_timestep = timestep

    def forward(self, ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        n_axes = ids.shape[-1]
        cos_out = []
        sin_out = []
        pos = ids.float()
        is_mps = ids.device.type == "mps"
        is_npu = ids.device.type == "npu"
        freqs_dtype = torch.float32 if (is_mps or is_npu) else torch.float64

        for i in range(n_axes):
            common_kwargs = {
                'dim': self.axes_dim[i],
                'pos': pos[:, i],
                'theta': self.theta,
                'repeat_interleave_real': True,
                'use_real': True,
                'freqs_dtype': freqs_dtype,
            }

            if i > 0:
                max_pos = pos[:, i].max().item()
                current_patches = max_pos + 1

                if self.method == 'yarn' and current_patches > self.base_patches:
                    max_pe_len = torch.tensor(current_patches, dtype=freqs_dtype, device=pos.device)
                    cos, sin = get_1d_rotary_pos_embed_dype(
                        **common_kwargs,
                        yarn=True,
                        max_pe_len=max_pe_len,
                        ori_max_pe_len=self.base_patches,
                        dype=self.dype,
                        current_timestep=self.current_timestep,
                    )

                elif self.method == 'ntk' and current_patches > self.base_patches:
                    base_ntk = (current_patches / self.base_patches) ** (
                        self.axes_dim[i] / (self.axes_dim[i] - 2)
                    )
                    ntk_factor = base_ntk ** (2.0 * (self.current_timestep ** 2.0)) if self.dype else base_ntk
                    ntk_factor = max(1.0, ntk_factor)

                    cos, sin = get_1d_rotary_pos_embed_dype(**common_kwargs, ntk_factor=ntk_factor)

                else:
                    cos, sin = get_1d_rotary_pos_embed_dype(**common_kwargs)
            else:
                cos, sin = get_1d_rotary_pos_embed_dype(**common_kwargs)

            cos_out.append(cos)
            sin_out.append(sin)

        freqs_cos = torch.cat(cos_out, dim=-1).to(ids.device)
        freqs_sin = torch.cat(sin_out, dim=-1).to(ids.device)
        return freqs_cos, freqs_sin


# ============================================================================
# Model Patcher for DyPE
# ============================================================================

def patch_flux_model_with_dype(model, method='yarn', enable_dype=True):
    """
    Patch a FLUX model with DyPE position encoding.
    
    Args:
        model: ComfyUI model object
        method: Position encoding method ('yarn', 'ntk', or 'base')
        enable_dype: Enable dynamic timestep-aware scaling
    
    Returns:
        Patched model
    """
    # Clone the model to avoid modifying the original
    model_clone = model.clone()
    
    # Access the diffusion model
    diffusion_model = model_clone.model.diffusion_model
    
    # Check if this is a FLUX model by looking for pos_embed attribute
    if not hasattr(diffusion_model, 'pos_embed'):
        print("Warning: Model does not have pos_embed attribute. DyPE may not work correctly.")
        return model_clone
    
    # Get the original pos_embed configuration
    original_pos_embed = diffusion_model.pos_embed
    
    # Determine axes dimensions from the original pos_embed
    if hasattr(original_pos_embed, 'axes_dim'):
        axes_dim = original_pos_embed.axes_dim
    else:
        # Default FLUX axes dimensions
        axes_dim = [16, 56, 56]
    
    # Create new DyPE position embedding
    dype_pos_embed = DyPEPosEmbed(
        theta=10000,
        axes_dim=axes_dim,
        method=method,
        dype=enable_dype
    )
    
    # Move to the same device as the model
    device = comfy.model_management.get_torch_device()
    dype_pos_embed = dype_pos_embed.to(device)
    
    # Replace the position embedding
    diffusion_model.pos_embed = dype_pos_embed
    
    # Store DyPE configuration in the model for reference
    if not hasattr(model_clone, 'dype_config'):
        model_clone.dype_config = {}
    
    model_clone.dype_config = {
        'method': method,
        'enable_dype': enable_dype,
        'axes_dim': axes_dim
    }
    
    print(f"✓ FLUX model patched with DyPE (method={method}, dype={enable_dype})")
    
    return model_clone


# ============================================================================
# ComfyUI Node: DyPE Model Patcher with Latent Size Selector
# ============================================================================

class StarDyPEModelPatcher:
    """
    DyPE Model Patcher for FLUX models with integrated latent size selector.
    Enables ultra-high resolution image generation up to 4K and beyond.
    """
    
    # Aspect ratio presets based on 4096x4096 total pixels
    ASPECT_RATIOS = {
        "1:1 (4096x4096)": (4096, 4096),
        "3:4 (3552x4736)": (3552, 4736),
        "4:3 (4736x3552)": (4736, 3552),
        "5:7 (3456x4838)": (3456, 4838),
        "7:5 (4838x3456)": (4838, 3456),
        "16:9 (5440x3060)": (5440, 3060),
        "9:16 (3060x5440)": (3060, 5440),
    }
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "method": (["yarn", "ntk", "base"], {
                    "default": "yarn",
                    "tooltip": "Position encoding method. YARN (recommended) combines NTK and linear interpolation. NTK uses Neural Tangent Kernel scaling. Base uses standard encoding."
                }),
                "enable_dype": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Enable Dynamic Position Encoding with timestep-aware scaling for better high-res results"
                }),
                "aspect_ratio": (list(cls.ASPECT_RATIOS.keys()), {
                    "default": "1:1 (4096x4096)",
                    "tooltip": "Select aspect ratio preset. All presets are optimized for ~16MP total resolution."
                }),
                "scale": ("FLOAT", {
                    "default": 0.5,
                    "min": 0.1,
                    "max": 2.0,
                    "step": 0.1,
                    "tooltip": "Latent scale factor. 0.5 creates latent at half the chosen resolution (e.g., 2048x2048 for 4096x4096). 1.0 creates full-size latent."
                }),
            }
        }
    
    RETURN_TYPES = ("MODEL", "LATENT", "INT", "INT")
    RETURN_NAMES = ("MODEL", "empty_latent", "width", "height")
    FUNCTION = "patch_model"
    CATEGORY = "⭐StarNodes/DyPE"
    DESCRIPTION = "Patches FLUX/QWEN/WAN models with DyPE for ultra-high resolution generation (4K+). Includes preset aspect ratios optimized for high-resolution output."

    def patch_model(self, model, method, enable_dype, aspect_ratio, scale):
        """
        Patch the model with DyPE and generate empty latent at selected resolution.
        """
        # Patch the model
        patched_model = patch_flux_model_with_dype(model, method, enable_dype)
        
        # Get dimensions from aspect ratio
        width, height = self.ASPECT_RATIOS[aspect_ratio]
        
        # Adjust dimensions to be divisible by 16
        width = (width // 16) * 16
        height = (height // 16) * 16
        
        # Calculate latent dimensions for FLUX
        # FLUX VAE has 8x compression
        # Apply the scale factor to control final latent size
        latent_width = int((width // 8) * scale)
        latent_height = int((height // 8) * scale)
        
        # Ensure latent dimensions are at least 1
        latent_width = max(1, latent_width)
        latent_height = max(1, latent_height)
        
        # Create empty latent
        batch_size = 1
        latent_channels = 16  # FLUX uses 16 channels
        
        latent = torch.zeros([batch_size, latent_channels, latent_height, latent_width])
        
        return (patched_model, {"samples": latent}, width, height)


# ============================================================================
# Node Registration
# ============================================================================

NODE_CLASS_MAPPINGS = {
    "StarDyPEModelPatcher": StarDyPEModelPatcher,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "StarDyPEModelPatcher": "⭐ Star DyPE Model Patcher",
}
