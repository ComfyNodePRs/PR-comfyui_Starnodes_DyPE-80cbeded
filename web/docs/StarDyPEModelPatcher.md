# ⭐ Star DyPE Model Patcher

## Description
The Star DyPE Model Patcher enables ultra-high resolution image generation (4K and beyond) for FLUX, QWEN, and WAN models using DyPE (Dynamic Position Extrapolation) technology. This node patches models with advanced position encoding methods that dynamically adjust during the denoising process, allowing generation at resolutions far beyond the model's training scale without retraining or additional sampling cost.

## Inputs

### Required
- **model**: Any FLUX, QWEN, or WAN model loaded in ComfyUI
- **method**: Position encoding method (dropdown)
  - **yarn** (recommended): Combines NTK and linear interpolation for best results at ultra-high resolutions
  - **ntk**: Neural Tangent Kernel scaling - good balance of quality and simplicity
  - **base**: Standard position encoding without extrapolation (for comparison/debugging)
- **enable_dype**: Enable dynamic timestep-aware scaling (boolean, default: True)
  - When enabled, position encoding adjusts based on the current denoising timestep
  - Stronger extrapolation during early (noisy) steps, more conservative during refinement
- **aspect_ratio**: Select from 7 preset aspect ratios (dropdown)
  - All presets optimized for approximately 16 megapixels total resolution
- **scale**: Latent scale factor (float, default: 0.5, range: 0.1-2.0)
  - **0.5**: Creates latent at half the chosen resolution (e.g., 2048×2048 for 4096×4096 selection)
  - **1.0**: Creates full-size latent matching the chosen resolution
  - Adjust based on your VRAM capacity and desired output size

## Outputs
- **MODEL**: Patched model with DyPE position encoding support
- **empty_latent**: Pre-configured empty latent at the selected resolution
- **width** (INT): Image width in pixels
- **height** (INT): Image height in pixels

## Usage
1. Load your FLUX, QWEN, or WAN model using a checkpoint loader
2. Connect the MODEL to the Star DyPE Model Patcher
3. Select your preferred method (start with "yarn" for best results)
4. Enable DyPE (recommended for ultra-high resolution)
5. Choose your desired aspect ratio
6. Adjust the scale factor (0.5 for half-size latent, 1.0 for full-size)
7. Connect the patched MODEL to your KSampler
8. Connect the empty_latent to your KSampler's latent input
9. Continue with your normal workflow (CLIP Text Encode, VAE Decode, etc.)

## Aspect Ratio Presets

All presets are optimized for approximately 16 megapixels total resolution:

| Aspect Ratio | Resolution | Use Case |
|--------------|------------|----------|
| 1:1 | 4096×4096 | Square images, social media |
| 3:4 | 3552×4736 | Portrait orientation |
| 4:3 | 4736×3552 | Landscape orientation |
| 5:7 | 3456×4838 | Tall portrait |
| 7:5 | 4838×3456 | Wide landscape |
| 16:9 | 5440×3060 | Widescreen, cinematic |
| 9:16 | 3060×5440 | Vertical video format |

## Features

### Dynamic Position Extrapolation
- Enables models to generate at resolutions far beyond their training scale
- Dynamically adjusts positional encodings during the denoising process
- Matches evolving frequency content for faithful high-resolution results
- No retraining or extra sampling cost required

### Multiple Position Encoding Methods
- **YARN**: "Yet another RoPE extensioN" - combines multiple interpolation strategies with dynamic masking for best ultra-high resolution results
- **NTK**: Neural Tangent Kernel scaling - adjusts the base frequency of position encodings for good quality/simplicity balance
- **Base**: Standard position encoding for comparison and debugging

### Timestep-Aware Scaling
- When DyPE is enabled, position encoding adapts to the current denoising timestep
- Stronger extrapolation during early noisy steps
- More conservative scaling during refinement steps
- Results in better detail preservation and coherence

### Flexible Latent Sizing
- Scale parameter provides control over final latent dimensions
- 0.5 scale (default) creates half-size latents for memory efficiency
- 1.0 scale creates full-size latents for maximum detail
- Adjust based on your VRAM capacity

### Preset Aspect Ratios
- 7 optimized aspect ratios for common use cases
- All presets target ~16MP resolution for consistent quality
- Covers square, portrait, landscape, and cinematic formats

## Technical Details

### How DyPE Works
DyPE modifies the rotary position embeddings (RoPE) in transformer blocks:
1. **YARN Method**: Combines NTK scaling with linear interpolation using frequency-dependent masking
2. **Dynamic Timestep Scaling**: Adjusts position encoding strength based on denoising progress
3. **Frequency-Aware**: Different frequency components scaled differently to preserve both low and high-frequency details

### Latent Calculation
- FLUX/QWEN/WAN models use 8x VAE compression
- Scale factor applied to control final latent size
- Formula: `latent_size = (image_size // 8) * scale`
- Dimensions automatically adjusted to be divisible by 16

### Memory Considerations
Ultra-high resolution generation requires significant VRAM:
- **4096×4096 @ scale 0.5**: ~12-18GB VRAM
- **4096×4096 @ scale 1.0**: ~16-24GB VRAM
- **5440×3060 @ scale 1.0**: ~18-26GB VRAM

Tips for managing VRAM:
- Use scale 0.5 for lower memory usage
- Enable VAE tiling if you encounter memory issues during decoding
- Use model CPU offloading for lower VRAM systems
- Reduce batch size to 1

## Recommended Settings

For best results:
- **Method**: yarn
- **Enable DyPE**: True
- **Scale**: 0.5 (for most systems), 1.0 (for high VRAM systems)
- **Steps**: 28-50 (FLUX typically needs fewer steps)
- **CFG Scale**: 3.5-4.5 for FLUX
- **Sampler**: euler or flowmatch schedulers

## Model Compatibility

This node works with:
- **FLUX models**: FLUX.1-dev, FLUX.1-schnell, FLUX.1-Krea-dev, and other FLUX variants
- **QWEN Image models**: All Qwen image generation models
- **WAN models**: Wuerstchen Architecture Network models

## Notes
- The node automatically detects and patches the model's position embedding module
- DyPE is most effective when generating at resolutions significantly higher than the model's training resolution
- For resolutions close to the training resolution, the base method may be sufficient
- The scale parameter allows you to balance between output quality and VRAM usage
- Generated images maintain coherence and detail even at 4K+ resolutions

## Troubleshooting

**Issue**: "Model does not have pos_embed attribute"
- **Solution**: Ensure you're using a FLUX, QWEN, or WAN model, not SD1.5/SDXL

**Issue**: Out of memory errors
- **Solution**: 
  - Reduce scale to 0.5 or lower
  - Use a smaller aspect ratio
  - Enable VAE tiling
  - Use model CPU offloading
  - Reduce batch size to 1

**Issue**: Image quality degradation at high resolutions
- **Solution**:
  - Try switching between yarn/ntk methods
  - Ensure enable_dype is True
  - Increase inference steps (30-50)
  - Adjust CFG scale (3.5-5.0)
  - Try scale 1.0 if using 0.5

## Credits
- **DyPE Paper**: Noam Issachar, Guy Yariv, Sagie Benaim, Yossi Adi, Dani Lischinski, and Raanan Fattal (2025)
- **Original DyPE Implementation**: Guy Yariv
- **ComfyUI Integration**: Starnodes

## References
- [DyPE Paper](https://arxiv.org/abs/2510.20766)
- [DyPE Project Page](https://noamissachar.github.io/DyPE/)
- [Original GitHub Repository](https://github.com/NoamIssachar/DyPE)
