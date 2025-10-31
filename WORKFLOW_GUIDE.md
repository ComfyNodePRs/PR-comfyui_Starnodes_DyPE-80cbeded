# DyPE Workflow Guide

## Quick Start Workflow

Here's a simple workflow to get started with DyPE ultra-high resolution generation:

### Basic 4K Generation

```
┌─────────────────┐
│ Load Checkpoint │ (FLUX model)
│   (FLUX.1-dev)  │
└────────┬────────┘
         │ MODEL
         ↓
┌─────────────────────┐
│ DyPE Model Patcher  │
│  - method: yarn     │
│  - enable_dype: ✓   │
│  - ratio: 1:1 4096  │
└─────┬───────┬───────┘
      │       │ empty_latent
      │       ↓
      │  ┌──────────┐
      │  │ KSampler │ ← CLIP Text Encode (positive)
      │  │          │ ← CLIP Text Encode (negative)
      │  └────┬─────┘
      │       │ LATENT
      │       ↓
      │  ┌──────────┐
      └─→│VAE Decode│
         └────┬─────┘
              │ IMAGE
              ↓
         ┌──────────┐
         │Save Image│
         └──────────┘
```

## Detailed Node Connections

### 1. Load FLUX Model
- Use **"Load Checkpoint"** or **"UNETLoader"** node
- Load any FLUX model (dev, schnell, or custom)

### 2. DyPE Model Patcher
**Inputs:**
- `model` ← Connect from checkpoint loader

**Settings:**
- `method`: "yarn" (recommended for 4K+)
- `enable_dype`: True (enables dynamic scaling)
- `aspect_ratio`: Choose based on your needs

**Outputs:**
- `MODEL` → Connect to KSampler
- `empty_latent` → Connect to KSampler
- `width` → Optional: Connect to display or save metadata
- `height` → Optional: Connect to display or save metadata

### 3. CLIP Text Encode
Create two CLIP Text Encode nodes:
- **Positive prompt**: Your desired image description
- **Negative prompt**: Things to avoid

Connect CLIP from checkpoint loader to both nodes.

### 4. KSampler
**Inputs:**
- `model` ← From DyPE Model Patcher
- `latent_image` ← From DyPE Model Patcher (empty_latent)
- `positive` ← From positive CLIP Text Encode
- `negative` ← From negative CLIP Text Encode

**Recommended Settings for 4K:**
- `seed`: Any (or random)
- `steps`: 28-40 (FLUX works well with fewer steps)
- `cfg`: 3.5-4.5 (FLUX guidance scale)
- `sampler_name`: "euler" or "euler_ancestral"
- `scheduler`: "simple" or "normal"
- `denoise`: 1.0

### 5. VAE Decode
**Inputs:**
- `samples` ← From KSampler
- `vae` ← From checkpoint loader

**Important for 4K:**
- If you get OOM (Out of Memory) errors, use **"VAE Decode (Tiled)"** instead
- Tiled decoding splits the image into tiles to reduce memory usage

### 6. Save Image
- Connect IMAGE from VAE Decode
- Save your ultra-high resolution masterpiece!

## Advanced Workflows

### A. Multiple Aspect Ratios Comparison

Create multiple DyPE Model Patcher nodes with different aspect ratios, then use a **Switch** or **Image Batch** node to compare results.

### B. Method Comparison (YARN vs NTK vs Base)

```
                    ┌→ DyPE (yarn) → KSampler → VAE Decode → Save "yarn"
Load Checkpoint ────┼→ DyPE (ntk)  → KSampler → VAE Decode → Save "ntk"
                    └→ DyPE (base) → KSampler → VAE Decode → Save "base"
```

Use the same seed for all three to compare methods.

### C. Progressive Upscaling

For extreme resolutions beyond 4K:

```
Load Checkpoint → DyPE (3:4, 3552x4736) → KSampler → VAE Decode
                                                          ↓
                                                    VAE Encode
                                                          ↓
                  DyPE (3:4, 7104x9472) → KSampler (denoise: 0.4)
                                                          ↓
                                                    VAE Decode → Save
```

### D. With ControlNet (if supported)

```
Load Checkpoint → DyPE Model Patcher → Apply ControlNet → KSampler
                         ↓                     ↑
                    empty_latent          Control Image
```

### E. With LoRA

```
Load Checkpoint → Load LoRA → DyPE Model Patcher → KSampler
```

Apply LoRAs **before** the DyPE patcher for best results.

## Aspect Ratio Selection Guide

### Portrait Photography
- **3:4 (3552×4736)**: Standard portrait
- **5:7 (3456×4838)**: Tall portrait, fashion
- **9:16 (3060×5440)**: Vertical social media, stories

### Landscape Photography
- **4:3 (4736×3552)**: Classic landscape
- **7:5 (4838×3456)**: Wide landscape
- **16:9 (5440×3060)**: Cinematic widescreen

### General Purpose
- **1:1 (4096×4096)**: Square, Instagram, versatile

## Performance Tips

### Memory Optimization
1. **Use VAE Tiling**: Enable tiled VAE decode for large images
2. **Model Offloading**: Enable CPU offload in ComfyUI settings
3. **Batch Size**: Keep at 1 for 4K generation
4. **Close Other Applications**: Free up VRAM

### Quality Optimization
1. **Steps**: Start with 28, increase to 40-50 if needed
2. **CFG Scale**: 3.5-4.5 for FLUX (lower than SD1.5/SDXL)
3. **Sampler**: "euler" is reliable, "euler_ancestral" adds variation
4. **Method**: YARN > NTK > Base for quality at high resolutions
5. **Enable DyPE**: Always enable for resolutions above 2K

### Speed Optimization
1. **Use FLUX.1-schnell**: Faster variant, fewer steps needed
2. **Reduce Steps**: FLUX can produce good results in 4-8 steps (schnell)
3. **Lower Resolution First**: Test prompts at 1024×1024, then upscale
4. **Disable DyPE for Testing**: Faster iteration at standard resolutions

## Common Prompting Tips for 4K

High resolution reveals more detail, so:

1. **Be Specific**: "highly detailed", "8k uhd", "professional photography"
2. **Mention Quality**: "masterpiece", "best quality", "sharp focus"
3. **Avoid Artifacts**: In negative: "blurry", "low quality", "artifacts"
4. **Composition**: Specify composition clearly for large canvases
5. **Lighting**: Describe lighting in detail - it matters more at 4K

### Example Prompts

**Portrait (3:4):**
```
Positive: "professional portrait photograph of a woman, highly detailed face, 
sharp focus, studio lighting, 8k uhd, masterpiece, photorealistic"

Negative: "blurry, low quality, distorted, deformed, ugly, bad anatomy"
```

**Landscape (16:9):**
```
Positive: "breathtaking mountain landscape at golden hour, dramatic clouds, 
highly detailed, 8k uhd, professional photography, vivid colors, sharp focus"

Negative: "blurry, low quality, oversaturated, artifacts, noise"
```

## Troubleshooting Workflows

### Issue: Black or Corrupted Output
**Solution:**
- Check VAE is properly connected
- Try VAE Decode (Tiled) instead
- Reduce resolution to test
- Verify model is FLUX, not SD1.5/SDXL

### Issue: Out of Memory
**Solution:**
- Use smaller aspect ratio
- Enable VAE tiling
- Enable model CPU offload
- Close other applications
- Reduce batch size to 1

### Issue: Poor Quality at 4K
**Solution:**
- Ensure enable_dype is True
- Try method="yarn" instead of base
- Increase steps to 40-50
- Adjust CFG scale (3.5-5.0)
- Improve prompt specificity

### Issue: Slow Generation
**Solution:**
- Use FLUX.1-schnell variant
- Reduce steps (schnell can do 4-8 steps)
- Test at lower resolution first
- Enable xformers/flash attention if available

## Example Workflow JSON

Save this as a `.json` file and load in ComfyUI:

```json
{
  "nodes": [
    {
      "id": 1,
      "type": "CheckpointLoaderSimple",
      "pos": [50, 50],
      "outputs": ["MODEL", "CLIP", "VAE"]
    },
    {
      "id": 2,
      "type": "StarDyPEModelPatcher",
      "pos": [300, 50],
      "inputs": {
        "model": ["1", 0],
        "method": "yarn",
        "enable_dype": true,
        "aspect_ratio": "1:1 (4096x4096)"
      },
      "outputs": ["MODEL", "LATENT", "INT", "INT"]
    },
    {
      "id": 3,
      "type": "CLIPTextEncode",
      "pos": [300, 250],
      "inputs": {
        "clip": ["1", 1],
        "text": "your positive prompt here"
      }
    },
    {
      "id": 4,
      "type": "CLIPTextEncode",
      "pos": [300, 350],
      "inputs": {
        "clip": ["1", 1],
        "text": "your negative prompt here"
      }
    },
    {
      "id": 5,
      "type": "KSampler",
      "pos": [600, 150],
      "inputs": {
        "model": ["2", 0],
        "positive": ["3", 0],
        "negative": ["4", 0],
        "latent_image": ["2", 1],
        "seed": 42,
        "steps": 28,
        "cfg": 4.0,
        "sampler_name": "euler",
        "scheduler": "simple",
        "denoise": 1.0
      }
    },
    {
      "id": 6,
      "type": "VAEDecode",
      "pos": [850, 150],
      "inputs": {
        "samples": ["5", 0],
        "vae": ["1", 2]
      }
    },
    {
      "id": 7,
      "type": "SaveImage",
      "pos": [1050, 150],
      "inputs": {
        "images": ["6", 0]
      }
    }
  ]
}
```

## Best Practices Summary

✅ **DO:**
- Use method="yarn" for 4K+
- Enable DyPE for high resolutions
- Use VAE tiling for very large images
- Test prompts at lower resolution first
- Use appropriate aspect ratio for your subject
- Increase steps for better quality (28-50)

❌ **DON'T:**
- Use base method for 4K (quality loss)
- Disable DyPE at high resolutions
- Use batch size > 1 for 4K
- Forget to connect empty_latent to KSampler
- Use SD1.5/SDXL models (FLUX only)
- Expect instant results (4K takes time)

---

Happy creating! 🎨✨
