# Changelog

All notable changes to ComfyUI Star DyPE will be documented in this file.

## [1.0.0] - 2025-01-30

### Added
- Initial release of DyPE Model Patcher for ComfyUI
- Support for FLUX models with ultra-high resolution generation (4K+)
- Three position encoding methods: YARN, NTK, and Base
- Dynamic timestep-aware position encoding (DyPE)
- Seven preset aspect ratios optimized for ~16MP resolution:
  - 1:1 (4096×4096)
  - 3:4 (3552×4736)
  - 4:3 (4736×3552)
  - 5:7 (3456×4838)
  - 7:5 (4838×3456)
  - 16:9 (5440×3060)
  - 9:16 (3060×5440)
- Integrated empty latent generation with proper FLUX dimensions
- Comprehensive documentation and workflow guide
- Model patcher approach for seamless ComfyUI integration

### Features
- **StarDyPEModelPatcher** node with 4 outputs:
  - Patched MODEL with DyPE support
  - Empty LATENT at selected resolution
  - Width (INT)
  - Height (INT)
- Automatic latent dimension calculation for FLUX (16 channels, 8x compression, 2x2 packing)
- Device-aware position encoding (CUDA, MPS, NPU support)
- Timestep-aware dynamic scaling for improved high-resolution quality

### Technical Implementation
- Custom `DyPEPosEmbed` module replacing standard FLUX position embeddings
- Enhanced `get_1d_rotary_pos_embed_dype` function with YARN/NTK interpolation
- Frequency-dependent masking for optimal position encoding extrapolation
- Model cloning to preserve original model state
- ComfyUI ModelPatcher integration for workflow compatibility

### Documentation
- README.md with installation and usage instructions
- WORKFLOW_GUIDE.md with detailed workflow examples
- CHANGELOG.md for version tracking
- Inline code documentation and tooltips

### Based On
- Research paper: "DyPE: Dynamic Position Extrapolation for Ultra High Resolution Diffusion" (Issachar et al., 2025)
- arXiv: https://arxiv.org/abs/2510.20766
- Original implementation: https://github.com/NoamIssachar/DyPE

---

## Future Roadmap

### Planned Features (v1.1.0)
- [ ] Custom resolution input (manual width/height)
- [ ] Additional aspect ratio presets
- [ ] Resolution scaling factor slider
- [ ] DyPE strength/intensity parameter
- [ ] Batch processing support for multiple aspect ratios
- [ ] Integration with ComfyUI's resolution calculator nodes

### Potential Enhancements (v1.2.0+)
- [ ] Support for other diffusion models (if applicable)
- [ ] Advanced position encoding visualization
- [ ] Performance profiling and optimization
- [ ] Preset management (save/load custom presets)
- [ ] Multi-stage progressive generation workflow
- [ ] Integration with upscaling nodes

### Community Requests
- Open an issue on GitHub to suggest features!

---

## Version History

| Version | Date | Description |
|---------|------|-------------|
| 1.0.0 | 2025-01-30 | Initial release with DyPE Model Patcher |

---

## Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

See LICENSE file for details. Based on DyPE research (patent pending for commercial use).

## Credits

- **DyPE Research**: Noam Issachar, Guy Yariv, Sagie Benaim, Yossi Adi, Dani Lischinski, Raanan Fattal
- **ComfyUI Integration**: Star
- **Community**: Thanks to all testers and contributors!
