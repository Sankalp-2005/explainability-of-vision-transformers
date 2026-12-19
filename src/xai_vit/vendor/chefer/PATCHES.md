# Chefer vendor patches

Source: `hila-chefer/Transformer-Explainability`, commit
`c3e578f76b954e8528afeaaee26de3f07e3fe559` (MIT; see `LICENSE`).

- Replaced absolute `baselines.ViT` and `modules` imports with package-relative imports.
- Replaced generator `.cuda()` calls with `.to(input.device)`.
- Changed the final ViT `LayerNorm` epsilon from its upstream default to `1e-6` to match the
  paired timm `vit_base_patch16_224` model.

