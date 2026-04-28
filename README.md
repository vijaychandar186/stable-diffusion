# Stable Diffusion Deep Learning

Eight notebooks exploring Stable Diffusion internals — from sampling math and attention geometry to fine-tuning, latent space navigation, and concept learning.

## Notebooks

| # | Notebook | Concepts |
|---|----------|----------|
| 0 | [Base Inference](notebooks/00-base-inference.ipynb) | Pipeline setup; prompt engineering; seed diversity; VAE latent visualisation |
| 1 | [Scheduler Comparison](notebooks/01-scheduler-comparison.ipynb) | DDIM, PNDM, DPM-Solver++, Euler; step ablation; CFG scale; denoising trajectory |
| 2 | [Attention Map Visualization](notebooks/02-attention-maps.ipynb) | Cross-attention hooks; per-token spatial maps; multi-resolution analysis; prompt editing |
| 3 | [LoRA Fine-tuning](notebooks/03-lora-finetune.ipynb) | Low-rank adaptation; fashion dataset; DDPM training loop; before/after comparison |
| 4 | [Image-to-Image](notebooks/04-image-to-image.ipynb) | SDEdit; strength ablation; style transfer; iterative refinement |
| 5 | [CLIP Embedding Space](notebooks/05-clip-embeddings.ipynb) | PCA/t-SNE clustering; cosine similarity; prompt arithmetic; prompt interpolation |
| 6 | [Latent Interpolation](notebooks/06-latent-interpolation.ipynb) | SLERP vs LERP; noise-space walks; VAE latent interpolation; 2D seed grid |
| 7 | [Textual Inversion](notebooks/07-textual-inversion.ipynb) | Token embedding optimisation; gradient masking; concept learning; 768-param training |

Run on **Google Colab with T4 GPU**. Each notebook installs its own dependencies.

## Documentation

Detailed theory and experiment walkthroughs in [`docs/`](docs/):

| File | Contents |
|------|----------|
| [theory.md](docs/theory.md) | Complete math reference — forward/reverse process, latent diffusion, CLIP, CFG, schedulers, LoRA |
| [00-base-inference.md](docs/00-base-inference.md) | Pipeline components, VAE compression, prompt mechanics |
| [01-scheduler-comparison.md](docs/01-scheduler-comparison.md) | ODE/SDE solvers, per-scheduler math, experiment explanations |
| [02-attention-maps.md](docs/02-attention-maps.md) | Cross-attention theory, processor pattern, attention map semantics |
| [03-lora-finetune.md](docs/03-lora-finetune.md) | LoRA math, training loop walkthrough, hyperparameter guide |
| [04-image-to-image.md](docs/04-image-to-image.md) | SDEdit derivation, strength parameter, style transfer theory |
| [05-clip-embeddings.md](docs/05-clip-embeddings.md) | CLIP contrastive training, embedding arithmetic, dimensionality reduction |
| [06-latent-interpolation.md](docs/06-latent-interpolation.md) | SLERP geometry, Gaussian typical set, latent manifold structure |
| [07-textual-inversion.md](docs/07-textual-inversion.md) | Textual Inversion algorithm, gradient masking, comparison with LoRA |

## Model & Data

| | |
|-|-|
| Base model | `stable-diffusion-v1-5/stable-diffusion-v1-5` |
| Fine-tune dataset | [`duyngtr16061999/fashion_text_to_image`](https://huggingface.co/datasets/duyngtr16061999/fashion_text_to_image) |

## Architecture

| Stage | Component | Output shape |
|-------|-----------|-------------|
| 1. Text encoding | CLIP Text Encoder (123M) | 77 × 768 |
| 2. Iterative denoising | UNet with cross-attention (860M) | 4 × 64 × 64 latent |
| 3. Decode | VAE Decoder (84M) | 3 × 512 × 512 |

The UNet operates in **64×64 latent space** — 64× fewer spatial positions than pixel space — making high-resolution generation tractable on consumer GPUs.

## Local Setup

CPU only (no image generation); for reading code and running lint/tests:

```bash
uv sync
uv run jupyter lab
```
