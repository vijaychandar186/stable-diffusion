# Notebook 0: Base Inference — Documentation

**File:** `notebooks/00-base-inference.ipynb`  
**Prerequisites:** None — start here  
**Runtime:** ~5 min on Colab T4

---

## Purpose

Establishes the foundation for the entire project. By the end of this notebook you will understand what Stable Diffusion actually does at a component level, how to control it, and how to inspect its internal representations.

---

## Background Theory

### What is a Diffusion Model?

A diffusion model learns to reverse a noise process. The forward process takes a real image and incrementally adds Gaussian noise until it becomes indistinguishable from random noise. The model learns the reverse: starting from random noise, progressively remove it to recover a realistic image.

The forward process is defined by:

$$q(x_t \mid x_{t-1}) = \mathcal{N}(x_t;\; \sqrt{1-\beta_t}\,x_{t-1},\; \beta_t I)$$

Through the reparametrisation trick, we can jump directly to any noisy timestep:

$$x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1-\bar{\alpha}_t}\,\epsilon, \quad \epsilon \sim \mathcal{N}(0,I)$$

where $\bar{\alpha}_t = \prod_{s=1}^{t}(1-\beta_s)$ is the cumulative product of noise schedule terms.

The model $\epsilon_\theta(x_t, t)$ is trained to predict the noise $\epsilon$ via:

$$\mathcal{L} = \mathbb{E}_{x_0,\,\epsilon,\,t}\!\left[\|\epsilon - \epsilon_\theta(x_t, t)\|^2\right]$$

### Why "Latent" Diffusion?

Pixel-space diffusion on 512×512 images processes 786,432 values at each of 1000 timesteps — extremely expensive. Stable Diffusion moves diffusion into the **latent space** of a pretrained VAE:

- The VAE encoder $\mathcal{E}$ maps a 512×512×3 image to a 4×64×64 latent
- All diffusion steps happen on this 16,384-element tensor — **48× fewer values**
- The VAE decoder $\mathcal{D}$ maps the final latent back to a pixel image

The quality loss from this compression is negligible because the VAE is trained separately to reconstruct images with high fidelity.

### The Three-Component Pipeline

```
Prompt
  └─► CLIP Text Encoder ──► text embeddings (77 × 768)
                                    │
                              cross-attention
                                    │
Random noise z_T ──► UNet (×N denoising steps) ──► z_0
                                                      │
                                               VAE Decoder
                                                      │
                                              Image (512×512)
```

**CLIP Text Encoder (123M params):**
Uses the ViT-L/14 CLIP text encoder. The prompt is tokenised with BPE into up to 77 tokens, then encoded into a 77×768 matrix of contextual embeddings. Each of the 77 positions corresponds to one token or subword; the embeddings capture semantic meaning and relationships between concepts.

**UNet (860M params):**
A conditional UNet with residual blocks, self-attention, and cross-attention at four spatial resolutions (64×64, 32×32, 16×16, 8×8). The cross-attention connects text embeddings to image features, allowing text to control spatial content. This is the core generative network.

**VAE (84M params):**
A KL-regularised variational autoencoder. Its encoder is only used during training (to get $z_0$ from $x_0$) and for the latent space visualisation in this notebook. Its decoder converts the final latent into a pixel image.

---

## Notebook Walkthrough

### Cell 1: Install Dependencies

```python
!pip install diffusers transformers accelerate -q
```

Installs HuggingFace Diffusers (pipeline and model code), Transformers (CLIP), and Accelerate (device management).

### Cell 2: Load Pipeline

```python
pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    safety_checker=None,
)
pipe.scheduler = DDIMScheduler.from_pretrained(MODEL_ID, subfolder="scheduler")
pipe.enable_attention_slicing()
```

Key decisions:
- **`torch.float16`**: Halves VRAM from ~7 GB (fp32) to ~3.5 GB. Slight numerical precision loss is imperceptible.
- **`safety_checker=None`**: Disables NSFW classifier. Not needed for research use; wastes VRAM.
- **DDIM scheduler**: Replaced from the default PNDM. DDIM is deterministic — same seed always gives the same image, which is essential for controlled experiments.
- **`enable_attention_slicing()`**: Splits attention computation into slices, reducing peak VRAM ~20% at negligible speed cost.

### Cell 3: First Image

The pipeline call takes:
- `prompt`: the text description
- `negative_prompt`: what to steer away from (no extra inference cost — it's already computed as the unconditional prediction for CFG)
- `num_inference_steps`: how many denoising steps (25 with DDIM = good quality)
- `guidance_scale`: CFG scale (7.5 is the standard default)
- `generator`: seeded RNG for reproducibility

**Why 25 steps?** DDIM's deterministic ODE formulation allows skipping most of the 1000 training timesteps. The quality difference between 25 and 50 steps is minimal; the difference between 10 and 25 is noticeable.

### Cell 4: Prompt Engineering

Three variants of the same subject demonstrate how prompt specificity affects output:

| Variant | Prompt | Effect |
|---------|--------|--------|
| Minimal | `a woman in a red dress` | Generic output, high variance |
| Styled | `...studio photography, soft lighting, vogue magazine` | Consistent lighting and framing |
| Detailed | `...white seamless background, sharp focus, 8k, fashion editorial` | Professional quality, controlled environment |

The model was trained on image-caption pairs from LAION-5B. Prompts that match the distribution of training captions (photography terminology, style descriptors, technical quality terms) produce more coherent results.

**Negative prompts** work through CFG: they replace the unconditional prediction. Instead of steering toward nothing, the model steers away from the negative description. Common useful negatives: `blurry, low quality, distorted, watermark, cartoon, painting`.

### Cell 5: Seed Diversity

Six different seeds show the breadth of the model's output distribution. All images are valid — there is no single "correct" image for a prompt. The seed controls $z_T$, the initial noise vector, which determines the entire denoising trajectory.

Key insight: **seed and prompt together fully specify the output** (with a deterministic scheduler). This means you can:
- Find a good seed for one prompt and reuse it for related prompts
- Compare prompts fairly by holding the seed constant
- Reproduce any result exactly

### Cell 6: VAE Latent Visualisation

We encode the generated image back into latent space and visualise the 4 channels:

```python
latent = pipe.vae.encode(img_tensor).latent_dist.mean  # shape: [1, 4, 64, 64]
```

The `.latent_dist.mean` gives the deterministic encoding (vs sampling from the distribution). Each channel encodes a different mixture of spatial frequency, colour, and texture information — the VAE learns this encoding jointly with the decoder, so the channels are not interpretable in isolation, but collectively they contain all information needed to reconstruct the image.

**Compression ratio:** $\frac{512 \times 512 \times 3}{4 \times 64 \times 64} = 48\times$ fewer values than the original image.

---

## Key Takeaways

1. Stable Diffusion is three separate models (CLIP + UNet + VAE) working in sequence
2. The UNet never sees pixel values — it works entirely in compressed latent space
3. Prompt engineering is not magic; it's about matching the training data distribution
4. Seeds give reproducibility; different seeds explore the model's learned distribution
5. The VAE is a lossless-enough compressor — 48× compression with minimal perceptual loss

---

## What Changes in the Next Notebooks

Notebook 01 keeps everything the same but swaps the scheduler — showing that the UNet's output distribution is the same but the path from $z_T$ to $z_0$ changes significantly with different ODE solvers.
