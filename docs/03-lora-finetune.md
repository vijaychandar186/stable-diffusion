# Notebook 3: LoRA Fine-tuning — Documentation

**File:** `notebooks/03-lora-finetune.ipynb`  
**Prerequisites:** Notebooks 00, 01, 02  
**Runtime:** ~40–60 min on Colab T4 (2 epochs, 500 samples)

---

## Purpose

Demonstrates **parameter-efficient fine-tuning** of Stable Diffusion on a domain-specific dataset (fashion imagery) using LoRA. Shows the full training loop for a diffusion model, including the DDPM objective, latent encoding, and gradient flow through low-rank adapters.

---

## Background Theory

### Why Fine-tune?

Base SD-1.5 was trained on LAION-5B — a broad, general internet scrape. It generates plausible fashion images, but:
- Doesn't match the specific aesthetic of professional fashion photography
- May not reproduce niche garment types, styling conventions, or colour grading
- Lacks knowledge of specific brands, designers, or garment collections

Fine-tuning on a domain dataset shifts the model's output distribution toward that domain.

### Why Not Full Fine-tuning?

The full UNet has 860M parameters. Training all of them requires:

| Component | Memory |
|-----------|--------|
| Weights (fp32) | ~3.4 GB |
| Adam optimizer states (m, v) | ~6.8 GB |
| Gradients | ~3.4 GB |
| Activations (batch size 2) | ~2–4 GB |
| VAE + text encoder | ~1.5 GB |
| **Total** | **~17–19 GB** |

A T4 has 16 GB VRAM — full fine-tuning is infeasible. Even on an A100 (40 GB), full fine-tuning risks **catastrophic forgetting**: the model overwrites its broad knowledge to specialise, losing the ability to generate non-fashion content.

### LoRA: Low-Rank Adaptation

Hu et al. (2021) introduced LoRA for LLM fine-tuning; it transfers directly to diffusion model UNets.

**Core idea:** Instead of updating weight $W \in \mathbb{R}^{d \times k}$ directly, add a low-rank decomposition:

$$W' = W + \Delta W = W + \alpha \cdot BA$$

where:
- $B \in \mathbb{R}^{d \times r}$, initialised to zero
- $A \in \mathbb{R}^{r \times k}$, initialised from $\mathcal{N}(0, \sigma^2)$
- $r$ is the **rank** (hyperparameter, typically 4–64)
- $\alpha$ is a **scaling factor** (typically set to $r$ or $2r$)

At training start, $B = 0$, so $\Delta W = 0$ and $W' = W$. This ensures training starts from the pretrained weights with no disruption.

**Parameter count comparison** (one projection, $d = k = 768$, $r = 4$):
- Full fine-tune: $768 \times 768 = 589{,}824$
- LoRA: $768 \times 4 + 4 \times 768 = 6{,}144$ — **99% fewer**

Across the full UNet (~100 attention projections targeted), LoRA trains roughly **0.5–2% of total parameters** depending on rank.

### Which Layers to Target?

LoRA is applied to the four attention projection matrices in each cross-attention layer:
- $W_Q$ (`to_q`): maps image features to queries
- $W_K$ (`to_k`): maps text embeddings to keys
- $W_V$ (`to_v`): maps text embeddings to values
- $W_O$ (`to_out.0`): output projection

**Why attention, not convolutions?**

Convolutional layers capture **local spatial patterns** — edges, textures, shapes. These generalize across domains (fashion images have the same edges and textures as any other photograph). 

Cross-attention layers capture **how text tokens are routed to spatial regions**. Fine-tuning these shifts which spatial arrangements the model associates with fashion terminology, without disrupting its low-level feature detectors.

Self-attention layers capture **intra-image relationships** (which parts of the image cohere with which other parts). These also generalise well and are often left frozen.

### The DDPM Training Objective

Given an image-caption pair $(x_0, c)$:

$$\mathcal{L} = \mathbb{E}_{z_0 \sim \mathcal{E}(x_0),\; \epsilon \sim \mathcal{N}(0,I),\; t \sim \mathcal{U}[1,T]}\!\left[\|\epsilon - \epsilon_\theta(z_t, t, c)\|^2\right]$$

where:
- $z_0 = \mathcal{E}(x_0)$ is the VAE-encoded latent (frozen VAE)
- $c = \text{CLIP}(\text{caption})$ is the text embedding (frozen text encoder)
- $z_t = \sqrt{\bar{\alpha}_t} z_0 + \sqrt{1-\bar{\alpha}_t} \epsilon$ is the noised latent
- $\epsilon_\theta$ is the UNet with LoRA parameters active

Only the LoRA matrices $A$ and $B$ are updated. The frozen components (W, VAE, CLIP) contribute to the loss computation through their outputs but receive no gradient updates.

---

## Dataset: `duyngtr16061999/fashion_text_to_image`

A HuggingFace dataset of fashion images with text descriptions. Each example contains:
- `image`: PIL image of a fashion item or model
- A caption column (detected automatically: `text`, `caption`, `label`, or `description`)

The captions describe the garment type, colour, style, and setting — which directly maps to the text conditioning used at inference. Fine-tuning on this dataset teaches the model to associate these descriptions with the visual patterns in the training images.

**Subset size:** We use 500 images for speed (2 epochs ≈ 500 steps on T4). For production quality, use the full dataset and train for 5–10 epochs.

---

## Training Setup

### Model Components

```python
vae          = AutoencoderKL.from_pretrained(...)    # fp16, frozen
text_encoder = CLIPTextModel.from_pretrained(...)    # fp16, frozen
unet         = UNet2DConditionModel.from_pretrained(...) # fp32, LoRA-adapted
```

VAE and text encoder in fp16: they only run forward passes (no backprop), so precision isn't critical.

UNet in fp32: LoRA parameters need fp32 precision for stable gradient accumulation. The forward pass uses `torch.autocast("cuda")` to run in fp16 for speed, but gradients accumulate in fp32.

### LoRA Configuration

```python
lora_config = LoraConfig(
    r=4,                                    # rank
    lora_alpha=32,                          # scaling: effective_lr = lr * (alpha/r) = lr * 8
    target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    lora_dropout=0.05,                      # regularisation
    bias="none",                            # don't train bias terms
)
unet = get_peft_model(unet, lora_config)
```

**Rank 4**: Experimentally, rank 4–8 is sufficient for style/domain adaptation. Higher rank (16–64) is better for learning specific faces or unique artistic styles (e.g. DreamBooth-style fine-tuning).

**Alpha 32 with rank 4**: The effective learning rate scaling is $\alpha / r = 32/4 = 8$. This means the LoRA update has 8× the effect of the base learning rate, which accelerates convergence for small-scale training.

**Dropout 0.05**: Light regularisation to prevent overfitting on the small dataset.

### Optimiser and Schedule

```python
optimizer = AdamW(lora_params, lr=1e-4, weight_decay=1e-2)
scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)
```

AdamW with weight decay 0.01 is standard for LoRA. The cosine schedule decays learning rate smoothly from 1e-4 to 1e-6, reducing oscillation near convergence. For longer training runs, add a linear warmup period (100–500 steps) to stabilise early gradients.

---

## Training Loop Walkthrough

### Step 1: Encode

```python
latents = vae.encode(pixel_values).latent_dist.sample() * vae.config.scaling_factor
text_embeds = text_encoder(input_ids)[0]
```

The VAE encoding uses `.sample()` (not `.mean`) during training — this adds stochastic variation that acts as a data augmentation, improving generalisation.

`scaling_factor` (= 0.18215 for SD-1.5) normalises the latent distribution to unit variance, matching the noise scheduler's expectations.

### Step 2: Add Noise

```python
timesteps = torch.randint(0, 1000, (bsz,))
noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
```

Each image in the batch gets a randomly sampled timestep. This is the key training trick: rather than processing each image at all 1000 timesteps, we sample one timestep per image per step. Over many batches, all timesteps are covered equally, and the model learns to denoise at every noise level.

### Step 3: Predict and Backprop

```python
with torch.autocast("cuda"):
    noise_pred = unet(noisy_latents.float(), timesteps, text_embeds.float()).sample
loss = F.mse_loss(noise_pred.float(), noise.float())
loss.backward()
```

The UNet predicts the noise $\hat{\epsilon}$. MSE loss against the true noise $\epsilon$. Backprop flows through the UNet's forward pass, but only the LoRA parameters $A$ and $B$ have `requires_grad=True`, so only they receive gradient updates.

Gradient clipping (`max_norm=1.0`) prevents instability from occasional large gradients.

---

## Experiments

### Training Loss Curve

Expected behaviour:
- **Epoch 1**: Loss decreases sharply as LoRA learns the basic domain shift
- **Epoch 2**: Loss continues decreasing but more slowly
- Loss should not go below ~0.08 on diverse datasets — lower values indicate overfitting

A loss around 0.12–0.18 at convergence is typical for 500 samples / 2 epochs. The exact value depends on dataset diversity.

### Before / After Comparison

Same prompt and seeds run on:
1. **Base SD-1.5**: Generic fashion images; output quality depends on how well the prompt matches training data
2. **LoRA fine-tuned**: Should produce images more aligned with the fashion photography aesthetic of the training dataset

**What to look for:**
- More consistent lighting quality (studio flash vs. ambient)
- Garment rendering more similar to the training dataset's style
- Possibly stronger colour saturation or specific composition preferences learned from the data

**What won't change significantly with only 500 samples:**
- Model's fundamental anatomy and structure knowledge
- Ability to follow complex prompts
- General photorealism quality

---

## Hyperparameter Guide

| Hyperparameter | Range | Effect |
|---------------|-------|--------|
| `LORA_RANK` | 4–64 | Higher = more expressive but slower, more VRAM |
| `LORA_ALPHA` | = rank or 2×rank | Controls effective update scale |
| `LEARNING_RATE` | 1e-5 – 5e-4 | Higher = faster but risks instability |
| `NUM_EPOCHS` | 2–10 | More = better fit, risk of overfitting |
| `MAX_SAMPLES` | 100 – full dataset | More data = better generalisation |
| `BATCH_SIZE` | 1–4 (T4 limit) | Larger = more stable gradients |

**To improve results:**
- Increase `MAX_SAMPLES` to the full dataset
- Train for 5–10 epochs with learning rate warmup
- Use `LORA_RANK = 8` or `16` for more capacity
- Add `gradient_accumulation_steps = 4` to simulate batch size 8

---

## Saving and Loading LoRA Weights

LoRA weights are saved separately from the base model:

```python
unet.save_pretrained("fashion-lora")   # saves only the LoRA delta weights (~6 MB)
```

To load later:
```python
from peft import PeftModel
unet_base = UNet2DConditionModel.from_pretrained(MODEL_ID, subfolder="unet")
unet_lora = PeftModel.from_pretrained(unet_base, "fashion-lora")
```

The small file size (~6 MB vs 3.4 GB for full UNet) is what makes LoRA practical for distribution. Multiple LoRA weights can be combined by adding their $\Delta W$ matrices.

---

## Key Takeaways

1. Full fine-tuning of SD requires ~17 GB VRAM; LoRA reduces this to ~6 GB by training 1% of parameters
2. LoRA targets attention layers because they control text-to-image routing, not low-level features
3. The training objective is unchanged from pretraining: predict the noise $\epsilon$ added to the latent
4. VAE and CLIP are always frozen — only the UNet (or subset of it) is adapted
5. LoRA weights are tiny (6 MB) and composable — multiple LoRAs can be stacked at inference

---

## Extensions

- **DreamBooth + LoRA**: combine LoRA with a unique token (`<fashion-v1>`) for more targeted concept injection
- **Textual Inversion**: learn a new token embedding instead of weight matrices — fewer parameters, less flexible
- **ControlNet**: add spatial conditioning (pose, depth, edge) — complementary to LoRA, not an alternative
- **SDXL-LoRA**: same technique on SDXL (2.6B param UNet) for higher-resolution outputs
