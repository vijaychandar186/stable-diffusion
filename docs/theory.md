# Diffusion Models — Theory Reference

A self-contained reference covering the mathematics behind Stable Diffusion, from first principles through to the practical techniques used across the four notebooks.

---

## 1. The Core Idea: Learning to Denoise

A diffusion model learns one thing: **how to remove noise**. If you can remove noise, you can generate images by starting from pure noise and removing it step by step.

The intuition comes from thermodynamics. If you pour dye into water, it diffuses until it's uniformly spread (maximum entropy). A diffusion model learns to reverse this — starting from a uniform noise distribution and recovering structured data.

---

## 2. The Forward Process

Given a real data sample $x_0$ (an image), the forward process gradually adds Gaussian noise over $T$ timesteps, producing a sequence $x_1, x_2, \ldots, x_T$.

### Markov Chain Definition

Each step is defined as:

$$q(x_t \mid x_{t-1}) = \mathcal{N}\!\left(x_t;\; \sqrt{1 - \beta_t}\, x_{t-1},\; \beta_t I\right)$$

where $\{\beta_t\}_{t=1}^T$ is a **variance schedule** — a sequence of small positive numbers that controls how much noise is added at each step. In SD-1.5, $\beta_t$ increases linearly from $\beta_1 = 0.00085$ to $\beta_T = 0.012$ over $T = 1000$ steps.

### The Reparametrisation Trick

Because each step is Gaussian, we can sample $x_t$ directly from $x_0$ without running all $T$ steps:

$$x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I)$$

where $\bar{\alpha}_t = \prod_{s=1}^{t}(1 - \beta_s)$ is the **cumulative noise schedule**.

- When $t = 0$: $\bar{\alpha}_0 = 1$, so $x_0 = x_0$ (no noise)
- When $t = T$: $\bar{\alpha}_T \approx 0$, so $x_T \approx \epsilon$ (pure noise)

This one-step sampling is critical for efficient training — we don't need to simulate the chain.

### Signal-to-Noise Ratio

The SNR at timestep $t$ is:

$$\text{SNR}(t) = \frac{\bar{\alpha}_t}{1 - \bar{\alpha}_t}$$

At $t=0$: SNR $\to \infty$ (clean image). At $t=T$: SNR $\to 0$ (pure noise). Schedulers differ in how they traverse this SNR range during sampling.

---

## 3. The Reverse Process

The reverse process learns to undo the forward process — recovering $x_0$ from $x_T$ by iteratively denoising.

### The True Reverse

The true reverse conditional $q(x_{t-1} \mid x_t, x_0)$ is tractable when conditioned on $x_0$:

$$q(x_{t-1} \mid x_t, x_0) = \mathcal{N}(x_{t-1};\; \tilde{\mu}_t(x_t, x_0),\; \tilde{\beta}_t I)$$

where:

$$\tilde{\mu}_t(x_t, x_0) = \frac{\sqrt{\bar{\alpha}_{t-1}}\,\beta_t}{1 - \bar{\alpha}_t}\,x_0 + \frac{\sqrt{\alpha_t}(1 - \bar{\alpha}_{t-1})}{1 - \bar{\alpha}_t}\,x_t$$

$$\tilde{\beta}_t = \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t}\,\beta_t$$

### The Learned Reverse

We don't have $x_0$ at inference time. Instead, a neural network $\epsilon_\theta(x_t, t)$ is trained to predict the noise $\epsilon$ that was added to $x_0$ to get $x_t$. We can then recover:

$$\hat{x}_0 = \frac{x_t - \sqrt{1 - \bar{\alpha}_t}\,\epsilon_\theta(x_t, t)}{\sqrt{\bar{\alpha}_t}}$$

and substitute into the above to compute $\tilde{\mu}_t$.

---

## 4. Training Objective

The ELBO (Evidence Lower BOund) for the diffusion model simplifies to a denoising objective:

$$\mathcal{L}_{\text{simple}} = \mathbb{E}_{x_0, \epsilon, t}\!\left[\|\epsilon - \epsilon_\theta(x_t, t)\|^2\right]$$

This is a **mean squared error** between the true noise $\epsilon$ and the predicted noise. Training samples:
1. A real image $x_0$ from the dataset
2. A timestep $t \sim \mathcal{U}\{1, \ldots, T\}$
3. A noise sample $\epsilon \sim \mathcal{N}(0, I)$

Computes $x_t$ using the reparametrisation trick, then minimises the MSE.

---

## 5. Latent Diffusion (Stable Diffusion's Key Innovation)

Standard diffusion models operate in **pixel space**. For a 512×512 image, this means processing tensors of size $512 \times 512 \times 3 = 786{,}432$ elements per step, across 1000 steps. Prohibitively expensive.

**Latent diffusion models** (Rombach et al., 2022) solve this by operating in a compressed latent space:

### Variational Autoencoder (VAE)

A pretrained VAE provides:
- **Encoder** $\mathcal{E}$: maps $x \in \mathbb{R}^{512 \times 512 \times 3}$ to $z \in \mathbb{R}^{4 \times 64 \times 64}$
- **Decoder** $\mathcal{D}$: maps $z \in \mathbb{R}^{4 \times 64 \times 64}$ back to $x \in \mathbb{R}^{512 \times 512 \times 3}$

The latent space has $4 \times 64 \times 64 = 16{,}384$ elements — a **48× compression** in total elements, and **64× compression** in spatial dimensions (64px vs 512px per side).

### Diffusion in Latent Space

Everything happens on $z$ instead of $x$:

$$\mathcal{L} = \mathbb{E}_{\mathcal{E}(x_0), \epsilon, t}\!\left[\|\epsilon - \epsilon_\theta(z_t, t, c)\|^2\right]$$

where $c$ is the conditioning signal (text embeddings), and $z_t = \sqrt{\bar{\alpha}_t}\,z_0 + \sqrt{1-\bar{\alpha}_t}\,\epsilon$.

### The VAE's 4 Channels

The 4 latent channels do not map 1:1 to RGB. The VAE learns an efficient encoding where each channel captures a mixture of spatial frequencies, colours, and textures. Visualising them (Notebook 0) reveals smooth, continuous feature maps — the latent space is perceptually smooth, which is why interpolating in it produces coherent results.

---

## 6. Text Conditioning: CLIP + Cross-Attention

### CLIP Text Encoder

The text conditioning signal $c$ comes from OpenAI's CLIP ViT-L/14 text encoder:
- Input: tokenised prompt, padded to 77 tokens
- Output: $c \in \mathbb{R}^{77 \times 768}$ — one 768-dimensional embedding per token

The tokeniser uses Byte-Pair Encoding (BPE). Common words map to single tokens; rare words split into subword tokens. The special tokens `<|startoftext|>` and `<|endoftext|>` are prepended/appended.

### Cross-Attention Conditioning

The UNet's conditioning mechanism is **cross-attention** at every resolution level:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

where:
- $Q = W_Q \cdot z_{\text{spatial}}$ — from the current latent (image features)
- $K = W_K \cdot c$ — from CLIP text embeddings
- $V = W_V \cdot c$ — from CLIP text embeddings

The attention matrix $A \in \mathbb{R}^{(h \cdot w) \times 77}$ encodes which spatial positions "attend to" which text tokens. This is what Notebook 2 visualises.

### Classifier-Free Guidance (CFG)

To strengthen text conditioning, the model is trained both with and without text ($c = \varnothing$). At inference:

$$\hat{\epsilon}_\theta(z_t, t, c) = \epsilon_\theta(z_t, t, \varnothing) + s \cdot \left[\epsilon_\theta(z_t, t, c) - \epsilon_\theta(z_t, t, \varnothing)\right]$$

- $s = 1$: standard conditional generation
- $s > 1$: amplifies the difference between conditional and unconditional predictions, increasing prompt adherence
- Typical: $s = 7.5$. Too high ($s > 15$) causes over-saturation

CFG doubles inference cost (two UNet evaluations per step), but the quality improvement is dramatic enough to be standard practice.

---

## 7. The UNet Architecture

The noise-predicting network $\epsilon_\theta$ is a **conditional UNet** with:
- **Encoder path**: progressively downsample spatial resolution
- **Bottleneck**: lowest-resolution processing
- **Decoder path**: progressively upsample with skip connections from encoder

At each resolution, the UNet has:
- **ResNet blocks**: convolutional residual blocks for spatial processing
- **Self-attention blocks**: image-to-image attention within spatial positions
- **Cross-attention blocks**: text-to-image attention (conditioning)

The four spatial resolutions in SD-1.5's UNet: 64×64, 32×32, 16×16, 8×8.

Cross-attention at lower resolutions (8×8) captures global compositional layout; at higher resolutions (64×64) it captures fine-grained details — which is why Notebook 2 shows blurrier attention maps at 8×8 and sharper ones at 32×32+.

---

## 8. Schedulers

Schedulers implement the reverse process. They take a noisy latent $z_t$ and the predicted noise $\hat{\epsilon}$, and compute $z_{t-1}$.

### DDPM (Ho et al., 2020)
The original. Stochastic Markov chain, requires ~1000 steps. At each step:

$$z_{t-1} = \frac{1}{\sqrt{\alpha_t}}\!\left(z_t - \frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\,\hat{\epsilon}\right) + \sigma_t \xi, \quad \xi \sim \mathcal{N}(0, I)$$

### DDIM (Song et al., 2020)
Reformulates as a **non-Markovian** deterministic ODE. The key insight: there exists a family of reverse processes with the same marginals $q(x_t \mid x_0)$ but different conditionals. Setting $\sigma_t = 0$ gives a deterministic path:

$$z_{t-1} = \sqrt{\bar{\alpha}_{t-1}} \cdot \hat{x}_0 + \sqrt{1 - \bar{\alpha}_{t-1}} \cdot \hat{\epsilon}$$

This allows **skipping timesteps** — instead of stepping from 1000→999→...→0, we can step from 1000→980→...→0 with 50 steps and get very similar results. Same seed always gives same output.

### PNDM (Liu et al., 2022)
Pseudo-Numerical Methods for Diffusion Models. Treats the reverse as a differential equation and applies a **pseudo-linear multi-step method** (similar to Adams-Bashforth). Uses previous predictions to improve each step, achieving faster convergence than DDIM.

### DPM-Solver++ (Lu et al., 2022)
A **2nd-order ODE solver** specifically designed for diffusion ODEs. Analytically computes the linear part of the ODE exactly, and uses numerical methods for the nonlinear part. Achieves DDIM-quality results in 15–25 steps — the best quality/speed tradeoff available.

### Euler / Euler-A
Euler: 1st-order ODE solver (simplest method, analogous to Euler's method for ODEs).  
Euler Ancestral (Euler-A): adds stochasticity at each step, giving more varied outputs. Not fully deterministic — same seed gives different results across runs with different step counts.

---

## 9. LoRA — Low-Rank Adaptation

### Motivation
Full fine-tuning of the UNet (~860M parameters) requires:
- Parameters in fp32: ~3.4 GB
- Adam optimiser states: ~6.8 GB
- Gradients: ~3.4 GB
- Total: **>13 GB** — exceeds typical GPU budgets when combined with VAE and text encoder

### Method
LoRA (Hu et al., 2021) adds a low-rank decomposition of the weight update to frozen layers:

$$W' = W + \Delta W = W + \alpha \cdot BA$$

where $B \in \mathbb{R}^{d \times r}$ and $A \in \mathbb{R}^{r \times k}$, with rank $r \ll \min(d, k)$.

- $A$ is initialised randomly (Kaiming uniform); $B$ is initialised to zero — so $\Delta W = 0$ at training start
- Only $A$ and $B$ receive gradients; $W$ is frozen
- $\alpha$ is a scaling hyperparameter, often set to $r$ or $2r$

### Parameter Reduction

For a single attention projection ($d = k = 768$, $r = 4$):
- Full fine-tune: $768^2 = 589{,}824$ parameters
- LoRA: $768 \times 4 + 4 \times 768 = 6{,}144$ parameters — **96% fewer**

Across the full UNet with all attention projections, LoRA trains roughly **1% of total parameters**.

### Why Attention Layers?

LoRA is applied to the attention weight matrices $W_Q, W_K, W_V, W_O$ because:
1. They mediate how text conditioning influences image generation (cross-attention)
2. They capture the "style" and "content" routing in self-attention
3. Convolutional weights capture low-level spatial patterns that generalise across domains

Fine-tuning attention = changing *how* the model interprets and routes information, without disrupting the low-level feature detectors in the conv layers.

---

## 10. Prompt-to-Prompt Editing

Hertz et al. (2022) showed that cross-attention maps are the key mechanism controlling spatial layout. Their key findings:

1. **Spatial structure is determined early** in the denoising process
2. **Attention maps** (not just the noise prediction) encode where each concept is placed
3. By injecting attention maps from a source generation into a target generation, the layout is preserved while the concept changes

The algorithm:
1. Generate source image from prompt $P$, storing attention maps $\{A_t^{(l)}\}$ at every layer $l$ and timestep $t$
2. Generate target image from modified prompt $P'$, but at each step inject source maps for unchanged tokens

This allows edits like "red dress → blue dress" while preserving the model's pose, lighting, and composition decisions.

---

## Summary: The Four Notebooks

| Notebook | Core Technique | What It Demonstrates |
|----------|---------------|----------------------|
| 00 — Base Inference | Standard pipeline | Latent diffusion basics; VAE compression; prompt sensitivity |
| 01 — Schedulers | ODE/SDE solvers | How reverse-process approximation affects quality and speed |
| 02 — Attention Maps | Hook-based introspection | Text-to-image spatial routing via cross-attention |
| 03 — LoRA Fine-tuning | Low-rank adaptation | Efficient domain adaptation with minimal parameters |
