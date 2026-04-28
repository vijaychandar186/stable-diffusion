# Notebook 06: Latent Space Interpolation

## What This Notebook Does

Explores the geometry of Stable Diffusion's latent space by interpolating between noise vectors and VAE
latents. Demonstrates that the latent space is smooth, structured, and navigable — and shows why spherical
interpolation (SLERP) is mathematically superior to linear interpolation (LERP) in high dimensions.

**Experiments:**
1. LERP vs SLERP norm comparison — analytic warm-up
2. Noise-space interpolation — walk between two generation seeds
3. VAE latent interpolation — deterministic blending of two encoded images
4. 2D seed grid — bilinear SLERP across four corners

---

## Theory: LERP vs SLERP

### The Geometry Problem with LERP

Standard linear interpolation between two vectors:

$$z_\alpha = (1 - \alpha)\, z_1 + \alpha\, z_2$$

For vectors sampled from an isotropic Gaussian $z_1, z_2 \sim \mathcal{N}(0, I_d)$, the squared norm
of the midpoint ($\alpha = 0.5$) is:

$$\|z_{0.5}\|^2 = \frac{1}{4}\|z_1\|^2 + \frac{1}{4}\|z_2\|^2 + \frac{1}{2} z_1 \cdot z_2$$

In high dimensions, two independent Gaussian vectors are nearly orthogonal with high probability:

$$z_1 \cdot z_2 \approx 0 \quad \text{for } d \gg 1 \quad (\text{Johnson–Lindenstrauss})$$

Therefore:

$$\|z_{0.5}\|^2 \approx \frac{1}{4}\|z_1\|^2 + \frac{1}{4}\|z_2\|^2 \approx \frac{1}{2}\|z\|^2$$
$$\|z_{0.5}\| \approx \frac{1}{\sqrt{2}}\|z\| \approx 0.707 \|z\|$$

The LERP midpoint has only ~70.7% of the endpoint norm. For diffusion models, this means:

- Endpoints $z_1, z_2$ lie in the **typical set** of $\mathcal{N}(0, I_d)$ — the shell where $\|z\| \approx \sqrt{d}$
- The LERP midpoint lies **inside** the typical set — it has lower energy than a properly sampled noise vector
- The denoising network $\epsilon_\theta$ was trained assuming inputs from the typical set; lower-norm inputs decode to blurry, low-contrast images

### The Typical Set

For a $d$-dimensional Gaussian, almost all probability mass lies in a thin shell of radius $\sqrt{d}$
(the typical set). For SD latents: $d = 4 \times 64 \times 64 = 16384$, so $\|z\| \approx 128$.

The LERP midpoint has $\|z_{0.5}\| \approx 90.5$ — it is 28% below the typical shell.

### SLERP: Geodesic on the Sphere

Spherical linear interpolation follows the great-circle arc between $z_1$ and $z_2$ on the unit sphere,
then rescales to preserve the norm:

$$z_\alpha = \frac{\sin((1-\alpha)\,\Omega)}{\sin\,\Omega}\, z_1 + \frac{\sin(\alpha\,\Omega)}{\sin\,\Omega}\, z_2$$

where $\Omega = \arccos\!\left(\dfrac{z_1 \cdot z_2}{\|z_1\|\,\|z_2\|}\right)$ is the angle between the vectors.

**Norm preservation:** $\|z_\alpha\| = \|z_1\| = \|z_2\|$ for all $\alpha$ (when $\|z_1\| = \|z_2\|$).
Every interpolated latent stays on the typical-set shell — no blurriness.

**Degenerate case:** When $\Omega < \epsilon$ (nearly identical vectors), SLERP is numerically unstable
(division by $\sin\Omega \approx 0$). Fall back to LERP in this case.

---

## Implementation

```python
def slerp(z1: torch.Tensor, z2: torch.Tensor, alpha: float) -> torch.Tensor:
    z1_flat = z1.reshape(-1).float()
    z2_flat = z2.reshape(-1).float()
    dot = (z1_flat / z1_flat.norm()) @ (z2_flat / z2_flat.norm())
    dot = dot.clamp(-1, 1)          # numerical safety: arccos is defined on [-1, 1]
    omega = torch.acos(dot)
    if omega.abs() < 1e-6:          # nearly identical vectors — avoid divide-by-zero
        return (1 - alpha) * z1 + alpha * z2
    coef1 = torch.sin((1 - alpha) * omega) / torch.sin(omega)
    coef2 = torch.sin(alpha * omega) / torch.sin(omega)
    return (coef1 * z1_flat + coef2 * z2_flat).reshape(z1.shape).to(z1.dtype)
```

Note: computation is done in `float32` even for fp16 inputs to avoid precision loss in `arccos`.
The result is cast back to the original dtype.

---

## Experiment 1: Norm Comparison

**Setup:** Two random 16384-dim vectors (matching SD latent size). LERP and SLERP at 50 alpha values.

**Expected result:**
- LERP norm: parabola-shaped, peaks at endpoints (~128), dips to ~90 at alpha=0.5
- SLERP norm: flat line at the endpoint norm throughout

This is the geometric proof that SLERP is correct for diffusion model latents.

---

## Experiment 2: Noise-Space Interpolation

**Setup:** Two random noise latents $z_A, z_B$ (different seeds). Same prompt. Generate from each
interpolated latent with LERP and SLERP.

```python
# Sample endpoints from two seeds
z_a = torch.randn(latent_shape, generator=Generator().manual_seed(42))
z_b = torch.randn(latent_shape, generator=Generator().manual_seed(99))

# Interpolate at each alpha
z_interp = slerp(z_a, z_b, alpha)

# Scale by init_noise_sigma before passing to pipeline
image = pipe(..., latents=z_interp * pipe.scheduler.init_noise_sigma)
```

**Why scale by `init_noise_sigma`?** DDIM expects the initial latent to have the standard deviation of
the highest-noise timestep. For DDIM this is 1.0, but for some schedulers (PNDM, LMS) it differs.
Multiplying by `init_noise_sigma` ensures the latent is on the right scale.

**Expected observations:**
- SLERP midpoint ($\alpha=0.5$): coherent image blending features of both seeds
- LERP midpoint: visibly blurrier, lower contrast — norm collapse effect
- Endpoints ($\alpha=0, 1$): identical between LERP and SLERP (both recover $z_A$ or $z_B$)

---

## Experiment 3: VAE Latent Interpolation

**Setup:** Generate two images, encode them to VAE latents, SLERP between latents, decode.

```python
def img_to_latent(img):
    t = to_tensor(img).unsqueeze(0).to("cuda", dtype=torch.float16)
    with torch.no_grad():
        return pipe.vae.encode(t).latent_dist.mean * pipe.vae.config.scaling_factor

def latent_to_img(z):
    z = z / pipe.vae.config.scaling_factor
    with torch.no_grad():
        decoded = pipe.vae.decode(z).sample
    decoded = (decoded / 2 + 0.5).clamp(0, 1)
    return Image.fromarray((decoded[0].cpu().permute(1, 2, 0).float().numpy() * 255).astype(np.uint8))
```

This is **deterministic** — no UNet involved, no randomness. The VAE encoder maps images to a continuous
4×64×64 latent space, and the decoder maps back. Intermediate latents decode coherently because the VAE
is trained with a KL regularisation term that enforces a smooth, continuous latent space:

$$\mathcal{L}_\text{VAE} = \mathcal{L}_\text{recon} + \beta\, \text{KL}(q(z|x) \,\|\, \mathcal{N}(0,I))$$

The KL term prevents holes or discontinuities in the latent space — any point between two valid encodings
is also a valid latent.

**Contrast with noise-space interpolation:**
- Noise-space: interpolates where denoising starts; the UNet generates the semantics
- VAE-space: interpolates the encoded semantics directly; the UNet is not used

---

## Experiment 4: 2D Seed Grid (Bilinear SLERP)

Four seeds at the corners of a grid. For each grid point $(u, v) \in [0,1]^2$:

1. SLERP across the top edge: $z_\text{top}(u) = \text{SLERP}(z_\text{TL}, z_\text{TR}, u)$
2. SLERP across the bottom edge: $z_\text{bot}(u) = \text{SLERP}(z_\text{BL}, z_\text{BR}, u)$
3. SLERP between top and bottom: $z(u,v) = \text{SLERP}(z_\text{top}(u), z_\text{bot}(u), v)$

This traces a 2D manifold through noise space. The 4×4 grid (16 images) shows:
- Smooth horizontal and vertical transitions
- No discontinuities or mode collapse at interior points
- The latent space is locally linear — "between" four seeds is a coherent image

This is evidence for the **manifold hypothesis** in diffusion model latent spaces: image-generating
latents lie on a low-dimensional smooth manifold embedded in the high-dimensional noise space.

---

## Summary of Findings

| Experiment | Finding | Explanation |
|-----------|---------|-------------|
| Norm plot | LERP dips ~30% at midpoint; SLERP flat | High-dim Gaussians are near-orthogonal |
| Noise-space | SLERP midpoints are sharper | Correct norm → typical-set latent → well-formed image |
| VAE latents | Smooth blending between two images | KL regularisation enforces continuous latent space |
| Seed grid | No discontinuities in 4×4 grid | Latent manifold is smooth and locally linear |

---

## Relationship to Other Notebooks

| Notebook | Connection |
|----------|-----------|
| 00-base-inference | Noise latents ($z_T$) are what this notebook interpolates between |
| 04-image-to-image | VAE encode/decode used identically; SDEdit partially corrupts $z_0$, this notebook navigates between $z_0$s |
| 05-clip-embeddings | Prompt interpolation walks through conditioning space; this notebook walks through noise space — orthogonal controls |

---

## Key Papers

- **DDPM**: Ho et al., "Denoising Diffusion Probabilistic Models" (NeurIPS 2020)
- **Latent Diffusion**: Rombach et al., "High-Resolution Image Synthesis with Latent Diffusion Models" (CVPR 2022)
- **SLERP**: Shoemake, "Animating Rotation with Quaternion Curves" (SIGGRAPH 1985) — original SLERP derivation
- **Gaussian Typical Set**: Cover & Thomas, "Elements of Information Theory" — high-dim Gaussian geometry
