# Notebook 1: Scheduler Comparison — Documentation

**File:** `notebooks/01-scheduler-comparison.ipynb`  
**Prerequisites:** Notebook 00 (pipeline setup)  
**Runtime:** ~25–35 min on Colab T4 (all experiments)

---

## Purpose

Demonstrates that the **choice of reverse-diffusion algorithm** significantly affects output quality, inference speed, and stochasticity — even when the model weights are identical. Schedulers are the ODE/SDE solvers for diffusion; different solvers have different accuracy, stability, and step-count requirements.

---

## Background Theory

### The Reverse SDE

The forward diffusion process can be written as a stochastic differential equation (SDE):

$$dx = -\frac{\beta(t)}{2} x\, dt + \sqrt{\beta(t)}\, dW$$

where $dW$ is a Wiener process. By Anderson's theorem (1982), the reverse SDE exists and has the form:

$$dx = \left[-\frac{\beta(t)}{2} x - \beta(t)\nabla_x \log p_t(x)\right] dt + \sqrt{\beta(t)}\, d\bar{W}$$

The term $\nabla_x \log p_t(x)$ is the **score function** — the gradient of the log data density. The trained noise predictor $\epsilon_\theta$ is a scaled version of the score:

$$\nabla_x \log p_t(x) \approx -\frac{\epsilon_\theta(x_t, t)}{\sqrt{1 - \bar{\alpha}_t}}$$

Different schedulers make different numerical approximations to solve this reverse SDE (or its corresponding ODE).

### The Probability Flow ODE

Song et al. (2020) showed that there is a corresponding **deterministic ODE** with the same marginal distributions:

$$\frac{dx}{dt} = -\frac{\beta(t)}{2}\left[x + \nabla_x \log p_t(x)\right]$$

Solving this ODE gives the same distribution of final samples as the SDE, but without stochasticity. DDIM, PNDM, and DPM-Solver++ all solve this ODE with different numerical methods.

---

## Schedulers Explained

### DDPM (Baseline)

Ho et al. (2020). Directly models the stochastic Markov chain. At each step:

$$x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\!\left(x_t - \frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\hat{\epsilon}\right) + \sigma_t \xi$$

where $\xi \sim \mathcal{N}(0, I)$ is fresh noise at each step. Requires all 1000 steps for quality results. **Not used in practice** for inference — too slow. Included as a baseline reference.

### DDIM (Denoising Diffusion Implicit Models)

Song et al. (2020). Derives a non-Markovian process with the same forward marginals but a deterministic reverse:

$$x_{t-1} = \sqrt{\bar{\alpha}_{t-1}}\underbrace{\frac{x_t - \sqrt{1-\bar{\alpha}_t}\,\hat{\epsilon}}{\sqrt{\bar{\alpha}_t}}}_{\text{predicted } \hat{x}_0} + \sqrt{1-\bar{\alpha}_{t-1}}\,\hat{\epsilon}$$

**Key properties:**
- Fully deterministic: same seed → same output regardless of step count
- Can skip timesteps: 25 steps produces near-identical results to 1000
- Errors from skipping are small because the ODE is smooth

### PNDM (Pseudo-Numerical Methods for Diffusion Models)

Liu et al. (2022). Treats diffusion sampling as solving a differential equation and applies an **Adams-Bashforth** style multi-step method. Uses the predicted noise from the previous 4 steps to improve the current estimate:

$$\hat{x}_t = \text{PLMS}(\hat{\epsilon}_{t}, \hat{\epsilon}_{t+s}, \hat{\epsilon}_{t+2s}, \hat{\epsilon}_{t+3s})$$

**Key properties:**
- Faster convergence than DDIM at the same step count
- Requires a warm-up period (first few steps use DDIM)
- The default scheduler in diffusers for SD-1.5

### DPM-Solver++ (Lu et al., 2022)

Analytically solves the **linear part** of the diffusion ODE exactly, and uses a 2nd-order numerical method for the nonlinear (data-dependent) part. The key insight is that diffusion ODEs have a special structure that makes the linear part tractable:

$$x(t) = \frac{\alpha_t}{\alpha_s} x(s) - \alpha_t \int_{\lambda_s}^{\lambda_t} e^{-\lambda} \hat{\epsilon}(x_\lambda, \lambda)\, d\lambda$$

where $\lambda = \log(\alpha/\sigma)$ is the log-SNR. The 2nd-order multistep variant achieves this by:
1. Predicting $\hat{x}_0$ at the current step
2. Using the previous prediction to improve the current one (multistep correction)

**Key properties:**
- Best quality per step of all common schedulers
- 15–20 steps = competitive with DDIM at 50 steps
- Now the recommended scheduler for production use

### Euler and Euler-A

**Euler**: The simplest 1st-order ODE solver applied to the probability flow ODE. One function evaluation per step. Converges, but requires more steps than DPM-Solver++.

**Euler Ancestral (Euler-A)**: Adds stochasticity by injecting Gaussian noise at each step (similar to DDPM's $\sigma_t \xi$ term). The noise injection means:
- Outputs are stochastic: same seed gives slightly different results with different step counts
- Can explore more of the distribution — useful for creative variety
- **Not deterministic**: seed is not fully reproducible across different step counts

---

## Experiments

### Experiment 1: Scheduler Quality Comparison

**Setup:** Same prompt, same seed, same step count (25), only scheduler varies.

**What to look for:**
- DPM-Solver++ and PNDM tend to produce sharper, more detailed images at 25 steps
- Euler-A may differ noticeably from the others (stochastic)
- DDIM and Euler are often similar (both 1st-order deterministic methods)
- Timing differences reflect different per-step costs (PNDM needs multiple predictions)

**Why the same seed matters:** With deterministic schedulers (DDIM, PNDM, DPM-Solver++, Euler), the same seed always produces the same latent starting point. This lets us attribute differences in the final image entirely to the scheduler.

### Experiment 2: Step Count Ablation

**Setup:** DDIM vs DPM-Solver++ at 5, 10, 20, 30, 50 steps.

**Expected pattern:**
- At 5 steps: both schedulers produce blurry, incoherent results — too few steps for the ODE to converge
- At 10 steps: DPM-Solver++ noticeably better than DDIM — the 2nd-order method uses information more efficiently
- At 20–25 steps: both produce high-quality results; DPM-Solver++ still slightly ahead
- At 50 steps: diminishing returns; both schedulers converge to similar quality

**Practical implication:** DPM-Solver++ at 20 steps is the sweet spot. DDIM at 50 steps achieves similar quality but costs 2.5× more compute.

### Experiment 3: CFG Scale Sweep

**Setup:** DDIM, 25 steps, CFG scale varied from 1 to 20.

The CFG formula:

$$\hat{\epsilon} = \epsilon_\theta(z_t, \varnothing) + s \cdot [\epsilon_\theta(z_t, c) - \epsilon_\theta(z_t, \varnothing)]$$

At scale $s$:
- **$s = 1$**: Pure conditional generation. Equivalent to ignoring the unconditional branch. Images are somewhat blurry/generic.
- **$s = 3{-}5$**: Loose adherence. More diverse, less prompt-specific.
- **$s = 7.5$**: Standard. Good balance of diversity and prompt adherence.
- **$s = 12{-}15$**: Tight adherence. More saturated colours, more literal interpretation of prompt.
- **$s > 15$**: Over-saturation. The amplified difference pushes activations out of the training distribution, producing artefacts (oversaturated colours, distorted features).

### Experiment 4: Denoising Trajectory

**Setup:** Decode the latent at intermediate steps during DDIM sampling.

The callback mechanism captures latents at specific steps:

```python
def capture_callback(pipe, step, timestep, callback_kwargs):
    if step in CAPTURE_AT:
        img = decode_latent(callback_kwargs["latents"].clone())
        trajectory.append((step, img))
    return callback_kwargs
```

**What the trajectory reveals:**
- **Steps 0–10**: The latent looks like noise; decoding it gives incoherent colour blobs
- **Steps 10–20**: Global structure emerges — the model "decides" on composition, colour palette, and rough shapes
- **Steps 20–40**: Object boundaries sharpen; textures develop
- **Steps 40–50**: Fine details fill in — fabric texture, facial features, hair strands

This matches the theoretical expectation: the probability flow ODE starts by resolving low-frequency structure (composition, colours) and progressively adds high-frequency detail (textures, edges). The "coarse-to-fine" nature of diffusion is visible here.

---

## Key Takeaways

1. Schedulers are ODE/SDE solvers — different numerical methods for the same underlying equation
2. DPM-Solver++ is the practical best choice: highest quality per step (15–25 steps sufficient)
3. DDIM is the most principled for experiments: deterministic, well-understood step-count scaling
4. CFG scale 7–9 is a safe default; above 15 causes over-saturation
5. Coarse structure (composition, colours) is determined in the first ~20% of steps; detail fills in later

---

## Connection to Other Notebooks

- **Notebook 02** uses DDIM specifically because it's deterministic — the same seed with the same prompt gives the same attention maps every run, enabling reproducible attention map visualisation
- **Notebook 03** uses DDPM for training (the standard training scheduler) but DDIM for inference
