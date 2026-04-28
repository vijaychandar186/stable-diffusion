# Notebook 04: Image-to-Image Generation

## What This Notebook Does

Uses an existing image as the starting point for generation rather than pure Gaussian noise.
The `strength` parameter continuously trades off between "preserve the input" and "follow the new prompt."

**Experiments:**
1. Noise strength ablation — six strengths from 0.2 to 0.95 on a red→blue gown edit
2. Style transfer — apply five artistic styles to the same source image
3. Iterative refinement — chain five low-strength passes to compound small edits

---

## Theory: SDEdit

### Standard Text-to-Image Recap

Standard generation starts from pure Gaussian noise $z_T \sim \mathcal{N}(0, I)$ and runs the full $T$-step
reverse process guided by a text prompt.

### SDEdit (Meng et al., 2021)

SDEdit modifies step 1: instead of starting from $z_T$, start from a partially-noised version of a real image.

**Algorithm:**

1. **Encode** the input image $x_\text{input}$ to a VAE latent:
   $$z_0 = \mathcal{E}(x_\text{input}) \cdot s_\text{VAE}$$
   where $s_\text{VAE} = 0.18215$ is the VAE scaling factor.

2. **Add noise** up to timestep $t^*$, chosen by the `strength` parameter:
   $$t^* = \lfloor \text{strength} \times T \rfloor$$
   $$z_{t^*} = \sqrt{\bar{\alpha}_{t^*}}\, z_0 + \sqrt{1 - \bar{\alpha}_{t^*}}\, \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$$

3. **Denoise** from $z_{t^*}$ back to $z_0$ using the **new** prompt as conditioning.

4. **Decode**: $x_\text{output} = \mathcal{D}(z_0 / s_\text{VAE})$

### Why It Works

At low $t^*$, only a small amount of noise is added. The denoising pass starts near the original latent
$z_0$, so the output stays close to the input — the prompt nudges texture and colour but cannot move far.

At high $t^*$, the added noise overwhelms the original signal:
$$\sqrt{1 - \bar{\alpha}_{t^*}} \gg \sqrt{\bar{\alpha}_{t^*}} \quad \text{(noise dominates)}$$
The denoiser effectively starts from scratch and the input is ignored.

---

## The Strength Parameter

| Strength | $t^*$ / 1000 | $\sqrt{\bar{\alpha}_{t^*}}$ | Behaviour |
|----------|--------------|-----------------------------|-----------|
| 0.2 | 200 | ~0.87 | Structure preserved; subtle colour/texture shift |
| 0.35 | 350 | ~0.75 | Noticeable prompt effect; composition unchanged |
| 0.5 | 500 | ~0.56 | Clear prompt adoption; pose roughly preserved |
| 0.65 | 650 | ~0.38 | Prompt dominates; loose structural reference |
| 0.8 | 800 | ~0.22 | Heavy reinterpretation; little resemblance |
| 0.95 | 950 | ~0.07 | Near-pure generation from prompt |

$\bar{\alpha}_{t^*} = \prod_{s=1}^{t^*} (1 - \beta_s)$ is the cumulative signal retention product.
The DDIM noise schedule is designed so $\bar{\alpha}_T \approx 0$, making full-strength equivalent to
standard text-to-image.

---

## Experiment 1: Strength Ablation

**Setup:** Source image = red evening gown (generated with txt2img, seed 42).
Edit prompt = same but "blue evening gown."
DDIM, 25 steps, CFG 7.5.

**Expected observations:**
- `strength=0.2`: Gown stays mostly red; minor hue hints of blue in highlights
- `strength=0.5`: Gown is clearly blue; face and background preserved
- `strength=0.8+`: Composition shifts; background/pose may change

**Why the midpoint is the most useful:** Low strength is too conservative to change visible colour;
high strength loses the source structure. The sweet spot for content editing is typically 0.4–0.65.

---

## Experiment 2: Style Transfer

**Setup:** Same red gown source. Strength fixed at 0.60. Five target styles.

| Style | Key prompting terms | What the model changes |
|-------|--------------------|-----------------------|
| Watercolour | `watercolour painting, soft brush strokes` | Edges soften; colours bleed; paper texture |
| Oil Painting | `impressionist, thick paint strokes` | Visible brushwork; muted tones; classical feel |
| Anime | `cel shaded, vibrant colours, studio ghibli` | Simplified features; clean outlines; saturated palette |
| Pencil Sketch | `crosshatching, black and white drawing` | Colour removed; line art style |
| Cyberpunk | `neon lights, futuristic, blade runner` | Background replaced; neon colour grading |

**Why strength=0.60 for style:** Style affects global image statistics (colour palette, edge sharpness,
texture frequency) more than structure. Moderate noise levels let the style tokens redirect texture
generation while the latent structure anchors pose and composition.

Higher strength (≥0.75) produces purer style but the model may redraw the pose entirely.
Lower strength (≤0.45) preserves photo-realism and resists stylisation.

---

## Experiment 3: Iterative Refinement

**Principle:** Each pass at low strength (`0.3`) makes targeted, small edits. Chaining passes compounds them.

$$x^{(n+1)} = \text{SDEdit}(x^{(n)},\; \text{prompt}_\text{refine},\; \text{strength}=0.3)$$

After 5 passes the cumulative effect is larger than a single pass at strength 0.3, yet more controlled than
a single pass at strength 0.8 (which would randomise the composition).

**Practical use case:** Progressive concept blending in interactive editing tools.
Prompt2Prompt and InstructPix2Pix extend this idea with attention-level control.

---

## Pipeline Details

```python
from diffusers import StableDiffusionImg2ImgPipeline

pipe = StableDiffusionImg2ImgPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.float16)
output = pipe(
    prompt=EDIT_PROMPT,
    image=source_image,        # PIL Image, resized internally to 512×512
    strength=0.6,              # noise level [0, 1]
    num_inference_steps=25,    # total steps; denoising starts at step strength×25 = 15
    guidance_scale=7.5,
    generator=torch.Generator("cuda").manual_seed(42),
)
```

`num_inference_steps` refers to the full schedule length. The pipeline internally computes
`start_step = int(strength * num_inference_steps)` and begins denoising from that point,
so the actual number of UNet calls is `strength × num_inference_steps`.

---

## Relationship to Other Notebooks

| Notebook | Connection |
|----------|-----------|
| 00-base-inference | Source images are generated with the txt2img pipeline used there |
| 01-scheduler-comparison | SDEdit uses the same DDIM scheduler; the noise schedule $\bar{\alpha}_t$ is the key quantity |
| 02-attention-maps | Attention maps of the edited output show the prompt taking hold while structure anchors remain |
| 05-clip-embeddings | Prompt changes operate via CLIP embeddings; style tokens shift the embedding direction |

---

## Key Papers

- **SDEdit**: Meng et al., "SDEdit: Guided Image Synthesis and Editing with Stochastic Differential Equations" (ICLR 2022)
- **DDIM**: Song et al., "Denoising Diffusion Implicit Models" (ICLR 2021) — the scheduler used here
