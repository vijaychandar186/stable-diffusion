# Notebook 05: CLIP Embedding Space Exploration

## What This Notebook Does

Probes the text encoder that drives Stable Diffusion — CLIP's text model — by directly manipulating
the 768-dimensional embedding vectors it produces. Shows that CLIP's space is structured, clustered by
semantic category, and approximately linear.

**Experiments:**
1. PCA and t-SNE of 32 prompts across 4 semantic groups
2. Cosine similarity heatmap between 12 prompt pairs
3. Prompt arithmetic — construct new embeddings by adding and subtracting concept vectors
4. Prompt interpolation — blend two embeddings and generate images at each alpha

---

## Theory: CLIP

### Contrastive Pretraining

CLIP (Radford et al., 2021) is trained on 400 million image–text pairs from the web with a
**contrastive objective**: given a batch of $N$ image–text pairs, maximise the cosine similarity of the
$N$ matched pairs while minimising similarity of all $N^2 - N$ mismatched pairs.

The loss for a batch is symmetric cross-entropy over the similarity matrix:

$$\mathcal{L} = -\frac{1}{2N} \sum_{i=1}^{N} \left[\log \frac{e^{s_{ii}/\tau}}{\sum_j e^{s_{ij}/\tau}} + \log \frac{e^{s_{ii}/\tau}}{\sum_j e^{s_{ji}/\tau}}\right]$$

where $s_{ij} = \langle f_\text{img}(x_i),\, f_\text{txt}(t_j) \rangle$ and $\tau$ is a learned temperature.

The result: semantically related concepts are pulled to nearby regions of the joint embedding space.

### SD Uses Only the Text Encoder

Stable Diffusion loads `CLIPTextModel` — the transformer text encoder half of CLIP — and discards the
image encoder. The UNet cross-attention layers receive the text encoder's outputs as keys and values.

### Token Embeddings vs Sentence Embeddings

The CLIP text encoder outputs **77 × 768** — one vector per token position (padded to max length 77).
This full sequence is what the UNet's cross-attention consumes at every denoising step.

For analysis and visualisation, we mean-pool across the token dimension:

$$\bar{c} = \frac{1}{77} \sum_{i=1}^{77} c_i \in \mathbb{R}^{768}$$

This **sentence embedding** is lossy (loses positional token information) but useful for geometry analysis.

---

## Why the Embedding Space Is Approximately Linear

CLIP's contrastive objective is a **linear** similarity objective: it enforces cosine similarity (a dot product after normalisation). This creates pressure for the encoder to represent semantic differences as
additive offsets in the embedding space.

The intuition (analogous to Word2Vec):

$$\text{embed}(\text{"blue dress"}) \approx \text{embed}(\text{"red dress"}) - \text{embed}(\text{"red"}) + \text{embed}(\text{"blue"})$$

This holds approximately because "colour" is a roughly separable semantic axis — the embedding for
"red dress" can be decomposed into a "dress" direction plus a "red" direction. Subtracting the "red"
direction and adding "blue" replaces the colour component while leaving the garment component unchanged.

---

## Experiment 1: PCA and t-SNE Clustering

**Setup:** 32 prompts across 4 groups: Colours, Garments, Styles, Settings.
Each prompt is encoded to its 768-dim sentence embedding.

**PCA:** Projects to 2D by finding the two axes of maximum variance across all 32 embeddings.
If groups cluster along these axes, it means CLIP separates semantic categories as large-scale directions.

**t-SNE:** Non-linear dimensionality reduction that preserves local neighbourhood structure.
It places nearby embeddings (high cosine similarity) close together in 2D, revealing cluster topology
that PCA's linear projection may miss.

**Expected finding:** Colour prompts cluster together; style prompts (artistic media) form their own
cluster; settings cluster separately. This confirms CLIP encodes semantic category as geometric proximity.

---

## Experiment 2: Cosine Similarity Heatmap

Cosine similarity between two embeddings:

$$\cos(a, b) = \frac{a \cdot b}{\|a\|\, \|b\|} \in [-1, 1]$$

CLIP embeddings typically have high baseline similarity (~0.7–0.9 even for unrelated prompts) because all
prompts share the same language structure and vocabulary. The **relative** differences are what matter:
"red dress" and "blue dress" are more similar to each other than either is to "Paris street."

The heatmap uses `vmin=0.7` to show variation within the high-similarity regime.

**Expected pattern:**
- Colour prompts (`red dress`, `blue dress`, `green dress`) have high mutual similarity
- Style prompts (`photorealistic`, `oil painting`, `watercolour`) are self-similar
- Cross-group pairs (e.g. `red dress` vs `beach`) show lower similarity than within-group pairs

---

## Experiment 3: Prompt Arithmetic

**Formula:**

$$e_\text{result} = e_A - e_B + e_C$$

This constructs a new embedding without ever writing the target prompt. The resulting embedding tensor
is passed directly to the pipeline via `prompt_embeds`.

**Example pairs tested:**

| Operation | Expected result |
|-----------|----------------|
| `"red dress" - "red" + "blue"` | Blue dress without writing "blue dress" |
| `"studio photography" - "studio" + "outdoor natural light"` | Outdoor photo without rewriting |

**Caveats:**
- Arithmetic works best when the swapped concept is a single, distinct semantic axis
- It fails for complex compositional changes where the concepts are entangled
- Results vary by seed; the arithmetic shifts the embedding direction but the UNet's denoising adds stochasticity

**How it's passed to the pipeline:**

```python
# Arithmetic happens on the full (1, 77, 768) sequence — not the pooled sentence embedding
result_embed = emb_A - emb_B + emb_C   # shape: (1, 77, 768)

output = pipe(
    prompt_embeds=result_embed,
    negative_prompt_embeds=uncond_embed,   # empty string encoding
    num_inference_steps=25,
    guidance_scale=7.5,
)
```

The UNet cross-attention receives the arithmetically-constructed 77×768 sequence exactly as if it were
a normal tokenised prompt.

---

## Experiment 4: Prompt Interpolation

Linear interpolation between two prompt embeddings:

$$e_\alpha = (1 - \alpha)\, e_A + \alpha\, e_B, \quad \alpha \in [0, 1]$$

At each $\alpha$ an image is generated from the same seed. The result is a smooth semantic transition:
the first image looks like prompt A, the last like prompt B, with gradual blending in between.

**Comparison to latent-space interpolation (Notebook 06):**
- Prompt interpolation walks a path through the **conditioning** space; the noise is fixed (same seed)
- Latent interpolation walks through the **noise** space; the prompt is fixed
- Prompt interpolation changes what the model is trying to generate; latent interpolation changes where it starts

**Why simple LERP works here (vs. needing SLERP):**
CLIP embeddings are dense, partially correlated vectors — not close to orthogonal Gaussians. The norm
shrinkage from LERP is modest, and more importantly the absolute norm matters less because the UNet's
cross-attention normalises by softmax internally. Semantic meaning is carried by direction, not magnitude,
so linear interpolation of CLIP embeddings is adequate.

---

## Implementation Notes

```python
# Encode to full token sequence (1, 77, 768) — preserve positional structure
def encode_full(prompt: str) -> torch.Tensor:
    tokens = tokenizer([prompt], padding="max_length", max_length=77,
                       truncation=True, return_tensors="pt").input_ids.to("cuda")
    with torch.no_grad():
        return text_encoder(tokens)[0]   # (1, 77, 768)

# Encode to pooled sentence embedding (1, 768) — for geometry analysis only
def encode_sentence(prompt: str) -> torch.Tensor:
    return encode_full(prompt).mean(dim=1)   # (1, 768)
```

The full (77, 768) form must be used whenever passing to the pipeline. The pooled (768,) form is for
cosine similarity and PCA/t-SNE only.

---

## Key Papers

- **CLIP**: Radford et al., "Learning Transferable Visual Models From Natural Language Supervision" (ICML 2021)
- **Word2Vec analogy**: Mikolov et al., "Distributed Representations of Words" (NeurIPS 2013) — origin of embedding arithmetic
- **Prompt-to-Prompt**: Hertz et al., "Prompt-to-Prompt Image Editing with Cross Attention Control" (ICLR 2023) — extends prompt arithmetic to image editing with attention control
