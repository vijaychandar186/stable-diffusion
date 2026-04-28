# Notebook 2: Attention Map Visualisation — Documentation

**File:** `notebooks/02-attention-maps.ipynb`  
**Prerequisites:** Notebooks 00 and 01  
**Runtime:** ~15 min on Colab T4

---

## Purpose

Opens the "black box" of the UNet by intercepting its cross-attention weights at every layer. This reveals **which spatial image regions each text token influences** — essentially reading the model's internal "attention" to understand how text conditioning controls image generation.

---

## Background Theory

### Self-Attention vs Cross-Attention

The UNet contains two types of attention:

**Self-attention** (`attn1`): image features attend to other image features.
$$\text{SA}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d}}\right)V, \quad Q=K=V=W \cdot z_{\text{spatial}}$$

This allows spatial positions to communicate with each other, enabling coherent global structure. *Not visualised in this notebook.*

**Cross-attention** (`attn2`): image features attend to text token embeddings.
$$\text{CA}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d}}\right)V$$
where $Q = W_Q z_{\text{spatial}}$, and $K = W_K c,\; V = W_V c$ (from CLIP embeddings).

This is the **conditioning mechanism** — it's how text controls image generation. The cross-attention matrix $A \in \mathbb{R}^{(h \cdot w) \times 77}$ tells us: for each spatial position $i$, how much does it attend to each of the 77 text tokens.

### What Attention Maps Reveal

Taking column $j$ of $A$ — the attention over all spatial positions for token $j$ — gives a 1D vector of length $h \cdot w$. Reshaping this into $h \times w$ and upsampling to 512×512 gives a **spatial heatmap** for token $j$: bright regions are where that token's concept most strongly influenced the image.

**Why this is meaningful:**
- The token `dress` should highlight the dress region
- The token `model` should highlight the figure
- The token `studio` should diffuse across the background
- Style tokens like `photorealistic` often produce diffuse, globally-spread attention

This isn't just visualisation for its own sake — it reveals the model's "semantic segmentation" ability. The model learns to associate words with spatial regions without any explicit segmentation supervision.

### Multi-Resolution Attention

SD-1.5's UNet has cross-attention at four spatial resolutions:

| Resolution | Spatial positions | What it encodes |
|------------|-------------------|-----------------|
| 8×8 | 64 | Global composition, scene structure |
| 16×16 | 256 | Object placement and rough shape |
| 32×32 | 1,024 | Shape boundaries, colour regions |
| 64×64 | 4,096 | Fine texture, edges, detail |

Low-resolution attention is coarser but captures global layout. High-resolution attention is sharper but more localised. Averaging across resolutions gives a balanced view.

### Prompt-to-Prompt (Hertz et al., 2022)

The key insight: **layout is encoded in attention maps, not just the noise prediction**. If you inject attention maps from one generation into another, the spatial structure is preserved even when the prompt changes.

This allows:
- `"red dress" → "blue dress"` while keeping the model's pose and framing
- `"sunset" → "sunrise"` while keeping composition
- Any single-word edit that preserves layout

The mechanism works because attention maps determine where each concept is rendered. By swapping the map for the edited token, you redirect where the new concept is drawn — without changing where the unedited concepts are drawn.

---

## Implementation: Custom Attention Processor

### Why Processors?

The diffusers library uses a **processor** pattern for attention: each `Attention` module delegates its computation to a callable `processor`. The default `AttnProcessor2_0` uses PyTorch 2.0's fused `scaled_dot_product_attention`, which is fast but doesn't expose intermediate attention weights.

We replace each cross-attention processor with `CrossAttentionStoreProcessor`, which:
1. Computes attention weights manually (without fusion)
2. Stores them
3. Continues the forward pass normally

### The Processor Implementation

```python
class CrossAttentionStoreProcessor:
    def __call__(self, attn, hidden_states, encoder_hidden_states=None, ...):
        is_cross = encoder_hidden_states is not None

        query = attn.to_q(hidden_states)           # [B, hw, d]
        key   = attn.to_k(encoder_hidden_states)   # [B, 77, d]
        value = attn.to_v(encoder_hidden_states)   # [B, 77, d]

        # Manual softmax attention (exposes weights)
        attn_weight = softmax(query @ key.T / sqrt(d))  # [B, heads, hw, 77]

        if is_cross:
            avg = attn_weight.mean(dim=1)      # average over heads: [B, hw, 77]
            cond = avg[B//2:]                  # CFG doubles batch; take conditional half
            store.store(layer_name, cond)

        return attn_weight @ value             # continue normally
```

**Averaging over heads:** The UNet has 8 attention heads. Each head learns a different "subspace" relationship between image and text. Averaging over heads gives a summary attention map that represents the net effect.

**CFG and batch size:** When CFG is active, the pipeline runs with a batch of 2: `[unconditional, conditional]`. We only store the conditional half (index `B//2:`) because that's the text-driven attention.

### Registering Processors

```python
processors = {}
for name, module in unet.named_modules():
    if name.endswith("attn2") and hasattr(module, "to_q"):
        processors[f"{name}.processor"] = CrossAttentionStoreProcessor(store, name)
unet.set_attn_processor(processors)
```

This non-invasively replaces only the cross-attention processors, leaving self-attention unchanged. The naming convention `attn2` vs `attn1` is from the diffusers UNet implementation.

---

## Experiments

### Experiment 1: Per-Token Attention Maps

**Setup:** A descriptive fashion prompt, DDIM 30 steps. For each content token:
- Collect all 16×16 cross-attention maps (averaged over timesteps)
- Reshape 256-element vector to 16×16
- Bilinearly upsample to 512×512
- Display as heatmap and as overlay on the generated image

**Expected findings:**
- **Object tokens** (`dress`, `model`): tight, localised attention in the corresponding image region
- **Attribute tokens** (`red`, `white`, `elegant`): spread across the object they modify
- **Setting tokens** (`studio`, `background`): diffuse attention in the background region
- **Quality tokens** (`photorealistic`, `professional`): near-uniform global attention — these affect the whole image

**Why average over timesteps?** At each timestep, the attention maps differ — early steps set global structure, later steps refine detail. Averaging gives a "typical" map that summarises which tokens mattered throughout generation.

### Experiment 2: Multi-Resolution Analysis

**Setup:** Pick a single important token (e.g. `dress`) and compare its attention at 8×8, 16×16, 32×32, 64×64.

**Expected findings:**
- **8×8**: Very blurry 8-pixel map. Low resolution captures only rough location (which quadrant of the image)
- **16×16**: Cleaner blob in the correct region
- **32×32**: Sharper boundary; can distinguish dress from background
- **64×64**: Fine-grained map; follows dress silhouette closely

This demonstrates the hierarchical nature of the UNet: each resolution captures the concept at a different level of abstraction, and together they determine the full spatial layout.

### Experiment 3: Prompt Editing Comparison

**Setup:** Generate source (`red dress`) and target (`blue evening gown`) with the same seed. Compare:
- The generated images side-by-side
- The attention maps for the colour token in each

**Expected findings:**
- Both images have similar pose and composition (same seed → same noise trajectory)
- The colour attention maps overlap spatially — `red` and `blue` attend to the same dress region
- The shape attention maps differ — `dress` and `gown` have slightly different spatial extents
- This shows that single-word edits with the same seed are layout-preserving

**Connection to Prompt-to-Prompt:** The full P2P algorithm explicitly injects source attention maps into the target generation. The simplified version here (same seed, compare maps) verifies that the attention maps do encode the spatial information that P2P relies on.

---

## Technical Notes

### Memory Considerations

Storing attention maps for every layer and every timestep uses significant memory:
- ~16 cross-attention layers
- 30 timesteps
- Each map: 1 × 256 × 77 = ~20K fp32 values = 78 KB
- Total: ~37 MB

For 50 steps, this doubles. For 64×64 maps: 1 × 4096 × 77 = 315K values per layer per step → ~2 GB total. This is why we average over timesteps before storing (the `get_averaged()` method).

### Limitations

1. Averaging over timesteps loses temporal information — early-step maps (layout) and late-step maps (detail) are mixed
2. Averaging over heads loses head-specific information — some heads may specialise in position, others in semantics
3. The 16×16 resolution is a compromise — 8×8 is too coarse, 64×64 uses too much memory when stored per-step

---

## Key Takeaways

1. Cross-attention is the mechanism by which text tokens control specific spatial regions of the image
2. Object/concept tokens produce localised attention; style/quality tokens produce diffuse attention
3. Each UNet resolution captures the same concept at a different scale of abstraction
4. Same-seed generations with edited prompts have overlapping attention maps → layout is preserved by the noise, not the text
5. You can probe any neural network layer non-invasively by replacing its computation with a wrapper that stores intermediate values

---

## Connection to Other Notebooks

- **Notebook 01** established that DDIM is deterministic — this notebook relies on that for reproducible attention map extraction
- **Notebook 03** applies LoRA to the same cross-attention weight matrices ($W_Q, W_K, W_V, W_O$) that we're visualising here — LoRA shifts how these maps look after fine-tuning
