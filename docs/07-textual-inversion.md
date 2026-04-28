# Notebook 07: Textual Inversion

## What This Notebook Does

Learns a new token embedding that captures the visual concept of a specific dataset — in this case,
the fashion style of `duyngtr16061999/fashion_text_to_image` — using only ~768 trainable parameters.
The learned embedding can be inserted into any prompt to condition generation on the learned concept.

**Experiments:**
1. Add `<fashion-style>` placeholder token to the tokenizer
2. Initialise the embedding from the "fashion" token as a warm start
3. Train only the placeholder embedding using the dataset (all other weights frozen)
4. Generate images with and without the learned token for qualitative comparison

---

## Theory: Textual Inversion

### Problem Statement

Standard fine-tuning (full fine-tune or LoRA, Notebook 03) modifies the model weights to make it
generate images in a new style or of a new subject. This requires hundreds of megabytes of updated weights.

**Textual Inversion** (Gal et al., 2022) takes a different approach: instead of changing the model,
find a new text token embedding $v^*$ such that prompts containing $v^*$ cause the frozen model to
generate images in the target style.

$$v^* = \arg\min_v \mathbb{E}_{z, c, \epsilon, t}\left[\|\epsilon - \epsilon_\theta(z_t,\, t,\, \tau_\theta(y_v))\|^2\right]$$

where:
- $v$ is the single new embedding vector ($\in \mathbb{R}^{768}$)
- $\tau_\theta$ is the frozen CLIP text encoder
- $y_v$ is a prompt that includes the placeholder token mapped to $v$
- $z_t$ is a noised latent of a training image
- The UNet $\epsilon_\theta$ and text encoder $\tau_\theta$ are **completely frozen**

### Why Only 768 Parameters?

The CLIP text encoder has an **embedding table** of shape `(vocab_size, 768)` — one 768-dim vector per
vocabulary token. During forward pass, each token ID is looked up in this table.

Textual Inversion adds one row to this table (the new token's embedding) and optimises only that row.
The rest of the embedding table and all transformer weights remain frozen.

**Parameter count comparison:**

| Method | Trainable params | File size |
|--------|-----------------|-----------|
| Full fine-tune | ~860M (UNet) + 123M (CLIP) | ~2 GB |
| LoRA (r=4) | ~786K | ~6 MB |
| Textual Inversion | **768** | ~3 KB |

Textual Inversion is the most parameter-efficient form of personalisation for diffusion models.

---

## Algorithm Step-by-Step

### 1. Add Placeholder Token

```python
placeholder_token = "<fashion-style>"
tokenizer.add_tokens([placeholder_token])
placeholder_id = tokenizer.convert_tokens_to_ids(placeholder_token)

# Resize the embedding table to accommodate the new token
text_encoder.resize_token_embeddings(len(tokenizer))
```

The tokenizer now maps `<fashion-style>` to a unique integer ID (not previously in the vocabulary).

### 2. Warm Start Initialisation

Initialising from a random vector would take many steps to develop useful semantics. Instead, we copy
the embedding of a semantically related token — "fashion" — as a starting point:

```python
with torch.no_grad():
    token_embeds = text_encoder.get_input_embeddings().weight
    init_id = tokenizer.encode("fashion", add_special_tokens=False)[0]
    token_embeds[placeholder_id] = token_embeds[init_id].clone()
```

Starting near a semantically relevant region of embedding space means the model immediately produces
fashion-like images from step 1 of training, rather than producing noise while the embedding wanders
toward the target.

### 3. Freeze Everything Except the Target Row

```python
# Freeze all parameters
text_encoder.requires_grad_(False)
unet.requires_grad_(False)
vae.requires_grad_(False)

# Unfreeze only the embedding layer
text_encoder.get_input_embeddings().requires_grad_(True)
```

Setting `requires_grad=True` on the entire embedding table would waste memory computing gradients for
49408 tokens. Fortunately, gradients are only non-zero for tokens that appear in the training batch.
We reinforce this by masking.

### 4. Gradient Masking

Even though gradients are theoretically zero for unused tokens (no forward pass touches them), floating-point
rounding in `AdamW`'s momentum terms can corrupt other embeddings over many steps. The solution is explicit
gradient masking after every backward pass:

```python
grads = text_encoder.get_input_embeddings().weight.grad
mask = torch.zeros_like(grads)
mask[placeholder_id] = 1.0          # allow gradient only for our token
grads.mul_(mask)                     # zero all other gradients
```

After the optimiser step, restore all other token embeddings to their original values:

```python
with torch.no_grad():
    token_embeds = text_encoder.get_input_embeddings().weight
    # Restore all embeddings except the placeholder
    restore_mask = torch.ones(len(tokenizer), dtype=torch.bool)
    restore_mask[placeholder_id] = False
    token_embeds.data[restore_mask] = original_embeddings[restore_mask]
```

This double safety (mask gradients + restore values) ensures only the placeholder embedding moves.

### 5. Training Loop

Each step:
1. Sample a training image and its caption
2. Replace or append the placeholder token in the caption: `"A photo of <fashion-style>"`
3. Encode the latent: $z_0 = \mathcal{E}(x) \cdot s$
4. Sample timestep $t \sim \text{Uniform}(1, T)$ and noise $\epsilon \sim \mathcal{N}(0, I)$
5. Compute noised latent: $z_t = \sqrt{\bar\alpha_t}\,z_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$
6. Forward UNet: $\hat\epsilon = \epsilon_\theta(z_t, t, \tau(y_{v^*}))$
7. Compute loss: $\mathcal{L} = \|\epsilon - \hat\epsilon\|^2$
8. Backward, mask gradients, restore embeddings

---

## Hyperparameter Choices

| Hyperparameter | Value | Rationale |
|----------------|-------|-----------|
| Learning rate | 5e-4 | Higher than LoRA (1e-4) since only 768 params — larger steps are safe |
| Steps | 500 | Sufficient for style capture; more steps risk overfitting to specific images |
| Batch size | 1 | Gradient-accumulation optional; single sample avoids OOM on T4 |
| Initialisation | "fashion" token | Warm start; reduces required steps by ~50% vs random init |
| Placeholder | `<fashion-style>` | Angle-bracket convention prevents collision with real vocabulary |

**Overfitting risk:** With only 768 parameters there is virtually no risk of memorising specific images.
The embedding can only encode a point in the 768-dim semantic space — it cannot overfit individual textures
or backgrounds. This is fundamentally different from LoRA or full fine-tuning.

---

## Saving and Loading

The learned embedding is just a single 768-dim vector. Save it as a `.pt` file:

```python
# Save
learned_embed = text_encoder.get_input_embeddings().weight[placeholder_id].detach().cpu()
torch.save({"<fashion-style>": learned_embed}, "fashion_style_embedding.pt")
# File size: ~3 KB

# Load in a new session
embed_dict = torch.load("fashion_style_embedding.pt")
tokenizer.add_tokens(["<fashion-style>"])
text_encoder.resize_token_embeddings(len(tokenizer))
new_id = tokenizer.convert_tokens_to_ids("<fashion-style>")
with torch.no_grad():
    text_encoder.get_input_embeddings().weight[new_id] = embed_dict["<fashion-style>"]
```

Once loaded, `<fashion-style>` can be used in any prompt exactly like a normal word.

---

## Comparison: Textual Inversion vs LoRA

| Aspect | Textual Inversion | LoRA (r=4) |
|--------|------------------|-----------|
| Trainable params | 768 | ~786,000 |
| File size | ~3 KB | ~6 MB |
| Trains | Text encoder embedding | UNet attention projection weights |
| What it learns | Where in embedding space the concept lives | How the UNet responds to prompts |
| Prompt compositionality | High — token mixes with other words | Moderate — style leaks into all generations |
| Training time (T4, 500 steps) | ~5–8 min | ~20–30 min |
| Best for | Artistic style, texture, artistic concept | Subject identity, specific object appearance |

**When to use Textual Inversion:** When you want to add a new "word" to the model's vocabulary that
captures a style or concept, and you want the concept to compose naturally with other words.

**When to use LoRA:** When the concept is complex (specific face, object with fine geometry) and requires
changes to how the UNet processes attention, not just what prompt it receives.

---

## Relationship to Other Notebooks

| Notebook | Connection |
|----------|-----------|
| 03-lora-finetune | LoRA modifies UNet weights; Textual Inversion modifies the text encoder input; both personalise the model |
| 05-clip-embeddings | Textual Inversion finds a new point in CLIP's embedding space; the geometry explored in Notebook 05 is exactly the space being optimised here |
| 00-base-inference | Generation after loading the embedding uses the identical pipeline — only the token changes |

---

## Key Papers

- **Textual Inversion**: Gal et al., "An Image is Worth One Word: Personalizing Text-to-Image Generation using Textual Inversion" (ICLR 2023)
- **DreamBooth**: Ruiz et al., "DreamBooth: Fine Tuning Text-to-Image Diffusion Models for Subject-Driven Generation" (CVPR 2023) — related approach that fine-tunes the full model with a rare class prior
- **LoRA**: Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" (ICLR 2022) — complementary personalisation method (Notebook 03)
