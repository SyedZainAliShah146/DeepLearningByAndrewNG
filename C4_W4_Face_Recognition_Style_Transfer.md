# Course 4 — Week 4: Face Recognition & Neural Style Transfer

---

## PART A: FACE RECOGNITION

---

## 1. Face Verification vs. Face Recognition

### Concept Header
**Face Verification → 1:1 matching | Face Recognition → 1:K matching**

### Intuition
- **Verification**: "Is this person who they claim to be?" Input: image + ID → Output: yes/no. (1:1 problem)
- **Recognition**: "Who is this person?" Input: image → Output: identity from K known people. (1:K problem — much harder)

If verification accuracy = 99%, recognition among 100 people has error rate ≈ 100 × 1% = 100% unacceptable → need ≥ 99.99% verification accuracy.

---

## 2. One-Shot Learning

### Concept Header
**One-Shot Learning → Learn from single example → Traditional softmax fails**

### Intuition
You only have ONE photo per person in the database. A standard softmax classifier can't train well on 1 example per class, and adding/removing employees requires full retraining. Solution: instead of classifying, learn a **similarity function** d(img1, img2) that outputs how different two images are.

```
d(img1, img2) = degree of difference

If d(img1, img2) ≤ τ  → "Same person" (verification: YES)
If d(img1, img2) > τ  → "Different people" (verification: NO)
```

---

## 3. Siamese Network ⭐

### Concept Header
**Siamese Network → Same CNN on two images → Compare their embeddings**

### Intuition
Feed two images through the **exact same CNN** (shared weights) to get embedding vectors. Compare these embeddings. If they're close, faces are the same person; if far apart, different people.

### Architecture Diagram
```
Image x₁ ──→ ┌──────────┐     ┌──────────────┐
             │   CNN    │────→│ f(x₁) = 128D │──┐
             │(shared W)│     │  embedding    │  │
             └──────────┘     └──────────────┘  │   d = ‖f(x₁) - f(x₂)‖²
                                                ├──→  Compare
Image x₂ ──→ ┌──────────┐     ┌──────────────┐  │
             │   CNN    │────→│ f(x₂) = 128D │──┘
             │(same W!) │     │  embedding    │
             └──────────┘     └──────────────┘
```

### Goal
Learn parameters W such that:
- If x₁, x₂ are the **same** person: ‖f(x₁) − f(x₂)‖² is **small**
- If x₁, x₂ are **different** people: ‖f(x₁) − f(x₂)‖² is **large**

---

## 4. Triplet Loss ⭐ CRITICAL

### Concept Header
**Triplet Loss → Anchor/Positive/Negative → Learn embeddings via relative distances**

### Intuition
Train using triplets: an **Anchor** (A), a **Positive** (same person as A), and a **Negative** (different person). The loss pushes the anchor-positive distance to be less than the anchor-negative distance by at least a margin α.

### Full Mathematical Derivation

**Core inequality we want:**
```
┌───────────────────────────────────────────────────────────┐
│  ||f(A) - f(P)||^2  +  alpha  <=  ||f(A) - f(N)||^2     │
│                                                         │
│  Where:                                                  │
│    f(A)   = embedding of Anchor                          │
│    f(P)   = embedding of Positive (same person as A)     │
│    f(N)   = embedding of Negative (different person)     │
│    alpha  = margin (e.g., 0.2)                           │
│    ||.||^2 = squared L2 distance                         │
└───────────────────────────────────────────────────────────┘
```

Rearranging:
```
┌───────────────────────────────────────────────────────────┐
│  ||f(A)-f(P)||^2 - ||f(A)-f(N)||^2 + alpha <= 0         │
└───────────────────────────────────────────────────────────┘
```

**Triplet Loss for one triplet:**
```
┌─────────────────────────────────────────────────────────────────┐
│  L(A,P,N) = max( ||f(A)-f(P)||^2 - ||f(A)-f(N)||^2      │
│                  + alpha,  0 )                          │
└─────────────────────────────────────────────────────────────────┘
```

**Total cost over m triplets:**
```
┌───────────────────────────────────────────────┐
│  J = SUM(i=1 to m) L(A(i), P(i), N(i))           │
└───────────────────────────────────────────────┘
```

**Variables:**
- f(A), f(P), f(N) = 128-D embedding vectors
- α = margin (hyperparameter, typically 0.2)
- max(·, 0) = loss is 0 when constraint already satisfied (no gradient)

### Numerical Example
```
f(A) = [1, 0, 1, 0]
f(P) = [0.9, 0.1, 1.1, 0.1]
f(N) = [0, 1, 0, 1]
α = 0.2

d(A,P) = (0.1)² + (0.1)² + (0.1)² + (0.1)² = 0.04
d(A,N) = (1)² + (1)² + (1)² + (1)² = 4.0

L = max(0.04 - 4.0 + 0.2, 0) = max(-3.76, 0) = 0  ✓ (constraint satisfied, no loss)
```

```
If f(N) were closer:  f(N) = [0.8, 0.2, 0.9, 0.2]
d(A,N) = (0.2)² + (0.2)² + (0.1)² + (0.2)² = 0.04 + 0.04 + 0.01 + 0.04 = 0.13

L = max(0.04 - 0.13 + 0.2, 0) = max(0.11, 0) = 0.11  ← positive loss! Need to push N further
```

### Choosing Triplets
```
Random selection: d(A,P) << d(A,N) most of the time → loss = 0, no learning!

Hard triplets: Choose A,P,N such that d(A,P) ≈ d(A,N)
  → Forces the network to learn fine-grained distinctions
  → Much faster training convergence
```

### Solved Practice Examples

**Type C — MCQ:**

*Q: The margin α in triplet loss serves to:*
- (A) Speed up training ❌ (It may slow it by requiring harder separation)
- (B) Prevent the trivial solution where all embeddings collapse to the same point ✅ (Without α, f(x) = 0 for all x satisfies d(A,P) ≤ d(A,N))
- (C) Normalize the embeddings ❌ (That's L2 normalization, separate concept)
- (D) Reduce overfitting ❌ (Not a regularization technique)

*Q: In triplet loss, "hard negatives" are:*
- (A) Negative examples far from the anchor ❌ (Those are "easy" — already well-separated)
- (B) Negative examples close to the anchor ✅ (d(A,N) ≈ d(A,P) → hard to distinguish)
- (C) Positive examples far from the anchor ❌ (Those are hard positives, not negatives)
- (D) Any randomly chosen negative ❌ (Random = usually easy)

### Common Mistakes
❌ Forgetting the margin α → the network learns f(x) = 0 ∀x, which gives d(A,P) = d(A,N) = 0.

### Quick Recall Box
```
📌 L = max(d(A,P) - d(A,N) + α, 0)
📌 Intuition: Push positive closer, negative farther, by margin α
📌 Need ≥1000 identities (many triplets) for good training
📌 Gotcha: Without margin α, trivial solution f(x)=0 satisfies the loss
📌 MCQ tip: Hard negative mining makes training effective
```

---

## 5. Face Verification as Binary Classification (Alternative to Triplet Loss)

### Concept Header
**Binary Classification → Compare embeddings via sigmoid → Same/Different**

### Architecture
```
f(x₁) ──→ ┐
           ├──→ |f(x₁)ᵢ - f(x₂)ᵢ| ──→ Σ wᵢ·diff + b ──→ σ(·) ──→ ŷ ∈ {0,1}
f(x₂) ──→ ┘

ŷ = σ(Σᵢ wᵢ · |f(x₁)ᵢ - f(x₂)ᵢ| + b)

Alternative: χ² similarity
ŷ = σ(Σᵢ wᵢ · (f(x₁)ᵢ - f(x₂)ᵢ)² / (f(x₁)ᵢ + f(x₂)ᵢ) + b)
```

### Practical Trick
```
Precompute and store f(x) for each person in the database.
At test time: compute f(x_test) once, compare with stored embeddings.
→ No need to run both images through the network; reuse precomputed embeddings!
```

---

## PART B: NEURAL STYLE TRANSFER

---

## 6. Neural Style Transfer — Overview

### Concept Header
**Neural Style Transfer → Combine content of one image with style of another → Gatys et al. 2015**

### Intuition
Given a **Content image** (C) and a **Style image** (S), generate a new image (G) that has the content of C but the artistic style of S. This works by optimizing the generated image G to minimize both a content cost and a style cost, using feature representations from a pretrained CNN (typically VGG-19).

### Process
```
1. Initialize G randomly (or from C)
2. Use pretrained VGG-19 (frozen weights)
3. Define cost: J(G) = α · J_content(C, G) + β · J_style(S, G)
4. Use gradient descent on PIXELS of G (not on network weights!)
   G := G - learning_rate × ∂J(G)/∂G
5. Repeat until convergence
```

---

## 7. Content Cost Function

### Concept Header
**Content Cost → L2 distance of activations at a chosen layer → Measures content similarity**

### Mathematical Derivation

Choose layer l (usually a middle layer, e.g., conv4_2 in VGG-19).

Let:
- a^{[l](C)} = activations of content image C at layer l (shape: n_H × n_W × n_c)
- a^{[l](G)} = activations of generated image G at layer l

```
┌─────────────────────────────────────────────────────────────────┐
│  J_content(C, G) = (1/2) * ||a[l](C) - a[l](G)||^2           │
│                                                               │
│                 = (1/2) * SUM over i,j,k of                   │
│                     (a[l](C)_ijk - a[l](G)_ijk)^2             │
│                                                               │
│  Where:                                                       │
│    a[l](C)  = activations of content image at layer l         │
│    a[l](G)  = activations of generated image at layer l       │
│    l        = chosen middle layer (e.g., conv4_2)             │
└─────────────────────────────────────────────────────────────────┘
```

**Why a middle layer?**
- Too shallow (early layers): matches low-level features (edges, colors) → too pixelwise
- Too deep (late layers): matches high-level semantics → loses spatial structure
- Middle layer: captures content = "objects and their arrangement"

---

## 8. Style Cost Function & Gram Matrix ⭐ CRITICAL

### Concept Header
**Style Cost → Gram matrix comparison → Measures correlation between feature channels**

### Intuition
"Style" = how features across different channels are correlated. Are the "vertical stripes" channel and the "orange color" channel active together? The **Gram matrix** captures these correlations. If G has matching Gram matrix to S, they share the same style.

### Gram Matrix Derivation

Let a^{[l]}_{i,j,k} be the activation at position (i, j) in channel k at layer l.

**Unrolled activations:** Reshape n_H × n_W × n_c to (n_H·n_W) × n_c, where each column is a channel's activations flattened.

**Gram matrix (n_c × n_c):**

```
┌────────────────────────────────────────────────────────┐
│  G[l]_kk' = SUM(i=1 to n_H) SUM(j=1 to n_W)          │
│                a[l]_ijk  *  a[l]_ijk'                 │
│                                                       │
│  Where:                                                │
│    k, k'  = channel indices                            │
│    i, j   = spatial positions                          │
│    G_kk   = how active channel k is (diagonal)        │
│    G_kk'  = correlation between channels k and k'     │
└────────────────────────────────────────────────────────┘
```

- G_{kk'} = dot product of flattened channel k with flattened channel k'
- Diagonal G_{kk} = how active channel k is overall
- Off-diagonal G_{kk'} = correlation between channels k and k'

### Style Cost at Layer l

```
┌───────────────────────────────────────────────────────────┐
│  J[l]_style(S,G) =                                        │
│       1 / (2*n_H*n_W*n_c)^2  *                           │
│       SUM_k SUM_k' (G[l](S)_kk' - G[l](G)_kk')^2        │
└───────────────────────────────────────────────────────────┘
```

**Overall style cost (across multiple layers):**
```
┌───────────────────────────────────────────────────────────┐
│  J_style(S,G) = SUM over l of  lambda[l] * J[l]_style   │
└───────────────────────────────────────────────────────────┘
```

where λ^{[l]} are weighing hyperparameters for each layer.

### Total Cost
```
┌───────────────────────────────────────────────────────────┐
│  J(G) = alpha * J_content(C, G) + beta * J_style(S, G)  │
│                                                         │
│  Where:                                                  │
│    alpha  = content weight hyperparameter                │
│    beta   = style weight hyperparameter                  │
└───────────────────────────────────────────────────────────┘
```

### Numerical Example — Gram Matrix

```
Layer l has n_H=2, n_W=2, n_c=3 (3 channels)

Channel 0: [[1, 2],    Channel 1: [[0, 1],    Channel 2: [[1, 0],
            [3, 0]]                [1, 0]]                [0, 1]]

Flatten:
  ch0 = [1, 2, 3, 0]
  ch1 = [0, 1, 1, 0]
  ch2 = [1, 0, 0, 1]

Gram matrix (3×3):
  G[0,0] = ch0·ch0 = 1+4+9+0 = 14
  G[0,1] = ch0·ch1 = 0+2+3+0 = 5
  G[0,2] = ch0·ch2 = 1+0+0+0 = 1
  G[1,1] = ch1·ch1 = 0+1+1+0 = 2
  G[1,2] = ch1·ch2 = 0+0+0+0 = 0
  G[2,2] = ch2·ch2 = 1+0+0+1 = 2

G = [[14,  5,  1],
     [ 5,  2,  0],
     [ 1,  0,  2]]
```

### Solved Practice Examples

**Type B — Derivation:**

*Q: Derive why the Gram matrix captures "style."*
```
G_{kk'} = Σᵢ Σⱼ a_ijk · a_ijk'

This is the unnormalized correlation between channels k and k'.

If G_{kk'} is large: channels k and k' tend to activate together
  → e.g., "vertical lines" and "blue color" often co-occur = a style characteristic

If G_{kk'} is small: channels k and k' are independent
  → These features don't appear together

By matching Gram matrices of S and G, we force G to have the same 
feature correlations as S → same "texture" and "style" patterns. ∎
```

**Type C — MCQ:**

*Q: In neural style transfer, gradient descent updates:*
- (A) The CNN weights ❌ (CNN is frozen/pretrained — VGG-19 is NOT trained)
- (B) The pixels of the generated image G ✅ (We optimize G's pixel values directly)
- (C) The content image C ❌ (C is fixed input)
- (D) The learning rate ❌ (LR is a hyperparameter)

*Q: The Gram matrix has shape:*
- (A) n_H × n_W ❌ (That's spatial dimensions)
- (B) n_c × n_c ✅ (Channels × channels — captures inter-channel correlations)
- (C) n_H × n_c ❌ (Mixing spatial and channel)
- (D) (n_H × n_W) × (n_H × n_W) ❌ (Too large; Gram is over channels)

### Common Mistakes
❌ Thinking we train the CNN. We do NOT. The CNN (VGG-19) is **frozen**. We only optimize the pixel values of G.

❌ Confusing content representation (raw activations) with style representation (Gram matrix of activations).

### Quick Recall Box
```
📌 J(G) = α · J_content + β · J_style
📌 Content: ‖a[l](C) - a[l](G)‖² at one middle layer
📌 Style: Gram matrix G[kk'] = ΣᵢΣⱼ a_ijk · a_ijk' (n_c × n_c)
📌 Gotcha: Optimize PIXELS of G, not CNN weights
📌 MCQ tip: Gram matrix captures channel correlations = style
```
