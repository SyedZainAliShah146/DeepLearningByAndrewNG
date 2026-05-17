# Course 5 — Week 4: Transformers

---

## 1. Motivation — Why Transformers?

### Concept Header
**Transformers → "Attention Is All You Need" → Replaces RNNs entirely with attention**

### Intuition
RNNs process sequences **sequentially** (one token at a time) → can't parallelize, slow for long sequences, and vanishing gradients despite LSTMs. Transformers process all tokens **simultaneously** using self-attention, enabling massive parallelism and better long-range dependencies.

### RNN vs. Transformer

| Property | RNN/LSTM | Transformer |
|----------|----------|-------------|
| Processing | Sequential (t=1, then t=2, ...) | Parallel (all t simultaneously) |
| Long-range deps | Struggles (even LSTM) | Excellent (direct attention) |
| Training speed | Slow (no parallelism) | Fast (GPU-parallel) |
| Memory | O(1) per step | O(n²) for attention matrix |
| Key mechanism | Hidden state propagation | Self-attention |

---

## 2. Self-Attention (Single Head) ⭐⭐ CRITICAL

### Concept Header
**Self-Attention → Each token attends to all others → Captures contextual relationships**

### Intuition
For each word in the sequence, self-attention asks: "How relevant is every other word to understanding THIS word?" It computes a weighted representation of the entire sequence for each position. Example: In "The animal didn't cross the street because **it** was too tired," self-attention helps "it" attend to "animal."

### Full Mathematical Derivation

**Step 1: Create Query, Key, Value vectors**

For each input embedding x^{\<t>}:
```
┌──────────────────────────────────────────────────────────────┐
│  q<t> = W^Q * x<t>     (What am I looking for?)             │
│  k<t> = W^K * x<t>     (What do I contain?)                 │
│  v<t> = W^V * x<t>     (What do I actually provide?)        │
└──────────────────────────────────────────────────────────────┘
```

**Dimensions:**
- x^{\<t>} ∈ ℝ^{d_model} (e.g., 512)
- W^Q, W^K ∈ ℝ^{d_k × d_model} (e.g., 64 × 512)
- W^V ∈ ℝ^{d_v × d_model} (e.g., 64 × 512)
- q, k ∈ ℝ^{d_k}, v ∈ ℝ^{d_v}

**Step 2: Compute attention scores**
```
┌──────────────────────────────────────────────────────────────┐
│  e<t, t'> = (q<t> * k<t'>) / sqrt(d_k)                      │
└──────────────────────────────────────────────────────────────┘
```

**Why divide by √d_k?** When d_k is large, dot products grow large → softmax saturates → gradients vanish. Scaling by √d_k keeps the variance of the dot products at 1.

**Step 3: Softmax over keys**
```
┌──────────────────────────────────────────────────────────────┐
│  alpha<t, t'> = softmax( (q<t> * k<t'>) / sqrt(d_k) )       │
│                                                             │
│               = exp(e<t,t'>) / SUM_j( exp(e<t,j>) )         │
└──────────────────────────────────────────────────────────────┘
```

**Step 4: Weighted sum of values**
```
┌──────────────────────────────────────────────────────────────┐
│  z<t> = SUM(t'=1 to T_x) alpha<t, t'> * v<t'>               │
└──────────────────────────────────────────────────────────────┘
```

### Matrix Form (Efficient Computation) ⭐

Stack all queries, keys, values into matrices:

```
┌──────────────────────────────────────────────────────────────┐
│  Q = X * W^Q                                                │
│  K = X * W^K                                                │
│  V = X * W^V                                                │
└──────────────────────────────────────────────────────────────┘
```

- X ∈ ℝ^{T × d_model} (T tokens, each d_model dimensional)
- Q ∈ ℝ^{T × d_k}, K ∈ ℝ^{T × d_k}, V ∈ ℝ^{T × d_v}

**Attention formula:**

```
┌──────────────────────────────────────────────────────────────┐
│  Attention(Q, K, V) = softmax( (Q * K^T) / sqrt(d_k) ) * V  │
└──────────────────────────────────────────────────────────────┘
```

**Shape analysis:**
```
Q: (T × d_k)
K^T: (d_k × T)
QK^T: (T × T)  ← attention score matrix (each position attends to all others)
softmax(QK^T / √d_k): (T × T)  ← attention weight matrix
× V (T × d_v): → (T × d_v)  ← output (one d_v vector per position)
```

### Numerical Trace-Through ⭐

```
Input: 3 words, d_model=4, d_k=d_v=2

Embeddings:
  x<1> = [1, 0, 1, 0]  ("I")
  x<2> = [0, 1, 0, 1]  ("love")
  x<3> = [1, 1, 0, 0]  ("cats")

X = [[1,0,1,0],
     [0,1,0,1],
     [1,1,0,0]]  (3×4)

Weight matrices (simplified):
W^Q = [[1,0,1,0],    W^K = [[0,1,0,1],    W^V = [[1,0,0,1],
       [0,1,0,1]]           [1,0,1,0]]           [0,1,1,0]]
(2×4)                (2×4)                (2×4)

Step 1: Compute Q, K, V
Q = X · W^Q_T = [[1,0,1,0],[0,1,0,1],[1,1,0,0]] × W^Q^T
  Q:  x<1>·W^Q: q1 = [1×1+0×0+1×1+0×0, 1×0+0×1+1×0+0×1] = [2, 0]
      x<2>·W^Q: q2 = [0+0+0+0, 0+1+0+1] = [0, 2]
      x<3>·W^Q: q3 = [1+0+0+0, 0+1+0+0] = [1, 1]

  K:  k1 = [0+0+0+0, 1+0+1+0] = [0, 2]
      k2 = [0+1+0+1, 0+0+0+0] = [2, 0]
      k3 = [0+1+0+0, 1+0+0+0] = [1, 1]

  V:  v1 = [1+0+0+0, 0+0+1+0] = [1, 1]
      v2 = [0+0+0+1, 0+1+0+0] = [1, 1]
      v3 = [1+0+0+0, 0+1+0+0] = [1, 1]

Step 2: QK^T / √d_k  (√2 ≈ 1.41)
QK^T:                         Scaled:
  q1·k1=0  q1·k2=4  q1·k3=2    0    2.83  1.41
  q2·k1=4  q2·k2=0  q2·k3=2    2.83  0    1.41
  q3·k1=2  q3·k2=2  q3·k3=2    1.41  1.41  1.41

Step 3: Softmax (per row):
  Row 1: softmax([0, 2.83, 1.41]) = [0.053, 0.588, 0.359]
  → "I" mostly attends to "love" (0.588)

  Row 2: softmax([2.83, 0, 1.41]) = [0.588, 0.053, 0.359]
  → "love" mostly attends to "I" (0.588)

  Row 3: softmax([1.41, 1.41, 1.41]) = [0.333, 0.333, 0.333]
  → "cats" attends equally to all (uniform)

Step 4: Output = Attention × V
  z1 = 0.053×[1,1] + 0.588×[1,1] + 0.359×[1,1] = [1.0, 1.0]
  z2 = 0.588×[1,1] + 0.053×[1,1] + 0.359×[1,1] = [1.0, 1.0]
  z3 = 0.333×[1,1] + 0.333×[1,1] + 0.333×[1,1] = [1.0, 1.0]

(All values equal [1,1] in this toy example because all V's are the same.
In real models, V's differ → outputs differ based on attention distribution.)
```

### Solved Practice Examples

**Type B — Derivation:**

*Q: Prove that dividing by √d_k normalizes the variance of the dot product.*
```
Assume q_i and k_j are independent random variables with mean 0, variance 1.

q · k = Σᵢ qᵢ · kᵢ  (sum of d_k terms)

E[qᵢ · kᵢ] = E[qᵢ]·E[kᵢ] = 0·0 = 0
Var(qᵢ·kᵢ) = E[qᵢ²]·E[kᵢ²] = 1·1 = 1 (since Var=1, E=0 ⟹ E[X²]=1)

Var(q·k) = Σᵢ Var(qᵢ·kᵢ) = d_k

SD(q·k) = √d_k

After dividing by √d_k: Var(q·k / √d_k) = d_k / d_k = 1  ✓

→ Prevents large dot products from saturating softmax. ∎
```

**Type C — MCQ:**

*Q: In self-attention, the Query, Key, and Value vectors for position t are computed from:*
- (A) Only the input at position t ✅ (q,k,v = W^Q·x<t>, W^K·x<t>, W^V·x<t> all from x<t>)
- (B) The inputs at all positions ❌ (That's the output — the weighted sum uses all positions)
- (C) The previous layer's output at position t-1 ❌ (Not sequential like RNN)
- (D) Random initialization ❌ (Computed from input embeddings)

### Common Mistakes
❌ Confusing what Q, K, V represent:
- **Query** = "What am I looking for?" (the current word's search)
- **Key** = "What do I have to offer?" (each word's label/tag)
- **Value** = "What information do I actually contain?" (the content)

Think of it as a search engine: Q is the search query, K is the title of each document, V is the content of each document.

### Quick Recall Box
```
📌 Attention(Q,K,V) = softmax(QK^T / √d_k) · V
📌 Q = XW^Q, K = XW^K, V = XW^V (each from the SAME input, hence "self")
📌 Shape: (T×d_k) × (d_k×T) = (T×T) attention matrix; × (T×d_v) = (T×d_v) output
📌 Gotcha: Divide by √d_k to prevent softmax saturation
📌 MCQ tip: "Self" means Q, K, V all come from the same sequence
```

---

## 3. Multi-Head Attention ⭐

### Concept Header
**Multi-Head Attention → Multiple attention heads in parallel → Captures different relationships**

### Intuition
One attention head might focus on syntactic relationships (subject-verb), another on semantic (coreference), another on proximity. **Multiple heads** let the model jointly attend to different types of information from different representation subspaces.

### Mathematical Derivation

```
┌──────────────────────────────────────────────────────────────┐
│  MultiHead(Q,K,V) = Concat(head_1, ..., head_h) * W^O       │
└──────────────────────────────────────────────────────────────┘
```

where each head:
```
┌──────────────────────────────────────────────────────────────┐
│  head_i = Attention(Q * W_i^Q, K * W_i^K, V * W_i^V)        │
└──────────────────────────────────────────────────────────────┘
```

**Dimensions:**
- h = number of heads (typically 8)
- d_model = 512 (total)
- d_k = d_v = d_model / h = 512/8 = 64 per head
- W_i^Q ∈ ℝ^{d_model × d_k}, W_i^K ∈ ℝ^{d_model × d_k}, W_i^V ∈ ℝ^{d_model × d_v}
- Each head output ∈ ℝ^{T × d_v} = ℝ^{T × 64}
- Concat output ∈ ℝ^{T × (h · d_v)} = ℝ^{T × 512}
- W^O ∈ ℝ^{(h · d_v) × d_model} = ℝ^{512 × 512} (output projection)

### Architecture Diagram

```
                      Input X (T × d_model)
                    ┌───┬───┬───┬─── ... ───┐
                    ↓   ↓   ↓   ↓           ↓
                 ┌─────┬─────┬─────┐   ┌─────┐
                 │Head1│Head2│Head3│...│Head8│
                 │Att. │Att. │Att. │   │Att. │
                 │d_k= │d_k= │d_k= │   │d_k= │
                 │ 64  │ 64  │ 64  │   │ 64  │
                 └──┬──┴──┬──┴──┬──┘   └──┬──┘
                    │     │     │          │
                    └──┬──┴──┬──┴────┬─────┘
                       │  Concatenate (T × 512)
                       ↓
                    ┌──────┐
                    │  W^O │  (512 × 512)
                    └──┬───┘
                       ↓
                    Output (T × 512)
```

### Computational Cost

```
Single head with d_model: O(T² × d_model)
Multi-head (h heads, each d_model/h): h × O(T² × d_model/h) = O(T² × d_model)

→ Same total computation as single-head! More expressive for free.
```

### Solved Practice Examples

**Type A — Numerical:**

*Q: With d_model=512, h=8, what are the dimensions of each head's Q, K, V? Total parameters?*
```
d_k = d_v = 512 / 8 = 64

Per head:
  W^Q_i: 512 × 64 = 32,768 params
  W^K_i: 512 × 64 = 32,768 params
  W^V_i: 512 × 64 = 32,768 params
  Subtotal per head: 98,304

All heads: 8 × 98,304 = 786,432

Output projection W^O: 512 × 512 = 262,144

Total multi-head attention params: 786,432 + 262,144 = 1,048,576 ≈ 1M
```

**Type C — MCQ:**

*Q: Multi-head attention with h heads and d_model/h per head vs single-head with d_model has:*
- (A) h times more computation ❌ (Same total computation — smaller heads but more of them)
- (B) Roughly the same computation but more expressive ✅
- (C) h times fewer parameters ❌ (Similar parameter count)
- (D) Only works for even values of h ❌ (Just need d_model divisible by h)

### Quick Recall Box
```
📌 MultiHead = Concat(head₁,...,headₕ) × W^O
📌 Each headᵢ = Attention(XWᵢ^Q, XWᵢ^K, XWᵢ^V) with d_k = d_model/h
📌 h=8, d_model=512 → d_k=64 per head (original paper)
📌 Gotcha: Same total compute as single head; just more expressive
📌 MCQ tip: Different heads learn different types of relationships
```

---

## 4. Positional Encoding ⭐

### Concept Header
**Positional Encoding → Inject position information → Transformers have no inherent order**

### Intuition
Unlike RNNs, transformers process all tokens in parallel — they have no notion of word order ("cat sat mat" = "mat cat sat"). Positional encodings are added to the input embeddings to tell the model where each word is in the sequence.

### Sinusoidal Positional Encoding (Original Paper)

```
┌──────────────────────────────────────────────────────────────┐
│  PE(pos, 2i)   = sin( pos / 10000^(2i / d_model) )          │
│  PE(pos, 2i+1) = cos( pos / 10000^(2i / d_model) )          │
└──────────────────────────────────────────────────────────────┘
```

**Variables:**
- pos = position in sequence (0, 1, 2, ...)
- i = dimension index (0, 1, 2, ..., d_model/2 − 1)
- 2i = even dimension indices → sin
- 2i+1 = odd dimension indices → cos

**Applied as:**
```
┌──────────────────────────────────────────────────────────────┐
│  input_t = embedding(x_t) + PE(t)                           │
└──────────────────────────────────────────────────────────────┘
```

**Why sinusoidal?**
1. **Bounded** values (sin/cos ∈ [-1, 1]) → won't dominate embeddings
2. **Unique** for each position → model can distinguish positions
3. **Relative position**: PE(pos+k) can be expressed as a linear function of PE(pos) → model can learn relative positions
4. **Generalizes** to longer sequences than seen during training

### Numerical Example
```
d_model = 4, pos = 3

PE(3, 0) = sin(3 / 10000^(0/4)) = sin(3/1) = sin(3) = 0.141
PE(3, 1) = cos(3 / 10000^(0/4)) = cos(3/1) = cos(3) = -0.990
PE(3, 2) = sin(3 / 10000^(2/4)) = sin(3/100) = sin(0.03) = 0.030
PE(3, 3) = cos(3 / 10000^(2/4)) = cos(3/100) = cos(0.03) = 0.9996

PE(3) = [0.141, -0.990, 0.030, 1.000]
```

### Alternative: Learned Positional Embeddings
- Learn a separate embedding for each position (like word embeddings but for positions)
- Works equally well in practice
- Limitation: can't extrapolate to longer sequences than seen in training

### Quick Recall Box
```
📌 PE(pos,2i) = sin(pos/10000^(2i/d_model)); PE(pos,2i+1) = cos(...)
📌 Added to input embeddings: input = embedding + positional_encoding
📌 Necessary because transformers have NO built-in notion of order
📌 Gotcha: Sinusoidal PE is NOT learned — it's a fixed formula
📌 MCQ tip: sin for even dims, cos for odd dims; generalizes to new lengths
```

---

## 5. Full Transformer Architecture ⭐

### Concept Header
**Transformer = Encoder + Decoder → Each with multi-head attention + FFN + residuals + LayerNorm**

### Architecture Diagram

```
┌═══════════════════════════════════════════════════════════════════┐
│                        TRANSFORMER                               │
│                                                                  │
│  ┌──────────── ENCODER (×N) ──────────┐  ┌── DECODER (×N) ────┐ │
│  │                                     │  │                     │ │
│  │  ┌─────────────────────────┐        │  │ ┌─────────────────┐ │ │
│  │  │ Input Embedding         │        │  │ │Output Embedding │ │ │
│  │  │ + Positional Encoding   │        │  │ │+ Pos Encoding   │ │ │
│  │  └───────────┬─────────────┘        │  │ └────────┬────────┘ │ │
│  │              ↓                      │  │          ↓          │ │
│  │  ┌───────────────────────┐          │  │ ┌──────────────────┐│ │
│  │  │ Multi-Head             │          │  │ │Masked Multi-Head ││ │
│  │  │ Self-Attention         │          │  │ │Self-Attention    ││ │
│  │  └───────────┬───────────┘          │  │ └────────┬─────────┘│ │
│  │      ↕ Add & LayerNorm              │  │    ↕ Add & LN       │ │
│  │              ↓                      │  │          ↓          │ │
│  │  ┌───────────────────────┐          │  │ ┌──────────────────┐│ │
│  │  │ Feed-Forward Network  │          │  │ │Multi-Head        ││ │
│  │  │ (FFN: 2 linear layers │          │  │ │Cross-Attention   ││ │
│  │  │  + ReLU, 512→2048→512)│ ──K,V──→│  │ │(Q from decoder,  ││ │
│  │  └───────────┬───────────┘          │  │ │ K,V from encoder)││ │
│  │      ↕ Add & LayerNorm              │  │ └────────┬─────────┘│ │
│  │              ↓                      │  │    ↕ Add & LN       │ │
│  │         (repeat N times)            │  │          ↓          │ │
│  └─────────────────────────────────────┘  │ ┌──────────────────┐│ │
│                                           │ │Feed-Forward Net  ││ │
│                                           │ └────────┬─────────┘│ │
│                                           │    ↕ Add & LN       │ │
│                                           │          ↓          │ │
│                                           │    (repeat N times) │ │
│                                           │          ↓          │ │
│                                           │ ┌──────────────────┐│ │
│                                           │ │Linear + Softmax  ││ │
│                                           │ └──────────────────┘│ │
│                                           └─────────────────────┘ │
└═══════════════════════════════════════════════════════════════════┘
```

### Key Components

**1. Add & Layer Normalization (Residual Connection)**
```
┌──────────────────────────────────────────────────────────────┐
│  output = LayerNorm( x + Sublayer(x) )                      │
└──────────────────────────────────────────────────────────────┘
```
- x + Sublayer(x) = residual connection (like ResNet!)
- LayerNorm normalizes across features (not across batch like BatchNorm)

**2. Feed-Forward Network (per position)**
```
┌──────────────────────────────────────────────────────────────┐
│  FFN(x) = max(0, x*W1 + b1)*W2 + b2                         │
│         = ReLU(x*W1 + b1)*W2 + b2                           │
└──────────────────────────────────────────────────────────────┘
```
- W_1: d_model → d_ff (512 → 2048)
- W_2: d_ff → d_model (2048 → 512)
- Applied **identically** to each position (but different from layer to layer)

**3. Masked Self-Attention (Decoder)**
- Prevents decoder from attending to future positions during training
- Implemented by setting future positions to -∞ before softmax → softmax(-∞) = 0

```
Mask matrix (T=4):
     pos 1  pos 2  pos 3  pos 4
pos 1  ✓      ✗      ✗      ✗     → can only see pos 1
pos 2  ✓      ✓      ✗      ✗     → can see pos 1-2
pos 3  ✓      ✓      ✓      ✗     → can see pos 1-3
pos 4  ✓      ✓      ✓      ✓     → can see all

✗ positions set to -∞ in attention scores before softmax
```

**4. Cross-Attention (Decoder attending to Encoder)**
- Q comes from the decoder
- K, V come from the encoder output
- This is where the decoder "reads" the input

### Original Paper Parameters
```
N = 6 (encoder layers = decoder layers)
d_model = 512
h = 8 heads
d_k = d_v = 64
d_ff = 2048
Total parameters: ~65 million
```

### Solved Practice Examples

**Type A — Numerical:**

*Q: Encoder with d_model=512, d_ff=2048. How many parameters in one encoder layer?*
```
Multi-Head Attention:
  8 heads × (3 × 512 × 64) = 8 × 98,304 = 786,432
  W^O: 512 × 512 = 262,144
  Total MHA: 1,048,576

Feed-Forward Network:
  W1: 512 × 2048 = 1,048,576
  b1: 2048
  W2: 2048 × 512 = 1,048,576
  b2: 512
  Total FFN: 2,099,712

Layer Norm (×2): 2 × (2 × 512) = 2,048

Total per encoder layer ≈ 3.15M parameters
Total encoder (6 layers): ≈ 18.9M parameters
```

**Type C — MCQ:**

*Q: The decoder's masked self-attention prevents:*
- (A) The decoder from attending to the encoder ❌ (Cross-attention does that)
- (B) The decoder from attending to future output tokens during training ✅
- (C) Gradient flow during backpropagation ❌ (Mask is applied before softmax, gradients still flow)
- (D) The model from learning positional relationships ❌ (Positional encoding handles that)

*Q: In the decoder's cross-attention layer:*
- (A) Q, K, V all come from the encoder ❌ (That would be encoder self-attention)
- (B) Q comes from the decoder, K and V come from the encoder ✅ 
- (C) Q comes from the encoder, K and V come from the decoder ❌ (Reversed)
- (D) Q, K, V all come from the decoder ❌ (That would be decoder self-attention)

### Common Mistakes
❌ Confusing self-attention with cross-attention:
- **Self-attention**: Q, K, V all from SAME sequence (encoder→encoder or decoder→decoder)
- **Cross-attention**: Q from decoder, K,V from encoder (decoder reads encoder output)

❌ Forgetting the residual connection. Every sublayer output = LayerNorm(x + Sublayer(x)), NOT just Sublayer(x).

### Quick Recall Box
```
📌 Transformer = N × (MHA + FFN) encoder + N × (Masked-MHA + Cross-MHA + FFN) decoder
📌 Cross-attention: Q from decoder, K,V from encoder
📌 Masked attention: future tokens → -∞ before softmax
📌 FFN: 512→2048→512 with ReLU (per position, same across positions)
📌 MCQ tip: Residual connections + LayerNorm at EVERY sublayer
```

---

## 6. Transformer vs RNN Summary

### Final Comparison

| Feature | RNN/LSTM | Transformer |
|---------|----------|-------------|
| Sequential processing | Yes (bottleneck) | No (fully parallel) |
| Long-range dependencies | Struggles | Excellent (direct attention) |
| Training parallelism | None | Full (across positions) |
| Positional awareness | Built-in (sequential) | Requires positional encoding |
| Memory per layer | O(1) | O(T²) for attention matrix |
| Dominant in 2024+ | No (mostly replaced) | Yes (GPT, BERT, etc.) |
| Key parameters | Hidden state size | d_model, h, N, d_ff |

---

## 7. Layer Normalization vs Batch Normalization

### Concept Header
**LayerNorm → Normalize across features (per example) → Used in Transformers**

### Mathematical Formulation

**Batch Norm (across batch, per feature):**
```
┌──────────────────────────────────────────────────────────────┐
│          x_i - mu_batch                                     │
│  x_i_hat = ──────────────────────                           │
│          sqrt(sigma^2_batch + eps)                          │
└──────────────────────────────────────────────────────────────┘
```
Compute mean/variance across **all examples in a batch** for each feature.

**Layer Norm (across features, per example):**
```
┌──────────────────────────────────────────────────────────────┐
│          x_i - mu_layer                                     │
│  x_i_hat = ──────────────────────                           │
│          sqrt(sigma^2_layer + eps)                          │
└──────────────────────────────────────────────────────────────┘
```
Compute mean/variance across **all features** for each example.

### Why LayerNorm in Transformers?
- **Variable sequence lengths**: BatchNorm requires consistent positions across batch
- **Independence**: LayerNorm normalizes each example independently → works with variable lengths
- **No dependence on batch size**: Works even with batch size = 1

### Quick Recall Box
```
📌 LayerNorm: normalize across features (d_model dimensions) per token
📌 BatchNorm: normalize across batch dimension per feature
📌 Transformers use LayerNorm (handles variable lengths, batch-size independent)
📌 Gotcha: Both have learnable γ (scale) and β (shift) parameters
📌 MCQ tip: LayerNorm is applied AFTER the residual addition
```
