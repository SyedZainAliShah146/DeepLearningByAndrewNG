# Professor Supplementary Slides — Extra Exam Material

> All topics below are ⚠️ **PROFESSOR-ONLY** — they appear in your professor's slides but NOT (or minimally) in Andrew Ng's deeplearning.ai courses. **These are high-priority exam targets.**

---

## ⚠️ 1. Batch Normalization (BN) — PROFESSOR-ONLY

### Concept Header
**Batch Normalization → Normalize activations per mini-batch → Faster training, regularization**

### Intuition
BN normalizes the inputs to each layer so they have mean ≈ 0 and variance ≈ 1 within each mini-batch. This reduces **internal covariate shift** (the distribution of layer inputs changing as earlier weights update), allowing higher learning rates and faster convergence.

### Full Mathematical Derivation

**For a mini-batch B = {x_1, ..., x_m}:**

**Step 1: Compute batch mean**
```
┌──────────────────────────────────────────────────────────────┐
│  mu_B = (1/m) * SUM(i=1 to m) x_i                           │
└──────────────────────────────────────────────────────────────┘
```

**Step 2: Compute batch variance**
```
┌──────────────────────────────────────────────────────────────┐
│  sigma2_B = (1/m) * SUM(i=1 to m) (x_i - mu_B)^2            │
└──────────────────────────────────────────────────────────────┘
```

**Step 3: Normalize**
```
┌──────────────────────────────────────────────────────────────┐
│  x_i_hat = (x_i - mu_B) / sqrt(sigma2_B + eps)              │
└──────────────────────────────────────────────────────────────┘
```

**Step 4: Scale and shift (learnable parameters!)**
```
┌──────────────────────────────────────────────────────────────┐
│  y_i = gamma * x_i_hat + beta                               │
└──────────────────────────────────────────────────────────────┘
```

**Key variables:**
- γ (gamma) = learned scale parameter
- β (beta) = learned shift parameter  
- ε = small constant for numerical stability (e.g., 1e-5)
- **γ and β let the network undo the normalization if needed!**

**Where to apply:** After the linear transform, BEFORE the activation:
```
z = Wx + b  →  z_norm = BN(z)  →  a = ReLU(z_norm)
Note: bias b is redundant with β in BN, so often omitted
```

**At test time:**
- Use **running averages** of μ and σ² computed during training (exponential moving average)
- NOT the batch statistics (test may have batch size 1)

### Numerical Example
```
Mini-batch of 4 values: z = [2, 4, 6, 8]

μ = (2+4+6+8)/4 = 5
σ² = ((2-5)²+(4-5)²+(6-5)²+(8-5)²)/4 = (9+1+1+9)/4 = 5
σ = √5 ≈ 2.236

Normalized: ẑ = (z - 5)/2.236 = [-1.34, -0.45, 0.45, 1.34]

If γ=1, β=0: output = [-1.34, -0.45, 0.45, 1.34]
If γ=2, β=3: output = [2×(-1.34)+3, ...] = [0.32, 2.10, 3.90, 5.68]
```

### Solved Practice Examples

**Type B — Derivation:**

*Q: Why is the bias term b redundant when using BatchNorm?*
```
z = Wx + b
BN(z) = γ · (z - μ) / σ + β = γ · (Wx + b - μ) / σ + β

Since μ depends on b (μ = mean(Wx + b)), the b gets subtracted out:
b is absorbed into μ, and β provides the shift instead.
→ b is redundant; only β matters for the shift. ∎
```

**Type C — MCQ:**

*Q: Batch Normalization acts as a regularizer because:*
- (A) It reduces the number of parameters ❌ (Actually adds γ and β)
- (B) Each example is normalized using noisy batch statistics, adding randomness ✅
- (C) It prevents the network from learning ❌ (γ, β can recover original distribution)
- (D) It clips gradients ❌ (That's gradient clipping, separate technique)

### Quick Recall Box
```
📌 BN: ŷ = γ · (x - μ_B) / √(σ²_B + ε) + β
📌 Learnable params: γ (scale), β (shift) per feature
📌 Training: batch statistics; Test: running average statistics
📌 Gotcha: Bias b is redundant with BN (β replaces it)
📌 MCQ tip: BN enables higher learning rates + acts as mild regularizer
```

---

## ⚠️ 2. Depthwise Separable Convolutions — PROFESSOR-ONLY

### Concept Header
**Depthwise Separable Conv → Split into depthwise + pointwise → Massive parameter reduction**

### Intuition
Standard convolution mixes spatial AND cross-channel information simultaneously. Depthwise separable splits this into two steps: (1) **depthwise** — separate spatial filter per channel, (2) **pointwise** (1×1 conv) — mix channels. This dramatically reduces parameters and computation.

### Architecture Diagram
```
Standard Conv (f×f, n_c_in → n_c_out):
  Input(H×W×n_c_in) → [f×f×n_c_in × n_c_out filters] → Output(H'×W'×n_c_out)
  Params: f × f × n_c_in × n_c_out

Depthwise Separable Conv:
  Step 1 — Depthwise: Each input channel gets its OWN f×f filter
  Input(H×W×n_c_in) → [n_c_in separate f×f filters] → (H'×W'×n_c_in)
  Params: f × f × n_c_in

  Step 2 — Pointwise: 1×1 conv to mix channels
  (H'×W'×n_c_in) → [1×1×n_c_in × n_c_out filters] → (H'×W'×n_c_out)
  Params: n_c_in × n_c_out
```

### Parameter Comparison
```
Standard conv: f² × n_c_in × n_c_out
Depthwise separable: f² × n_c_in + n_c_in × n_c_out

Ratio = (f² × n_c_in + n_c_in × n_c_out) / (f² × n_c_in × n_c_out)
      = 1/n_c_out + 1/f²

Example: f=3, n_c_in=256, n_c_out=256
  Standard:  9 × 256 × 256 = 589,824
  Separable: 9 × 256 + 256 × 256 = 2,304 + 65,536 = 67,840
  Ratio: 67,840 / 589,824 ≈ 0.115  → ~8.7× fewer parameters!
```

### Quick Recall Box
```
📌 Depthwise: one f×f filter PER channel (no cross-channel mixing)
📌 Pointwise: 1×1 conv to combine channels
📌 Param reduction: ≈ 1/n_c_out + 1/f² of standard conv (~8-9× for f=3)
📌 Used in MobileNet, EfficientNet (mobile/edge devices)
📌 MCQ tip: "Separable" = separate spatial from channel mixing
```

---

## ⚠️ 3. Language Modeling — PROFESSOR-ONLY

### Concept Header
**Language Model → P(sentence) → Predict next word → Foundation of NLP**

### Intuition
A language model assigns a probability to a sequence of words. Given "The cat sat on the ___", a good LM assigns high probability to "mat" and low to "refrigerator." Language models are trained to predict the next word given the previous words.

### Mathematical Formulation

**Joint probability via chain rule:**
```
┌──────────────────────────────────────────────────────────────┐
│  P(w_1...w_T) = PRODUCT(t=1 to T) P(w_t | w_1...w_{t-1})    │
└──────────────────────────────────────────────────────────────┘
```

**N-gram approximation (Markov assumption):**
```
┌──────────────────────────────────────────────────────────────┐
│  P(w_t | w_1...w_{t-1}) ≈ P(w_t | w_{t-n+1}...w_{t-1})      │
└──────────────────────────────────────────────────────────────┘
```

- Unigram: P(w_t) — independent of context
- Bigram: P(w_t | w_{t-1}) — depends on previous word only
- Trigram: P(w_t | w_{t-2}, w_{t-1}) — depends on 2 previous words

### Perplexity (Evaluation Metric) ⭐

```
┌──────────────────────────────────────────────────────────────┐
│  Perplexity = P(w_1...w_T)^(-1/T)                           │
│             = exp( -(1/T) * SUM(t=1 to T) log P(w_t|w_<t) ) │
└──────────────────────────────────────────────────────────────┘
```

**Interpretation:**
- Lower perplexity = better model
- Perplexity ≈ average number of equally likely words the model considers at each step
- Perplexity = 1 → perfect prediction (knows exactly the next word)
- Perplexity = |V| → random guessing (every word equally likely)

### Numerical Example
```
Sentence: "The cat sat" (3 words)
Model predictions:
  P("The") = 0.1
  P("cat" | "The") = 0.05
  P("sat" | "The cat") = 0.2

Joint: P = 0.1 × 0.05 × 0.2 = 0.001
Perplexity = 0.001^(-1/3) = (1/0.001)^(1/3) = 1000^(1/3) = 10.0

→ On average, the model is as confused as choosing among 10 equally likely words.
```

### Neural Language Model vs N-gram

| Property | N-gram LM | Neural LM (RNN/Transformer) |
|----------|-----------|----------------------------|
| Context | Fixed window (n-1 words) | Unlimited (theoretically) |
| Sparsity | Severe for rare n-grams | Handles via embeddings |
| Parameters | Grows with |V|^n | Fixed architecture |
| Generalization | Poor (exact match needed) | Good (similar embeddings) |
| Smoothing needed | Yes (Kneser-Ney, etc.) | No (built-in) |

### Quick Recall Box
```
📌 P(sentence) = Π P(wt | w<t) — chain rule decomposition
📌 Perplexity = exp(-1/T × Σ log P(wt|w<t)); lower = better
📌 Perplexity = 1 (perfect), |V| (random); typical good models: 20-100
📌 N-gram: fixed context, sparse; Neural: flexible context, dense
📌 MCQ tip: Perplexity = exp(cross-entropy loss)
```

---

## ⚠️ 4. Elman vs Jordan RNN — PROFESSOR-ONLY

### Concept Header
**Elman Network → Standard RNN (hidden→hidden) | Jordan Network → Output→hidden feedback**

### Architecture Comparison
```
Elman RNN (Standard):
  a<t> = f(W_a · a<t-1> + W_x · x<t> + b)
  y<t> = g(W_y · a<t> + b_y)
  → Hidden state feeds back to itself

Jordan RNN:
  a<t> = f(W_a · y<t-1> + W_x · x<t> + b)
  y<t> = g(W_y · a<t> + b_y)
  → OUTPUT feeds back as input (not hidden state)
  → Advantage: output is directly supervised → more stable gradients
```

### Quick Recall Box
```
📌 Elman: hidden → hidden feedback (standard RNN)
📌 Jordan: output → hidden feedback (supervised signal as input)
📌 Jordan can be easier to train (output is directly supervised)
📌 Both are "simple" RNNs (no gates)
📌 MCQ tip: If asked "which RNN feeds back the output," answer = Jordan
```

---

## ⚠️ 5. Echo State Networks (ESN) — PROFESSOR-ONLY

### Concept Header
**ESN → Random fixed recurrent weights → Only train output layer → Reservoir computing**

### Intuition
ESNs have a recurrent "reservoir" of neurons with **random, fixed** (non-trainable) weights. Only the output weights are learned (simple linear regression). The reservoir transforms inputs into a high-dimensional dynamic representation. This is much faster to train but less flexible than fully trainable RNNs.

### Quick Recall Box
```
📌 Reservoir: large, random, FIXED recurrent hidden layer
📌 Only output weights Wout are trained (via linear regression)
📌 Fast training but limited capacity
📌 Spectral radius of reservoir weights must be < 1 (echo state property)
📌 MCQ tip: ESN = "only train the output layer"
```

---

## ⚠️ 6. Dilated (Atrous) Convolutions — PROFESSOR-ONLY

### Concept Header
**Dilated Conv → Gaps between filter elements → Larger receptive field without more params**

### Intuition
Standard convolution applies the filter to contiguous pixels. Dilated convolution inserts gaps (dilation rate r) between filter elements, expanding the receptive field without increasing parameters or reducing resolution.

```
Standard conv (dilation=1):     Dilated conv (dilation=2):
  ■ ■ ■                          ■ · ■ · ■
                                  Filter elements at positions 0, 2, 4
                                  Receptive field = 5 (instead of 3)

Effective filter size = f + (f-1)(r-1)
For f=3, r=2: effective = 3 + 2×1 = 5
For f=3, r=4: effective = 3 + 2×3 = 9
```

### Quick Recall Box
```
📌 Dilation rate r: skip (r-1) pixels between filter elements
📌 Effective receptive field = f + (f-1)(r-1) — grows exponentially with stacking
📌 Same # of parameters as standard conv
📌 Used in: semantic segmentation (DeepLab), WaveNet
📌 MCQ tip: Dilated conv = larger receptive field, same params, no resolution loss
```

---

## ⚠️ 7. Encoder-Decoder for Segmentation (FCN, U-Net) — PROFESSOR-ONLY

### Concept Header
**Semantic Segmentation → Classify every pixel → Encoder downsamples, decoder upsamples**

### Intuition
Standard CNNs reduce spatial dimensions for classification. For segmentation (classify every pixel), we need to go back to the original resolution. The **encoder** compresses the image (conv + pool); the **decoder** expands it back (upsampling/transposed conv).

### U-Net Architecture
```
Encoder:                              Decoder:
Input(572×572) ──CONV──POOL──→       ←──UPCONV──CONV── Output(388×388)
  64          ──CONV──POOL──→   →     ←──UPCONV──CONV──  64
  128         ──CONV──POOL──→   →     ←──UPCONV──CONV──  128
  256         ──CONV──POOL──→   →     ←──UPCONV──CONV──  256
  512         ──CONV──────→ 1024 →    ←──UPCONV──CONV──  512
                    ↑                          ↑
              Skip connections (copy & concatenate)
```

**Key: Skip connections** between encoder and decoder pass fine-grained spatial details.

### Transposed Convolution (Deconvolution)
- Upsamples the feature map (increases spatial dimensions)
- Learnable upsampling (unlike bilinear interpolation)
- Output size = (input - 1) × stride - 2 × padding + filter_size

### Quick Recall Box
```
📌 Encoder: downsample (conv+pool); Decoder: upsample (transposed conv)
📌 Skip connections preserve spatial detail (like ResNet but across encoder-decoder)
📌 Output: per-pixel class labels (same spatial size as input)
📌 U-Net: symmetric encoder-decoder with skip connections; used in medical imaging
📌 MCQ tip: Transposed conv = learnable upsampling
```

---

## ⚠️ 8. Backpropagation Through Time — Full Detailed Derivation — PROFESSOR-ONLY

### Concept Header
**BPTT → Complete gradient computation for RNNs → Chain rule across timesteps**

### Full Derivation for Vanilla RNN

Given:
```
┌──────────────────────────────────────────────────────────────┐
│  a<t> = tanh( Waa * a<t-1> + Wax * x<t> + ba )              │
└──────────────────────────────────────────────────────────────┘
```
```
┌──────────────────────────────────────────────────────────────┐
│  y_hat<t> = softmax( Wya * a<t> + by )                      │
└──────────────────────────────────────────────────────────────┘
```
```
┌──────────────────────────────────────────────────────────────┐
│  L = SUM(t=1 to T) L<t>(y_hat<t>, y<t>)                     │
└──────────────────────────────────────────────────────────────┘
```

**Gradient of total loss w.r.t. Waa:**

```
┌──────────────────────────────────────────────────────────────┐
│  dL/dWaa = SUM(t=1 to T) dL<t>/dWaa                         │
└──────────────────────────────────────────────────────────────┘
```

For each t, by chain rule:

```
┌─────────────────────────────────────────────────────────────────┐
│  dL<t>/dWaa = (dL<t>/dy_hat<t>) * (dy_hat<t>/da<t>) *           │
│               SUM(k=1 to t) [                                   │
│                 PRODUCT(j=k+1 to t)(da<j>/da<j-1>) * da<k>/dWaa │
│               ]                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**The critical term — Jacobian product:**
```
┌─────────────────────────────────────────────────────────────────┐
│  PRODUCT(j=k+1 to t) (da<j>/da<j-1>) =                          │
│         PRODUCT(j=k+1 to t) [ Waa^T * diag(1 - (a<j>)^2) ]      │
└─────────────────────────────────────────────────────────────────┘
```

This product of (t-k) matrices is where vanishing/exploding gradients arise:
- If ‖W_{aa}‖ < 1 (or tanh derivative < 1): product → 0 (vanishing)
- If ‖W_{aa}‖ > 1: product → ∞ (exploding)

### Quick Recall Box
```
📌 ∂L/∂Waa = Σ_t Σ_k (product of Jacobians from k to t) × ∂a<k>/∂Waa
📌 Jacobian = Waa^T × diag(1 - a²) (tanh derivative)
📌 Product of t-k Jacobians → exponential growth or decay
📌 Gotcha: Each timestep contributes to Waa gradient (shared weights!)
📌 MCQ tip: BPTT complexity = O(T) per backward pass
```

---

## ⚠️ 9. Transformer Extra Details — PROFESSOR-ONLY

### Concept Header
**Additional Transformer concepts often in professor slides: Pre-norm vs Post-norm, BERT vs GPT**

### Pre-Norm vs Post-Norm
```
Post-Norm (Original paper):  output = LayerNorm(x + Sublayer(x))
Pre-Norm (More common now):  output = x + Sublayer(LayerNorm(x))

Pre-norm is more stable for training very deep transformers.
```

### BERT vs GPT (High-Level Comparison)
| Property | BERT | GPT |
|----------|------|-----|
| Architecture | Encoder-only | Decoder-only |
| Attention | Bidirectional (sees all tokens) | Causal/unidirectional (left-to-right) |
| Training | Masked Language Model (predict masked words) | Autoregressive LM (predict next word) |
| Use case | Classification, NER, QA | Text generation, chatbots |

### Quick Recall Box
```
📌 BERT: encoder-only, bidirectional, masked LM training
📌 GPT: decoder-only, unidirectional, autoregressive LM
📌 Pre-norm: LN before sublayer (more stable); Post-norm: LN after (original)
📌 Both are based on the Transformer architecture
📌 MCQ tip: BERT = understanding; GPT = generation
```
