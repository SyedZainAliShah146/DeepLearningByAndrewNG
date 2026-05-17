# Course 5 — Week 1: Recurrent Neural Networks

---

## 1. Why Sequence Models?

### Concept Header
**Sequence Models → Process ordered data → Speech, text, time series, music, DNA**

### Intuition
Many real-world problems involve sequential data where order matters. Standard NNs can't handle variable-length inputs/outputs or temporal dependencies. RNNs process sequences one element at a time, maintaining a hidden state that acts as "memory."

### Sequence Model Applications
| Task | Input (X) | Output (Y) | Type |
|------|-----------|------------|------|
| Speech recognition | Audio | Text | Many-to-many |
| Sentiment analysis | Text | Rating | Many-to-one |
| Machine translation | Text (lang A) | Text (lang B) | Many-to-many (different lengths) |
| Music generation | Nothing (or genre) | Audio | One-to-many |
| Named Entity Recognition | Sentence | Tags per word | Many-to-many (same length) |

---

## 2. Notation for Sequences

### Key Notation Table
| Symbol | Meaning | Example |
|--------|---------|---------|
| x^{(i)\<t>} | Input at timestep t, example i | "Harry" (word 1 in sentence i) |
| y^{(i)\<t>} | Output at timestep t, example i | 1 (is a name) |
| T_x^{(i)} | Length of input sequence i | 9 (a 9-word sentence) |
| T_y^{(i)} | Length of output sequence i | 9 |
| x^{\<t>} | One-hot vector for word at position t | 10,000-dim vector |

### Word Representation
```
Vocabulary = [a, aaron, ..., cat, ..., Harry, ..., zulu, <UNK>]
|V| = 10,000 (or 30K, 50K in practice)

"Harry" = word #4075 → one-hot vector:
x<1> = [0, 0, ..., 0, 1, 0, ..., 0]  (1 at position 4075)
         ↑ 10,000-dimensional
```

---

## 3. Recurrent Neural Network (RNN) — Forward Propagation ⭐

### Concept Header
**RNN → Hidden state propagation → Each timestep uses current input + previous hidden state**

### Intuition
At each timestep, the RNN takes the current input x^{\<t>} and the previous hidden state a^{\<t-1>}, combines them to produce a new hidden state a^{\<t>} and an output ŷ^{\<t>}. The **same weights** are shared across all timesteps.

### Architecture Diagram — Unrolled RNN
```
a<0>     a<1>      a<2>      a<3>           a<Tx>
 │        │         │         │               │
 ↓        ↓         ↓         ↓               ↓
┌──┐    ┌──┐      ┌──┐      ┌──┐           ┌──┐
│  │───→│  │────→ │  │────→ │  │── ··· ──→ │  │
│RNN│    │RNN│     │RNN│     │RNN│          │RNN│
│  │    │  │      │  │      │  │           │  │
└──┘    └──┘      └──┘      └──┘           └──┘
 ↑  ↓    ↑  ↓      ↑  ↓      ↑  ↓            ↑  ↓
x<1> ŷ<1> x<2> ŷ<2> x<3> ŷ<3> x<4>          x<Tx> ŷ<Tx>

All boxes share the SAME weights (Waa, Wax, Wya, ba, by)!
```

### Full Mathematical Derivation

**Forward propagation at timestep t:**

```
┌──────────────────────────────────────────────────────────────┐
│  a<t> = g1( Waa * a<t-1> + Wax * x<t> + ba )              │
└──────────────────────────────────────────────────────────────┘
```

```
┌──────────────────────────────────────────────────────────────┐
│  y_hat<t> = g2( Wya * a<t> + by )                          │
└──────────────────────────────────────────────────────────────┘
```

**Variable definitions:**
| Variable | Shape | Description |
|----------|-------|-------------|
| a^{\<t>} | (n_a, 1) | Hidden state at time t |
| a^{\<0>} | (n_a, 1) | Initial hidden state (usually zeros) |
| x^{\<t>} | (n_x, 1) | Input at time t |
| W_{aa} | (n_a, n_a) | Hidden-to-hidden weights |
| W_{ax} | (n_a, n_x) | Input-to-hidden weights |
| W_{ya} | (n_y, n_a) | Hidden-to-output weights |
| b_a | (n_a, 1) | Hidden bias |
| b_y | (n_y, 1) | Output bias |
| g_1 | — | Usually tanh (or ReLU) |
| g_2 | — | Depends on task (sigmoid for binary, softmax for classification) |

**Simplified notation (combining weights):**

```
┌──────────────────────────────────────────────────────────────┐
│  Wa = [Waa | Wax],   combined input = [a<t-1>; x<t>]       │
└──────────────────────────────────────────────────────────────┘
```

```
┌──────────────────────────────────────────────────────────────┐
│  a<t> = g( Wa * [a<t-1>; x<t>] + ba )                      │
└──────────────────────────────────────────────────────────────┘
```

where W_a has shape (n_a, n_a + n_x) and [a;x] is vertical stacking.

### Loss Function

**Per-timestep (cross-entropy):**
```
┌──────────────────────────────────────────────────────────────────┐
│  L<t>(y_hat<t>, y<t>) = -y<t> * log(y_hat<t>)              │
│                        - (1-y<t>) * log(1-y_hat<t>)       │
└──────────────────────────────────────────────────────────────────┘
```

**Total loss:**
```
┌────────────────────────────────────────┐
│  L = SUM(t=1 to Ty) L<t>                │
└────────────────────────────────────────┘
```

### Solved Practice Examples

**Type A — Numerical Trace-Through:**

*Q: Given n_a=2, n_x=3, a<0>=[0,0]ᵀ, x<1>=[1,0,1]ᵀ, and:*
```
Waa = [[0.1, 0.2],    Wax = [[0.5, 0.3, 0.1],
       [0.3, 0.4]]           [0.2, 0.6, 0.4]]

ba = [0, 0]ᵀ

Compute a<1>:

Waa · a<0> = [[0.1,0.2],[0.3,0.4]] · [0,0]ᵀ = [0, 0]ᵀ

Wax · x<1> = [[0.5,0.3,0.1],[0.2,0.6,0.4]] · [1,0,1]ᵀ
           = [0.5+0+0.1, 0.2+0+0.4]ᵀ = [0.6, 0.6]ᵀ

z = [0+0.6, 0+0.6]ᵀ = [0.6, 0.6]ᵀ

a<1> = tanh([0.6, 0.6]) = [0.537, 0.537]ᵀ
```

**Type C — MCQ:**

*Q: An RNN processes a sequence of length 100. How many different sets of weights does it use?*
- (A) 100 different sets ❌ (Each timestep would need its own weights — that's a feed-forward net)
- (B) 1 set, shared across all timesteps ✅ (Weight sharing is the fundamental RNN property)
- (C) 2 sets (one for first half, one for second) ❌ (No such split)
- (D) It depends on the hidden size ❌ (Sharing is independent of size)

### Common Mistakes
❌ Confusing W_{aa} (hidden→hidden) with W_{ax} (input→hidden). Remember: second subscript = what it multiplies.

### Quick Recall Box
```
📌 a<t> = tanh(Waa · a<t-1> + Wax · x<t> + ba)
📌 ŷ<t> = softmax(Wya · a<t> + by)
📌 Same weights shared across ALL timesteps
📌 Gotcha: Standard RNN can only use LEFT (past) context
📌 MCQ tip: # of weight matrices is FIXED regardless of sequence length
```

---

## 4. Backpropagation Through Time (BPTT)

### Concept Header
**BPTT → Chain rule applied through timesteps → Gradients flow backward in time**

### Intuition
To compute gradients, we "unroll" the RNN and apply backprop as if it were a very deep feedforward network. The gradient at each timestep depends on all future timesteps, computed via the chain rule through time.

### Gradient Derivation

**For loss at time t with respect to Waa:**

```
┌────────────────────────────────────────────────────────────────────┐
│  dL<t>/dWaa = SUM(k=1 to t)                                    │
│    (dL<t>/da<t>) * PRODUCT(j=k+1 to t)(da<j>/da<j-1>)         │
│    * (da<k>/dWaa)                                              │
└────────────────────────────────────────────────────────────────────┘
```

The product of Jacobians ∂a^{\<j>}/∂a^{\<j-1>} is where vanishing/exploding gradients originate!

---

## 5. Vanishing & Exploding Gradients in RNNs ⭐

### Concept Header
**Vanishing/Exploding Gradients → Product of many Jacobians → Long-range dependencies lost**

### Intuition
The gradient must flow through many timesteps (like a product of many matrices). If eigenvalues < 1, gradients **shrink exponentially** (vanish) → network can't learn long-range dependencies. If eigenvalues > 1, gradients **grow exponentially** (explode) → training diverges.

### Why This Matters — Example
```
"The cat, which was sitting on the mat near the door that led to 
 the garden where the flowers were blooming, was/were hungry."

The verb "was" depends on "cat" (singular), 20+ words earlier.
A vanilla RNN's gradient from "was" to "cat" passes through 20+ 
multiplications → vanishes → RNN can't learn this dependency!
```

### Solutions

| Problem | Solution |
|---------|----------|
| Exploding gradients | **Gradient clipping**: if ‖g‖ > threshold, rescale g = (threshold/‖g‖)·g |
| Vanishing gradients | Use **GRU** or **LSTM** (gated architectures) |

### Quick Recall Box
```
📌 Cause: ∂a<t>/∂a<t-k> = product of k Jacobians → exponential decay/growth
📌 Vanishing → can't learn long-range dependencies
📌 Exploding → fix with gradient clipping (rescale if norm > threshold)
📌 Vanishing → fix with GRU or LSTM (gates control gradient flow)
📌 MCQ tip: Vanishing is harder to fix than exploding
```

---

## 6. Gated Recurrent Unit (GRU) ⭐ CRITICAL

### Concept Header
**GRU → Update & Reset gates → Selective memory → Solves vanishing gradient**

### Intuition
The GRU adds gates that control how much of the past information to keep vs. update. The **update gate** decides whether to keep the old hidden state or update it with new information. The **reset gate** decides how much past information to use when computing the candidate.

### Architecture Diagram

```
                    ┌─────────────┐
         ┌─────────┤  1 - Γu     │←── Element-wise
         │         └──────┬──────┘
         │                │
         ↓                ↓
      ┌──────┐      ┌──────────┐
      │a<t-1>│──×───│   Γu     │
      │      │      │(update)  │
      └──┬───┘      └──────────┘
         │                ↑
         │           ┌─────────┐
         │           │ σ(Wua+  │
         │           │ Wux+bu) │
         │           └─────────┘
         │
         ├──────────────┐
         │              ↓
         │         ┌──────────┐
         │         │   Γr     │
         │         │(reset)   │
         │         └──┬───────┘
         │            │
         ↓            ↓
      ┌──────────────────┐
      │ c̃ = tanh(Wc[Γr*a<t-1>, x<t>] + bc) │
      └──────┬───────────┘
             │
             ↓
      c<t> = Γu * c̃<t> + (1-Γu) * c<t-1>     ←── KEY equation!
      a<t> = c<t>  (in GRU, hidden state = cell state)
```

### Full Mathematical Derivation

**Gate computations:**

```
┌──────────────────────────────────────────────────────────────┐
│  Gamma_r = sigma(Wr * [a<t-1>, x<t>] + br)    (Reset gate) │
└──────────────────────────────────────────────────────────────┘
```

```
┌──────────────────────────────────────────────────────────────┐
│  Gamma_u = sigma(Wu * [a<t-1>, x<t>] + bu)   (Update gate) │
└──────────────────────────────────────────────────────────────┘
```

**Candidate hidden state:**

```
┌──────────────────────────────────────────────────────────────┐
│  c_tilde<t> = tanh(Wc * [Gamma_r (*) a<t-1>, x<t>] + bc)   │
│                                                            │
│  Where (*) = element-wise (Hadamard) product               │
└──────────────────────────────────────────────────────────────┘
```

**New hidden state:**

```
┌──────────────────────────────────────────────────────────────┐
│  c<t> = Gamma_u (*) c_tilde<t> + (1-Gamma_u) (*) c<t-1>    │
└──────────────────────────────────────────────────────────────┘
```

```
┌──────────────────────────────────────────────────────────────┐
│  a<t> = c<t>   (in GRU, hidden state = cell state)          │
└──────────────────────────────────────────────────────────────┘
```

**Variable definitions:**
| Variable | Shape | Meaning |
|----------|-------|---------|
| Γ_r | (n_a, 1) | Reset gate: how much past to use for candidate |
| Γ_u | (n_a, 1) | Update gate: how much to update vs keep |
| c̃ | (n_a, 1) | Candidate new memory |
| ⊙ | — | Element-wise (Hadamard) product |
| σ | — | Sigmoid function (output ∈ [0,1]) |

### Why GRU Solves Vanishing Gradient

```
When Γu ≈ 0 (don't update):
  c<t> = 0 · c̃<t> + 1 · c<t-1> = c<t-1>
  
  → Cell state is COPIED forward unchanged!
  → Gradient flows directly: ∂c<t>/∂c<t-1> = 1  (no vanishing!)
  → Like a "highway" for gradients across many timesteps

When Γu ≈ 1 (update):
  c<t> = 1 · c̃<t> + 0 · c<t-1> = c̃<t>
  → Fresh computation, forget the past
```

### Solved Practice Examples

**Type A — Numerical:**

*Q: Simplified GRU with 1D hidden state. a<0>=0, x<1>=1.*
```
Given: 
  Wr = 0.5, Wu = 0.8, Wc = 0.3 (scalar weights for simplicity)
  br = 0, bu = -1, bc = 0

Γr = σ(0.5 × 0 + 0.5 × 1 + 0) = σ(0.5) = 0.622
Γu = σ(0.8 × 0 + 0.8 × 1 + (-1)) = σ(-0.2) = 0.450
c̃ = tanh(0.3 × (0.622 × 0) + 0.3 × 1 + 0) = tanh(0.3) = 0.291
c<1> = 0.450 × 0.291 + (1 - 0.450) × 0 = 0.131

a<1> = c<1> = 0.131
```

**Type C — MCQ:**

*Q: If the GRU update gate Γu is close to 0 for many timesteps, the network:*
- (A) Forgets all past information ❌ (Γu ≈ 0 means c<t> ≈ c<t-1>, keeping past)
- (B) Preserves past information unchanged ✅ (c<t> = (1−Γu)·c<t-1> ≈ c<t-1>)
- (C) Computes entirely new hidden states ❌ (That happens when Γu ≈ 1)
- (D) Causes gradient explosion ❌ (Actually prevents vanishing gradient)

### Common Mistakes
❌ Confusing update and reset gates. Reset (Γr) controls **candidate computation** (how much past to use when proposing new state). Update (Γu) controls **final mixing** (how much of the candidate to actually use).

### Quick Recall Box
```
📌 Two gates: Γu (update), Γr (reset); both use sigmoid
📌 c<t> = Γu ⊙ c̃ + (1-Γu) ⊙ c<t-1>  — the KEY equation
📌 Γu≈0 → keep old state (gradient highway); Γu≈1 → use new candidate
📌 Gotcha: Reset gate affects candidate; Update gate affects final state
📌 MCQ tip: GRU has 2 gates; LSTM has 3 gates + separate cell state
```

---

## 7. Long Short-Term Memory (LSTM) ⭐ CRITICAL

### Concept Header
**LSTM → 3 gates + cell state → Most powerful RNN variant → Industry standard**

### Intuition
LSTM is more powerful than GRU. It maintains a separate **cell state** c (long-term memory) and **hidden state** a (short-term/output). Three gates control the cell state: **forget gate** (what to erase), **input/update gate** (what to write), **output gate** (what to expose as hidden state).

### Architecture Diagram

```
                    c<t-1> ─────────────────────────────────────→ c<t>
                      │           ×              +              │
                      │           ↑              ↑              │
                      │      ┌────────┐    ┌──────────┐         │
                      │      │Forget  │    │  Γu ⊙ c̃  │         │
                      │      │Gate Γf │    │(update×  │         │
                      │      └────────┘    │candidate)│         │
                      │           ↑        └──────────┘         │
                      │     σ(Wf[a,x]+bf)       ↑              │
                      │                    Γu    c̃<t>           ↓
                      │                    ↑       ↑          ┌──────┐
                      │              σ(Wu[a,x]+bu) │          │Γo ⊙  │
                      │                    tanh(Wc[a,x]+bc)   │tanh(c)│
                      │                                       └───┬──┘
                 a<t-1>────────────────────────────────────────→ a<t>
                      ↑                                          ↑
                      │                                     Γo = σ(Wo[a,x]+bo)
                    x<t>                                    (Output gate)
```

### Full Mathematical Derivation — All 4 Components

**1. Forget Gate (what to erase from cell state):**
```
┌──────────────────────────────────────────────────────────────┐
│  Gamma_f = sigma(Wf * [a<t-1>, x<t>] + bf)                  │
└──────────────────────────────────────────────────────────────┘
```

**2. Update/Input Gate (what to write to cell state):**
```
┌──────────────────────────────────────────────────────────────┐
│  Gamma_u = sigma(Wu * [a<t-1>, x<t>] + bu)                  │
└──────────────────────────────────────────────────────────────┘
```

**3. Candidate cell state (what to potentially write):**
```
┌──────────────────────────────────────────────────────────────┐
│  c_tilde<t> = tanh(Wc * [a<t-1>, x<t>] + bc)                │
└──────────────────────────────────────────────────────────────┘
```

**4. New cell state (forget old + add new):**
```
┌──────────────────────────────────────────────────────────────┐
│  c<t> = Gamma_f (*) c<t-1> + Gamma_u (*) c_tilde<t>         │
└──────────────────────────────────────────────────────────────┘
```

**5. Output Gate (what to expose as hidden state):**
```
┌──────────────────────────────────────────────────────────────┐
│  Gamma_o = sigma(Wo * [a<t-1>, x<t>] + bo)                  │
└──────────────────────────────────────────────────────────────┘
```

**6. Hidden state (short-term memory / output):**
```
┌──────────────────────────────────────────────────────────────┐
│  a<t> = Gamma_o (*) tanh(c<t>)                              │
└──────────────────────────────────────────────────────────────┘
```

### Gate Summary Table

| Gate | Formula | Activation | What it controls |
|------|---------|------------|-----------------|
| Forget Γf | σ(Wf[a,x]+bf) | sigmoid → [0,1] | How much of c<t-1> to KEEP |
| Update Γu | σ(Wu[a,x]+bu) | sigmoid → [0,1] | How much of c̃ to WRITE |
| Candidate c̃ | tanh(Wc[a,x]+bc) | tanh → [-1,1] | WHAT to write (content) |
| Output Γo | σ(Wo[a,x]+bo) | sigmoid → [0,1] | How much of c to EXPOSE as a |

### LSTM Gradient Flow — Why It Solves Vanishing Gradient

```
∂c<t>/∂c<t-1> = Γf  (the forget gate value!)

For long-term memory: Γf ≈ 1
→ ∂c<t>/∂c<t-1> ≈ 1
→ Gradient flows unchanged through many timesteps!

Unlike vanilla RNN where gradient = product of weight matrices,
LSTM gradient = product of GATE VALUES (can be tuned near 1).
```

### LSTM vs GRU Comparison

| Property | GRU | LSTM |
|----------|-----|------|
| Gates | 2 (update, reset) | 3 (forget, update, output) |
| Cell state | c = a (same) | c ≠ a (separate) |
| Parameters | Fewer (~⅔ of LSTM) | More |
| Performance | Comparable | Slightly better on long sequences |
| Training speed | Faster | Slower |
| Simpler | ✅ | ❌ |

### Solved Practice Examples

**Type A — Numerical Trace-Through:**

*Q: LSTM with 1D cell & hidden state. c<0>=0, a<0>=0, x<1>=1.*
```
Given (simplified scalar weights):
  Wf=1.0, bf=-1.0    → Forget gate
  Wu=0.5, bu=0.0     → Update gate
  Wc=0.8, bc=0.0     → Candidate
  Wo=0.7, bo=0.5     → Output gate

Step 1: All gates take input [a<0>, x<1>] = [0, 1]

Γf = σ(1.0×0 + 1.0×1 + (-1.0)) = σ(0) = 0.5
Γu = σ(0.5×0 + 0.5×1 + 0) = σ(0.5) = 0.622
c̃ = tanh(0.8×0 + 0.8×1 + 0) = tanh(0.8) = 0.664
Γo = σ(0.7×0 + 0.7×1 + 0.5) = σ(1.2) = 0.769

Step 2: Cell state
c<1> = 0.5 × 0 + 0.622 × 0.664 = 0 + 0.413 = 0.413

Step 3: Hidden state
a<1> = 0.769 × tanh(0.413) = 0.769 × 0.392 = 0.302
```

**Type B — Derivation:**

*Q: Derive the gradient ∂L/∂c<t-1> in terms of ∂L/∂c<t> for an LSTM.*
```
c<t> = Γf ⊙ c<t-1> + Γu ⊙ c̃<t>

∂c<t>/∂c<t-1> = Γf  (treating gates as constant w.r.t. c<t-1>)

Therefore:
∂L/∂c<t-1> = ∂L/∂c<t> · Γf

If Γf ≈ 1, gradient passes through unchanged → no vanishing!
If Γf ≈ 0, gradient is blocked → cell "forgets" that information. ∎
```

**Type C — MCQ:**

*Q: In an LSTM, the forget gate close to 1.0 means:*
- (A) Forget everything ❌ (Counter-intuitive! Γf=1 means KEEP, Γf=0 means forget)
- (B) Remember/keep the previous cell state ✅ (c<t> = 1·c<t-1> + Γu·c̃ → keeps old memory)
- (C) Output everything ❌ (That's the output gate)
- (D) Update everything ❌ (That's the update gate)

*Q: LSTM has how many learnable weight matrices?*
- (A) 3 ❌ (Three gates but four weight matrices total)
- (B) 4 ✅ (Wf, Wu, Wc, Wo — one per gate + candidate)
- (C) 8 ❌ (Each W could be split into Wa and Wx parts, but they're typically combined)
- (D) 1 ❌ (Not shared)

### Common Mistakes
❌ Naming the forget gate: Γf = 1 means **KEEP** (confusing name!). Think of it as "the keep gate." Γf = 0 means forget.

❌ Confusing cell state and hidden state. Cell state c = long-term memory (internal). Hidden state a = what's exposed to the next layer and used for output.

### Quick Recall Box
```
📌 c<t> = Γf ⊙ c<t-1> + Γu ⊙ c̃<t>  — THE core equation
📌 a<t> = Γo ⊙ tanh(c<t>)  — output/hidden state
📌 3 gates (forget, update, output) + candidate, all use sigmoid except c̃ uses tanh
📌 Gotcha: Γf=1 means KEEP (not forget!); cell state ≠ hidden state
📌 MCQ tip: LSTM = 3 gates + separate cell state; GRU = 2 gates, c=a
```

---

## 8. Bidirectional RNN (BRNN)

### Concept Header
**BRNN → Forward + Backward pass → Uses both past AND future context**

### Intuition
Standard RNN only sees past context (left-to-right). But in tasks like NER or translation, future words help too. BRNN runs **two separate RNNs**: one forward (left→right) and one backward (right→left), then combines their hidden states at each timestep.

### Architecture Diagram
```
Forward:   →a<1>  →a<2>  →a<3>  →a<4>
             ↑      ↑      ↑      ↑
x<1>──→ RNN_f ──→RNN_f──→RNN_f──→RNN_f
                                           → Concat → ŷ<t>
x<4>──→ RNN_b ──→RNN_b──→RNN_b──→RNN_b
             ↓      ↓      ↓      ↓
Backward:  ←a<4>  ←a<3>  ←a<2>  ←a<1>

ŷ<t> = g(Wy[→a<t>; ←a<t>] + by)
       ↑ concatenation of forward and backward hidden states
```

### Mathematical Formulation
```
┌──────────────────────────────────────────────────────────────────┐
│  y_hat<t> = g( Wy * [a_forward<t>; a_backward<t>] + by )      │
│                                                                  │
│  Where:                                                          │
│    [ ; ] = concatenation of forward and backward states          │
└──────────────────────────────────────────────────────────────────┘
```

### Key Exam Points
- ❓ *Can BRNN do real-time speech recognition?* → No! Needs the full sequence first (backward pass requires future)
- ❓ *Output dimension?* → Wy has shape (n_y, 2·n_a) because forward and backward states are concatenated

### Quick Recall Box
```
📌 Two RNNs: forward (L→R) + backward (R→L), outputs concatenated
📌 ŷ<t> uses [→a<t>; ←a<t>] (2× hidden size)
📌 Sees FULL context (past + future) at every timestep
📌 Gotcha: Can't be used for real-time applications (needs entire sequence)
📌 MCQ tip: BRNN doubles the effective hidden size
```

---

## 9. Deep RNNs

### Concept Header
**Deep RNN → Multiple RNN layers stacked → More representational power**

### Architecture Diagram
```
Layer 3: a[3]<1>─→a[3]<2>─→a[3]<3>─→a[3]<4>  ─→ ŷ<1> ŷ<2> ŷ<3> ŷ<4>
             ↑        ↑        ↑        ↑
Layer 2: a[2]<1>─→a[2]<2>─→a[2]<3>─→a[2]<4>
             ↑        ↑        ↑        ↑
Layer 1: a[1]<1>─→a[1]<2>─→a[1]<3>─→a[1]<4>
             ↑        ↑        ↑        ↑
           x<1>     x<2>     x<3>     x<4>

a[l]<t> = g(Wa[l] · [a[l]<t-1>, a[l-1]<t>] + ba[l])
```

### Key Points
- RNNs are rarely very deep (3 layers is already "deep" for RNNs)
- Each layer can be LSTM, GRU, or vanilla RNN
- Can add regular (non-recurrent) deep layers on top of the last RNN layer

### Quick Recall Box
```
📌 Stack multiple RNN layers; 3 layers = "deep" for RNNs
📌 a[l]<t> depends on a[l]<t-1> (same layer, prev time) + a[l-1]<t> (prev layer, same time)
📌 Much more expensive to train than deep CNNs
📌 Gotcha: 3 layers is already deep for RNNs (vs 100+ for CNNs)
📌 MCQ tip: Can stack regular FC layers on top of RNN layers
```
