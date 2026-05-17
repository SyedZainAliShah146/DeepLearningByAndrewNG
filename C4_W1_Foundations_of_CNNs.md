# Course 4 — Week 1: Foundations of Convolutional Neural Networks

---

## 1. Computer Vision & Why CNNs

### Concept Header
**Computer Vision Problems → Motivation for CNNs → Why fully-connected layers fail for images**

### Intuition
Images are large (e.g., 1000×1000×3 = 3 million features). A fully-connected layer with 1000 hidden units would need 3 billion parameters — impossible to train. CNNs exploit **spatial structure**: nearby pixels are related, and the same pattern (edge, corner) can appear anywhere in the image.

### Key Exam Points
- ❓ *Why not use a standard NN for images?* → Too many parameters, no spatial invariance
- ❓ *Three CV tasks in order of complexity?* → Classification → Detection → Segmentation
- ❓ *What makes CNNs parameter-efficient?* → Parameter sharing + sparsity of connections

---

## 2. Edge Detection & Convolution Operation

### Concept Header
**Convolution Operation → Foundation of CNNs → How filters detect features (edges, textures)**

### Intuition
A convolution slides a small filter (kernel) over an image, computing element-wise multiplication and summation at each position. Different filters detect different features: vertical edges, horizontal edges, etc. The network **learns** the optimal filter values during training.

### Architecture / Operation Diagram
```
Input Image (6×6)          Filter (3×3)         Output (4×4)
┌─────────────────┐       ┌───────────┐       ┌─────────────┐
│ 3  0  1  2  7  4│       │ 1  0 -1   │       │ -5 -4  0  8 │
│ 1  5  8  9  3  1│   *   │ 1  0 -1   │   =   │-10 -2  2  3 │
│ 2  7  2  5  1  3│       │ 1  0 -1   │       │  0 -2 -4 -7 │
│ 0  1  3  1  7  8│       └───────────┘       │ -3 -2 -3 -16│
│ 4  2  1  6  2  8│                           └─────────────┘
│ 2  4  5  2  3  9│
└─────────────────┘
```

### Full Mathematical Derivation

**Convolution (Cross-Correlation) Formula:**

```
┌─────────────────────────────────────────────────────────────────┐
│  (I * K)[i,j] = SUM(m=0 to f-1) SUM(n=0 to f-1)              │
│                   I[i+m, j+n] * K[m, n]                       │
│                                                               │
│  Where:                                                       │
│    I      = input image (n x n)                               │
│    K      = kernel/filter (f x f)                             │
│    i, j   = position in output                                │
│    m, n   = indices within the filter                         │
│    *      = cross-correlation (not math convolution, no flip) │
└─────────────────────────────────────────────────────────────────┘
```

**Variables:**
- `I` = input image (n × n)
- `K` = kernel/filter (f × f)
- `i, j` = position in output
- `m, n` = indices within the filter
- `*` = cross-correlation (not mathematical convolution — no flipping)

**Output size formula:**

```
┌─────────────────────────────────────┐
│  n_out = n - f + 1                 │
│                                    │
│  Where:                            │
│    n     = input size              │
│    f     = filter size             │
│    n_out = output size             │
└─────────────────────────────────────┘
```

For an n×n input with f×f filter: output = (n − f + 1) × (n − f + 1)

### Solved Practice Examples

**Type A — Numerical:**

*Q: Compute the top-left element of the convolution output for the diagram above.*

```
Position (0,0):
  3×1 + 0×0 + 1×(-1)
+ 1×1 + 5×0 + 8×(-1)
+ 2×1 + 7×0 + 2×(-1)

= (3 + 0 - 1) + (1 + 0 - 8) + (2 + 0 - 2)
= 2 + (-7) + 0
= -5  ✓
```

**Type B — Derivation:**

*Q: Derive the output dimensions of a convolution with input 10×10, filter 4×4, no padding, stride 1.*

```
n_out = n - f + 1 = 10 - 4 + 1 = 7
Output: 7 × 7
```

**Type C — MCQ:**

*Q: In the context of CNNs, "convolution" actually computes:*
- (A) Mathematical convolution with kernel flipping ❌ (This is true math convolution, not what CNNs use)
- (B) Cross-correlation without kernel flipping ✅ (CNNs compute cross-correlation; the kernel is learned so flipping is irrelevant)
- (C) Dot product of flattened vectors ❌ (This would be a fully-connected operation)
- (D) Element-wise multiplication ❌ (Hadamard product, not convolution)

### Common Mistakes
❌ Students flip the filter (true mathematical convolution). In deep learning, we do **cross-correlation** — no flipping. The distinction doesn't matter because filters are learned.

### Quick Recall Box
```
📌 Formula: output_size = n - f + 1
📌 Intuition: Slide filter over image, multiply-and-sum at each position
📌 Shape rule: (n×n) * (f×f) → ((n-f+1) × (n-f+1))
📌 Gotcha: DL "convolution" = cross-correlation (no flip)
📌 MCQ tip: If asked about edge detection, vertical edge filter = [[1,0,-1],[1,0,-1],[1,0,-1]]
```

---

## 3. Padding

### Concept Header
**Padding → Preserves spatial dimensions → Prevents shrinking & uses border pixels**

### Intuition
Without padding, every convolution shrinks the output. Also, corner/edge pixels contribute to fewer outputs than center pixels. Padding adds zeros around the input border, solving both problems.

### Mathematical Derivation

**Output size with padding:**

```
┌─────────────────────────────────────┐
│  n_out = n + 2p - f + 1            │
│                                    │
│  Where:                            │
│    n     = input size              │
│    p     = padding                 │
│    f     = filter size             │
│    n_out = output size             │
└─────────────────────────────────────┘
```

- `p` = number of pixels padded on each side

**Two conventions:**

| Type | Padding `p` | Output Size | When to Use |
|------|------------|-------------|-------------|
| **Valid** | p = 0 | n − f + 1 | No padding |
| **Same** | p = (f−1)/2 | n | Output = Input size |

**Derivation of "Same" padding:**
```
Want: n + 2p - f + 1 = n
→ 2p = f - 1
→ p = (f - 1) / 2
This is why f is almost always odd (3, 5, 7) — so p is an integer.
```

### Solved Practice Examples

**Type A — Numerical:**

*Q: Input 8×8, filter 5×5, same padding. What is p and output size?*
```
p = (5 - 1) / 2 = 2
n_out = 8 + 2(2) - 5 + 1 = 8 + 4 - 5 + 1 = 8
Output: 8 × 8  ✓ (same as input)
```

**Type B — Derivation:**

*Q: Prove that for "same" convolution, filter size f must be odd.*
```
For same padding: p = (f - 1) / 2
p must be a non-negative integer.
If f is even: (f-1) is odd, (f-1)/2 is not an integer → invalid.
If f is odd: (f-1) is even, (f-1)/2 is an integer → valid. ∎
```

**Type C — MCQ:**

*Q: With valid convolution (no padding), what happens to image dimensions?*
- (A) Stay the same ❌ (That's "same" convolution with appropriate padding)
- (B) Shrink by (f−1) per side ✅ (n → n−f+1, which loses f−1 pixels)
- (C) Shrink by f per side ❌ (Off by one)
- (D) Double in size ❌ (Padding adds pixels but never doubles)

### Common Mistakes
❌ Using `p = f/2` instead of `p = (f-1)/2`. 
- Wrong: f=5, p=5/2=2.5 → non-integer!
- Correct: f=5, p=(5-1)/2=2 ✓

### Quick Recall Box
```
📌 Formula: n_out = n + 2p - f + 1
📌 Intuition: Padding preserves size + gives border pixels equal importance
📌 Shape rule: Same padding → p = (f-1)/2, f must be odd
📌 Gotcha: "Valid" = no padding (counter-intuitive name)
📌 MCQ tip: If output size = input size, it's "same" padding
```

---

## 4. Strided Convolution

### Concept Header
**Stride → Controls step size of filter → Downsamples the feature map**

### Intuition
Instead of moving the filter 1 pixel at a time, stride `s` moves it `s` pixels. This reduces the spatial dimensions more aggressively than just the filter size, and is an alternative to pooling for downsampling.

### Mathematical Derivation

**Output size with padding and stride:**

```
┌──────────────────────────────────────────────────┐
│  n_out = floor( (n + 2p - f) / s ) + 1           │
│                                                  │
│  Where:                                          │
│    n     = input size                            │
│    p     = padding                               │
│    f     = filter size                           │
│    s     = stride                                │
│    floor = round down to nearest integer         │
└──────────────────────────────────────────────────┘
```

- `s` = stride
- `⌊ ⌋` = floor function (round down)

**Why floor?** If the filter doesn't perfectly fit, we simply don't apply it at that position (the filter must be fully contained within the padded input).

### Solved Practice Examples

**Type A — Numerical:**

*Q: Input 7×7, filter 3×3, stride 2, padding 1. What is the output size?*
```
n_out = floor((7 + 2(1) - 3) / 2) + 1
      = floor((7 + 2 - 3) / 2) + 1
      = floor(6 / 2) + 1
      = floor(3) + 1
      = 3 + 1
      = 4
Output: 4 × 4
```

*Q: Input 32×32, filter 5×5, stride 2, padding 0. Output size?*
```
n_out = floor((32 + 0 - 5) / 2) + 1
      = floor(27 / 2) + 1
      = 13 + 1
      = 14
Output: 14 × 14
```

**Type C — MCQ:**

*Q: Increasing stride from 1 to 2 in a convolutional layer will:*
- (A) Double the output spatial size ❌ (It reduces, not increases)
- (B) Roughly halve the output spatial size ✅ (Stride 2 ≈ halves each dimension)
- (C) Not affect the output size ❌ (Stride directly affects output size)
- (D) Double the number of parameters ❌ (Stride doesn't change filter size/params)

### Common Mistakes
❌ Forgetting the floor function. If (n + 2p - f) / s is not an integer, you must floor it!
- Wrong: (7 + 0 - 3)/2 + 1 = 2 + 1 = 3 → looks right here but...
- Consider: (7 + 0 - 3)/3 + 1 = 1.33 + 1 = 2.33 → must floor to 1, then +1 = 2

### Quick Recall Box
```
📌 Formula: n_out = floor((n + 2p - f) / s) + 1
📌 Intuition: Stride = step size; bigger stride → smaller output → faster computation
📌 Shape rule: Stride 2 roughly halves spatial dimensions
📌 Gotcha: Always floor before adding 1
📌 MCQ tip: Stride affects output size but NOT number of parameters
```

---

## 5. Convolutions Over Volume (3D Convolution)

### Concept Header
**3D Convolution → Extends 2D to multi-channel inputs → Foundation of deep CNN layers**

### Intuition
A color image has 3 channels (RGB). The filter must also have 3 channels: (f × f × n_c). The filter slides across height and width (not depth), producing a single 2D output. To detect multiple features, use multiple filters — each produces one output channel.

### Architecture Diagram
```
Input Volume:          Filter:              Output:
(n_H × n_W × n_c)     (f × f × n_c)        (n_out × n_out × 1)
                                             per filter

Example:
(6 × 6 × 3)     *     (3 × 3 × 3)    =     (4 × 4 × 1)

With n_c' filters:
(6 × 6 × 3)     *   2 filters(3×3×3)  =     (4 × 4 × 2)
                     ↑ n_c' = 2              ↑ 2 output channels
```

### Mathematical Derivation

**Single position computation:**

```
┌─────────────────────────────────────────────────────────────────────┐
│  z[i,j] = SUM(c=0 to n_c-1) SUM(m=0 to f-1) SUM(n=0 to f-1)     │
│              x[i+m, j+n, c] * w[m, n, c]  +  b                   │
│                                                                   │
│  Where:                                                           │
│    x      = input volume                                          │
│    w      = filter weights                                        │
│    b      = bias                                                  │
│    n_c    = number of input channels                              │
│    f      = filter spatial size                                   │
└─────────────────────────────────────────────────────────────────────┘
```

**General dimension formula:**

| | Input | Filter (each) | Output |
|---|---|---|---|
| Height | n_H | f | ⌊(n_H + 2p − f)/s⌋ + 1 |
| Width | n_W | f | ⌊(n_W + 2p − f)/s⌋ + 1 |
| Channels | n_c | n_c (must match!) | n_c' (= number of filters) |

**Number of parameters per layer:**

```
┌─────────────────────────────────────────────────┐
│  params = n_c' x (f x f x n_c + 1)             │
│                                                 │
│  Where:                                         │
│    n_c'  = number of filters (output channels)  │
│    f     = filter spatial size                  │
│    n_c   = number of input channels             │
│    +1    = bias per filter                      │
└─────────────────────────────────────────────────┘
```
(+1 for bias per filter)

### Solved Practice Examples

**Type A — Numerical:**

*Q: Input 28×28×3, ten 5×5 filters, stride 1, padding 0. What is the output shape and number of parameters?*
```
Output height = (28 + 0 - 5)/1 + 1 = 24
Output width  = (28 + 0 - 5)/1 + 1 = 24
Output channels = 10 (number of filters)
Output shape: 24 × 24 × 10

Parameters per filter = 5 × 5 × 3 + 1 = 76
Total parameters = 10 × 76 = 760
```

**Type C — MCQ:**

*Q: The number of channels in a convolutional filter must equal:*
- (A) The number of filters in the layer ❌ (That determines output channels)
- (B) The number of channels in the input ✅ (Filter depth = input depth, always)
- (C) The spatial size of the filter ❌ (f is independent of n_c)
- (D) The stride value ❌ (Stride is unrelated)

### Common Mistakes
❌ Confusing filter depth with number of filters. Filter depth = input channels (must match). Number of filters = output channels (you choose).

### Quick Recall Box
```
📌 Formula: params = n_c' × (f × f × n_c + 1)
📌 Intuition: Each filter spans ALL input channels but produces ONE output channel
📌 Shape rule: (n_H × n_W × n_c) → (n_H' × n_W' × n_c'), where n_c' = # filters
📌 Gotcha: Filter depth MUST equal input channels (not a choice)
📌 MCQ tip: # of parameters is independent of input spatial size (key advantage!)
```

---

## 6. One Layer of a CNN

### Concept Header
**CNN Layer → Conv + Bias + Activation → Analogous to z = Wx + b, a = g(z)**

### Intuition
A single convolutional layer applies filters (= weights), adds biases, then passes through a non-linearity (usually ReLU). This is exactly like a dense layer but with weight sharing and local connectivity.

### Architecture Diagram
```
Input a[l-1]  →  Convolve with W[l]  →  Add b[l]  →  Apply g(·)  →  Output a[l]
(n_H × n_W × n_c)  (f × f × n_c × n_c')        (n_H' × n_W' × n_c')

Standard NN analogy:
z[l] = W[l] · a[l-1] + b[l]
a[l] = g(z[l])
```

### Notation Summary Table

| Symbol | Meaning | Shape |
|--------|---------|-------|
| f^[l] | filter size | scalar |
| p^[l] | padding | scalar |
| s^[l] | stride | scalar |
| n_c^[l] | # of filters | scalar |
| W^[l] | weights | f^[l] × f^[l] × n_c^[l-1] × n_c^[l] |
| b^[l] | biases | 1 × 1 × 1 × n_c^[l] |
| a^[l] | activations | n_H^[l] × n_W^[l] × n_c^[l] |

### Key Exam Points
- ❓ *How many parameters in a conv layer?* → n_c' × (f × f × n_c + 1), **independent** of input size!
- ❓ *CNN analogy to standard NN?* → Filters = Weights, applied locally with parameter sharing
- ❓ *Why is # params independent of input size?* → Parameter sharing: same filter applied everywhere

---

## 7. Pooling Layers

### Concept Header
**Pooling → Downsamples feature maps → Reduces computation & provides translation invariance**

### Intuition
Pooling takes a region of the feature map and compresses it to a single value. **Max pooling** takes the maximum (preserving detected features). **Average pooling** takes the mean (sometimes used as the final layer). Pooling has **no learnable parameters**.

### Architecture Diagram
```
Max Pooling (f=2, s=2):         Average Pooling (f=2, s=2):
Input (4×4):     Output (2×2):   Input (4×4):     Output (2×2):
┌──┬──┬──┬──┐   ┌──┬──┐         ┌──┬──┬──┬──┐   ┌────┬────┐
│ 1│ 3│ 2│ 1│   │ 9│ 2│         │ 1│ 3│ 2│ 1│   │3.75│1.75│
│ 5│ 9│ 1│ 2│ → │ 6│ 3│         │ 5│ 6│ 1│ 2│ → │4.50│2.25│
│ 2│ 4│ 3│ 1│   └──┴──┘         │ 2│ 4│ 3│ 1│   └────┴────┘
│ 1│ 6│ 2│ 3│                    │ 1│ 6│ 2│ 3│
└──┴──┴──┴──┘                    └──┴──┴──┴──┘
```

### Mathematical Formulation

**Max Pooling:**
```
┌─────────────────────────────────────────────────────────────┐
│  y[i,j] = MAX over m in [0,f), n in [0,f) of               │
│              x[i*s + m, j*s + n]                            │
│                                                             │
│  Where:                                                     │
│    f  = pooling filter size                                 │
│    s  = stride                                              │
└─────────────────────────────────────────────────────────────┘
```

**Average Pooling:**
```
┌─────────────────────────────────────────────────────────────┐
│  y[i,j] = (1 / f^2) * SUM(m=0 to f-1) SUM(n=0 to f-1)     │
│              x[i*s + m, j*s + n]                            │
│                                                             │
│  Where:                                                     │
│    f  = pooling filter size                                 │
│    s  = stride                                              │
└─────────────────────────────────────────────────────────────┘
```

**Output size:** Same formula as convolution:
```
┌──────────────────────────────────────────────────┐
│  n_out = floor( (n + 2p - f) / s ) + 1           │
└──────────────────────────────────────────────────┘
```

**Key properties:**
- **No parameters to learn** (hyperparameters: f, s)
- Applied **independently** to each channel
- Output channels = Input channels (doesn't change depth)

### Solved Practice Examples

**Type A — Numerical:**

*Q: Max pool with f=2, s=2 on the matrix [[1,3,2,1],[5,9,1,2],[2,4,3,1],[1,6,2,3]]. Show the output.*
```
Top-left (rows 0-1, cols 0-1): max(1,3,5,9) = 9
Top-right (rows 0-1, cols 2-3): max(2,1,1,2) = 2
Bottom-left (rows 2-3, cols 0-1): max(2,4,1,6) = 6
Bottom-right (rows 2-3, cols 2-3): max(3,1,2,3) = 3

Output: [[9, 2],
         [6, 3]]
```

*Q: Input 14×14×32, max pool f=2, s=2. Output?*
```
n_out = floor((14 - 2)/2) + 1 = 6 + 1 = 7
Output: 7 × 7 × 32  (channels unchanged!)
```

**Type C — MCQ:**

*Q: Which statement about pooling layers is TRUE?*
- (A) Max pooling has learnable parameters ❌ (Pooling has zero learnable params)
- (B) Pooling changes the number of channels ❌ (Applied per-channel, depth unchanged)
- (C) Max pooling provides some translation invariance ✅ (Small shifts don't change the max in a region)
- (D) Average pooling is always preferred over max pooling ❌ (Max pooling is far more common; avg sometimes used at the end)

### Common Mistakes
❌ Thinking pooling reduces channels. It does NOT — it only reduces spatial dimensions (H, W). Channels stay the same!

### Quick Recall Box
```
📌 Formula: Same as conv: floor((n + 2p - f) / s) + 1
📌 Intuition: Max pool = "is this feature present anywhere in this region?"
📌 Shape rule: (n_H × n_W × n_c) → (n_H' × n_W' × n_c) — channels unchanged
📌 Gotcha: Pooling has ZERO learnable parameters
📌 MCQ tip: Most common config: f=2, s=2 (halves spatial dims)
```

---

## 8. Full CNN Example (Putting It Together)

### Concept Header
**CNN Architecture → CONV → POOL → CONV → POOL → FC → FC → Softmax**

### Architecture Diagram — Typical CNN

```
Input          CONV1        POOL1       CONV2        POOL2       FC3     FC4   Softmax
32×32×3  →  28×28×8   →  14×14×8  →  10×10×16  →  5×5×16  →  400→120 →120→84→ 10
           f=5,s=1      f=2,s=2     f=5,s=1      f=2,s=2      FC       FC    output
           8 filters                 16 filters
```

### Trace-Through Example (with parameters count):

```
Layer           | Shape         | Parameters
───────────────-┼───────────────┼────────────────
Input           | 32×32×3       | 0
CONV1 (f=5,n=8) | 28×28×8       | 8×(5×5×3+1) = 608
POOL1 (f=2,s=2) | 14×14×8       | 0 (no params!)
CONV2 (f=5,n=16)| 10×10×16      | 16×(5×5×8+1) = 3,216
POOL2 (f=2,s=2) | 5×5×16        | 0
Flatten         | 400           | 0
FC3             | 120           | 400×120+120 = 48,120
FC4             | 84            | 120×84+84 = 10,164
Softmax         | 10            | 84×10+10 = 850
───────────────-┼───────────────┼────────────────
Total           |               | 62,958
```

### Key Observations:
1. Spatial dimensions (H, W) **decrease** through the network
2. Number of channels **increases** through the network
3. CONV layers have **few** parameters; FC layers have **most** parameters
4. Pooling layers have **zero** parameters
5. Convention: CONV + POOL together = one "layer"

### Key Exam Points
- ❓ *Where are most parameters?* → In the fully connected layers
- ❓ *What trend do you see in H/W vs channels?* → H,W decrease; channels increase
- ❓ *Why flatten before FC?* → FC expects a 1D vector, not a 3D volume

### Quick Recall Box
```
📌 Pattern: [CONV → RELU → POOL] × N → FLATTEN → [FC → RELU] × M → SOFTMAX
📌 Intuition: Conv layers extract features; FC layers do classification
📌 Shape rule: Spatial dims shrink, channel count grows
📌 Gotcha: Most params are in FC layers, not conv layers
📌 MCQ tip: A "layer" with learnable params = CONV or FC (not pooling)
```

---

## 9. Why Convolutions? (Parameter Sharing & Sparsity)

### Concept Header
**Advantages of Convolution → Parameter Sharing + Sparse Connections → Makes CNNs tractable**

### Intuition
Two key ideas make CNNs work:
1. **Parameter sharing**: A feature detector (filter) useful in one part of the image is probably useful in other parts too. One filter is reused everywhere.
2. **Sparsity of connections**: Each output value depends only on a small local region of the input, not the entire image.

### Comparison

| Property | Fully Connected | Convolution |
|----------|----------------|-------------|
| Parameters (32×32×3 → 28×28×8) | 32×32×3 × 28×28×8 ≈ **19M** | 8 × (5×5×3+1) = **608** |
| Each output depends on | All inputs | Local patch only |
| Translation invariance | No | Yes (same filter everywhere) |

### Key Exam Points
- ❓ *Two key properties of convolutions?* → Parameter sharing & sparse connections
- ❓ *What is translation invariance?* → Same filter detects same feature regardless of position
- ❓ *Why do CNNs need less data than dense nets?* → Far fewer parameters + built-in priors about spatial structure

### Quick Recall Box
```
📌 Two properties: Parameter sharing + Sparsity of connections
📌 Intuition: A vertical edge detector works everywhere → share the params
📌 Benefit: Orders of magnitude fewer parameters than FC
📌 Gotcha: CNNs are NOT fully translation invariant (pooling helps but doesn't guarantee)
📌 MCQ tip: Parameter sharing = why # params doesn't depend on input size
```
