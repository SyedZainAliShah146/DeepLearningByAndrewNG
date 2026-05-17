# Course 4 — Week 2: Classic CNN Architectures & Practical Advice

---

## 1. LeNet-5 (1998, LeCun)

### Concept Header
**LeNet-5 → First successful CNN → Handwritten digit recognition (MNIST)**

### Intuition
The grandfather of all CNNs. Used for reading handwritten digits on checks. Small by today's standards (~60K params), but established the CONV → POOL → CONV → POOL → FC pattern that all modern CNNs follow.

### Architecture Diagram
```
Input      CONV1      POOL1      CONV2      POOL2     FC3    FC4   Output
32×32×1 → 28×28×6 → 14×14×6 → 10×10×16 → 5×5×16 → 120 → 84 → 10
          f=5,s=1   f=2,s=2   f=5,s=1    f=2,s=2   FC    FC   softmax
          6 filters            16 filters

Parameters breakdown:
CONV1: 6×(5×5×1+1)   = 156
CONV2: 16×(5×5×6+1)  = 2,416
FC3:   400×120+120    = 48,120
FC4:   120×84+84      = 10,164
Output: 84×10+10      = 850
Total: ~61,706
```

### Key Differences from Modern CNNs
| Feature | LeNet-5 | Modern CNNs |
|---------|---------|-------------|
| Activation | sigmoid/tanh | ReLU |
| Pooling | average pooling | max pooling |
| Size | ~60K params | millions/billions |
| Non-linearity after pool | Yes (unusual) | No |

### Quick Recall Box
```
📌 Architecture: CONV→POOL→CONV→POOL→FC→FC→Output
📌 Key: First practical CNN, established the standard pattern
📌 ~60K parameters, used sigmoid/tanh (not ReLU)
📌 Gotcha: Used average pooling, not max pooling
📌 MCQ tip: LeNet is the smallest classic architecture
```

---

## 2. AlexNet (2012, Krizhevsky)

### Concept Header
**AlexNet → First CNN to win ImageNet → Sparked the deep learning revolution**

### Intuition
Similar structure to LeNet but much deeper and wider. Key innovations: used **ReLU** (faster training), **dropout** (regularization), trained on **GPUs**, and used **data augmentation**. Won ImageNet 2012 by a huge margin, proving deep learning works at scale.

### Architecture Diagram
```
Input        CONV1           POOL1        CONV2        POOL2
227×227×3 → 55×55×96   →  27×27×96  → 27×27×256 → 13×13×256
             f=11,s=4       f=3,s=2     f=5,s=1,p=2  f=3,s=2

CONV3          CONV4          CONV5        POOL5
13×13×384  → 13×13×384  → 13×13×256 → 6×6×256
f=3,s=1,p=1  f=3,s=1,p=1  f=3,s=1,p=1   f=3,s=2

FC6       FC7       FC8
9216→4096→4096→1000 (softmax)

Total parameters: ~60 million
```

### Key Innovations
1. **ReLU activation** — Faster than sigmoid/tanh, avoids vanishing gradient
2. **Dropout** (p=0.5) — Regularization in FC layers
3. **Data augmentation** — Random crops, horizontal flips, color jittering
4. **GPU training** — Split across 2 GPUs (first major GPU-trained network)
5. **Local Response Normalization (LRN)** — Not used anymore (BatchNorm replaced it)

### Solved Practice Examples

**Type A — Numerical:**

*Q: Verify CONV1 output dimensions. Input 227×227×3, f=11, s=4, p=0.*
```
n_out = floor((227 - 11) / 4) + 1 = floor(216/4) + 1 = 54 + 1 = 55
Output: 55 × 55 × 96  ✓
```

**Type C — MCQ:**

*Q: What was AlexNet's most important contribution to deep learning?*
- (A) Invented the convolution operation ❌ (LeNet did this earlier)
- (B) Showed deep CNNs can win large-scale image classification ✅ (Won ImageNet 2012, sparking the DL revolution)
- (C) Invented batch normalization ❌ (That was 2015, Ioffe & Szegedy)
- (D) First to use average pooling ❌ (LeNet used avg pooling; AlexNet used max)

### Quick Recall Box
```
📌 Architecture: 5 CONV + 3 FC, ~60M params
📌 Key: ReLU + Dropout + GPU + Data Augmentation
📌 Won ImageNet 2012, started the deep learning era
📌 Gotcha: LRN is no longer used (replaced by BatchNorm)
📌 MCQ tip: AlexNet ≈ "bigger LeNet with ReLU and dropout"
```

---

## 3. VGG-16 (2014, Simonyan & Zisserman)

### Concept Header
**VGG-16 → Simplicity through uniformity → Only 3×3 filters, double channels at each stage**

### Intuition
VGG's insight: use the **same small filter (3×3)** everywhere and just go deeper. Two 3×3 convolutions have the same receptive field as one 5×5, but with more non-linearity and fewer parameters. The architecture follows a simple rule: after each pooling, **double the number of filters** (64 → 128 → 256 → 512).

### Architecture Diagram
```
Input: 224×224×3

Block 1: [CONV3-64] × 2 → POOL → 112×112×64
Block 2: [CONV3-128] × 2 → POOL → 56×56×128
Block 3: [CONV3-256] × 3 → POOL → 28×28×256
Block 4: [CONV3-512] × 3 → POOL → 14×14×512
Block 5: [CONV3-512] × 3 → POOL → 7×7×512

FC6: 7×7×512=25088 → 4096
FC7: 4096 → 4096
FC8: 4096 → 1000

Total: ~138 million parameters
```

### Why 3×3? (Mathematical Justification)
```
Two 3×3 conv layers:
  Receptive field: 5×5 (same as one 5×5 conv)
  Parameters: 2 × (3×3×C×C) = 18C²
  One 5×5 conv:
  Parameters: 5×5×C×C = 25C²

  → Two 3×3 convs have FEWER params and MORE non-linearity!

Three 3×3 conv layers:
  Receptive field: 7×7
  Parameters: 3 × 9C² = 27C²  vs  one 7×7: 49C²
  → Almost half the parameters!
```

### Solved Practice Examples

**Type A — Numerical:**

*Q: How many parameters in the first FC layer (FC6)?*
```
Input to FC6 = 7 × 7 × 512 = 25,088
FC6 output = 4,096
Parameters = 25,088 × 4,096 + 4,096 = 102,764,544 + 4,096 ≈ 102.8M
(This single layer has ~102M of the total ~138M parameters!)
```

**Type C — MCQ:**

*Q: VGG-16 uses only 3×3 convolutions because:*
- (A) Larger filters cause overfitting ❌ (Partially true but not the main reason)
- (B) Stacking small filters gives same receptive field with fewer params and more non-linearity ✅
- (C) 3×3 is the smallest possible filter ❌ (1×1 exists)
- (D) Larger filters cannot detect edges ❌ (They can, just less efficiently)

### Quick Recall Box
```
📌 Architecture: All 3×3 conv, channels double: 64→128→256→512→512
📌 16 weight layers (13 CONV + 3 FC), ~138M parameters
📌 Key insight: Stack small filters > one large filter
📌 Gotcha: Most params are in the FC layers (~124M of 138M)
📌 MCQ tip: "16" in VGG-16 = 16 layers with learnable weights
```

---

## 4. ResNet (2015, He et al.) ⭐ CRITICAL FOR EXAM

### Concept Header
**Residual Networks → Skip connections → Solves vanishing gradient → Enables very deep networks (100+ layers)**

### Intuition
Deeper networks should be at least as good as shallower ones (the extra layers could just learn identity). But in practice, very deep networks perform **worse** due to vanishing/exploding gradients and optimization difficulty. **Skip connections** (shortcut connections) let the gradient flow directly through the network, enabling training of 100+ layer networks.

### Architecture Diagram — Residual Block

```
                    ┌─────────────────────────────┐
                    │        Skip Connection       │
                    │     (Identity Shortcut)       │
   a[l]            │                               ↓
    │               │                          ┌────┐
    ├───────────────┘                          │ +  │───→ a[l+2] = g(z[l+2] + a[l])
    │                                          └────┘
    ↓                                            ↑
┌──────────┐   ┌──────┐   ┌──────────┐   ┌──────┐
│ Linear   │ → │ ReLU │ → │ Linear   │ → │      │
│z=Wa+b    │   │      │   │z=Wa+b    │   │      │
└──────────┘   └──────┘   └──────────┘   └──────┘
  Layer l                   Layer l+1      (add before ReLU)
```

### Full Mathematical Derivation

**Standard (Plain) Network:**
```
┌─────────────────────────────────────────────────────────────┐
│  a[l+2] = g(W[l+2] * a[l+1] + b[l+2])                      │
└─────────────────────────────────────────────────────────────┘
```

**Residual Network:**
```
┌─────────────────────────────────────────────────────────────┐
│  a[l+2] = g(z[l+2] + a[l])                                  │
│                                                             │
│  Where:                                                     │
│    z[l+2]  = linear output of layer l+2                     │
│    a[l]    = input (skip connection from 2 layers back)      │
│    g       = activation function (ReLU)                     │
└─────────────────────────────────────────────────────────────┘
```

**Why this works — Identity function is easy to learn:**
```
If W[l+2] ≈ 0 and b[l+2] ≈ 0:
  z[l+2] ≈ 0
  a[l+2] = g(0 + a[l]) = g(a[l]) = a[l]  (since a[l] ≥ 0 with ReLU)

→ The residual block learns the IDENTITY function by default!
→ Adding more layers can never hurt performance.
→ The network only needs to learn the RESIDUAL: F(x) = H(x) - x
  where H(x) is the desired mapping.
```

**When dimensions don't match (Projection Shortcut):**
```
┌─────────────────────────────────────────────────────────────┐
│  a[l+2] = g(z[l+2] + Ws * a[l])                             │
│                                                             │
│  Where:                                                     │
│    Ws = projection matrix (1x1 conv) to match dimensions    │
└─────────────────────────────────────────────────────────────┘
```

### ResNet Full Architecture (ResNet-34 example)
```
Input: 224×224×3
┌─────────────────────────────────────────────────────┐
│ CONV 7×7, 64 filters, stride 2 → 112×112×64        │
│ MaxPool 3×3, stride 2          → 56×56×64           │
├─────────────────────────────────────────────────────┤
│ Residual Block × 3 (3×3, 64)   → 56×56×64          │ ←── same dimensions
├─────────────────────────────────────────────────────┤
│ Residual Block × 4 (3×3, 128)  → 28×28×128         │ ←── /2 stride, +channels
├─────────────────────────────────────────────────────┤
│ Residual Block × 6 (3×3, 256)  → 14×14×256         │ ←── /2 stride, +channels
├─────────────────────────────────────────────────────┤
│ Residual Block × 3 (3×3, 512)  → 7×7×512           │ ←── /2 stride, +channels
├─────────────────────────────────────────────────────┤
│ AvgPool → 1×1×512 → FC → 1000 (softmax)            │
└─────────────────────────────────────────────────────┘
```

### Gradient Flow Analysis
```
Plain network gradient: ∂L/∂a[l] = ∂L/∂a[l+2] · (∂a[l+2]/∂a[l+1]) · (∂a[l+1]/∂a[l])
                        → Product of many small terms → vanishes!

ResNet gradient: ∂L/∂a[l] = ∂L/∂a[l+2] · (∂a[l+2]/∂z[l+2] · ∂z[l+2]/∂a[l] + 1)
                             ↑ Note the "+1" from the skip connection!
                → Gradient always has a direct path → never vanishes!
```

### Solved Practice Examples

**Type A — Numerical:**

*Q: In a residual block, a[l] has shape 56×56×64. After two conv layers (3×3, 64 filters, same padding), what is a[l+2]? Show the skip connection addition.*
```
After CONV1: g(W1 * a[l] + b1) → 56×56×64 (same padding preserves dims)
After CONV2: z[l+2] = W2 * a[l+1] + b2 → 56×56×64

Skip: a[l+2] = ReLU(z[l+2] + a[l])
Shapes: 56×56×64 + 56×56×64 = 56×56×64  ✓ (element-wise addition)
```

*Q: a[l] is 56×56×64 but z[l+2] is 28×28×128 (due to stride 2, more filters). How does the skip connection work?*
```
Dimensions don't match! Need a projection shortcut:
a[l+2] = ReLU(z[l+2] + Ws · a[l])

Ws = 1×1 convolution with 128 filters, stride 2
This transforms a[l] from 56×56×64 → 28×28×128
Now addition works: 28×28×128 + 28×28×128 = 28×28×128 ✓
```

**Type B — Derivation:**

*Q: Prove that a ResNet can always do at least as well as a shallower network.*
```
Let the desired output of layers l to l+2 be a[l] (identity).
In a residual block: a[l+2] = g(F(a[l]) + a[l])

If the residual F(a[l]) = 0 (all weights → 0):
  a[l+2] = g(0 + a[l]) = ReLU(a[l]) = a[l]  (since a[l] already passed through ReLU)

Since a residual block can trivially learn the identity:
→ Adding residual blocks cannot decrease performance.
→ In the worst case, extra blocks learn identity → same as shallower network. ∎
```

**Type C — MCQ:**

*Q: Skip connections in ResNet help because they:*
- (A) Add more parameters to the network ❌ (Identity shortcuts add zero parameters)
- (B) Allow gradients to flow directly to earlier layers ✅ (The +1 term in the gradient ensures flow)
- (C) Replace the need for activation functions ❌ (ReLU is still applied after addition)
- (D) Eliminate the need for batch normalization ❌ (ResNet uses BN extensively)

### Common Mistakes
❌ Thinking the skip connection replaces the main path. It's ADDED to it (z + a[l], not one or the other).
- Correct: `a[l+2] = g(z[l+2] + a[l])` — addition, then activation
- Wrong: `a[l+2] = g(z[l+2]) OR a[l]` — this is NOT what happens

### Quick Recall Box
```
📌 Formula: a[l+2] = g(z[l+2] + a[l])
📌 Intuition: Skip connections let gradient flow; network learns residual F(x) = H(x) - x
📌 Shape rule: If dims match → identity shortcut; if not → 1×1 conv projection
📌 Gotcha: Addition happens BEFORE activation, not after
📌 MCQ tip: Skip connections add zero parameters (identity) or few (1×1 conv)
```

---

## 5. 1×1 Convolutions (Network in Network)

### Concept Header
**1×1 Convolution → Pointwise convolution → Changes channel count without changing spatial dims**

### Intuition
A 1×1 convolution looks at a single pixel across ALL channels, computes a weighted sum, and outputs a new value. It's like a fully connected layer applied to each spatial position independently. Main uses: (1) reduce/increase channel count, (2) add non-linearity, (3) cross-channel feature combination.

### Architecture Diagram
```
Input: 28×28×192         1×1 Conv          Output: 28×28×32
                         32 filters
Each filter: 1×1×192     of size 1×1×192

For each spatial position (i,j):
  output[i,j,k] = ReLU(Σ_c input[i,j,c] × w[k,c] + b[k])
  
  → Acts like a FC layer: 192 inputs → 32 outputs (per pixel)
```

### Why It's Useful — Channel Reduction

```
Without 1×1 conv (direct 5×5 conv):
  28×28×192 → [5×5 conv, 32 filters] → 28×28×32
  Parameters: 32 × (5×5×192 + 1) = 153,632

With 1×1 bottleneck:
  28×28×192 → [1×1 conv, 16 filters] → 28×28×16 → [5×5 conv, 32] → 28×28×32
  Parameters: 16×(1×1×192+1) + 32×(5×5×16+1) = 3,088 + 12,832 = 15,920

  → ~10× fewer parameters!
```

### Solved Practice Examples

**Type A — Numerical:**

*Q: Input 14×14×480, apply 1×1 conv with 16 filters. Output? Parameters?*
```
Output: 14×14×16 (spatial dims unchanged, channels → 16)
Parameters: 16 × (1×1×480 + 1) = 16 × 481 = 7,696
```

**Type C — MCQ:**

*Q: A 1×1 convolution does NOT:*
- (A) Change the number of channels ❌ (A 1×1 conv CAN change channels — this is its primary purpose)
- (B) Change the spatial dimensions ✅ (It never changes H or W — correct answer since the Q asks what it does NOT do)
- (C) Add non-linearity ❌ (Followed by ReLU, it adds non-linearity)
- (D) Combine information across channels ❌ (This is exactly what it does)

### Quick Recall Box
```
📌 Formula: 1×1×n_c filter applied per-pixel = FC across channels
📌 Intuition: "Fully connected layer for each pixel, across channels"
📌 Shape rule: n_H × n_W unchanged; n_c → n_c' (you choose)
📌 Gotcha: Not just "multiplying by a scalar" — it's 1×1×n_c, considers ALL input channels
📌 MCQ tip: Key use = dimensionality reduction before expensive convolutions
```

---

## 6. Inception Module & GoogLeNet (2014)

### Concept Header
**Inception → "Let the network decide the filter size" → Parallel 1×1, 3×3, 5×5, pool paths**

### Intuition
Instead of choosing between 1×1, 3×3, or 5×5 convolutions, the Inception module applies **all of them in parallel** and concatenates the results. The network learns which combination of filter sizes works best. Uses 1×1 convolutions as "bottleneck" layers to reduce the computational cost.

### Architecture Diagram — Inception Module
```
              Input (28×28×192)
              ┌────┬────┬────┬────┐
              ↓    ↓    ↓    ↓    │
          ┌──────┐ │  ┌──────┐ ┌──────┐
          │1×1,64│ │  │1×1,96│ │1×1,16│   ┌──────────┐
          └──┬───┘ │  └──┬───┘ └──┬───┘   │MaxPool   │
             │     │     │        │       │ 3×3, s=1 │
             │     │  ┌──┴───┐ ┌──┴───┐   │ same pad │
             │     │  │3×3   │ │5×5   │   └──┬───────┘
             │     │  │128   │ │32    │      │
             │     │  │same  │ │same  │   ┌──┴───┐
             │     │  └──┬───┘ └──┬───┘   │1×1,32│
             │     │     │        │       └──┬───┘
             └──┬──┘─────┘────────┘──────────┘
                │    Channel concatenation
                ↓
          28×28×(64+128+32+32) = 28×28×256
```

### Why Bottleneck? (Computation Cost Analysis)

```
WITHOUT bottleneck (direct 5×5 conv):
  Input: 28×28×192, Apply 32 filters of 5×5×192
  Multiplications: 28 × 28 × 32 × 5 × 5 × 192 = 120,422,400 (~120M)

WITH 1×1 bottleneck:
  Step 1: 28×28×192 → [1×1, 16] → 28×28×16
    Mults: 28 × 28 × 16 × 192 = 2,408,448 (~2.4M)
  Step 2: 28×28×16 → [5×5, 32] → 28×28×32
    Mults: 28 × 28 × 32 × 5 × 5 × 16 = 10,035,200 (~10M)
  Total: ~12.4M

  → ~10× cheaper!
```

### Solved Practice Examples

**Type C — MCQ:**

*Q: The purpose of 1×1 convolutions in the Inception module is:*
- (A) To increase the spatial resolution ❌ (1×1 conv doesn't change spatial dims)
- (B) To reduce the computational cost by reducing channels before expensive convolutions ✅
- (C) To replace pooling layers ❌ (There's still a pooling branch in Inception)
- (D) To add skip connections ❌ (That's ResNet, not Inception)

### Quick Recall Box
```
📌 Architecture: Parallel 1×1 + 3×3 + 5×5 + pool, then concat
📌 Key: 1×1 bottleneck reduces computation ~10×
📌 GoogLeNet: 22 layers, ~5M params (much less than VGG's 138M!)
📌 Gotcha: All parallel branches use "same" padding so spatial dims match for concat
📌 MCQ tip: Inception = "network within a network" that chooses its own filter sizes
```

---

## 7. Transfer Learning ⭐ HIGH EXAM LIKELIHOOD

### Concept Header
**Transfer Learning → Reuse pretrained weights → Critical when you have small datasets**

### Intuition
Training a large CNN from scratch requires millions of images. With transfer learning, you take a network pretrained on ImageNet (millions of images) and adapt it to your task. Early layers learn generic features (edges, textures) that transfer well; later layers learn task-specific features.

### Three Strategies (Based on Dataset Size)

```
Strategy 1: SMALL dataset (few hundred images)
┌──────────────────────────────────────────────┐
│ Pretrained CNN layers (FROZEN)  │ New Softmax │
│ [CONV...CONV...FC...FC]        │ [Your task] │
│ ← Don't train these            │ ← Train     │
└──────────────────────────────────────────────┘

Strategy 2: MEDIUM dataset (few thousand images)
┌──────────────────────────────────────────────┐
│ Early layers (FROZEN) │ Later layers │ Softmax │
│ [CONV1..CONV3]        │ (TRAIN)      │ (TRAIN) │
└──────────────────────────────────────────────┘

Strategy 3: LARGE dataset (millions of images)
┌──────────────────────────────────────────────┐
│ Use pretrained weights as INITIALIZATION      │
│ TRAIN entire network (fine-tune all layers)   │
└──────────────────────────────────────────────┘
```

### Key Exam Points
- ❓ *When to freeze vs fine-tune?* → Small data → freeze more; Large data → fine-tune more
- ❓ *Why do early layers transfer well?* → They learn universal features (edges, corners, textures)
- ❓ *What must you always replace?* → The final output layer (softmax) for your specific classes

### Quick Recall Box
```
📌 Rule: More data → fine-tune more layers; Less data → freeze more layers
📌 Always replace the final softmax layer for your task
📌 Early layers = generic (transferable); Later layers = specific
📌 Gotcha: Even with large data, initializing from pretrained helps (faster convergence)
📌 MCQ tip: Transfer learning is almost always better than training from scratch
```

---

## 8. Data Augmentation

### Concept Header
**Data Augmentation → Artificially expand training set → Reduces overfitting**

### Intuition
Instead of collecting more data (expensive), transform existing images to create new training examples. The model sees different versions of the same image, learning to be invariant to these transformations.

### Common Techniques
```
1. Mirroring (Horizontal Flip)    — Flip left ↔ right
2. Random Cropping                — Random subsets of the image
3. Rotation                       — Rotate by small angles
4. Shearing                       — Slant the image
5. Color Shifting                 — Add random values to R, G, B channels
   (PCA color augmentation in AlexNet)

Implemented on-the-fly:
  CPU thread: Load image → Apply random transforms → Feed to GPU
  (No extra storage needed!)
```

### Key Exam Points
- ❓ *Why data augmentation?* → Reduces overfitting, virtually increases dataset size
- ❓ *Applied during testing?* → No (usually). Only during training. (Exception: test-time augmentation/TTA)
- ❓ *Is vertical flip common?* → No (cats don't walk upside down, but applies to satellite images)

### Quick Recall Box
```
📌 Techniques: flip, crop, rotate, color shift
📌 Applied during training only (on-the-fly, CPU thread)
📌 Reduces overfitting; virtually increases dataset
📌 Gotcha: Not all augmentations suit all tasks (e.g., no vertical flip for faces)
📌 MCQ tip: Augmentation is a form of regularization
```

---

## Architecture Comparison Summary Table

| Architecture | Year | Depth | Params | Key Innovation | Top-5 Error |
|-------------|------|-------|--------|----------------|-------------|
| LeNet-5 | 1998 | 5 | ~60K | First practical CNN | N/A |
| AlexNet | 2012 | 8 | ~60M | ReLU + Dropout + GPU | 15.3% |
| VGG-16 | 2014 | 16 | ~138M | Uniform 3×3 filters | 7.3% |
| GoogLeNet | 2014 | 22 | ~5M | Inception module | 6.7% |
| ResNet | 2015 | 152 | ~60M | Skip connections | 3.6% |

**Trend:** Deeper networks + clever architectures → better accuracy + fewer parameters
