# Course 5 — Week 3: Sequence-to-Sequence Models & Attention

---

## 1. Sequence-to-Sequence (Seq2Seq) Architecture

### Concept Header
**Seq2Seq → Encoder + Decoder → Machine translation, summarization, chatbots**

### Intuition
Seq2Seq has two RNNs: an **encoder** that reads the input sequence and compresses it into a context vector, and a **decoder** that generates the output sequence from that vector. This enables variable-length input → variable-length output.

### Architecture Diagram
```
ENCODER (reads input, builds context)          DECODER (generates output)
┌───┐   ┌───┐   ┌───┐   ┌───┐                 ┌───┐   ┌───┐   ┌───┐   ┌───┐
│ E │──→│ E │──→│ E │──→│ E │────context────→ │ D │──→│ D │──→│ D │──→│ D │
└───┘   └───┘   └───┘   └───┘   vector (a)    └───┘   └───┘   └───┘   └───┘
  ↑       ↑       ↑       ↑                      ↓       ↓       ↓       ↓
 Jane   visite  l'Afrique  en               <SOS>    Jane   visits  Africa
                          septembre             ↓       ↓       ↓       ↓
                                              Jane   visits  Africa   <EOS>

Encoder: Reads "Jane visite l'Afrique en septembre"
         Final hidden state = context vector
Decoder: Conditioned on context, generates "Jane visits Africa in September"
```

### Key Properties
- Encoder and decoder can have different architectures (different # layers, hidden sizes)
- Context vector = encoder's final hidden state (bottleneck!)
- Decoder generates one word at a time, feeding each output as the next input
- Uses **conditional language model**: P(y1,...,yT | x1,...,xT)

### Mathematical Formulation

**Encoder:**
```
┌──────────────────────────────────────────────────────────────┐
│  a_enc<t> = f( a_enc<t-1>, x<t> )                           │
└──────────────────────────────────────────────────────────────┘
```

**Context:** c = a_enc<T_x> (final encoder hidden state)

**Decoder:**
```
┌──────────────────────────────────────────────────────────────┐
│  a_dec<t> = f( a_dec<t-1>, y<t-1> )                         │
│  a_dec<0> = c                                               │
└──────────────────────────────────────────────────────────────┘
```
```
┌──────────────────────────────────────────────────────────────┐
│  P(y<t> | y<1>, ..., y<t-1>, x) =                           │
│      softmax( W_ya * a_dec<t> + b_y )                       │
└──────────────────────────────────────────────────────────────┘
```

---

## 2. Greedy Search vs. Beam Search

### Concept Header
**Beam Search → Keep top B candidates → Better than greedy decoding**

### Why Not Greedy?
```
Greedy: At each step, pick the single most probable word.
Problem: Locally optimal ≠ globally optimal!

Example:
  "Jane is visiting Africa in September" ← more natural
  "Jane is going to be visiting Africa in September" ← greedy might pick this
  
  Greedy picks "going" at step 3 because P("going"|...) > P("visiting"|...)
  But the overall sentence with "visiting" has higher total probability.
```

### Beam Search Algorithm ⭐

```
Beam width B = 3 (keep top 3 candidates at each step)

Step 1: Start with <SOS>
  Compute P(y<1> | x) for all words in vocabulary
  Keep top B=3: {"Jane": 0.4, "In": 0.3, "September": 0.2}

Step 2: For EACH of the B candidates, compute P(y<2> | y<1>, x)
  "Jane" → top 3: "is" (0.35), "visits" (0.30), "went" (0.20)
  "In"   → top 3: "September" (0.25), "the" (0.15), ...
  "September" → top 3: ...
  
  Among all B × |V| candidates (3 × 10000 = 30000):
  Keep overall top B=3 by P(y<1>, y<2> | x)
  
  Result: {"Jane is": 0.14, "Jane visits": 0.12, "In September": 0.075}

Step 3: Repeat until <EOS> token appears in all B beams

Note: B=1 → reduces to greedy search
      B=∞ → exact search (exponential, impractical)
      B=3-10 typical in production
```

### Length Normalization

**Problem:** Longer sequences have lower joint probability (product of many values < 1).

**Unnormalized objective (bad):**
```
┌──────────────────────────────────────────────────────────────┐
│  argmax_y PRODUCT(t=1 to T_y) P(y<t> | y<1>...y<t-1>, x)   │
└──────────────────────────────────────────────────────────────┘
```

Equivalently (in log space to avoid underflow):
```
┌──────────────────────────────────────────────────────────────┐
│  argmax_y SUM(t=1 to T_y) log P(y<t> | x, y<1>...y<t-1>)   │
└──────────────────────────────────────────────────────────────┘
```

**Normalized objective (better):**
```
┌──────────────────────────────────────────────────────────────┐
│  argmax_y (1 / T_y^alpha) *                                 │
│      SUM(t=1 to T_y) log P(y<t> | x, y<1>...y<t-1>)        │
└──────────────────────────────────────────────────────────────┘
```

- α = 0.7 (soft normalization; α=1 is full normalization, α=0 is no normalization)

### Solved Practice Examples

**Type C — MCQ:**

*Q: Beam search with B=1 is equivalent to:*
- (A) Exhaustive search ❌ (That's B=∞)
- (B) Greedy search ✅ (B=1 = just pick the single best at each step)
- (C) Random search ❌ (No randomness in beam search)
- (D) Dynamic programming ❌ (Beam search is an approximate algorithm)

*Q: Increasing beam width B will:*
- (A) Always find the optimal sequence ❌ (Only guaranteed with B=∞)
- (B) Generally find better solutions but increase computation ✅
- (C) Decrease memory usage ❌ (More beams = more memory)
- (D) Speed up decoding ❌ (B more forward passes at each step)

### Quick Recall Box
```
📌 Keep B best candidates at each step (B=3-10 typical)
📌 Use log probabilities to avoid numerical underflow
📌 Length normalize: divide by T_y^α (α≈0.7) to avoid bias toward short sequences
📌 Gotcha: B=1 = greedy search; larger B = better but slower
📌 MCQ tip: Beam search is NOT guaranteed to find the optimal sequence
```

---

## 3. Error Analysis on Beam Search

### Concept Header
**Beam Search Error Analysis → Is the error from the model or from beam search?**

### Diagnostic Method
```
Given: Human translation y* and beam search output ŷ

Compute:   P(y* | x) and P(ŷ | x) using your model

Case 1: P(y* | x) > P(ŷ | x)
  → Beam search is at fault (it failed to find the higher-probability y*)
  → Solution: increase B

Case 2: P(y* | x) ≤ P(ŷ | x)  
  → Model (RNN) is at fault (it assigns higher probability to the wrong translation)
  → Solution: retrain/improve the model
```

---

## 4. BLEU Score (Bilingual Evaluation Understudy) ⭐

### Concept Header
**BLEU Score → Automatic evaluation metric for machine translation → Matches n-grams**

### Intuition
BLEU measures how many n-grams in the machine translation (MT) appear in the reference translation(s). Higher BLEU = better translation. It uses **modified precision** to prevent cheating by repeating the same word.

### Mathematical Derivation

**Unigram precision (before modification):**
```
MT output: "the the the the the the the"  (7 words)
Reference: "the cat is on the mat"         (6 words)

Naive precision = 7/7 = 1.0  ← wrong! Meaningless output gets perfect score!
```

**Modified precision:** Clip each word's count by its max count in any reference.

```
┌──────────────────────────────────────────────────────────────┐
│        SUM(n-gram in y_hat) Count_clip(n-gram)              │
│  p_n = ────────────────────────────────────────             │
│        SUM(n-gram in y_hat) Count(n-gram)                   │
└──────────────────────────────────────────────────────────────┘
```

**Count_clip** = min(count in MT, max count in any reference)

**Bigram example:**
```
MT: "the cat the cat on the mat"
Ref: "the cat is on the mat"

Bigrams in MT:       Count  |  Max in Ref  |  Clipped
"the cat"              2    |     1        |    1
"cat the"              1    |     0        |    0
"cat on"               1    |     0        |    0
"on the"               1    |     1        |    1
"the mat"              1    |     1        |    1

p₂ = (1+0+0+1+1) / (2+1+1+1+1) = 3/6 = 0.5
```

**Combined BLEU score:**

```
┌──────────────────────────────────────────────────────────────┐
│  BLEU = BP * exp( (1/N) * SUM(n=1 to N) log(p_n) )          │
└──────────────────────────────────────────────────────────────┘
```

Usually N=4 (use unigrams through 4-grams).

**Brevity Penalty (BP):** Penalizes translations that are too short.

```
┌──────────────────────────────────────────────────────────────┐
│  BP = 1                if c > r                              │
│  BP = exp(1 - r/c)     if c <= r                             │
└──────────────────────────────────────────────────────────────┘
```

where c = length of MT output, r = length of reference.

### Solved Practice Examples

**Type A — Numerical:**

*Q: MT output: "the cat sat" (c=3), Reference: "the cat sat on the mat" (r=6). Compute BP.*
```
c = 3 < r = 6
BP = exp(1 - 6/3) = exp(1 - 2) = exp(-1) = 0.368

→ Heavy penalty for being too short!
```

**Type C — MCQ:**

*Q: The brevity penalty in BLEU:*
- (A) Penalizes translations that are too long ❌ (Long translations already have lower precision)
- (B) Penalizes translations that are too short ✅ (Short translations can get artificially high precision)
- (C) Penalizes translations with rare words ❌ (Nothing to do with word frequency)
- (D) Is always 1.0 ❌ (Only when MT is at least as long as reference)

### Quick Recall Box
```
📌 BLEU = BP × exp(average of log p₁, p₂, p₃, p₄)
📌 Modified precision: clip counts to prevent gaming
📌 BP = exp(1 - r/c) if c < r, else 1 (penalize short outputs)
📌 Gotcha: BLEU is computed on the CORPUS level, not per-sentence
📌 MCQ tip: Higher BLEU = better; typically ranges 0–1 (or 0–100 as percentage)
```

---

## 5. Attention Mechanism ⭐⭐ MOST CRITICAL TOPIC

### Concept Header
**Attention → Let decoder look at all encoder states → Solves the bottleneck problem**

### Intuition
In basic seq2seq, the entire input is compressed into one vector (bottleneck). Attention lets the decoder **focus on different parts of the input at each output step**. When translating "the cat sat on the mat," while generating "chat" (French for cat), the decoder should attend most to "cat" in the encoder.

### Architecture Diagram

```
Encoder (Bidirectional RNN):
  →a<1>                →a<2>                →a<3>
  ←a<1>                ←a<2>                ←a<3>
    ↓                    ↓                    ↓
  a<1>=[→a<1>;←a<1>]   a<2>=[→a<2>;←a<2>]   a<3>=[→a<3>;←a<3>]

               α<1,1>        α<1,2>        α<1,3>
Attention        ↓              ↓              ↓
weights:     ┌──────────────────────────────────────┐
             │  Context c<1> = Σ α<1,t'> · a<t'>     │
             └──────────────────┬───────────────────┘
                                │
Decoder:                    ┌───┴───┐
  s<0> ──────────────────→ │ LSTM  │ ──→ s<1> ──→ ŷ<1>
                           └───────┘
                                        ↑
                                    c<1> is fed as input
```

### Full Mathematical Derivation ⭐

**Step 1: Compute attention weights**

For decoder state t and encoder state t':

The alignment score:
```
┌──────────────────────────────────────────────────────────────┐
│  e<t, t'> = score( s<t-1>, a<t'> )                          │
└──────────────────────────────────────────────────────────────┘
```

Score function (Bahdanau attention — small neural network):
```
┌──────────────────────────────────────────────────────────────┐
│  e<t, t'> = V_a^T * tanh( W_a * s<t-1> + U_a * a<t'> )      │
└──────────────────────────────────────────────────────────────┘
```

Or simplified (as in Andrew Ng's course):
```
┌──────────────────────────────────────────────────────────────┐
│  e<t, t'> = SmallNN( s<t-1>, a<t'> )                        │
└──────────────────────────────────────────────────────────────┘
```

**Step 2: Normalize with softmax**
```
┌──────────────────────────────────────────────────────────────┐
│                   exp( e<t, t'> )                           │
│  alpha<t, t'> = ──────────────────────────────────          │
│                  SUM(t''=1 to T_x) exp( e<t, t''> )         │
└──────────────────────────────────────────────────────────────┘
```

Properties:
- α^{\<t,t'>} ≥ 0
- Σ_{t'} α^{\<t,t'>} = 1 (sums to 1 over all encoder positions)
- α^{\<t,t'>} = "how much should decoder at step t attend to encoder at step t'"

**Step 3: Compute context vector**
```
┌──────────────────────────────────────────────────────────────┐
│  c<t> = SUM(t'=1 to T_x) alpha<t, t'> * a<t'>               │
└──────────────────────────────────────────────────────────────┘
```

This is a **weighted sum** of all encoder hidden states.

**Step 4: Decoder step**
```
┌──────────────────────────────────────────────────────────────┐
│  s<t> = f( s<t-1>, y<t-1>, c<t> )                           │
└──────────────────────────────────────────────────────────────┘
```

### Numerical Example

```
3-word input, encoder states: a<1>=[1,0], a<2>=[0,1], a<3>=[1,1]
Decoder step t=1, suppose attention scores (before softmax):

e<1,1> = 2.0,  e<1,2> = 0.5,  e<1,3> = 1.0

Softmax:
  exp(2.0) = 7.39,  exp(0.5) = 1.65,  exp(1.0) = 2.72
  sum = 11.76
  
  α<1,1> = 7.39/11.76 = 0.628
  α<1,2> = 1.65/11.76 = 0.140
  α<1,3> = 2.72/11.76 = 0.231

Context vector:
  c<1> = 0.628×[1,0] + 0.140×[0,1] + 0.231×[1,1]
       = [0.628, 0] + [0, 0.140] + [0.231, 0.231]
       = [0.859, 0.371]

→ Context mainly focuses on a<1> (highest weight 0.628)
```

### Complexity
- Attention has O(T_x × T_y) complexity (compute α for each decoder-encoder pair)
- Worth it in practice — much better translations

### Solved Practice Examples

**Type B — Derivation:**

*Q: Show that attention weights α<t,t'> form a valid probability distribution.*
```
α<t,t'> = exp(e<t,t'>) / Σ_{t''} exp(e<t,t''>)

1. Non-negativity: exp(·) > 0 for all real inputs → α<t,t'> > 0  ✓
2. Sum to 1: Σ_{t'} α<t,t'> = Σ_{t'} exp(e<t,t'>) / Σ_{t''} exp(e<t,t''>)
                              = (Σ exp(...)) / (same Σ) = 1  ✓

Therefore, attention weights form a valid categorical distribution. ∎
```

**Type C — MCQ:**

*Q: The attention mechanism solves what limitation of basic seq2seq?*
- (A) The decoder can only output fixed-length sequences ❌ (Basic seq2seq can output variable length)
- (B) The entire input must be compressed into a single fixed-size vector ✅ (Attention lets decoder access ALL encoder states)
- (C) The encoder can only process fixed-length inputs ❌ (RNN can process variable length)
- (D) The model cannot use bidirectional encoding ❌ (Bidirectional is independent of attention)

### Common Mistakes
❌ Confusing attention weights α with model parameters W. Attention weights are **computed dynamically** for each input (not learned directly). The W parameters of the attention scoring function are learned.

### Quick Recall Box
```
📌 c<t> = Σ α<t,t'> · a<t'> (weighted sum of encoder states)
📌 α<t,t'> = softmax(e<t,t'>) — probability distribution over input positions
📌 Score e = small NN that takes (s<t-1>, a<t'>) as input
📌 Gotcha: α's are dynamic (change per input), not fixed parameters
📌 MCQ tip: Attention complexity = O(Tx × Ty); solves bottleneck problem
```

---

## 6. Speech Recognition & CTC

### Concept Header
**Speech Recognition → Audio to text → CTC loss handles alignment**

### Intuition
Audio → spectrogram features → deep RNN → text. The challenge: audio has many more timesteps than characters/words. CTC (Connectionist Temporal Classification) lets the model output blanks and repeated characters, collapsing them into the final text.

### CTC (Connectionist Temporal Classification)

```
Audio timesteps (1000):  |t|t|h|h|h|_|_|e|e|e|_|q|q|_|...

CTC collapse rules:
1. Remove repeated characters: tthh → th
2. Remove blank symbols (_): th_e_q → theq

Output: "the quick..."

Key: The model doesn't need to know the exact alignment!
CTC considers ALL possible alignments and sums their probabilities.
```

### Quick Recall Box
```
📌 CTC: Collapse repeated chars + remove blanks = final output
📌 Handles alignment problem (audio timesteps >> characters)
📌 Output length ≤ input length (required)
📌 Gotcha: Blank ≠ space; blank is a special "no output" symbol
📌 MCQ tip: CTC sums probabilities over ALL valid alignments
```

---

## 7. Trigger Word Detection

### Concept Header
**Trigger Word Detection → Detect "Hey Siri" / "Alexa" → Binary classification per timestep**

### Architecture
```
Audio → Spectrogram → RNN → Binary output per timestep

Training labels:
  Audio:  [background... "Hey Siri" ...background...]
  Labels: [0, 0, 0, 0,   0, 0, 0, 1,  0, 0, 0, 0]
                                   ↑ 1 right after trigger word ends

Improvement: Instead of single 1, use several 1's after trigger word
  Labels: [0, 0, 0, 0,   0, 0, 0, 1, 1, 1, 1,  0, 0, 0]
  → More balanced positive/negative labels
```

### Quick Recall Box
```
📌 Audio → RNN → 0/1 at each timestep (is trigger word just spoken?)
📌 Label: 1 right after trigger word ends (or a few 1's for balance)
📌 Challenge: Class imbalance (mostly 0's, very few 1's)
📌 Gotcha: Not a sequence-to-sequence problem; it's sequence → same-length binary sequence
📌 MCQ tip: Uses fixed-length audio segments, streams in real-time
```
