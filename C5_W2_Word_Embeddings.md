# Course 5 — Week 2: Word Embeddings

---

## 1. Word Representation — One-Hot vs Embeddings

### Concept Header
**Word Embeddings → Dense vector representations → Capture semantic meaning**

### Intuition
One-hot vectors are sparse (10,000-dim with a single 1) and treat every word as equally different. **Embeddings** are dense vectors (e.g., 300-dim) where similar words have similar vectors. "King" and "Queen" are close in embedding space, while "King" and "Apple" are far apart.

### Comparison
```
One-hot:
  "Man"   = [0, 0, ..., 1, ..., 0]   (position 5391)
  "Woman" = [0, 0, ..., 0, 1, ..., 0] (position 9854)
  Inner product: Man · Woman = 0  ← treats them as unrelated!

Embedding:
  "Man"   = [0.92, -0.15, 0.83, ..., 0.14]  (300-dim)
  "Woman" = [0.95, -0.12, 0.80, ..., 0.16]  (300-dim)
  Inner product: Man · Woman ≈ 0.97  ← captures similarity!
```

### Feature Representation Table (Conceptual)
```
         Gender  Royal  Age  Food  Size  ...
Man       -1.0    0.01  0.03  0.01  0.06  ...
Woman      1.0    0.02  0.02  0.01  0.04  ...
King      -0.95   0.93  0.7   0.02  0.08  ...
Queen      0.97   0.95  0.69  0.01  0.05  ...
Apple      0.0   -0.01  0.0   0.95 -0.3   ...
```

---

## 2. Embedding Matrix

### Concept Header
**Embedding Matrix E → Look-up table → Maps one-hot to dense vector**

### Mathematical Formulation

```
┌──────────────────────────────────────────────────────────────┐
│  e_w = E * o_w                                              │
└──────────────────────────────────────────────────────────────┘
```

- E = embedding matrix, shape **(d, |V|)** where d = embedding dimension, |V| = vocabulary size
- o_w = one-hot vector for word w, shape (|V|, 1)
- e_w = embedding vector for word w, shape (d, 1)

```
Example: d=300, |V|=10,000
E is 300 × 10,000
E · o_5391 = 300-dim embedding for word #5391

In practice: This matrix multiply is just a column lookup!
e_w = E[:, index(w)]  ← implemented as a lookup table, not actual matrix multiply
```

---

## 3. Word2Vec — Skip-gram Model ⭐

### Concept Header
**Skip-gram → Predict context words from center word → Learns embeddings as a side effect**

### Intuition
Given a center word, predict what words appear nearby (within a window). By training this prediction task, the network learns embeddings that capture word relationships. We don't actually care about the prediction — we want the **learned embedding matrix E**.

### Architecture
```
Input         Embedding       Softmax          Output
(one-hot)     (look-up)      (predict)        (context word)

o_c ──→ E ──→ e_c ──→ softmax(θᵀe_c) ──→ P(o|c) for each word o

c = center word ("orange")
o = context/target word ("juice", "glass", etc.)
```

### Mathematical Derivation

```
┌─────────────────────────────────────────────────────────────────┐
│              exp( theta_o^T * e_c )                            │
│  P(o|c) = ───────────────────────────                          │
│            SUM(j=1 to |V|) exp( theta_j^T * e_c )              │
└─────────────────────────────────────────────────────────────────┘
```

**Variables:**
- e_c = embedding vector of center word c (from E)
- θ_o = output parameter vector for word o (separate from E)
- |V| = vocabulary size

**Loss:**
```
┌─────────────────────────────────────────────────────────────────┐
│  L = -log P(o|c)                                                │
│    = -theta_o^T * e_c  +  log( SUM(j=1 to |V|) exp(theta_j^T * e_c) ) │
└─────────────────────────────────────────────────────────────────┘
```

**Problem:** The softmax denominator sums over ALL |V| words (10,000 to millions) → computationally expensive!

**Solutions:**
1. Hierarchical softmax (binary tree, O(log|V|))
2. **Negative sampling** (most common, see below)

---

## 4. Negative Sampling ⭐

### Concept Header
**Negative Sampling → Binary classification instead of softmax → Much faster training**

### Intuition
Instead of predicting the exact context word among |V| options, convert to binary classification: "Is (center, context) a real pair or a fake pair?" For each true pair, generate k fake (negative) pairs by randomly sampling words. Train k+1 binary classifiers instead of one |V|-way softmax.

### Mathematical Derivation

```
┌──────────────────────────────────────────────────────────────┐
│  P(y=1 | c, o) = sigma( theta_o^T * e_c )                   │
└──────────────────────────────────────────────────────────────┘
```

**Training data generation:**
```
Sentence: "I want a glass of orange juice to go please"
Context word: "orange", window = ±2

Positive examples (y=1):    Negative examples (y=0):
(orange, juice)  → 1       (orange, king)   → 0
(orange, glass)  → 1       (orange, book)   → 0
(orange, of)     → 1       (orange, the)    → 0
(orange, a)      → 1       (orange, cat)    → 0
                            ... k negatives per positive
```

**Choosing k:**
- Small dataset: k = 5–20
- Large dataset: k = 2–5

**Sampling distribution:**

```
┌──────────────────────────────────────────────────────────────┐
│               f(w_i)^(3/4)                                  │
│  P(w_i) = ───────────────────────                           │
│            SUM_j( f(w_j)^(3/4) )                            │
└──────────────────────────────────────────────────────────────┘
```

The 3/4 power balances between uniform distribution and frequency-based distribution (prevents very common words like "the" from dominating).

### Quick Recall Box
```
📌 Convert |V|-way softmax → k+1 binary sigmoid classifiers
📌 k negatives per positive pair; k=5-20 (small data), k=2-5 (large)
📌 Sampling: P(w) ∝ f(w)^(3/4) — not uniform, not pure frequency
📌 Gotcha: Both e_c and θ_o are learned (two separate parameter sets)
📌 MCQ tip: Negative sampling is an approximation to the full softmax objective
```

---

## 5. GloVe (Global Vectors for Word Representation)

### Concept Header
**GloVe → Co-occurrence matrix factorization → Combines global statistics with local context**

### Intuition
GloVe counts how often words co-occur in a corpus and learns embeddings that predict these co-occurrence counts. If "ice" and "cream" appear together a lot, their embeddings should reflect this.

### Mathematical Derivation

**Co-occurrence matrix:** X_ij = number of times word j appears in context of word i

**Objective:**
```
┌─────────────────────────────────────────────────────────────────┐
│  J = SUM(i=1 to |V|) SUM(j=1 to |V|)                           │
│        f(X_ij) * (theta_i^T * e_j + b_i + b_j' - log X_ij)^2   │
└─────────────────────────────────────────────────────────────────┘
```

**Variables:**
- θ_i, e_j = word vectors (both are embeddings; final: e_final = (θ + e)/2)
- b_i, b_j' = bias terms
- f(X_ij) = weighting function: f(0)=0, f caps out for very large X_ij
  - Prevents very common word pairs (e.g., "the the") from dominating

**Weighting function:**
```
f(x) = { (x/x_max)^α  if x < x_max     (typically α=3/4, x_max=100)
        { 1             if x ≥ x_max
        { 0             if x = 0
```

### Key Exam Points
- ❓ *How is GloVe different from Word2Vec?* → GloVe uses global co-occurrence statistics; Word2Vec uses local context windows
- ❓ *What are GloVe's two sets of vectors?* → θ and e — symmetric; final embedding = average of both

### Quick Recall Box
```
📌 J = Σ f(Xij)(θᵢᵀeⱼ + bᵢ + bⱼ' - log Xij)²
📌 Uses global co-occurrence counts (matrix X)
📌 f(Xij) prevents common pairs from dominating; f(0)=0
📌 Gotcha: Final embedding = (θ + e) / 2 (average both learned vectors)
📌 MCQ tip: GloVe = count-based; Word2Vec = prediction-based
```

---

## 6. Word Embedding Analogies

### Concept Header
**Analogy → Vector arithmetic → "King - Man + Woman ≈ Queen"**

### Mathematical Formulation

To solve "A is to B as C is to ?":

```
┌──────────────────────────────────────────────────────────────┐
│  Find D = argmax_w sim(e_w, e_B - e_A + e_C)                │
└──────────────────────────────────────────────────────────────┘
```

**Cosine similarity (most common):**
```
┌──────────────────────────────────────────────────────────────┐
│                 u * v               (dot product)           │
│  sim(u, v) = ───────────                                    │
│              ||u|| * ||v||          (norms)                 │
└──────────────────────────────────────────────────────────────┘
```

### Worked Example
```
"Man" is to "Woman" as "King" is to ?

e_king - e_man + e_woman ≈ e_queen

Vector arithmetic: 
  [Royal, Male] - [Non-royal, Male] + [Non-royal, Female]
= [Royal, Female] 
= Queen  ✓
```

### Solved Practice Examples

**Type C — MCQ:**

*Q: Word embedding analogies work because:*
- (A) Embeddings are one-hot encoded ❌ (One-hot can't capture relationships)
- (B) Semantic relationships are encoded as consistent vector offsets ✅
- (C) The vocabulary is small ❌ (Works with large vocabularies)
- (D) The embedding dimension equals the vocabulary size ❌ (d << |V|)

---

## 7. Sentiment Analysis with Embeddings

### Concept Header
**Sentiment Analysis → Classify text sentiment → Simple model or RNN with embeddings**

### Two Approaches

```
Approach 1: Simple Average (works for simple cases)
  Input: "The dessert is excellent" → embed each word → AVERAGE all embeddings → softmax

  Problem: "Completely lacking in good taste" → "good" pulls average positive!
  → Fails on negation and complex sentiment

Approach 2: RNN (better)
  Input: embed each word → feed sequence to RNN → last hidden state → softmax
  → Captures word ORDER and negation
```

---

## 8. Debiasing Word Embeddings

### Concept Header
**Debiasing → Remove gender/racial bias from embeddings → Ethical AI**

### The Problem
```
Embeddings learn societal biases from text data:
  "Man" → "Computer Programmer"
  "Woman" → "Homemaker"
  This is harmful and must be corrected!
```

### Debiasing Algorithm (Bolukbasi et al.)

```
Step 1: IDENTIFY bias direction
  bias_direction = mean(e_he - e_she, e_male - e_female, ...)
  → This gives the "gender axis" in embedding space

Step 2: NEUTRALIZE (for words that should be gender-neutral)
  For words like "doctor", "engineer", "babysitter":
  Project out the bias component: e_debiased = e - proj_bias(e)

Step 3: EQUALIZE pairs (for words that should be equidistant)
  For pairs like (grandmother, grandfather):
  Move both to be equidistant from the gender-neutral axis
  So "babysitter" is equally close to "grandmother" and "grandfather"
```

### Key Exam Points
- ❓ *Which words to neutralize?* → Words that should NOT have gender (doctor, engineer) — most words
- ❓ *Which words to equalize?* → Definitional gender pairs (he/she, boy/girl) — very few words
- ❓ *How to find bias direction?* → Average of difference vectors (e_he − e_she, etc.)

### Quick Recall Box
```
📌 Three steps: Identify bias direction → Neutralize → Equalize
📌 Bias direction = average of (e_he-e_she, e_male-e_female, ...)
📌 Neutralize: project out bias for non-gendered words
📌 Equalize: make gendered pairs equidistant from neutral words
📌 MCQ tip: Most words need neutralizing; only a few pairs need equalizing
```
