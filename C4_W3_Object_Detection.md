# Course 4 — Week 3: Object Detection

---

## 1. Object Localization

### Concept Header
**Object Localization → Classification + Bounding Box → Single object detection**

### Intuition
Image classification tells you *what* is in the image. Localization tells you *where* it is by predicting a bounding box (bx, by, bh, bw). The network outputs both a class label AND box coordinates.

### Output Vector
```
Target label y for localization:

y = [pc, bx, by, bh, bw, c1, c2, c3, ...]

Where:
  pc   = probability that an object exists (0 or 1)
  bx   = x-coordinate of box center (0 to 1, relative to image)
  by   = y-coordinate of box center (0 to 1, relative to image)
  bh   = height of box (as fraction of image height)
  bw   = width of box (as fraction of image width)
  c1..cn = class probabilities (one-hot if pc=1)
```

### Loss Function
```
If pc = 1 (object present):
  L = (pc_hat - pc)² + (bx_hat - bx)² + (by_hat - by)² + 
      (bh_hat - bh)² + (bw_hat - bw)² + Σ(ci_hat - ci)²

If pc = 0 (no object):
  L = (pc_hat - pc)²   ← only care about "no object" prediction
  (don't care about other outputs since there's no object)
```

### Solved Practice Examples

**Type A — Numerical:**

*Q: An image is 400×400. A car's bounding box has top-left (100, 50) and bottom-right (300, 250). What are bx, by, bh, bw?*
```
Center x = (100 + 300) / 2 = 200 → bx = 200/400 = 0.5
Center y = (50 + 250) / 2 = 150  → by = 150/400 = 0.375
Width = 300 - 100 = 200          → bw = 200/400 = 0.5
Height = 250 - 50 = 200          → bh = 200/400 = 0.5

y = [1, 0.5, 0.375, 0.5, 0.5, 1, 0, 0]  (if class 1 = car)
```

**Type C — MCQ:**

*Q: When pc = 0 in the target label, the bounding box coordinates:*
- (A) Are set to zero ❌ (They're "don't care" values, not necessarily zero)
- (B) Don't affect the loss function ✅ (Loss only includes pc² when no object)
- (C) Must still be accurate ❌ (No object → no box to predict)
- (D) Are set to the image center ❌ (No specific convention; they're ignored)

### Quick Recall Box
```
📌 Output: y = [pc, bx, by, bh, bw, c1, c2, ...]
📌 bx, by ∈ [0,1] (center), bh, bw can be > 1 (box larger than cell in YOLO)
📌 Loss: MSE for coordinates; only pc loss when no object
📌 Gotcha: bx, by are relative to image/cell; bh, bw are ratios
📌 MCQ tip: Localization = 1 object; Detection = multiple objects
```

---

## 2. Landmark Detection

### Concept Header
**Landmark Detection → Predict (x,y) coordinates of key points → Face, pose, gesture**

### Intuition
Instead of a bounding box, predict specific landmark points (e.g., corners of eyes, tip of nose, joints of body). Output is a list of (x,y) coordinates for each landmark. Must be consistent across training data (landmark 1 always = left eye corner, etc.).

### Output: `y = [pc, l1x, l1y, l2x, l2y, ..., lnx, lny]`

---

## 3. Sliding Window Detection (and Its Problems)

### Concept Header
**Sliding Window → Apply classifier at every position → Computationally expensive**

### Intuition
Crop many small windows from the image at different scales, run each through a classifier. If the classifier says "car," you've detected a car at that location. Problem: **extremely slow** because of many redundant computations. Solution: implement it **convolutionally**.

### Convolutional Implementation of Sliding Windows

```
Key insight: FC layers can be converted to CONV layers!

FC layer with 400 inputs, 400 outputs:
→ Equivalent to: 1×1×400 conv with 400 filters (when input is 1×1×400)

But when input is LARGER than expected:
  Normal: 14×14×512 → Flatten → FC     → runs ONCE
  Conv:   16×16×512 → [all conv layers] → outputs 2×2×4 (if you had 4 classes)
                                           ↑ 4 predictions simultaneously!

The output map tells you the detection result at each position!
```

### Architecture Diagram — Convolutonal Sliding Window
```
Training (14×14 input):
14×14×3 → CONV → 10×10×16 → POOL → 5×5×16 → [FC→1×1×400 conv] → 1×1×400 → 1×1×4

Test (16×16 input — slightly larger):
16×16×3 → CONV → 12×12×16 → POOL → 6×6×16 → [FC→1×1×400 conv] → 2×2×400 → 2×2×4
                                                                    ↑ 4 positions!
Test (28×28 input — much larger):
28×28×3 → CONV → 24×24×16 → POOL → 12×12×16 → [conv layers] → 8×8×4
                                                                 ↑ 64 positions in one pass!
```

### Key Exam Points
- ❓ *How to convert FC to conv?* → Replace FC(n→m) with 1×1 convolution with m filters
- ❓ *Advantage of convolutional sliding window?* → Shares computation; many positions in one forward pass
- ❓ *Limitation?* → Bounding box position may not be accurate (grid-aligned)

---

## 4. Intersection over Union (IoU) ⭐

### Concept Header
**IoU → Measures overlap between predicted and ground-truth boxes → Evaluation metric**

### Intuition
IoU measures how well a predicted bounding box matches the ground truth. It's the ratio of the overlap area to the total area covered by both boxes. IoU ≥ 0.5 is generally considered "correct."

### Mathematical Derivation

```
┌────────────────────────────────────────────────────────┐
│          Area of Intersection                          │
│  IoU = ───────────────────────                          │
│            Area of Union                                │
│                                                         │
│       |A intersect B|          |A intersect B|          │
│     = ─────────────────  =  ─────────────────────────── │
│       |A union B|            |A| + |B| - |A intersect B|│
│                                                         │
│  Where:                                                 │
│    A  = predicted bounding box                          │
│    B  = ground-truth bounding box                       │
└────────────────────────────────────────────────────────┘
```

### Computing IoU Step by Step

```
Box A: (x1_a, y1_a, x2_a, y2_a) = top-left and bottom-right corners
Box B: (x1_b, y1_b, x2_b, y2_b)

Step 1: Find intersection rectangle
  x1_i = max(x1_a, x1_b)
  y1_i = max(y1_a, y1_b)
  x2_i = min(x2_a, x2_b)
  y2_i = min(y2_a, y2_b)

Step 2: Intersection area
  w_i = max(0, x2_i - x1_i)
  h_i = max(0, y2_i - y1_i)
  Area_intersection = w_i × h_i

Step 3: Union area
  Area_A = (x2_a - x1_a) × (y2_a - y1_a)
  Area_B = (x2_b - x1_b) × (y2_b - y1_b)
  Area_union = Area_A + Area_B - Area_intersection

Step 4: IoU = Area_intersection / Area_union
```

### Solved Practice Examples

**Type A — Numerical:**

*Q: Box A = (1,1,4,4), Box B = (2,2,5,5). Compute IoU.*
```
Step 1: Intersection
  x1_i = max(1,2) = 2,  y1_i = max(1,2) = 2
  x2_i = min(4,5) = 4,  y2_i = min(4,5) = 4

Step 2: Intersection area = (4-2) × (4-2) = 4

Step 3: Area_A = (4-1)(4-1) = 9, Area_B = (5-2)(5-2) = 9
  Union = 9 + 9 - 4 = 14

Step 4: IoU = 4/14 ≈ 0.286
```

*Q: Perfect overlap (same box): Box A = Box B = (0,0,3,3). IoU?*
```
Intersection = 9, Union = 9 + 9 - 9 = 9
IoU = 9/9 = 1.0  (perfect!)
```

**Type C — MCQ:**

*Q: An IoU of 0.0 means:*
- (A) Perfect detection ❌ (That would be IoU = 1.0)
- (B) No overlap between predicted and true box ✅ (Intersection = 0)
- (C) Boxes are the same size ❌ (Size doesn't determine IoU)
- (D) The predicted box is inside the true box ❌ (That would give IoU > 0)

### Quick Recall Box
```
📌 Formula: IoU = Intersection / Union
📌 Range: [0, 1]; IoU ≥ 0.5 = "correct" detection
📌 Computation: Find intersection rectangle, use inclusion-exclusion for union
📌 Gotcha: Union = A + B - Intersection (don't double-count overlap!)
📌 MCQ tip: IoU = 1 means perfect overlap; IoU = 0 means no overlap
```

---

## 5. Non-Max Suppression (NMS) ⭐

### Concept Header
**NMS → Removes duplicate detections → Keeps only the best box per object**

### Intuition
The detector may fire multiple times for the same object. NMS removes redundant detections: pick the highest-confidence box, suppress all other boxes that overlap significantly with it (IoU > threshold), repeat.

### Algorithm

```
Input: List of detections, each with (box, confidence_score, class)
       IoU threshold (typically 0.5)

Algorithm:
1. Discard all boxes with confidence < threshold (e.g., pc < 0.6)
2. While there are remaining boxes:
   a. Pick the box with the HIGHEST confidence → this is a detection
   b. Remove all remaining boxes with IoU > 0.5 with the selected box
3. Output: remaining boxes after all suppressions
```

### Worked Example

```
Detections for "car":
  Box A: confidence = 0.9   ← highest
  Box B: confidence = 0.8, IoU with A = 0.7  → SUPPRESS (0.7 > 0.5)
  Box C: confidence = 0.7, IoU with A = 0.3  → KEEP (0.3 < 0.5, different car!)
  Box D: confidence = 0.65, IoU with C = 0.8 → SUPPRESS (overlaps with C)

Result: Box A and Box C survive → 2 cars detected
```

### Key Exam Points
- ❓ *When is NMS applied?* → After the detector outputs all boxes, before final results
- ❓ *NMS is applied per class or across classes?* → **Per class** independently
- ❓ *What are the two thresholds?* → Confidence threshold (discard low scores) + IoU threshold (suppress overlaps)

### Quick Recall Box
```
📌 Algorithm: Sort by confidence → Pick best → Remove overlapping → Repeat
📌 Applied per class independently
📌 Two thresholds: confidence (keep high) + IoU (suppress overlapping)
📌 Gotcha: Higher IoU threshold = fewer suppressions = more boxes kept
📌 MCQ tip: NMS does NOT change bounding box coordinates; it only removes boxes
```

---

## 6. Anchor Boxes

### Concept Header
**Anchor Boxes → Predefined box shapes → Handle multiple objects in same grid cell**

### Intuition
Problem: one grid cell can only detect one object. Solution: predefine multiple anchor box shapes (e.g., tall/thin for pedestrians, wide for cars). Each grid cell now predicts one bounding box **per anchor box**. Each object is assigned to the anchor box with the highest IoU to its shape.

### Output Vector (with 2 anchor boxes, 3 classes)

```
Without anchor boxes:  y = [pc, bx, by, bh, bw, c1, c2, c3]     → 8 values

With 2 anchor boxes:   y = [pc₁, bx₁, by₁, bh₁, bw₁, c1₁, c2₁, c3₁,   ← anchor 1
                             pc₂, bx₂, by₂, bh₂, bw₂, c1₂, c2₂, c3₂]   ← anchor 2
                            → 16 values per grid cell
```

### Assignment Rule
```
For each object:
  1. Find the grid cell containing the object's center
  2. Compute IoU between object's shape and each anchor box
  3. Assign the object to the anchor with highest IoU

Example:
  Anchor 1: tall, thin (1:3 ratio) ← best for pedestrian
  Anchor 2: wide, short (3:1 ratio) ← best for car

  Pedestrian at cell (3,4) → assigned to Anchor 1 of cell (3,4)
  Car at cell (3,4)        → assigned to Anchor 2 of cell (3,4)
  → Both objects in same cell, but different anchors!
```

### Quick Recall Box
```
📌 Purpose: Handle multiple objects per grid cell
📌 Each anchor has different aspect ratio (tall/wide/square)
📌 Object assigned to anchor with highest IoU to object shape
📌 Gotcha: # anchors × 8 values per cell (grows output vector)
📌 MCQ tip: Anchor boxes help with overlapping objects, not small objects
```

---

## 7. YOLO Algorithm (You Only Look Once) ⭐ CRITICAL

### Concept Header
**YOLO → Single-pass object detection → Grid-based, real-time**

### Intuition
YOLO divides the image into an S×S grid. Each grid cell predicts B bounding boxes with confidence scores and C class probabilities. The entire detection is done in **one forward pass** through the network, making it extremely fast (real-time).

### Architecture Overview
```
Input Image          CNN Backbone         Output Volume
(448×448×3)    →    (Deep CNN)      →    (S × S × (B×5 + C))

Example: S=19, B=5 anchor boxes, C=80 classes
Output: 19 × 19 × (5×5 + 80) = 19 × 19 × 105

Per grid cell per anchor box: [pc, bx, by, bh, bw] = 5 values
Per grid cell for classes: [c1, c2, ..., c80] = 80 values
```

### YOLO Training Target

```
For each grid cell (i,j):
  If cell contains center of an object:
    y[i,j] = [1, bx, by, bh, bw, c1, ..., cn]  per matching anchor
    bx, by ∈ [0,1] relative to the cell
    bh, bw relative to anchor box (can be > 1)
  
  If cell does not contain any object center:
    y[i,j] = [0, ?, ?, ?, ?, ?, ..., ?]  (don't cares)
```

### Full YOLO Pipeline

```
1. Divide image into S×S grid (e.g., 19×19)
2. For each cell, predict B boxes: [pc, bx, by, bh, bw, classes]
3. Total predictions = S×S×B (e.g., 19×19×5 = 1805 boxes)
4. Discard boxes with pc < threshold (~0.6)
5. For EACH class separately:
   a. Apply Non-Max Suppression (IoU threshold ~0.5)
6. Output remaining boxes = final detections
```

### Trace-Through Example

```
Image: 608×608, Grid: 19×19, 5 anchors, 80 classes

Step 1: Forward pass through CNN → output 19×19×425
        (425 = 5 × (5 + 80) = 5 × 85)

Step 2: Reshape to 19×19×5×85
        Each of the 1805 anchor predictions has:
        [pc, bx, by, bh, bw, 80 class probs]

Step 3: Filter pc > 0.6 → say 200 boxes survive

Step 4: For class "car" (say 30 boxes):
        Apply NMS → 3 car detections survive

Step 5: For class "person" (say 15 boxes):
        Apply NMS → 2 person detections survive

Step 6: Repeat for all 80 classes → final output
```

### Solved Practice Examples

**Type A — Numerical:**

*Q: YOLO grid is 7×7, 2 anchor boxes, 20 classes. What is the output tensor shape?*
```
Per anchor: 5 (pc, bx, by, bh, bw) + 20 (classes) = 25
Total per cell: 2 × 25 = 50
Output: 7 × 7 × 50
Total predictions: 7 × 7 × 2 = 98 bounding boxes
```

*Q: An object center is at pixel (320, 160) in a 640×640 image with 10×10 grid. Which cell?*
```
Cell width = 640/10 = 64 pixels
Cell x = floor(320/64) = floor(5.0) = 5
Cell y = floor(160/64) = floor(2.5) = 2
→ Cell (5, 2)

bx = (320 - 5×64) / 64 = (320-320)/64 = 0.0
by = (160 - 2×64) / 64 = (160-128)/64 = 0.5
```

**Type B — Derivation:**

*Q: Why must bx, by ∈ [0,1] but bh, bw can be > 1?*
```
bx, by = center offset relative to the cell
  → The center MUST be inside the cell (that's how assignment works)
  → Therefore bx, by ∈ [0, 1)

bh, bw = height/width relative to anchor (or image)
  → An object can be LARGER than its grid cell
  → Therefore bh, bw can be > 1

In practice: bx, by use sigmoid (forces [0,1])
             bh, bw use exp(t) (allows any positive value)
```

**Type C — MCQ:**

*Q: YOLO is faster than R-CNN because:*
- (A) It uses smaller filters ❌ (Filter size doesn't determine speed here)
- (B) It processes the entire image in one forward pass ✅ (No region proposals; single pass)
- (C) It uses fewer classes ❌ (Number of classes is independent)
- (D) It doesn't use NMS ❌ (YOLO does use NMS as a post-processing step)

### Common Mistakes
❌ Confusing which cell "owns" an object. The cell that contains the object's **center point**, NOT the cell where the object has the most area.

### Quick Recall Box
```
📌 Output shape: S × S × (B × 5 + C)  or  S × S × B × (5 + C)
📌 Pipeline: Grid → Predict → Threshold → NMS per class
📌 bx,by ∈ [0,1] (sigmoid); bh,bw > 0 (exponential)
📌 Gotcha: Object assigned to cell containing its CENTER, not largest area
📌 MCQ tip: YOLO = one pass, real-time; R-CNN = two-stage, slower
```
