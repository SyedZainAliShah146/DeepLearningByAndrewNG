# Deep Learning Exam Notes — Walkthrough

## What Was Created

**9 comprehensive exam-ready note files** covering the full exam syllabus:

### Course 4: Convolutional Neural Networks
| File | Topics |
|------|--------|
| [C4_W1_Foundations_of_CNNs.md](file:///C:/Users/Syed%20Zain%20Ali%20Shah/.gemini/antigravity/brain/304a0e4e-a415-4f17-a93f-30935a00bc7b/C4_W1_Foundations_of_CNNs.md) | Convolution, padding (valid/same), stride, 3D conv, pooling (max/avg), full CNN trace-through, parameter sharing |
| [C4_W2_Classic_Architectures.md](file:///C:/Users/Syed%20Zain%20Ali%20Shah/.gemini/antigravity/brain/304a0e4e-a415-4f17-a93f-30935a00bc7b/C4_W2_Classic_Architectures.md) | LeNet-5, AlexNet, VGG-16, ResNet (skip connections, gradient flow), 1×1 conv, Inception/GoogLeNet, transfer learning, data augmentation |
| [C4_W3_Object_Detection.md](file:///C:/Users/Syed%20Zain%20Ali%20Shah/.gemini/antigravity/brain/304a0e4e-a415-4f17-a93f-30935a00bc7b/C4_W3_Object_Detection.md) | Object localization, sliding windows, IoU (step-by-step computation), NMS algorithm, anchor boxes, YOLO (full pipeline trace-through) |
| [C4_W4_Face_Recognition_Style_Transfer.md](file:///C:/Users/Syed%20Zain%20Ali%20Shah/.gemini/antigravity/brain/304a0e4e-a415-4f17-a93f-30935a00bc7b/C4_W4_Face_Recognition_Style_Transfer.md) | One-shot learning, Siamese networks, triplet loss (with margin α proof), neural style transfer, content/style cost, Gram matrix derivation |

### Course 5: Sequence Models
| File | Topics |
|------|--------|
| [C5_W1_RNNs_GRU_LSTM.md](file:///C:/Users/Syed%20Zain%20Ali%20Shah/.gemini/antigravity/brain/304a0e4e-a415-4f17-a93f-30935a00bc7b/C5_W1_RNNs_GRU_LSTM.md) | RNN forward prop (numerical trace-through), BPTT, vanishing/exploding gradients, GRU (2 gates, full derivation), LSTM (3 gates + cell state, numerical example), BRNN, deep RNNs |
| [C5_W2_Word_Embeddings.md](file:///C:/Users/Syed%20Zain%20Ali%20Shah/.gemini/antigravity/brain/304a0e4e-a415-4f17-a93f-30935a00bc7b/C5_W2_Word_Embeddings.md) | One-hot vs embeddings, embedding matrix, Word2Vec (Skip-gram), negative sampling (3/4 power formula), GloVe, analogies, sentiment analysis, debiasing |
| [C5_W3_Seq2Seq_Attention.md](file:///C:/Users/Syed%20Zain%20Ali%20Shah/.gemini/antigravity/brain/304a0e4e-a415-4f17-a93f-30935a00bc7b/C5_W3_Seq2Seq_Attention.md) | Seq2Seq encoder-decoder, beam search (with length normalization), BLEU score (modified precision, brevity penalty), attention mechanism (full derivation + numerical example), CTC loss, trigger word detection |
| [C5_W4_Transformers.md](file:///C:/Users/Syed%20Zain%20Ali%20Shah/.gemini/antigravity/brain/304a0e4e-a415-4f17-a93f-30935a00bc7b/C5_W4_Transformers.md) | Self-attention (Q,K,V full derivation + trace-through), scaled dot-product, multi-head attention, positional encoding (sinusoidal), masked attention, cross-attention, full Transformer architecture, LayerNorm vs BatchNorm |

### Professor Supplementary Material
| File | Topics |
|------|--------|
| [Professor_Supplementary_Notes.md](file:///C:/Users/Syed%20Zain%20Ali%20Shah/.gemini/antigravity/brain/304a0e4e-a415-4f17-a93f-30935a00bc7b/Professor_Supplementary_Notes.md) | ⚠️ BatchNorm (full derivation), Depthwise Separable Conv (parameter comparison), Language Modeling (perplexity), Elman vs Jordan RNN, Echo State Networks, Dilated Convolutions, U-Net, BPTT full derivation, BERT vs GPT |

## What Each Section Contains

Every topic follows this structure:
1. **Concept Header** — Topic in big-picture context
2. **Intuition** — 2-3 plain-sentence explanation
3. **Architecture Diagrams** — ASCII diagrams with labeled dimensions
4. **Full Mathematical Derivation** — Every formula with variable definitions
5. **Solved Practice Examples** — Numerical (Type A), Derivation (Type B), MCQ (Type C)
6. **Key Exam Points** — Likely exam questions with answers
7. **Common Mistakes** — What students get wrong
8. **Quick Recall Box** — 5-line cheat sheet per topic

## Study Recommendation

1. **First pass (2-3 hours):** Read all Quick Recall Boxes only — build mental framework
2. **Second pass (2-3 hours):** Study the mathematical derivations and architecture diagrams
3. **Third pass (1-2 hours):** Work through all solved practice examples without looking at answers
4. **Final review (30 min):** Re-read all Common Mistakes sections and Professor-Only topics
