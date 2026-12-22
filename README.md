# Multi-Head Attention — Interactive Explainer

[![Free Persian interactive handout](https://img.shields.io/badge/AtillAI-Free%20Interactive%20Handout-orange)](https://atillai.ir/store/free/multi-head-attention-handout/?utm_source=github&utm_medium=readme&utm_campaign=visibility_w1_mha)

An interactive, from-scratch explainer of **Multi-Head Attention** in Transformers: attention arcs, heatmaps, temperature controls, formulas, and a step-by-step numeric example.

**Free Persian interactive handout (no sign-up):**
👉 https://atillai.ir/store/free/multi-head-attention-handout/?utm_source=github&utm_medium=readme&utm_campaign=visibility_w1_mha

## What you will understand
- What Query (Q), Key (K), and Value (V) actually do
- Why several attention heads see different relations (syntax, coreference, long distance)
- How softmax temperature sharpens or spreads attention weights
- How head outputs are concatenated and mixed by W^O
- Common traps: causal masking, scaling by √dₖ, head-count vs model dimension

## Formula
Attention(Q, K, V) = softmax(QKᵀ / √dₖ) V

MultiHead(Q, K, V) = Concat(head₁, …, headₕ) W^O

## About
By [AtillAI](https://atillai.ir) — statistics × AI/ML education and projects, Tabriz, Iran.
More free interactive handouts: [SHAP & Model Interpretability](https://atillai.ir/store/free/shap-interpretability/?utm_source=github&utm_medium=readme&utm_campaign=visibility_w1_shap)
