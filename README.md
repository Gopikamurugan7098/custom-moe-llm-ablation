# Custom Multi-Task LLM Architecture with Confidence-Gated MoE

An ablation study modifying a frozen **Qwen2.5-0.5B** backbone (`AutoModel`) with custom PyTorch readout heads, multi-task loss optimization, and a confidence-gated Mixture-of-Experts (MoE) router.

## Architecture & Engineering Highlights
- **Backbone Modification:** Extracts pooled hidden states directly from `Qwen/Qwen2.5-0.5B` instead of relying on `.generate()`.
- **Custom MoE Layer (`ConfidenceGatedMoE`):** Routes pooled representations across 2 specialized GELU expert networks via a learned softmax gate with load-balancing auxiliary loss.
- **Multi-Task Learning:** Jointly predicts sentence sentiment (SST-2) and sequence length class using a weighted multi-task cross-entropy objective.
- **Tooling Hygiene:** Validated experiment hyperparameters via **Pydantic** schemas and tracked ablation metrics in **Weights & Biases**.

## Ablation Results (2 Epochs on SST-2 Subset)

| Architecture Variant | Epoch 1 Loss | Epoch 2 Loss | Notes |
| :--- | :---: | :---: | :--- |
| **Monolith-Head** (Single Projection) | 1.3297 | **0.8641** | Faster initial convergence on small subset |
| **MoE-Gated-Head** (2 Experts + Router) | 1.3337 | **1.2259** | Includes auxiliary load-balancing loss |

- **Weights & Biases Project:** [View Ablation Runs](https://wandb.ai)
-
