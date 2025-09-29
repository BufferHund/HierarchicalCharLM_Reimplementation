# Hierarchical Character-level Language Model with Continuous Cache – Experiments

This repository accompanies three Kaggle notebooks that replicate and analyze the Hierarchical Character-level Language Model with a Continuous Cache (HCLM+Cache). The work covers baseline implementation, performance optimization, and an ablation study.

---

## Overview

- Re-implementation of HCLM+Cache in PyTorch.
- Identification and resolution of performance bottlenecks.
- Evaluation of the effects of the continuous cache and hierarchical structure.

First notebook: [Char Experiment 1 on Kaggle](https://www.kaggle.com/code/zackwi0/char-exp1)

---

## Experiments

### 1. Baseline Implementation  
A compact configuration was used to verify correctness.  
- Validation BPC: 2.0721  
- Throughput: ~3.1k tokens/sec  
- Limitations: sequential processing and cache resets degraded performance.  
Notebook: [Char Experiment 1](https://www.kaggle.com/code/zackwi0/char-exp1)

### 2. Optimized Implementation  
Vectorized computation and persistent cache state were introduced.  
- Validation BPC: 1.8267 (11.8% reduction)  
- Throughput: ~11.7k tokens/sec (~3.8× speedup)  
- Text generation improved in coherence and grammar.  
Notebook: [Char Experiment 2](https://www.kaggle.com/code/zackwi0/char-exp2)

### 3. Ablation Study  
Three configurations were compared: full model, no-cache, and no-hierarchy.  
- Continuous cache gave ~9.9% improvement over no-cache.  
- Hierarchical structure alone showed minimal benefit.  
- Simpler models ran 2.4–2.7× faster but with higher BPC.  
Notebook: [Char Experiment 3 – Ablation Study](https://www.kaggle.com/code/zackwi0/char-exp3-ablation)

---

## Key Findings
- Efficient implementation (vectorization and continuous state) is essential for modern deep learning models.  
- Continuous cache is the main contributor to predictive performance.  
- Hierarchical structure adds little without cache support.

---

## Future Work
- Maintain full state across epoch boundaries.  
- Align hyperparameters for precise ablation comparisons.  
- Explore further speedups with `torch.compile`.

---

## Notebooks
- Kaggle Notebook 1 (Baseline): [char-exp1](https://www.kaggle.com/code/zackwi0/char-exp1)  
- Kaggle Notebook 2 (Optimized): [char-exp2](https://www.kaggle.com/code/zackwi0/char-exp2)  
- Kaggle Notebook 3 (Ablation): [char-exp3-ablation](https://www.kaggle.com/code/zackwi0/char-exp3-ablation)

---

This repository documents the replication and analysis of HCLM+Cache, demonstrating how implementation details influence model performance and clarifying which components drive its effectiveness.
