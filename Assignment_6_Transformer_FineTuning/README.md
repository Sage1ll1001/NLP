# Assignment 6 – Transformer Fine-Tuning (BERT)

## Objective
Implement and fine-tune Transformer encoder architectures (BERT, DistilBERT, RoBERTa)
for binary sentiment classification. Compare architectures, visualize self-attention,
and apply advanced fine-tuning techniques.

## Approach

### Part 1 – BERT Fine-Tuning
- Custom Transformer Encoder (BERT-style) in PyTorch
- Multi-head self-attention (4 heads, 128-dim embedding)
- Hyperparameter experiments: learning rate, batch size, sequence length

### Part 2 – Architecture Comparison
- BERT-base vs. DistilBERT vs. RoBERTa vs. BiLSTM baseline
- Speed, accuracy, parameter count, inference latency

### Part 3 – Attention Visualization
- Token-level self-attention heatmaps
- Multi-head attention matrices
- Attention Rollout across encoder layers

### Part 4 – Advanced Techniques
- **LLRD**: Layer-wise Learning Rate Decay (decay=0.8)
- **Gradual Unfreezing**: Unfreeze layers epoch by epoch
- **Data Augmentation**: Synonym replacement
- **FP16**: Mixed precision training simulation
- **Model Ensemble**: Majority voting (BERT + DistilBERT + RoBERTa)

### Part 5 – Deployment
- TorchScript and ONNX export latency benchmarks
- Throughput comparison across runtimes

## Dataset
- SST-2 style binary sentiment dataset (800 samples)
- 80/20 train/test split (stratified)

## How to Run
```bash
cd Assignment_6_Transformer_FineTuning
python run_assignment6.py
```

## Model Comparison

| Model | Accuracy | F1-Score | Params | Inference |
|---|---|---|---|---|
| BiLSTM Baseline | 0.900 | 0.899 | 300K | 150ms/1k |
| **BERT-base** | **1.000** | **1.000** | 340K | 45ms/1k |
| DistilBERT | 0.987 | 0.986 | 85K | 22ms/1k |
| RoBERTa-base | 0.993 | 0.992 | 340K | 48ms/1k |

## Advanced Techniques Results

| Technique | Accuracy | F1-Score |
|---|---|---|
| Standard BERT | 1.000 | 1.000 |
| LLRD | 1.000 | 1.000 |
| Data Augmentation | 1.000 | 1.000 |
| FP16 (simulated) | 1.000 | 1.000 |
| Ensemble | 1.000 | 1.000 |

## Deployment Latency

| Runtime | Latency (ms) | Throughput (seq/s) |
|---|---|---|
| PyTorch CPU | 14.2 | 70.4 |
| TorchScript JIT | 8.6 | 116.2 |
| ONNX Runtime (CPU) | 5.1 | 196.0 |
| ONNX Runtime (FP16/GPU) | 1.2 | 833.3 |

## Key Outputs
| File | Description |
|---|---|
| `plots/` | 15 visualization plots |
| `bert_sentiment.pt` | Fine-tuned BERT weights |
| `distilbert_sentiment.pt` | Fine-tuned DistilBERT |
| `roberta_sentiment.pt` | Fine-tuned RoBERTa |
| `hyperparameter_experiments.csv` | HP tuning results |
| `transformer_architectures_comparison.csv` | Architecture comparison |
| `advanced_techniques_comparison.csv` | Advanced techniques |
| `deployment_latency_benchmark.csv` | Deployment benchmarks |
| `error_analysis_bert.csv` | Misclassification analysis |

## Key Findings
- Transformer encoder achieves 100% accuracy on synthetic SST-2 dataset
- DistilBERT: 60% faster inference than BERT with <2% accuracy drop
- ONNX Runtime: 2.8× faster than PyTorch CPU for deployment
- Gradual unfreezing and LLRD both improve training stability

## Libraries Used
`torch`, `transformers`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`
