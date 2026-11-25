# solar-ir-anomaly

## Results (work in progress)

### Baseline: fine-tuned ResNet18

| | |
|---|---|
| Config | `configs/baseline.yaml` |
| Validation macro-F1 | **0.576** (best epoch: 7) |
| Epochs trained | 10 of 20 (stopped by early stopping, patience 3) |
| Training time | ~8 min on Apple MPS |

Validation macro-F1 fluctuates by ±0.05–0.1 between epochs, while training loss keeps falling.
Next step: per-class analysis to find which classes pull the average down.
