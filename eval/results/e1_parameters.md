### E1 – Router (few-shot, Qwen2.5 3B), 3 runs per configuration

| Config | T / top-p / top-k | Accuracy (mean of 3) | Accuracy per run | Consistent cases | Invalid JSON | Avg latency (s) |
|---|---|---|---|---|---|---|
| deterministic | 0.1 / 0.9 / 20 | 96% | 96%, 96%, 96% | 100% | 0 | 2.8 |
| balanced | 0.6 / 0.9 / 40 | 95% | 92%, 96%, 96% | 96% | 0 | 2.8 |
| creative | 1.0 / 0.95 / 100 | 93% | 92%, 96%, 92% | 96% | 0 | 2.8 |
