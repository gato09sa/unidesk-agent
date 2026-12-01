### E2 – Prompting strategies for the router (deterministic preset)

| Model | Strategy | Accuracy | Invalid JSON | Avg latency (s) | Main confusions |
|---|---|---|---|---|---|
| qwen2.5:3b | zero_shot | 88% | 0 | 3.9 | multi_part->regulations (1), multi_part->calendar (1), out_of_scope->calendar (1) |
| qwen2.5:3b | few_shot | 96% | 0 | 4.2 | multi_part->regulations (1) |
| qwen2.5:3b | cot | 92% | 0 | 9.3 | multi_part->calendar (1), out_of_scope->calendar (1) |
| gemma3:1b | zero_shot | 68% | 0 | 7.2 | multi_part->regulations (3), out_of_scope->regulations (2), out_of_scope->calendar (2) |
| gemma3:1b | few_shot | 64% | 0 | 2.2 | multi_part->regulations (3), out_of_scope->calendar (2), calendar->regulations (1) |
| gemma3:1b | cot | 60% | 0 | 7.9 | multi_part->regulations (3), calendar->regulations (2), out_of_scope->regulations (2) |
