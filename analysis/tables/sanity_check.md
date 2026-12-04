## Sanity Check: Wrapper & Multi-PST Hook Parity vs results/sts_reproduce.txt (Qwen2-7B, CoT, seed=3407)

| dataset | vanilla_ours | vanilla_repro | diff_vanilla | tp_native_ours | tp_repro | diff_tp_repro | tp_hook_n1 | diff_hook_vs_native |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| STS12 | 62.78 | 62.77 | 0.01 | 65.07 | 65.00 | 0.07 | 65.07 | 0.00 |
| STS13 | 78.78 | 78.78 | -0.00 | 79.55 | 79.56 | -0.01 | 79.55 | 0.00 |
| STS14 | 68.76 | 68.76 | 0.00 | 71.66 | 71.77 | -0.11 | 71.66 | 0.00 |
| STS15 | 76.83 | 76.83 | 0.00 | 78.00 | 78.04 | -0.04 | 78.00 | 0.00 |
| STS16 | 77.48 | 77.50 | -0.02 | 79.15 | 79.18 | -0.03 | 79.15 | 0.00 |
| STS-B | 74.35 | 74.36 | -0.01 | 78.48 | 78.52 | -0.04 | 78.48 | 0.00 |
| SICK-R | 72.53 | 72.53 | -0.00 | 74.10 | 74.17 | -0.07 | 74.10 | 0.00 |
| Avg. | 73.07 | 73.08 | -0.01 | 75.14 | 75.18 | -0.04 | 75.14 | 0.00 |

> Verifies (1) our cached encoder reproduces Member B's sts_reproduce.txt and (2) our non-invasive hook matches native senllm at num_pst=1.

