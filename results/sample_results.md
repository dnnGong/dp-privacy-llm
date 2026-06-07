# Sample Results Format

The script prints and can save a table like this:

| configuration | noise_multiplier | epsilon | perplexity | mia_auc | extraction_rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard LoRA | 0.0 | inf | 15.20 | 0.645 | 0.94 |
| Weak Privacy | 0.3 | 39.98 | 26.27 | 0.449 | 0.94 |
| Medium Privacy | 0.8 | 2.43 | 27.16 | 0.464 | 0.97 |
| Strong Privacy | 1.5 | 0.53 | 27.36 | 0.473 | 0.97 |

These example values were taken from the original notebook output and should be rerun in your environment before reporting final claims.

