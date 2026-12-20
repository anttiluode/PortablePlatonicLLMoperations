# Hard threshold on the gate (20 Dec 2026)

Script: `md_threshold.py`. Cutoff 0.490, fixed before any state was seen: midpoint between the lowest right cue (0.841) and highest
wrong cue (0.140) on 7 country validation rows. Above it, write exactly 0.75 m +/- 1.3 d; below it, nothing. Runs as a hook;
a plain biasless SwiGLU unit cannot do this.

**Verdict: right cues got better, dispatch did not pass. One fixed cutoff does not travel to new cues or wording.**

| | Plain soft | Plain hard | Typed soft | Typed hard |
|---|---|---|---|---|
| Both answers correct | 29/33 | 31/33 | 27/33 | 31/33 |
| Desired first token top-1 | 80% | 89% | 83% | 89% |
| 4 earlier novel cues: KL / fires | 1.09 / - | 4.97 / 55% | 0.31 / - | 0.00 / 0% |
| 16 new nonsense cues | 2.09 / - | 6.22 / 80% | 1.37 / - | 4.23 / 51% |
| 4 ordinary words | 3.09 / - | 8.31 / 98% | 1.81 / - | 7.02 / 82% |
| Prose KL per token | 0.00098 | 0.00418 | (same test) | (same test) |

- Within one wording the gate ranks right above wrong almost perfectly (AUROC 0.990 to 1.000). The scale shifts: right cues read 0.89 to
  1.30 on plain and 0.70 to 0.92 on typed, so a cutoff that suits one is wrong for the other.
- The validation cutoff was too low because it only saw two easy wrong cues.
- The m/d scales were chosen on these same states earlier, so the crossover counts are not held out. The gate cutoff is.
