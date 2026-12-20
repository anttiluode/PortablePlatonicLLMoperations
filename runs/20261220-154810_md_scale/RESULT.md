# Scaling m and d separately on the frozen patch (20 Dec 2026)

Script: `md_scale.py`. SmolLM2-1.7B, block 15, native patch, no refitting. The saved 19 Dec receipt
reproduced to three decimals (direct and compiled, plain and typed) before anything was scaled.
|m| = 288.8, |d| = 51.7, cosine +0.063.

**Verdict: the collapse comes from m. Overshooting d costs little.**

Mean log-probability of the correct full answer, clean direct injection:

| Change | Plain states (33) | Typed states (33) | Countries (24) |
|---|---:|---:|---:|
| m x1, d x1 | -3.97 | -1.40 | -2.51 |
| m x1.3 | -11.88 | -9.54 | -8.38 |
| d x1.3 | -4.13 | -1.36 | -2.67 |
| d x1.7 | -4.63 | -1.54 | -3.02 |
| m x0.75 | -0.59 | -0.41 | -1.31 |
| m x0 (d only) | -6.96 | -6.44 | -7.59 |

- m x1.15 adds 43 units of norm and d x1.7 adds 36. On plain states they cost 5.5 and 0.7 nats, so this is not only m being larger.
- Not an m:d balance effect: raising both by 1.3 is as bad as m alone, and m x1.3 with d=0 also collapses.
- Random directions with the same added norm as m x1.3 hurt less (plain -2.2 to -6.9). They do not match its
  total norm, so total size and the m direction are only partly separated.
- Replaying the patch's own per-item amplitudes on plain states: resetting m to nominal gains +2.87 nats
  [1.96, 3.77]; resetting d gains +0.04 [-0.05, 0.14].

Real patch, down columns scaled (paired crossovers; desired first token is top-1):

| Scale | Plain | Typed | Countries |
|---|---|---|---|
| as saved | 19/33; 23% | 27/33; 86% | 14/24; 52% |
| m x0.75 | 27/33; 76% | 23/33; 82% | 16/24; 79% |
| m x0.75, d x1.3 | 29/33; 80% | 27/33; 83% | 15/24; 81% |

Limits: these scales were read off the same operands they are scored on, and the countries include the
fit and validation rows. Wrong-cue leakage and prose cost were not re-measured. One model, one block, one patch.
