# Leakage and prose cost at the rescaled m/d (20 Dec 2026)

Script: `md_leak.py`. Frozen patch, down columns scaled, nothing fitted. Write size is relative to the original
nominal pulse. KL and "top token changed" compare the next token with the unpatched model.

**Verdict: rescaling shrinks the leak and its effect, but does not fix the gate.**

Novel wrong cues (dax, flim, narg, zib), saved -> m x0.75, d x1.3:

| Set | Mean write | Max write | Mean KL | Top token changed | Wrong write / right write |
|---|---|---|---|---|---|
| plain | 0.386 -> 0.291 | 0.685 -> 0.518 | 2.63 -> 1.12 | 71% -> 58% | 0.36 -> 0.35 |
| typed | 0.232 -> 0.175 | 0.413 -> 0.309 | 0.74 -> 0.32 | 51% -> 31% | 0.31 -> 0.31 |
| country | 0.288 -> 0.217 | 0.564 -> 0.428 | 1.28 -> 0.50 | 52% -> 35% | 0.30 -> 0.29 |

- Known wrong cues: worst write 0.416 -> 0.312. Still above the project's 0.10 limit.
- Prose KL per token: 0.000975 -> 0.000979. Simply zeroing the two units costs 0.000859, so most of that cost
  comes from removing the original units.
- The leak is mostly m (plain, rescaled: mean c_m 0.29, mean |c_d| 0.16; m is 5.6 times longer).
- Cues differ a lot: narg leaks least (0.04 to 0.12), dax/flim/zib leak 0.20 to 0.39.

Checks: plain leaks and prose KL match the 19 Dec receipt exactly. Typed novel max was 0.413 here and 0.428 in the
receipt; the original function still returns 0.428, so the gap is in this script's run, probably its different
batch padding (not proven).
