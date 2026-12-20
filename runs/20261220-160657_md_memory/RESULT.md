# One cue, then memory (20 Dec 2026)

Script: `md_memory.py`. SmolLM2-1.7B with the refitted cue gate (hook), a held sign s, and a second closed-form read that
recognises a bare "Input: X / Result:" slot (fitted on countries). Every trial is a separate prompt: only s is carried.

**Verdict: one cue steers later uncued questions, and the cleaned gate is what keeps the memory from being corrupted.**

Exp 1: 400 streams of 60 events, opposite cue at event 30, half bare questions, a quarter wrong words, a quarter prose.
Score: the desired first token is top-1 on uncued questions about US states (11,702 questions per arm).

| Arm | All | 16-29 events after the cue |
|---|---:|---:|
| Memory, refitted gate | 79.7% | 79.7% |
| Operation given directly (ceiling) | 82.0% | 82.1% |
| Leaky memory, retention .9508 | 77.3% | 72.2% |
| Memory on the OLD gate (its recalibrated cutoff) | 61.7% | 54.1% |
| Another stream's memory | 41.0% | 40.7% |
| Memory wiped | 1.6% | 1.6% |

- Unpatched model with a worked example from another state in context: 68% (62% with 8 prose lines between). It sees an answer,
  the memory sees only a cue word, so this is a reference point, not a matched control.
- Wrong words overwrite memory in 0% of 2,112 prompts with the new gate and 22% with the old one. Prose: 1 of 300 lines.
- Prose KL with memory loaded: 0.00085, same as without. Both answers right by hand-set memory: 31/33 states.
- Two of 66 cues (Alaska and Oregon with vurn) were missed by a hair in batches of 66, not stored backwards. One at a time all 66 fire.
- Live sequential run of 120 events: memory correct 100%, 51 of 53 top tokens identical to the batched table used for the streams.

Exp 2: no cue at all. Frozen Phase 4A controllers (trained on the toy lattice) choose SmolLM's operation from a success bit
that is wrong 18% of the time, with hidden switches at 4%. Mean of 3 controllers.

| Controller | Right operation | Right answer | False switch |
|---|---:|---:|---:|
| Adaptive | 81.5% | 67.7% | 9.5% |
| Fixed | 80.6% | 67.1% | 15.4% |
| Last evidence | 72.3% | 60.1% | 82.9% |
| Bayesian reference | 83.2% | 68.2% | 5.6% |
| State reset | 50.0% | 40.9% | 50.2% |

Limits: the sign register is engineered, so persistence itself is not a finding. The controller is a generic scalar that only sees
action and success, so its transfer is expected rather than surprising. The query slot also fires on non-places ("Input: canoe").
Two operations, one prompt format, one model. Largest-city answers are weak (66.7% vs 97.0%), which limits Exp 2.
