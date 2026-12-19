# Two invented words in SmolLM2’s weights

**19 December 2026** · [Project README](README.md) · [State results](runs/20261219-190835_frozen_states/report.json) · [Individual predictions](runs/20261219-190835_frozen_states/trials.json)

We gave two arbitrary cues a job. **`blick` asks for the capital. `vurn` asks for the largest city by population.** We fitted the edit on countries, froze it, and tried it on 33 US states where those cities differ.

With the state explicitly identified as a US state, the edited model ranked the correct first token highest for **both cues on 26 of 33 states**. The unchanged model with the same cues did that on **zero**. Removing the words “US state of” dropped the edited model to **2 of 33**.

That last result matters as much as the first. The model learned to use the cues in a particular setting. How we describe the thing they act on still matters enormously.

## What came out

Here is the entire prompt for one trial. We changed only `blick` to `vurn` for the other operation.

```text
Operation: blick
Input: US state of California
Result:
```

These are the actual highest-ranked next tokens, with leading spaces omitted.

| Model | Input | `blick` | `vurn` |
|---|---|---|---|
| Original | US state of California | California | California |
| Edited | California | Canberra | Los |
| Edited | US state of California | Sacramento | Los |
| Edited | US state of Texas | Austin | Dallas |

“Los” gets credit for beginning “Los Angeles”. We did not check whether the model finished the name. Texas shows a genuine miss. The capital is right, but the largest city is Houston.

## What changed inside the model

The [compiler](compile_gated.py) replaced the gate and up-projection rows and the down-projection columns of **two existing SwiGLU units**, indices 2488 and 3465 in block 15 of `HuggingFaceTB/SmolLM2-1.7B`. That is six vectors of 2,048 numbers each, or **12,288 weight entries**. We used a closed-form fit with no gradient updates. The remaining weights and tokenizer stayed fixed.

We first measured two changes to SmolLM2’s internal state that steer it toward the two operations. We call these changes *pulses*. For a capital pulse $C$ and a largest-city pulse $L$, we can write

$$
m = (C + L)/2, \qquad d = (C - L)/2.
$$

One unit contributes the shared part $m$. The other contributes a signed difference, ideally $+d$ for `blick` and $-d$ for `vurn`. A shared gate controls when the units contribute. This gives us two ways to ask about the same place while keeping both possible answers in the same category.

The hard part was getting the **size** of the change right. Adding a cue changed the context in which the pulse had to work. We compensated for that context and fitted the up projections separately from the gate so that sharpening the gate need not also amplify the write. The edited model then produced the change during its ordinary forward pass, without an external activation injection.

## Two ways of scoring the same 33 states

The [frozen evaluation](frozen_state_eval.py) kept the patch, block, cues and gains fixed. Each cell below counts states where **both** operations succeeded. The two input formats use the same states.

| Method | Both first tokens top-ranked, plain name | Both first tokens top-ranked, “US state of …” | Both city comparisons correct, plain name | Both city comparisons correct, “US state of …” |
|---|---:|---:|---:|---:|
| Ordinary English instructions | 10/33 | 4/33 | 16/33 | 7/33 |
| Arbitrary cues, unchanged model | 0/33 | 0/33 | 2/33 | 2/33 |
| Cues with direct pulse injection | 6/33 | 12/33 | 24/33 | 29/33 |
| **Cues with edited weights** | **2/33** | **26/33** | **19/33** | **27/33** |

**First-token accuracy** asks whether the desired beginning wins against the whole vocabulary. With explicit state wording, the patch got 31 capitals and 27 largest cities right by this measure. The two sets overlap on 26 states.

**Paired crossover** compares the scores of the two supplied city names. The capital must beat the largest city under `blick`, and the preference must reverse under `vurn`. A third answer can still outrank both.

This explains why the apparent winner changes. With explicit state wording, direct injection won more two-city comparisons, while the patch more often put the right beginning at the top of the vocabulary. The English baseline used one fixed wording per operation. These results do not establish an advantage over prompting in general.

## Where the edit misfires

- **Direction and strength differ.** With explicit state wording, the mean cosine between the actual and intended changes was 0.99978, yet the mean magnitude was only 75% of the target. Near-perfect directional agreement alone cannot guarantee a correct answer.
- **Unfamiliar cues still activate the edit.** Across `dax`, `flim`, `narg` and `zib` with explicit state wording, the unintended change averaged 23.3% of the reference pulse magnitude and peaked at 42.8%. These percentages measure activation size, not wrong-answer rates.
- **Ordinary prose changed less.** Across 1,743 fresh prose tokens, the top prediction stayed the same 98.45% of the time. Mean KL divergence was 0.000975 nats per token. This small sample cannot rule out side effects elsewhere.

The trial table comes from one frozen patch and one pair of related operations. We have evidence that a cue can select a relation on fresh inputs. We have yet to show that many edits can coexist, that the cues survive arbitrary wording, or that one operation can use another’s result internally.

## Can Qwen supply the operation?

This was a **separate activation experiment**. The patch above used SmolLM2’s own pulses. In the [bridge study](runs/20261219-192950_pulse_bridge_study/report.json), we mapped Qwen’s block-20 pulses into SmolLM2’s block 15 using a bridge fitted on neutral prose. We used recipient pulse magnitudes for calibration and selected contrast strength on validation data.

The table reports test selectivity after cue-context compensation, in nats. Selectivity adds the capital’s advantage under the capital cue to the largest city’s advantage under the other cue. Higher values mean a stronger shift in the intended direction.

| Seed | Ridge regression | Scaled orthogonal map | SmolLM2’s own pulses |
|---|---:|---:|---:|
| 1 | +0.75 | +3.19 | +4.76 |
| 4 | +0.77 | +3.11 | +4.13 |

Ridge reconstructed held-out neutral activations better by raw R² on both seeds. The orthogonal map transferred more of the operation contrast on both. **The bridge that best predicted ordinary text activations was a poor choice for this particular intervention.**

Each completed seed tested nine countries. Seeds 2 and 3 failed the original pulse checks, and seed 0 was an earlier pilot excluded from this rerun. The original replication requirement remains unmet. These exploratory results leave open whether a Qwen-derived operation can run from SmolLM2’s weights or whether the models use the same internal algorithm.

## The next test

Keep the native gate fixed and replace only the two output directions with the mapped Qwen directions. Compare the resulting edit with direct injection, the native patch and matched random directions on fresh examples. Include unfamiliar cues and alternate prompt formats from the start.

That would answer a narrower question than whether two models think alike. **Can one model supply a pair of instructions that another model subsequently executes from its own weights?**
