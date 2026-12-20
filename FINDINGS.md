# Two invented words in SmolLM2’s weights

**19 December 2026** · [Update, 20 December](#20-december-update) · [Project README](README.md) · [State results](runs/20261219-190835_frozen_states/report.json) · [Individual predictions](runs/20261219-190835_frozen_states/trials.json)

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

<a id="20-december-update"></a>

# 20 December: why it broke, a cleaner gate, and one cue that lasts

Everything below starts from the frozen 19 December patch. $m$, $d$ and the two neurons were never refitted. "Both comparisons" is the paired-crossover score defined above, and "first token" is the share of single questions whose desired first token ranks highest. US states are the test set throughout.

## The collapse comes from $m$

We scaled the shared part $m$ and the contrast $d$ separately. Mean log-probability of the correct full answer under **direct injection**, where the amplitude is exact:

| Change | Plain names | "US state of …" |
|---|---:|---:|
| none | −3.97 | −1.40 |
| $m$ × 1.3 | **−11.88** | **−9.54** |
| $d$ × 1.3 | −4.13 | −1.36 |
| $m$ × 0.75 | **−0.59** | **−0.41** |
| $m$ removed | −6.96 | −6.44 |

$m$ is needed, but only within a narrow range. $d$ tolerates much more. The vector $m$ is 5.6 times longer than $d$, but that is not the whole reason: $m$ × 1.15 and $d$ × 1.7 add similar norm and cost 5.5 and 0.7 nats on plain names.

This explains most of the gap between wordings. The patch happened to write $m$ at about 0.75 strength with "US state of …" and at about 1.07 with plain names. In the edited weights, $m$ × 0.75 and $d$ × 1.3 moved plain names from 19/33 to 29/33 on both comparisons, and left the explicit wording at 27/33. **We chose those two numbers on these same states**, so the improvement is not held out. [Scaling result](runs/20261220-154810_md_scale/RESULT.md)

## The gate needed more wrong words, not only a cutoff

Turning $m$ down reduced the effect of wrong cues but left the gate equally unselective ([leakage](runs/20261220-155253_md_leak/RESULT.md)). A hard cutoff on the old gate failed: most new nonsense words still fired on plain names ([threshold](runs/20261220-155546_md_threshold/RESULT.md)).

We then refitted **only the gate**, in closed form, on countries with 54 wrong words, three wordings and 600 lines of prose. The cutoff came from separate validation data.

| | Old gate, rescaled weights | New gate, hard cutoff |
|---|---:|---:|
| Both comparisons, plain names | 29/33 | 31/33 |
| Both comparisons, "US state of …" | 27/33 | 31/33 |
| Next word changed by new nonsense cues, plain names | 77% | 3% |
| Prose KL, nats per token | 0.00098 | 0.00096 |

It fired on 1 of 4,224 wrong-cue prompts, for `vurt`. A first attempt with 64 prose lines fired on about 0.5% of ordinary tokens, so the prose set was enlarged after seeing that. [Refit result](runs/20261220-160301_md_refit/RESULT.md)

**This gate runs as a hook, not as plain weights.** Compiled into two ordinary SwiGLU units, it still ignores wrong words, but plain names drop to 23/33.

## One cue, then memory

Each question is a separate prompt, so the context window carries nothing. A cue sets one number $s$, and a second fitted read recognises a bare `Input: … / Result:` question and acts on $s$. Streams mixed uncued questions with wrong words and prose.

| Uncued questions | First token |
|---|---:|
| Memory with the new gate | 79.7% |
| Operation supplied every time (ceiling) | 82.0% |
| Memory with the old gate | 61.7% |
| Another stream's memory | 41.0% |
| Memory wiped | 1.6% |

With the old gate, 22% of wrong-word prompts overwrote the memory. With the new gate, none of 2,112 did. We built the register that holds $s$, so persistence itself is not a finding. The streams look up saved model outputs; a live run of 120 events gave the same top token on 51 of 53 questions.

## A controller from another project can choose the operation

We connected the frozen Phase 4A controllers from [CorticalTransformer](https://github.com/anttiluode/CorticalTransformer), trained on a small NumPy lattice, without retraining. There is no cue. The controller sees only its own choice and a success signal that is wrong 18% of the time, while the required operation switches without warning. This test also uses saved model outputs.

| Controller | Right operation | First token |
|---|---:|---:|
| Adaptive | 81.5% | 67.7% |
| Fixed | 80.6% | 67.1% |
| Last result only | 72.3% | 60.1% |
| Bayesian reference | 83.2% | 68.2% |
| State reset | 50.0% | 40.9% |

The controller never sees the content, so it should not care which model it drives. That makes this transfer useful rather than surprising. [Memory and controller result](runs/20261220-160657_md_memory/RESULT.md)

## What remains open

- One model, one block, two operations and one prompt format. Under `Task: / Query: / Answer:` the gate never fires.
- The bare-question read also fires on non-places such as `Input: canoe`.
- The rescaling was tuned on the test states, and the new gate is not yet plain weights.
- No Qwen-derived operation was tested here. The question under [The next test](#the-next-test) still stands.
- The patch and gate files are included under `runs/`. The prose file we used is not, so reruns with other text will differ slightly.

**Proposed next:** [layer 6b](https://doi.org/10.1016/j.neuron.2025.11.024) suggests a memory of a different kind, where using a circuit makes it easier to recruit again after it has gone quiet. Nothing above does that. A fair test needs several competing operations: practise one, disengage it, do something else, then measure whether it returns faster or more reliably than with a fixed-gain controller or a plain latch. Facilitation should act on selection and leave $m$ bounded.
