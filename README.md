# Portable Platonic LLM Operations

## [What we found — two invented words in SmolLM2’s weights](FINDINGS.md)

We edited two SwiGLU units so `blick` asks for the capital and `vurn` asks for the largest city.
After fitting on countries, we froze the edit. On **26 of 33** fresh US states, both cues
put the right first token at the top when the input said “US state of …”. Plain state
names gave **2 of 33**. The [full report](FINDINGS.md) includes actual predictions,
controls, unintended activation and the separate exploratory Qwen transfer results.

## New, 20 December: one cue that lasts

Full account: [FINDINGS.md](FINDINGS.md#20-december-update).

- **What broke the patch:** overshooting the shared part `m`. The contrast `d` is much more tolerant.
- **A cleaner gate:** refitted with many wrong words, it fired on 1 of 4,224 wrong-cue prompts and got 31/33 states
  right on both two-city comparisons, in both wordings. It runs as a hook, not yet as plain weights.
- **One cue, then memory:** later uncued questions get the right first token 79.7% of the time, against an 82.0% ceiling
  and 1.6% with the memory wiped. The memory register is engineered.
- **A borrowed controller:** frozen [CorticalTransformer](https://github.com/anttiluode/CorticalTransformer) controllers
  choose the right operation 81.5% of the time from noisy success feedback alone.

| Script | Question | Result |
|---|---|---|
| `md_scale.py` | Does `m` or `d` cause the collapse? | [m](runs/20261220-154810_md_scale/RESULT.md) |
| `md_leak.py` | Does rescaling fix wrong-cue leakage? | [smaller, not fixed](runs/20261220-155253_md_leak/RESULT.md) |
| `md_threshold.py` | Is a hard cutoff enough? | [no](runs/20261220-155546_md_threshold/RESULT.md) |
| `md_refit.py` | Does refitting the gate work? | [yes, as a hook](runs/20261220-160301_md_refit/RESULT.md) |
| `md_memory.py` | Can one cue steer later questions? | [yes, with an engineered register](runs/20261220-160657_md_memory/RESULT.md) |

The patch and gate files the scripts need are included under `runs/`. You also need a plain-text prose file for `calib.txt`
(a different file gives slightly different numbers) and, for `md_memory.py`, a CorticalTransformer checkout alongside this one.

```bat
set PATCH=runs\20261219-172249_city_duel_s0\contrast_angular_20261219-175800\compile_native_only_20261219-185728
python3.13 md_scale.py %PATCH%
python3.13 md_leak.py %PATCH% calib.txt
python3.13 md_threshold.py %PATCH% calib.txt
python3.13 md_refit.py %PATCH% calib.txt 600
python3.13 md_memory.py %PATCH% calib.txt
```

## New: replicate, then compile

```bat
python3.13 replicate.py --calib-file "D:\anttiluode\NotARepo\calib.txt" --manifest runs\replication.json
python3.13 compile_gated.py runs\replication.json --calib-file "D:\anttiluode\NotARepo\calib.txt"
```

**Extract → transport → correct the contrast geometry → compile into gated weights.**
The observed seed-0 pilot recovered +0.896 nats of city-operation selectivity with
validation-selected beta=8, versus +0.179 uncorrected; paired crossovers rose from
1/9 to 2/9. The runner records all five seeds, including failures. The compiler
refuses to compile foreign weights unless replication passes, then tests native before
foreign values using two shared-gate SwiGLU units and reversible in-memory
weight replacements. See [STAGES.md](STAGES.md) for gates, formulas and limits.


If replication stops, inspect each seed's receipt and, independently, test the native compiler:

```bat
python3.13 compile_gated.py runs\replication.json --status
python3.13 compile_gated.py runs\replication.json --calib-file "D:\anttiluode\NotARepo\calib.txt" --native-only
```

The latter tests only SmolLM's own measured operations; it never compiles foreign weights or claims portability.

If the native pulse fails after adding the arbitrary cue prefix, run the exploratory
cue-context correction (fit-only re-extraction or context offset, validation-only
choice; original foreign gate unchanged):

```bat
python3.13 compile_gated.py runs\replication.json --calib-file "D:\anttiluode\NotARepo\calib.txt" --native-only --adapt-cue
```

A failed direct task now has a separately labeled temporary weight-write diagnostic
in this exploratory mode; no deployable patch is saved if the direct task fails.

Real native result: corrected direct and weight-compiled pulses both cross over 5/7
validation countries; compiled selectivity +4.552 nats versus +5.586 direct,
write cosine 0.99945 and prose KL 0.001087. Worst wrong-cue leakage and selectivity
fidelity missed the strict gate. Sharpen the gate without lowering the thresholds:

```bat
python3.13 compile_gated.py runs\replication.json --calib-file "D:\anttiluode\NotARepo\calib.txt" --native-only --adapt-cue --sharpen-gate
```

The new gate is selected by validation write geometry; the prior gate is a fixed
held-out comparator. See [STAGES.md](STAGES.md).

Real sharpened-gate result: worst off-state write fell to 1.46% (validation) and
3.50% (held-out), but native task selectivity still missed the gate. Try the
same fixed gate with an independent up-row read, including a fit-only regression
of the actual gated product:

```bat
python3.13 compile_gated.py runs\replication.json --calib-file "D:\anttiluode\NotARepo\calib.txt" --native-only --adapt-cue --sharpen-gate --decouple-up
```

This records each positive write amplitude and direct replays of its norm and
exact local vector to test the amplitude-cliff hypothesis. Previously observed
held-out countries are exploratory; no foreign patch and no failed-gate patch.

**First real validation-passing native patch:** `compile_native_only_20261219-185728`
passed every validation gate, +5.321 selectivity vs +5.586 direct. The inspected
test yielded 5/9 crossovers vs 2/9 direct, but wrong-cue max leakage 14.5% and poor
alternate wording remain limitations. Freeze the saved local patch; no refitting:

```bat
python3.13 frozen_state_eval.py "runs\20261219-172249_city_duel_s0\contrast_angular_20261219-175800\compile_native_only_20261219-185728" --calib-file "D:\anttiluode\NotARepo\calib.txt"
```

New operands: 33 US states with differing capital and largest 2020 Census place.
This is a fixed cross-domain test and unseen-cue check, not foreign compilation.

**Frozen result:** all 33 states evaluated, without refitting. With typed `US state of …`
operands the two-neuron patch gave 27/33 paired crossovers, 31/33 capital and 27/33
largest-city first-token top-1. Plain operands: 19/33 paired. New-cue write leakage
remains substantial (max 68.5% plain / 42.8% typed); do not claim a reliable dispatcher.

Next, separately diagnose the pulse-competent cross-model seeds 1 and 4:

```bat
python3.13 pulse_bridge_study.py runs\replication.json --calib-file "D:\anttiluode\NotARepo\calib.txt"
```

Compare ridge and raw scaled orthogonal Procrustes on identical neutral prose and
matched norms, with validation-only contrast correction and a cued-socket direct
control. The original replication and foreign weight gate remain unchanged.

## New: contrast survival diagnostic (no recalibration)

```bat
python3.13 contrast_duel.py "runs\20261219-172249_city_duel_s0"
```

Tests whether the operation-specific difference survives today's saved residual
bridge, using the SemanticControlKnob angle sweep, matched-angle controls, and
reconstructed native directions. No weight edits. See [CONTRAST.md](CONTRAST.md).

## New: the capital vs largest-city duel

The first real skills run produced an encouraging **+2.89 nats on all seven held-out
capital answers** (1/7 top-1; 0/7 under shuffled and wrong-operation controls).
FIRST/LAST failed the native SmolLM gate. The tighter follow-up compares two
country-to-city operations on precisely the same operands, scans native sockets
**on validation only**, and scores complete multi-token names.

```bat
python3.13 duel.py --calib-file "D:\anttiluode\NotARepo\calib.txt"
```

[Protocol, gates, sources and interpretation](DUEL.md).
The first real city-duel and contrast reports are under `runs/20261219-172249_city_duel_s0/`. The constructed integration test is not evidence.


**Can an instruction extracted from one frozen transformer make a different frozen transformer execute that instruction on new operands?**

This is the next experiment in [PlatonicQwen](https://github.com/anttiluode/PlatonicQwen), following [ReusableThoughtCompiler](https://github.com/anttiluode/ReusableThoughtCompiler), [ComputationalContinuity](https://github.com/anttiluode/ComputationalContinuity) and [NotARepo](https://github.com/anttiluode/NotARepo). It tests portable **operations**, not just portable concepts or output-token steering. The prior past-tense result showed map-dependent transfer of answer pressure, but did not establish operand-independent computation transfer.

## The decisive experiment

The default experiment separates *which operation* from *which answer*.

| Operation | Source collision (same input and answer) | New recipient input | Desired recipient answer |
|---|---|---|---|
| FIRST | tea, milk, tea → tea | chair, lamp, desk | chair |
| LAST | tea, milk, tea → tea | chair, lamp, desk | desk |

At the early socket, the donor gets different demonstrations of FIRST and LAST **on a separate vocabulary**, but the bare prompt on the recipient is identical for both operations. We extract a single mean demonstrations-minus-bare residual delta per operation. No test item is used to fit this pulse. At a later socket, we extract each source response delta on the same-answer collision list, after its early pulse has run. The two late donors have the same query and answer, but different instructions. Reversing the recipient lists counterbalances absolute word identity and position.

A successful early **joint** result requires both operations to prefer their own endpoint on the very same recipient input. Merely preferring the first or the last word cannot win. Full-vocabulary exact next-token accuracy is separately reported; multi-token answers are excluded, with counts.

The bridge is a reduced-rank ridge fit on separately sampled neutral prose. It is an affine residual-state map for states and a **linear** map (no intercept) for deltas. It is neither fitted on task examples nor a J-space rotation. Two independently calibrated maps keep early instruction transport and late response transport distinct.

The schematic:

```text
source demonstrations ── difference ──> reusable pulse
neutral prose, Qwen + SmolLM ───────────> frozen residual map
                                           │
bare recipient input + mapped pulse ─────> recipient's frozen weights ──> answer
```

## Run locally

Use the Python/CUDA environment already working for your other Qwen experiments. Only one 1.7B model is resident at a time; calibration arrays and map fitting are on CPU. The defaults use 16,384 fit and 4,096 held-out word anchors (or fewer if the corpus is insufficient). Expect CPU RAM use during the matrix fit as well as GPU memory during inference. Avoid replacing a working CUDA PyTorch installation with a CPU wheel.

```bat
python3.13 -m pip install -r requirements.txt
python3.13 portable.py --calib-file "D:\anttiluode\NotARepo\calib.txt"
```

Or create a calibration corpus with `python3.13 makecalib.py`. The loader filters exact task words, nouns and cue words, deduplicates lines, and splits held-out lines **before** collecting matched word anchors. This is a task-neutral operational definition, not a guarantee of no semantic overlap.

The donor defaults to Qwen/Qwen3-1.7B, recipient to HuggingFaceTB/SmolLM2-1.7B. Set `--donor`, `--recipient` to reverse or change models. The injection socket is after the given zero-indexed transformer block, before the next block (or final norm). Default early and late blocks are at 64% and 78% of depth respectively, not fitted on test outcomes. Override with `--source`, `--recipient-block`, `--late-source`, `--late-recipient`. If native validation fails, use validation data to select blocks, then freeze this choice before new held-out testing.

For the six familiar compiler operations (opposite, capital, female, past, young, kind), with families held out:

```bat
python3.13 portable.py --calib-file calib.txt --task skills
python3.13 portable.py --calib-file calib.txt --task past
```

Those runs test early reusable mean pulses; only FIRST/LAST has the paired same-answer late controls. This does **not** export the previous rank-4 parameter edits or learn new weights.

For a fixed configuration across seeds (Windows cmd.exe):

```bat
for %s in (0 1 2 3 4) do python3.13 portable.py --calib-file calib.txt --seed %s
```

Do not treat repeated vocabulary, reverse lists or seed repetitions as independent samples. Use paired analyses and account for reused operands and examples; report all seeds, including failed gates.

## Controls and receipts

| Arm | What it tests |
|---|---|
| Bare | Recipient bias with no operation cue |
| Native | Same extraction method within recipient, validation ceiling |
| Mapped | Source-only pulse, fixed dose, neutral-text bridge |
| Wrong operation, raw and norm-matched | Whether the instruction, not merely a generic push or scale, determines the result |
| Shuffled and random | Norm-matched geometry controls; untransported direction also included if widths match |
| Late mapped / wrong raw / wrong equal norm | Response deltas from collision donors with identical source answer |
| Late lexical matched | Actual donor-context log-prob gradient for the shared answer at the same socket, dose-matched to the response's measured donor log-prob lift |
| Late shuffled | Equal-norm randomized mapped response |

Lexical matching is checked on **both** collision arms, including reinjection fidelity. The report provides the validated subset; if matching is poor, comparison to the lexical control is not interpretable. One matched lexical direction excludes that particular lexical explanation, not every possible output-side explanation.

The program records neutral held-out standardized R², an independent noun transfer diagnostic with shuffled and native controls, native source and recipient pulse / demonstrations validation, donor collision competence, and exact lexical matching fidelity. Failed gates stay in the report: they mean the corresponding interpretation is unresolved, not that the hypothesis is disproven. Passing gates is **not** a statistical verdict. For the primary result compare `paired_selection.mapped.both_forced_correct` and `both_top1` to the same fields for native, wrong-operation, shuffled and random. Late evidence is secondary; late transfer without early transfer is not proof of portable instruction. A positive first/last result is evidence for task-selective causal transport, not proof that the same circuit or algorithm has moved.

## A library you can actually invoke

Each complete run writes:

- `source_library.npz` — extracted source-only directions, model identity, block, dose.
- `mapped_library.npz` — directions ready to inject in the recipient, without demonstrations.
- `map_early.npz` and, for selection, `map_late.npz` — neutral bridge coefficients.
- `report.json` — design, split, gates, validation and summary.
- `trials.json` — per-input per-arm results, answer token, prediction, lift, and selection margin.
- During a run: `partial_report.json` records completed phases.

After a real selection run, substitute the actual run directory:

```bat
python3.13 invoke.py runs\YOUR_RUN\mapped_library.npz first "chair, lamp, desk"
python3.13 invoke.py runs\YOUR_RUN\mapped_library.npz last "chair, lamp, desk"
```

This performs one causal injection into the frozen model and prints next-token candidates. It is not yet a multi-step token-free machine. The exact model revision must match the saved library where a revision is available.

## Verification so far

```bat
python3.13 -m unittest -v
python3.13 portable.py --toy --rank 16 --fit-anchors 512 --held-anchors 128
```

**The toy is a constructed positive-control backend, not a trained language model.** Its known rotation and operation code verify the pipeline, paired controls, artifact generation and the lexical-match bookkeeping; it cannot establish a scientific result. Synthetic exports cannot be invoked as real instructions. The [city experiments](FINDINGS.md) separately tested a native weight edit and cross-model activation transfer. Cross-model weight compilation remains unverified.

The benchmark includes a check against the public model forward to validate the selected-logit shortcut. To share real results, commit `report.json` and `trials.json` from your run (the run directory is ignored by default, so use `git add -f` for those two files). Keep the potentially large map files local unless you specifically intend to publish them.

## Research question

If a fixed source pulse transports under a map calibrated without the task, selects the requested computation on new operands, and beats the wrong-operation controls, we have a reusable cross-model instruction handle. If only late readout deltas survive, we know to look for earlier computational carriers rather than declaring the response to be the instruction.

The longer-term goal is a library of small latent instructions that can be inspected, transported and composed — and eventually compared at the level of the implementing weights and circuits.
