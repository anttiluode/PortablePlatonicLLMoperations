# From transported contrast to gated weights

**Extract → transport → correct the contrast geometry → compile into gated weights.**

The pilot (seed 0, `20261219-172249_city_duel_s0`, contrast run `175800`) is a reason to do this experiment, not its conclusion. The unchanged mapped pulse gave +0.179 nats city-operation selectivity; validation-selected angular beta=8 gave +0.896 on the nine held-out countries, and 2/9 paired crossovers rather than 1/9. Native SmolLM gave +4.102 nats and 2/9 crossovers. The donor difference aligned with the native difference (cosine +0.264), above the signed-permutation null, but mapped common/difference cosine was −0.937. The claim to test is recovery of a weak discriminating component, not transfer of a complete algorithm.

## 1. Replicate first (Windows cmd.exe)

```bat
python3.13 replicate.py --calib-file "D:\anttiluode\NotARepo\calib.txt" --manifest runs\replication.json
```

This invokes the existing `duel.py` then `contrast_duel.py` for seeds 0–4 with the original protocol (seed 0 is the fixed pilot; seeds 1–4 are new). It reuses the earliest compatible local run, checking settings and sampled calibration-text hashes. Keep existing NPZs local. Do not copy just the GitHub JSONs over a complete local run. A missing artifact, process failure, native-gate failure, or interruption is recorded, not silently replaced by a nice seed. Repeat the command with the same manifest to continue pending seeds. Models are loaded sequentially as in the original experiment. It may take several times the previous run's GPU time.

The contrast diagnostic's beta is chosen by validation only for **each** seed. Its original replay gates, signed alignment null, random angle-matched controls, held-out selectivity gain, crossover and equal-norm checks remain intact. The scalar gate is deliberately an exploratory go/no-go, not a significance threshold:

- Fixed five-seed protocol and passing original pilot;
- at least three new clean runs and at least two new runs passing **all six** contrast diagnostic flags;
- new-seed median selectivity gain ≥ 0.5 nats;
- positive mean gain after averaging repeated evaluations within each distinct country, then averaging countries;
- every planned attempt accounted for, and no synthetic results.

The manifest includes every attempt, both before/after scores, gain, native ceiling, count of distinct countries and each failure. Repeated splits of the same country pool are correlated; this is a robustness check, not independent confirmation on a new population. The fixed pilot and some countries have already been inspected. No best-seed selection for the compiler.

## 2. Compile only after the gate passes

```bat
python3.13 compile_gated.py runs\replication.json --calib-file "D:\anttiluode\NotARepo\calib.txt"
```

The script recomputes the replication gate, checks matched artifact/receipt hashes, and refuses **foreign** weight compilation if it fails. A failed gate is shown as a controlled stop with per-seed receipts, not a traceback. Inspect the receipt without loading any model:

```bat
python3.13 compile_gated.py runs\replication.json --status
```

The native mechanism is an independent question. If foreign replication fails, explicitly run the native-only control using the original clean pilot (the original model and artifact checks and all native validation gates still apply):

```bat
python3.13 compile_gated.py runs\replication.json --calib-file "D:\anttiluode\NotARepo\calib.txt" --native-only
```

This produces only native receipts and no foreign patch, even if replication passes. It makes no claim about cross-model portability. The default full experiment remains unchanged.

### Native cue-context follow-up (exploratory)

The first native-only attempt passed detector validation but failed direct native pulse competency after the arbitrary cue prefix was added. This is a new socket, not the original bare prompt. Run:

```bat
python3.13 compile_gated.py runs\replication.json --calib-file "D:\anttiluode\NotARepo\calib.txt" --native-only --adapt-cue
```

This keeps the pilot block fixed at B15, and compares 12 directions at that socket: the original pulses at four doses, context-compensated pulses (`dose * original + mean(h_bare − h_cued)`), and fit-only ICL pulses re-extracted against the exact cued baseline. Both state differences use fit countries only. All candidates are scored on validation, recorded, and selected by the original joint/arm competence rule plus at least +0.5 nats gain over the cued bare baseline; no test score is used for selection. Earlier KV/context routes are not guaranteed equivalent, so geometry alone is not proof.

If no candidate passes, the best validation candidate is used only for a temporary, reversible structural diagnostic (actual write fidelity, compiled margins, wrong-cue leakage and prose effects). No patch receipt is saved, no skill is claimed, and foreign compilation is never attempted. This separates failure of cue-conditioned task competency from failure of the weight-writing mechanism. If the detector itself fails, no weight edit is made. The existing strict default and native-only experiment are unchanged.

### Native weights write the correct direction; next sharpen the gate

The first cue-context compensation run (`compile_native_only_20261219-183358`) selected `context_compensated_x1` on validation:

| Validation arm | Paired crossovers | Selectivity (nats) |
|---|---:|---:|
| Cued bare | 0/7 | −0.046 |
| Original bare pulse, new cue | 3/7 | +1.993 |
| Context-corrected direct injection | 5/7 | +5.586 |
| Two-neuron weight replacement | 5/7 | +4.552 |

Actual residual write cosine = **0.99945**, mean relative error = 0.165, mean positive norm ratio = 0.909. Prose KL = 0.001087 nats/token (640 validation tokens), perplexity ratio = 0.9978. Both operations are present in the same two SwiGLU units (12,288 replaced parameters). This is a real native weight-programming result on **the validation split**. Two checks failed: worst wrong/absent-cue residual write was 0.221 of target norm (required ≤0.10), and selectivity fell by 1.034 nats from direct injection (required ≤0.75). No saved patch and no held-out outcome from that run.

```bat
python3.13 compile_gated.py runs\replication.json --calib-file "D:\anttiluode\NotARepo\calib.txt" --native-only --adapt-cue --sharpen-gate
```

This keeps the same target pulse selection and two-neuron structure. Fit gate reads with explicit wrong/absent-cue endpoint and answer-suffix negatives receiving more weight; compare zero and negative off-targets with steeper SiLU gates and a small gain grid. The negative target is not a physical bias or a new neuron: it is a linear detector fit, designed to move background states into SiLU's low-output region. Choose using validation **write geometry** (actual common/contrast Gram matrix), not downstream city-answer scores. The earlier unsharpened gate is included as a comparator. The thresholds are unchanged, and actual restored-model measurements still decide success. Regardless of compiler validation outcome, if the selected detector passes, evaluate both the fixed prior gate and the selected gate on the held-out countries and neutral prose, label any failed-gate result diagnostic, and never save a validation-failed patch. Report each wrong/absent-cue residual leakage case so we can diagnose the worst offenders. This experiment is native-only; it does not unlock foreign compilation.

### Sharp gate receipts and amplitude follow-up (exploratory)

The `compile_native_only_20261219-184336` run selected `hard_off_0_a8_gain1.1`. The sharp gate **solved off-state leakage**, actually reducing the maximum wrong/absent-cue residual write from 0.2215 to 0.0146 on validation and from 0.2427 to 0.0350 on the nine held-out countries. This required no negative off-target in the selected fit: reweighting hard negatives plus steepening the SiLU was sufficient. The held-out prose KL was 0.001282 nats/token (753 tokens); perplexity 44.5646 → 44.5668. The original, sharp and direct programs had paired crossovers of 4/9, 3/9 and 2/9 respectively (bare 1/9). Sharp compiled selectivity +3.488 nats, original compiled +3.460, corrected direct +4.698. Alternate wording was weak (sharp compiled 1/9; direct 5/9). Validation selectivity +4.167, crossover 4/7 and largest-city accuracy 4/7; native competence and selectivity fidelity failed, so no patch was saved. These are exploratory held-out diagnostics, not a clean portable skill.

Gemini identified a structural risk: the existing common unit's `up` and shared gate both read `g`, so positive gain behaves approximately quadratically. The receipts show large absolute log-probability declines for Canada and China in both compiled gates, but no per-item residual norm was recorded at that time; a quadratic amplitude cliff is a **hypothesis**, not a proven causal diagnosis. The next run freezes the previously selected sharp gate, and fits only the two up rows:

```bat
python3.13 compile_gated.py runs\replication.json --calib-file "D:\anttiluode\NotARepo\calib.txt" --native-only --adapt-cue --sharpen-gate --decouple-up
```

Compare the constant format-anchor common up read (anchor=1 for all query endpoints, including wrong cues) and closed-form product-fit reads, both using fit states only. For the latter, let `a(x) = gain * SiLU(alpha * g(x)) / SiLU(alpha)`. Ridge-regress the desired coefficient pair `[1,s]` or `[0,0]` against `a(x)*x` directly, rather than regressing two reads and multiplying their errors. This is still two biasless SwiGLU units: no additional parameters or gradient steps. Compare common-only and both-up product fits across three ridge strengths. Keep gate, selected cue-compensated pulse pair and neuron indices unchanged. Select decoupled candidate by validation vector geometry, using a predicted 1.2× amplitude cap as an exploratory preference, not an after-the-fact patch acceptance threshold. Re-measure the coupled sharp gate as a fixed comparator.

Each validation/test country and operation now reports actual positive residual norm ratio, relative error and cosine. With the patch off, two oracle diagnostics replay (1) the intended direction scaled to the measured actual write norm, and (2) the exact measured B15 final-token write. If norm-only replay explains the compiled degradation, amplitude is a supported cause; if exact replay differs from compiled behavior, other positions/answer suffix writes may matter. These are diagnostic interventions, not a deployable method and not used for selection. Earlier states and KV are not recreated by a final-token replay. Report failed gates and test results even when no patch can be saved. All original acceptance thresholds remain. These countries have already been inspected in the earlier runs, so further comparisons on them are exploratory; an independent fresh test set is still needed. The experiment is native-only: adding the same context offset to a foreign pulse is mathematically possible but foreign-operation competence remains to be demonstrated.

### Replication receipts, 19 Dec 2026

| Seed | Qwen ICL | Qwen pulse joint | SmolLM ICL | SmolLM pulse joint | Original protocol |
|---|---|---:|---|---:|---|
| 0 | pass | 4/7 | pass | 6/7 | complete |
| 1 | fail | 4/7 (pass) | fail | 6/7 (pass) | stopped before map |
| 2 | fail | 2/7 (fail) | pass | 4/7 (pass) | stopped before map |
| 3 | pass | 3/7 (fail) | fail | 4/7 (pass) | stopped before map |
| 4 | fail | 4/7 (pass) | pass | 5/7 (pass) | stopped before map |

The original gate requires BOTH prompted ICL and native pulses to pass. Thus the four fresh stopped seeds are not failed *transport* measurements, and SmolLM's extracted native pulse actually passes 5/5 validation splits. Seeds 1 and 4 have useful pulse pairs on both sides despite ICL gate failures. Optional exploratory transport on these seeds can use the existing `duel.py --diagnostic --seed 1` or `--seed 4` followed by `contrast_duel.py` on each resulting folder; their original failures remain marked, and these diagnostic runs cannot qualify the original replication or unlock foreign weights. They are chosen on validation evidence, but after inspection of the original runs, not a predeclared replication.
 It compiles the original seed 0's validated native SmolLM pulse pair first; it attempts the foreign corrected pulse pair only after native validation. The source and frozen bridge are exactly those used in the pilot. No city answers enter the gate labels. Both operations are present **at the same time** in one patch, distinguished only by two arbitrary cues:

```text
Operation: blick          Operation: vurn
Input: Australia          Input: Australia
Result:                   Result:
```

Conceptually, write `m + d` for capital and `m - d` for largest city, where `m,d` are the half-sum and half-difference of the actual pair after geometric correction. The MLP already has the required multiplication: a biasless SwiGLU unit produces `SiLU(Wgate x) * (Wup x) * Wdown`. The closed-form compiler fits two read directions on *fit-only* MLP inputs, balanced between cue endpoints and background positions. `g = kg·x`, `s = ks·x` approximate the format gate and signed selector. The two replacement units share the same gate:

| Unit | Gate row | Up row | Down column |
|---|---|---|---|
| Common | α kg | kg | m / SiLU(α) |
| Contrast | α kg | ks | d / SiLU(α) |

Their exact joint contribution before weight quantization is `SiLU(α g)/SiLU(α) * (g m + s d)`. At g=1,s=±1 this is the desired pulse; at g=0 it is zero. This uses a closed-form ridge fit for detectors, not gradient training, and writes values using the actual extracted directions. Unlike inserting two independent operation vectors, the common term is written only once. This is a Moon/WSP-inspired experiment, not a claim that the two papers implement the same scheme.

We replace two existing units at the validated block, ranked by the smallest measured maximum write norm on fit states. That removes their original contributions; therefore the algebra only proves the *new units' output*, not fidelity of the edit or absence of interference. Both are measured. No pretrained checkpoint is overwritten: each measurement restores the old rows and columns, checks exact equality, and saves validation-passing patch receipts with original and replacement arrays.

### Kill tests

1. Fit gate reads only fit countries plus neutral prose, negative cues, cue words in unrelated prose, all off-anchor positions, and answer suffixes. On validation, require sign accuracy ≥85%, mean coefficient errors ≤0.5, 95th percentile absolute negative coefficients ≤0.05. Otherwise stop before any replacement.
2. Test the direct native pulse on the *new cued socket*; require at least half the pairs cross over and ≥65% correctness per arm. The cued format is a new condition, so the bare-prompt ceiling is not assumed to survive it.
3. Native replacement: require actual residual-write cosine ≥0.8, relative error ≤0.5, max absent/wrong-cue write ≤10% of target norm, prose KL ≤0.05 nats/token, perplexity ratio ≤1.05, selectivity within 0.75 nats of direct injection and crossover within one validation item. Native competence gate still applies.
4. Only then attempt foreign corrected values with the **same gate keys and same slots**. Direct foreign selectivity must be positive in the cued validation setting; the same fidelity and background criteria apply. Native and foreign are separate replacement experiments, each with both operations simultaneously installed.
5. Report held-out countries, ordinary prose and an alternate cue template without tuning on them. A validation-pass patch is not necessarily a held-out pass. No broad claim about accumulation of arbitrary skills follows from a two-operation test.

The compiler produces `compile_report.json`, `compile_trials.json` and (only after the relevant validation gate) `native_patch.npz` and `foreign_patch.npz` in a `compile_*` subdirectory of the original contrast run. A failure is an informative result: gate readings, direct-vs-compiled margins, leakage and fidelity identify the stage to fix. Tests cover the synthetic runner and structural formula. Actual models, CUDA, and patched HF weights still need to be tested on the local RTX 3060.

## 3. What comes after

If native and foreign compiled readouts both survive the controls, the natural next experiment is rank and ablate pre-existing contrast neurons in the execution window, measuring whether the same suppression kills native and transported operation selectivity (while leaving shared city pressure). This experiment is not yet implemented and should not be run as evidence for a mechanism until the above receipts exist. If the replication gate fails, study the geometry and sampling instead of compiling foreign weights. The native-only test independently checks the weight-programming mechanism.
