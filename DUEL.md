# The same-class city duel

## Why this test

The first real seed in `runs/20261219-163249_skills_s0/` found that a **fixed** Qwen capital pulse
(derived from European and American examples) lifted all seven eligible new capital answers in SmolLM:
+2.89 nats on average, versus -0.55 for the raw wrong operation and -0.37 for shuffled.
Exactly **one of seven** became the next-token top prediction. Native recipient accuracy was 7/7.
The prior capital validation sets had only two eligible single-token targets per model, so
the validation gate was not satisfied. This was exploratory, not proof.

A geographical-topic or city-class vector could explain some of that improvement.
The new test asks for two operations with the same operand and output class:

| Input | CAPITAL | LARGEST CITY |
|---|---|---|
| Australia | Canberra | Sydney |
| Canada | Ottawa | Toronto |
| Turkey | Ankara | Istanbul |
| Brazil | Brasilia | Sao Paulo |

Both directions are tested on **each** new country, with no instruction, demonstrations,
candidate choices or answer text in the bare query when the pulse is injected.
The same input and the same two possible answer strings are scored in both conditions.
An intervention that just increases the probability of city names, as a class, cannot
by itself cause the required two-way switch. This still does not rule out more specific
semantic steering (e.g. a portable relation cue), nor prove two models use the same circuit.

## Run

```bat
python3.13 duel.py --calib-file "D:\anttiluode\NotARepo\calib.txt"
```

This is separate from the original `portable.py`; the previous experiments and saved runs
are preserved. Only one 1.7B model is loaded at a time as before. No weight updates, trained
target projector or external router. Native validation adds inference passes before alignment;
the neutral calibration sizes and ridge defaults are unchanged.

If either model fails native validation, the program writes a **native_gate_failed** report
with both complete scan tables, then stops before testing transport. Inspect those numbers
first. Do not select a block or dose using transported test results. A separate
`--diagnostic` run permits testing provisional directions despite native failure but preserves
the failure gates in the report. An exploratory centered-pulse variant is `--centered`;
it removes the average of both operation vectors before transport and should be reported
separately. Neither variant is an excuse to drop negative seeds.

Repeat a fixed configuration across seeds (cmd.exe):

```bat
for %s in (0 1 2 3 4) do python3.13 duel.py --calib-file "D:\anttiluode\NotARepo\calib.txt" --seed %s
```

The same country pool is reused across seeds; do not treat repetitions as independent subjects.
You can restrict the native search in a predeclared follow-up with `--source-blocks 17 18 19`
and `--recipient-blocks 14 15 16 17`. The defaults span roughly 44–75% depth
and doses 0.5, 1, 1.5. Nothing is selected using test data.

## Exact protocol

1. **Frozen facts and splits.** 24 countries with different capital/largest labels.
   For each seed, eight fit, seven native-validation and nine held-out countries.
   The split is stratified by definition-sensitive versus core records.
2. **Paired source extraction**. For each of the eight fit countries, use the same
   five other countries in the same order for each demonstration condition. The
   answer examples differ by operation. The demonstration prefix explicitly states
   the desired relation (capital or largest by population); this is a deliberate
   change from the original unlabeled ICL extraction, to avoid ambiguity about
   what the instructions mean. Average the last-token residual of the shown prompt
   minus the identical bare `Input: country\nResult:` prompt. This yields one
   direction per operation at each candidate socket. Nothing from a test country
   participates in direction extraction.
3. **Native gate first.** On each model independently, score the two candidate
   answers under its own ICL and scan its own directions on validation countries.
   Pick block plus scalar dose using joint crossover accuracy, then minimum
   per-operation accuracy, then selectivity margin. The predeclared gate requires
   at least five eligible validation pairs, at least 50% joint correct and 65%
   per-operation accuracy, both for ICL and the selected pulse. Validation labels
   tune the native socket/dose, not a cross-model fit. No held-out task labels
   enter the choice. If either gate fails, default stop.
4. **Task-neutral alignment.** Separately sample neutral prose, exclude all city,
   country and relation words by exact word match, then fit a reduced-rank ridge
   correspondence at the two *selected native sockets*. Held-out prose R² and a
   noun transfer diagnostic check map competence. Apply only its linear delta
   component to the two already-dosed Qwen directions. No target-task fitting,
   per-operand scale or recipient-native norm rescaling of the mapped directions.
5. **Frozen test.** Both arms always score each exact candidate string on the
   same query. Use the same single, fixed vector for all held-out countries in
   each operation. Each vector is added after its chosen block, at the original
   prompt's final token only. The remaining recipient weights compute the result.

### Multi-token answers: score the whole string

Unlike v1, the city duel uses summed autoregressive conditional log probabilities
of the **complete tokenized answer string**, with the pulse pinned to the original
prompt's final position, even for later answer tokens. It does not move the pulse to
the answer's last token or give the model future tokens. Prompt/answer token boundaries
are checked separately in each model; exclude a pair if either string is unscorable.
A real-model runtime check compares the first teacher-forced token score to the
ordinary prefix-only forward with and without a small residual edit.

These are probabilities of exact string continuations (not including a terminator).
They are **not free-generation top-1 accuracy**. Length, spelling and alias preferences
can bias absolute scores. Because both interventions score the very same two strings,
the paired selectivity margin is useful even when there is an overall preference.
The more stringent success criterion requires capital to win under the capital pulse
and largest to win under the largest pulse, on the same country. Test pairs
are never selected based on their outcomes.

## Controls

| Arm | Meaning |
|---|---|
| bare | No pulse, same bare query in both arms |
| native | Independently validated SmolLM directions |
| mapped | Source-only Qwen pulse through neutral prose map |
| wrong_raw / wrong_equal_norm | Other operation, unchanged or matched to correct pulse norm |
| common | Mean of mapped directions, same vector in both arms |
| shuffled | One shared signed permutation of the mapped pair, preserving relative geometry |
| random | Random pair with same norms and relative angle as mapped pair |
| cue_only_mapped / cue_only_equal_norm | Map a Qwen explicit relation-cue-only pulse without demonstrations; raw or equal mapped norm |
| untransported | Norm-matched source vectors without map, if widths match |

Cue-only transport provides a particularly important diagnostic: if it succeeds as
well as the full pulse, a relation concept or cue may be sufficient. It is not evidence
that the pulse has transplanted a multi-step algorithm. Do not claim that a failed
cue-only arm rules out every lexical explanation.

The report includes raw per-operation full-string log-prob lift, forced preference,
joint crossover, and paired selectivity
`[log P(capital)-log P(largest)]_CAP - [log P(capital)-log P(largest)]_LARGEST`.
The core subset excludes predeclared ambiguous population definitions; report it as
well as the full set, not whichever looks better. A passing gate is necessary for
interpretation, not a statistical discovery threshold. Replicate across seeds, donors,
recipients and relations before making broad claims.

## Outputs

- `report.json`: split, calibration hashes, native grids, selected sockets and gates,
  neutral map diagnostics and held-out summaries.
- `trials.json`: paired candidate log-probs, token counts, constituent token log-probs,
  per-condition margins/lifts and crossover flag, all arms.
- `source_library.npz` and `mapped_library.npz`: runnable directions in their corresponding
  residual spaces, including injection socket and model metadata. Source vectors already
  include the selected source dose. `map_early.npz` contains the separate linear bridge.

After a complete real run, use `invoke.py runs\YOUR_RUN\mapped_library.npz capital "Australia"`
or substitute `largest`. It prints one next-token distribution; for multi-token city names
the benchmark measures the complete continuation, while this legacy invocation tool
does not generate the full city name.

To share results, force-add just `report.json` and, on complete runs, `trials.json` since
the runs directory is ignored.

## Label provenance and limitations

A small fixed diagnostic set, not a geography leaderboard. The English city spellings
in `duel_data.py` are normalized for modeling. Labels use the snapshot of reported
largest-by-population cities in these two compilations (accessed Dec 19, 2026):
- [World Population Review, 2026 capital/largest cities](https://worldpopulationreview.com/country-rankings/capitals-that-are-not-the-largest-city-by-country)
- [List of countries whose capital is not their largest city](https://en.wikipedia.org/wiki/List_of_countries_whose_capital_is_not_their_largest_city)

Population boundaries, urban versus administrative definitions, official versus
de facto seats, and recent demographic changes vary across countries. In particular
Sydney vs Melbourne, Shanghai vs Chongqing, and the federal status of Bern deserve
caution; other marked records have source/definition ambiguity or small-city knowledge
limitations. The core subset is deliberately predeclared. The test only scores the
two frozen canonical names, not aliases; a correct alternative spelling can lose.
Nine held-out countries per seed is still a small sample. It cannot establish
a population-wide effect on its own.

## Mechanistic follow-up

Gemini's suggestions on native circuit ablation and the **true** Jacobian-lens split
are worth testing *after* a reproducible same-class crossover. A logit-lens proxy is
not the true Jacobian lens, and current results do not establish orthogonal verbalizable
and non-verbalizable computational channels. Native ablation that removes the mapped
effect would support that it depends on the ablated machinery, but it would not alone
prove a uniquely identical algorithm.

## Status

The CPU constructed backend and regression tests pass. The real Qwen/SmolLM path
requires the first actual local GPU run. Synthetic results are explicitly marked
and synthetic libraries cannot be invoked in a real model.
