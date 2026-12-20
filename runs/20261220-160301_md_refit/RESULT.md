# Refitting only the gate (20 Dec 2026)

Script: `md_refit.py ... 600`. Closed-form ridge, no gradient steps. m, d, strengths (0.75, 1.3) and neurons frozen.
Fit on 8 countries x 3 wordings, 54 wrong words, 600 prose lines. Ridge and cutoff (0.785) set on validation countries,
words and prose. Tested on 33 US states; "US state of" was not a fitted wording. 40 test words are new; 24 are from earlier tests.

**Verdict: with a hard cutoff, dispatch works for this prompt format. It does not yet work as plain weights.**

| | Old gate, smooth | Old gate, hard, same new validation cutoff | New gate, hard (hook) | New gate, smooth (real weights) |
|---|---|---|---|---|
| Plain, both right | 29/33 | 31/33 | 31/33 | 23/33 |
| Typed, both right | 27/33 | 19/33 | 31/33 | 29/33 |
| Wrong-cue prompts that fire | n/a | up to 53% per group | 1 of 4,224 | n/a |
| KL on lookalike words, plain / typed | 3.72 / 2.79 | 4.60 / 0.24 | 0.00 / 0.02 | 0.01 / 0.08 |
| Prose KL, 64 lines / 300 lines | .00098 / .00086 | .00086 / .00080 | .00096 / .00085 | .00222 / .00116 |

- The one wrong firing was "vurt" (lookalike of vurn) on one typed state. One of 66 right plain cues was missed.
- First attempt, with 64 prose lines, had the same dispatch but fired on about 0.5% of ordinary tokens (prose KL 0.0104):
  `runs/20261220-155946_md_refit`. The larger prose set was added after seeing that.
- **Wording limit:** under "Task: / Query: / Answer:" neither gate fires at all (0%).
- m/d strengths were chosen on these states earlier, so crossover counts are not fully held out. One model, one block, one cue pair.
