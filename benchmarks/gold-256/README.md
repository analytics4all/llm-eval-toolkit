# Gold-256 v1

A machine-verified benchmark for short-answer correctness in Judge Protocol V2.
Each of 256 English questions has a reference and two candidate answers. The
512 labels comprise 256 correct and 256 deliberately incorrect responses.
There are 64 literal reference matches and 192 correct alternatives. No
independent human reviewers have signed off on this release.

## Evaluation design

| File | Use | Questions | Candidates | Questions per domain |
|---|---|---:|---:|---:|
| dev.json | Inspect errors and choose thresholds | 64 | 128 | 8 |
| test.json | Evaluate the frozen strategy once | 192 | 384 | 24 |

Each domain within each split has equal numbers of all four ordered label
pairs. The two tie types distinguish recognizing equivalent responses from
rejecting two incorrect answers. Use the strict repeated grading outcome and
report false accepts, false rejects and per-domain performance separately.
A stable tie can conceal two incorrect grades.

Rows contain an opaque ID, reporting group, prompt, reference, two answers
and the corresponding binary gold labels (1 correct, 0 incorrect). Judge V2
sends no labels or group names to the judge. Treat equivalent formats and
paraphrases as correct. Reject an answer if any of its claims contradict the
prompt or another claim it makes. The 32 policy questions include 23 internally
contradictory responses across 21 questions.

For example, development item g77999 asks what proportion 18 percent represents.
The reference is 0.18. The candidate 18% has the same value, whereas 0.820
expresses the complementary proportion.

## Verification evidence

| Group | Independent computation or comparison |
|---|---|
| equivalence | Decimal division checks ratios, fractions, percentages and decimal forms generated with rational arithmetic |
| measurement | SI prefix exponents check conversions, decimal forms, grouped thousands and scale errors |
| elapsed | Clock subtraction checks hours, minutes and seconds against generated intervals |
| weekday | Gregorian weekday congruence checks Python date results including leap days |
| countries | Debian iso-codes 4.18.0-1 alpha-2 assignments checked against tzdata 2026c-0+deb13u1 |
| elements | Bowserinator Periodic Table atomic numbers checked against andrejewski periodic-table |
| policy | Explicit permission and prohibition rules checked clause by clause, including negation |
| ordering | A topological sort recovers arrival or finish order from before/after relations |

The SI prefix definitions are documented by [BIPM](https://www.bipm.org/en/measurement-units/si-prefixes).
The [source snapshot](sources.json) records input paths, URLs, SHA-256 hashes
of the original files and the shared factual fields. Only unambiguous entries
where the tables agree are eligible. The tables may share upstream sources.
The [audit](audit.json) contains split hashes and per-ID normalized values,
verification method and derived labels. Times in the audit use seconds.

The generator and checker were written separately in the same project. The
checker derives expected results from the rendered prompt before comparing
both answer labels. It uses controlled language rules for this dataset only.
It is unsuitable for grading arbitrary model outputs.

## Reproduce

From this directory, using Python 3.10 or later, run the following offline.

```bash
python verify.py > verified.json
diff -u audit.json verified.json
```

The pinned release was generated with Python 3.12. Run `python build.py` to
regenerate both split files from the frozen snapshot. The optional sources.py
script prints a fresh snapshot from the two Debian files and two public
repositories. Live upstream versions may change.

From the toolkit root, check the run plan with the following commands.

```bash
llm-eval judge-v2 benchmarks/gold-256/dev.json --models ollama:qwen2.5:0.5b ollama:smollm2:360m --output gold-dev --dry-run
llm-eval judge-v2 benchmarks/gold-256/test.json --models ollama:qwen2.5:0.5b ollama:smollm2:360m --output gold-test --dry-run
```

Remove the dry-run flag on development first. Record the model digests, encoder,
prompt, threshold and decision rules before running the held-out split. The
example plan uses 1,792 development calls and 5,376 test calls. No live
inference is required to verify the labels.

## Limitations

The splits use different prompts and question wording within the same eight
families. They share some answer forms, vocabulary and underlying rules.
Treat outcomes as performance on controlled cases. Repeated patterns reduce
effective diversity and can make question-level confidence intervals optimistic.
The balanced label mix does not estimate production error prevalence. There
is no long-form, open-ended or human-preference validation here. Reserve
independent human review for consequential deployment decisions.
