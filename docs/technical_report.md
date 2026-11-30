# Measuring What the Parser Can Be Trusted With: Interpretable Analysis and Syntax Reliability Estimation for Learner English Essays

Technical report — Essay Analyzer project
Aleksandr (GitHub: morsalex2003), November 2026

## Abstract

Essay Analyzer is an interpretable NLP engine for English learner writing. It
reports descriptive lexical and syntactic measurements linked to exact
evidence in the text and deliberately produces no exam score. Syntactic
complexity measures for learner essays depend on a dependency parser trained
mostly on native-speaker text, and learner errors can break those parses
silently. The core contribution of the project is therefore a *syntax
reliability* layer: a set of rule-based consistency checks that flag
sentences whose parse probably misrepresents the clause inventory or
hierarchy. I describe a revised clause detector, the reliability heuristic
and its versions, a logistic-regression comparison model, and an evaluation
designed to avoid optimistic reporting: a student-level split of a public
learner corpus, evaluation plans committed before any holdout data were
selected, blind labelling, and paired exact tests. On development data the
best rule set reaches precision 0.88–0.89 and recall 0.68–0.76. On three
pre-registered holdout batches (98 students in total) warning precision stays
at about 0.81–0.87, but recall falls to 0.24–0.49. The learned model is
not reliably better than the rules on held-out data and, on the later
batches, raises about twice as many false warnings. The main finding is that warnings remain
trustworthy when they fire, while most parser failures on unseen learners,
especially in non-finite constructions, go undetected.

## 1. Motivation and scope

Automated feedback on learner writing usually ends in a score. Scores are what
learners ask for, but they hide the evidence they are based on and are hard to
validate without large rated corpora. This project takes the opposite
position:

- every metric has a documented token policy and points to exact character
  offsets in the text;
- descriptive findings are not turned into judgements: an unknown word is not
  labelled a spelling error, repetition is not labelled poor style, and a
  reliability warning is a statement about *measurement quality*, not about
  grammar;
- learner English is the default input, so non-standard forms are expected
  and are never silently corrected.

The project began as a learning project and was gradually turned into a small
research instrument. The question that drove most of the work is narrow:
*when the engine reports a syntactic complexity figure for a learner essay,
how often is that figure built on a parse that is actually wrong, and can the
system tell?*

## 2. System overview

One spaCy `Doc` (spaCy 3.8, `en_core_web_sm`) is built per text and shared by
all components. Lexical and syntactic analysis depend only on this shared
layer and never on each other. `analyze_writing()` returns one versioned JSON
result; a command-line interface, student and teacher reports, and a revision
comparison are clients of that result.

**Lexical measures.** Type-token ratio and moving-average TTR (MATTR, window
50; Covington & McFall, 2010) with explicit token policies; a `wordfreq` Zipf
frequency profile in which out-of-vocabulary tokens are reported separately
and never counted as sophisticated vocabulary; a CEFR vocabulary profile
(CEFR-J Wordlist 1.5 with the Octanove C1/C2 profile); and an opt-in,
research-only EFLLex profile (Dürlich & François, 2018), kept separate
because of its non-commercial license.

**Syntactic measures.** Sentence length statistics, mean dependency distance
and tree depth, clause counts (Section 3), clause density, dependent clause
ratio, and a sentence-level subordination ratio. A sentence segmenter (v2)
separates headings and list markers from the following sentence and does not
split citation abbreviations such as "et al.".

**Application layer.** Student and teacher reports with evidence offsets and
no score, a revision comparison that reports metric deltas and resolved or
new issues without labelling changes as improvements, and a contract for
evidence-grounded, requirement-level *task alignment* (`met`,
`partially_met`, `not_met`, `not_assessed`, never aggregated into a score).
Task alignment has protocols, validators, and reviewer worklists, but no
model and no human-reviewed pilot yet (Section 9).

**Short texts.** Reports add an explicit note below about 150 words, and the
result states when MATTR falls back to plain TTR because a text has fewer
content words than one window. This matters because current exam formats
(for example, the 2026 TOEFL iBT writing tasks) produce short responses.

## 3. Clause detection

The first version counted `VERB` tokens as clauses. This proxy mixed finite
clauses with infinitives and participles and counted each coordinated
predicate as a new clause even when it shared a subject ("She opened the door
and left").

Clause Detection v2 separates three quantities: finite clauses, dependent
finite clauses, and non-finite predicative units. A coordinated finite
predicate counts as a separate clause only with evidence of separate
predication, primarily its own subject. Three conservative refinements were
made for learner English: finite `parataxis` with independent predicate
evidence is recognized; an explicit infinitive marker overrides conflicting
finite morphology in complements; and verbal non-finite `pcomp` structures
count as non-finite units. Subordination ratio and complex-sentence
percentage use finite dependent clauses only.

Version 2.2 adds three rules found during corpus annotation: a modal attached
to the next auxiliary ("should" → "have"), a past tense mis-tagged as a
participle but having its own subject, and a base-form verb with its own
subject and no "to" (learner agreement errors such as "he go"), except after
bare-infinitive governors such as "make" or "let".

Components that were evaluated on v2.1 output are *frozen* on v2.1: given a
newer summary, they recompute the v2.1 summary from the same parse. Without
this, a detector fix would silently change the behaviour of the reliability
heuristic and invalidate earlier results. Every record stores the detector
version it was computed with.

## 4. The syntax reliability task

**Labels.** Each sentence is labelled against the parse and the clause
summary that the engine actually produced:

- `RELIABLE`: the parse supports the reported clause inventory and hierarchy;
- `MOSTLY_RELIABLE`: a local attachment error that does not change the
  clause-level measurements;
- `UNRELIABLE`: the clause inventory or hierarchy is materially wrong;
- `NOT_ANALYZABLE`: the span is not a sentence that can be analyzed (for
  example, a heading or a fragment).

For evaluation, `UNRELIABLE` is the positive class, `RELIABLE` and
`MOSTLY_RELIABLE` are negative, and `NOT_ANALYZABLE` is excluded.

**Heuristic v1.2.** The reference system is a set of structural consistency
signals computed from the existing parse and clause summary without a second
pipeline: for example, a non-finite root that has finite dependents, a
nominal root with finite auxiliary support, finite predication that the
clause summary does not represent, suspicious coordination topology, and
comma-linked clauses with leftward hierarchy evidence. Signals combine into
three categories (HIGH, MEDIUM, LOW). These categories are engineering
thresholds, not probabilities. The evaluated operating point treats MEDIUM or
LOW as a warning.

**Later versions.** Each version was added only after an error analysis and
evaluated on data it was not designed on:

- v1.3 adds three error-pattern warnings from the corpus pilot (a bare
  gerund after a preposition, a finite-classified reduced clause without a
  subject, a modal attached to a non-verbal head);
- v1.4 warns when a sentence span disagrees with a boundary that segmentation
  v2 decides (a heading glued to the next sentence, a citation split after
  "et.");
- v1.5 (optional) parses the essay a second time with the transformer model
  `en_core_web_trf` and warns when a clausal dependent that the small model
  parses as a verb is nominal in the transformer parse, which usually means a
  noun misread as a verb. The transformer parse is used only as evidence;
  every metric still comes from the small model.

Two candidate warnings were rejected before any code change because they
failed on development data: a noun-lemma-as-verb rule, and disagreement with
a second parser of the same family (`en_core_web_md`), which mostly repeats
the small model's mistakes.

**Learned comparison model.** A structural feature schema extracts 44 parse,
morphology, clause, and tree features per sentence, plus the 19 individual
v1.2 signals. Model A uses the structural features and Model B uses both
groups, each with fold-local standardisation and class-balanced logistic
regression. The features contain no lexical identity and no student or essay
identifiers.

## 5. Data and annotation

**Development data.** Dataset v1 contains 232 labelled sentences from 28
essays by two pseudonymized students. The second source is the CELL corpus,
a public learner corpus of academic essay assignments written by
undergraduates at the Open University of Hong Kong between 2018 and 2020
(Leung, Chow & Ge, 2022). The local inventory has 2,857 essays from 491
students; only the essay body (`Intro + Body + Conclusion`) is used, with
HTML unescaped and no language correction. The development set used for the
second ML round combines Dataset v1 with a 420-sentence CELL pilot: 37
students, 63 essays, and 652 sentences (504 usable, 102 unreliable, 46 not
analyzable).

**Student-level split.** Before any reliability error inspection, all 491
CELL students were assigned to development (393) or an untouched holdout (98)
with a fixed seed. The assignment used only student identity, period and
course coverage, and essays-per-student bins. No essay, sentence, or
revision by one student can appear on both sides. The text-free assignment
is tracked publicly (`split_v1.json`); each later opening of holdout students
is recorded in the same file.

**Labelling.** Labels are model-assisted. In the CELL pilot, a language model
proposed labels and the project owner reviewed every non-`RELIABLE` label and
a seeded random sample of 40 `RELIABLE` labels. All 138 reviewed
non-`RELIABLE` labels were confirmed, and 3 of the 40 sampled `RELIABLE`
labels were changed to `MOSTLY_RELIABLE`. Holdout labels came from a
separate, *sealed* model session that saw only a blind packet: each sentence
with its neighbours, the token parse, the clause heads, and the guideline,
with no heuristic verdicts, model outputs, code, or development results. The
owner then reviewed all non-`RELIABLE` labels and a seeded sample of
`RELIABLE` ones before the labels were locked by hash. The session that
designed each system never read holdout text or labels; its scripts printed
counts only.

**Privacy.** Learner texts, sentences, and labels never enter version
control. Beyond `.gitignore`, a pre-commit hook refuses staged files in
private locations, new data files that are not on a public allow-list, and
added lines that assign a value to a learner-text field. The tracked
repository contains only protocols, schemas, aggregate reports, and the
text-free split.

## 6. Evaluation protocol

All development estimates use cross-validation grouped by student (five-fold
`StratifiedGroupKFold`), so no student appears in both training and
evaluation folds. Thresholds are either fixed at 0.5 or chosen inside
training folds only.

Each holdout batch followed a plan committed to the repository *before* any
holdout student was selected. The plan fixes the sample, the parse context,
the annotation procedure, the systems and their versions, the metrics, the
primary paired comparison, the decision rule, and the opening procedure.
Precision and recall are reported with Wilson 95% intervals. Systems are
compared on the same sentences with exact McNemar tests on discordant
catches and on discordant false warnings. Each plan ran exactly once, and
nothing was changed after a run.

## 7. Results

**Development (600 sentences on which v1.2 gives a verdict, 96 unreliable,
student-grouped).**

| System | Precision | Recall |
|---|---|---|
| Heuristic v1.2 | 0.869 | 0.552 |
| Heuristic v1.3 | 0.882 | 0.625 |
| Heuristic v1.4 | 0.890 | 0.677 |
| Heuristic v1.5 (transformer check) | 0.880 | 0.760 |
| Model B, threshold 0.5 | 0.516 | 0.677 |
| Model B, threshold chosen in training folds | 0.864 | 0.531 |

At a fixed threshold both learned models find more unreliable sentences but
raise 8–12 times as many false warnings. With in-fold thresholds, Model B
matches v1.2 rather than improving on it: 48 of its 51 caught errors are ones
v1.2 also catches. Adding nine error-pattern features made the model worse
(average precision 0.577 against 0.716), because the patterns are rare and a
single occurrence dominates the standardised linear model. The v1.3–v1.5
development gains are optimistic in-sample estimates, because each rule was
chosen on these sentences.

**Holdout (three pre-registered batches, 98 students).** Precision / recall:

| Batch | Students | Analyzable (unreliable) | v1.2 | v1.3 | v1.4 | v1.5 | Model B |
|---|---|---|---|---|---|---|---|
| 1 | 25 | 277 (54) | .81 / .24 | .82 / .26 | — | — | .85 / .32 |
| 2 | 36 | 362 (66) | .83 / .29 | .85 / .35 | .87 / .49 | — | .72 / .32 |
| 3 | 37 | 410 (75) | .82 / .31 | .81 / .35 | .82 / .37 | .82 / .43 | .68 / .35 |

The pre-registered decisions were:

- **Batch 1:** v1.3 against v1.2 was *inconclusive*. It added one catch and
  no false warning (p = 1.0).
- **Batch 2:** v1.4 against v1.3 was *confirmed*. It caught nine unreliable
  sentences that v1.3 missed and lost none (exact McNemar p = 0.004), at the
  cost of one extra false warning. v1.4 became the default.
- **Batch 3:** the transformer check v1.5 against v1.4 was *inconclusive*.
  It added four catches and lost none (p = 0.125), with one extra false
  warning, so it stays optional.

Against the frozen v1.2, v1.5 added nine catches on batch 3 (p = 0.004).

Recall by failure type explains most of the gap. On batch 1, v1.2 caught 1 of
13 segmentation errors and 1 of 16 non-finite inventory errors. Segmentation
improved with v1.4: on batch 2, 12 of 22 segmentation errors were caught,
compared with 3 for v1.2. Non-finite inventory errors remain the largest
blind spot (12 of 30 caught on batch 3, even with the transformer check).

## 8. Discussion

**Precision transfers; recall does not.** Across 98 unseen students, a
warning is correct about 81–87% of the time, close to the development
precision. Recall drops by roughly half compared with development data, so
the absence of a warning is weak evidence that a parse is correct. For a
feedback tool this asymmetry is acceptable only if it is stated plainly: a
warning justifies hiding or qualifying a syntax metric for that sentence,
but the lack of one does not certify the metric.

**Pre-registration removed most of the apparent progress.** Every rule added
after an error analysis looked clearly better on development data. On
holdout data, one of three decisions was a confirmed improvement, and the
size of each gain shrank. For example, the transformer check found 8 extra
errors among 31 misses on development data but only 4 among 47 on holdout
data. Without fixed plans, the development figures would have been reported
as the result.

**Learned models did not beat transparent rules.** With around 600 labelled
sentences, the logistic model largely reproduces the rules it was given as
features. On holdout batch 1 it caught more errors than v1.2, but the gain
was not significant (p = 0.22), and on batches 2 and 3 its development
threshold produced 8 and 12 false warnings against 4–7 for the rules. More
training data, not more features, would be needed before a learned model is
worth its loss of transparency.

**A labeller shift is confounded with the population shift.** Holdout labels
came from a different sealed session and had a higher `UNRELIABLE` share
(19% on batch 1) than the pilot (14%). Part of the recall drop may come from
labelling rather than from the learners, and this design cannot separate the
two.

## 9. Limitations

- Labels are model-assisted and owner-reviewed, not independent human gold.
  A single reviewer checked them, and no inter-annotator agreement was
  measured.
- All holdout data come from one corpus of university academic essays. The
  results say nothing about other learner populations, task types, or the
  short responses produced in current exam formats.
- The holdout is now fully used. Further reliability changes can only be
  estimated on development data until new independent texts are collected.
- spaCy `en_core_web_sm` remains the parser for all metrics. The reliability
  layer flags failures; it does not repair them.
- No score, proficiency estimate, or validity argument for any metric as a
  measure of writing quality is offered.
- The task-alignment component has never been evaluated: its protocols and
  tooling exist, but no human-reviewed pilot has been run.

## 10. Future work

The next steps are:

- collect a new, independent sample with human double annotation, to measure
  agreement and to separate labeller effects from population effects;
- target non-finite inventory errors, for example with a parser trained on
  learner data;
- run the task-alignment pilot with two independent reviewers and an
  adjudicator before any model is connected.

## References

- Covington, M. A., & McFall, J. D. (2010). Cutting the Gordian knot: The
  moving-average type–token ratio (MATTR). *Journal of Quantitative
  Linguistics*, 17(2), 94–100.
- Dürlich, L., & François, T. (2018). EFLLex: A graded lexical resource for
  learners of English as a foreign language. *Proceedings of LREC 2018*.
- Honnibal, M., Montani, I., Van Landeghem, S., & Boyd, A. (2020). spaCy:
  Industrial-strength natural language processing in Python.
- Leung, C. H. D., Chow, M. Y. V., & Ge, H. (2022). The Chinese and English
  Learner Language Corpus (CELL Corpus). Mendeley Data, V2.
  doi:10.17632/gs4ppd7sz3.2
- Leung, C. H. D., Chow, M. Y. V., & Ge, H. (2022). A learner corpus is born
  this way: From raw data to processed dataset. *Data in Brief*, 44, 108527.
- McNemar, Q. (1947). Note on the sampling error of the difference between
  correlated proportions or percentages. *Psychometrika*, 12(2), 153–157.
- Octanove Labs. Octanove Vocabulary Profile C1/C2, version 1.0. CC BY-SA 4.0.
- Speer, R. wordfreq (version 3). Zenodo.
- Tono, Y. (ed.). CEFR-J Wordlist, version 1.5. Tokyo University of Foreign
  Studies, via Open Language Profiles.
- Wilson, E. B. (1927). Probable inference, the law of succession, and
  statistical inference. *Journal of the American Statistical Association*,
  22(158), 209–212.

The full decision log, including rejected ideas and the reasons for each
frozen component, is in [PROJECT_HISTORY.md](../PROJECT_HISTORY.md).
Aggregate holdout reports are in `data/syntax_reliability/external/cell/`.
