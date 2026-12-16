# Expert labels

- `development/zh-v1/tau-labels-12.json` is the unmodified Chinese pilot export. It contains 12 expert decisions (including two uncertain) and 88 unlabeled prompts.
- `agreement/zh-v1/` contains the prior Codex annotations and the comparison for the 12 labeled prompts. This is a developer comparison, not agreement between two human experts. No disagreements have been adjudicated.
- Match by language, dataset version and item ID. Check the context, chunks and continuation before comparing. Positions are one-based display indices. Missing evidence positions are unannotated. Uncertain answers are kept separate from definite disagreements.
- English cases use a new version. Do not transfer annotations or evidence positions across languages.
- `development/en-v1/prompts.json` preserves the 100 unlabeled English prompts in display order.
- `development/en-v1/tau-label-en-v1-edge-8-8.json` is the unmodified English expert export for eight selected boundary cases. `agreement/en-v1/comparison-edge-8.json` pairs it with the prior Codex labels without adjudication. Compare segment positions only for matching labels with both positions supplied. This selected subset cannot estimate agreement across all 100 prompts.

For the English replay, use [the adjudications](agreement/en-v1/review.md)
and [the frozen targets](agreement/en-v1/merged-v2/full/reference.json).
The targets distinguish seven reviewed cases, 92 development expectations
and one unscored text-only case (#39). Only #8 and #49 have expert evidence
positions. Treat the remaining positions as development hypotheses. Labels
and positions enter scoring only after predictions are saved.
