# Changelog

## 0.2.0

- `ate_backdoor` now adjusts for the confounders; it returns `Result`.
- Counterfactual, necessity and sufficiency no longer overwrite the intervened node; they return `Option`.
- `propensity_score` now conditions on the given values.
- `discover` returns undirected associations, not a DAG.
- Missing data and unknown nodes are reported, not read as zero.
- Repeated edges and non-finite strengths are refused.
