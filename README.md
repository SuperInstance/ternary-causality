# Ternary Causality

**Ternary Causality** provides causal inference for ternary strategy systems — featuring CausalDAG construction, do-calculus interventions, counterfactual reasoning, association search in observational data, and treatment effect estimation.

## Why It Matters

Correlation doesn't imply causation. When fleet agents change strategies, we need to know: did the strategy change cause the outcome, or was a confounder responsible? Ternary Causality provides Pearl's do-calculus adapted for ternary variables {-1, 0, +1}, enabling intervention analysis ("what if we forced strategy +1?"), counterfactual reasoning ("what would have happened with strategy -1?"), and effect estimation (ATE, CATE). This helps move fleet optimization from observational to causal.

## How It Works

### Causal DAG

A directed acyclic graph where nodes are ternary variables and edges represent causal relationships:

```
A → B → C
D → B
```

Topological sort uses Kahn's algorithm. `add_edge` refuses cycles (breadth-first search).

### Do-Calculus Intervention

`do(X = x)` forces X to value x and severs its incoming edges, then every node
with parents is recomputed: the strength-weighted sum of its parents, `+1` above
0.5, `-1` below -0.5, else `0`. The model is deterministic; there are no
probabilities in it.

### Counterfactual Engine

"Given we observed X=x, Y=y, what would Y have been if X=x'?" The nodes without
parents are the background conditions. Observed values set them, the observation
is checked against the model, then the intervention is applied. An impossible
observation gives `None`.

### Associations

`CausalDiscovery` lists pairs whose correlation or mutual information passes a
threshold. It does not learn a causal graph: pairs have no direction, and the
threshold is not a significance test.

### Effect Estimation

```
ATE = E[Y | do(X=+1)] - E[Y | do(X=-1)]
```

`ate` computes this in the DAG model. `ate_backdoor` estimates it from samples by
stratifying on the confounders you name, and returns an error when a stratum
lacks treated or control samples. It does not choose or check the adjustment set.
`cate` is the unadjusted difference of means within one subgroup.

## Quick Start

```rust
use ternary_causality::{CausalDAG, EffectEstimator, Ternary};

let mut dag = CausalDAG::new();
let strategy = dag.add_node("strategy", Ternary::Zero);
let performance = dag.add_node("performance", Ternary::Zero);
dag.add_edge(strategy, performance, 1.0);

let estimate = EffectEstimator::new(dag).ate(strategy, performance).unwrap();
println!("ATE: {:.1}", estimate.average_treatment_effect);
```

## API

| Type | Description |
|------|-------------|
| `CausalDAG` | Directed acyclic graph, propagation, d-separation |
| `Intervention` | do-calculus intervention |
| `CounterfactualEngine` | "What if?" in the deterministic model |
| `CausalDiscovery` | Pairwise associations in data |
| `EffectEstimator` | ATE in the model; adjusted differences from samples |
| `Ternary` | Neg (-1), Zero (0), Pos (+1) |

## Version history

- 0.2.0: real backdoor adjustment and counterfactuals; missing data is reported. See CHANGELOG.md and see crates.io.

## Architecture Notes

Ternary Causality provides causal reasoning for fleet strategy evaluation in SuperInstance. In γ + η = C, the do-calculus answers "what causes γ (growth)?" while counterfactuals reveal η (what we avoid by choosing γ over alternatives). The conservation law γ + η = C is itself a causal claim: the sum is invariant under strategy perturbations that conserve total effort.

See [ARCHITECTURE.md](https://github.com/SuperInstance/SuperInstance/blob/main/ARCHITECTURE.md) for causal inference architecture.

## References

1. Pearl, J. (2009). *Causality: Models, Reasoning, and Inference*, 2nd ed. Cambridge University Press.
2. Spirtes, P. et al. (2000). *Causation, Prediction, and Search*, 2nd ed. MIT Press.
3. Hernán, M. A. & Robins, J. M. (2020). *Causal Inference: What If*. Chapman & Hall/CRC.

## License

MIT
