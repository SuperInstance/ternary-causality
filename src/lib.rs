//! # ternary-causality
//!
//! Causal inference for ternary strategy systems.
//!
//! Provides:
//! - `CausalDAG` — directed acyclic graph for causal relationships
//! - `Intervention` — do-calculus style interventions
//! - `CounterfactualEngine` — "what would have happened" reasoning
//! - `CausalDiscovery` — learn causal structure from observational data
//! - `EffectEstimator` — estimate causal effects (ATE, CATE, etc.)

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

/// Ternary value: -1, 0, or +1
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Ternary {
    Neg,
    Zero,
    Pos,
}

impl Ternary {
    pub fn value(&self) -> i8 {
        match self {
            Ternary::Neg => -1,
            Ternary::Zero => 0,
            Ternary::Pos => 1,
        }
    }

    pub fn from_i8(v: i8) -> Option<Self> {
        match v {
            -1 => Some(Ternary::Neg),
            0 => Some(Ternary::Zero),
            1 => Some(Ternary::Pos),
            _ => None,
        }
    }

    /// The next value of a fixed per-thread sequence. It starts from the same
    /// seed on every thread, so it is repeatable and not for security.
    pub fn random() -> Self {
        thread_local! {
            static STATE: Cell<u64> = const { Cell::new(12345) };
        }
        STATE.with(|s| {
            let v = s
                .get()
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            s.set(v);
            match (v >> 33) % 3 {
                0 => Ternary::Neg,
                1 => Ternary::Zero,
                _ => Ternary::Pos,
            }
        })
    }
}

#[derive(Debug, Clone)]
pub struct CausalNode {
    pub id: usize,
    pub name: String,
    pub value: Ternary,
    pub observed: bool,
}

/// Edge in a causal DAG with optional strength
#[derive(Debug, Clone)]
pub struct CausalEdge {
    pub from: usize,
    pub to: usize,
    pub strength: f64,
}

/// Directed Acyclic Graph for causal relationships
#[derive(Debug, Clone)]
pub struct CausalDAG {
    nodes: Vec<CausalNode>,
    edges: Vec<CausalEdge>,
    adj: HashMap<usize, Vec<usize>>,     // parent -> children
    parents: HashMap<usize, Vec<usize>>, // child -> parents
}

impl Default for CausalDAG {
    fn default() -> Self {
        Self::new()
    }
}

impl CausalDAG {
    pub fn new() -> Self {
        CausalDAG {
            nodes: Vec::new(),
            edges: Vec::new(),
            adj: HashMap::new(),
            parents: HashMap::new(),
        }
    }

    pub fn add_node(&mut self, name: &str, value: Ternary) -> usize {
        let id = self.nodes.len();
        self.nodes.push(CausalNode {
            id,
            name: name.to_string(),
            value,
            observed: true,
        });
        id
    }

    /// Adds `from -> to`. Returns `false`, changing nothing, for an unknown
    /// node, a self loop, a repeated edge, a cycle or a non-finite strength.
    pub fn add_edge(&mut self, from: usize, to: usize, strength: f64) -> bool {
        if from >= self.nodes.len()
            || to >= self.nodes.len()
            || from == to
            || !strength.is_finite()
            || self.edges.iter().any(|e| e.from == from && e.to == to)
        {
            return false;
        }
        // Check if adding this edge creates a cycle
        if self.would_create_cycle(from, to) {
            return false;
        }
        self.edges.push(CausalEdge { from, to, strength });
        self.adj.entry(from).or_default().push(to);
        self.parents.entry(to).or_default().push(from);
        true
    }

    fn would_create_cycle(&self, from: usize, to: usize) -> bool {
        // BFS from 'to' to see if we can reach 'from'
        let mut visited = HashSet::new();
        let mut queue = VecDeque::new();
        queue.push_back(to);
        while let Some(node) = queue.pop_front() {
            if node == from {
                return true;
            }
            if visited.insert(node) {
                if let Some(children) = self.adj.get(&node) {
                    for &child in children {
                        queue.push_back(child);
                    }
                }
            }
        }
        false
    }

    pub fn nodes(&self) -> &[CausalNode] {
        &self.nodes
    }

    pub fn edges(&self) -> &[CausalEdge] {
        &self.edges
    }

    pub fn children_of(&self, node: usize) -> Vec<usize> {
        self.adj.get(&node).cloned().unwrap_or_default()
    }

    pub fn parents_of(&self, node: usize) -> Vec<usize> {
        self.parents.get(&node).cloned().unwrap_or_default()
    }

    pub fn topological_sort(&self) -> Vec<usize> {
        let n = self.nodes.len();
        let mut in_degree = vec![0usize; n];
        for edge in &self.edges {
            in_degree[edge.to] += 1;
        }
        let mut queue: VecDeque<usize> = (0..n).filter(|&i| in_degree[i] == 0).collect();
        let mut result = Vec::new();
        while let Some(node) = queue.pop_front() {
            result.push(node);
            if let Some(children) = self.adj.get(&node) {
                for &child in children {
                    in_degree[child] -= 1;
                    if in_degree[child] == 0 {
                        queue.push_back(child);
                    }
                }
            }
        }
        result
    }

    /// Returns `false` if there is no such node.
    pub fn set_node_value(&mut self, node: usize, value: Ternary) -> bool {
        match self.nodes.get_mut(node) {
            Some(n) => {
                n.value = value;
                true
            }
            None => false,
        }
    }

    pub fn get_node_value(&self, node: usize) -> Option<Ternary> {
        self.nodes.get(node).map(|n| n.value)
    }

    /// Compute node values based on parent contributions
    pub fn propagate(&mut self) {
        let order = self.topological_sort();
        for node_id in order {
            let parent_ids = self.parents.get(&node_id).cloned().unwrap_or_default();
            if parent_ids.is_empty() {
                continue;
            }
            let mut sum = 0.0;
            for &pid in &parent_ids {
                let pv = self.nodes[pid].value.value() as f64;
                let strength = self
                    .edges
                    .iter()
                    .find(|e| e.from == pid && e.to == node_id)
                    .map(|e| e.strength)
                    .unwrap_or(1.0);
                sum += pv * strength;
            }
            let new_val = if sum < -0.5 {
                Ternary::Neg
            } else if sum > 0.5 {
                Ternary::Pos
            } else {
                Ternary::Zero
            };
            self.nodes[node_id].value = new_val;
        }
    }

    /// Get ancestors of a node
    pub fn ancestors(&self, node: usize) -> HashSet<usize> {
        let mut ancestors = HashSet::new();
        let mut stack = vec![node];
        while let Some(n) = stack.pop() {
            if let Some(parents) = self.parents.get(&n) {
                for &p in parents {
                    if ancestors.insert(p) {
                        stack.push(p);
                    }
                }
            }
        }
        ancestors
    }

    /// Get descendants of a node
    pub fn descendants(&self, node: usize) -> HashSet<usize> {
        let mut descendants = HashSet::new();
        let mut stack = vec![node];
        while let Some(n) = stack.pop() {
            if let Some(children) = self.adj.get(&n) {
                for &c in children {
                    if descendants.insert(c) {
                        stack.push(c);
                    }
                }
            }
        }
        descendants
    }

    /// d-separation test: are X and Y d-separated given Z?
    /// Whether `z` d-separates `x` from `y`. `None` (not known) if any node
    /// does not exist or `x == y`.
    pub fn d_separated(&self, x: usize, y: usize, z: &HashSet<usize>) -> Option<bool> {
        let n = self.nodes.len();
        if x >= n || y >= n || x == y || z.iter().any(|&v| v >= n) {
            return None;
        }
        // Use the bayes-ball algorithm
        let mut visited = HashSet::new();
        let mut queue = VecDeque::new();
        queue.push_back((x, true)); // (node, going_up)
        let mut reachable = HashSet::new();

        while let Some((node, going_up)) = queue.pop_front() {
            if visited.contains(&(node, going_up)) {
                continue;
            }
            visited.insert((node, going_up));

            if !z.contains(&node) {
                reachable.insert(node);
            }

            if going_up && !z.contains(&node) {
                // Can continue up through parents and down through children
                for &parent in self.parents.get(&node).unwrap_or(&vec![]) {
                    queue.push_back((parent, true));
                }
                for &child in self.adj.get(&node).unwrap_or(&vec![]) {
                    queue.push_back((child, false));
                }
            } else if !going_up {
                if !z.contains(&node) {
                    // Continue down through children
                    for &child in self.adj.get(&node).unwrap_or(&vec![]) {
                        queue.push_back((child, false));
                    }
                }
                if z.contains(&node) {
                    // v-structure: go up through parents
                    for &parent in self.parents.get(&node).unwrap_or(&vec![]) {
                        queue.push_back((parent, true));
                    }
                }
            }
        }

        Some(!reachable.contains(&y))
    }
}

/// Intervention: do(X = x) operation
#[derive(Debug, Clone)]
pub struct Intervention {
    pub node: usize,
    pub value: Ternary,
}

impl Intervention {
    pub fn new(node: usize, value: Ternary) -> Self {
        Intervention { node, value }
    }

    /// Apply intervention to a DAG: set node value and cut incoming edges
    /// Forces the node to the value, cuts its incoming edges and propagates.
    /// Returns `false`, changing nothing, if there is no such node.
    pub fn apply(&self, dag: &mut CausalDAG) -> bool {
        if !dag.set_node_value(self.node, self.value) {
            return false;
        }
        let parents_to_remove = dag.parents.remove(&self.node).unwrap_or_default();
        dag.edges.retain(|e| e.to != self.node);
        for p in &parents_to_remove {
            if let Some(children) = dag.adj.get_mut(p) {
                children.retain(|&c| c != self.node);
            }
        }
        dag.propagate();
        true
    }

    /// The outcome under this intervention; `None` if either node is unknown.
    pub fn interventional_value(&self, dag: &CausalDAG, outcome_node: usize) -> Option<Ternary> {
        let mut modified = dag.clone();
        if !self.apply(&mut modified) {
            return None;
        }
        modified.get_node_value(outcome_node)
    }
}

/// Counterfactuals in the deterministic model that the DAG defines: nodes
/// without parents are the background conditions, every other node is computed
/// from its parents by [`CausalDAG::propagate`]. No probabilities are involved.
#[derive(Debug, Clone)]
pub struct CounterfactualEngine {
    dag: CausalDAG,
}

impl CounterfactualEngine {
    pub fn new(dag: CausalDAG) -> Self {
        CounterfactualEngine { dag }
    }

    /// Takes observed root values from `observed` (unobserved roots keep their
    /// stored value), then intervenes. `None` if a node is unknown, or if an
    /// observation cannot happen in this model.
    pub fn counterfactual(
        &self,
        observed: &[(usize, Ternary)],
        intervention_node: usize,
        counterfactual_value: Ternary,
        outcome_node: usize,
    ) -> Option<Ternary> {
        let mut world = self.dag.clone();
        for &(node, value) in observed {
            if !world.set_node_value(node, value) {
                return None;
            }
        }
        world.propagate();
        if observed
            .iter()
            .any(|&(node, value)| world.get_node_value(node) != Some(value))
        {
            return None;
        }
        Intervention::new(intervention_node, counterfactual_value)
            .interventional_value(&world, outcome_node)
    }

    /// But-for test against a `Zero` cause: with the cause at `cause_value` the
    /// effect is `observed_effect`; would it differ with the cause at `Zero`?
    /// `None` if a node is unknown, `cause_value` is `Zero`, or the model does
    /// not give `observed_effect` under `cause_value`.
    pub fn necessity(
        &self,
        cause_node: usize,
        cause_value: Ternary,
        effect_node: usize,
        observed_effect: Ternary,
    ) -> Option<bool> {
        if cause_value == Ternary::Zero {
            return None;
        }
        let under =
            |v| Intervention::new(cause_node, v).interventional_value(&self.dag, effect_node);
        if under(cause_value)? != observed_effect {
            return None;
        }
        Some(under(Ternary::Zero)? != observed_effect)
    }

    /// Whether forcing the cause to `cause_value` gives the effect the same
    /// sign. `None` if a node is unknown or `cause_value` is `Zero`.
    pub fn sufficiency(
        &self,
        cause_node: usize,
        cause_value: Ternary,
        effect_node: usize,
    ) -> Option<bool> {
        if cause_value == Ternary::Zero {
            return None;
        }
        let effect = Intervention::new(cause_node, cause_value)
            .interventional_value(&self.dag, effect_node)?;
        Some(effect.value() * cause_value.value() > 0)
    }
}

pub type Sample = HashMap<usize, Ternary>;

/// Causal discovery from observational data
#[derive(Debug)]
pub struct CausalDiscovery {
    node_names: Vec<String>,
}

impl CausalDiscovery {
    pub fn new(node_names: Vec<&str>) -> Self {
        CausalDiscovery {
            node_names: node_names.iter().map(|s| s.to_string()).collect(),
        }
    }

    /// Compute correlation between two variables across samples
    /// Pearson correlation. `None` if there are no samples, a sample lacks
    /// either variable, or either variable never varies.
    pub fn correlation(samples: &[Sample], x: usize, y: usize) -> Option<f64> {
        let pairs = Self::pairs(samples, x, y)?;
        let n = pairs.len() as f64;
        let mean_x = pairs.iter().map(|p| p.0 as f64).sum::<f64>() / n;
        let mean_y = pairs.iter().map(|p| p.1 as f64).sum::<f64>() / n;
        let (mut cov, mut var_x, mut var_y) = (0.0, 0.0, 0.0);
        for &(vx, vy) in &pairs {
            let (dx, dy) = (vx as f64 - mean_x, vy as f64 - mean_y);
            cov += dx * dy;
            var_x += dx * dx;
            var_y += dy * dy;
        }
        let constant = |f: fn(&(i8, i8)) -> i8| pairs.iter().all(|p| f(p) == f(&pairs[0]));
        if constant(|p| p.0) || constant(|p| p.1) {
            return None;
        }
        Some(cov / (var_x.sqrt() * var_y.sqrt()))
    }

    fn pairs(samples: &[Sample], x: usize, y: usize) -> Option<Vec<(i8, i8)>> {
        if samples.is_empty() {
            return None;
        }
        samples
            .iter()
            .map(|s| Some((s.get(&x)?.value(), s.get(&y)?.value())))
            .collect()
    }

    /// Pairs `(i, j, r)`, `i < j`, whose correlation `r` has `|r| > threshold`.
    /// These are associations, not causes: they have no direction, and the
    /// threshold is not a significance test. A variable that never varies is in
    /// no pair. `None` if `threshold` is NaN, there are no samples, or a sample
    /// lacks a variable.
    pub fn discover(&self, samples: &[Sample], threshold: f64) -> Option<Vec<(usize, usize, f64)>> {
        self.associations(samples, threshold, |x, y| {
            Self::correlation(samples, x, y).map_or((0.0, false), |r| (r, r.abs() > threshold))
        })
    }

    /// Like [`Self::discover`], scored by the plug-in mutual information in
    /// nats, keeping pairs with a score above `threshold`.
    pub fn discover_mutual_info(
        &self,
        samples: &[Sample],
        threshold: f64,
    ) -> Option<Vec<(usize, usize, f64)>> {
        self.associations(samples, threshold, |x, y| {
            let mi = Self::pairs(samples, x, y).map_or(0.0, |p| Self::mutual_info(&p));
            (mi, mi > threshold)
        })
    }

    fn associations(
        &self,
        samples: &[Sample],
        threshold: f64,
        score: impl Fn(usize, usize) -> (f64, bool),
    ) -> Option<Vec<(usize, usize, f64)>> {
        let n = self.node_names.len();
        let complete =
            !samples.is_empty() && samples.iter().all(|s| (0..n).all(|i| s.contains_key(&i)));
        if threshold.is_nan() || !complete {
            return None;
        }
        let mut found = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                let (value, keep) = score(i, j);
                if keep {
                    found.push((i, j, value));
                }
            }
        }
        Some(found)
    }

    fn mutual_info(pairs: &[(i8, i8)]) -> f64 {
        let n = pairs.len() as f64;
        let mut joint = [[0usize; 3]; 3];
        let (mut mx, mut my) = ([0usize; 3], [0usize; 3]);
        for &(x, y) in pairs {
            let (i, j) = ((x + 1) as usize, (y + 1) as usize);
            joint[i][j] += 1;
            mx[i] += 1;
            my[j] += 1;
        }
        let mut mi = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                if joint[i][j] > 0 {
                    let pxy = joint[i][j] as f64 / n;
                    mi += pxy * (pxy * n * n / (mx[i] as f64 * my[j] as f64)).ln();
                }
            }
        }
        mi.max(0.0)
    }
}

/// Interventions on the DAG model: the outcome under `do(cause)` set to each
/// value, and `average_treatment_effect = effect_positive - effect_negative`.
#[derive(Debug, Clone)]
pub struct EffectEstimate {
    pub average_treatment_effect: f64,
    pub effect_positive: f64,
    pub effect_negative: f64,
    pub effect_neutral: f64,
}

/// Why an effect could not be estimated from samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffectError {
    /// There are no samples (for `cate`: none that meet the condition).
    NoSamples,
    /// A sample has no value for this node.
    MissingValue(usize),
    /// Some stratum of the confounders lacks treated (+1) or control (-1) samples.
    NoOverlap,
    /// A confounder is the cause or the outcome itself.
    BadAdjustmentSet,
}

impl std::fmt::Display for EffectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EffectError::NoSamples => write!(f, "no samples"),
            EffectError::MissingValue(n) => write!(f, "a sample has no value for node {n}"),
            EffectError::NoOverlap => {
                write!(f, "a stratum lacks treated or control samples")
            }
            EffectError::BadAdjustmentSet => {
                write!(f, "a confounder is the cause or the outcome")
            }
        }
    }
}

impl std::error::Error for EffectError {}

/// Stratum size, then (sum, count) of the outcome for control and for treated.
type Stratum = (f64, [(f64, f64); 2]);

pub struct EffectEstimator {
    dag: CausalDAG,
}

impl EffectEstimator {
    pub fn new(dag: CausalDAG) -> Self {
        EffectEstimator { dag }
    }

    /// Effect in the DAG model (no samples). `None` if a node is unknown.
    pub fn ate(&self, cause_node: usize, outcome_node: usize) -> Option<EffectEstimate> {
        let under = |v| {
            Intervention::new(cause_node, v)
                .interventional_value(&self.dag, outcome_node)
                .map(|y| y.value() as f64)
        };
        let y_pos = under(Ternary::Pos)?;
        let y_neg = under(Ternary::Neg)?;
        Some(EffectEstimate {
            average_treatment_effect: y_pos - y_neg,
            effect_positive: y_pos,
            effect_negative: y_neg,
            effect_neutral: under(Ternary::Zero)?,
        })
    }

    /// Backdoor adjustment by stratification:
    /// `sum over z of P(z) * (E[y | +1, z] - E[y | -1, z])`.
    /// `P(z)` counts all samples, including those with cause `Zero`. The result
    /// is causal only if `confounders` really is a valid adjustment set; this
    /// function does not check that against a graph.
    pub fn ate_backdoor(
        &self,
        samples: &[Sample],
        cause_node: usize,
        outcome_node: usize,
        confounders: &[usize],
    ) -> Result<f64, EffectError> {
        if confounders
            .iter()
            .any(|&c| c == cause_node || c == outcome_node)
        {
            return Err(EffectError::BadAdjustmentSet);
        }
        if samples.is_empty() {
            return Err(EffectError::NoSamples);
        }
        let get = |s: &Sample, node: usize| {
            s.get(&node)
                .map(|v| v.value())
                .ok_or(EffectError::MissingValue(node))
        };
        let mut strata: BTreeMap<Vec<i8>, Stratum> = BTreeMap::new();
        for s in samples {
            let z = confounders
                .iter()
                .map(|&c| get(s, c))
                .collect::<Result<Vec<_>, _>>()?;
            let cause = get(s, cause_node)?;
            let outcome = get(s, outcome_node)? as f64;
            let stratum = strata.entry(z).or_default();
            stratum.0 += 1.0;
            if cause != 0 {
                let arm = &mut stratum.1[usize::from(cause > 0)];
                arm.0 += outcome;
                arm.1 += 1.0;
            }
        }
        let mut total = 0.0;
        for (size, [control, treated]) in strata.values() {
            if control.1 == 0.0 || treated.1 == 0.0 {
                return Err(EffectError::NoOverlap);
            }
            total += size * (treated.0 / treated.1 - control.0 / control.1);
        }
        Ok(total / samples.len() as f64)
    }

    /// Unadjusted difference of means among samples that have
    /// `condition_node == condition_value`.
    pub fn cate(
        &self,
        samples: &[Sample],
        cause_node: usize,
        outcome_node: usize,
        condition_node: usize,
        condition_value: Ternary,
    ) -> Result<f64, EffectError> {
        if samples.iter().any(|s| !s.contains_key(&condition_node)) {
            return Err(EffectError::MissingValue(condition_node));
        }
        let filtered: Vec<Sample> = samples
            .iter()
            .filter(|s| s.get(&condition_node) == Some(&condition_value))
            .cloned()
            .collect();
        self.ate_backdoor(&filtered, cause_node, outcome_node, &[])
    }

    /// Share of treated (+1) samples among those matching every `(node, value)`
    /// in `given`. `None` if none match, or a sample lacks a node asked about.
    pub fn propensity_score(
        samples: &[Sample],
        cause_node: usize,
        given: &[(usize, Ternary)],
    ) -> Option<f64> {
        let (mut matched, mut treated) = (0usize, 0usize);
        for s in samples {
            let mut matches = true;
            for &(node, value) in given {
                matches &= *s.get(&node)? == value;
            }
            let cause = *s.get(&cause_node)?;
            if matches {
                matched += 1;
                treated += usize::from(cause == Ternary::Pos);
            }
        }
        (matched > 0).then_some(treated as f64 / matched as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ternary_values() {
        assert_eq!(Ternary::Neg.value(), -1);
        assert_eq!(Ternary::Zero.value(), 0);
        assert_eq!(Ternary::Pos.value(), 1);
    }

    #[test]
    fn test_ternary_from_i8() {
        assert_eq!(Ternary::from_i8(-1), Some(Ternary::Neg));
        assert_eq!(Ternary::from_i8(0), Some(Ternary::Zero));
        assert_eq!(Ternary::from_i8(1), Some(Ternary::Pos));
        assert_eq!(Ternary::from_i8(5), None);
    }

    #[test]
    fn test_dag_add_nodes() {
        let mut dag = CausalDAG::new();
        let a = dag.add_node("A", Ternary::Pos);
        let b = dag.add_node("B", Ternary::Zero);
        let c = dag.add_node("C", Ternary::Neg);
        assert_eq!(dag.nodes().len(), 3);
        assert_eq!(a, 0);
        assert_eq!(b, 1);
        assert_eq!(c, 2);
    }

    #[test]
    fn test_dag_add_edge() {
        let mut dag = CausalDAG::new();
        let a = dag.add_node("A", Ternary::Pos);
        let b = dag.add_node("B", Ternary::Zero);
        assert!(dag.add_edge(a, b, 1.0));
        assert_eq!(dag.edges().len(), 1);
    }

    #[test]
    fn test_dag_prevents_cycle() {
        let mut dag = CausalDAG::new();
        let a = dag.add_node("A", Ternary::Pos);
        let b = dag.add_node("B", Ternary::Zero);
        let c = dag.add_node("C", Ternary::Neg);
        assert!(dag.add_edge(a, b, 1.0));
        assert!(dag.add_edge(b, c, 1.0));
        assert!(!dag.add_edge(c, a, 1.0)); // Would create cycle
    }

    #[test]
    fn test_dag_prevents_self_loop() {
        let mut dag = CausalDAG::new();
        let a = dag.add_node("A", Ternary::Pos);
        assert!(!dag.add_edge(a, a, 1.0));
    }

    #[test]
    fn test_topological_sort() {
        let mut dag = CausalDAG::new();
        let a = dag.add_node("A", Ternary::Pos);
        let b = dag.add_node("B", Ternary::Zero);
        let c = dag.add_node("C", Ternary::Neg);
        dag.add_edge(a, b, 1.0);
        dag.add_edge(b, c, 1.0);
        let order = dag.topological_sort();
        assert_eq!(order, vec![0, 1, 2]);
    }

    #[test]
    fn test_propagation() {
        let mut dag = CausalDAG::new();
        let a = dag.add_node("A", Ternary::Pos);
        let b = dag.add_node("B", Ternary::Pos);
        let c = dag.add_node("C", Ternary::Zero);
        dag.add_edge(a, c, 0.6);
        dag.add_edge(b, c, 0.6);
        dag.propagate();
        assert_eq!(dag.get_node_value(c), Some(Ternary::Pos)); // 0.6 + 0.6 = 1.2 > 0.5
    }

    #[test]
    fn test_intervention() {
        let mut dag = CausalDAG::new();
        let a = dag.add_node("A", Ternary::Pos);
        let b = dag.add_node("B", Ternary::Zero);
        dag.add_edge(a, b, 1.0);
        let intervention = Intervention::new(a, Ternary::Neg);
        let result = intervention.interventional_value(&dag, b);
        assert_eq!(result, Some(Ternary::Neg));
    }

    #[test]
    fn test_intervention_cuts_edges() {
        let mut dag = CausalDAG::new();
        let a = dag.add_node("A", Ternary::Pos);
        let b = dag.add_node("B", Ternary::Pos);
        dag.add_edge(a, b, 1.0);
        let mut int_dag = dag.clone();
        let intervention = Intervention::new(b, Ternary::Neg);
        intervention.apply(&mut int_dag);
        // After intervention, B's value should be what we set
        assert_eq!(int_dag.get_node_value(b), Some(Ternary::Neg));
        // Edge from A to B should be cut
        assert!(int_dag.edges().is_empty());
    }

    #[test]
    fn test_counterfactual() {
        let mut dag = CausalDAG::new();
        let a = dag.add_node("A", Ternary::Pos);
        let b = dag.add_node("B", Ternary::Zero);
        dag.add_edge(a, b, 1.0);
        let engine = CounterfactualEngine::new(dag);
        let result =
            engine.counterfactual(&[(a, Ternary::Pos), (b, Ternary::Pos)], a, Ternary::Neg, b);
        assert_eq!(result, Some(Ternary::Neg));
    }

    #[test]
    fn test_necessity() {
        let mut dag = CausalDAG::new();
        let a = dag.add_node("A", Ternary::Pos);
        let b = dag.add_node("B", Ternary::Zero);
        dag.add_edge(a, b, 1.0);
        let engine = CounterfactualEngine::new(dag);
        assert_eq!(
            engine.necessity(a, Ternary::Pos, b, Ternary::Pos),
            Some(true)
        );
    }

    #[test]
    fn test_sufficiency() {
        let mut dag = CausalDAG::new();
        let a = dag.add_node("A", Ternary::Pos);
        let b = dag.add_node("B", Ternary::Zero);
        dag.add_edge(a, b, 1.0);
        let engine = CounterfactualEngine::new(dag);
        assert_eq!(engine.sufficiency(a, Ternary::Pos, b), Some(true));
    }

    #[test]
    fn test_d_separation() {
        let mut dag = CausalDAG::new();
        let a = dag.add_node("A", Ternary::Pos);
        let b = dag.add_node("B", Ternary::Zero);
        let c = dag.add_node("C", Ternary::Neg);
        dag.add_edge(a, b, 1.0);
        dag.add_edge(b, c, 1.0);
        // A and C should not be d-separated given empty set (chain)
        assert_eq!(dag.d_separated(a, c, &HashSet::new()), Some(false));
        // A and C should be d-separated given {B}
        assert_eq!(dag.d_separated(a, c, &HashSet::from([b])), Some(true));
    }

    #[test]
    fn test_ancestors_descendants() {
        let mut dag = CausalDAG::new();
        let a = dag.add_node("A", Ternary::Pos);
        let b = dag.add_node("B", Ternary::Zero);
        let c = dag.add_node("C", Ternary::Neg);
        dag.add_edge(a, b, 1.0);
        dag.add_edge(b, c, 1.0);
        assert_eq!(dag.ancestors(c), HashSet::from([a, b]));
        assert_eq!(dag.descendants(a), HashSet::from([b, c]));
    }

    #[test]
    fn test_causal_discovery() {
        let discovery = CausalDiscovery::new(vec!["A", "B", "C"]);
        let mut samples = Vec::new();
        for i in 0..100 {
            let mut s = Sample::new();
            let a = if i % 3 == 0 {
                Ternary::Pos
            } else if i % 3 == 1 {
                Ternary::Neg
            } else {
                Ternary::Zero
            };
            s.insert(0, a);
            s.insert(1, a); // B correlates with A
            s.insert(2, Ternary::Zero); // C independent
            samples.push(s);
        }
        let found = discovery.discover(&samples, 0.3).unwrap();
        // Should find edge from A to B
        assert!(found.iter().any(|&(x, y, _)| (x, y) == (0, 1)));
    }

    #[test]
    fn test_correlation() {
        let mut samples = Vec::new();
        for i in 0..30 {
            let mut s = Sample::new();
            let v = if i < 10 {
                Ternary::Pos
            } else if i < 20 {
                Ternary::Neg
            } else {
                Ternary::Zero
            };
            s.insert(0, v);
            s.insert(1, v); // Perfect correlation
            samples.push(s);
        }
        let corr = CausalDiscovery::correlation(&samples, 0, 1).unwrap();
        assert!((corr - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_effect_estimator_ate() {
        let mut dag = CausalDAG::new();
        let a = dag.add_node("A", Ternary::Zero);
        let b = dag.add_node("B", Ternary::Zero);
        dag.add_edge(a, b, 1.0);
        let estimator = EffectEstimator::new(dag);
        let effect = estimator.ate(a, b).unwrap();
        // do(A=1) -> B=1, do(A=-1) -> B=-1, ATE = 1 - (-1) = 2
        assert!((effect.average_treatment_effect - 2.0).abs() < 0.01);
    }

    #[test]
    fn test_effect_estimator_backdoor() {
        let mut dag = CausalDAG::new();
        let a = dag.add_node("treatment", Ternary::Zero);
        let b = dag.add_node("outcome", Ternary::Zero);
        dag.add_edge(a, b, 1.0);

        let mut samples = Vec::new();
        for i in 0..60 {
            let mut s = Sample::new();
            let t = if i < 20 {
                Ternary::Pos
            } else if i < 40 {
                Ternary::Neg
            } else {
                Ternary::Zero
            };
            s.insert(0, t);
            s.insert(1, t); // Outcome matches treatment
            samples.push(s);
        }

        let estimator = EffectEstimator::new(dag);
        let ate = estimator.ate_backdoor(&samples, 0, 1, &[]).unwrap();
        assert!(ate > 0.0); // Positive treatment effect
    }

    #[test]
    fn test_propensity_score() {
        let mut samples = Vec::new();
        for i in 0..90 {
            let mut s = Sample::new();
            let t = if i < 30 {
                Ternary::Pos
            } else if i < 60 {
                Ternary::Neg
            } else {
                Ternary::Zero
            };
            s.insert(0, t);
            samples.push(s);
        }
        let ps = EffectEstimator::propensity_score(&samples, 0, &[]).unwrap();
        assert!((ps - (30.0 / 90.0)).abs() < 0.01);
    }

    use Ternary::{Neg, Pos, Zero};

    fn chain() -> CausalDAG {
        let mut d = CausalDAG::new();
        for n in ["a", "b", "c"] {
            d.add_node(n, Zero);
        }
        d.add_edge(0, 1, 1.0);
        d.add_edge(1, 2, 1.0);
        d
    }

    #[test]
    fn intervening_in_the_middle_of_a_chain_reaches_the_end() {
        let e = CounterfactualEngine::new(chain());
        assert_eq!(e.sufficiency(1, Pos, 2), Some(true));
        assert_eq!(e.necessity(1, Pos, 2, Pos), Some(true));
        assert_eq!(e.sufficiency(1, Pos, 9), None);
        assert_eq!(e.counterfactual(&[(0, Pos), (1, Neg)], 0, Neg, 2), None);
    }

    #[test]
    fn bad_edges_are_refused() {
        let mut d = chain();
        assert!(!d.add_edge(0, 1, 1.0));
        assert!(!d.add_edge(0, 2, f64::NAN));
        assert_eq!(d.d_separated(0, 7, &HashSet::new()), None);
    }

    #[test]
    fn confounding_is_adjusted_away() {
        let mut v = vec![];
        for (z, t, n) in [(Pos, Pos, 8), (Pos, Neg, 2), (Neg, Pos, 2), (Neg, Neg, 8)] {
            for _ in 0..n {
                v.push(Sample::from([(0, z), (1, t), (2, z)]));
            }
        }
        let e = EffectEstimator::new(CausalDAG::new());
        assert!(e.ate_backdoor(&v, 1, 2, &[0]).unwrap().abs() < 1e-12);
        assert!((e.ate_backdoor(&v, 1, 2, &[]).unwrap() - 1.2).abs() < 1e-12);
        let p = EffectEstimator::propensity_score(&v, 1, &[(0, Pos)]);
        assert_eq!(p, Some(0.8));
        assert_eq!(
            e.ate_backdoor(&v, 1, 2, &[9]),
            Err(EffectError::MissingValue(9))
        );
        assert_eq!(e.ate_backdoor(&[], 1, 2, &[]), Err(EffectError::NoSamples));
        assert_eq!(
            e.ate_backdoor(&v[..8], 1, 2, &[0]),
            Err(EffectError::NoOverlap)
        );
    }

    /// d-separation against listing every simple path (fixed seed).
    #[test]
    fn d_separation_matches_path_enumeration() {
        fn open_path(d: &CausalDAG, path: &mut Vec<usize>, y: usize, z: &HashSet<usize>) -> bool {
            let last = *path.last().unwrap();
            if last == y {
                return path.windows(3).all(|w| {
                    let collider =
                        d.parents_of(w[1]).contains(&w[0]) && d.parents_of(w[1]).contains(&w[2]);
                    if collider {
                        z.contains(&w[1]) || d.descendants(w[1]).iter().any(|v| z.contains(v))
                    } else {
                        !z.contains(&w[1])
                    }
                });
            }
            let mut next = d.parents_of(last);
            next.extend(d.children_of(last));
            next.into_iter().any(|v| {
                if path.contains(&v) {
                    return false;
                }
                path.push(v);
                let found = open_path(d, path, y, z);
                path.pop();
                found
            })
        }
        let mut seed = 7u64;
        let mut rnd = move |m: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) % m
        };
        for _ in 0..3000 {
            let n = 2 + rnd(5) as usize;
            let mut d = CausalDAG::new();
            for _ in 0..n {
                d.add_node("v", Zero);
            }
            for i in 0..n {
                for j in (i + 1)..n {
                    if rnd(5) < 2 {
                        d.add_edge(i, j, 1.0);
                    }
                }
            }
            let x = rnd(n as u64) as usize;
            let y = (x + 1 + rnd(n as u64 - 1) as usize) % n;
            let z: HashSet<usize> = (0..n)
                .filter(|&v| v != x && v != y && rnd(3) == 0)
                .collect();
            let expected = !open_path(&d, &mut vec![x], y, &z);
            assert_eq!(
                d.d_separated(x, y, &z),
                Some(expected),
                "{d:?} {x} {y} {z:?}"
            );
        }
    }
}
