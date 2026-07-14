# EO Solution-Path Discovery

Research implementation of **physics-guided discovery of solution paths for
equation-oriented chemical process models**.

The method represents a candidate path as

```text
P = (T, R, M, B)
```

where `T` contains tear variables, `R` contains closure equations, `M` is the
inner equation-variable assignment, and `B` is the induced block order. It
combines equation-variable structure and local numerical response to infer
functional roles, constructs candidate paths with mixed-integer selection, and
screens the candidates numerically before execution.

## Contents

- `src/core`: equation blocks and solution-path data structures.
- `src/graph`: incidence, matching, strongly connected components, and block analysis.
- `src/discovery`: role inference, candidate generation, scoring, and numerical screening.
- `src/solvers`: inner, outer, and direct EO solvers plus reference solvers used for evaluation.
- `src/models`: flash, staged-column, recycle, reaction, and heat-integration benchmark models.
- `src/adapters`: optional import support for Pyomo equation blocks.
- `experiments`: reproducible benchmark and execution entry points.
- `tests`: unit and integration tests for the public implementation.
- `configs`: example model and scoring configurations.

This public repository contains the method implementation and its executable
validation code. Manuscript sources, authoring assets, and unpublished working
documents are intentionally excluded.

## Installation

Python 3.11 or newer is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Tests

```bash
python -m pytest -q
```

## Minimal examples

Discover a phase-split path for a flash block and compare it with an independent
reference calculation:

```bash
python experiments/exp02_rr_equivalence.py --n_cases 1 --components 3 --seed 42
```

Discover a temperature-propagation path for a staged-column block:

```bash
python experiments/exp07_bp_equivalence.py \
  --n_cases 1 --stages 3 --components 2 --seed 42 --top_k 10
```

Inspect the functional roles inferred from structural and numerical evidence:

```bash
python experiments/exp31_functional_role_examples.py
```

Experiment outputs are written under `results/`, which is created locally and
excluded from version control.

## Optional IDAES/Pyomo experiments

The core dependencies are listed in `requirements.txt`. The flowsheet-derived
methanol experiments additionally require Pyomo, IDAES, the IDAES examples
package, and an available Ipopt executable. These optional dependencies are not
installed by the core requirements file.

## License

Released under the MIT License. See [LICENSE](LICENSE).

