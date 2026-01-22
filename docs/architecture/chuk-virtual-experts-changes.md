# Changes Required in chuk-virtual-experts for Rogue-1

> **Status:** Draft
> **Author:** Chris Hay
> **Relates to:** chain-of-thought.md (Rogue-1 Spec v1.1)

---

## 1. Problem Statement

The current `VirtualExpert` interface is **single-shot**:

```python
# Current: one operation, one result
expert.execute_operation("evaluate", {"expression": "127 * 89"})
→ {"result": 11303}
```

Rogue-1 needs **multi-step trace execution**:

```yaml
expert: entity_track
trace:
  - {init: eggs, value: 16}
  - {consume: {entity: eggs, amount: 3}}
  - {compute: {op: mul, args: [eggs, 2], var: revenue}}
  - {query: revenue}
```

The model outputs YAML traces. Something must execute them and return verified results. That something lives in `chuk-virtual-experts`.

---

## 2. Design Principle

**No breaking changes.** The existing `VirtualExpert` interface, `MathExpert`, `TimeExpert`, dispatch, and Lazarus integration all continue to work unchanged.

We **extend** the system with:
1. A new base class `TraceSolverExpert` that handles trace execution
2. New expert packages for each Rogue-1 expert type
3. New models for trace data structures
4. A `TraceVerifier` that executes traces and computes rewards

**Important:** The `TraceVerifier` is NOT a router. The hidden activation layer (in Lazarus) is the router. The verifier is:
- **Training time:** Computes graduated rewards (parse → execute → check answer)
- **Inference time:** Executor that the router calls *after* it has already decided to route to virtual

---

## 3. Architecture

### 3.1 Routing vs Execution (Separation of Concerns)

```
┌─────────────────────────────────────────────────────────────────────┐
│  LAZARUS (chuk-mlx)                                                  │
│                                                                      │
│  Hidden Activation Layer = THE ROUTER                                │
│                                                                      │
│  Learned directions per expert:                                      │
│    scores = {name: hidden @ direction for name, dir in dirs.items()} │
│    expert_name = argmax(scores)                                      │
│    if max(scores) > threshold → route to virtual                     │
│                                                                      │
│  The router decides WHO. Virtual experts provide calibration data    │
│  that trains the directions. But routing happens HERE, not in        │
│  chuk-virtual-experts.                                               │
└───────────────────────────────────┬─────────────────────────────────┘
                                    │ calls execute_operation(
                                    │   "execute_trace", {"trace": [...]}
                                    │ )
                                    ▼
┌─────────────────────────────────────────────────────────────────────┐
│  CHUK-VIRTUAL-EXPERTS                                                │
│                                                                      │
│  TraceSolverExpert.execute_trace(steps) → TraceResult                │
│  TraceVerifier.verify(yaml, expected) → VerificationResult + reward  │
│                                                                      │
│  Provides: execution + verification + calibration data               │
│  Does NOT provide: routing decisions                                 │
└─────────────────────────────────────────────────────────────────────┘
```

### 3.2 The `expert:` Field in YAML (Why Both Router + Field)

| Layer | Signal | Purpose |
|-------|--------|---------|
| `expert:` in YAML | Training target | Shapes hidden geometry during SFT/RL |
| Hidden state geometry | Runtime signal | Router reads this (fast, no parsing) |
| `expert:` in verification | Check | Verifier confirms correct classification → reward 0.3 vs 0.5 |

Both are needed. The YAML field is what the model learns to emit. The hidden geometry is what the router learns to read. They agree because CoT training creates the link.

### 3.3 Package Structure

```
chuk-virtual-experts/
├── packages/
│   ├── chuk-virtual-expert/              # Base framework (EXTENDED)
│   │   └── src/chuk_virtual_expert/
│   │       ├── models.py                 # + Trace, TraceStep, TraceResult, VerificationResult
│   │       ├── expert.py                 # Unchanged
│   │       ├── trace_solver.py           # NEW: TraceSolverExpert base class
│   │       ├── trace_verifier.py         # NEW: Execute traces, compute rewards
│   │       └── ...                       # Existing files unchanged
│   │
│   ├── chuk-virtual-expert-time/         # Existing (unchanged)
│   │
│   ├── chuk-virtual-expert-arithmetic/   # NEW: arithmetic, entity_track, percentage, rate, comparison
│   │
│   ├── chuk-virtual-expert-csp/          # NEW: csp, sat, smt
│   │
│   ├── chuk-virtual-expert-graph/        # NEW: graph, astar
│   │
│   ├── chuk-virtual-expert-search/       # NEW: mcts, minimax
│   │
│   ├── chuk-virtual-expert-logic/        # NEW: prolog, theorem
│   │
│   ├── chuk-virtual-expert-code/         # NEW: code execution
│   │
│   └── chuk-virtual-expert-physics/      # NEW: physics, units, bayesian
```

### 3.4 Why Separate Classes, One Package (Math Experts)

`arithmetic`, `entity_track`, `percentage`, `rate_equation`, `comparison` share:
- Same base solver (state dict + compute ops)
- Same `_execute_common()` handling

They differ in:
- Domain-specific operations (`transfer`/`consume` vs `percent_off` vs `formula`)
- Calibration data (what queries map to each expert)
- The `expert:` name the model learns to emit

**Separate classes** because each registers with a unique name, has its own `execute_step()`, and provides its own calibration data. **One package** because they share no external dependencies and are logically cohesive.

An alternative: one `MathSolverExpert` class that handles ALL five types, dispatching on the `expert:` field from the trace. The `expert:` field is then purely metadata for training/verification. This reduces class count but couples all math logic into one class. We go with separate classes for now—cleaner calibration, clearer separation, easier to test. Can merge later if sprawl becomes a problem.

---

## 4. Base Framework Changes (chuk-virtual-expert)

### 4.1 New Models (models.py additions)

```python
class TraceStep(BaseModel):
    """A single step in a trace. Exactly one key defines the operation."""
    raw: dict[str, Any] = Field(description="Raw step dict from YAML")

    @property
    def operation(self) -> str:
        """The operation type (first key)."""
        return next(iter(self.raw))

    @property
    def payload(self) -> Any:
        """The operation payload (value of first key)."""
        return self.raw[self.operation]


class Trace(BaseModel):
    """A complete trace from model output."""
    expert: str = Field(description="Expert type that should handle this trace")
    steps: list[TraceStep] = Field(description="Ordered trace operations")

    @classmethod
    def from_yaml(cls, yaml_str: str) -> "Trace":
        """Parse a YAML trace string."""
        import yaml
        data = yaml.safe_load(yaml_str)
        steps = [TraceStep(raw=step) for step in data.get("trace", [])]
        return cls(expert=data["expert"], steps=steps)

    @property
    def query_var(self) -> str | None:
        """Extract the query target variable."""
        for step in reversed(self.steps):
            if step.operation == "query":
                return step.payload if isinstance(step.payload, str) else None
        return None


class TraceResult(BaseModel):
    """Result from executing a trace."""
    success: bool = Field(description="Whether trace executed without errors")
    answer: Any = Field(default=None, description="Computed answer from query")
    state: dict[str, Any] = Field(default_factory=dict, description="Final state after execution")
    error: str | None = Field(default=None, description="Error message if failed")
    expert: str = Field(default="", description="Expert that processed this")
    steps_executed: int = Field(default=0, description="Number of steps successfully executed")


class VerificationResult(BaseModel):
    """Full verification of a trace against expected answer."""
    parsed: bool = Field(description="YAML parsed successfully")
    expert: str | None = Field(default=None, description="Detected expert type")
    trace_valid: bool = Field(default=False, description="Trace executes without errors")
    trace_error: str | None = Field(default=None, description="Error if trace invalid")
    computed_answer: Any = Field(default=None, description="Result from executing trace")
    expected_answer: Any = Field(default=None, description="Ground truth")
    answer_correct: bool = Field(default=False, description="computed == expected")
    final_state: dict[str, Any] = Field(default_factory=dict, description="State after execution")
    reward: float = Field(default=0.0, description="Graduated reward score 0.0-1.0")
```

### 4.2 New Base Class: TraceSolverExpert (trace_solver.py)

```python
"""
Base class for trace-executing virtual experts.

TraceSolverExpert handles the common trace operations (init, given, compute, query)
and lets subclasses add domain-specific operations.
"""

from __future__ import annotations
from abc import abstractmethod
from typing import Any, ClassVar
from chuk_virtual_expert.expert import VirtualExpert
from chuk_virtual_expert.models import TraceResult, TraceStep


class TraceSolverExpert(VirtualExpert):
    """
    Base class for experts that execute multi-step traces.

    Handles common operations:
      - init: Initialize a variable
      - given: Bulk initialization
      - compute: Arithmetic on variables
      - query: Specify return value

    Subclasses implement domain-specific operations by overriding
    execute_step() for their custom operations.

    Example:
        class EntityTrackExpert(TraceSolverExpert):
            name = "entity_track"

            def execute_step(self, step, state):
                if step.operation == "transfer":
                    ...
                elif step.operation == "consume":
                    ...
                else:
                    return super().execute_step(step, state)
                return state
    """

    # Subclasses list their supported trace operations
    trace_operations: ClassVar[list[str]] = []

    def get_operations(self) -> list[str]:
        """Available operations include execute_trace."""
        return ["execute_trace"] + self.trace_operations

    def execute_operation(self, operation: str, parameters: dict[str, Any]) -> dict[str, Any]:
        """Execute an operation - dispatch trace execution or single ops."""
        if operation == "execute_trace":
            trace_steps = parameters.get("trace", [])
            steps = [
                TraceStep(raw=s) if isinstance(s, dict) else s
                for s in trace_steps
            ]
            result = self.execute_trace(steps)
            return {
                "answer": result.answer,
                "state": result.state,
                "success": result.success,
                "error": result.error,
                "steps_executed": result.steps_executed,
            }
        else:
            # Allow subclasses to handle individual operations too
            return self.execute_single(operation, parameters)

    def execute_single(self, operation: str, parameters: dict[str, Any]) -> dict[str, Any]:
        """Handle single-shot operations. Override in subclasses if needed."""
        raise ValueError(f"Unknown operation: {operation}")

    def execute_trace(self, steps: list[TraceStep]) -> TraceResult:
        """
        Execute a trace and return the result.

        Processes steps sequentially, maintaining state dict.
        Common operations are handled here; domain-specific ones
        dispatch to execute_step().
        """
        state: dict[str, Any] = {}
        query_var: str | None = None
        steps_executed = 0

        try:
            for step in steps:
                op = step.operation

                if op == "query":
                    query_var = step.payload if isinstance(step.payload, str) else step.payload
                    steps_executed += 1
                    continue

                state = self._execute_common(step, state)
                if state is None:
                    # Common handler didn't handle it - delegate to subclass
                    state = self._last_state
                    state = self.execute_step(step, state)

                steps_executed += 1

            # Resolve query
            answer = self._resolve_query(query_var, state)

            return TraceResult(
                success=True,
                answer=answer,
                state=state,
                expert=self.name,
                steps_executed=steps_executed,
            )

        except Exception as e:
            return TraceResult(
                success=False,
                answer=None,
                state=state,
                error=str(e),
                expert=self.name,
                steps_executed=steps_executed,
            )

    def _execute_common(self, step: TraceStep, state: dict[str, Any]) -> dict[str, Any] | None:
        """
        Handle common operations shared by all experts.

        Returns updated state, or None if this step is not a common operation.
        """
        self._last_state = state.copy()
        op = step.operation
        payload = step.payload

        if op == "init":
            # {init: var_name, value: n} OR step.raw has both keys
            var_name = payload
            value = step.raw.get("value")
            if value is None and isinstance(payload, dict):
                # Alternative: {init: {name: var, value: n}}
                var_name = payload.get("name", payload.get("var"))
                value = payload.get("value")
            state[var_name] = value
            return state

        elif op == "given":
            # {given: {var1: v1, var2: v2, ...}}
            if isinstance(payload, dict):
                for k, v in payload.items():
                    state[k] = v
            return state

        elif op == "compute":
            # {compute: {op: add, args: [a, b], var: result}}
            compute_op = payload["op"]
            args = [self.resolve(a, state) for a in payload["args"]]
            result = self._compute(compute_op, args)
            state[payload["var"]] = result
            return state

        elif op == "formula":
            # {formula: "distance = rate × time"} - annotation only, no-op
            return state

        return None  # Not a common operation

    @abstractmethod
    def execute_step(self, step: TraceStep, state: dict[str, Any]) -> dict[str, Any]:
        """
        Execute a domain-specific trace step.

        Subclasses implement their custom operations here.
        Must return the updated state dict.

        Args:
            step: The trace step to execute
            state: Current variable state

        Returns:
            Updated state dict

        Raises:
            ValueError: If operation is unknown
        """
        ...

    def can_handle(self, prompt: str) -> bool:
        """Default can_handle - subclasses should override."""
        return False

    def resolve(self, arg: Any, state: dict[str, Any]) -> Any:
        """Resolve an argument - either a literal value or a variable reference."""
        if isinstance(arg, (int, float)):
            return arg
        if isinstance(arg, str):
            if arg in state:
                return state[arg]
            # Try dotted notation (entity.attr)
            parts = arg.split(".")
            if len(parts) == 2 and f"{parts[0]}.{parts[1]}" in state:
                return state[arg]
            # Maybe it's a string literal
            return arg
        return arg

    def _resolve_query(self, query_var: Any, state: dict[str, Any]) -> Any:
        """Resolve the query target."""
        if query_var is None:
            return None
        if isinstance(query_var, str):
            return state.get(query_var)
        if isinstance(query_var, dict):
            # Complex queries like {shortest_path: {from: A, to: D}}
            return self._resolve_complex_query(query_var, state)
        return None

    def _resolve_complex_query(self, query: dict, state: dict[str, Any]) -> Any:
        """Resolve complex query types. Override in subclasses."""
        return state

    @staticmethod
    def _compute(op: str, args: list[Any]) -> Any:
        """Execute a compute operation."""
        import math as _math
        from functools import reduce

        ops = {
            "add": lambda a: sum(a),
            "sub": lambda a: a[0] - a[1],
            "mul": lambda a: reduce(lambda x, y: x * y, a),
            "div": lambda a: a[0] / a[1],
            "mod": lambda a: a[0] % a[1],
            "pow": lambda a: a[0] ** a[1],
            "sqrt": lambda a: _math.sqrt(a[0]),
            "abs": lambda a: abs(a[0]),
            "min": lambda a: min(a),
            "max": lambda a: max(a),
        }

        if op not in ops:
            raise ValueError(f"Unknown compute op: {op}")

        return ops[op](args)
```

### 4.3 TraceVerifier (trace_verifier.py)

```python
"""
Trace executor and verification engine.

NOT a router. The hidden activation layer (Lazarus) routes.
This class:
  - Training time: Parses model YAML output, executes, checks answer, returns reward
  - Inference time: Called by the router after routing decision is made

This is the entry point rogue-one calls for training rewards.
Lazarus calls execute_trace() directly on the expert after routing.
"""

from __future__ import annotations
from typing import Any

from chuk_virtual_expert.models import Trace, TraceResult, VerificationResult
from chuk_virtual_expert.registry_v2 import ExpertRegistry
from chuk_virtual_expert.trace_solver import TraceSolverExpert


class TraceVerifier:
    """
    Executes YAML traces and computes verification rewards.

    Two modes:
      1. execute_yaml() - Parse and execute (inference, after router decided)
      2. verify() - Parse, execute, check answer, return graduated reward (training)

    Example:
        registry = ExpertRegistry()
        registry.register(EntityTrackExpert())
        registry.register(ArithmeticExpert())

        verifier = TraceVerifier(registry)

        # Training: compute reward
        verification = verifier.verify(model_output_yaml, expected_answer=18)
        reward = verification.reward  # 0.0, 0.3, 0.5, 0.7, or 1.0

        # Inference: just execute
        result = verifier.execute_yaml(model_output_yaml)
    """

    def __init__(self, registry: ExpertRegistry):
        self.registry = registry

    def execute_yaml(self, yaml_str: str) -> TraceResult:
        """Parse YAML and execute via appropriate expert."""
        try:
            trace = Trace.from_yaml(yaml_str)
        except Exception as e:
            return TraceResult(success=False, error=f"YAML parse error: {e}")

        return self.execute_trace(trace)

    def execute_trace(self, trace: Trace) -> TraceResult:
        """Execute a parsed Trace object."""
        expert = self.registry.get(trace.expert)
        if expert is None:
            return TraceResult(
                success=False,
                error=f"Unknown expert: {trace.expert}",
                expert=trace.expert,
            )

        if not isinstance(expert, TraceSolverExpert):
            return TraceResult(
                success=False,
                error=f"Expert '{trace.expert}' does not support trace execution",
                expert=trace.expert,
            )

        return expert.execute_trace(trace.steps)

    def verify(
        self,
        yaml_str: str,
        expected_answer: Any,
        expected_expert: str | None = None,
    ) -> VerificationResult:
        """
        Verify a YAML trace against expected answer.

        Returns VerificationResult with graduated reward:
          0.0 - Parse failure
          0.3 - Wrong expert
          0.5 - Invalid trace (execution error)
          0.7 - Wrong answer
          1.0 - Correct
        """
        # 1. Parse
        try:
            trace = Trace.from_yaml(yaml_str)
        except Exception as e:
            return VerificationResult(
                parsed=False,
                trace_error=str(e),
                expected_answer=expected_answer,
                reward=0.0,
            )

        # 2. Check expert
        if expected_expert and trace.expert != expected_expert:
            return VerificationResult(
                parsed=True,
                expert=trace.expert,
                expected_answer=expected_answer,
                reward=0.3,
            )

        # 3. Execute
        result = self.execute_trace(trace)
        if not result.success:
            return VerificationResult(
                parsed=True,
                expert=trace.expert,
                trace_valid=False,
                trace_error=result.error,
                expected_answer=expected_answer,
                final_state=result.state,
                reward=0.5,
            )

        # 4. Check answer
        correct = self._check_answer(result.answer, expected_answer)
        return VerificationResult(
            parsed=True,
            expert=trace.expert,
            trace_valid=True,
            computed_answer=result.answer,
            expected_answer=expected_answer,
            answer_correct=correct,
            final_state=result.state,
            reward=1.0 if correct else 0.7,
        )

    @staticmethod
    def _check_answer(computed: Any, expected: Any) -> bool:
        """Check if computed answer matches expected."""
        if computed is None or expected is None:
            return computed == expected

        # Numeric comparison with tolerance
        try:
            c = float(computed)
            e = float(expected)
            return abs(c - e) < 1e-6
        except (TypeError, ValueError):
            pass

        # String comparison
        return str(computed).strip() == str(expected).strip()
```

### 4.4 Updated __init__.py Exports

Add to `chuk_virtual_expert/__init__.py`:

```python
# Trace execution
from chuk_virtual_expert.trace_solver import TraceSolverExpert
from chuk_virtual_expert.trace_verifier import TraceVerifier
from chuk_virtual_expert.models import (
    Trace,
    TraceStep,
    TraceResult,
    VerificationResult,
)
```

---

## 5. New Expert Packages

### 5.1 chuk-virtual-expert-arithmetic

Handles: `arithmetic`, `entity_track`, `percentage`, `rate_equation`, `comparison`

These share the same solver pattern (state dict + compute ops) with small variations.

```
packages/chuk-virtual-expert-arithmetic/
├── pyproject.toml
├── src/chuk_virtual_expert_arithmetic/
│   ├── __init__.py
│   ├── arithmetic.py        # ArithmeticExpert
│   ├── entity_track.py      # EntityTrackExpert
│   ├── percentage.py        # PercentageExpert
│   ├── rate_equation.py     # RateEquationExpert
│   ├── comparison.py        # ComparisonExpert
│   ├── calibration/         # Per-expert calibration data
│   │   ├── arithmetic_calibration.json
│   │   ├── entity_track_calibration.json
│   │   └── ...
│   └── cot_examples/        # Per-expert CoT examples
│       ├── arithmetic_cot_examples.json
│       ├── entity_track_cot_examples.json
│       └── ...
└── tests/
```

**EntityTrackExpert implementation:**

```python
class EntityTrackExpert(TraceSolverExpert):
    name: ClassVar[str] = "entity_track"
    description: ClassVar[str] = "Track quantities moving between entities"
    version: ClassVar[str] = "1.0.0"
    priority: ClassVar[int] = 10

    def execute_step(self, step: TraceStep, state: dict[str, Any]) -> dict[str, Any]:
        op = step.operation
        payload = step.payload

        if op == "transfer":
            amount = self.resolve(payload["amount"], state)
            state[payload["from"]] -= amount
            state[payload["to"]] = state.get(payload["to"], 0) + amount

        elif op == "consume":
            amount = self.resolve(payload["amount"], state)
            state[payload["entity"]] -= amount

        elif op == "add":
            amount = self.resolve(payload["amount"], state)
            state[payload["entity"]] = state.get(payload["entity"], 0) + amount

        else:
            raise ValueError(f"Unknown entity_track operation: {op}")

        return state
```

**PercentageExpert implementation:**

```python
class PercentageExpert(TraceSolverExpert):
    name: ClassVar[str] = "percentage"
    description: ClassVar[str] = "Percentage calculations"
    version: ClassVar[str] = "1.0.0"
    priority: ClassVar[int] = 8

    def execute_step(self, step: TraceStep, state: dict[str, Any]) -> dict[str, Any]:
        op = step.operation
        payload = step.payload

        if op == "percent_off":
            base = self.resolve(payload["base"], state)
            rate = self.resolve(payload["rate"], state)
            state[payload["var"]] = base * (1 - rate / 100)

        elif op == "percent_increase":
            base = self.resolve(payload["base"], state)
            rate = self.resolve(payload["rate"], state)
            state[payload["var"]] = base * (1 + rate / 100)

        elif op == "percent_of":
            base = self.resolve(payload["base"], state)
            rate = self.resolve(payload["rate"], state)
            state[payload["var"]] = base * rate / 100

        else:
            raise ValueError(f"Unknown percentage operation: {op}")

        return state
```

**ArithmeticExpert** - only uses `init` + `compute` + `query` (all common ops), so:

```python
class ArithmeticExpert(TraceSolverExpert):
    name: ClassVar[str] = "arithmetic"
    description: ClassVar[str] = "Chain arithmetic operations on named variables"
    version: ClassVar[str] = "1.0.0"
    priority: ClassVar[int] = 9

    def execute_step(self, step: TraceStep, state: dict[str, Any]) -> dict[str, Any]:
        # Arithmetic only uses common operations (init, compute, query)
        # Any step reaching here is unexpected
        raise ValueError(f"Unexpected arithmetic operation: {step.operation}")
```

### 5.2 chuk-virtual-expert-csp

Handles: `csp`, `sat`, `smt`

```
packages/chuk-virtual-expert-csp/
├── pyproject.toml                  # depends on ortools, pysat, z3-solver
├── src/chuk_virtual_expert_csp/
│   ├── __init__.py
│   ├── csp.py                     # CSPExpert (OR-Tools)
│   ├── sat.py                     # SATExpert (PySAT)
│   ├── smt.py                     # SMTExpert (Z3)
│   └── ...
└── tests/
```

**CSPExpert sketch:**

```python
class CSPExpert(TraceSolverExpert):
    name: ClassVar[str] = "csp"
    description: ClassVar[str] = "Constraint satisfaction problems"
    priority: ClassVar[int] = 7

    def execute_step(self, step: TraceStep, state: dict[str, Any]) -> dict[str, Any]:
        op = step.operation
        payload = step.payload

        if op == "task":
            state.setdefault("_tasks", {})[payload["id"]] = payload

        elif op == "variable":
            state.setdefault("_variables", {})[payload["name"]] = payload

        elif op == "constraint":
            state.setdefault("_constraints", []).append(payload)

        elif op == "objective":
            state["_objective"] = payload

        else:
            raise ValueError(f"Unknown CSP operation: {op}")

        return state

    def _resolve_query(self, query_var: Any, state: dict[str, Any]) -> Any:
        """Solve the CSP and return the solution."""
        # Build and solve the model using OR-Tools
        return self._solve_csp(state)

    def _solve_csp(self, state: dict[str, Any]) -> dict[str, Any]:
        from ortools.sat.python import cp_model
        # ... build model from state["_tasks"], state["_constraints"], etc.
        ...
```

### 5.3 chuk-virtual-expert-graph

Handles: `graph`, `astar`

```
packages/chuk-virtual-expert-graph/
├── pyproject.toml                  # depends on networkx
├── src/chuk_virtual_expert_graph/
│   ├── __init__.py
│   ├── graph.py                   # GraphExpert
│   ├── astar.py                   # AStarExpert
│   └── ...
└── tests/
```

### 5.4 chuk-virtual-expert-search

Handles: `mcts`, `minimax`

### 5.5 chuk-virtual-expert-logic

Handles: `prolog`, `theorem`

### 5.6 chuk-virtual-expert-code

Handles: `code` (sandboxed execution)

### 5.7 chuk-virtual-expert-physics

Handles: `physics`, `units`, `bayesian`

---

## 6. Integration with Existing System

### 6.1 Backwards Compatibility

| Component | Status |
|-----------|--------|
| `VirtualExpert` base class | Unchanged |
| `MathExpert` (in Lazarus) | Unchanged - continues working for single expressions |
| `TimeExpert` | Unchanged |
| `Dispatcher` | Unchanged - still works for JSON actions |
| `LazarusAdapter` | Unchanged |
| `ExpertRegistry` | Unchanged - TraceSolverExperts register like any VirtualExpert |
| `CalibrationData` | Unchanged |

### 6.2 How Lazarus Uses Trace Experts

The hidden activation layer IS the router. The flow:

```
1. Model processes query
2. Hidden state at target layer activates
3. Router computes: score = hidden @ entity_track_direction
4. score > threshold → route to virtual expert "entity_track"
5. Model generates YAML trace output (it was trained to do this)
6. Lazarus parses trace, calls expert.execute_operation()
```

```python
# Step 4-6 in code:
# Router already decided → "entity_track" at score 0.87
# Model generated the YAML trace as its output
# Lazarus extracts trace from output and calls expert:

action = VirtualExpertAction(
    expert="entity_track",
    operation="execute_trace",
    parameters={"trace": parsed_trace_steps}
)
result = expert.execute(action)
# result.data = {"answer": 18, "state": {...}, "success": True}
```

For a CoT-trained model, the model's output IS the trace. The router intercepts before the model would normally emit token-by-token. Instead of generating "The answer is 18", the model generates the YAML trace, which Lazarus intercepts and executes via the virtual expert.

### 6.3 Routing Calibration Data Flow

Virtual experts provide calibration data. Lazarus learns routing directions from it:

```python
# In chuk-virtual-experts: expert provides prompts
pos_prompts, neg_prompts = entity_track_expert.get_calibration_prompts()

# In Lazarus: wrapper learns direction from hidden states
pos_activations = [get_hidden_state(p) for p in pos_prompts]
neg_activations = [get_hidden_state(p) for p in neg_prompts]

direction = normalize(mean(pos_activations) - mean(neg_activations))
threshold = (mean(pos_projections) + mean(neg_projections)) / 2

# At inference: router checks direction
score = hidden_state @ direction
if score > threshold:
    route_to_virtual("entity_track")
```

Virtual experts own the WHAT (calibration data). Lazarus owns the HOW (learning directions).

### 6.4 How Rogue-One Uses Trace Experts

```python
from chuk_virtual_expert import ExpertRegistry, TraceVerifier
from chuk_virtual_expert_arithmetic import EntityTrackExpert, ArithmeticExpert, PercentageExpert

# Build registry
registry = ExpertRegistry()
registry.register(EntityTrackExpert())
registry.register(ArithmeticExpert())
registry.register(PercentageExpert())

# Create verifier
verifier = TraceVerifier(registry)

# Training: compute reward for model output
verification = verifier.verify(
    yaml_str=model_output,
    expected_answer=18,
    expected_expert="entity_track",
)
reward = verification.reward  # 0.0, 0.3, 0.5, 0.7, or 1.0

# Inference: execute trace (after router decided to route here)
result = verifier.execute_yaml(model_output)
print(result.answer)  # 18
```

### 6.5 Dual-Mode Experts

Some experts support both single-shot AND trace execution. The existing `MathExpert` in Lazarus handles `evaluate` (single expression). A new `ArithmeticExpert` handles multi-step traces. They can coexist:

| Expert | Operation | Use Case |
|--------|-----------|----------|
| `MathExpert` | `evaluate` | Runtime: "127 * 89 = " |
| `ArithmeticExpert` | `execute_trace` | Training: multi-step arithmetic traces |
| `EntityTrackExpert` | `execute_trace` | Training: GSM-8K entity tracking |

### 6.6 Calibration for Trace Experts

Each trace expert provides calibration data in the same format as existing experts:

```json
// entity_track_calibration.json
{
  "positive": [
    "Alice has 20 marbles. She gives 8 to Bob. How many does Alice have?",
    "A store has 50 shirts. They sell 12 in the morning and 8 in the afternoon.",
    "Tom had 30 cookies. He ate 5 and gave 10 to friends."
  ],
  "negative": [
    "What is 25% of 80?",
    "A car travels 60 km/h for 2 hours.",
    "Tell me a joke about cats."
  ]
}
```

And CoT examples map queries to trace outputs:

```json
// entity_track_cot_examples.json
{
  "examples": [
    {
      "query": "Alice has 20 marbles. She gives 8 to Bob, then loses 3. How many does Alice have?",
      "action": {
        "expert": "entity_track",
        "operation": "execute_trace",
        "parameters": {
          "trace": [
            {"init": "alice.marbles", "value": 20},
            {"init": "bob.marbles", "value": 0},
            {"transfer": {"from": "alice.marbles", "to": "bob.marbles", "amount": 8}},
            {"consume": {"entity": "alice.marbles", "amount": 3}},
            {"query": "alice.marbles"}
          ]
        },
        "confidence": 1.0,
        "reasoning": "Entity tracking with transfer and consume"
      }
    }
  ]
}
```

---

## 7. The `init` Step Parsing

The YAML format uses a compact syntax that needs careful parsing:

```yaml
- {init: eggs, value: 16}
```

This parses to `{"init": "eggs", "value": 16}` - a dict with TWO keys. The `TraceStep` identifies `init` as the operation (first key) and the remaining keys are the step's data. The `TraceSolverExpert._execute_common()` handles this by reading `step.raw.get("value")` directly.

---

## 8. Implementation Priority

### Phase 1: Foundation
1. Add `TraceStep`, `Trace`, `TraceResult`, `VerificationResult` to `models.py`
2. Implement `TraceSolverExpert` in `trace_solver.py`
3. Implement `TraceVerifier` in `trace_verifier.py`
4. Update `__init__.py` exports
5. Tests for base framework

### Phase 2: Core Math Experts (GSM-8K)
1. `chuk-virtual-expert-arithmetic` package
   - `ArithmeticExpert`
   - `EntityTrackExpert`
   - `PercentageExpert`
   - `RateEquationExpert`
   - `ComparisonExpert`
2. Calibration data and CoT examples per expert
3. Tests with GSM-8K examples

### Phase 3: Constraint & Graph
1. `chuk-virtual-expert-csp` (CSP, SAT, SMT)
2. `chuk-virtual-expert-graph` (Graph, A*)
3. Tests

### Phase 4: Remaining Experts
1. `chuk-virtual-expert-search` (MCTS, Minimax)
2. `chuk-virtual-expert-logic` (Prolog, Theorem)
3. `chuk-virtual-expert-code` (Sandboxed execution)
4. `chuk-virtual-expert-physics` (Physics, Units, Bayesian)

---

## 9. Dependencies

| Package | New Dependencies |
|---------|------------------|
| `chuk-virtual-expert` (base) | `pyyaml` |
| `chuk-virtual-expert-arithmetic` | None (pure Python) |
| `chuk-virtual-expert-csp` | `ortools`, `python-sat`, `z3-solver` |
| `chuk-virtual-expert-graph` | `networkx` |
| `chuk-virtual-expert-search` | None (pure Python) |
| `chuk-virtual-expert-logic` | `pyswip` (optional) |
| `chuk-virtual-expert-code` | None (sandboxed stdlib) |
| `chuk-virtual-expert-physics` | `sympy`, `pint` |

---

## 10. What Does NOT Change

- `VirtualExpert` base class API
- `VirtualExpertAction` / `VirtualExpertResult` models
- `Dispatcher` / `FewShotExtractor` (JSON action dispatch)
- `ExpertRegistry` / `get_registry()`
- `LazarusAdapter` / `adapt_expert()`
- `MCPExpert` base class
- `TimeExpert` / existing MCP integration
- `MathExpert` in Lazarus (single expressions)
- `CalibrationData` format
- `FewShotValidator` / validation framework
- All existing tests

---

## 11. Version Strategy

| Package | Current | After |
|---------|---------|-------|
| `chuk-virtual-expert` | 2.0.0 | **3.0.0** (additive, but new models + base class) |
| `chuk-virtual-expert-time` | 3.0.0 | 3.0.0 (unchanged) |
| `chuk-virtual-expert-arithmetic` | — | **1.0.0** (new) |
| `chuk-virtual-expert-csp` | — | **1.0.0** (new) |
| `chuk-virtual-expert-graph` | — | **1.0.0** (new) |
| ... | — | **1.0.0** (new) |
