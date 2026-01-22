# Rogue-1 Chain-of-Thought Trace Format Specification

> **Version:** 1.1  
> **Status:** Draft  
> **Author:** Chris Hay  

---

## Executive Summary

This document specifies the unified Chain-of-Thought (CoT) trace format for the Rogue-1 virtual expert architecture. The format enables small language models (1-2B parameters) to achieve near-perfect accuracy on reasoning tasks by separating **structure extraction** (what LLMs do well) from **computation** (what deterministic solvers do well).

### Core Principle

> **"Transformers don't compute, they lookup."**

The model outputs symbolic traces with variable references. External solvers execute the traces and compute results. This division of labor exploits the strengths of each system.

### Key Results

| Approach | GSM-8K Accuracy | Verifiable |
|----------|-----------------|------------|
| Model computes results | 14.5% (plateau) | No |
| Model outputs structure, solver computes | **100%** | Yes |

### System Architecture

The hidden activation layer IS the router. CoT training creates geometry that the router reads:

| Signal | Routing Decision |
|--------|------------------|
| Neural expert pattern | Continue with MoE/dense computation |
| Virtual expert pattern | Route to `chuk-virtual-experts` → solver |

| Component | Repository | Role |
|-----------|------------|------|
| **Model + Router** | `chuk-mlx` (Lazarus) | Trained model; hidden activation layer routes |
| **Virtual Experts** | `chuk-virtual-experts` | Called when router signals virtual; executes via solvers |

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [Format Overview](#2-format-overview)
3. [Core Structure](#3-core-structure)
4. [Expert Types](#4-expert-types)
5. [Operation Reference](#5-operation-reference)
6. [Verification Protocol](#6-verification-protocol)
7. [Training Protocol](#7-training-protocol)
8. [Implementation Guide](#8-implementation-guide)

---

## 1. Architecture Overview

### 1.1 The Complete System

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         ROGUE-1 ARCHITECTURE                            │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌─────────────┐                                                        │
│  │   INPUT     │                                                        │
│  │  (query)    │                                                        │
│  └──────┬──────┘                                                        │
│         │                                                               │
│         ▼                                                               │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │                     TRAINED MODEL (Lazarus)                      │   │
│  │                                                                  │   │
│  │   Embedding → Layer 1 → Layer 2 → ... → Layer N → Output        │   │
│  │                           │                                      │   │
│  │                    ┌──────┴──────┐                               │   │
│  │                    │   HIDDEN    │                               │   │
│  │                    │ ACTIVATION  │  ◄── CoT creates geometry     │   │
│  │                    │   ROUTER    │      that router reads        │   │
│  │                    └──────┬──────┘                               │   │
│  │                           │                                      │   │
│  │              ┌────────────┴────────────┐                         │   │
│  │              │                         │                         │   │
│  │              ▼                         ▼                         │   │
│  │     ┌────────────────┐       ┌────────────────┐                  │   │
│  │     │ NEURAL EXPERT  │       │ VIRTUAL EXPERT │                  │   │
│  │     │ (MoE/Dense)    │       │    SIGNAL      │                  │   │
│  │     │                │       │                │                  │   │
│  │     │ Continue with  │       │ Route to       │                  │   │
│  │     │ model compute  │       │ external solver│                  │   │
│  │     └────────────────┘       └───────┬────────┘                  │   │
│  │                                      │                           │   │
│  └──────────────────────────────────────┼───────────────────────────┘   │
│                                         │                               │
│                                         ▼                               │
│                    ┌─────────────────────────────────────┐             │
│                    │     CHUK-VIRTUAL-EXPERTS            │             │
│                    │                                     │             │
│                    │  Parse trace → Execute via solver   │             │
│                    │                                     │             │
│                    │  ┌─────────┐ ┌─────────┐ ┌───────┐  │             │
│                    │  │ Math    │ │ CSP     │ │ Time  │  │             │
│                    │  │ Expert  │ │ Expert  │ │Expert │  │             │
│                    │  └────┬────┘ └────┬────┘ └───┬───┘  │             │
│                    │       │           │          │      │             │
│                    │       ▼           ▼          ▼      │             │
│                    │  ┌─────────┐ ┌─────────┐ ┌───────┐  │             │
│                    │  │ Verifier│ │OR-Tools │ │MCP    │  │             │
│                    │  └─────────┘ └─────────┘ └───────┘  │             │
│                    └─────────────────────────────────────┘             │
│                                      │                                 │
│                                      ▼                                 │
│                               VERIFIED ANSWER                          │
│                                                                        │
└────────────────────────────────────────────────────────────────────────┘
```

### 1.2 The Hidden Activation Router

The hidden activation layer IS the router. CoT training creates hidden state geometry that the router reads to make a binary decision:

| Route | When | Action |
|-------|------|--------|
| **Neural Expert** | Task is language/reasoning | Continue MoE/dense computation |
| **Virtual Expert** | Task needs exact computation | Route to chuk-virtual-experts |

This is the same routing mechanism that MoE models use internally—but extended to include virtual (external) experts alongside neural experts.

### 1.3 How CoT Training Creates the Routing Signal

When we train the model on CoT traces:

```yaml
expert: entity_track
trace:
  - {init: eggs, value: 16}
  - {consume: {entity: eggs, amount: 3}}
  - {query: eggs}
```

The model learns to produce hidden state geometry that signals "this needs a virtual expert." The router reads this geometry and intercepts before neural computation happens.

| What the model learns | What the router sees |
|----------------------|---------------------|
| "This is an entity tracking problem" | Hidden state clusters in "entity_track" region |
| "This needs arithmetic" | Hidden state signals "virtual expert" |
| "This is creative writing" | Hidden state signals "neural expert" |

**CoT is the training signal that shapes hidden state geometry. The hidden activation layer reads that geometry to route.**

### 1.4 The Routing Decision

```python
class HiddenActivationRouter:
    """Routes based on hidden state geometry."""
    
    def __init__(self, virtual_expert_directions: dict[str, np.ndarray]):
        # Learned directions for each virtual expert type
        self.directions = virtual_expert_directions
        self.thresholds = {}
    
    def route(self, hidden_state: np.ndarray) -> tuple[str, bool]:
        """
        Returns (expert_name, is_virtual).
        
        If is_virtual=True → route to chuk-virtual-experts
        If is_virtual=False → continue with neural MoE/dense
        """
        for expert_name, direction in self.directions.items():
            score = hidden_state @ direction
            if score > self.thresholds[expert_name]:
                return expert_name, True  # Virtual expert
        
        return "neural", False  # Continue with model
```

### 1.5 Integration Points

| Component | Repository | Role |
|-----------|------------|------|
| **Model + Router** | `chuk-mlx` (Lazarus) | Trained model with hidden activation routing |
| **Virtual Experts** | `chuk-virtual-experts` | External experts called when router signals virtual |
| **CoT Format** | (this spec) | Training format that creates routing geometry |

The router lives inside the model forward pass. When it detects a virtual expert signal, it calls out to chuk-virtual-experts. Otherwise, computation continues normally through neural experts.

### 1.6 Why This Works

The hidden activation layer already makes routing decisions in MoE models—which of 8/64/etc neural experts to use. We're extending this:

| Standard MoE | Rogue-1 |
|--------------|---------|
| Route to neural expert 1-8 | Route to neural expert 1-8 |
| | **OR** route to virtual expert (math, csp, time, etc.) |

The virtual experts are just additional routing targets. CoT training teaches the model when to signal for them.

---

## 2. Format Overview

### 2.1 Basic Structure

Every trace follows this YAML structure:

```yaml
expert: <expert_type>
trace:
  - {operation_1}
  - {operation_2}
  - ...
  - {query: <target_variable>}
```

### 2.2 Design Principles

| Principle | Description |
|-----------|-------------|
| **Symbolic references** | Operations reference variable names, not computed values |
| **Explicit state** | Every value has a named variable in the state dictionary |
| **Query-driven** | The trace specifies what to return via `{query: var}` |
| **Solver-executed** | All computation happens in the verifier/solver |
| **Verifiable** | Traces can be replayed deterministically |

### 2.3 What the Model Learns

- Expert classification (question → expert type)
- Entity/variable extraction (numbers and names from questions)
- Operation selection ("gives" → transfer, "times" → mul)
- Variable wiring (which variables feed into which operations)
- Query specification (what the question asks for)

### 2.4 What the Model Does NOT Learn

- Arithmetic (add, subtract, multiply, divide)
- State tracking (current value of variables)
- Search algorithms
- Constraint solving
- Database execution

---

## 3. Core Structure

### 3.1 Expert Declaration

```yaml
expert: <type>
```

The expert type determines which solver processes the trace. Valid types:

| Category | Expert Types |
|----------|--------------|
| Math | `arithmetic`, `entity_track`, `percentage`, `rate_equation`, `comparison` |
| Constraint | `csp`, `sat`, `smt` |
| Search | `mcts`, `astar`, `minimax` |
| Logic | `prolog`, `theorem` |
| Data | `sql`, `graph` |
| Code | `code`, `lsp` |
| Domain | `time`, `physics`, `bayesian`, `units` |

### 3.2 Trace Array

```yaml
trace:
  - {step_1}
  - {step_2}
  - ...
```

The trace is an ordered list of operations. Each operation is a single-key dictionary specifying the operation type and its parameters.

### 3.3 Query Termination

Every trace ends with a query specifying what to return:

```yaml
- {query: <variable_name>}
```

The solver returns the value of this variable from its final state.

---

## 4. Expert Types

### 4.1 Arithmetic

**Purpose:** Chain arithmetic operations on named variables.

**Solver:** Direct computation.

```yaml
expert: arithmetic
trace:
  - {init: price, value: 100}
  - {init: tax_rate, value: 0.08}
  - {init: shipping, value: 5}
  - {compute: {op: mul, args: [price, tax_rate], var: tax}}
  - {compute: {op: add, args: [price, tax], var: subtotal}}
  - {compute: {op: add, args: [subtotal, shipping], var: total}}
  - {query: total}
```

**Example Question:** "A shirt costs $100. Tax is 8%. Shipping is $5. What's the total?"

---

### 4.2 Entity Tracking

**Purpose:** Track quantities moving between entities (classic GSM-8K pattern).

**Solver:** State dictionary with transfer/consume/add operations.

```yaml
expert: entity_track
trace:
  - {init: alice.marbles, value: 20}
  - {init: bob.marbles, value: 5}
  - {transfer: {from: alice.marbles, to: bob.marbles, amount: 8}}
  - {consume: {entity: alice.marbles, amount: 3}}
  - {add: {entity: bob.marbles, amount: 2}}
  - {query: alice.marbles}
```

**Example Question:** "Alice has 20 marbles. She gives 8 to Bob, then loses 3. How many does Alice have?"

---

### 4.3 Percentage

**Purpose:** Percent off, increase, tip calculations.

**Solver:** Percentage arithmetic.

```yaml
expert: percentage
trace:
  - {init: price, value: 80}
  - {init: discount_rate, value: 25}
  - {percent_off: {base: price, rate: discount_rate, var: sale_price}}
  - {query: sale_price}
```

**Example Question:** "A jacket costs $80. It's 25% off. What's the sale price?"

**Variant - Percent Increase:**

```yaml
expert: percentage
trace:
  - {init: salary, value: 50000}
  - {init: raise_rate, value: 10}
  - {percent_increase: {base: salary, rate: raise_rate, var: new_salary}}
  - {query: new_salary}
```

---

### 4.4 Rate Equation

**Purpose:** Rate × time = quantity problems.

**Solver:** Formula application.

```yaml
expert: rate_equation
trace:
  - {init: rate, value: 60}
  - {init: time, value: 2.5}
  - {formula: "distance = rate × time"}
  - {compute: {op: mul, args: [rate, time], var: distance}}
  - {query: distance}
```

**Example Question:** "A car travels at 60 km/h. How far does it go in 2.5 hours?"

---

### 4.5 Comparison

**Purpose:** Compare quantities, compute differences.

**Solver:** Arithmetic with comparison operations.

```yaml
expert: comparison
trace:
  - {init: bob.stickers, value: 12}
  - {init: multiplier, value: 3}
  - {compute: {op: mul, args: [bob.stickers, multiplier], var: alice.stickers}}
  - {compute: {op: sub, args: [alice.stickers, bob.stickers], var: difference}}
  - {query: difference}
```

**Example Question:** "Alice has 3 times as many stickers as Bob. Bob has 12. How many more does Alice have?"

---

### 4.6 CSP (Constraint Satisfaction)

**Purpose:** Scheduling, allocation, constraint problems.

**Solver:** OR-Tools or similar constraint solver.

```yaml
expert: csp
trace:
  - {task: {id: meeting_a, duration: 2, unit: hours}}
  - {task: {id: meeting_b, duration: 1, unit: hours}}
  - {task: {id: lunch, duration: 1, unit: hours}}
  - {constraint: {type: no_overlap, tasks: [meeting_a, meeting_b, lunch]}}
  - {constraint: {type: before, first: lunch, second: meeting_b}}
  - {constraint: {type: start_after, task: meeting_a, time: "09:00"}}
  - {constraint: {type: end_before, task: meeting_b, time: "17:00"}}
  - {objective: minimize_makespan}
  - {query: schedule}
```

**Example Question:** "Schedule three meetings: A (2hr), B (1hr), lunch (1hr). No overlaps. Lunch before B. Start after 9am."

**Allocation Variant:**

```yaml
expert: csp
trace:
  - {variable: {name: alice, domain: [0, 100]}}
  - {variable: {name: bob, domain: [0, 100]}}
  - {variable: {name: carol, domain: [0, 100]}}
  - {constraint: {type: sum_equals, vars: [alice, bob, carol], value: 100}}
  - {constraint: {type: equals, expr: "alice = 2 * bob"}}
  - {constraint: {type: equals, expr: "carol = 20"}}
  - {query: solution}
```

---

### 4.7 SAT (Boolean Satisfiability)

**Purpose:** Boolean logic, satisfiability checking.

**Solver:** PySAT or Z3.

```yaml
expert: sat
trace:
  - {var: {name: A, type: bool}}
  - {var: {name: B, type: bool}}
  - {var: {name: C, type: bool}}
  - {clause: [A, B]}           # A ∨ B
  - {clause: [-A, C]}          # ¬A ∨ C  
  - {clause: [-B, -C]}         # ¬B ∨ ¬C
  - {query: satisfiable}
```

**Example Question:** "Is there an assignment where: A or B is true, if A then C, and B and C are not both true?"

**CNF Notation:**
- Positive literal: `A` means A is true
- Negative literal: `-A` means A is false (¬A)
- Clause: `[A, -B, C]` means A ∨ ¬B ∨ C

---

### 4.8 SMT (Satisfiability Modulo Theories)

**Purpose:** Richer constraints over integers, reals, arrays.

**Solver:** Z3.

```yaml
expert: smt
trace:
  - {var: {name: x, type: int}}
  - {var: {name: y, type: int}}
  - {var: {name: z, type: int}}
  - {assert: "x + y + z = 100"}
  - {assert: "x > y"}
  - {assert: "y > z"}
  - {assert: "z > 0"}
  - {query: model}
```

**Example Question:** "Find positive integers x, y, z where x + y + z = 100 and x > y > z > 0."

---

### 4.9 MCTS (Monte Carlo Tree Search)

**Purpose:** Game playing, planning, exploration.

**Solver:** MCTS implementation.

```yaml
expert: mcts
trace:
  - {problem: game_of_24}
  - {given: {numbers: [3, 8, 8, 1], target: 24}}
  - {search_config: {iterations: 1000, exploration: 1.4}}
  - {query: solution}
```

**Example Question:** "Using 3, 8, 8, and 1 with +, -, ×, ÷, make 24."

**Planning Variant:**

```yaml
expert: mcts
trace:
  - {initial_state: {location: A, inventory: [], fuel: 100}}
  - {goal: {location: D, has: [key, gem]}}
  - {action: {name: move, params: {from: A, to: B}, cost: 20}}
  - {action: {name: move, params: {from: B, to: C}, cost: 15}}
  - {action: {name: move, params: {from: C, to: D}, cost: 25}}
  - {action: {name: pickup, params: {item: key, at: B}, cost: 0}}
  - {action: {name: pickup, params: {item: gem, at: C}, cost: 0}}
  - {search_config: {iterations: 500}}
  - {query: plan}
```

---

### 4.10 A* (Pathfinding)

**Purpose:** Shortest path, optimal routing.

**Solver:** NetworkX or custom A*.

```yaml
expert: astar
trace:
  - {graph: weighted_directed}
  - {node: {id: A, pos: [0, 0]}}
  - {node: {id: B, pos: [1, 2]}}
  - {node: {id: C, pos: [3, 1]}}
  - {node: {id: D, pos: [4, 3]}}
  - {edge: {from: A, to: B, weight: 4}}
  - {edge: {from: A, to: C, weight: 7}}
  - {edge: {from: B, to: C, weight: 2}}
  - {edge: {from: B, to: D, weight: 5}}
  - {edge: {from: C, to: D, weight: 3}}
  - {heuristic: euclidean}
  - {query: {shortest_path: {from: A, to: D}}}
```

**Example Question:** "Find the shortest path from A to D in the weighted graph."

---

### 4.11 Graph

**Purpose:** Graph algorithms (connectivity, cycles, flow).

**Solver:** NetworkX.

```yaml
expert: graph
trace:
  - {graph: undirected}
  - {nodes: [A, B, C, D, E]}
  - {edges: [[A, B], [B, C], [C, D], [D, A], [C, E]]}
  - {query: {has_cycle: true}}
```

**Variants:**

```yaml
# Shortest path (unweighted)
- {query: {shortest_path: {from: A, to: E}}}

# Connected components
- {query: connected_components}

# Is bipartite?
- {query: is_bipartite}

# Maximum flow
expert: graph
trace:
  - {graph: directed}
  - {edge: {from: S, to: A, capacity: 10}}
  - {edge: {from: S, to: B, capacity: 8}}
  - {edge: {from: A, to: T, capacity: 6}}
  - {edge: {from: B, to: T, capacity: 9}}
  - {edge: {from: A, to: B, capacity: 5}}
  - {query: {max_flow: {source: S, sink: T}}}
```

---

### 4.12 SQL

**Purpose:** Database queries.

**Solver:** SQLite or DuckDB.

```yaml
expert: sql
trace:
  - {table: {name: employees, columns: [id, name, department, salary]}}
  - {table: {name: departments, columns: [id, name, budget]}}
  - {data: {table: employees, rows: [
      [1, "Alice", 1, 75000],
      [2, "Bob", 1, 65000],
      [3, "Carol", 2, 80000]
    ]}}
  - {data: {table: departments, rows: [
      [1, "Engineering", 500000],
      [2, "Sales", 300000]
    ]}}
  - {select: [employees.name, departments.name, salary]}
  - {from: employees}
  - {join: {table: departments, on: "employees.department = departments.id"}}
  - {where: "salary > 70000"}
  - {order_by: {column: salary, desc: true}}
  - {query: result}
```

**Example Question:** "List employees earning over $70k with their department names, sorted by salary."

---

### 4.13 Time

**Purpose:** Timezone queries, duration calculations.

**Solver:** `chuk-mcp-time` or datetime library.

```yaml
expert: time
trace:
  - {get_time: {timezone: "America/New_York", var: ny_time}}
  - {convert: {from: ny_time, to_tz: "Asia/Tokyo", var: tokyo_time}}
  - {query: tokyo_time}
```

**Duration Variant:**

```yaml
expert: time
trace:
  - {init: start_time, value: "09:00"}
  - {init: meeting_duration, value: "1h30m"}
  - {init: break_duration, value: "15m"}
  - {add_duration: {time: start_time, duration: meeting_duration, var: after_meeting}}
  - {add_duration: {time: after_meeting, duration: break_duration, var: end_time}}
  - {query: end_time}
```

**Example Question:** "A meeting starts at 9:00 and lasts 1h30m. After a 15-minute break, what time is it?"

---

### 4.14 Physics

**Purpose:** Mechanics, circuits, thermodynamics.

**Solver:** SymPy or physics simulation.

```yaml
expert: physics
trace:
  - {system: projectile}
  - {given: {v0: 20, angle: 45, g: 9.8}}
  - {units: SI}
  - {compute: {formula: "v0 * cos(radians(angle))", var: vx}}
  - {compute: {formula: "v0 * sin(radians(angle))", var: vy}}
  - {compute: {formula: "2 * vy / g", var: flight_time}}
  - {compute: {formula: "vx * flight_time", var: range}}
  - {query: range}
```

**Circuit Variant:**

```yaml
expert: physics
trace:
  - {system: circuit}
  - {component: {type: voltage_source, id: V1, value: 12, unit: V}}
  - {component: {type: resistor, id: R1, value: 100, unit: ohm}}
  - {component: {type: resistor, id: R2, value: 200, unit: ohm}}
  - {topology: {type: series, components: [V1, R1, R2]}}
  - {query: {current: through_circuit}}
```

---

### 4.15 Bayesian

**Purpose:** Probabilistic reasoning, belief updates.

**Solver:** Conjugate prior calculations or PyMC.

```yaml
expert: bayesian
trace:
  - {prior: {event: disease, prob: 0.01}}
  - {likelihood: {event: positive_test, given: disease, prob: 0.95}}
  - {likelihood: {event: positive_test, given: not_disease, prob: 0.05}}
  - {observe: positive_test}
  - {query: {posterior: disease}}
```

**Example Question:** "A disease affects 1% of people. The test is 95% accurate for sick people and 5% false positive. If someone tests positive, what's the probability they have the disease?"

---

### 4.16 Code

**Purpose:** Code execution, type checking.

**Solver:** Sandboxed interpreter, LSP.

```yaml
expert: code
trace:
  - {language: python}
  - {define: |
      def fibonacci(n):
          if n <= 1:
              return n
          return fibonacci(n-1) + fibonacci(n-2)
    }
  - {execute: "fibonacci(10)"}
  - {query: result}
```

**Type Checking Variant:**

```yaml
expert: code
trace:
  - {language: python}
  - {context: |
      from typing import List
      
      def process(items: List[str]) -> int:
          return len(items)
    }
  - {query: {type_of: process, expected: "Callable[[List[str]], int]"}}
```

---

### 4.17 Units

**Purpose:** Unit conversion, dimensional analysis.

**Solver:** Pint library.

```yaml
expert: units
trace:
  - {init: distance, value: 5, unit: miles}
  - {convert: {from: distance, to_unit: kilometers, var: distance_km}}
  - {query: distance_km}
```

**Dimensional Analysis:**

```yaml
expert: units
trace:
  - {init: speed, value: 60, unit: "miles/hour"}
  - {init: time, value: 2.5, unit: hours}
  - {compute: {op: mul, args: [speed, time], var: distance}}
  - {query: {value: distance, unit: kilometers}}
```

---

### 4.18 Prolog (Logic Programming)

**Purpose:** Rule-based inference, knowledge queries.

**Solver:** PySwip or custom inference engine.

```yaml
expert: prolog
trace:
  - {fact: "parent(tom, mary)"}
  - {fact: "parent(tom, james)"}
  - {fact: "parent(mary, ann)"}
  - {fact: "parent(mary, pat)"}
  - {rule: "grandparent(X, Z) :- parent(X, Y), parent(Y, Z)"}
  - {rule: "sibling(X, Y) :- parent(Z, X), parent(Z, Y), X \\= Y"}
  - {query: "grandparent(tom, Who)"}
```

**Example Question:** "Tom is the parent of Mary and James. Mary is the parent of Ann and Pat. Who are Tom's grandchildren?"

---

## 5. Operation Reference

### 5.1 Universal Operations

These operations work across all expert types:

| Operation | Syntax | Description |
|-----------|--------|-------------|
| `init` | `{init: var, value: n}` | Initialize variable |
| `given` | `{given: {var1: v1, var2: v2}}` | Bulk initialization |
| `compute` | `{compute: {op: op, args: [...], var: result}}` | Arithmetic operation |
| `query` | `{query: var}` | Specify return value |

### 5.2 Compute Operations

| Op | Args | Result |
|----|------|--------|
| `add` | `[a, b, ...]` | Sum of all args |
| `sub` | `[a, b]` | a - b |
| `mul` | `[a, b, ...]` | Product of all args |
| `div` | `[a, b]` | a / b |
| `mod` | `[a, b]` | a % b |
| `pow` | `[a, b]` | a ^ b |
| `sqrt` | `[a]` | √a |
| `abs` | `[a]` | \|a\| |
| `min` | `[a, b, ...]` | Minimum |
| `max` | `[a, b, ...]` | Maximum |

### 5.3 Entity Operations

| Operation | Syntax | Description |
|-----------|--------|-------------|
| `transfer` | `{transfer: {from: e1, to: e2, amount: n}}` | Move quantity |
| `consume` | `{consume: {entity: e, amount: n}}` | Remove from entity |
| `add` | `{add: {entity: e, amount: n}}` | Add to entity |

### 5.4 Percentage Operations

| Operation | Syntax | Description |
|-----------|--------|-------------|
| `percent_off` | `{percent_off: {base: v, rate: r, var: result}}` | base × (1 - rate/100) |
| `percent_increase` | `{percent_increase: {base: v, rate: r, var: result}}` | base × (1 + rate/100) |
| `percent_of` | `{percent_of: {base: v, rate: r, var: result}}` | base × rate/100 |

### 5.5 Constraint Operations

| Operation | Syntax | Description |
|-----------|--------|-------------|
| `task` | `{task: {id: name, duration: n, unit: u}}` | Define task |
| `variable` | `{variable: {name: n, domain: [...]}}` | Define variable |
| `constraint` | `{constraint: {type: t, ...}}` | Add constraint |
| `objective` | `{objective: minimize/maximize}` | Set objective |

### 5.6 Logic Operations

| Operation | Syntax | Description |
|-----------|--------|-------------|
| `var` | `{var: {name: n, type: t}}` | Declare variable |
| `clause` | `{clause: [lit1, lit2, ...]}` | Add SAT clause |
| `assert` | `{assert: "expression"}` | Add SMT assertion |
| `fact` | `{fact: "predicate(...)"}` | Add Prolog fact |
| `rule` | `{rule: "head :- body"}` | Add Prolog rule |

### 5.7 Graph Operations

| Operation | Syntax | Description |
|-----------|--------|-------------|
| `graph` | `{graph: directed/undirected}` | Declare graph type |
| `node` | `{node: {id: n, ...}}` | Add node |
| `nodes` | `{nodes: [n1, n2, ...]}` | Add multiple nodes |
| `edge` | `{edge: {from: a, to: b, ...}}` | Add edge |
| `edges` | `{edges: [[a,b], [c,d], ...]}` | Add multiple edges |

### 5.8 Search Operations

| Operation | Syntax | Description |
|-----------|--------|-------------|
| `initial_state` | `{initial_state: {...}}` | Define start state |
| `goal` | `{goal: {...}}` | Define goal condition |
| `action` | `{action: {name: n, ...}}` | Define action |
| `search_config` | `{search_config: {...}}` | Configure search |
| `heuristic` | `{heuristic: type}` | Set heuristic function |

---

## 6. Verification Protocol

### 6.1 Execution Model

The verifier maintains a state dictionary and executes operations sequentially:

```python
def execute_trace(trace: list[dict]) -> tuple[bool, Any, dict]:
    state = {}
    
    for step in trace:
        # Dispatch to operation handler
        state = apply_operation(step, state)
    
    # Extract query result
    query_var = get_query_target(trace)
    answer = state.get(query_var)
    
    return True, answer, state
```

### 6.2 Reward Function

Graduated rewards provide clear training signal:

```python
def compute_reward(output: str, example: dict) -> float:
    result = verify_trace(output, example["answer"])
    
    if not result["parsed"]:
        return 0.0   # Can't parse YAML
    
    if result["expert"] != example["expert"]:
        return 0.3   # Wrong expert classification
    
    if not result["trace_valid"]:
        return 0.5   # Invalid trace structure
    
    if not result["answer_correct"]:
        return 0.7   # Trace doesn't compute to answer
    
    return 1.0       # Fully correct
```

### 6.3 Error Categories

| Reward | Error Type | What It Means |
|--------|------------|---------------|
| 0.0 | Parse failure | Invalid YAML |
| 0.3 | Wrong expert | Misclassified problem type |
| 0.5 | Invalid trace | Missing variables, bad operations |
| 0.7 | Wrong answer | Structure correct, wiring wrong |
| 1.0 | Correct | Everything right |

### 6.4 Verification Result Schema

```python
@dataclass
class VerificationResult:
    parsed: bool              # YAML parsed successfully
    expert: str | None        # Detected expert type
    trace_valid: bool         # Trace executes without errors
    trace_error: str | None   # Error message if invalid
    computed_answer: Any      # Result from executing trace
    expected_answer: Any      # Ground truth
    answer_correct: bool      # computed == expected
    final_state: dict         # State after execution
```

---

## 7. Training Protocol

### 7.1 Data Generation

Generate balanced training data across expert types:

```python
training_data = {
    "entity_track": 100,
    "arithmetic": 40,
    "rate_equation": 40,
    "comparison": 40,
    "percentage": 15,
    "csp": 30,
    "time": 30,
    # ... other experts
}
```

### 7.2 Prompt Format

Use the model's native chat template:

```
<|system|>
You convert problems to symbolic YAML traces.

Format:
```yaml
expert: <type>
trace:
  - {step}
  - {query: variable}
```

Expert types: entity_track, arithmetic, csp, time, ...

Example:
Q: Bob has 20 apples. He gives 5 to Carol. How many does Bob have?
```yaml
expert: entity_track
trace:
  - {init: bob.apples, value: 20}
  - {consume: {entity: bob.apples, amount: 5}}
  - {query: bob.apples}
```</s>
<|user|>
{question}</s>
<|assistant|>
```yaml
```

### 7.3 SFT Phase

Train format compliance:

- **Epochs:** 1-3 (minimal SFT works)
- **Learning rate:** 2e-5
- **Batch size:** 4
- **Unfrozen layers:** 6 + lm_head
- **Loss mask:** Only on assistant response

### 7.4 RL Phase

Optimize with verified rewards:

- **Algorithm:** REINFORCE
- **Iterations:** 5-20
- **Learning rate:** 5e-7
- **Temperature:** 0.7
- **Baseline:** Exponential moving average (0.9 decay)

### 7.5 Expected Progression

| Phase | Parse Rate | Expert Accuracy | Answer Accuracy |
|-------|------------|-----------------|-----------------|
| Baseline | 0% | 0% | 0% |
| After SFT | 100% | ~95% | ~90% |
| After RL | 100% | 100% | 100% |

---

## 8. Implementation Guide

### 8.1 Directory Structure

```
rogue1/
├── format/
│   └── COT_FORMAT_SPEC.md      # This document
├── trace/
│   ├── schema.py               # Trace dataclasses
│   └── verifier.py             # Trace executor
├── experts/
│   ├── arithmetic.py           # Math solver
│   ├── entity_track.py         # Entity state solver
│   ├── csp.py                  # Constraint solver
│   ├── sat.py                  # SAT solver
│   ├── mcts.py                 # Search solver
│   ├── graph.py                # Graph algorithms
│   ├── sql.py                  # SQL executor
│   ├── time.py                 # Time solver
│   └── ...
├── data/
│   ├── generators/             # Per-expert data generators
│   └── generate.py             # Main data generator
├── training/
│   ├── sft.py                  # Supervised fine-tuning
│   ├── rl.py                   # RL training
│   └── train.py                # Main training script
└── evaluation/
    ├── evaluate.py             # Benchmark evaluation
    └── compare.py              # Baseline comparison
```

### 8.2 Adding a New Expert

1. **Define trace operations** in this spec
2. **Implement solver** in `experts/<name>.py`
3. **Add to verifier** dispatch table
4. **Create data generator** in `data/generators/<name>.py`
5. **Add training examples** to data generation
6. **Update system prompt** with new expert type

### 8.3 Verifier Implementation Pattern

```python
def verify_trace(yaml_str: str, expected: Any) -> VerificationResult:
    # 1. Parse YAML
    try:
        data = yaml.safe_load(yaml_str)
    except:
        return VerificationResult(parsed=False, ...)
    
    # 2. Get expert type
    expert = data.get("expert")
    
    # 3. Dispatch to expert solver
    solver = get_solver(expert)
    valid, answer, state = solver.execute(data["trace"])
    
    # 4. Check answer
    correct = check_answer(answer, expected)
    
    return VerificationResult(
        parsed=True,
        expert=expert,
        trace_valid=valid,
        computed_answer=answer,
        answer_correct=correct,
        final_state=state
    )
```

### 8.4 Solver Implementation Pattern

```python
class EntityTrackSolver:
    def execute(self, trace: list[dict]) -> tuple[bool, Any, dict]:
        state = {}
        query_var = None
        
        for step in trace:
            if "init" in step:
                state[step["init"]] = step["value"]
            
            elif "transfer" in step:
                t = step["transfer"]
                amount = self.resolve(t["amount"], state)
                state[t["from"]] -= amount
                state[t["to"]] = state.get(t["to"], 0) + amount
            
            elif "consume" in step:
                c = step["consume"]
                amount = self.resolve(c["amount"], state)
                state[c["entity"]] -= amount
            
            elif "compute" in step:
                c = step["compute"]
                args = [self.resolve(a, state) for a in c["args"]]
                result = self.compute_op(c["op"], args)
                state[c["var"]] = result
            
            elif "query" in step:
                query_var = step["query"]
        
        return True, state.get(query_var), state
    
    def resolve(self, arg, state):
        if isinstance(arg, (int, float)):
            return arg
        return state[arg]
```

---

## Appendix A: Complete Example

**Question:** "Janet has 16 eggs. She eats 3 for breakfast and bakes 4 for lunch. She sells the rest for $2 each. How much money does she make?"

**Trace:**

```yaml
expert: entity_track
trace:
  - {init: eggs, value: 16}
  - {consume: {entity: eggs, amount: 3}}
  - {consume: {entity: eggs, amount: 4}}
  - {compute: {op: mul, args: [eggs, 2], var: revenue}}
  - {query: revenue}
```

**Execution:**

| Step | Operation | State |
|------|-----------|-------|
| 1 | init eggs=16 | `{eggs: 16}` |
| 2 | consume 3 | `{eggs: 13}` |
| 3 | consume 4 | `{eggs: 9}` |
| 4 | mul(eggs, 2) | `{eggs: 9, revenue: 18}` |
| 5 | query revenue | → **18** |

**Answer:** $18

---

## Appendix B: Query Types by Expert

| Expert | Query Syntax | Returns |
|--------|--------------|---------|
| arithmetic | `{query: var}` | Numeric value |
| entity_track | `{query: entity.attr}` | Numeric value |
| percentage | `{query: var}` | Numeric value |
| csp | `{query: schedule}` | Assignment dict |
| sat | `{query: satisfiable}` | Boolean |
| sat | `{query: model}` | Assignment dict |
| smt | `{query: model}` | Assignment dict |
| mcts | `{query: solution}` | Solution path |
| mcts | `{query: plan}` | Action sequence |
| astar | `{query: {shortest_path: {...}}}` | Path list |
| graph | `{query: {has_cycle: true}}` | Boolean |
| graph | `{query: connected_components}` | List of lists |
| sql | `{query: result}` | Table (list of dicts) |
| time | `{query: var}` | Datetime string |
| physics | `{query: var}` | Numeric with unit |
| bayesian | `{query: {posterior: event}}` | Probability |
| code | `{query: result}` | Execution result |
| code | `{query: {type_of: name}}` | Type signature |
| prolog | `{query: "predicate(...)"}` | Bindings list |

---

## Appendix C: Constraint Types for CSP

| Type | Syntax | Description |
|------|--------|-------------|
| `no_overlap` | `{type: no_overlap, tasks: [...]}` | Tasks don't overlap |
| `before` | `{type: before, first: a, second: b}` | a ends before b starts |
| `after` | `{type: after, first: a, second: b}` | a starts after b ends |
| `start_after` | `{type: start_after, task: t, time: "HH:MM"}` | Start time ≥ |
| `end_before` | `{type: end_before, task: t, time: "HH:MM"}` | End time ≤ |
| `same_time` | `{type: same_time, tasks: [...]}` | Tasks start together |
| `sequential` | `{type: sequential, tasks: [...]}` | Tasks in order |
| `sum_equals` | `{type: sum_equals, vars: [...], value: n}` | Σ vars = n |
| `equals` | `{type: equals, expr: "..."}` | Equality constraint |
| `not_equals` | `{type: not_equals, var1: a, var2: b}` | a ≠ b |
| `less_than` | `{type: less_than, var1: a, var2: b}` | a < b |
| `all_different` | `{type: all_different, vars: [...]}` | All values distinct |

---

## Revision History

| Version | Date | Changes |
|---------|------|---------|
| 1.0 | 2026-01-22 | Initial specification |