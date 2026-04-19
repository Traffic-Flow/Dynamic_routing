# LLM-Enhanced Dynamic Routing Thesis — Implementation Plan

## Current State (Cells 0-20)

- Dhaka traffic dataset: 115M rows, 40K edges, 2,880 timestamps (30 days, 15-min intervals)
- Dijkstra with 3 cost functions (free_time, travel_time, llm_weighted)
- LLM: Qwen2-0.5B loaded but produces hallucinated output
- **Critical problem**: Graph has 19,463 disconnected components; largest WCC = 25 nodes (too small)
- Memory-efficient `TimestampLookup` class (zero-copy, on-demand filtering)

## Architecture Overview

```mermaid
flowchart TB
    subgraph data [Data Layer]
        CSV[CSV 115M rows]
        TL[TimestampLookup]
        G[NetworkX MultiDiGraph]
    end

    subgraph algorithms [Routing Algorithms]
        Dijkstra[Dijkstra]
        AStar[A* Search]
        LLMRoute[LLM-Enhanced Routing]
    end

    subgraph llm [LLM Layer]
        Model["Qwen2.5-7B-Instruct (4-bit)"]
        Prompt[Prompt Engineering]
        Parse[Response Parser + Fallback]
    end

    subgraph eval [Evaluation]
        Bench[Benchmarking Framework]
        Scenarios[Traffic Scenarios]
        Stats[Statistical Analysis]
        Viz[Visualizations]
    end

    CSV --> TL --> G
    G --> Dijkstra
    G --> AStar
    G --> LLMRoute
    Model --> Prompt --> Parse --> LLMRoute
    Dijkstra --> Bench
    AStar --> Bench
    LLMRoute --> Bench
    Bench --> Scenarios
    Bench --> Stats
    Bench --> Viz
```

---

## Phase 1: Fix Graph and Find Valid Routes (Cells 22-24)

The current graph is too fragmented (largest component = 25 nodes). We will skip the WCC-largest filtering and instead:

- **Cell 22 (Markdown)**: Section header — "Graph Analysis and Route Selection"
- **Cell 23**: Analyze all connected components, find the top-10 largest, and select multiple source-target pairs with paths of 5+ hops across different components
- **Cell 24**: Replace Cell 11's approach — instead of extracting only the largest WCC, collect all components with 10+ nodes, pick the best one, and re-filter the `TimestampLookup`

Key code pattern:

```python
# Find components with meaningful size
large_wccs = [c for c in nx.weakly_connected_components(G) if len(c) >= 10]
large_wccs.sort(key=len, reverse=True)
# Use union of top components or the single largest
```

---

## Phase 2: Implement A* Algorithm (Cells 25-27)

- **Cell 25 (Markdown)**: Section — "A* Search Algorithm"
- **Cell 26**: Implement A* with a graph-distance heuristic (since we have `length_m` on edges but no lat/lon coordinates, we will use a precomputed landmark-based heuristic or a simple zero-admissible heuristic for correctness)
- **Cell 27**: Side-by-side comparison function — Dijkstra vs A* (verifying same optimal path, measuring computation time)

Key function signature:

```python
def astar_path(G, source, target, cost_func, heuristic_func) -> Tuple[List[int], float]:
```

---

## Phase 3: Upgrade LLM Integration (Cells 28-32)

Current Qwen2-0.5B is too weak (494M params, produces hallucinations). With 4-6GB VRAM, we will use a 4-bit quantized model.

- **Cell 28 (Markdown)**: Section — "LLM Integration for Traffic-Aware Routing"
- **Cell 29**: Install dependencies and load **Qwen2.5-7B-Instruct** with 4-bit quantization via `bitsandbytes` (~3.5GB VRAM). Fallback: **Qwen2.5-3B-Instruct** (~1.8GB) if memory is tight.
```python
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
quantization_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, quantization_config=quantization_config)
```

- **Cell 30**: Redesign prompt engineering — use structured few-shot prompting with explicit JSON schema and examples. The prompt will include edge data and request penalty multipliers.
- **Cell 31**: Improved response parser with:
  - Multiple JSON extraction strategies (regex patterns for dict, array, partial JSON)
  - Penalty range validation (clamp to [1.0, 3.0])
  - Hallucination detection (verify edge IDs)
  - Graceful fallback to rule-based penalties
- **Cell 32**: New `cost_llm_dynamic` function that uses LLM penalties at routing time:
```python
def cost_llm_dynamic(u, v, data) -> float:
    penalty = llm_penalties.get(data['edge_id'], 1.0)
    return data['travel_time_seconds'] * penalty
```

---

## Phase 4: Benchmarking Framework (Cells 33-38)

- **Cell 33 (Markdown)**: Section — "Performance Evaluation and Benchmarking"
- **Cell 34**: `BenchmarkRunner` class that systematically evaluates all routing methods across N timestamps:
```python
class BenchmarkRunner:
    def run(self, G, source, target, timestamps, lookup) -> pd.DataFrame:
        # Returns DataFrame: timestamp | method | path | travel_time | compute_time | num_edges | ...
```

Methods to benchmark:

  1. Dijkstra + free_time cost
  2. Dijkstra + travel_time cost
  3. Dijkstra + rule-based weighted cost (current `cost_llm`)
  4. A* + travel_time cost
  5. A* + rule-based weighted cost
  6. Dijkstra + LLM-generated penalties

- **Cell 35**: Run benchmark on 50-100 timestamps (sampled across the 30-day period)
- **Cell 36**: Compute metrics — mean travel time, path optimality, computation time, path stability (how often the route changes)
- **Cell 37**: Visualization — line plots of travel time over timestamps, bar charts comparing methods, box plots of delay distributions
- **Cell 38**: Statistical significance tests (paired t-test or Wilcoxon) comparing LLM-enhanced vs baseline methods

---

## Phase 5: Traffic Scenario Analysis (Cells 39-42)

- **Cell 39 (Markdown)**: Section — "Traffic Scenario Analysis"
- **Cell 40**: Classify timestamps into scenarios using `traffic_factor`:
  - **Peak hours** (7-9 AM, 5-8 PM on weekdays)
  - **Off-peak** (10 AM - 4 PM weekdays)
  - **Night** (10 PM - 6 AM)
  - **Weekend**
- **Cell 41**: Run benchmarks per scenario — show how LLM routing performs differently under congestion vs free-flow
- **Cell 42**: Sensitivity analysis — vary the LLM penalty range and observe impact on route quality

---

## Phase 6: Thesis Documentation (Markdown cells interspersed)

All markdown cells go directly into the notebook:

- **Introduction cell** (before Cell 0): Problem statement, objectives, contributions
- **Literature Review cell** (after Cell 1): Dynamic routing algorithms, LLMs in transportation, traffic prediction models, gap analysis
- **Methodology cell** (before Phase 2): System architecture, data description, algorithm descriptions
- **Results cells** (after each benchmark): Interpretation of tables and figures
- **Discussion cell** (after Phase 5): Key findings, limitations, comparison with related work
- **Conclusion cell** (final): Summary, contributions, future work

---

## Model Recommendation

| Priority | Model | VRAM | Quality |
|---|---|---|---|
| 1st choice | Qwen2.5-7B-Instruct (4-bit) | ~3.5 GB | Good structured output |
| Fallback | Qwen2.5-3B-Instruct (4-bit) | ~1.8 GB | Decent, faster |
| Last resort | Phi-3.5-mini-instruct (4-bit) | ~2.0 GB | Good reasoning |

---

## Files Modified

All work happens in the single notebook:

- [`routing_project/.venv/dynamic_routing.ipynb`](routing_project/.venv/dynamic_routing.ipynb)

Estimated new cells: ~25 (code + markdown), bringing total to ~46 cells.
