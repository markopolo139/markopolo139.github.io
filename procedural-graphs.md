---
layout: default
title: "Procedural Graphs: Self-Evolving Execution Structures for LLM Agents"
---

[← Blog Home: Mixture of Training (MoT)](./)

# Teaching Agents What to Do Next: Self-Evolving Procedural Graphs for LLM Agents

Large language model (LLM) agents are increasingly tasked with multi-step, long-horizon workflows: querying APIs, navigating interactive environments, tracking user constraints across turns, and managing resources over dozens of steps. Yet most agents still decide what to do next through **unconstrained text generation** conditioned on a flat, ever-growing log of past actions and observations (as in a standard ReAct loop).

In short tasks, free-form reasoning works well. As trajectories lengthen, however, leaving procedural knowledge implicit inside a growing context window creates a predictable set of failures: agents lose track of their high-level goal, invoke tools out of order, skip prerequisite checks before committing an action, or get stuck in unproductive retry loops.

The paper *Procedural Graphs: Self-Evolving Execution Structures for LLM Agents* (Lu et al., 2026) asks a clean structural question: **if Knowledge Graphs organize factual knowledge to answer *"what-is"* questions, can an analogous graph organize procedural knowledge to answer *"what-to-do"* questions—and evolve automatically from experience?**

---

## Why Free-Form Agents and Existing Priors Fall Short

Before introducing Procedural Graphs, it helps to see why existing ways of giving agents "procedural memory" each miss an essential piece of the puzzle:

* **Free-form textual memory and self-reflection** (e.g., MemoryBank, ExpeL) store lessons or past summaries as natural-language notes. While useful experience is preserved, the solver still has to infer on its own *when* a note applies to the current step and *how* consecutive actions depend on one another.
* **State-conditioned guidelines** (e.g., AutoGuide) retrieve more targeted advice for a given state, but treat rules as isolated fragments rather than explicitly connecting sequential steps across a task.
* **Hardcoded workflows and state machines** enforce valid transitions explicitly, but they are rigid and rely heavily on manual engineering—and if a human-designed workflow encodes bad assumptions, the agent is stuck with them.

What an agent actually needs is procedural knowledge that is:
1. **Explicit and structured** enough to steer it away from invalid tool sequences,
2. **Soft and flexible** enough not to strip away the LLM's contextual reasoning,
3. **Localized** to where the agent currently stands in a task, and
4. **Editable from execution feedback** without touching model weights.

![Knowledge Graph vs. Procedural Graph](/assets/images/procedural_graphs/fig1_kg_vs_pg.png)
*Figure 1: Knowledge Graphs organize factual knowledge into `(entity, relation, entity)` triplets to answer "what-is" questions. Procedural Graphs organize task execution into `(procedure, relation, procedure)` triplets to answer "what-to-do" questions. Source: Lu et al. (2026), arXiv:2609.09153.*

---

## How the Procedural Graph Framework Works

A **Procedural Graph (PG)** externalizes a domain's execution structure outside the model weights as a directed, attributed graph. As illustrated in Figure 2, the framework splits its lifecycle into two complementary phases: **online inference** (where the graph is frozen and supplies step-by-step situational guidance) and **offline self-evolution** (where an LLM refiner revises the graph between batches of tasks using execution feedback).

![Overview of the Procedural Graph framework](/assets/images/procedural_graphs/fig2_framework_overview.png)
*Figure 2: Overview of the Procedural Graph framework. Left: procedural triplets and edge attributes define the graph $G$. Middle (online, graph frozen): the active node $u_t$ is localized, its $h$-hop neighborhood $G_t$ is extracted, and a guidance LLM translates it into situational guidance $g_t$ for the solver. Right (offline): an LLM refiner analyzes execution trajectories, proposes structural edits $\Delta G$, and commits only candidates that pass structural checks and validation gating, while storing rejected proposals in rejection memory. Source: Lu et al. (2026), arXiv:2609.09153.*

### 1. Formal Representation: Attributed Procedure Triplets

Formally, a Procedural Graph is a directed, attributed graph:

$$G = (V, R, E, \Phi), \qquad E \subseteq V \times R \times V$$

* **Nodes ($V$)** represent abstract procedures—such as tool calls, reusable skills, internal reasoning steps, or task-status markers like `Start` and `End`.
* **Relations ($R$)** define a vocabulary of transition types between procedures (for example, `LEADS_TO` or `PROVIDES_INPUT_FOR`).
* **Directed Edges ($e = (u, r, v) \in E$)** encode permissible transitions: procedure $v$ is admissible after $u$ under relation $r$.
* **Edge Attributes ($\Phi(e)$)** attach structured natural-language execution advice to each edge. In the paper's implementation, every edge carries three fields:
  * `condition`: when this transition should be taken,
  * `guidance`: how to execute the step effectively, and
  * `pitfalls`: common mistakes or failure modes to avoid.

To make this concrete, consider an edge from a financial-planning domain: `(cash_flow_forecast, LEADS_TO, fund_raising_request)`. Its attributes might specify:
* **condition:** projected runway falls below the safety buffer;
* **guidance:** submit the request early to allow for financing delivery delay;
* **pitfalls:** do not stack a second request while one is already pending.

Notice what this buys us compared to plain tool definitions: the graph explicitly encodes *prerequisites*, *timing*, and *failure guards* in a form both humans and LLMs can inspect and edit.

---

### 2. Online Inference: Generative Procedural Graph Guidance

At test time, how should the agent consult $G$? A tempting naive baseline is flat similarity search—retrieving whichever edge attribute looks closest to the current query. The paper points out a critical flaw with isolated retrieval: if you retrieve advice for `submit` without seeing the incoming `check_answer` transition, you lose the prerequisite verification step that makes `submit` safe. Another naive option is dumping the entire graph $G$ into the solver's prompt, which bloats context and can distract the model with irrelevant branches.

Instead, **Generative Procedural Graph Guidance** uses a three-step **locate $\to$ extract $\to$ generate** pipeline at every decision step $t$. Let $q$ be the user query and $\mathcal{T}_t = (a_1, o_1, \dots, a_{t-1}, o_{t-1})$ be the interleaved history of actions and observations up to step $t$, with an initialization marker $a_0 = \text{Start}$ so the agent begins at $u_1 = \text{Start}$:

$$u_t = \mathrm{Match}(a_{t-1}, V)$$

$$G_t = \begin{cases} \mathcal{N}_h(u_t), & \text{if } u_t \neq \emptyset, \\ G, & \text{otherwise}, \end{cases}$$

$$g_t = \Psi\big(G_t, q, \mathcal{T}_{t-w:t}\big)$$

Let's unpack each piece:
1. **Locate ($u_t$):** $\mathrm{Match}$ grounds the agent in the graph by matching its most recent procedure $a_{t-1}$ (e.g., the last tool call) to a node in $V$.
2. **Extract ($G_t$):** If a matching node is found, the framework extracts $\mathcal{N}_h(u_t)$—the connected directed neighborhood reachable within $h$ outgoing hops from $u_t$ (using $h = 2$ in the paper). Reading a connected $h$-hop subgraph exposes both immediate next steps and their near-term follow-ups in topological context. If matching fails ($u_t = \emptyset$), it safely falls back to the full graph $G$.
3. **Generate ($g_t$):** A guidance LLM $\Psi$ reads the serialized subgraph $G_t$ (its nodes, transitions, and `condition` / `guidance` / `pitfalls` edge attributes) alongside the query $q$ and a sliding window $\mathcal{T}_{t-w:t}$ of the most recent trajectory steps. Rather than handing the solver raw graph JSON, $\Psi$ translates the static graph structure into concise, step-specific situational guidance $g_t$.

Finally, $g_t$ is appended to the solver's prompt, and the solver chooses its next action softly:

$$a_t \sim P_{\text{solver}}(\cdot \mid q, \mathcal{T}_t, g_t)$$

Because $g_t$ is natural-language guidance rather than a hard state-machine mask, it **biases** the solver toward valid transitions and verification steps while preserving full reasoning flexibility when an edge case demands adaptation.

---

### 3. Offline Self-Evolution: Learning the Graph Without Touching Weights

Hand-crafting a Procedural Graph is feasible for simple workflows, but tedious—and error-prone—for complex domains. To eliminate manual graph engineering, the paper introduces an **offline closed-loop self-evolution mechanism** that updates graph topology and edge attributes across refinement rounds $k = 1, \dots, K$, starting from either an expert prior or a bare `Start` $\to$ `End` skeleton.

Crucially, the graph stays **frozen** during every individual training or validation episode; evolution happens strictly *between* batches. Each round $k$ begins from the currently retained checkpoint $G_{k-1}$ and executes four steps:

1. **Diagnostic Rollout:** The solver runs with $G_{k-1}$ on a batch of training tasks $\mathcal{B}_k \subset \mathcal{D}_{\text{train}}$, producing trajectories and task scores $\mathcal{E}_k = \{(q_i, \mathcal{T}_i^{(k)}, S_i^{(k)})\}$. High-scoring trajectories act as success examples, while low-scoring trajectories reveal failure patterns.
2. **Feedback-Driven Mutation:** An offline LLM refiner contrasts the failed and successful trajectories to pinpoint repeated error loops, missing checks, or effective multi-step shortcuts. It outputs a structured edit set $\Delta G_k$ built from two primitive operations:
   * **Add:** insert missing verification nodes or transition edges;
   * **Delete:** prune nodes or edges that steer the agent into loops, deadlocks, or errors.
   
   Updating an edge's `condition`, `guidance`, or `pitfalls` attributes uses the exact same interface (deleting the edge and re-adding it with revised attributes). Applying $\Delta G_k$ to a copy of the checkpoint yields the candidate graph $G_k^{\text{cand}} = G_{k-1} \oplus \Delta G_k$.
3. **Structural Verification and Validation Gating:** Before running expensive validation episodes, a structural verifier checks that the candidate has valid node/relation types, valid edge endpoints, optional acyclicity (when cycles are disallowed, cycle-closing edges are repaired), and a directed path from every node to a zero-out-degree terminal node. Malformed candidates are discarded immediately. Structurally valid candidates are evaluated on a held-out validation set $\mathcal{D}_{\text{val}}$:

   $$G_k = \begin{cases} G_k^{\text{cand}}, & \text{if } S_{\text{val}}(G_k^{\text{cand}}) \ge S_{\text{val}}(G_{k-1}), \\ G_{k-1}, & \text{otherwise}. \end{cases}$$

   Only candidates that match or improve held-out validation performance are committed; anything worse is rolled back.
4. **Rejection Memory as a Safeguard:** Without memory of past failures, an LLM refiner can easily propose the same broken edit twice. Whenever a candidate fails structural checks or validation gating, the framework logs the candidate, proposed edits $\Delta G_k$, diagnostics/validation outcome, and training traces into a rejection memory $\mathcal{H}_{\text{rejected}}$. On the next round, the refiner receives $\mathcal{H}_{\text{rejected}}$ as negative evidence:

   $$\Delta G_{k+1} \sim P_{\text{refiner}}(\cdot \mid G_k, \mathcal{C}_{k+1}, \mathcal{H}_{\text{rejected}})$$

   A subtle implementation detail makes this work in practice: when concatenated training trajectories exceed the refiner's context limit, the framework truncates tokens from the **beginning** rather than the end ($\mathcal{C}_k$), preserving the final steps of each trajectory where failures, loops, and final outcomes actually occur.

---

### 4. Case Study: Watching a Graph Evolve from Scratch

To make self-evolution tangible, Figure 5 tracks how the Procedural Graph evolves from a completely empty `START -> END` skeleton on a long-horizon financial simulator (where an agent acts as CFO of a microfinance lender across 132 simulated months and multiple economic crises):

![Topological evolution of the CFO Procedural Graph](/assets/images/procedural_graphs/fig5_cfo_topology_evolution.png)
*Figure 5: Topological evolution of the CFO Procedural Graph from an empty `START -> END` initialization. Green nodes/edges `[+]` indicate additions and red dashed elements `[-]` indicate pruned branches. Source: Lu et al. (2026), arXiv:2609.09153.*

* **Generation A (Backbone Discovery):** Starting from nothing, the first evolution round discovers the core monthly financial routine: check cash $\to$ calculate cash-flow forecast $\to$ save a note $\to$ check market data $\to$ decide on capital (`fund_raising_request`, `book_closing`, or `pass_action`).
* **Generation B (External Working Memory):** Next, the refiner inserts `[+] recall_notes` right after `Month Start`. Paired with `save_note` at the end of the forecast, the graph effectively invents durable cross-month working memory so key runway numbers survive across turns.
* **Generation C (Branch Pruning):** The refiner identifies that the passive `[-] pass_action` ("do nothing") branch leads to missed decisions and prunes it from the graph.
* **Generation D (Administrative Bypass):** Finally, the refiner discovers an environment subtlety—invoking `fund_raising_request` already advances the simulation month—and replaces the `fund_raising_request -> book_closing` edge with a direct link to `END`, preventing redundant double-advances.

---

## Advantages and Disadvantages

By moving procedural knowledge out of opaque prompt histories and into an explicit, self-evolving graph, the Procedural Graph framework introduces clear trade-offs:

### Advantages
* **Preserves Reasoning Freedom:** Unlike rigid state machines, generative guidance advises rather than dictates the next action, letting the solver handle unexpected observations flexibly.
* **Inspectable and Weight-Free:** Procedural rules live in human-readable triplets and edge attributes, making it easy to audit *why* an agent behaves a certain way and to update behavior without fine-tuning model weights.
* **Automated Discovery and Self-Repair:** Starting from a minimal skeleton, self-evolution can build competitive workflows automatically—and even repair flawed human-written priors that initially degrade performance.
* **Localized Context:** Extracting only the $h$-hop neighborhood keeps guidance focused on immediately relevant transitions and prerequisites instead of overwhelming the context with the entire task graph.
* **Safe Iterative Improvement:** Structural verification, held-out validation gating, and rejection memory work together to block regressions and stop the refiner from repeating failed edits.

### Disadvantages and Open Limitations
* **Per-Step Inference Overhead:** Calling a separate guidance LLM $\Psi$ at every decision step adds latency and token cost. Even when localized guidance reduces the number of solver steps, total token usage typically remains higher than an unguided baseline.
* **Fragility of Exact Node Matching:** Online localization relies on exact matching between the last action and node names in $V$. When an action doesn't match (or is novel), the system falls back to the full graph, temporarily losing localization benefits. Furthermore, the structural validator checks graph reachability and endpoint validity, but does not independently verify that action node names match the live tool catalog.
* **Offline Evolution Cost and Validation Variance:** Running multiple training rollouts and held-out validation evaluations per evolution round is compute-intensive, and on small validation sets, stochastic or borderline task outcomes can make gating noisy.
* **Dependence on Clear Evaluation Signals:** Contrasting successful and failed trajectories—and gating candidates—requires reliable task scores or rubrics during offline evolution.
* **Untested Cross-Model Transfer:** In the paper, the solver, guidance model, and refiner always use the same underlying LLM family; how well a Procedural Graph evolved with one model transfers to a different solver model or tool interface remains an open question.

---

## Experimental Takeaways

The authors evaluate Procedural Graphs across **seven benchmarks** spanning distinct agentic challenges—multi-hop search QA (HotpotQA), multi-turn instruction retention (MultiChallenge), open-ended professional work graded by expert rubrics (GDPval), embodied household planning (ALFWorld), policy-compliant tool use ($\tau$-bench), multi-turn function calling (BFCL v3), and long-horizon financial management under macroeconomic crises (EnterpriseArena)—across **four frontier LLM families** and **seven baselines** ranging from unguided ReAct to episodic memory, retrieved trajectories, state-conditioned guidelines, induced linear workflows, and textual action rules.

Rather than focusing on raw benchmark numbers, five high-level conclusions stand out:

1. **Connected Transitions Beat Isolated Memory and Rules:** Across almost every model–benchmark pair, Procedural Graphs outperform unguided ReAct as well as flat memory, exemplar retrieval, isolated guideline, and linear-workflow baselines. Explicit connections between consecutive steps—plus `condition` and `pitfalls` edge attributes—consistently help agents avoid ordering errors and forgotten constraints.
2. **Guidance Improves Timing and Restraint, Not Just Call Volume:** In the long-horizon financial simulator, guidance does not push all models in the same direction on call count: it trims redundant state-checking loops in overly verbose models while prompting cautious models to run forecasts and request financing *anticipatorily* before liquidity crises hit (since capital arrives with a multi-month lag). Similarly, in function-calling tasks, the graph teaches **restraint**—helping the agent stop cleanly after providing a requested flight quote instead of continuing into unauthorized booking actions.
3. **Self-Evolution Rivals Experts from Scratch—and Repairs Flawed Human Priors:** Comparing initialization strategies reveals two striking results (Figure 6):
   * On multi-hop QA, evolving from a minimal `Start -> End` skeleton discovers a cleaner, more effective graph than starting from an expert-written prior (*emergent simplicity*).
   * On multi-turn instruction following, a poorly matched human prior actually *hurts* performance compared to having no graph at all, and a single-pass offline update makes it even worse. Running the closed-loop self-evolution with validation gating repairs the broken prior in two phases—first pruning misleading edges, then restructuring the control flow—recovering up to the performance of a scratch-evolved graph.

![Self-evolution trajectories on HotpotQA and MultiChallenge](/assets/images/procedural_graphs/fig6_self_evolution_trajectories.png)
*Figure 6: Self-evolution validation trajectories comparing evolution from a static expert prior vs. from scratch. (a) On HotpotQA, starting from scratch surpasses the expert-initialized trajectory. (b) On MultiChallenge, iterative updates with validation gating repair a flawed initial expert prior. Source: Lu et al. (2026), arXiv:2609.09153.*

4. **Localization and Generative Translation Both Matter:** Ablation experiments confirm that *how* the graph is fed to the solver is critical. Simply injecting the raw full graph—or even generating guidance from the full graph—can degrade performance on step-sensitive embodied tasks while ballooning token counts. Localizing to the 2-hop neighborhood around the active node and translating it with a guidance model achieves the strongest task performance while substantially cutting token cost compared to full-graph generative guidance.
5. **The Step-vs.-Token Trade-Off:** Because localized guidance catches prerequisite checks early and prevents dead-end loops, it shortens agent trajectories (fewer solver steps) on complex multi-step tasks. However, running the guidance model at every step still leaves total token consumption higher than an unguided ReAct baseline—pointing naturally to future optimizations like caching guidance across steps or triggering guidance selectively only at branch points.

---

## Summary

Procedural Graphs offer an intuitive, technically grounded bridge between free-form LLM reasoning and rigid symbolic workflows. By representing execution logic as `(procedure, relation, procedure)` triplets with conditional advice and pitfalls, translating only the agent's local 2-hop neighborhood at runtime, and evolving the graph offline behind structural checks, validation gating, and rejection memory, the framework gives LLM agents an inspectable, self-improving sense of *what to do next*.

---

### References

1. Lu, Y., Chen, Y., Wu, S., & Arık, S. Ö. (2026). *Procedural Graphs: Self-Evolving Execution Structures for LLM Agents.* arXiv:2609.09153v1 [cs.AI]. [arXiv](https://arxiv.org/abs/2609.09153) · [Local PDF](./papers/2609.09153_procedural_graphs.pdf)
2. Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2023). *ReAct: Synergizing Reasoning and Acting in Language Models.* ICLR 2023.
