---
layout: default
title: "Procedural Graphs: Self-Evolving Execution Structures for LLM Agents"
---

[← Blog Home: Mixture of Training (MoT)](./)

# Teaching Agents What to Do Next: Self-Evolving Procedural Graphs for LLM Agents

Large language model (LLM) agents now run multi-step workflows across dozens of turns: querying APIs, navigating interactive environments, tracking user constraints, and managing resources over time. Even so, most agents still pick each next action through unconstrained text generation over a flat, growing log of past actions and observations, as in a standard ReAct loop.

Free-form reasoning works well on short tasks. Once trajectories stretch out, keeping execution rules implicit inside the prompt history breaks down. Agents drift from the main goal, call tools out of order, commit actions without running prerequisite checks, or loop on repeated retries.

*Procedural Graphs: Self-Evolving Execution Structures for LLM Agents* (Lu et al., 2026) draws a direct parallel with Knowledge Graphs. Knowledge Graphs organize facts to answer "what-is" questions. Could a similar graph structure organize execution knowledge to answer "what-to-do" questions, and evolve from experience on its own?

---

## Why Free-Form Agents and Existing Priors Fall Short

Existing ways of giving agents procedural memory each fall short in a different way. Free-form textual memory and self-reflection methods such as MemoryBank and ExpeL record lessons or summaries as natural-language notes. Useful experience survives, yet the solver still has to work out on its own when a note applies and how adjacent steps depend on each other. State-conditioned guideline systems such as AutoGuide retrieve advice tied to the current state, but they treat rules as isolated fragments rather than linking sequential actions across a task. Hardcoded workflows and state machines sit at the opposite extreme: they enforce valid transitions directly, at the cost of manual engineering and brittle failure when a task deviates from human assumptions.

Between those extremes, an agent needs procedural knowledge with enough explicit structure to steer it away from invalid tool sequences while leaving room for contextual reasoning. It also needs to remain localized to the agent's current position in a task and stay editable from execution feedback without changing model weights.

![Knowledge Graph vs. Procedural Graph](/assets/images/procedural_graphs/fig1_kg_vs_pg.png)
*Figure 1: Knowledge Graphs organize factual knowledge into `(entity, relation, entity)` triplets to answer "what-is" questions. Procedural Graphs organize task execution into `(procedure, relation, procedure)` triplets to answer "what-to-do" questions. Source: Lu et al. (2026), arXiv:2609.09153.*

---

## How the Procedural Graph Framework Works

A **Procedural Graph (PG)** externalizes a domain's execution structure outside the model weights as a directed, attributed graph. As Figure 2 shows, the framework runs in two phases: online inference, where the graph stays frozen and supplies step-by-step guidance, and offline self-evolution, where an LLM refiner edits the graph between task batches using execution feedback.

![Overview of the Procedural Graph framework](/assets/images/procedural_graphs/fig2_framework_overview.png)
*Figure 2: Overview of the Procedural Graph framework. Left: procedural triplets and edge attributes define the graph $G$. Middle (online, graph frozen): the active node $u_t$ is localized, its 2-hop neighborhood $G_t$ is extracted, and a guidance LLM translates it into situational guidance $g_t$ for the solver. Right (offline): an LLM refiner analyzes execution trajectories, proposes structural edits $\Delta G$, and commits only candidates that pass structural checks and validation gating, while storing rejected proposals in rejection memory. Source: Lu et al. (2026), arXiv:2609.09153.*

### 1. Formal Representation: Attributed Procedure Triplets

Formally, a Procedural Graph is a directed, attributed graph:

$$G = (V, R, E, \Phi), \qquad E \subseteq V \times R \times V$$

* Nodes ($V$) represent abstract procedures, including tool calls, reusable skills, internal reasoning steps, and task-status markers such as `Start` and `End`.
* Relations ($R$) define a vocabulary of transition types between procedures (for example, `LEADS_TO` or `PROVIDES_INPUT_FOR`).
* Directed edges ($e = (u, r, v) \in E$) encode permissible transitions: procedure $v$ is admissible after $u$ under relation $r$.
* Edge attributes ($\Phi(e)$) attach structured execution advice to each edge. In the paper's implementation, the edge attribute schema uses three text fields:
  * `condition`: when to take the transition,
  * `guidance`: how to execute the step effectively, and
  * `pitfalls`: common mistakes or failure modes to avoid.

In a financial-planning domain, an edge `(cash_flow_forecast, LEADS_TO, fund_raising_request)` stores those rules directly on the transition. Its `condition` triggers when projected runway falls below the safety buffer, its `guidance` advises submitting the request early to allow for financing delivery delay, and its `pitfalls` warn against stacking a second request while one is already pending. Unlike plain tool schemas, the graph encodes prerequisites, timing, and failure guards in a form that both humans and LLMs can inspect and edit.

---

### 2. Online Inference: Generative Procedural Graph Guidance

Using the graph effectively at inference time is not as simple as retrieving a single rule or pasting the entire graph into the prompt. Flat similarity search retrieves whichever edge attribute looks closest to the query, which drops topological context: pulling advice for `submit` without seeing an incoming `check_answer` transition omits the verification step that makes `submit` safe. Stuffing the full graph $G$ into the solver prompt avoids missing edges, but bloats context and exposes irrelevant branches.

Generative Procedural Graph Guidance avoids both failure modes with a three-step pipeline (locate, extract, and generate) at each decision step $t$. Let $q$ be the user query and $\mathcal T_t = (a_1, o_1, \dots, a_{t-1}, o_{t-1})$ be the interleaved history of actions and observations up to step $t$, initialized with $a_0 = \text{Start}$ so the agent starts at $u_1 = \text{Start}$:

$$u_t = \mathrm{Match}(a_{t-1}, V)$$

$$G_t = \begin{cases} \mathcal N_h(u_t), & \text{if } u_t \neq \emptyset, \\ G, & \text{otherwise}, \end{cases}$$

$$g_t = \Psi\big(G_t, q, \mathcal T_{t-w:t}\big)$$

First, $\mathrm{Match}$ locates the agent in $G$ by matching its most recent procedure $a_{t-1}$ (such as the last tool call) to a node $u_t \in V$. Next, if a node matches, the framework extracts $\mathcal N_h(u_t)$, the directed neighborhood reachable within $h$ outgoing hops of $u_t$ ($h = 2$ in the paper). Reading a connected $h$-hop subgraph keeps both immediate actions and near-term follow-ups in view; if matching fails ($u_t = \emptyset$), it falls back to the full graph $G$. Finally, a guidance LLM $\Psi$ reads the serialized subgraph $G_t$ (its nodes, transitions, and `condition`, `guidance`, and `pitfalls` attributes) together with the query $q$ and a sliding window $\mathcal T_{t-w:t}$ of recent steps. Instead of passing the raw serialized graph to the solver, $\Psi$ condenses the local graph structure into step-specific guidance $g_t$.

That guidance $g_t$ is appended to the solver prompt alongside the query $q$ and history $\mathcal T_t$, and the solver chooses its next action $a_t$ conditioned on all three. Because $g_t$ is natural-language advice rather than a hard state-machine mask, it steers the solver toward valid transitions and verification steps while leaving it free to adapt when an edge case calls for it.

---

### 3. Offline Self-Evolution: Learning the Graph Without Touching Weights

Writing a Procedural Graph by hand works for small workflows, yet becomes tedious and error-prone in complex domains. To remove manual authoring, the paper introduces an offline closed-loop self-evolution procedure that updates graph topology and edge attributes across refinement rounds $k = 1, \dots, K$, starting from either an expert prior or a bare `Start` $\to$ `End` skeleton.

The graph stays frozen throughout every individual training or validation episode; updates occur strictly between batches. Each round $k$ starts from the last accepted checkpoint $G_{k-1}$ (a rejected candidate never becomes the base for the next round) and runs four steps:

1. During the diagnostic rollout, the solver runs with $G_{k-1}$ on a training batch $\mathcal B_k \subset \mathcal D_{\text{train}}$, producing a set of records $\mathcal E_k = \{(q_i, \mathcal T_i^{(k)}, S_i^{(k)})\}$ pairing each task query $q_i$ with its recorded action-observation trajectory $\mathcal T_i^{(k)}$ and final evaluation score $S_i^{(k)}$. High-scoring trajectories act as success examples, while low-scoring trajectories reveal failure patterns.

2. For feedback-driven mutation, an offline LLM refiner contrasts failed and successful trajectories to spot repeated error loops, missing checks, or useful multi-step shortcuts. It outputs a structured edit set $\Delta G_k$ built from two primitive operations: adding missing verification nodes or transition edges, and deleting nodes or edges that steer the agent into loops, deadlocks, or errors. Editing an edge's `condition`, `guidance`, or `pitfalls` fields uses the same interface by deleting the edge and re-adding it with revised text. Applying $\Delta G_k$ to a copy of the checkpoint yields the candidate graph $G_k^{\text{cand}} = G_{k-1} \oplus \Delta G_k$.

3. Structural verification and validation gating filter the candidate before it is committed. A structural verifier first checks node and relation types, edge endpoints, optional acyclicity (repairing cycle-closing edges when cycles are disallowed), and reachability from every node to a zero-out-degree terminal node. Malformed candidates are discarded before running expensive validation episodes. Valid candidates are evaluated on a held-out validation set $\mathcal D_{\text{val}}$:

   $$G_k = \begin{cases} G_k^{\text{cand}}, & \text{if } S_{\text{val}}(G_k^{\text{cand}}) \ge S_{\text{val}}(G_{k-1}), \\ G_{k-1}, & \text{otherwise}. \end{cases}$$

   Only candidates that match or improve held-out validation performance are committed; worse candidates are rolled back.

4. Rejection memory discourages the refiner from repeating failed edits. Whenever a candidate fails structural checks or validation gating, the framework logs the proposed edits $\Delta G_k$, candidate graph (when available), training traces, and either structural-failure diagnostics or validation score into a rejection memory $\mathcal H_{\text{rejected}}$. On the next round, the refiner uses the retained graph, the new batch's training traces, and $\mathcal H_{\text{rejected}}$ together as negative evidence when proposing the next edit set. When concatenated training traces exceed the refiner's context limit $L_{\max}$, excess tokens are dropped from the beginning of the combined log to retain the final $L_{\max}$ tokens as $\mathcal C_k$, preserving the most recent trajectory endings where failures and outcomes appear.

---

### 4. Case Study: Watching a Graph Evolve from Scratch

Figure 5 tracks how a Procedural Graph evolves from an empty `START -> END` skeleton in a long-horizon financial simulator, where an agent acts as CFO of a microfinance lender across 132 simulated months and multiple economic crises.

![Topological evolution of the CFO Procedural Graph](/assets/images/procedural_graphs/fig5_cfo_topology_evolution.png)
*Figure 5: Topological evolution of the CFO Procedural Graph from an empty `START -> END` initialization. Green nodes/edges `[+]` indicate additions and red dashed elements `[-]` indicate pruned branches. Source: Lu et al. (2026), arXiv:2609.09153.*

In Generation A, the first update round discovers the core monthly routine from scratch: check cash, calculate the cash-flow forecast, save a note, check market data, and pick a capital decision (`fund_raising_request`, `book_closing`, or `pass_action`). Generation B then inserts `[+] recall_notes` right after `Month_Start`. Paired with `save_note` after forecasting, the graph builds cross-month working memory so key runway figures survive across months.

Later updates clean up control flow around environment mechanics. Generation C prunes the passive `[-] pass_action` ("do nothing") branch and its incident edges, leaving `fund_raising_request` and `book_closing` as the remaining choices after `Decide_Capital`. Finally, Generation D uncovers a subtle simulator behavior: invoking `fund_raising_request` already advances the simulation month. Replacing the `fund_raising_request -> book_closing` edge with a direct link to `END` avoids prompting a second month-advancing action right after fundraising.

---

## Advantages and Disadvantages

Storing execution rules outside model weights changes both how an agent can adapt and what it costs to run.

### Advantages
* Unlike rigid state machines, generative guidance advises rather than dictates the next step, leaving the solver free to handle unexpected observations.
* Procedural rules live in readable triplets and edge attributes, making it straightforward to audit why an agent took an action and update behavior without fine-tuning weights.
* Starting from a minimal skeleton, offline evolution discovers working workflows on its own and can repair flawed human-written priors that initially hurt performance.
* Extracting only the $h$-hop neighborhood keeps prompts focused on immediate transitions and prerequisites instead of stuffing the entire task graph into context.
* Structural verification, held-out validation gating, and rejection memory guard against regressions on the validation split and discourage the refiner from repeating failed edits.

### Disadvantages and Open Limitations
* Calling a separate guidance LLM $\Psi$ at every decision step adds an extra LLM call per step and raises total token usage. Even when guidance shortens trajectories (which can reduce overall end-to-end latency on some tasks), total token consumption typically stays above an unguided baseline.
* Online localization depends on exact matching between the last action and node names in $V$. An unmatched or novel action forces a fallback to the full graph, temporarily losing localization. Meanwhile, the structural validator checks reachability and endpoint validity, not whether action node names still match the live tool catalog.
* Running training rollouts and held-out validation across multiple evolution rounds is compute-intensive, and small validation sets can make gating noisy on stochastic or borderline tasks.
* Contrasting successful and failed trajectories, as well as gating candidates, requires reliable task scores or rubrics during offline evolution.
* In the paper, the solver, guidance model, and refiner always use the same underlying LLM. How well a Procedural Graph evolved with one model transfers to a different solver model or tool interface remains untested.

---

## Experimental Takeaways

The authors test Procedural Graphs on seven benchmarks covering distinct agentic tasks: multi-hop search QA (HotpotQA), multi-turn instruction retention (MultiChallenge), open-ended professional work graded by expert rubrics (GDPval), embodied household planning (ALFWorld), policy-compliant tool use ($\tau$-bench), multi-turn function calling (BFCL v3), and long-horizon financial management under macroeconomic crises (EnterpriseArena). Evaluation spans four LLMs and seven baselines, ranging from unguided ReAct to episodic memory, retrieved trajectories, distilled natural-language insights, state-conditioned guidelines, induced linear workflows, and textual action rules.

Across almost every model-benchmark pair, Procedural Graphs beat unguided ReAct as well as flat memory, exemplar retrieval, distilled-insight, isolated guideline, linear-workflow, and textual action-rule baselines. Explicit transitions between consecutive steps, paired with `condition` and `pitfalls` attributes, cut ordering errors and forgotten constraints. In the financial simulator, guidance does not push all models toward the same tool-call volume either: it trims redundant state-checking loops in overly verbose models while nudging cautious models to run forecasts and request financing early before liquidity crises hit (since capital arrives with a multi-month lag). In a function-calling case study, the graph also encourages restraint, helping the agent stop cleanly after returning a requested flight quote rather than continuing into unrequested booking actions.

Figure 6 highlights two patterns across initialization strategies. On multi-hop QA (HotpotQA), evolving from a minimal `Start -> End` skeleton discovers a stronger graph with shorter trajectories than starting from an expert-written prior, a phenomenon the authors call emergent simplicity. On multi-turn instruction following (MultiChallenge), a mismatched human prior actually hurts performance compared to having no graph at all, and a single-pass offline update makes things worse. Running closed-loop evolution with validation gating repairs that broken prior in two phases, first pruning misleading edges and then restructuring the control flow, until it catches up with a graph evolved from scratch.

![Self-evolution trajectories on HotpotQA and MultiChallenge](/assets/images/procedural_graphs/fig6_self_evolution_trajectories.png)
*Figure 6: Self-evolution validation trajectories comparing evolution from a static expert prior vs. from scratch. (a) On HotpotQA, starting from scratch surpasses the expert-initialized trajectory. (b) On MultiChallenge, iterative updates with validation gating repair a flawed initial expert prior. Source: Lu et al. (2026), arXiv:2609.09153.*

Ablations show that how the graph reaches the solver matters just as much as the graph itself. Injecting the raw full graph, or even generating guidance from the full graph, can degrade performance on step-sensitive embodied tasks while ballooning token counts. Localizing to the 2-hop neighborhood around the active node and translating it with the guidance model yields the best task performance while cutting token cost sharply relative to full-graph generative guidance. Catching prerequisites early and avoiding dead-end loops reduces the number of solver steps on complex tasks. Even so, invoking the guidance model at every step keeps total token usage above unguided ReAct. Future optimizations such as reusing guidance across steps or generating it selectively could reduce that overhead.

---

## Summary

Procedural Graphs sit between free-form ReAct loops and rigid symbolic workflows. Execution logic lives outside model weights as `(procedure, relation, procedure)` triplets annotated with `condition`, `guidance`, and `pitfalls` fields, translated at runtime from the local 2-hop neighborhood around the active node. Offline self-evolution then updates the graph behind structural verification, validation gating, and rejection memory, giving LLM agents inspectable workflow guidance that improves across batches without touching model parameters.

---

### References

1. Lu, Y., Chen, Y., Wu, S., & Arık, S. Ö. (2026). *Procedural Graphs: Self-Evolving Execution Structures for LLM Agents.* arXiv:2609.09153v1 [cs.AI]. [arXiv](https://arxiv.org/abs/2609.09153) · [Local PDF](./papers/2609.09153_procedural_graphs.pdf)
2. Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2023). *ReAct: Synergizing Reasoning and Acting in Language Models.* ICLR 2023.
