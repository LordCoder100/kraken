# 🦁 Research Note: Conductive Semantic Pathways (CSP)

**Project:** Kraken  
**Date:** January 25, 2026  
**Topic:** Physics-Based Deterministic Architecture for NLP  
**Status:** Hypothesis / Experimental  

---

## 1. Abstract

Current Large Language Models (LLMs) rely on probabilistic **Attention Mechanisms** ($Q, K, V$ matrices), which are computationally expensive ($O(N^2)$) and prone to hallucinations due to their stochastic nature.

We propose a novel, deterministic architecture based on **Ohm’s Law** and **Kirchhoff's Circuit Laws**. By treating language generation as the flow of electrical current through a resistive network, we replace the abstract concept of "weights" with physical **Conductance** and **Voltage**.

---

## 2. Theoretical Framework

### 2.1. The Mapping: Transformer vs. Physics

In this model, the semantic "sense" is defined as the path of least electrical resistance. We replace standard Transformer components as follows:

| Transformer Component | Physical Equivalent | Description |
| :--- | :--- | :--- |
| **Query ($Q$)** | **Voltage ($U$)** | The intrinsic potential of a token. Unlike $Q$, which is computed dynamically, $U$ is an *a priori* property derived from the tokenizer (Part of Speech, Sentiment Charge). |
| **Key ($K$) / Norm** | **Resistance ($R$)** | The semantic impedance between two tokens. High resistance indicates low semantic/grammatical compatibility. |
| **Attention Score** | **Current ($I$)** | The flow of relevance. Calculated via **Ohm's Law**. If $R$ is high, $I \to 0$ (Attention is zero). |
| **Inference (Sampling)** | **Pathfinding ($A^*$)** | Instead of sampling probabilities (Softmax), we search for the path with minimal total resistance. |

### 2.2. Fundamental Equations

#### The Voltage Potential ($U$)
Unlike the dynamic $Q$ vector, the voltage of a token $t$ is static and pre-calculated during tokenization:

$$
U(t) = \alpha \cdot P_{pos} + \beta \cdot S_{charge}
$$

*Where:*
* $P_{pos}$: Base potential of the Part of Speech (e.g., *Noun* = 220V, *Verb* = 380V).
* $S_{charge}$: Semantic valence/polarity (+1, -1, 0).
* $\alpha, \beta$: Scaling constants.

#### The Resistance Tensor ($R$)
The resistance between a context node $A$ and a candidate node $B$ is inversely proportional to their compatibility:

$$
R_{A \to B} = \frac{1}{\text{sim}(A, B) \cdot \gamma_{grammar}}
$$

*Where:*
* $\text{sim}(A, B)$: Semantic similarity (vector dot product).
* $\gamma_{grammar}$: Grammatical coherence coefficient.
* *Note:* If $\text{sim} \to 0$, then $R \to \infty$ (Open Circuit).

#### The Current of Relevance ($I$)
Replacing the Softmax function, we determine the strength of the connection using **Ohm’s Law**:

$$
I_{A \to B} = \frac{U_A}{R_{A \to B}}
$$

> **Logic:** If $I > I_{threshold}$, the neuron "fires," and the connection is established.

---

## 3. Algorithmic Implementation: The "Least Resistance" Search

Instead of using Beam Search or Nucleus Sampling on a probability distribution, Kraken utilizes an **A* (A-Star) Pathfinding algorithm** to navigate the semantic graph.

**Objective Function:** Minimize Total Resistance ($R_{total}$).

$$
f(n) = g(n) + h(n)
$$

1.  **$g(n)$ (Actual Cost):** The accumulated resistance of the path generated so far.
    $$
    g(n) = \sum_{i=1}^{n} R_{i-1 \to i}
    $$

2.  **$h(n)$ (Heuristic):** The estimated resistance required to close the semantic "gestalt" (finish the sentence).
    * *Example:* If the current node is a high-voltage transitive verb, $h(n)$ expects a direct object (ground). If the candidate does not provide this grounding, $h(n)$ increases drastically.

### Inference Logic Flow
1.  **Input:** A sequence of tokens initiates a voltage $U_{total}$.
2.  **Propagation:** Current flows into the network of available vocabulary.
3.  **Selection:** The algorithm expands nodes where the current $I$ is highest (Resistance is lowest).
4.  **Pruning:** Paths where $R > R_{critical}$ are treated as **insulators** and discarded immediately.

---

## 4. Key Advantages

* **Computational Efficiency:** We eliminate the need to calculate $Q \times K^T$ for every token dynamically. $U$ is static; $R$ is learned/cached.
* **Hallucination Control:** In probabilistic models, even low-probability tokens have a non-zero chance of being selected ($P > 0$). In the Conductive Model, if $R$ is too high, current is physically zero. The system *cannot* select the token.
* **Explainability:** We can trace exactly why a word was chosen: *"The current was strongest because the semantic resistance was lowest (2.4 Ohms)."*

---

## 5. Conclusion

This architecture shifts the paradigm from **"What is likely?"** to **"What fits energetically?"**. By grounding NLP in the laws of thermodynamics and electricity, ScarfaceAI mimics biological neural efficiency—seeking the path of least resistance to convey information.