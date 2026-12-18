# Research direction: reciprocity, opponent shaping, and strategic reasoning in MARL

## 1. Purpose of this document

This document consolidates the research idea discussed so far and
defines a focused literature-search agenda. It is intended as a working
research note for developing a master's thesis proposal, not as a claim
that the research gap has already been conclusively established.

The central topic is the intersection of:

-   multi-agent reinforcement learning (MARL);
-   reciprocity in repeated interactions, especially Tit-for-Tat (TFT);
-   opponent modelling and adaptation to individual behavioural
    histories;
-   opponent shaping and learning-aware methods;
-   bounded rationality and level-(k)/recursive reasoning;
-   punishment, retaliation, forgiveness, reputation and partner
    selection;
-   social welfare, fairness and computational social choice.

## 2. Research motivation and original idea

The motivating example is a multiplayer game such as Mario Kart. If
another player repeatedly attacks an agent (for example, by using shells
against it), the agent may learn to treat that particular player
differently: retaliate, avoid helping them, stop cooperating, or
eventually forgive them if their behaviour changes.

The intended research is not simply to hard-code a Tit-for-Tat rule. The
broader ambition is to design or investigate an agent that learns how to
condition its behaviour towards particular opponents on their previous
behaviour and, potentially, on its estimate of their strategic
sophistication.

In general terms, the agent should learn: - whom to cooperate with; -
when and how strongly to retaliate or punish; - when to forgive and
resume cooperation; - when avoidance or partner switching is preferable
to punishment; - whether to treat different opponents differently; -
whether its response should depend on what it believes an opponent
expects or reasons about.

A useful abstract formulation is:

\[ `\pi`{=tex}*i(a_t `\mid`{=tex}s_t, h*{ij}, z_j, k_j), \]

where (s_t) is the current state, (h\_{ij}) is the interaction history
between agents (i) and (j), (z_j) is a learned representation or
estimate of opponent (j), and (k_j) represents an estimate of that
opponent's level of reasoning. This is a conceptual formulation, not a
prescribed architecture.

### Supervisor's practical guidance

The supervisor's advice, as relayed in this conversation, was that Mario
Kart is a difficult starting environment. The recommended approach is to
begin with simpler games and environments already used in the relevant
papers, and only consider a more complex game later if the research and
implementation justify it.

This is sensible for experimental control. A repeated matrix game or a
small sequential social dilemma makes it easier to isolate reciprocity,
opponent adaptation and learning dynamics before introducing complex
observations, action spaces, game mechanics and credit-assignment
problems.

## 3. Objectives of the literature search

The search should answer the following questions.

### A. Reciprocity and repeated games

1.  How is direct reciprocity formalised in repeated games and MARL?
2.  What are the strengths and limitations of TFT, Generous TFT, Grim
    Trigger, Win-Stay-Lose-Shift and longer-memory strategies?
3.  Which MARL methods learn reciprocal behaviour rather than having
    reciprocity programmed into the policy?
4.  How do learned strategies handle noise, accidental defections,
    repeated exploitation and forgiveness?

### B. Opponent modelling and opponent shaping

1.  How do agents infer another agent's policy or learning dynamics from
    interaction?
2.  How do LOLA and its successors account for the effect of one agent's
    actions on another agent's future learning?
3.  Can opponent shaping produce reciprocal cooperation, strategic
    retaliation or exploitation?
4.  What changes when the opponent's learning algorithm is unknown or
    cannot be differentiated through?

### C. Bounded rationality and level-(k) reasoning

1.  Can an agent infer whether an opponent behaves like a level-0,
    level-1, level-2 or higher-level reasoner?
2.  Can reciprocal behaviour be conditioned on an estimate of the
    opponent's reasoning level?
3.  Does the best response to a cooperative or exploitative opponent
    change depending on whether that opponent is reactive, strategically
    anticipatory, or itself modelling the agent?
4.  How can level-(k) reasoning be combined with memory of bilateral
    interaction history?

### D. Social outcomes

1.  Does reciprocity improve individual returns, collective returns, or
    both?
2.  When is costly punishment beneficial, and when is avoidance or
    partner selection better?
3.  What are the effects on fairness, inequality and social welfare?
4.  Can a policy balance self-interest with collective welfare without
    assuming that cooperation is always optimal?

### E. Experimental methodology

1.  Which simple environments permit controlled tests of reciprocity and
    opponent reasoning?
2.  Which fixed strategies and learning algorithms should be used as
    opponents?
3.  How should adaptation, retaliation, forgiveness, exploitability and
    welfare be measured?
4.  Does the learned behaviour generalise to unseen opponents, payoff
    structures and environments?

## 4. Conceptual distinctions

These concepts are related but should not be conflated.

### 4.1 Direct reciprocity

An agent conditions its behaviour towards another agent on their past
interactions. In a simple repeated Prisoner's Dilemma, TFT begins by
cooperating and then copies the opponent's previous action.

Direct reciprocity is the closest formal analogue of the Mario Kart
motivation: "you attacked me before, so I change how I behave towards
you."

### 4.2 Learned reciprocity

Instead of implementing a fixed rule such as "copy the last action", an
agent learns a mapping from interaction history to action. It might
learn to forgive an isolated defection, retaliate after repeated
defections, or stop cooperating with an opponent who repeatedly exploits
forgiveness.

### 4.3 Opponent modelling

The agent estimates an opponent's policy, behavioural type, intentions
or likely future actions. This can be based on observed actions,
rewards, trajectories or a learned latent representation.

### 4.4 Opponent shaping / learning awareness

The agent accounts for the fact that its actions can influence how
another *learning* agent updates its policy. This is different from
merely remembering an opponent's past actions. The aim can be to
influence future learning dynamics, not just to react to a fixed
behavioural history.

### 4.5 Level-(k) and recursive reasoning

A level-(k) model represents different depths of strategic reasoning. In
a stylised hierarchy, level-0 behaviour is specified by a baseline
model; level-1 best responds to level-0; level-2 best responds to
level-1; and so on. Exact definitions vary between papers.

This suggests a possible combination: - infer an opponent's behavioural
history and likely type; - estimate the opponent's reasoning level or
recursive model; - choose a reciprocal response based on both.

This is a research hypothesis to investigate, not an established result.

### 4.6 Direct versus indirect reciprocity

Direct reciprocity uses one's own interaction history with an opponent.
Indirect reciprocity uses information about an agent's behaviour towards
others, often through reputation. Reputation and partner selection
therefore extend the original bilateral Mario Kart example to
multi-agent populations.

## 5. State of the art: reciprocity and repeated games

### 5.1 Classical foundations

Axelrod and Hamilton's work on the evolution of cooperation is a
foundational account of direct reciprocity and the repeated Prisoner's
Dilemma. TFT became influential because it is initially cooperative,
retaliates against defection, and can return to cooperation when the
opponent does.

However, TFT is a hand-designed strategy, not an RL algorithm. It can
also be brittle: noise or a single misunderstanding may trigger
retaliation cycles. Generous TFT and other forgiving strategies address
some of these issues.

Important strategy families for baselines include: - All-Cooperate and
All-Defect; - Tit-for-Tat; - Generous Tit-for-Tat; - Tit-for-Two-Tats; -
Grim Trigger / Hold-a-Grudge; - Win-Stay-Lose-Shift (Pavlov); - random
or stochastic policies; - longer-memory and adaptive reciprocity
strategies.

### 5.2 MARL and the emergence of reciprocity

**Foerster et al. (2018), LOLA**, is a central reference. The paper
reports that two LOLA agents can develop TFT-like cooperation in the
Iterated Prisoner's Dilemma, while independent learners do not show the
same result in the reported setting. LOLA explicitly accounts for how an
agent's policy affects the anticipated learning update of its opponent.

**Zhao et al. (2022), POLA**, is especially relevant. It reinterprets
LOLA through a proximal-operator perspective to address sensitivity to
policy parameterisation. Its experiments in partially competitive
environments report more reliable reciprocity-based cooperation than
LOLA, including settings with function approximation and opponent
modelling.

**Su et al. (published online 2025; issue dated 2026)** use MARL to
explore finite-memory strategies in iterated and evolutionary games.
They report a memory-two bilateral reciprocity strategy and evaluate it
against established strategies and in populations. This is a
particularly important recent paper: it means that the broad claim "MARL
has not been used to discover reciprocal strategies" would be incorrect.
A more distinctive thesis would need to focus on a different setting or
capability, such as opponent-specific histories in sequential
environments, inferred reasoning levels, or richer actions than binary
cooperate/defect.

### 5.3 Reciprocity in more complex MARL environments

The paper **Emergent cooperation from mutual acknowledgment exchange in
multi-agent reinforcement learning** (2024) proposes Mutual
Acknowledgment Token Exchange (MATE), a decentralised
peer-incentivisation mechanism. It evaluates the approach in three
social-dilemma domains and reports increased cooperation. It is relevant
to reciprocal incentives and decentralised interaction, although it is
not the same as learning a TFT-like response to an individual opponent's
past actions.

A key limitation when moving from matrix games to complex environments
is that "cooperate" and "defect" may not be explicit actions. In a
sequential social dilemma, an agent's actions may have delayed, indirect
or ambiguous effects on another agent. The research must therefore
define what counts as harmful, helpful, cooperative or exploitative
behaviour, or learn those distinctions from outcomes.

## 6. State of the art: opponent shaping and learning-aware methods

The following methods should be included in the literature review. Their
common theme is that agents' learning processes interact, but their
objectives and technical assumptions differ.

### LOLA --- Learning with Opponent-Learning Awareness

Foerster et al. (2018). LOLA adds a term to the learning update that
accounts for how an agent's policy affects an opponent's anticipated
parameter update. In the Iterated Prisoner's Dilemma, the authors report
the emergence of TFT-like cooperation between LOLA agents. It is a key
bridge between learning dynamics and reciprocity.

### SOS --- Stable Opponent Shaping

Letcher et al. (2019). SOS combines opponent shaping with a more stable
update, interpolating between LOLA and LookAhead. The motivation is that
LOLA can exhibit undesirable or unstable learning behaviour. SOS is
primarily about stability and convergence properties of differentiable
games, not a standalone reciprocity rule.

### HOLA --- Higher-Order LOLA

Willi et al. (2022) analyse consistency in opponent shaping. HOLA
addresses the inconsistency of modelling other agents as naive learners
when the agents themselves use opponent-aware updates. The paper
establishes that HOLA solves this inconsistency problem if it converges.
It is important for reasoning about mutually learning, opponent-aware
agents.

### COLA --- Consistent Learning with Opponent-Learning Awareness

Willi et al. (2022). COLA learns update functions that are consistent
under mutual opponent shaping, using no more than second-order
derivatives. The authors report prosocial solutions in general-sum games
and convergence across a wider range of learning rates than HOLA and
LOLA in their experiments. HOLA and COLA are presented in the same
paper; they are related but distinct contributions.

### POLA --- Proximal Learning with Opponent-Learning Awareness

Zhao et al. (2022). POLA formulates LOLA as an approximation to a
proximal operator and derives a parameterisation-invariant update under
the stated uniqueness condition. The paper specifically reports more
reliable reciprocity-based cooperation than LOLA in partially
competitive environments with function approximation and opponent
modelling. This makes POLA one of the most directly relevant papers for
the proposed topic.

### Model-Free Opponent Shaping (M-FOS)

Lu et al. (2022). M-FOS formulates opponent shaping as a meta-game: each
meta-step corresponds to an episode of the underlying game, and a
meta-policy selects updated policies for subsequent episodes. It uses
model-free optimisation rather than requiring explicit differentiation
through an opponent's learning algorithm. The authors demonstrate
long-horizon opponent shaping, including results in the Iterated
Prisoner's Dilemma. M-FOS is relevant when the research question
concerns influencing an opponent's learning over multiple episodes,
rather than only reacting to observed behaviour.

### Meta-Value Learning (MeVa)

Cooijmans, Aghajohari and Courville (2023 preprint). MeVa proposes a
meta-value: a discounted sum of returns over future optimisation
iterates. It applies a Q-learning-style method to the meta-game of
learning dynamics and aims to account for long-term prospects of joint
policies. It is relevant to long-horizon learning awareness, but should
not be described as a direct reciprocity or TFT algorithm.

## 7. State of the art: level-(k) and recursive reasoning in MARL

**Wen et al. (2019), Probabilistic Recursive Reasoning for Multi-Agent
Reinforcement Learning (PR2)**, is a key reference. PR2 introduces
recursive reasoning beginning at level 1. Agents model opponents'
conditional policies, form best responses and improve their own
policies. The paper evaluates PR2 in matrix and differential games. It
is relevant to reasoning about how opponents react to the agent's future
behaviour.

**Wen et al. (2020), Generalized Recursive Reasoning (GR2)**, extends
this direction by modelling bounded rationality through generalised
recursive reasoning. It is relevant to a framework in which agents have
different levels of strategic sophistication.

**Ma et al. (2022), Recursive Reasoning Graph for Multi-Agent
Reinforcement Learning**, is another relevant approach to representing
recursive reasoning in MARL.

The connection to reciprocity is conceptually strong but should be
stated carefully: - reciprocity asks how past behaviour towards me
should influence my behaviour towards you; - level-(k) reasoning asks
what you will do given what you believe I will do, and potentially what
I believe you believe; - opponent shaping asks how my actions can
influence your learning updates.

A possible research question is whether an agent's reciprocal response
should depend not only on an opponent's past behaviour, but also on the
opponent's inferred level of strategic reasoning. The literature search
should verify how much of this combination has already been studied
before claiming novelty.

## 8. Social dilemmas, welfare and social choice

The social-choice connection needs careful framing. Computational social
choice traditionally studies collective decisions and preference
aggregation; reciprocity and repeated-game cooperation are more directly
rooted in game theory and evolutionary dynamics. The strongest bridge
may be through social welfare, fairness, distribution of rewards,
punishment and partner selection.

Relevant questions include: - Does retaliation improve the agent's own
return while reducing total welfare? - Can costly punishment deter
exploitation and improve later cooperation? - When is avoidance or
partner switching better than retaliation? - Does the policy create
unequal treatment of opponents, and is that justified by behavioural
evidence? - How should individual reward be traded off against
utilitarian or egalitarian welfare?

Useful foundations include sequential social dilemmas, fairness in
decentralised MARL, and work comparing egoistic, utilitarian and
egalitarian objectives.

## 9. Environments and experimental strategy

Following the supervisor's advice, start with simple, well-studied
environments rather than Mario Kart.

### Stage 1: repeated matrix games

Start with the Iterated Prisoner's Dilemma (IPD), repeated matrix games,
and possibly matching-pennies or other small general-sum games. These
provide: - explicit cooperate/defect actions; - controlled payoff
matrices; - known baselines such as TFT and Grim Trigger; - simple
opponent populations; - transparent analysis of learning dynamics.

This is the best place to test whether an algorithm actually learns
reciprocity and whether level-(k) reasoning changes its behaviour.

### Stage 2: sequential social dilemmas

Move to environments such as those studied by Leibo et al. and the
Melting Pot benchmark. These introduce temporally extended actions,
resource collection, conflict and cooperation, making the social
interaction less artificially binary.

### Stage 3: more complex multiplayer games

Only after the mechanism works in simpler settings should a more complex
game such as Mario Kart be considered. It introduces substantially more
engineering and experimental confounds: large observation/action spaces,
stochastic items, spatial interactions, multiple opponents, attribution
of harm, and potentially ambiguous intent.

### Candidate benchmark sources

-   Sequential Social Dilemmas (Leibo et al., 2017): foundational
    environments such as Harvest and Cleanup.
-   Melting Pot (Leibo et al., 2021): a benchmark suite for evaluating
    social behaviours across diverse multi-agent scenarios.
-   OpenSpiel (Lanctot et al., 2019): a framework containing many game
    types, including repeated and general-sum games.
-   Iterated Prisoner's Dilemma: simplest controlled environment for
    reciprocity baselines.

## 10. Candidate research formulation

A working title could be:

**Learning Opponent-Specific Reciprocity and Strategic Responses in
Multi-Agent Reinforcement Learning**

A possible central research question:

> Can a MARL agent learn opponent-specific cooperation, retaliation and
> forgiveness from interaction histories, and can modelling an
> opponent's bounded strategic reasoning improve those decisions?

Potential sub-questions: 1. Does learned history-conditioned behaviour
outperform fixed TFT and other reciprocal baselines? 2. Does opponent
shaping (e.g. LOLA/POLA or M-FOS) produce different reciprocal dynamics
from ordinary opponent modelling? 3. Does estimating an opponent's level
of reasoning improve adaptation? 4. How do retaliation, forgiveness and
partner selection affect individual reward and social welfare? 5. Does
the learned policy generalise to unseen opponents and more complex
sequential social dilemmas?

A conceptual model is:

\[ h\_{ij}\^{t} = `\text{interaction history between }`{=tex} i
`\text{ and }`{=tex} j \]

\[ z_j\^t = f\_`\phi`{=tex}(h\_{ij}\^{t}, `\text{observations}`{=tex})
\]

\[ `\hat{k}`{=tex}*j\^t = g*`\psi`{=tex}(h\_{ij}\^{t},
`\text{opponent behaviour}`{=tex}) \]

\[ a_i\^t `\sim`{=tex}`\pi`{=tex}\_`\theta`{=tex}(a
`\mid`{=tex}s_i^t,z_j^t,`\hat{k}`{=tex}\_j\^t). \]

This is only one possible architecture. A thesis could instead compare
separate approaches: history-conditioned opponent modelling, recursive
reasoning, and opponent shaping.

## 11. Experimental design and baselines

A controlled initial experiment could use a population containing: -
Always Cooperate; - Always Defect; - Random; - TFT; - Generous TFT; -
Grim Trigger; - Win-Stay-Lose-Shift; - learned RL opponents; -
LOLA/POLA-style learning opponents, where implementation permits.

Compare: 1. a memoryless MARL baseline; 2. fixed TFT and other
hand-designed strategies; 3. a history-conditioned opponent model; 4. a
level-(k)/recursive-reasoning model; 5. an opponent-shaping method; 6. a
proposed combined method, if feasible.

Potential metrics: - individual return and average population return; -
cooperation and defection rates; - retaliation frequency and cost; -
forgiveness and recovery after defection; - adaptation speed; -
performance against unseen opponents; - exploitability; - reward
inequality and social welfare; - robustness to action noise and partial
observability.

The experiment should distinguish punishment from ordinary
non-cooperation. Punishment means taking an action that imposes a cost
on the opponent, potentially at a cost to oneself. Avoidance and partner
selection are different responses and should be measured separately.

## 12. Caution about the research gap

The literature already contains: - MARL methods that produce TFT-like
cooperation (LOLA); - methods designed to improve reciprocity-based
cooperation (POLA); - methods that learn finite-memory reciprocal
strategies in repeated games (Su et al., 2025/2026); - opponent
modelling and recursive reasoning (PR2/GR2); - opponent shaping and
long-horizon learning-aware methods (SOS, HOLA, COLA, M-FOS, MeVa); -
MARL work on cooperation, punishment and social dilemmas.

Therefore, do not claim that MARL has never learned reciprocity, that no
one has combined RL with TFT, or that opponent shaping is the same as
reciprocal punishment.

A defensible gap may lie in a carefully specified combination:
**opponent-specific reciprocity based on rich interaction histories,
with explicit modelling of bounded strategic reasoning, evaluated in
sequential social dilemmas and measured in terms of both individual and
collective outcomes.** This is a candidate gap, not yet a verified
novelty claim. A more systematic search and comparison of the closest
papers is required.

## 13. Selected bibliography

The links below point to publisher proceedings, journal pages or
author-hosted preprints where available. Bibliographic details should be
checked against the final publisher record before submission.

### Reciprocity and repeated games

1.  Axelrod, R. & Hamilton, W. D. (1981). The evolution of cooperation.
    *Science*, 211(4489), 1390--1396.
    https://doi.org/10.1126/science.7466396
2.  Axelrod, R. (1984). *The Evolution of Cooperation*. Basic Books.
3.  Nowak, M. A. (2006). Five rules for the evolution of cooperation.
    *Science*, 314(5805), 1560--1563.
    https://doi.org/10.1126/science.1133755
4.  Sandholm, T. W. & Crites, R. H. (1995). Multiagent reinforcement
    learning in the iterated prisoner's dilemma. *BioSystems*, 37(1--2),
    147--166. https://doi.org/10.1016/0303-2647(95)01551-5
5.  Su, Q. et al. (online 2025; *Nature Communications* volume 17,
    2026). A multi-agent reinforcement learning framework for exploring
    dominant strategies in iterated and evolutionary games.
    https://doi.org/10.1038/s41467-025-67178-6

### Opponent shaping and learning awareness

6.  Foerster, J. et al. (2018). Learning with Opponent-Learning
    Awareness. *AAMAS 2018*. https://arxiv.org/abs/1709.04326
7.  Letcher, A. et al. (2019). Stable Opponent Shaping in Differentiable
    Games. *ICLR 2019*. https://arxiv.org/abs/1811.08469
8.  Willi, T., Letcher, A. H., Treutlein, J. & Foerster, J. (2022).
    COLA: Consistent Learning with Opponent-Learning Awareness. *ICML
    2022*, PMLR 162, 23804--23831.
    https://proceedings.mlr.press/v162/willi22a.html
9.  Zhao, S., Lu, C., Grosse, R. B. & Foerster, J. (2022). Proximal
    Learning With Opponent-Learning Awareness. *NeurIPS 2022*.
    https://papers.neurips.cc/paper_files/paper/2022/hash/a882dab38011264d2ca8dba3cca9faf1-Abstract-Conference.html
10. Lu, C., Willi, T., Schroeder de Witt, C. A. & Foerster, J. (2022).
    Model-Free Opponent Shaping. *ICML 2022*, PMLR 162, 14398--14411.
    https://proceedings.mlr.press/v162/lu22d.html
11. Cooijmans, T., Aghajohari, M. & Courville, A. (2023). Meta-Value
    Learning: A General Framework for Learning with Learning Awareness.
    https://arxiv.org/abs/2307.08863

### Recursive reasoning and bounded rationality

12. Wen, Y. et al. (2019). Probabilistic Recursive Reasoning for
    Multi-Agent Reinforcement Learning. *ICLR 2019*.
    https://arxiv.org/abs/1901.09207
13. Wen, Y. et al. (2020). Modelling Bounded Rationality in Multi-Agent
    Interactions by Generalized Recursive Reasoning. *IJCAI 2020*.
    https://www.ijcai.org/Proceedings/2020/58
14. Ma, Y. et al. (2022). Recursive Reasoning Graph for Multi-Agent
    Reinforcement Learning. *AAAI 2022*.
    https://ojs.aaai.org/index.php/AAAI/article/view/20733

### Social dilemmas, cooperation and benchmarks

15. Leibo, J. Z. et al. (2017). Multi-agent Reinforcement Learning in
    Sequential Social Dilemmas. https://arxiv.org/abs/1702.03037
16. Jaques, N. et al. (2019). Social Influence as Intrinsic Motivation
    for Multi-Agent Deep Reinforcement Learning. *ICML 2019*, PMLR 97,
    3040--3049. https://proceedings.mlr.press/v97/jaques19a.html
17. Leibo, J. Z. et al. (2021). Scalable Evaluation of Multi-Agent
    Reinforcement Learning with Melting Pot. *ICML 2021*, PMLR 139,
    6187--6199. https://proceedings.mlr.press/v139/leibo21a.html
18. Lanctot, M. et al. (2019). OpenSpiel: A Framework for Reinforcement
    Learning in Games. https://arxiv.org/abs/1908.09453
19. Emergent cooperation from mutual acknowledgment exchange in
    multi-agent reinforcement learning (2024). *Autonomous Agents and
    Multi-Agent Systems*, 38, 34.
    https://doi.org/10.1007/s10458-024-09666-5

### Social welfare and computational social choice

20. Endriss, U. (2014). Social Choice Theory as a Foundation for
    Multiagent Systems. https://eprints.illc.uva.nl/id/eprint/505/
21. Brandt, F., Conitzer, V., Endriss, U., Lang, J. & Procaccia, A. D.
    (eds.) (2016). *Handbook of Computational Social Choice*. Cambridge
    University Press. https://doi.org/10.1017/CBO9781107446984
22. Zimmer, M. et al. (2021). Learning Fair Policies in Decentralized
    Cooperative Multi-Agent Reinforcement Learning. *ICML 2021*, PMLR
    139, 12967--12978. https://proceedings.mlr.press/v139/zimmer21a.html

------------------------------------------------------------------------

## 14. Recommended reading order

For an efficient first pass: 1. Axelrod & Hamilton (1981) --- why
reciprocity can sustain cooperation. 2. Sandholm & Crites (1995) ---
early RL in the Iterated Prisoner's Dilemma. 3. Foerster et al. (2018)
--- LOLA and emergent TFT-like cooperation. 4. Wen et al. (2019) ---
recursive reasoning / level-1 reasoning in MARL. 5. Letcher et
al. (2019) --- SOS and stability of opponent shaping. 6. Zhao et
al. (2022) --- POLA and reciprocity-based cooperation. 7. Lu et
al. (2022) --- model-free, longer-horizon opponent shaping. 8. Willi et
al. (2022) --- HOLA and COLA. 9. Cooijmans et al. (2023) --- meta-value
learning. 10. Su et al. (2025/2026) --- recent MARL discovery of
finite-memory reciprocity. 11. Leibo et al. (2017) and Melting Pot
(2021) --- moving from matrix games to sequential social dilemmas.

The immediate practical recommendation is to reproduce or establish a
strong baseline in the Iterated Prisoner's Dilemma before moving to
sequential social dilemmas. This follows the supervisor's advice to
avoid beginning with Mario Kart and makes the proposed social mechanisms
much easier to isolate.
