# You, Ji, Yang & Liu (2022) — read visually from the ORCA PDF (6 pages), 2026-11-21
PDF now on disk (user downloaded it): /Users/heejay/Downloads/Ji Z - From human-human collaboration to human-robot ....pdf
(copy + text: scratchpad/papers/hrc_pdf/paper.pdf, plain.txt, layout.txt; equations are garbled in the text — render the page with pdftoppm to read them)

"From human-human collaboration to human-robot collaboration: automated generation of assembly task knowledge model"
Yingchao You, Ze Ji, Xintong Yang, Ying Liu. School of Engineering, Cardiff University.
27th Int. Conf. on Automation & Computing (ICAC 2022), Univ. of the West of England, Bristol, 1–3 Sept 2022. DOI 10.1109/ICAC55051.2022.9911131.

## Abstract (paraphrase)
Task knowledge (task graphs, robot skill libraries) is needed for robots to proactively do collaborative assembly with a human, but is usually defined by hand by experts. Unlike LfD from a single agent, they build task knowledge models from DUAL-human demonstrations in the real environment: (1) track and segment video demos into sequences of action primitives; (2) a graph-based algorithm extracts task structure from action sequences, outputting task graphs; (3) action primitives plus interaction information between agents (temporal constraints) are modelled into a structured semantic model. Validated on an IKEA table assembly.
Keywords: HRC; learning from demonstration; assembly; human-centric manufacturing.

## Fig. 1 (system, five steps)
1 Demonstration (two people at a table) -> 2 Action segmentation (colour bars: idle, grasp, move, handover, idle / idle, handover, idle) -> 3 Task graph modelling (tree of boxes) -> 4 Semantic modelling of action primitives (coloured nodes) -> 5 HRC planning & execution (person + KUKA arm).

## I. Introduction
- Task-level planners for HRC need prior knowledge (task graph models, grounding skills); usually pre-programmed by experts [3]; manual specification is time-consuming, not user friendly.
- Proposes: segment+interpret primitive actions from video, construct task graph, build semantic model of primitives as robot skill library, transfer to enable HRC "based only on demonstrations of human-human collaboration".
- LfD: assembly demo is structured; two-step solution [5],[6]: segment demo into primitives with heuristic rules based on human knowledge, then represent with structured graph models. They adapt this with a vision-based parser tracking demonstrators and objects, defining heuristic rules to segment, and extracting task knowledge models.
- Task graph: and/or graph [7] widely used hierarchical model. [8] (Cheng et al.) generates and/or graphs automatically by recognizing sequential and independent relationships, but assumes "the sequential actions are not interrupted by parallel actions during the demonstration" — not always true, because parallel actions are independent so sequential actions may be interrupted by them. They propose an algorithm that models the task structure as a DIRECTED GRAPH by identifying action–action relationships; the directed graph is easily transformed into an and/or graph.
- Dual agents: interactive actions like handover; "action pair" describes interactive actions; temporal constraints of an action pair analysed; primitives + interdependencies stored in a semantic model with query and reasoning interfaces.
- Contributions: (1) vision-based parser that segments human-human demos in real time into action primitives without prior training; (2) algorithm to automatically extract task structure and generate task graphs from action sequences; (3) semantic model as a library of learned skills with interfaces for task planning in HRC; (4) experiment: IKEA table assembled by two people collaboratively; "Through observation, a Kuka iiwa LBR robot could learn to collaborate with a human in the task."

## II. Related work
Knowledge engineering in HRC: experience acquisition, knowledge interpretation, constraints analysis, modelling of task knowledge (output = task model). Acquisition: manual specification [8],[9], interactive learning, LfD. Mohseni-Kabir et al. [10]: interactive learning where a human teaches a robot hierarchical task models through demonstrations. Knowledge interpretation: ontology-based parsing in VR [11] recognising take, reach etc. (VR engine provides state info). Here: vision-based parser in the real world. Hierarchical task model = interpreting relationships of primitives; Hayes & Scassellati [2]: transformation from task graph to hierarchical task model; Cheng et al. [8] sequential/parallel task model. [12] semantic info transformed into ontology-based model, KnowRob [13], interfaces for querying/reasoning.

## III. System
Five steps (Fig. 1). Demos in a real lab; two demonstrators in a "master-slave way": one is the principal operator, the other the assistant. Ultimate goal: robot learns to act as an assistant to humans.

### A. Vision-based parser (Fig. 2)
- Skeleton model of demonstrators + simplified model of objects from visual + depth info -> 3D positions -> kinematic info of humans and objects -> human poses/statuses recognized in real time.
- Fig. 2: hand near a table leg (AprilTags on leg ends); skeleton tracked, table leg abstracted as a line segment; wrist velocity detected and hand–leg distance computed. Example status table: Velocity 0.2 m/s, Distance 0.05 m.
- Human poses each frame -> 3D skeleton (OpenPose [14]) with cartesian coords of key points. Objects marked by AprilTag [15].
- Hand speed: v_{t_i} ≈ dis(w_{t_i}, w_{t_j}) · fps / (t_i − t_j); w_t = cartesian coords of the wrist ("waist" typo) at time t; fps frame rate; dis() distance.
- Objects abstracted into basic geometric elements (line segments, flat surfaces); table leg (cuboid) -> line segment l_{p1,p2} between endpoints p1,p2. Hand–leg distance: d_t = min(dis(l_{p1,p2}, h_t)), h = key points of hand at time t.
- Segmentation adapted/extended from [6] (Ramirez-Amaro et al.): knowledge-based, intuitive physical knowledge. Two steps: (1) define state variables; (2) classify actions with rules.

TABLE I — state variables (sv):
| sv | type | example | description |
| handmoving(h) | boolean | handmoving(h1_lefthand) = true | velocity of moving hand above 0.15 m/s |
| inhand(h) | objects | inhand(h1_lefthand) = leg1 | finger of the hand attached around an object and finger–hand distance < 5 cm |
| hand2hand(h1,h2) | boolean | hand2hand(h1_lefthand, h2_righthand) = true | distance between hand1 and hand2 < 15 cm, and at least one of the hands has an object in hand |
| intouch(o1,o2) | boolean | intouch(leg1, table) = true | min distance between object1 and object2 < 3 cm |
Hand state vars: handmoving, inhand, hand2hand (hand2hand extended to monitor interaction between agents). Environment: intouch (interaction of objects).

ACTION CLASSIFICATION RULES (T true, F false, – doesn't matter; l = to-be-assembled objects (table legs), f = experimental platform, b = to-be-assembled object tabletop):
| sv \ action | idle | grasp | move | handover | screw | hold |
| handmoving(h) | – | F | T | – | – | F |
| inhand(h) | ∅ | ¬∅ | ¬∅ | ¬∅ | ¬∅ | b |
| hand2hand(h1,h2) | F | F | F | T | F | F |
| intouch(l,f) | – | T | F | – | F | – |
| intouch(l,b) | – | – | F | – | T | – |
Reading: idle = nothing in hand. grasp = holding a leg, hand still, leg still on platform. move = hand moving with leg, leg touching neither platform nor tabletop. handover = hands within 15 cm with an object. screw = leg in hand touching the tabletop, off platform. hold = hand still holding the tabletop.
- Handover: starts when two agents' hands approach each other and one hand grasps an object; finishes when object passed and hands gradually far apart. Segmentation points set when action status changes.

### B. Automated task graph construction
- Action sequences Ξ = [ξ1 ... ξn], n demonstrations. ξ_i = [a^i_1 ... a^i_{m_i}], m_i action units; a = [motion, objects], e.g. [move, table leg1]. Actions across demos usually the same, sequence varies. Remove unrelated actions such as idle.
- Task graph g = [n, e]: nodes = primitives, edges = transitions. Easy to transform into hierarchical task model.
- Five relationships: pre-order, post-order, independent, immediate predecessor action (IPA), immediate successor action (ISA).
- Primitive relationship matrix (PRM) A = [α_{a_i a_j}] (n x n).
  - α = 1: a_j is the PREORDER action of a_i (a_j must finish before a_i starts; a_j's consequence required). Preorder set of a_i is Φ_i. a_j is pre-order of a_i if a_j occurs before a_i in ALL sequences.
  - α = −1: post-order (inverse).
  - α = 0: independent (any order) — neither pre nor post.
  - ISA: a_i is ISA of a_j if a_i occurs directly after a_j: ∃i ∈ (1,n), Φ_i = Φ_j + a_j.
  - IPA: inverse of ISA.
- Algorithm 1 (task graph generation): input Ξ; output graph. 1 init graph, A, headnodeSet, endnodeSet. 2 A = generationPRM(Ξ). 3 initAction = findInitAction(A) [initial nodes: Φ_i = ∅]. 4 headnodeSet = initAction. 5–19 while: for each a1 in headnodeSet: actions = findFollowupAction(a1) [by ISA rule]; endnodeSet append; for each a2: graph.addEdge(a1,a2). If endnodeSet empty: break; else headnodeSet = endnodeSet; endnodeSet.clear.

### C. Structured, semantic model (Fig. 3 ontology)
- Stores: (1) properties of action primitives; (2) manipulated object info; (3) action constraints of the interaction between demonstrators.
- Fig. 3 nodes: action, motion, object, trajectory, mainAction, assistiveAction, Thing. Edges: action -has_for_motion-> motion; action -has_for_object-> object; action -has_for_trajectory-> trajectory; action -has_for_assistiveAction-> action (self loop); mainAction, assistiveAction subclasses (dashed) of action; everything -> Thing.
- 1) Constraint analysis: primitives categorised into main actions a_m (principal operator) and assistive actions a_a (assistant). Cooperative action pair p = [a_m, a_a]: if a_m and a_a work on an object physically interactively. Actions in p may be a sequence.
  - Execution time interval [t^l, t^r] (t^l begin, t^r end). Two temporal constraints, CHECKED AGAINST THE PDF:
    (1) PRIOR: "The assistive action should be done before the main action." Printed formula: t^l_{a_a} < t^r_{a_a} ≤ t^r_{a_m}. (As printed it only says the assist ends no later than the main action ends — weaker than the prose. On screen: show timing bars, not this formula, or show it labelled "as printed".)
    (2) MEANTIME: "The assistive action should be done during the execution of the main action." Printed: t^l_{a_a} ≤ t^r_{a_m} < t^r_{a_m} ≤ t^r_{a_a} — a typo (t^r_{a_m} < t^r_{a_m} is impossible). Intended: t^l_{a_a} ≤ t^l_{a_m} < t^r_{a_m} ≤ t^r_{a_a} (assist interval contains the main one).
- 2) Semantic model: action properties motion, object, trajectory; motion classified into mainAction and assistiveAction; contains action pairs that contain the joint action of human and robot; during HRC execution, the semantic model controls the robot to do joint action with humans based on observation. Records primitives + constraints; query & reasoning interfaces; robot skill library.

## IV. Experiment
- IKEA LACK table: tabletop + four legs; simplified to only TWO legs screwed (other two repetitive). Objects on a platform. Two participants on opposite sides. Main operator stands near the tabletop, far from legs -> assistant hands over legs to the main operator; assistant also holds tabletop to keep it stable while main operator screws legs. All read the instructions. 4 individuals participated. 18 demonstrations recorded and interpreted. Intel RealSense D435 camera.
- A. Segmentation performance (Fig. 4: two examples; colours idle red, grasp light green, move green, handover grey, screw gold, hold cyan). Example 1 labelled "main operator: participant 1, assistant participant 2"; Example 2 "participant 3 / participant 4". In the bars, P1 and P3 do grasp->move->handover leg, then hold tabletop; P2 and P4 do handover->move->screw leg. (NB: by the text's roles, the person who hands over and holds is the assistant — the figure's labels look swapped. Don't name participant numbers in the video.) Primitives mostly the same across demonstrators, some differences in duration and order (Example 1 does Leg1 first then Leg2; Example 2 does Leg2 first then Leg1).
- Ground truth: play back videos, manually label every frame; mismatch = incorrect. Recognition accuracy over all 18 demonstrations = 91%. Main failure reason: misestimation of visual tracking, e.g. hands blocked by objects (legs) -> inaccurate key-point positions.
- B. Task graph generation: input only needs the action sequences of TWO demonstrations (Fig. 4). Idle removed; Algorithm 1 -> Fig. 5a: Begin -> {Handover Leg1 -> Move Leg1 -> Screw Leg1} and {Handover Leg2 -> Move Leg2 -> Screw Leg2} -> Termination. Using [2] -> hierarchical model Fig. 5b: "Assembly a table" (⊥ = independent children) -> Leg 1, Leg 2; each -> Handover, Move, Screw (dashed arrow = ordered).
- Number of demos to completely generate a task graph: task with q levels, level p has i_p independent nodes with c_{i_p} children; max(c_{i_p}) = number of children of the node with most children at level p. Required demos = ∏_p^q max(c_{i_p}). Time complexity O(m^2 n^2), m = number of demonstrations, n = number of action primitives.
- C. Semantic model queries:
  - Search for an action primitive (needs motion name + object name), result:
    action: (name: 'hold_table_top', type: 'assistive action'); motion: [name: 'hold']; object: [name: 'table_top']; trajectory: [list]
  - Search for the assistant action given the main operator's action (rules of assistive action), query for 'screw_table_leg1':
    action: (name: 'screw_table_leg1', type: 'main action'); motion: [name: 'screw']; object: [name: 'table_leg1']; trajectory: [list]; assistiveType: [type: 'meantime']; assistiveAction: [action: 'hold_table_top']
- D. Assembly task execution: KUKA iiwa LBR robot. Task-graph-based action planner of [3] (Stramandinoli et al. 2019, affordance-based planner for concurrent HRC assembly). Modified by replacing the Bayesian model with the semantic model for querying the assistive action. Fig. 6: robot assisting a person assembling an IKEA table (4 frames). Experimental video attached to the paper.

## V. Conclusion
Preparing knowledge models for symbolic planners in HRC is time-consuming, user-unfriendly. System: visual demo interpretation, task graph modelling, semantic model generation. Parser accuracy 91%. Task graph model generated from only two demonstrations with acceptable complexity O(m^2 n^2). Semantic model tested in a real-world IKEA assembly.
Acknowledgment: You and Yang funded by the Chinese Scholarship Council.

## Things a careful reader notices (my observations)
- Small scale: 4 people, 18 demos, one task, two legs. Accuracy 91% frame-level, single number, no per-class breakdown.
- Thresholds (0.15 m/s, 5 cm, 15 cm, 3 cm) are hand-set heuristics.
- Preorder rule "a_j before a_i in ALL sequences" means unseen orderings can create false dependencies; hence the ∏ max(children) demo-count formula (need enough demos to see each ordering).
- Robot execution is shown qualitatively (Fig. 6, video); no quantitative HRC results.
- Fig. 4 role labels appear swapped relative to the text.
