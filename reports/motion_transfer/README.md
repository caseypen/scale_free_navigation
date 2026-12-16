# When does a braking field help a learned navigator?

**Simulation and manuscript audit · 16 December 2026 · 35,386 new episodes**

These results are now incorporated into the [revised English manuscript](../simulation_study/sr_next/manuscript/MANUSCRIPT_DRAFT_EN.pdf). References below to the earlier draft describe the pre-revision analysis. The [prospective hardware checklist](../simulation_study/sr_next/manuscript/HARDWARE_TODO_ZH.md) describes the next study.

The earlier draft makes its strongest case on tracked IR-SIM turns. I would center a revision on a more specific question. **When obstacles can be hidden, what should the neural policy infer from a clearance estimate, and what should the controller check directly?** The new experiments show that a channel useful for a standalone policy can hurt the hybrid under partial visibility. On 216 fresh IR-SIM turns with simulator-labeled visible velocities, removing the neural braking input raised success from 49.54% to 88.73%. A startup speed limit alone brought the full model to 89.20%. That control belongs in the main figure.

[Figure PDF](timing.pdf) · [Transfer overview](transfer.pdf) · [Rates and per-fit results](conditions.csv) · [Paired contrasts](contrasts.csv) · [Prediction scores](scaling.csv) · [Interactions and checks](diagnostics.json) · [Episode archive](episodes.zip) · [Reproduction](REPRODUCE.md)

## 1. The main result changes with sensing and planning

The current DCSVF-VFG policy proposes an action sequence (System 1). The hybrid checks the proposal and can invoke guided MPPI (System 2). The field’s **F₂** input predicts clearance after a candidate motion followed by braking under a constant-velocity obstacle model. In every hybrid ablation, the controller still evaluates the full field. We retrained the network with the F₂ input held at zero and exported a zero-weight slice in its first convolution. This intervention changes learned representations, proposals and their use in planning. It does not establish what would happen if the controller lost its braking checks.

On the first 216 IR-SIM turn layouts with visible hits and simulator-supplied velocities, deleting F₂ reduced standalone success from **19.75% to 7.25%**. With the hybrid, the same deletion increased success from **45.22% to 87.35%**, a paired gain of 42.13 percentage points [33.95, 50.77]. Removing the instantaneous barrier-margin input F₁ instead produced 47.22%. The old [student experiment](../simulation_study/FINISHING_REPORT_ZH.md) and the draft’s [figure generator](../../examples/analyze_sr_next.py#L532) report a much larger standalone F₂ effect for an earlier training recipe and endpoint. Those values cannot establish necessity in this hybrid.

### Independent layout replication and extensions

We reused all three matched training seeds on 216 further turn layouts after seeing the first result. The three velocity-bearing turn conditions were the replication. The zero-velocity condition, fast cut-ins and timing controls were exploratory follow-ups on the second set of seeds. All differences below are **without neural F₂ minus full**, in percentage points. A negative value favors the full input.

| Task and observation | Full | Without F₂ | Paired change [95% interval] |
|---|---:|---:|---:|
| Turns, nearby tracked discs including hidden ones | 94.91% | 92.13% | −2.78 [−5.40, −0.31] |
| Turns, complete discs only after a ray hit | 51.23% | 89.81% | +38.58 [29.93, 47.38] |
| Turns, visible hits with current velocity | 49.54% | 88.73% | +39.20 [31.02, 47.07] |
| Turns, visible hits with velocities set to zero | 0.77% | 30.71% | +29.94 [18.21, 42.59] |
| Fast cut-in, visible hits with current velocity | 53.70% | 87.50% | +33.80 [21.76, 46.76] |
| Fast cut-in, nearby tracked discs | 80.56% | 81.48% | +0.93 [−2.78, 5.09] |
| DynaBARN, current hit velocities | 83.70% | 88.15% | +4.44 [0.00, 10.37] |
| DynaBARN, zero obstacle velocities | 29.63% | 27.41% | −2.22 [−4.44, 0.00] |
| MagRobot, moving goal and large body, two scans | 81.67% | 84.17% | +2.50 [−1.67, 6.67] |

On visible turns the three full fits scored 48.61%, 49.07% and 50.93%. The three ablated fits scored 88.89%, 86.11% and 91.20%. Collisions fell from 30.71% to 3.40%, timeouts from 14.04% to 6.64%, and mean per-episode planning frequency from 54.38% to 37.82%. The deletion effect changed by **41.98 points [33.02, 51.08]** between visible hits and all tracks. Comparing visible hits with hit-conditioned discs gave only 0.62 points [−4.32, 5.56]. This implicates information available before a mover is seen. The sensor variants also change point sampling, so they do not fully isolate occlusion.

On MagRobot the standalone policy fell from 58.75% to 10.00% without F₂. The hybrid’s small positive difference involved fewer native collision flags (16.25% to 8.75%) and more timeouts (2.08% to 7.08%). The evidence supports keeping the physics check and studying the learned response to missing observations. It gives little basis for deploying a globally ablated model.

## 2. A simple control explains most of the difference

![Startup cap and cross-traffic timing](timing.png)

The mean first forward command on visible turns was 0.689 for the full hybrid versus 0.307 without F₂. With full tracks, it was 0.355 versus 0.287. This motivated an exploratory control. After planning, cap only the forward command at 0.30 of the nominal maximum for holds starting before one body-length travel time (L/vmax). No mover state or privileged timing enters the cap. The cap changes the executed command, so the original proposal check does not certify it. We evaluated the resulting trajectories independently.

All methods saw the same 216 layouts, with visible hits and instantaneous velocity labels. The second and third rows replace the default mover behavior with the repository’s scripted [rush and pause schedules](../../scale_free_nav/study/traffic.py), checked after every simulator step. Each arrow shows the change from uncapped to capped. The right column estimates how much the cap reduced the advantage of deleting F₂, using paired differences within the same layout.

| Mover | Full hybrid | Without F₂ | Analytic | Reduction in deletion advantage, points [95% interval] |
|---|---:|---:|---:|---:|
| Original | 49.54 → 89.20% | 88.73 → 93.67% | 41.67 → 90.74% | 34.72 [26.39, 43.06] |
| Accelerates | 38.43 → 93.52% | 88.89 → 95.68% | 25.00 → 89.35% | 48.30 [36.73, 60.03] |
| Pauses | 33.33 → 67.44% | 63.27 → 69.44% | 30.09 → 62.96% | 27.93 [17.75, 37.96] |

On the original schedule the capped full controller gained **39.66 points [31.02, 48.15]** and its collision rate fell from 30.71% to 5.86%. With the cap applied equally, deleting F₂ gave +4.48 points [−1.70, 12.04] on the original schedule, +2.16 [−1.23, 6.17] when the mover accelerated and +2.01 [−3.86, 8.80] when it paused. None of these intervals establishes equivalence. The startup intervention is sufficient to recover much of the apparent benefit in this generator. It does not prove an internal neural mechanism.

The [turn generator](../../scale_free_nav/envs/irsim_courses.py#L366) links the first crossing to initial robot speed and distance from the start. Slowing early can let a mover pass before the robot arrives. The strongest remaining test is a delayed blind corner after a variable-length approach, with no reset cue and occasional empty crossings. A controller that slows appropriately on those trials, without wasting time in empty scenes, would support a stronger claim about handling missing information.

## 3. How well did the original frozen controller transfer?

![Paired results across IR-SIM, BARN, MagRobot and crossing prediction](transfer.png)

The following comparison uses the draft’s frozen seed 31, 47 and 83 checkpoints. This is a separate experiment from the matched retraining above. All three methods share a 64-sample, two-iteration MPPI budget per call. The analytic controller proposes an action from the field without learned weights. The always-planning controller calls guided MPPI every step. The learned controller also supplies neural proposals to MPPI, so these comparisons change multiple components. Planning frequency measures use of MPPI. It cannot establish end-to-end latency.

| Evaluation | Frozen | Analytic | Always plan | Frozen planning frequency |
|---|---:|---:|---:|---:|
| IR-SIM turns, all nearby tracks | 97.38% | 95.83% | 89.35% | 31.15% |
| IR-SIM turns, visible hits + velocity | 45.99% | 38.89% | 37.50% | 54.05% |
| IR-SIM turns, hits only | 4.32% | 8.80% | 8.80% | 17.38% |
| BARN, 60 validation worlds | 98.89% | 98.33% | 98.33% | 17.39% |
| DynaBARN, visible hits + velocity | 83.70% | 86.67% | 93.33% | 22.18% |
| DynaBARN, hits only | 29.63% | 37.78% | 31.11% | 13.24% |
| MagRobot, matched hit velocity | 91.04% | 88.75% | 87.50% | 79.09% |
| MagRobot, two-scan estimator | 88.54% | 86.88% | 90.00% | 69.89% |
| MagRobot, hits only | 91.67% | 89.38% | 86.25% | 29.48% |

**Replay and sampling sensitivity.** On the draft’s 432 tracked layouts, seed 31 reproduced all 407 strict successes. The analytic controller reproduced 358 successes versus 359 archived. The paired replay advantage was +11.34 points [5.56, 17.59]. On the first fresh batch the three-fit advantage over analytic was only +1.54 [−1.70, 5.09]. The replay and fresh evaluations differ in layout and planner seeds and in the number of learned fits. Avoid extrapolating the earlier margin. The [archived contrast table](../simulation_study/sr_next/tables/contrasts.csv) also includes intervals crossing zero for IR-SIM eight-course versus Hybrid v4, MagRobot five-task versus guided MPPI and DynaBARN versus cold MPPI.

**Jackal.** The two frozen BARN failures were in world 255. The three fits share the same 60 worlds. The 15 DynaBARN worlds, including 46, were repeated with three planner seeds. Current velocities improved the frozen controller by 54.07 points [32.59, 74.07]. With velocities it still trailed always planning by 9.63 points [2.22, 19.26]. This is a reliability versus planning-frequency trade-off. The repository’s planar adapter uses BARN geometries and static route hints. The [BARN Challenge](https://www.cs.utexas.edu/~xiao/Research/BARN_Challenge/BARN_Challenge.html) has a standardized Gazebo evaluation over 300 worlds. Report the adapter results separately.

**MagRobot.** The two-scan estimator versus zero velocity changed success by −3.12 points [−7.29, 0.63] and increased planning frequency by 40.41 points. These four tasks do not establish that the motion estimator improves success. Differences between the native simulator’s collision flag and a geometric clearance test preclude pooling safety rates across simulators.

### Transfer of adaptation to unseen combinations

All three combinations involve ten moving obstacles and a 0.2 s command delay. The components occurred separately in the All-9 adaptation mix. Models were evaluated on the same 32 new seeds per combination. The two STTRL-DVO columns use the original dynamic policy and a continued-training checkpoint with their native observation interface. Each has one fit.

| Stressors with delay | Frozen | Adapted | Always plan | STTRL 3M | STTRL +60k |
|---|---:|---:|---:|---:|---:|
| Moving goal | 93.75% | 94.79% | 93.75% | 71.88% | 71.88% |
| 9 mm body | 76.04% | 83.33% | 81.25% | 46.88% | 50.00% |
| 9 mm body and moving goal | 67.71% | 68.75% | 46.88% | 34.38% | 40.62% |
| Pooled | 79.17% | 82.29% | 73.96% | 51.04% | 54.17% |

The adapted system beat continued STTRL by 28.12 points [17.36, 38.54] and always planning by 8.33 [1.04, 15.62]. Its gain over **its own frozen controller** was +3.12 [−2.08, 7.99]. This limits claims about adaptation itself. The 60k snapshots correspond to 61,440–62,208 Safe-PPO steps and 60,003 STTRL steps. The cost ledgers in the [episode archive](episodes.zip), summarized in the [adaptation report](../simulation_study/sr_next/tables/zhou_meta_ft_summary_zh.md), give 78.61, 95.67 and 55.24 seconds for the three Safe-PPO runs. Report a range. At 100k, the STTRL ledger labels 221 of 838 episodes as timeouts and zero as collisions because of the [truncation convention](../../examples/summarize_zhou_meta_ft.py#L297). Comparing that count directly to the mean 22.3 Safe-PPO collisions over fewer episodes cannot support a tenfold collision reduction. Preserve each terminal cause and compare rates per episode and per exposure. Restoring an untouched adapter tests preservation by design. Continual learning would require evaluating a shared adapted model on earlier tasks.

## 4. What survives the scaling and system-identification checks?

**A useful predictor with a timing limitation.** A procedural corridor uses two parameter sets of the same dimensionless dynamics code (0.60 m, 1.2 m/s and 6 mm, 2.67 mm/s), checkpoint 31, and six sampled geometry checks per hold. Treat these as two simulated proxies. This experiment does not validate an independent simulator or hardware. The label requires arrival and sampled clearance ≥0.025 L. The margin is programmed distance from the reveal line to the mover’s centerline divided by body length, minus a stopping-distance proxy calculated at initial speed. Actual speed and position at first observation can differ.

I fitted logistic regressions on 400 archived episodes from one proxy and tested them on the other without recalibration, then reversed directions. For 105 of 800 archived episodes the generator imposed a minimum separation after drawing its nominal margin. I recomputed the realized separation and ranked logits directly for AUC, since the earlier clipped sigmoid produced artificial ties. The archived raw-SI mean AUC becomes 0.787 versus the draft’s 0.607. Its poor Brier score of 0.503 persists. A more informative comparison is normalized separation and normalized observation age.

| Predictor | Independent distance, AUC / Brier | Shifted phase, AUC / Brier |
|---|---:|---:|
| Normalized separation and age | 0.897 / 0.155 | 0.809 / 0.205 |
| Braking margin and age | 0.923 / 0.117 | 0.827 / 0.185 |
| Independent weights for distance, braking and age | 0.928 / 0.114 | 0.828 / 0.195 |

Each cell averages two transfer directions, 400 test cases per direction. New distances were uniform from 0.35 to 2.55 L independently of stopping distance. A matched second run offset mover arrival by a uniform draw within ±1.2 L/vmax. Each predictor is unchanged within a pair, yet **177 of 800 outcomes changed**. Negative margins yielded 0/102 successes under nominal timing and 11/102 after shifting. All episodes were retained, including 9 and 44 respectively where the visibility condition never held. The margin improved Brier score over normalized distance and age in both nominal directions. Under shifted timing the micro-to-macro difference was +0.002 [−0.008, 0.013]. The predictor captures risk under a given timing distribution. A universal zero-margin transition is unsupported.

**Identification.** Reanalysis of 720 paired archived cases per method found a +30.42 point gain [25.42, 35.42] for confidence-gated identification over fixed nominal parameters. Against delay compensation alone this fell to +0.42 [−2.92, 3.61]. The [worker](../../examples/study_sim2real_scaling.py#L152) uses a fixed two-step command delay in both regimes and checks clearance at step endpoints. Separate the delay benefit from any incremental braking-identification benefit. Claims about jitter, sub-step delays and continuous clearance require their own tests.

## 5. Experiments to prioritize for a revision

These are my proposed scientific decision rules for the next study. Each venue assessment is an editorial judgment. The existing [hardware protocol](../simulation_study/sr_next/HARDWARE_VALIDATION_PROTOCOL_ZH.md) is a useful starting point for a later physical validation phase.

| Priority | Design to lock before evaluation | What would strengthen the paper |
|---|---|---|
| 1. Break the timing cue in IR-SIM | Randomize approach length over 1–6 L and time to conflict independently. Include no mover, single, repeated and paused crossings. Use ≥100 new independent layout seeds, hold out a geometry family, and fit at least five new networks. Compare the full and F₂-masked hybrid, capped full and capped analytic, plus an occlusion-aware controller. | Show a positive paired improvement over both capped controls on delayed and repeated crossings, with collision and failed-clearance rates reported separately, and little empty-corridor delay. Measure speed at first line of sight and braking onset relative to conflict. |
| 2. Remove privileged motion and route information | Replay synchronized raw scans and odometry in all three simulators. Compare zero velocity, a causal tracker, and simulator labels. Cross 0/1/2 scan ages with 0/20% packet loss. Audit velocity error on common recorded streams, then run closed loop. In BARN give identical route hints or remove them for every method. | Bound the gap to instantaneous labels, include acquisition and tracking in p95/p99 latency and report success under a fixed control deadline. Evaluate external or new worlds with a standard simulator backend and a tuned navigation baseline. Retain every failed world. |
| 3. Test an actionable prediction across scales | Freeze a predictor before seeing a third dynamics family. Use measured speed, range and estimated crossing phase at first usable observation. Compare normalized time-to-conflict, margin, free coefficients and a flexible calibrated predictor. Independently vary sensor age, actuator lag and payload. | Demonstrate lower paired Brier score and stable calibration on an unseen simulator. Report support overlap and pre-reveal failures. A unit-rescaled 800× test demonstrates numerical similarity only. |
| 4. Test what adaptation buys | Reserve new combinations of size, drag, delay, distractor shape and goal motion. Train multiple STTRL and Safe-PPO fits at identical interaction budgets. Include frozen, head-only, delay-only and full-tuning controls. Use common geometric event labels and log timeouts separately. | Require a paired benefit over frozen and delay-only controls at comparable risk and real elapsed time. Expand independent scene counts before adding planner repeats. |

**Venue strategy.** For *Science Robotics*, emphasize causal sensing, deadline-constrained navigation and a prospective test on two real platforms with measured dynamics. For *Nature Machine Intelligence*, focus on whether the learned policy uses observability appropriately under distribution shift. A matched-capacity history or uncertainty input and an external learned baseline would help. Unified policies across embodiments already have precedents, including [X-Nav](https://arxiv.org/abs/2507.14731), so novelty needs a sharper definition than a shared network. For *Nature Communications* or *Science Advances*, the strongest direction is an independently validated, falsifiable prediction of when visibility and control authority determine transfer. At present the scaling evidence is conditional on the simulated timing distribution.

**Suggested working title**  
*How visibility and approach speed shape cross-scale navigation with learned braking fields*

## 6. Scope, denominators and inference

The archive contains **35,386 new simulation episodes** across 15 runs, including 864 replay episodes and 1,600 procedural crossing episodes, plus 5,264 historical rows for comparison. The study is exploratory. The repeated fits, sensor settings, timing interventions and planner seeds do not create independent environments. No hardware tests were run. The audit used the original controller defaults and checkpoints.

- **Training.** The frozen method is `vfg_analytic` with the deterministic gate and frontier choice. The GRU filename identifies a container. Learned replanning and frontier decisions are disabled. The control study retrained nine field-only backbones from the same four training pools (248,714 frames) with identical pool hashes, sampling schedules, seeds 31/47/83, 4,000 updates, batch 512 and learning rate 0.0004. Each variant used the same architecture. The matched full model provides the reference for deletion effects. The new models are in `runs/motion_transfer/weights` locally. The portable archive includes manifests and evaluation records.
- **IR-SIM.** The replay uses seeds 920000–920047 and planner salt 71023. New groups use 982000–982023 and 987000–987023, salt 73019. Each turn seed spans bend, slalom and split with three extreme capability holdouts. Each cut-in seed spans three holdouts. Forward-only commands, added planning padding 0.05 L, and arrival with adaptive swept-clearance lower bound ≥0.025 L (up to 512 subdivisions) apply throughout these IR-SIM controls. Tracked movers within 6 L use 12 boundary samples and true velocities even when hidden. The hit-conditioned variant requires a current matching ray. Visible velocity labels come from simulator geometry. Hits only sets velocity to zero.
- **BARN and DynaBARN.** Static evaluation uses every fifth world from 0 to 295, planner seed 981000, 100 beams and a precomputed route with 1.5 m lookahead. Dynamic evaluation uses worlds 2, 6, …, 58 with planner seeds 981000–981002 and the adapter’s straight guidance. Internal geodesic guidance is disabled there. The planner receives current visible velocities or zeros and no future bounds. The reported endpoint is contact-free arrival with no 2 cm clearance violation recorded by the adapter. Validation worlds are excluded from training but overlap previous evaluations.
- **MagRobot.** The checkout on this machine is `~/MagRobotNavGym`. Evaluation used the repository’s bundled environment, matching the local environment source apart from headless window cleanup. The scan study uses seeds 983000–983039 on dynamic, moving-goal, 0.2 s delay and 9 mm body conditions. The combined stress study uses 986000–986031. Nominal length is 6 mm. The arc estimator uses two scans and ego motion. The native truncation flag can reflect a clearance breach before body contact. Some resets triggered the native placement retry. No trial was discarded. The scan study pairs initial geometry hashes, which exclude velocity. The combined study also hashes initial obstacle velocities. Interactive future trajectories may differ.
- **Statistics.** First average fits within a scene. Compute each difference on paired scenes. Use 10,000 percentile bootstrap draws of environment seed or BARN world, retaining all associated conditions, courses, holdouts and planner repeats together. The 95% intervals condition on the evaluated weights and are unadjusted for multiple comparisons. Refer to the per-fit columns and avoid interpreting the most favorable result as a confirmed population effect. The separate logistic comparisons resample test episodes conditional on the fitted source model. All rates use simulator-specific denominators.
