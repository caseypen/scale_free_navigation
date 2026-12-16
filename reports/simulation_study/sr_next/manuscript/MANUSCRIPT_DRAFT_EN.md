# Scale-free robot navigation through dimensionless control-space viability

*Research manuscript · Simulation results and prospective hardware protocol*

**Authors and affiliations** [To be confirmed]

**Corresponding author** [To be confirmed]

**One-sentence summary.** A shared navigation policy transfers across simulated robot sizes, yet a blind crossing can reverse the benefit of a braking estimate.

## Abstract

A robot's ability to stop depends on its size, drive response and the motion of nearby obstacles. We encode these dependencies on a grid of normalized commands. A learned policy proposes a sequence, and a deterministic controller checks the proposal and invokes a planner when needed. Across simulated body lengths of 3 mm to 2.4 m under matched scaling, at least 142 of 144 trials at each scale retained the reference outcome. With different dynamics and sensing, frozen policies achieved 89.18% success across nine magnetic robot tasks and 78.65% and 79.17% strict arrival on simulated Limo and Scout Mini platforms. In a replication on 216 simulated turns, restricting tracks to visible returns reduced strict arrival from 94.91% to 49.54%. Limiting initial forward speed restored success to 89.20%, close to the 88.73% obtained by retraining without the neural braking input. These results link transfer to physical similarity and reveal how approach timing can alter the benefit of braking information.

## Introduction

Consider two robots approaching the same corner, each one body length from an opening. A small robot with a slow response may travel farther in body lengths after a stop command than a larger vehicle with stronger brakes. Even if their normalized range scans agree, the consequences of commanding the same fraction of maximum speed can differ. Conversely, two physically different systems can admit nearly identical maneuvers when their relative geometry and response times agree.

Classical local planners already use dynamics to restrict the velocities from which a robot can stop [1]. Model predictive path integral control (MPPI) evaluates candidate action sequences by sampling trajectories [2]. Learned approaches such as GNM and X-Nav have shown that navigation policies can be shared across embodiments [3, 4]. Here we ask which physical quantities should be presented to a shared policy so that a particular input location refers to the same candidate action across robots.

We study goal-conditioned local navigation. The controller receives a goal or subgoal, a body model and observations of the surrounding scene. We introduce a **dimensionless control-space viability field** (DCSVF) that assigns four quantities to each command. It estimates how readily the drive can reach that command, how the current clearance would change, how much clearance would remain through a braking maneuver and how far the robot would progress towards the goal. A learned policy uses this field to propose motion. A separate check can reject the proposal and request replanning with visibility-frontier geodesic guidance (VFG).

We test whether the field is invariant under matched scaling, whether fixed weights transfer across simulators and when a braking estimate helps under occlusion. Physical validation on three robots is planned.

<!-- page -->

## Results

### A change in scale preserves the field when normalized dynamics agree

We express positions in body lengths $L$ and time in units of $T=L/V$, where $V$ is the reference maximum forward speed. Each entry in the $11\times11$ grid refers to a pair of normalized forward and yaw commands. Matching the dimensionless dynamics, body shape, observations, current motion and goal makes the field independent of the original units. Changing the braking limit at fixed geometry can change the field substantially.

![The braking channel at matched scale and reduced braking authority, with five-scale outcome counts.](scale_field.png)

**Figure 1. Similarity in command space.** **A**, the first two panels use the same normalized scene, initial forward speed $0.7V$ and dimensionless braking limit $b^*=1.50$. All four channels agree to within $10^{-12}$ in this numerical example. Reducing $b^*$ to 0.45 changes the region of commands with positive predicted clearance. Brown indicates a predicted breach of the clearance margin, green a positive margin. **B**, an independent closed-loop rescaling series. Outcome and step-count agreement use the 600 mm run of each layout as reference. A matching step count need not imply a matching trajectory.

In the rescaling series, each of 144 layouts was simulated at five body lengths spanning an 800-fold range. Arrival rates varied from 88.19% to 88.89%. At 3 mm, 143 of 144 trials matched the reference terminal outcome, but only 132 matched its step count. Small differences in the simulation can therefore change decisions without changing the final outcome. This experiment tests similarity under rescaling. Actual robots can have different dimensionless response times, braking limits and sensing delays.

### From a field to one control decision

For each fitted policy, the same weights were used across the frozen evaluations. A convolutional network with feature-wise linear modulation (FiLM) [5] reads the four channels and 15 auxiliary variables. It outputs eight pairs of normalized commands. The hybrid controller checks the first command against the field and, in selected states, checks the sequence against denser observations. It executes the accepted command or invokes MPPI, which can use the predicted sequence to initialize planning. Only one command is executed before sensing again. We refer to these two computations as the proposal and the planner.

<!-- page -->

### Learned proposals and local guidance on tracked turns

We first examined a setting in which the controller had access to nearby moving discs, including those behind obstacles. In IR-SIM [6], the robot had to cross a moving path while negotiating a bend, slalom or fork. The original 432 layouts combined 48 environment seeds, three courses and three held-out ranges of robot capabilities. Success required arrival and a lower bound on clearance of at least $0.025L$ over all interpolated control intervals.

**Table 1. Original tracked turn benchmark.** The last column gives the full hybrid's paired advantage in percentage points (pp) with 95% intervals. Planning is the fraction of all recorded control steps that called MPPI in this benchmark. Each learned controller uses three training fits unless a single baseline checkpoint is specified.

| Controller | Success (%) | Collision (%) | Planning (%) | Hybrid advantage (pp) |
|:----------------------------|------:|------:|------:|-----------------------:|
| DCSVF–VFG | 95.14 | 0.93 | 39.5 | Reference |
| Learned recurrent gate | 89.74 | 2.70 | 47.5 | 5.40 [3.01, 8.18] |
| Learned feedforward gate | 87.58 | 3.09 | 42.0 | 7.56 [4.94, 10.57] |
| Without local guidance | 83.64 | 1.39 | 50.5 | 11.50 [8.41, 14.58] |
| Analytic proposal | 83.10 | 7.41 | 65.3 | 12.04 [6.48, 17.98] |
| Neural proposal alone | 81.10 | 11.96 | 0.0 | 14.04 [9.95, 18.36] |
| Guided MPPI, 320 samples | 76.39 | 8.56 | 100 | 18.75 [13.97, 23.84] |
| Earlier hybrid, one fit | 75.93 | 8.80 | 81.3 | 19.21 [13.04, 25.54] |
| Polar CNN with gate | 72.61 | 4.01 | 46.9 | 22.53 [17.98, 27.24] |
| MPPI, 320 samples | 66.20 | 10.42 | 100 | 28.94 [23.38, 34.34] |
| Dynamic window | 46.99 | 26.16 | 0.0 | 48.15 [41.36, 54.78] |

The full hybrid succeeded on 95.14% of layouts averaged over fits (95% interval 92.59–97.22%). Guidance had its largest effect at the bend, where the forward opening led into the crossing lane. Removing guidance reduced success from 96.53% to 57.64%. On the slalom and fork, the unguided variant reached 96.06% and 97.22%, respectively, exceeding the guided rates of 95.60% and 93.29%. Thus, the pooled benefit depended on the mix of geometries.

A replay of the same 432 layouts reproduced the same 407 successes for training seed 31. The analytic comparator achieved 358 successes compared with 359 archived. On a new 216-layout sample, the frozen three-fit hybrid achieved 97.38% versus 95.83% for the analytic comparator, a difference of 1.54 pp [−1.70, 5.09]. The original advantage over this comparator was sensitive to the evaluation sample.

### Planning frequency and latency

In a separate single-core CPU benchmark, the seed-31 hybrid averaged 4.63 ms over 3,085 decisions in 36 tracked episodes. Median, 95th and 99th percentiles were 4.64, 9.20 and 12.44 ms. The analytic hybrid averaged 4.65 ms, the neural proposal alone 2.09 ms and guided MPPI with 320 samples 8.49 ms. Calling the planner less often did not always reduce mean computation time. These measurements exclude acquisition, tracking, communication and actuation.

<!-- page -->

### Transfer depends on which obstacles the robot observes

We held the original policy weights fixed and varied the information available to the controller. On the same 216 new IR-SIM turn layouts, strict arrival fell from 631/648 runs with nearby tracks (97.38%) to 302/648 (46.60%) when moving discs were included only after a current ray hit. Replacing these discs with visible samples carrying simulator velocities gave 298/648 (45.99%). Setting those velocities to zero gave 28/648 (4.32%). The cost of restricted visibility depended on the task. Across a separate eight-course test with velocity-labelled hits, the hybrid reached 86.17% [83.85, 88.37] on 576 layouts, 1.79 pp [−0.52, 4.17] above the earlier hybrid.

![Cross-simulator results, neural input ablations and braking prediction.](../../../motion_transfer/transfer.png)

**Figure 2. Transfer across tasks and observation interfaces.** **A, B**, success with frozen weights, an analytic proposal or planning at every step. Bars on points indicate 95% intervals. **C**, paired changes after retraining with the neural braking input masked. The controller retained its braking check. **D**, mean Brier scores for predicting crossing success across two simulated bodies. Each model includes observation age. Lower scores indicate more accurate probability estimates.

In a planar Jackal simulation using BARN geometries [7], the frozen controller achieved 178/180 strict arrivals across 60 worlds. Both failures occurred in world 255. Each comparator succeeded in 59/60 worlds. Across 15 DynaBARN worlds [8], adding current hit velocities increased frozen success from 29.63% to 83.70% (+54.07 pp [32.59, 74.07]). Planning at every step achieved 93.33%, a 9.63 pp advantage [2.22, 19.26] over the hybrid, which called MPPI on 22.18% of steps averaged across episodes.

For a simulated magnetic robot [9] on four tasks, the frozen controller achieved 91.04% with matched obstacle velocities, 88.54% with estimates from two scans and 91.67% with velocities set to zero. The estimated motion changed success by −3.12 pp [−7.29, 0.63] relative to zero velocity. The value of estimating motion therefore varied substantially across these tests.

<!-- page -->

### Braking information has different effects on proposals and on the hybrid

The braking channel $F_2$ estimates the minimum clearance after executing a command and then braking. A hidden obstacle cannot contribute to that estimate. To test how the policy uses it, we retrained three sets of policies with the full field, with $F_2$ masked or with the instantaneous clearance-rate channel $F_1$ masked. The hybrid always used all four channels for its own checks.

On the first 216 visible-turn layouts with simulator velocity labels, removing $F_2$ reduced standalone policy success from 19.75% to 7.25%. In the hybrid, it raised success from 45.22% to 87.35%. Removing $F_1$ yielded 47.22%. On 216 further layouts, the full and $F_2$-masked hybrids achieved 49.54% and 88.73% (+39.20 pp [31.02, 47.07]). Collisions fell from 30.71% to 3.40%. With nearby tracks, the same ablation reduced success from 94.91% to 92.13%. The difference between the two ablation effects was 41.98 pp [33.02, 51.08]. With visible hits and all obstacle velocities set to zero, masking improved success from 0.77% to 30.71%. Most trials still failed.

![Success before and after limiting initial forward command on three crossing schedules.](../../../motion_transfer/timing.png)

**Figure 3. An early speed limit recovers much of the observed gain.** Each pair uses the same 216 layouts. The limit was applied to the selected forward command for the first $T$ after reset. Vertical bars show 95% intervals across environment seeds.

The mean first forward command on visible turns was $0.689V$ with all inputs and $0.307V$ without neural $F_2$. This suggested an exploratory intervention. Limiting the initial command to $0.30V$ increased full hybrid success to 89.20% and analytic success to 90.74%. With the same limit applied to both learned variants, the gain from masking fell to 4.48 pp [−1.70, 12.04], 2.16 pp [−1.23, 6.17] with accelerating traffic and 2.01 pp [−3.86, 8.80] with pausing traffic. These intervals allow residual differences. The generator links the first crossing to the starting state, so a slower approach can change arrival order. This intervention cannot identify an internal neural mechanism.

<!-- page -->

### Adaptation adds a smaller gain than comparisons with other controllers suggest

We tested whether target-specific training improved a controller that already transferred with fixed weights. In the magnetic simulator, the frozen hybrid achieved 99.00% on 100 static layouts averaged over three fits, compared with 100% for guided MPPI and 94.33% for the native static STTRL-DVO policy [9]. Across nine tasks with 64 environment seeds each, the frozen hybrid reached 89.18%, the adapted hybrid 90.22% and guided MPPI 89.58%.

**Table 2. Transfer to new combinations of magnetic robot stressors.** All conditions combine ten moving obstacles with 0.2 s of command delay. Each row uses 32 new seeds. The task components occurred separately during adaptation. Values give native success (%). The last two columns use one dynamic STTRL-DVO fit before and after continued training.

| Additional stressor | Frozen | Adapted | Guided MPPI | Native 3M | Native +60k |
|:-------------------------|--------:|--------:|--------:|--------:|-------:|
| Moving goal | 93.75 | 94.79 | 93.75 | 71.88 | 71.88 |
| 9 mm body | 76.04 | 83.33 | 81.25 | 46.88 | 50.00 |
| Both | 67.71 | 68.75 | 46.88 | 34.38 | 40.62 |
| Pooled | 79.17 | 82.29 | 73.96 | 51.04 | 54.17 |

Across these combinations, the adapted hybrid exceeded continued STTRL-DVO by 28.12 pp [17.36, 38.54] and guided MPPI by 8.33 pp [1.04, 15.62]. Its advantage over its own frozen version was 3.12 pp [−2.08, 7.99]. The larger differences include changes in representation, input processing and online planning. Under the most difficult combination, nearly one third of the adapted hybrid's episodes still failed.

**Table 3. Simulated wheeled robots in FleetWorld.** Each platform contributes 64 paired layouts from four tasks. Strict arrival (%) requires no contact and a recorded clearance of at least 2 cm. BR and EXACT denote the analytic BR-MPPI implementation and the local EXACT variant. Intervals for the adapted minus frozen difference resample 16 environment seeds per platform.

| Simulated body | BR | EXACT | Guided MPPI | Frozen | Adapted | Gain (pp) [95% interval] |
|:----------------|----:|----:|------:|------:|-------:|-------------------------:|
| Limo | 34.38 | 60.94 | 82.81 | 78.65 | 85.42 | 6.77 [0.52, 12.50] |
| Scout Mini | 28.12 | 34.38 | 76.56 | 79.17 | 84.90 | 5.73 [2.08, 9.90] |

On the simulated Limo and Scout Mini, the frozen controller differed from guided MPPI by −4.17 pp [−12.50, 3.65] and +2.60 pp [−2.08, 7.29], respectively. After adaptation, these differences were +2.60 pp [−5.73, 10.42] and +8.33 pp [3.65, 13.54]. The paired gains over the frozen policy were positive on both platforms. The small number of independent seeds limits precision.

<!-- page -->

### A braking margin predicts risk within a timing distribution

We asked whether the distance remaining after a nominal stop could predict success across bodies. A procedural crossing simulation used one set of equations with two parameter sets representing a 6 mm body and a 0.60 m vehicle. We fitted logistic models in each direction, testing on the other body without recalibration. The clearance margin was computed from the programmed geometry and initial speed. It can differ from the clearance available when a mover first becomes visible.

**Table 4. Predicting crossing success across simulated bodies.** Each cell gives the mean area under the receiver operating characteristic curve (AUC) and Brier score across two transfer directions. Each direction uses 400 test cases. Distances were drawn independently of stopping distance. The shifted condition changes the time of cross traffic while holding the predictors fixed within each pair.

| Predictor with observation age | Nominal timing | Shifted timing |
|:------------------------------------------|----------------:|---------------:|
| Normalized separation | 0.897 / 0.155 | 0.809 / 0.205 |
| Separation minus stopping distance | 0.923 / 0.117 | 0.827 / 0.185 |
| Separate distance and stopping coefficients | 0.928 / 0.114 | 0.828 / 0.195 |

Shifting the mover's arrival by up to $1.2T$ changed 177 of 800 paired outcomes. For negative margins, the number of successes increased from 0/102 to 11/102. A negative value means that the nominal straight stop would extend beyond the crossing line. Whether the other body occupies that line at the same time matters. This explains why the margin can improve probability estimates while failing as a universal decision threshold.

In a separate simulated mismatch test with 720 paired cases, confidence-gated online identification improved arrival by 30.42 pp [25.42, 35.42] over fixed nominal parameters. Its advantage over delay compensation alone was 0.42 pp [−2.92, 3.61]. Both regimes imposed a fixed two-step command delay. These data leave the incremental contribution of updating braking parameters uncertain.

### Physical transfer across three robots (prospective)

**Results pending.** No physical trial contributes to the abstract, figures or numerical results above. Table 5 reserves space for the prespecified primary comparison. The proposed design appears in Materials and methods.

**Table 5. Hardware results to be collected.** Enter strict successes over all assigned trials for each method, the paired frozen minus analytic difference and its interval. Report interventions and contacts separately by method. Dashes indicate missing measurements.

| Physical robot | Measured length | Frozen | Analytic | Guided MPPI | Difference (pp) [95% interval] |
|:-----------------|--------:|------:|--------:|------:|------------------------:|
| Magnetic robot | — | — | — | — | — |
| Limo | — | — | — | — | — |
| Scout | — | — | — | — | — |

**Figure 5 (reserved for physical results).** Show calibrated views of the three arenas, paths in body lengths, paired success differences, intervention counts and speed aligned to first visibility. Include an occluded failure and an empty crossing selected by a declared rule.

<!-- page -->

## Discussion

The central result is a separation between two kinds of transfer. When geometry, timing and drive response match in normalized units, the same candidate command has the same predicted consequences. When these quantities differ, the field changes with them. A common input grid then allows a learned policy to compare commands whose consequences differ from one robot to another. The rescaling test supports the first claim. The magnetic and wheeled simulations provide empirical evidence for the second, with substantial variation across tasks.

The braking result illustrates a limit of this representation. Two scenes can have identical visible points and different traffic behind a wall. Under the same robot state, both produce identical braking fields. A positive sampled margin means that the model predicts clearance from the obstacles it represents. It supplies no information about an unseen mover. A policy can benefit from this estimate in a fully tracked setting and still approach a blind opening too quickly.

The hybrid also changes how a learned proposal affects the trajectory. A proposal can be executed, rejected or reused to initialize planning. Removing $F_2$ changes all three paths through the controller. On the magnetic task combining a moving goal with a larger body, masking the channel reduced standalone success from 58.75% to 10.00%, while hybrid success changed from 81.67% to 84.17% (+2.50 pp [−1.67, 6.67]). We retain $F_2$ in the reference model and in the independent proposal check. The present ablations leave the value of removing that check untested.

A useful physical test would vary the approach length independently of the mover's time of arrival. If a startup limit works mainly by delaying the robot at the first crossing, its effect should weaken at later crossings. Empty approaches provide a complementary test of unnecessary slowing. Comparing approach speed, elapsed time and clearance on both types of trial would distinguish changes in coordination from a general reduction in speed.

There are three further limits. First, some simulations supply exact velocities and some provide route hints. Our claims concern local control given a goal or subgoal. Global exploration, mapping and navigation to an unobserved destination remain open. Second, transfer includes platform-specific calibration and observation processing. A frozen policy does not make those measurements interchangeable. Third, each simulator records a different endpoint, and some tests have few independent worlds. Pooling these rates could conceal both collisions and interventions. The decisive outstanding question is how a fixed policy performs with measured sensing delays, actuation errors and imperfect visibility on physical robots.

<!-- page -->

## Materials and methods

### Similarity of the normalized drive model

Let $L$ denote body length, $V$ maximum forward speed, $\Omega$ maximum yaw rate and $T=L/V$. We scale position and footprint vertices by $L$, time by $T$, linear speed by $V$ and yaw rate by $\Omega$. Following dimensional analysis [10], define

$$
\Pi=\left(\Omega T,\ \frac{aT}{V},\ \frac{bT}{V},\
\frac{\alpha T}{\Omega},\ \frac{\tau_v}{T},\ \frac{\tau_\omega}{T}\right)
=(q,a^*,b^*,\alpha^*,\lambda_v,\lambda_\omega).
$$

Here $a$ and $b$ are positive linear acceleration and braking limits, $\alpha$ is the angular acceleration limit, and the last two entries describe actuator lag. With dots denoting derivatives in normalized time and $u=(u_v,u_\omega)$ the normalized command, the drive obeys

$$
\begin{aligned}
\dot p^*&=v^*(\cos\theta,\sin\theta),\qquad \dot\theta=q\omega^*,\\
\dot v^*&=\operatorname{clip}((u_v-v^*)/\lambda_v,-b^*,a^*),\\
\dot\omega^*&=\operatorname{clip}((u_\omega-\omega^*)/\lambda_\omega,-\alpha^*,\alpha^*).
\end{aligned}
$$

The integrator evaluates a bounded ramp followed by exponential relaxation for each held command. Two drives with identical $\Pi$, normalized initial conditions and command schedules have identical normalized dynamics. If the normalized observations, footprint, clearance thresholds, command constraints, sampling times and goal also agree, every operation below has the same inputs and produces the same field. Extending this argument to a closed loop requires matching the observation process, controller memory, random draws and environment dynamics. Finite precision can change discrete choices.

### Four channels on a common command grid

We sample each command axis at 11 equally spaced values in $[-1,1]$. Let $z=(v^*,\omega^*)$, $g$ be the local goal, $m(u)$ the admissibility mask and $h_i$ the normalized signed gap from obstacle sample $i$ to the body after subtracting its required clearance. We omit stars on normalized distances below.

$$
\begin{aligned}
F_0(u)&=m(u)\exp\left[-\max_j\left(\frac{|u_j-z_j|}{r_j}
+\lambda_j\,\mathbf{1}_{|u_j-z_j|>10^{-12}}\right)\right],\\
F_1(u)&=\tanh\left(\min_i\{\dot h_i(u)+\kappa h_i\}/0.15\right),\\
F_2(u)&=\tanh\left(\min_{i,t\in\mathcal S(u)}h_i(t\mid u)/0.15\right),\\
F_3(u)&=\operatorname{clip}\left((\|g\|-\|g-p_u(H)\|)/H,-1,1\right).
\end{aligned}
$$

$F_0$ represents switching time, with $r_v=a^*$ for increasing commands and $b^*$ otherwise, and $r_\omega=\alpha^*$. $F_1$ evaluates the instantaneous signed gap rate for a hypothetical velocity at active geometric features, with $\kappa=1$. $F_3$ measures goal progress after the intent horizon $H=0.8$. The next section describes the sampled times $\mathcal S(u)$ used for $F_2$.

<!-- page -->

### Predicting and checking braking clearance

For each candidate we simulate the drive under $u$ for $H$, then under zero command until the two normalized speeds reach a tolerance of 0.01 in magnitude. The study configuration samples 12 intervals per phase and includes an additional zero-command period of $0.5T$. At each sample we advance obstacle points with constant inertial velocities expressed in the initial body frame and evaluate signed distances in the predicted body frame. If there are no points, both clearance channels saturate at one. The sampled minimum can miss a collision between samples, a change in obstacle velocity or a previously unseen obstacle.

In Fig. 1A, $(L,V)$ equals (0.003 m, 0.003 m/s) or (2.4 m, 1.2 m/s). The normalized rectangle has width 0.5, the required gap is 0.075 and the goal is $(4,0.5)$. Four stationary returns share a forward coordinate of 1.24. In Fig. 1B we compare each of five closed-loop runs with the corresponding 0.60 m run using the archived terminal code and number of steps.

### Policy and planner

The spatial branch applies two $3\times3$ convolutions with 16 and 32 channels and SiLU activations. A separate branch encodes 15 inputs comprising both ego speeds, goal distance and bearing encoded by sine and cosine, six drive parameters, aspect ratio, control interval and previous command pair. A 96-dimensional auxiliary embedding modulates the normalized spatial features. The fused representation predicts eight successive speed and yaw-rate pairs. The reference hybrid uses deterministic gating and frontier selection. Learned recurrent and feedforward decisions are separate comparisons.

The gate requires $F_2>\tanh(0.055/0.15)$ at all four grid corners enclosing the first command. It rejects near-stationary proposals far from the goal. When the best eligible progress exceeds 0.15, interpolated progress must reach at least 35% of that value. Nearby motion or dense returns close to the body trigger further trajectory checks using the richer observation. Stalling can also trigger planning. These tests screen candidate commands under the available model. They provide no guarantee for the executed trajectory.

On a planning step, the local guide fuses recent observations using odometry, searches a short-range occupancy grid and supplies a visible waypoint along the selected path. The default grid has $39\times39$ cells and uses up to 18 observations. The FleetWorld configuration uses a larger grid. MPPI evaluates perturbed command sequences, using 64 samples per iteration and two iterations in the matched controls. The planning horizon is eight steps in the IR-SIM and magnetic controls and twelve in the Jackal adapter. The analytic hybrid derives its first action directly from the field. The always-planning comparator invokes MPPI at each step without the neural initialization. Comparisons with these methods include differences in both proposals and planning.

<!-- page -->

### Training, ablations and adaptation

The matched retraining study used 248,714 demonstration frames from four sources. The mixture included 35,000 frames of navigation in clutter and training worlds, 116,987 of crossings and cut-ins, 74,733 of guided turns and 21,994 of synthetic moving-target pursuit. No magnetic simulator episodes were used in this stage. Each 512-frame batch drew 154, 128, 128 and 102 examples, respectively. We trained the command sequence regressor for 4,000 AdamW updates with a squared error objective, an initial learning rate of 0.0004, cosine decay and an exponential moving average with update weight 0.02.

We trained full, $F_1$-masked and $F_2$-masked variants for each of seeds 31, 47 and 83 using matched sampling schedules. A masked channel was zero throughout training and its input weights were zeroed at export. The independently computed field remained available to the controller. These nine fits are distinct from the original frozen checkpoints evaluated in Fig. 2A and B. We chose the second set of turn layouts after observing the first ablation result and replicated the three velocity-bearing comparisons there. Further tests with zero obstacle velocity, cut-ins and modified timing were exploratory.

For the startup intervention, we clipped only the selected forward command from above at 0.30 for holds beginning before normalized time one. This post-planning change can invalidate an earlier trajectory check. We scored the executed trajectory separately. The additional schedules accelerate or pause the mover after initialization. No traffic state enters the speed limit.

### Target-specific policy updates

We use **Safe-PPO** as the implementation name for an intervention-assisted variant of proximal policy optimization [11]. It updates 248,496 parameters in the auxiliary encoder, modulation, normalization, fusion and action head while the spatial encoder stays fixed. The deployed inputs and eight-command output are unchanged. During training, the controller samples the first command. If the check intervenes, the planner supplies the executed action and a target sequence. The policy-gradient objective uses samples without an override. Intervention samples contribute a weighted smooth $L_1$ imitation loss on the planner sequence. A squared prediction penalty anchors the adapted policy to the frozen one. The name denotes this training procedure and implies no formal safety guarantee.

The magnetic adaptation snapshots used 61,440–62,208 environment steps per fit, taking 55.24–95.67 s in the recorded runs. Continued STTRL-DVO used 60,003 additional steps. The native actor takes three frames of seven state features and 360 ranges, including ego motion, and returns a speed and yaw-rate pair. Its observation contains no per-return obstacle velocity. The simulator can use obstacle motion in its reward. The two approaches therefore differ in observation processing, training and online computation. The nominal 30,000-step FleetWorld snapshots comprise 34,501–35,562 steps on Limo and 30,966–32,262 on Scout Mini.

<!-- page -->

### Simulation protocols and endpoints

**IR-SIM.** Original turn seeds 920000–920047 and the two new groups 982000–982023 and 987000–987023 each span three courses and three held-out capability ranges. The eight-course evaluation uses seeds 921000–921023. The replay and new evaluations use planner salts 71023 and 73019, respectively. In the new controls, we restricted commands to forward motion, added $0.05L$ of planning padding and used adaptive subdivision with up to 512 subdivisions to bound swept clearance. The tracked interface supplies 12 boundary samples and true velocities for moving discs within $6L$, including hidden ones. The hit-conditioned interface requires at least one current matching ray. The visible interface supplies only hit samples, with simulator velocities or with velocities set to zero. The comparison also changes spatial sampling.

**BARN and DynaBARN.** The planar adapter uses 100 beams. We sampled every fifth static world from 0 to 295 with one planner seed and a precomputed route with 1.5 m lookahead. The dynamic set includes worlds 2, 6, …, 58 with three planner seeds and straight guidance. Internal geodesic guidance is disabled in that dynamic test. Validation worlds were held out from training but were used in earlier evaluations. We scored contact-free arrival with no recorded 2 cm clearance violation. These runs use the benchmark geometries outside the standardized Gazebo competition.

**Magnetic robot.** The nominal MagRobotNavGym body is 6 mm long. The motion study uses 40 seeds for each of four conditions involving dynamic obstacles, a moving goal, 0.2 s delay or a 9 mm body. The two-scan estimator uses successive ranges and ego motion. The combined tests use seeds 986000–986031. We verified matching initial geometry for the observation study and included obstacle velocities in the initial-state check for the combinations. Trajectories can diverge after reset. We retained all trials and used native success. A truncation can indicate a clearance breach before physical overlap. Different logging conventions preclude comparing raw training collision counts across methods.

**Wheeled robots.** FleetWorld models footprints of $0.322\times0.220$ m and $0.612\times0.580$ m. The four settings comprise clutter, a chicane, crossing traffic and simulated drive mismatch. We matched seeds 960000–960015 and initial scene identifiers within each body and setting. The hybrid receives 100 simulated beams with velocity labels. We include an analytic BR-MPPI comparator [12], a local EXACT variant (v8.6) and guided MPPI. The first two implementations run on GPU and the hybrid runs on CPU. Timing comparisons across these configurations would conflate computation and hardware.

<!-- page -->

### Crossing prediction and identification

For the procedural crossing test let $d$ be the programmed distance from the reveal line to the traffic centerline, $v_0^*$ the initial normalized speed and $\delta^*$ the normalized command delay. The candidate feature is

$$
M = d/L-\left[v_0^*(\delta^*+\lambda_v)
+\frac{(v_0^*)^2}{2\max(b^*,0.15)}\right].
$$

This scalar is a straight-line approximation distinct from $F_2$, which evaluates each candidate using the footprint and obstacle samples. We drew $d/L$ uniformly from 0.35 to 2.55. In a paired second run we shifted mover arrival uniformly within $\pm1.2T$. Each model includes normalized observation age. We used one frozen checkpoint (seed 31), six geometric samples per control hold and a success criterion of arrival with sampled clearance of at least $0.025L$. We retained cases in which the visibility condition never occurred (9 nominal, 44 shifted).

We also reanalysed an earlier series where the design sampled the margin before imposing a minimum separation. We recomputed realized distances for 105 of 800 trials affected by that floor. Ranking the linear scores directly avoids ties created by clipping probabilities. The mean raw-unit AUC in those archived data was 0.787, with Brier score 0.503. Table 4 uses the new independent-distance design.

In the separate identification study, all methods received noisy ego motion. The delay estimator maintained hypotheses from zero to three ticks and projected motion through the estimated pending commands. The joint estimator additionally updated braking after informative decelerations subject to an uncertainty threshold. We checked clearance at step endpoints in this study.

### Statistical analysis

The motion-transfer archive contains 35,386 simulation episodes, including 864 replay episodes and 1,600 procedural crossing episodes. It also includes 5,264 historical records for comparison. The count describes computational work. A repeated run of one layout supplies no new independent environment.

For paired comparisons we first averaged repeated training fits within a scene and computed differences on matched scenes. We used 10,000 percentile bootstrap samples of environment seeds or BARN worlds, retaining associated courses, tasks, capability ranges and planner repeats together. Table 3 uses this clustering across tasks in place of the earlier layout-level intervals. The intervals condition on the evaluated fits and have no adjustment for multiple comparisons. The prediction analysis averages the two transfer directions, with test-case resampling conditional on each fitted predictor. We report simulator-specific rates and treat follow-up comparisons as exploratory.

<!-- page -->

### Prospective physical validation

**Primary question.** Can the same frozen policy navigate with real sensor data on a magnetic robot, a Limo and a Scout? We propose using checkpoint 31 on all three, with deterministic gating and no weight update. The primary contrast is frozen hybrid versus analytic hybrid within each robot. Planning at every step provides a second comparator. All three will use the same observations, constraints, local goal, planning budget per call and independent protective system on a given platform.

**Calibration and sensing.** Before the study, we will identify each chassis, measure its loaded footprint and estimate speed, acceleration, braking, actuator lag, observation age and command delay on separate calibration runs. We will quantify position and timing uncertainty. On held-out calibration trajectories, we will compare predicted and measured stopping distances in body lengths and report the fraction of stops that exceed the prediction. For the magnetic robot, we propose projecting segmented overhead images into body-centred rays, retaining the nearest visible surface per ray and masking occluded motion before tracking. For Limo and Scout we propose local range scans registered with odometry. We will estimate motion from successive observations. Independent reference tracking will be reserved for scoring. The final equipment, calibration errors, control rates and physical dimensions remain to be measured.

![Proposed physical task layouts, drawn before hardware testing.](hardware_design.png)

**Figure 4. Planned hardware tasks.** The green rectangle and star indicate the start and goal. The orange disc represents a moving surrogate. The diagrams illustrate intended layouts and contain no measured trajectories.

**Paired design.** Three tasks cover a static constrained turn, a visible crossing and a blind turn with a variable approach. In half the blind-turn layouts the crossing will be empty. We will vary the approach distance and the time of cross traffic independently and record the realized timing. The same normalized layout specification will be realized at each scale where feasible. Each layout will receive all three methods. We will balance their six possible orders within each platform, task and traffic condition. Twelve layouts per task and platform would require 324 runs. This is a planning estimate. We will finalize the sample size from pilot discordance and a prespecified precision target before collecting the main data.

**Endpoints.** The primary endpoint will require reaching the goal before the deadline, no intervention, no contact and a measured lower clearance bound above a prespecified fraction of body length. A pilot will establish measurement uncertainty and a resolvable common threshold. Platform protection limits will apply independently. We will report success counts and paired differences by platform, with layout resampling within task and traffic condition, plus contacts, interventions, timeouts, minimum gap, transit time and end-to-end latency. All assigned trials, including aborted and unscorable runs, will appear in the denominator and in a trial disposition table.

**Mechanism test.** On a separate set of blind crossings, we propose a factorial comparison with and without the neural $F_2$ input and with and without the startup limit. We will retain the braking check in all four conditions. Any limited command must be checked again before execution. We will compare speeds at first visibility, arrival order and empty-course delay. This follow-up and any larger vehicle will be reported separately.

<!-- page -->

## Data and code availability

The working repository contains the [episode archive](../../../motion_transfer/episodes.zip), [reproduction instructions](../../../motion_transfer/REPRODUCE.md), [paired contrasts](../../../motion_transfer/contrasts.csv), [initial benchmark tables](../tables/summary.json), [magnetic adaptation results](../tables/zhou_meta_ft_summary_zh.md) and [FleetWorld results](../tables/limo_scout_summary_zh.md). The [scale records](scale_pairs.csv), [paired wheeled-robot outcomes](fleet_pairs.csv) and [analysis script](../../../../examples/manuscript_transfer.py) reproduce Fig. 1 and the success contrasts in Table 3. Illustrative simulations show a [tracked turn](../gifs/gif1_irsim_gate_bend_vs_cold320.gif) and the [magnetic robot](../gifs/gif3_magrobot_6mm_zeroshot.gif). A permanent repository identifier, checkpoint release and physical data archive are pending.

## References

1. Fox, D., Burgard, W. & Thrun, S. [The dynamic window approach to collision avoidance](https://publications.ri.cmu.edu/storage/publications/pub_files/pub1/fox_dieter_1997_1/fox_dieter_1997_1.pdf). *IEEE Robotics & Automation Magazine* **4**, 23–33 (1997).
2. Williams, G. et al. [Information theoretic model predictive control, theory and applications to autonomous driving](https://arxiv.org/abs/1707.02342). arXiv 1707.02342 (2017).
3. Shah, D. et al. [GNM, a general navigation model to drive any robot](https://arxiv.org/abs/2210.03370). arXiv 2210.03370 (2022).
4. Wang, H., Tan, A. H., Fung, A. & Nejat, G. [X-Nav, learning end-to-end cross-embodiment navigation for mobile robots](https://arxiv.org/abs/2507.14731). arXiv 2507.14731 (2025).
5. Perez, E. et al. [FiLM, visual reasoning with a general conditioning layer](https://arxiv.org/abs/1709.07871). arXiv 1709.07871 (2017).
6. Han, R. et al. [IR-SIM, a lightweight declarative simulator for navigation learning and benchmarking](https://arxiv.org/abs/2606.08729). arXiv 2606.08729 (2026).
7. Perille, D., Truong, A., Xiao, X. & Stone, P. [Benchmarking metric ground navigation](https://arxiv.org/abs/2008.13315). arXiv 2008.13315 (2020).
8. Nair, A. et al. [DynaBARN, benchmarking metric ground navigation in dynamic environments](https://www.cs.utexas.edu/~xiao/papers/dynabarn.pdf).
9. Wang, F. et al. [STTRL-DVO, transformer-based reinforcement learning for robust dynamic target tracking in cluttered environments](https://doi.org/10.1109/TRO.2026.3701578). *IEEE Transactions on Robotics* (2026). [Implementation](https://github.com/fanghaow/STTRL-DVO).
10. Buckingham, E. [On physically similar systems, illustrations of the use of dimensional equations](https://doi.org/10.1103/PhysRev.4.345). *Physical Review* **4**, 345–376 (1914).
11. Schulman, J. et al. [Proximal policy optimization algorithms](https://arxiv.org/abs/1707.06347). arXiv 1707.06347 (2017).
12. tkkim-robot. [BR-MPPI software repository](https://github.com/tkkim-robot/br-mppi). GitHub.

## Author information

[Complete author contributions, funding, acknowledgements, competing interests and the final data availability statement before submission.]
