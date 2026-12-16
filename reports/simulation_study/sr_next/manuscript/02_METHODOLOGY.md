# Materials and methods

## Similarity of the normalized drive model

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

## Four channels on a common command grid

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


## Predicting and checking braking clearance

For each candidate we simulate the drive under $u$ for $H$, then under zero command until the two normalized speeds reach a tolerance of 0.01 in magnitude. The study configuration samples 12 intervals per phase and includes an additional zero-command period of $0.5T$. At each sample we advance obstacle points with constant inertial velocities expressed in the initial body frame and evaluate signed distances in the predicted body frame. If there are no points, both clearance channels saturate at one. The sampled minimum can miss a collision between samples, a change in obstacle velocity or a previously unseen obstacle.

In Fig. 1A, $(L,V)$ equals (0.003 m, 0.003 m/s) or (2.4 m, 1.2 m/s). The normalized rectangle has width 0.5, the required gap is 0.075 and the goal is $(4,0.5)$. Four stationary returns share a forward coordinate of 1.24. In Fig. 1B we compare each of five closed-loop runs with the corresponding 0.60 m run using the archived terminal code and number of steps.

## Policy and planner

The spatial branch applies two $3\times3$ convolutions with 16 and 32 channels and SiLU activations. A separate branch encodes 15 inputs comprising both ego speeds, goal distance and bearing encoded by sine and cosine, six drive parameters, aspect ratio, control interval and previous command pair. A 96-dimensional auxiliary embedding modulates the normalized spatial features. The fused representation predicts eight successive speed and yaw-rate pairs. The reference hybrid uses deterministic gating and frontier selection. Learned recurrent and feedforward decisions are separate comparisons.

The gate requires $F_2>\tanh(0.055/0.15)$ at all four grid corners enclosing the first command. It rejects near-stationary proposals far from the goal. When the best eligible progress exceeds 0.15, interpolated progress must reach at least 35% of that value. Nearby motion or dense returns close to the body trigger further trajectory checks using the richer observation. Stalling can also trigger planning. These tests screen candidate commands under the available model. They provide no guarantee for the executed trajectory.

On a planning step, the local guide fuses recent observations using odometry, searches a short-range occupancy grid and supplies a visible waypoint along the selected path. The default grid has $39\times39$ cells and uses up to 18 observations. The FleetWorld configuration uses a larger grid. MPPI evaluates perturbed command sequences, using 64 samples per iteration and two iterations in the matched controls. The planning horizon is eight steps in the IR-SIM and magnetic controls and twelve in the Jackal adapter. The analytic hybrid derives its first action directly from the field. The always-planning comparator invokes MPPI at each step without the neural initialization. Comparisons with these methods include differences in both proposals and planning.


## Training, ablations and adaptation

The matched retraining study used 248,714 demonstration frames from four sources. The mixture included 35,000 frames of navigation in clutter and training worlds, 116,987 of crossings and cut-ins, 74,733 of guided turns and 21,994 of synthetic moving-target pursuit. No magnetic simulator episodes were used in this stage. Each 512-frame batch drew 154, 128, 128 and 102 examples, respectively. We trained the command sequence regressor for 4,000 AdamW updates with a squared error objective, an initial learning rate of 0.0004, cosine decay and an exponential moving average with update weight 0.02.

We trained full, $F_1$-masked and $F_2$-masked variants for each of seeds 31, 47 and 83 using matched sampling schedules. A masked channel was zero throughout training and its input weights were zeroed at export. The independently computed field remained available to the controller. These nine fits are distinct from the original frozen checkpoints evaluated in Fig. 2A and B. We chose the second set of turn layouts after observing the first ablation result and replicated the three velocity-bearing comparisons there. Further tests with zero obstacle velocity, cut-ins and modified timing were exploratory.

For the startup intervention, we clipped only the selected forward command from above at 0.30 for holds beginning before normalized time one. This post-planning change can invalidate an earlier trajectory check. We scored the executed trajectory separately. The additional schedules accelerate or pause the mover after initialization. No traffic state enters the speed limit.

## Target-specific policy updates

We use **Safe-PPO** as the implementation name for an intervention-assisted variant of proximal policy optimization [11]. It updates 248,496 parameters in the auxiliary encoder, modulation, normalization, fusion and action head while the spatial encoder stays fixed. The deployed inputs and eight-command output are unchanged. During training, the controller samples the first command. If the check intervenes, the planner supplies the executed action and a target sequence. The policy-gradient objective uses samples without an override. Intervention samples contribute a weighted smooth $L_1$ imitation loss on the planner sequence. A squared prediction penalty anchors the adapted policy to the frozen one. The name denotes this training procedure and implies no formal safety guarantee.

The magnetic adaptation snapshots used 61,440–62,208 environment steps per fit, taking 55.24–95.67 s in the recorded runs. Continued STTRL-DVO used 60,003 additional steps. The native actor takes three frames of seven state features and 360 ranges, including ego motion, and returns a speed and yaw-rate pair. Its observation contains no per-return obstacle velocity. The simulator can use obstacle motion in its reward. The two approaches therefore differ in observation processing, training and online computation. The nominal 30,000-step FleetWorld snapshots comprise 34,501–35,562 steps on Limo and 30,966–32,262 on Scout Mini.


## Simulation protocols and endpoints

**IR-SIM.** Original turn seeds 920000–920047 and the two new groups 982000–982023 and 987000–987023 each span three courses and three held-out capability ranges. The eight-course evaluation uses seeds 921000–921023. The replay and new evaluations use planner salts 71023 and 73019, respectively. In the new controls, we restricted commands to forward motion, added $0.05L$ of planning padding and used adaptive subdivision with up to 512 subdivisions to bound swept clearance. The tracked interface supplies 12 boundary samples and true velocities for moving discs within $6L$, including hidden ones. The hit-conditioned interface requires at least one current matching ray. The visible interface supplies only hit samples, with simulator velocities or with velocities set to zero. The comparison also changes spatial sampling.

**BARN and DynaBARN.** The planar adapter uses 100 beams. We sampled every fifth static world from 0 to 295 with one planner seed and a precomputed route with 1.5 m lookahead. The dynamic set includes worlds 2, 6, …, 58 with three planner seeds and straight guidance. Internal geodesic guidance is disabled in that dynamic test. Validation worlds were held out from training but were used in earlier evaluations. We scored contact-free arrival with no recorded 2 cm clearance violation. These runs use the benchmark geometries outside the standardized Gazebo competition.

**Magnetic robot.** The nominal MagRobotNavGym body is 6 mm long. The motion study uses 40 seeds for each of four conditions involving dynamic obstacles, a moving goal, 0.2 s delay or a 9 mm body. The two-scan estimator uses successive ranges and ego motion. The combined tests use seeds 986000–986031. We verified matching initial geometry for the observation study and included obstacle velocities in the initial-state check for the combinations. Trajectories can diverge after reset. We retained all trials and used native success. A truncation can indicate a clearance breach before physical overlap. Different logging conventions preclude comparing raw training collision counts across methods.

**Wheeled robots.** FleetWorld models footprints of $0.322\times0.220$ m and $0.612\times0.580$ m. The four settings comprise clutter, a chicane, crossing traffic and simulated drive mismatch. We matched seeds 960000–960015 and initial scene identifiers within each body and setting. The hybrid receives 100 simulated beams with velocity labels. We include an analytic BR-MPPI comparator [12], a local EXACT variant (v8.6) and guided MPPI. The first two implementations run on GPU and the hybrid runs on CPU. Timing comparisons across these configurations would conflate computation and hardware.


## Crossing prediction and identification

For the procedural crossing test let $d$ be the programmed distance from the reveal line to the traffic centerline, $v_0^*$ the initial normalized speed and $\delta^*$ the normalized command delay. The candidate feature is

$$
M = d/L-\left[v_0^*(\delta^*+\lambda_v)
+\frac{(v_0^*)^2}{2\max(b^*,0.15)}\right].
$$

This scalar is a straight-line approximation distinct from $F_2$, which evaluates each candidate using the footprint and obstacle samples. We drew $d/L$ uniformly from 0.35 to 2.55. In a paired second run we shifted mover arrival uniformly within $\pm1.2T$. Each model includes normalized observation age. We used one frozen checkpoint (seed 31), six geometric samples per control hold and a success criterion of arrival with sampled clearance of at least $0.025L$. We retained cases in which the visibility condition never occurred (9 nominal, 44 shifted).

We also reanalysed an earlier series where the design sampled the margin before imposing a minimum separation. We recomputed realized distances for 105 of 800 trials affected by that floor. Ranking the linear scores directly avoids ties created by clipping probabilities. The mean raw-unit AUC in those archived data was 0.787, with Brier score 0.503. Table 4 uses the new independent-distance design.

In the separate identification study, all methods received noisy ego motion. The delay estimator maintained hypotheses from zero to three ticks and projected motion through the estimated pending commands. The joint estimator additionally updated braking after informative decelerations subject to an uncertainty threshold. We checked clearance at step endpoints in this study.

## Statistical analysis

The motion-transfer archive contains 35,386 simulation episodes, including 864 replay episodes and 1,600 procedural crossing episodes. It also includes 5,264 historical records for comparison. The count describes computational work. A repeated run of one layout supplies no new independent environment.

For paired comparisons we first averaged repeated training fits within a scene and computed differences on matched scenes. We used 10,000 percentile bootstrap samples of environment seeds or BARN worlds, retaining associated courses, tasks, capability ranges and planner repeats together. Table 3 uses this clustering across tasks in place of the earlier layout-level intervals. The intervals condition on the evaluated fits and have no adjustment for multiple comparisons. The prediction analysis averages the two transfer directions, with test-case resampling conditional on each fitted predictor. We report simulator-specific rates and treat follow-up comparisons as exploratory.


## Prospective physical validation

**Primary question.** Can the same frozen policy navigate with real sensor data on a magnetic robot, a Limo and a Scout? We propose using checkpoint 31 on all three, with deterministic gating and no weight update. The primary contrast is frozen hybrid versus analytic hybrid within each robot. Planning at every step provides a second comparator. All three will use the same observations, constraints, local goal, planning budget per call and independent protective system on a given platform.

**Calibration and sensing.** Before the study, we will identify each chassis, measure its loaded footprint and estimate speed, acceleration, braking, actuator lag, observation age and command delay on separate calibration runs. We will quantify position and timing uncertainty. On held-out calibration trajectories, we will compare predicted and measured stopping distances in body lengths and report the fraction of stops that exceed the prediction. For the magnetic robot, we propose projecting segmented overhead images into body-centred rays, retaining the nearest visible surface per ray and masking occluded motion before tracking. For Limo and Scout we propose local range scans registered with odometry. We will estimate motion from successive observations. Independent reference tracking will be reserved for scoring. The final equipment, calibration errors, control rates and physical dimensions remain to be measured.

![Proposed physical task layouts, drawn before hardware testing.](hardware_design.png)

**Figure 4. Planned hardware tasks.** The green rectangle and star indicate the start and goal. The orange disc represents a moving surrogate. The diagrams illustrate intended layouts and contain no measured trajectories.

**Paired design.** Three tasks cover a static constrained turn, a visible crossing and a blind turn with a variable approach. In half the blind-turn layouts the crossing will be empty. We will vary the approach distance and the time of cross traffic independently and record the realized timing. The same normalized layout specification will be realized at each scale where feasible. Each layout will receive all three methods. We will balance their six possible orders within each platform, task and traffic condition. Twelve layouts per task and platform would require 324 runs. This is a planning estimate. We will finalize the sample size from pilot discordance and a prespecified precision target before collecting the main data.

**Endpoints.** The primary endpoint will require reaching the goal before the deadline, no intervention, no contact and a measured lower clearance bound above a prespecified fraction of body length. A pilot will establish measurement uncertainty and a resolvable common threshold. Platform protection limits will apply independently. We will report success counts and paired differences by platform, with layout resampling within task and traffic condition, plus contacts, interventions, timeouts, minimum gap, transit time and end-to-end latency. All assigned trials, including aborted and unscorable runs, will appear in the denominator and in a trial disposition table.

**Mechanism test.** On a separate set of blind crossings, we propose a factorial comparison with and without the neural $F_2$ input and with and without the startup limit. We will retain the braking check in all four conditions. Any limited command must be checked again before execution. We will compare speeds at first visibility, arrival order and empty-course delay. This follow-up and any larger vehicle will be reported separately.
