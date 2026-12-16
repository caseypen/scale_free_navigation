# Results

## A change in scale preserves the field when normalized dynamics agree

We express positions in body lengths $L$ and time in units of $T=L/V$, where $V$ is the reference maximum forward speed. Each entry in the $11\times11$ grid refers to a pair of normalized forward and yaw commands. Matching the dimensionless dynamics, body shape, observations, current motion and goal makes the field independent of the original units. Changing the braking limit at fixed geometry can change the field substantially.

![The braking channel at matched scale and reduced braking authority, with five-scale outcome counts.](scale_field.png)

**Figure 1. Similarity in command space.** **A**, the first two panels use the same normalized scene, initial forward speed $0.7V$ and dimensionless braking limit $b^*=1.50$. All four channels agree to within $10^{-12}$ in this numerical example. Reducing $b^*$ to 0.45 changes the region of commands with positive predicted clearance. Brown indicates a predicted breach of the clearance margin, green a positive margin. **B**, an independent closed-loop rescaling series. Outcome and step-count agreement use the 600 mm run of each layout as reference. A matching step count need not imply a matching trajectory.

In the rescaling series, each of 144 layouts was simulated at five body lengths spanning an 800-fold range. Arrival rates varied from 88.19% to 88.89%. At 3 mm, 143 of 144 trials matched the reference terminal outcome, but only 132 matched its step count. Small differences in the simulation can therefore change decisions without changing the final outcome. This experiment tests similarity under rescaling. Actual robots can have different dimensionless response times, braking limits and sensing delays.

## From a field to one control decision

For each fitted policy, the same weights were used across the frozen evaluations. A convolutional network with feature-wise linear modulation (FiLM) [5] reads the four channels and 15 auxiliary variables. It outputs eight pairs of normalized commands. The hybrid controller checks the first command against the field and, in selected states, checks the sequence against denser observations. It executes the accepted command or invokes MPPI, which can use the predicted sequence to initialize planning. Only one command is executed before sensing again. We refer to these two computations as the proposal and the planner.


## Learned proposals and local guidance on tracked turns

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

## Planning frequency and latency

In a separate single-core CPU benchmark, the seed-31 hybrid averaged 4.63 ms over 3,085 decisions in 36 tracked episodes. Median, 95th and 99th percentiles were 4.64, 9.20 and 12.44 ms. The analytic hybrid averaged 4.65 ms, the neural proposal alone 2.09 ms and guided MPPI with 320 samples 8.49 ms. Calling the planner less often did not always reduce mean computation time. These measurements exclude acquisition, tracking, communication and actuation.


## Transfer depends on which obstacles the robot observes

We held the original policy weights fixed and varied the information available to the controller. On the same 216 new IR-SIM turn layouts, strict arrival fell from 631/648 runs with nearby tracks (97.38%) to 302/648 (46.60%) when moving discs were included only after a current ray hit. Replacing these discs with visible samples carrying simulator velocities gave 298/648 (45.99%). Setting those velocities to zero gave 28/648 (4.32%). The cost of restricted visibility depended on the task. Across a separate eight-course test with velocity-labelled hits, the hybrid reached 86.17% [83.85, 88.37] on 576 layouts, 1.79 pp [−0.52, 4.17] above the earlier hybrid.

![Cross-simulator results, neural input ablations and braking prediction.](../../../motion_transfer/transfer.png)

**Figure 2. Transfer across tasks and observation interfaces.** **A, B**, success with frozen weights, an analytic proposal or planning at every step. Bars on points indicate 95% intervals. **C**, paired changes after retraining with the neural braking input masked. The controller retained its braking check. **D**, mean Brier scores for predicting crossing success across two simulated bodies. Each model includes observation age. Lower scores indicate more accurate probability estimates.

In a planar Jackal simulation using BARN geometries [7], the frozen controller achieved 178/180 strict arrivals across 60 worlds. Both failures occurred in world 255. Each comparator succeeded in 59/60 worlds. Across 15 DynaBARN worlds [8], adding current hit velocities increased frozen success from 29.63% to 83.70% (+54.07 pp [32.59, 74.07]). Planning at every step achieved 93.33%, a 9.63 pp advantage [2.22, 19.26] over the hybrid, which called MPPI on 22.18% of steps averaged across episodes.

For a simulated magnetic robot [9] on four tasks, the frozen controller achieved 91.04% with matched obstacle velocities, 88.54% with estimates from two scans and 91.67% with velocities set to zero. The estimated motion changed success by −3.12 pp [−7.29, 0.63] relative to zero velocity. The value of estimating motion therefore varied substantially across these tests.


## Braking information has different effects on proposals and on the hybrid

The braking channel $F_2$ estimates the minimum clearance after executing a command and then braking. A hidden obstacle cannot contribute to that estimate. To test how the policy uses it, we retrained three sets of policies with the full field, with $F_2$ masked or with the instantaneous clearance-rate channel $F_1$ masked. The hybrid always used all four channels for its own checks.

On the first 216 visible-turn layouts with simulator velocity labels, removing $F_2$ reduced standalone policy success from 19.75% to 7.25%. In the hybrid, it raised success from 45.22% to 87.35%. Removing $F_1$ yielded 47.22%. On 216 further layouts, the full and $F_2$-masked hybrids achieved 49.54% and 88.73% (+39.20 pp [31.02, 47.07]). Collisions fell from 30.71% to 3.40%. With nearby tracks, the same ablation reduced success from 94.91% to 92.13%. The difference between the two ablation effects was 41.98 pp [33.02, 51.08]. With visible hits and all obstacle velocities set to zero, masking improved success from 0.77% to 30.71%. Most trials still failed.

![Success before and after limiting initial forward command on three crossing schedules.](../../../motion_transfer/timing.png)

**Figure 3. An early speed limit recovers much of the observed gain.** Each pair uses the same 216 layouts. The limit was applied to the selected forward command for the first $T$ after reset. Vertical bars show 95% intervals across environment seeds.

The mean first forward command on visible turns was $0.689V$ with all inputs and $0.307V$ without neural $F_2$. This suggested an exploratory intervention. Limiting the initial command to $0.30V$ increased full hybrid success to 89.20% and analytic success to 90.74%. With the same limit applied to both learned variants, the gain from masking fell to 4.48 pp [−1.70, 12.04], 2.16 pp [−1.23, 6.17] with accelerating traffic and 2.01 pp [−3.86, 8.80] with pausing traffic. These intervals allow residual differences. The generator links the first crossing to the starting state, so a slower approach can change arrival order. This intervention cannot identify an internal neural mechanism.


## Adaptation adds a smaller gain than comparisons with other controllers suggest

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


## A braking margin predicts risk within a timing distribution

We asked whether the distance remaining after a nominal stop could predict success across bodies. A procedural crossing simulation used one set of equations with two parameter sets representing a 6 mm body and a 0.60 m vehicle. We fitted logistic models in each direction, testing on the other body without recalibration. The clearance margin was computed from the programmed geometry and initial speed. It can differ from the clearance available when a mover first becomes visible.

**Table 4. Predicting crossing success across simulated bodies.** Each cell gives the mean area under the receiver operating characteristic curve (AUC) and Brier score across two transfer directions. Each direction uses 400 test cases. Distances were drawn independently of stopping distance. The shifted condition changes the time of cross traffic while holding the predictors fixed within each pair.

| Predictor with observation age | Nominal timing | Shifted timing |
|:------------------------------------------|----------------:|---------------:|
| Normalized separation | 0.897 / 0.155 | 0.809 / 0.205 |
| Separation minus stopping distance | 0.923 / 0.117 | 0.827 / 0.185 |
| Separate distance and stopping coefficients | 0.928 / 0.114 | 0.828 / 0.195 |

Shifting the mover's arrival by up to $1.2T$ changed 177 of 800 paired outcomes. For negative margins, the number of successes increased from 0/102 to 11/102. A negative value means that the nominal straight stop would extend beyond the crossing line. Whether the other body occupies that line at the same time matters. This explains why the margin can improve probability estimates while failing as a universal decision threshold.

In a separate simulated mismatch test with 720 paired cases, confidence-gated online identification improved arrival by 30.42 pp [25.42, 35.42] over fixed nominal parameters. Its advantage over delay compensation alone was 0.42 pp [−2.92, 3.61]. Both regimes imposed a fixed two-step command delay. These data leave the incremental contribution of updating braking parameters uncertain.

## Physical transfer across three robots (prospective)

**Results pending.** No physical trial contributes to the abstract, figures or numerical results above. Table 5 reserves space for the prespecified primary comparison. The proposed design appears in Materials and methods.

**Table 5. Hardware results to be collected.** Enter strict successes over all assigned trials for each method, the paired frozen minus analytic difference and its interval. Report interventions and contacts separately by method. Dashes indicate missing measurements.

| Physical robot | Measured length | Frozen | Analytic | Guided MPPI | Difference (pp) [95% interval] |
|:-----------------|--------:|------:|--------:|------:|------------------------:|
| Magnetic robot | — | — | — | — | — |
| Limo | — | — | — | — | — |
| Scout | — | — | — | — | — |

**Figure 5 (reserved for physical results).** Show calibrated views of the three arenas, paths in body lengths, paired success differences, intervention counts and speed aligned to first visibility. Include an occluded failure and an empty crossing selected by a declared rule.
