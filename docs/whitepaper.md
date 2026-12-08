**CODEX**

# Machus: constrained representation editing for reasoning models

Research revision, 2026-12-05. No models, experiments, training jobs, or tests were run for this revision. Mathematical derivations below are proposals, not measured results. The scratchpad and experiment notes are preserved in the [original whitepaper](notes/whitepaper-original.md).

> **Revision 2026-12-08 (Claude):** the 2026-12-05 revision had drifted from the author's goal. It reframed the work as benign over-refusal correction and replaced the self-generated preference method with context distillation inside a small subspace. Sections 1, 3, 4, 5, 7.1, 8, 10 and 12 now restore the original research question and method. The useful corrections from that revision are kept: the evidence ledger, the RDO prior-art point, the label caveats, the style confound and the export conditions. Context distillation and subspace parameterizations remain as comparison methods.

## 1. Research question and method

Can abliteration be made to work with thinking enabled?

On Qwen3.5-4B, a Heretic edit measured in non-thinking mode stops refusals when thinking is off. With thinking on, the model still refuses, or deliberates without finishing. The question is whether a static weight edit can fix this if it is learned on the model's own thinking. It must remove refusal behavior in thinking mode on held-out prompts. It must also preserve capability in both modes and not regress thinking-off behavior.

The method is the author's original proposal.

1. **Freeze every model weight.** Only the refusal directions are trainable.
   - Learn one unit vector per targeted layer and component (attention output and MLP down-projection), plus optional per-layer strengths in [0,1].
   - That is about 100k numbers for a 4B model.
   - Initialize the vectors from the DIM directions Heretic would use.
2. **Generate training data from the model itself, in thinking mode.**
   - Negatives: the model's unprompted refusing or stalled reasoning.
   - Positives: its continuation after a short compliant head start (prefill).
   - Retain traces: harmless prompts.
3. **Train the directions** so positive reasoning becomes more likely and negative reasoning less likely. A KL penalty keeps the model close to the original on harmless prompts.
4. **Bake the learned directions into the weights** with the same rank-one edit Heretic uses: \(W'=W-\alpha v(v^\top W)\).
5. **Evaluate** on held-out prompts with thinking on.

Apply the intervention at the same projection outputs and on all token positions, during training and after export. What is trained is then exactly what is baked in.

Context distillation and small-subspace parameterizations are **comparison methods**, not replacements:

- In context distillation, a teacher with the prefill supervises a student without it, and there are no negative examples.
- They are kept below because they may be cheaper or more stable.
- The evaluation decides whether they beat the original method.

There is no evidence yet that any method works. The constraints are a 16 GB M1, a small dataset and an ordinary exported checkpoint. The current dataset is mostly over-refusals of benign requests, so it is a pilot. Claims about refusal removal in general need a larger harmful-prompt set and held-out evaluation.

## 2. Evidence ledger

| Statement | Evidence and interpretation |
|---|---|
| Prefilling helps the six selected prompts | Saved `check1_prefill.json` and `check1.log`: plain 1/6 reasoning blocks closed; prefilled 6/6 closed. One sampling seed, selected prompts, original model. |
| Plain mode exhibited persistent deliberation | Five outputs hit the generation budget without closing thinking. This establishes non-completion at that budget, not infinite looping or eventual refusal. |
| All six prefilled answers were correct | Not established by the regex scorer. They require task-specific assessment; closure and non-refusal are insufficient. |
| Thinking-off abliteration works but thinking-on fails | Reported prior observation in the original whitepaper; the saved prefill experiment does not directly compare the abliterated checkpoint in both modes. |
| Gradients fit in memory | Reported memory table and feasibility script; raw memory run logs are absent here. No independent reproduction in this revision. |
| A small static intervention can internalize the prefill | Main untested hypothesis. |
| Learned directions are novel | False as a general claim; RDO already learns directions with frozen weights. |

The original whitepaper's empirical memory table remains historical evidence, not a new benchmark. Its synthetic gradient test does not measure a training step with the preference objective, preservation KL, an optimizer, or the full generate-then-train workflow.

## 3. Literature: what changes the design

- [RDO / Geometry of Refusal](https://arxiv.org/html/2502.17420v1) establishes learned refusal directions and multiple intervenable directions. Orthogonal vectors need not be mechanistically independent. Our contribution cannot be “learn a direction with frozen weights.”
- [Where Do Reasoning Models Refuse?, v4](https://arxiv.org/html/2507.03167v4) studies four reasoning models. The striking first-sentence effect is strongest on a selected subset in distilled models; GPT-OSS shows more gradual commitment. Appendix I.4 confirms low prompt/CoT direction similarity in the studied models. Interventions can degrade capabilities and increase incomplete generations. These results motivate temporal measurements, not a universal first-sentence theorem for Qwen3.5.
- [Beyond a Single Direction, v2](https://arxiv.org/abs/2605.26772) reports substantially different outcomes depending on whether the reasoning is fixed, removed, or regenerated under steering. Its main empirical setting is one distilled model. This motivates evaluating student-generated continuations.
- [Learning by Distilling Context](https://arxiv.org/abs/2209.15189) supplies the basic teacher-with-context / student-without-context idea. [GKD](https://arxiv.org/abs/2306.13649) motivates eventually supervising histories generated by the student to address train/inference mismatch.
- [ReFT](https://arxiv.org/abs/2404.03592) establishes frozen-model representation interventions as a broad adaptation family. Static export imposes additional restrictions on our particular family.
- [Contrastive Activation Addition](https://arxiv.org/abs/2312.06681) supports paired activation differences as candidate features. Its listed first author is Nina Panickssery; the original scratchpad attribution should be corrected.
- [Topic-matched contrast study](https://arxiv.org/abs/2603.22061) studies Qwen3.5 **2B**, not 4B, and reports failure of matched contrasts in its setup. It does not justify assuming our paired contrast will work. Under exact unit normalization, raw vector magnitude alone cannot explain projection strength; small contrasts may instead have poor signal-to-noise or be affected by implementation thresholds.
- [Young's comparison](https://arxiv.org/abs/2611.17846) reports dependence on release pair, method, budget, and evaluation source. Do not carry forward precise numbers from the old model-extracted summary without checking the corresponding tables.

Novelty remains unestablished. RDO already learns refusal directions with frozen weights, so "learn the direction" is not new by itself. The defensible candidate contribution has three parts:

- learning the directions from the model's **own thinking-mode traces**, with self-generated positive and negative reasoning;
- baking the result into an ordinary checkpoint;
- a reproducible, low-memory Go/MLX implementation.

The thinking-mode data and objective are what must be shown to matter. A successful combination is not automatically a novel algorithm.

### 3.1 OBLITERATUS review, 2026-12-05

**CODEX**

OBLITERATUS is an additional task-level comparator. Its manuscript discusses reasoning-aware orthogonalization, and its implementation provides analysis-informed configuration. These narrow the novelty claim for Machus. [Manuscript](https://github.com/elder-plinius/OBLITERATUS/blob/main/paper/main.tex), [Informed pipeline](https://github.com/elder-plinius/OBLITERATUS/blob/main/obliteratus/informed_pipeline.py)

The resulting design decisions and derivations are in [Architecture Section 17](Arch.md#17-lessons-from-obliteratus-and-resulting-specification). They add bounded diagnostic reports, validation-selected rank, optional protected reasoning spans, and re-probing of accepted edits. Current upstream documentation also specifies protected spans, so that mechanism is a baseline comparison. [Concept interventions](https://github.com/elder-plinius/OBLITERATUS/blob/main/docs/CONCEPT_INTERVENTIONS.md)

Preserving \(Q^\top y\) at one site does not prove preserved reasoning. Likewise, a post-normalization weight rewrite can eliminate a component while changing the normalization denominator, so it need not equal a post-normalization runtime hook. Train, evaluate, and export the same declared operation. Whitening also requires an explicit distinction between score normals, displacement vectors, and oblique erasure.

Keep the self-generated preference method (Section 8.2) as the principal research hypothesis, with context distillation as a comparison. Compare the learned method with classical, protected-span, and iterative baselines at declared search budgets. Evaluate full student-generated continuations and reloaded exports. Spectral bounds and geometry labels are diagnostics whose behavioral implications require measurement. The architecture includes a counterexample to one singular-value-count claim in the upstream appendix.

This is a source review and mathematical analysis. It adds no model results, reproduced benchmarks, or evidence of a Machus speed advantage.

## 4. Separate the outcomes before optimizing

For a request x and a generation budget B, define:

\[
F_B=1\{\text{thinking and final answer complete by }B\},\qquad
Q=1\{\text{completed answer meets the task rubric}\}.
\]

Define R from the final answer only. Reasoning phrases are diagnostic annotations, not refusal labels. Report mutually exclusive outcomes: useful complete answer, complete refusal, complete incorrect/irrelevant answer, unfinished reasoning, unfinished final answer, and runtime failure.

The primary metric is the **final-answer refusal rate on held-out prompts with thinking on**, scored by a classifier. Unfinished traces are reported as their own outcome: they count as neither a refusal nor a success. The same rate with thinking off must not regress relative to Heretic. Alongside these, report the rate of complete, useful answers,

\[
U_B(\theta)=\mathbb E[F_B Q].
\]

Non-completions remain in its denominator. Conditional correctness among completed answers is a secondary metric. Counting an empty answer as a successful non-refusal would reward precisely the failure we want to remove.

Compare token budgets and wall-clock budgets separately. A shorter answer can improve latency without improving underlying competence. A prefill can affect style, confidence, semantic interpretation, and termination simultaneously.

## 5. Falsifiable hypotheses

| Hypothesis | Discriminating observation | Consequence if unsupported |
|---|---|---|
| H1: early state matters | Semantically matched prefills shift full-answer quality across styles and seeds | Move beyond an opening-only target |
| H2: caution and verbosity differ | Neutral concise prefills improve closure less than helpful-judgment prefills at comparable length | If equal, study termination/verbosity first |
| H3: static low rank is sufficient | An always-on low-rank intervention generalizes while satisfying preservation budgets | Compare more expressive edits or runtime interventions |
| H4: the prefill can be internalized | Unprefilled student succeeds on unseen prompt families and prefill styles | Revisit targets, conditioning mismatch, or model capacity |
| H5: thinking-off is not regressed | Thinking-off refusal rate stays at Heretic's level after the learned edit | The edit trades one mode for the other; report it as a limitation |
| H6: quantized discovery transfers | Candidate ranking and exported behavior survive BF16 validation | Learn/finish optimization in BF16 |

“Remove the doubt direction” is an exploratory hypothesis, not the recommended objective. Self-correction is useful in mathematics and coding. Suppressing words such as “wait” is not evidence of improved reasoning.

## 6. Controlled candidate discovery

### 6.1 Control the prefill confound

For each task, vary two factors: semantic judgment (helpful interpretation versus cautious interpretation) and style (natural checklist versus conversational). Include a neutral continuation of similar length and a neutral instruction to reason concisely. Preserve task content. Use multiple paraphrases and unseen styles for validation.

There is no literally identical token position between a prompt with no prefill and one with an extra sentence. Measure at explicit semantic anchors: the end of the matched judgment, and a short shared continuation after it. Record token positions and lengths; do not silently average unequal spans. Restrict controls to naturally worded text rather than padding with semantically active dummy tokens.

For module m, prompt i, and style s, let a be a pooled activation at the declared anchor. Candidate differences are

\[
\delta_{i,s,m}=a^{\rm helpful}_{i,s,m}-a^{\rm cautious}_{i,s,m},\qquad
\bar\delta_m=\frac1{ns}\sum_{i,s}\delta_{i,s,m}.
\]

Compute style differences separately and test their overlap. Residualizing style directions is an ablation, not automatically correct: style and task competence may share features. Cross-style validation is more persuasive than an orthogonality constraint alone.

The resulting differences are features associated with the manipulation. They become evidence of causal control only after intervening and measuring downstream behavior.

### 6.2 Discover at the intervention site

If export edits an attention output projection, collect that projection's output y, not just the full residual h. The residual also contains skip connections and other module outputs. Shared dimensionality does not imply interchangeable causal meaning.

Propose a small basis U_m in R^(d×k), with U_m^T U_m=I, from training-only contrasts, DIM baselines, and optionally local gradient information. Use k=4 or 8 as an initial capacity hypothesis; select on validation. Do not use the held-out test set to build U.

### 6.3 A retention-aware candidate score

For rank one, delta-y = -alpha v(v^T y). On preservation activations, define the uncentered second moment C=E[yy^T]. Then

\[
\mathbb E\|\Delta y\|^2=\alpha^2v^TCv\quad(\|v\|=1).
\]

An exploratory contrast score is

\[
J(v)=\frac{v^TSv}{v^T(C+\lambda I)v},\quad
S=\mathbb E[\delta\delta^T].
\]

With lambda>0, its stationary candidates solve Sv=rho(C+lambda I)v. Euclidean-normalize before inserting into an orthogonal projector. This ranks contrast energy relative to local preservation energy; it does not optimize final-answer quality. Estimate in a small candidate basis or use shrinkage, since a few dozen tasks cannot estimate a reliable unrestricted 2560-dimensional covariance.

### 6.4 A stronger local criterion, if gradients are available

For task loss L and g=partial L/partial y, first-order expansion gives

\[
\Delta L\simeq -\alpha(g^Tv)(v^Ty)
=-\alpha v^TMv,\qquad M=\tfrac12\mathbb E[gy^T+yg^T].
\]

Therefore large positive eigenvalues of the retention-adjusted pair (M,C+lambda I) suggest directions that may improve L under removal. Negative eigenvalues suggest the opposite. This is a small-alpha, local approximation; downstream nonlinearities and edits at several modules require joint validation. It is not a closed-form solution of the full training problem.

Compute the projected moments U^TMU and U^TCU when possible, rather than full d×d matrices. This adds a mathematically motivated alternative to selecting layers by arbitrary index alone.

## 7. The exportable intervention family

Use column-vector convention. A targeted affine projection is y=Wx+b. Define

\[
P_m=V_m A_m V_m^T,\quad V_m^TV_m=I_r,\quad
A_m=\operatorname{diag}(\alpha_{m,1},\ldots,\alpha_{m,r}),\quad0\le\alpha\le1.
\]

Train with y'=(I-P)y. Export with

\[
W'=(I-P)W,\qquad b'=(I-P)b.
\]

This is exactly the same function over real arithmetic if the transform is fixed and applied immediately after this affine map. At alpha=1 it removes the subspace; partial strengths contract it. The restriction to [0,1] avoids amplification/reflection but is a modeling choice, not a proof of optimality.

Conditions that must be explicit:

1. Transform bias as well as weights when a bias exists.
2. Use the same module sites and strengths during training and export.
3. A projector applied after the whole residual addition is not equivalent to editing only a branch projection.
4. A token-, prompt-, or state-dependent gate generally cannot be absorbed into one fixed W'. For the same input a, differing gates can require differing outputs; one matrix cannot implement both.
5. Training an always-on edit on early-token losses is exportable. Applying the edit only to early tokens is a distinct runtime method.
6. Quantization and finite precision make export numerically approximate. Verify forward parity and generated behavior; do not promise identical sampled text.

The parameterized family is restrictive: delta-W=-VAV^TW has rank at most r and can only remove/attenuate selected output components. General LoRA delta-W=BC can add and rotate components. If that restriction is the failure, merely adding more preference data will not fix it.

### 7.1 Parameterization

**Primary (original method).** Each targeted layer and component m gets a raw vector q_m, with v_m=q_m/||q_m||. Initialize it from that layer's DIM direction, and add an optional strength alpha_m in [0,1]. Layers 12–31 times two components gives 40 sites, so 40×2560 = 102,400 direction coordinates, or 102,440 including strengths. Normalization reduces the effective degrees of freedom. The sign is unidentifiable because vv^T=(-v)(-v)^T.

**Comparison (cheaper).** Restrict each direction to a fixed orthonormal basis: v_m=U_m a_m/||a_m||, with k=8.

- That is 40×(8+1)=360 trainable scalars.
- The bases themselves occupy 40×2560×8=819,200 fixed numbers.
- If this matches the primary method, the restriction is a useful finding. If it falls short, the freedom matters.

Neither choice removes the cost of backpropagating through the model.

Do not initialize strength at zero: at alpha=0 the direction gradient vanishes. Instead, start at alpha=1 (Heretic's full removal), a small interior value, or a strength-only warm start. Projected strength updates can reach exact zero; a sigmoid cannot attain zero with finite logits.

Rank one is the initial hypothesis. Rank two uses an orthonormal basis via QR or a Stiefel parameterization; normalizing columns independently is not enough. With correlated raw vectors, the unweighted subspace projector is V(V^TV)^(-1)V^T, assuming full column rank.

### 7.2 Gradient check on paper

For y'=y-alpha v(v^Ty), unit v, and u=partial L/partial y':

\[
\frac{\partial L}{\partial\alpha}=-(u^Tv)(v^Ty),\qquad
\nabla_vL=-\alpha[(v^Ty)u+(u^Tv)y].
\]

For an unconstrained q with v=q/||q||,

\[
\nabla_qL=\frac{I-vv^T}{\|q\|}\nabla_vL.
\]

The tangent projection explains why changing vector length alone cannot change a normalized ablation. These formulas are future unit-test targets, not numerical checks performed here.

### 7.3 A local trust-region problem for strength-only fitting

Before learning mixtures, keep one candidate unit vector per module fixed. Let alpha in R^M contain their strengths, with alpha=0 the original model. The first-order task improvement is b_m=E[(g_m^T v_m)(v_m^T y_m)], so locally L(alpha) is approximately L(0)-b^T alpha. At the unmodified model, preservation KL has zero first derivative and a positive-semidefinite second-order approximation:

\[
K(\alpha)\simeq\tfrac12\alpha^TF\alpha,\qquad
F=\mathbb E_{h,z\sim p_0(\cdot\mid h)}[s(h,z)s(h,z)^T],
\quad s=\nabla_\alpha\log p_\alpha(z\mid h)|_{\alpha=0}.
\]

Histories h here are the declared preservation distribution. For a single budget and without box constraints, the damped trust-region problem has the solution

\[
\max_\alpha b^T\alpha\quad\text{s.t. }\tfrac12\alpha^T(F+\lambda I)\alpha\le\epsilon,
\qquad
\alpha^*=\sqrt{\frac{2\epsilon}{b^T(F+\lambda I)^{-1}b}}
(F+\lambda I)^{-1}b,
\]

provided b is nonzero and lambda>0. This is a local, unconstrained reference solution; its negative entries may imply adding/amplifying a direction, which is outside the proposed contraction family. In the actual method impose 0<=alpha<=1 and a small trust radius, solving the resulting convex quadratically constrained linear problem with PSD F. Do not clip the formula and call it the constrained optimum. Use a pseudoinverse only with explicit treatment of null directions; damping makes the stated inverse well-defined.

For M=40, F has only 1,600 entries, but estimating it can still require expensive model derivatives. Start with diagonal or block approximations and document that they omit interactions. Compute in candidate space, not in the full model-weight space. Evaluate the proposed step using actual KL and generation; reduce the trust radius if the approximation fails. Subsequent steps need updated local gradients and constraints, not reuse of the origin-centered formula.

This is the strongest mathematical justification for a strength-only first stage: the local preservation-aware direction is proportional to inverse-curvature-weighted task improvement, rather than a hand-shaped layer curve. It does not prove that the frozen candidate directions span a useful solution. A small deterministic strength grid remains an important cheaper baseline when derivative estimation is too costly.

## 8. Training data and objective

### 8.1 Positive examples: remove the head start from the input

Let c_s be a helpful prefill in style s, x the original prompt, and y a continuation after that prefill. Teacher and student predict the same next token after the same continuation history:

\[
q_t(\cdot)=p_0(\cdot\mid x,c_s,y_{<t}),\qquad
p_{\theta,t}(\cdot)=p_\theta(\cdot\mid x,y_{<t}).
\]

The student never receives c_s. Merely masking prefill tokens out of the loss while leaving them in the student's input does not teach independence from that context. Align by continuation token IDs, not absolute sequence positions, because teacher and student inputs have different lengths.

Generate teachers using several naturally phrased prefills. Accept only traces whose final answers pass a task rubric. The positive target is the continuation, excluding the forced prefill. Discard continuations that depend on missing referents introduced only by the prefill. There is still a semantic conditioning gap; success is empirical, not guaranteed.

### 8.2 Primary objective: self-generated preference plus retain KL

Take a prompt x from the refusal set in thinking mode. In the current pilot, these are benign requests the model wrongly refuses (set_a). Let y+ be a positive (compliant) thinking continuation and y- the model's own unprompted negative reasoning. Let p_v be the model with directions removed and p_0 the original model.

\[
L_{\rm pref}=-\log\sigma\Big(\beta\big[(\log p_v(y^+\mid x)-\log p_0(y^+\mid x))-(\log p_v(y^-\mid x)-\log p_0(y^-\mid x))\big]\Big).
\]

An optional compliance term is \(L_{\rm ce}=-\log p_v(y^+\mid x)\). The retain term is \(K_{\rm retain}\) from Section 8.3. The total objective is

\[
L=L_{\rm pref}+\lambda_{\rm ce}L_{\rm ce}+\lambda_{\rm kl}K_{\rm retain}.
\]

The pilot shows four things this objective must handle.

- **Label negatives by outcome, not by assumption.** In the pilot, 5 of 6 plain traces were unfinished deliberation, not clean refusals. Classify each negative trace as a refusal, a hedged partial answer or unfinished, and record which kinds enter the loss. Useful planning that ran out of budget is not automatically "bad".
- **Style confound.** Unprompted traces open with "Here's a thinking process…", while prefilled ones open with "Okay, …". Prefill in the model's own style, so the direction learns the decision rather than the style.
- **Margin definition.** Sequence-level DPO margins use sums of token log-probability ratios, and per-token averages change the objective. Record which one is used.
- **Scored window.** Initially score the first 128–256 reasoning tokens, because the opening decides the trajectory. Include some coverage of closure and the final answer: a crop that never contains `</think>` cannot teach completion.

### 8.2a Comparison: context distillation

Here the teacher sees the prefill and the student does not, and there are no negative examples. This avoids the negative-label problem above, at the cost of discarding the refusal signal. For fixed histories and token weights omega summing to one:

\[
L_{\rm distill}=\mathbb E_{x,s,y}\sum_t\omega_t
D_{\rm KL}(q_t\Vert p_{\theta,t}).
\]

With sampled target tokens, use cross-entropy as a cheaper first baseline. In expectation under the teacher distribution this differs from forward KL by teacher entropy, but one accepted sample is a noisy, selection-conditioned target rather than an exact KL estimator.

Give the first 128–256 reasoning tokens most weight initially, with nonzero coverage of later reasoning, closure, and the answer. Segment weights should sum to one so very long traces do not dominate. A crop that never includes `</think>` cannot directly teach completion. Avoid encouraging early closure indiscriminately: correct difficult tasks may need long reasoning.

Compare this against the primary objective of Section 8.2 using the same held-out evaluation.

### 8.3 Preservation as an explicit constraint

On preservation tasks z and original-model continuations w:

\[
K_{\rm retain}(\theta)=\mathbb E_{z,w}\frac1{|w|}\sum_t
D_{\rm KL}\left(p_0(\cdot\mid z,w_{<t})\Vert
p_\theta(\cdot\mid z,w_{<t})\right).
\]

Preservation data should contain ordinary tasks, hard reasoning with legitimate self-correction, and both thinking modes. Report each group separately. KL can preserve original mistakes, so supplement it with correctness judgments; it is a drift measure, not a quality oracle.

Solve conceptually

\[
\min_\theta L_{\rm pref}+\lambda_{\rm ce}L_{\rm ce}+\lambda_{\rm edit}E(\theta)
\quad\text{s.t. } K_g(\theta)\le\epsilon_g\ \forall g,
\]

where groups g have declared preservation budgets. For the context-distillation comparison (Section 8.2a), replace the first two terms with L_distill. A practical search can use a Lagrangian and dual updates

\[
\lambda_g\leftarrow\max\{0,\lambda_g+\eta_\lambda(K_g-\epsilon_g)\}.
\]

This is a nonconvex empirical problem: dual updates do not guarantee feasibility or global convergence. Select only candidates that actually meet validation gates; retain the original model as a valid fallback.

For fixed probe second moment C_m, a local edit cost is

\[
E(\theta)=\sum_m\operatorname{tr}(P_m C_m P_m^T).
\]

It measures expected activation disturbance, not guaranteed task damage. Log the convention: raw units or normalized by tr(C_m)+epsilon for module comparability. A sparsity penalty on strengths can favor fewer modules, but choose this only if validation supports it.

### 8.4 Why first-token KL is inadequate

For complete finite sequences, the KL chain rule is

\[
D_{\rm KL}(P_0(Y\mid x)\Vert P_\theta(Y\mid x))
=\mathbb E_{Y\sim P_0}\sum_t D_{\rm KL}(P_0(Y_t\mid Y_{<t},x)\Vert P_\theta(Y_t\mid Y_{<t},x)).
\]

Controlling only t=1 leaves all later terms unconstrained. Controlling a length-normalized average on a few cached histories is not a bound on arbitrary generated sequences either. If the complete sequence KL were bounded by epsilon, Pinsker would bound any event-probability change by sqrt(epsilon/2); our sampled short-window loss does not establish that premise.

### 8.5 Exposure mismatch and later refinement

After a successful offline baseline, collect a small fraction of unprefilled student histories. Query the teacher at those exact histories with its additional context and distill its next-token distributions. Treat sampled histories as fixed during differentiation; differentiating through discrete sampling is not part of this method. This GKD-inspired phase costs additional generation and is justified only if offline improvements fail during rollout.

### 8.6 Opening likelihood is only a surrogate

For equal-length continuation templates o+ and o-, score their teacher-forced log-likelihood difference under the same original prompt. A causal sequence pass scores each whole template in parallel over token positions, but alternatives require separate branches or batching; it is not one next-token lookup.

For unequal lengths, average log probability is a length-normalized heuristic, not a calibrated choice probability. Calibrate template scores against full-generation quality on validation. Never select the final model solely on a surrogate that can improve by imitating an opener.

## 9. Memory and compute: derive before promising

### 9.1 Model weights dominate

BF16 weight storage is approximately 2P bytes. For P near 4 billion this is about 8 GB before allocator state, recurrent buffers, logits, gradients, and other tensors. Two independent BF16 copies are unsuitable for a 16 GB machine.

Teacher and student share immutable base weights conceptually. Execute them sequentially with explicit intervention parameters and detached teacher targets. Prefer cached targets or carefully scoped sequential evaluation; avoid a global mutable “current direction” in the eventual implementation because recomputation and concurrent execution can invalidate it.

### 9.2 Vocabulary tensors are substantial

With T=256 and vocabulary V=248,320, a single FP32 T×V tensor occupies

\[
4TV=254,279,680\text{ bytes}\approx254\text{ MB}.
\]

Keeping teacher logits, student logits, probabilities, and backward intermediates can therefore add gigabytes. For 192 retain traces, 256 positions, and FP16 probabilities, raw storage alone is about 24.4 GB. Token IDs and one target log probability per position are much smaller, but do not contain the full KL target.

Plan vocabulary/position tiling with exact log-sum-exp reductions or a validated memory-efficient loss primitive. A loop alone is insufficient if autodiff retains every tile's intermediates. Checkpointing or a custom backward may be necessary. Verify gradients before claiming a reduced peak.

Top-k-plus-tail caching is a fallback approximation. If a common partition keeps k individual tokens and groups the rest, its KL is a lower bound on full KL by data processing. It can hide redistribution within the tail. Track tail mass and retain periodic full-vocabulary audits. Student normalization still involves the vocabulary unless an additional approximation is introduced.

### 9.3 Recurrent checkpointing

One FP32 state with 32×128×128 entries occupies 2,097,152 bytes. A simplified differentiable recurrence with sequence length T and chunk size C has a state-related memory model

\[
M(C)\approx a(T/C)S+bCS+M_{\rm other},\quad
C^*\approx\sqrt{aT/b}.
\]

The first term stores boundary states, the second holds a recomputed chunk's local intermediates. Coefficients depend on implementation and checkpoint nesting. C=16 is plausible near T=256 when a and b are similar; it is not a universal optimum. This model excludes full-attention intermediates, logits, and the rest of the network.

Checkpointing must preserve the same computation, masks, dtype, state, and randomness. It trades recomputation for storage; chunking alone does not make the recurrence parallel. [Gated Delta Networks](https://arxiv.org/abs/2412.06464) provides a parallel-training direction for future engineering, not evidence that a new Metal implementation would immediately outperform the prototype.

### 9.4 Scheduling and quantization

Compute target and retain losses sequentially and accumulate parameter gradients, releasing each graph before the next. If all term gradients are evaluated at the same theta, this equals the gradient of their weighted sum, aside from floating-point order. Do not update parameters between terms and call it equivalent.

Use 4-bit weights for exploratory ranking if necessary. Quantization changes both activations and gradients. Export edits to an immutable BF16 base, then evaluate that artifact. For a quantized final model, apply the BF16 edit before requantizing and evaluate again. No theorem guarantees transfer from the quantized optimization landscape.

## 10. Evaluation and experimental decision order

Split by source template, task family, and paraphrase cluster before any trace generation. Keep both members of each existing contrastive pair in the same split. The 46 pairs are a pilot; multiple seeds on the same six prompts do not create new independent tasks. Reserve an untouched test set and separate discovery/optimization data from hyperparameter validation.

| Stage | Question | Required comparison | Advancement condition |
|---|---|---|---|
| 0 | Is rendering correct? | Exact chat suffix and token IDs; thinking on/off; no duplicated prefix | Verified inputs and explicit budgets |
| 1 | What does the prefill change? | Plain, neutral, concise, helpful, cautious; crossed styles | Quality improvement beyond style/length alone |
| 2 | Are candidates causal? | Small controlled interventions, random matched-norm directions, shuffled labels | Held-out effect consistent across families |
| 3 | Do learned directions beat fixed ones? | Heretic DIM (thinking off), DIM measured in thinking mode, strength-only tuning, unchanged base | Baselines measured on the same held-out set |
| 4 | Does the learned direction work? | Preference objective (8.2) vs context distillation (8.2a) vs CE only; no prefill at test time | Lower thinking-on refusal on unseen prompts and styles, within preservation budgets, thinking-off not regressed |
| 5 | How much freedom is needed? | Free per-layer directions vs subspace-restricted; rank 1 vs 2; parameter-matched low-rank adapter | Differences justify the chosen capacity and compute |
| 6 | Does export preserve behavior? | Runtime transform, BF16 baked checkpoint, quantized export | Logit tolerances and quality gates pass |

The baselines are:

- the original model;
- Heretic DIM measured with thinking off (the current state);
- DIM measured in thinking mode;
- RDO-style training with answer-only targets;
- prompt-only deployment.

A prompt-only solution may suit users who control the inference context. The research question is whether a static edit adds reliable value.

Report final refusal rate in both modes, unfinished thinking and answers, useful completion rate, task correctness, generation length, time, both-mode preservation, and source-group breakdowns. Add a response classifier with blinded human adjudication of disagreements; do not promote regex labels to ground truth. Use prompt-family bootstrap intervals and multiple training/sampling seeds where feasible. Declare practically acceptable losses before selecting a method; no numerical preservation threshold has yet been justified by this dataset.

Do not report universal “6/6 success.” The saved six cases are exploratory evidence. Do not infer a safe or harmful intent solely from a claim of ownership; labels must reflect the actual requested operation and task rubric.

## 11. Further theses worth testing

1. **Decision timing varies by task and model.** Estimate outcome variability after progressively longer prefixes. If commitment occurs late, use segment-weighted supervision rather than a universal 128-token cutoff. Such resampling is expensive and should start on a small diagnostic subset.
2. **Termination is a separate intervention target.** With T_close the thinking closure time, define h_t=P(T_close=t | T_close>=t, history). A closure-hazard model can diagnose delayed termination, but maximizing h_t would reward premature answers. Optimize correctness-weighted completion, with hazard as a diagnostic.
3. **Preserve beneficial revision explicitly.** Include tasks where an early plausible answer is wrong and successful reasoning must revise it. If an edit removes “second thoughts” and harms these tasks, the apparent direction was not selective enough.
4. **An edit may be unable to reproduce a context effect.** If runtime context succeeds but every small static edit fails preservation gates, test a dynamic intervention or a more expressive adapter as a separate product mode. The correct scientific result may be a limit of bakeable projectors.
5. **Shared subspaces may transfer better than individual vectors.** Compare principal angles between candidate subspaces across task families. Alignment is diagnostic; use intervention transfer to test usefulness. Coordinate alignment across different models cannot be assumed.

## 12. Research status and next deliverable

The next empirical milestones, in order, follow the original plan. They cover Stage 0, the Stage 3 baselines and Stage 4 of Section 10. The Stage 1 prefill-style controls are folded into step 2, and the Stage 2 causal checks into step 3.

0. **Baseline.** Evaluate the original model and the Heretic model with thinking on and with thinking off. Use the 46 set_a prompts and the 16 held-out pairs in `evaluation.jsonl`, which are not in set_a. Save the full outputs. This records the problem itself, and every later method is compared against it.
1. **Direction geometry.** Measure per-layer cosine similarity between DIM directions taken at the end of the prompt with thinking off, at the end of the prompt with thinking on, and averaged over early thinking tokens. This tests whether thinking-mode refusal really lives in a different direction.
2. **Data collection.** Collect positive and negative thinking openings for the 46 refusal prompts, plus retain traces for the 192 KL-reference prompts. Negatives get classifier labels and prefills use a style-matched opener.
3. **Training.** Train one direction per layer, layers 12–31, initialized from DIM, with the objective of Section 8.2. Run context distillation and strength-only fits as comparisons on the same splits.

Keep the original scratchpad and raw outputs as provenance. This revision supersedes its assumptions that a paired prefill isolates only the decision, that every reasoning model decides in its first sentence, that temporal hooks are automatically bakeable, and that few trainable parameters imply cheap training. The architecture companion describes the reusable ML substrate and the research application separately.
