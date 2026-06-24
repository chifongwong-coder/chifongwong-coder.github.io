---
title: "Effective Dimension and Structured Redundancy in LLMs"
description: "Why over-parameterized models can be heavily compressed after training."
date: 2026-06-15
category: "Deep Learning"
draft: false
---

*Why over-parameterized models can be heavily compressed after training.*

A modern large language model carries hundreds of billions of parameters, and soon, routinely, trillions. And yet a striking fact keeps recurring across the literature: for any *given* task, the number of degrees of freedom that actually matter is very small. You can fine-tune a 70-billion-parameter model by moving it along a rank-8 subspace. You can throw away three-quarters of the bits in every weight and barely notice. You can activate about a tenth of a Mixture-of-Experts network per token and lose little. You can average two independently fine-tuned checkpoints and get a model that often inherits both their skills.

These are not separate effects but the *same* effect seen at different layers of the stack. Each one discovers structured redundancy and cashes it in. This redundancy is not a defect of our training pipelines waiting to be engineered away. It is a central reason deep learning generalizes. Over-parameterization is what lets a model learn well, and only *after* it has learned well can the result be compressed.

## The thesis

> The *effective information dimension* that carries any specific capability in an LLM is orders of magnitude smaller than the model's nominal parameter count. This gap is not waste but the visible signature of the causal chain **over-parameterization → flat minima → strong generalization**. Every "efficiency miracle" (LoRA, MLA, 4-bit quantization, distillation, MoE, model merging) is the same operation: locating the low-dimensional structure that a particular function actually occupies, and dropping everything else.

The key word is *effective*. Nominal dimension is what the architecture declares. Effective dimension is what the task uses. The field of model efficiency is the empirical science of the ratio between the two, and that ratio is consistently and reliably large.

"Effective dimension" is not a single scalar but a family of related-but-distinct measures: the intrinsic optimization dimension of fine-tuning ([Aghajanyan et al., 2020](#ref-aghajanyan-2020)), the rank of the weight delta ([Hu et al., 2021](#ref-hu-2021)), the bits per weight a function tolerates, the active-parameter fraction of a conditional-compute model, and the count of near-orthogonal task directions a model can hold. These quantities are not identical, and they need not coincide in any given case; what is striking is that they correlate strongly in practice. The thesis is therefore structured low-dimensionality with several measures pointing the same way, not one number that all the methods read off.

## Five forms of redundancy

Redundancy is a single phenomenon, but it appears in five distinguishable forms. Each corresponds to a lever the field has learned to pull, and each maps onto a concrete, deployed method.

| Form | Lever (the operation) | Deployed method | What redundancy it exploits |
| --- | --- | --- | --- |
| Directional | Confine the weight delta to a tiny subspace | LoRA | Fine-tuning's update lives in a low-rank subspace of the pretrained weights |
| Dimensional | Project KV onto a low-dimensional latent and reconstruct | MLA (KV compression) | The Key/Value side is redundant across heads while the Query side stays diverse |
| Numerical | Round weights to few bits | 4-bit quantization (GPTQ, AWQ) | A flat basin tolerates low-precision rounding; only ~1% of channels are salient |
| Capacity | Transfer topology to a small model; activate few experts per token | Distillation, MoE | Capacity is conditionally redundant: most parameters are irrelevant to most inputs |
| Solution-space | Average or arithmetic-combine task deltas | Model merging (DARE, TIES) | Task deltas are sparse and near-orthogonal, so they mostly do not interfere |

### 1. Directional redundancy: the update lives in a tiny subspace

When you fine-tune a pretrained model, the *delta* between the new weights and the old ones is almost entirely low-dimensional. This is why LoRA works, and the usual explanation ("low rank saves parameters") describes the *what*, not the *why*.

LoRA works because the information delta of adaptation already lives in an extremely low-dimensional subspace of the pretrained weight space ([Hu et al., 2021](#ref-hu-2021)). A rank of 8 frequently suffices to match full fine-tuning. Concretely the update factors as ΔW = B A, where B is d×r and A is r×k with r ≪ d, k, so the trained parameters fall from d·k to r·(d+k). The implication is that the overwhelming majority of the parameter updates in a full fine-tune are redundant: they carry no task-specific information that the rank-8 projection didn't already capture. A closely related measure, the *intrinsic dimensionality* of fine-tuning ([Aghajanyan et al., 2020](#ref-aghajanyan-2020)), agrees without being the same quantity (intrinsic dimension counts the degrees of freedom an optimizer needs; rank counts the dimensions a weight delta spans, and the two coincide only empirically). There exists a low-dimensional reparameterization of fine-tuning that is as effective as the full parameter space: optimizing only ~200 parameters reaches 90% of full-fine-tuning performance on MRPC for RoBERTa. Critically, *larger pretrained models have lower intrinsic dimension* after a fixed number of pretraining updates. Pretraining pays the dimensional cost in advance; "pre-training implicitly minimizes intrinsic dimension," in their words.

<svg viewBox="0 0 600 320" role="img" aria-labelledby="fig-lora-title fig-lora-desc" width="100%" style="max-width:560px;height:auto;display:block;margin:1.5rem auto;font-size:14px;">
  <title id="fig-lora-title">LoRA low-rank decomposition of the weight update</title>
  <desc id="fig-lora-desc">A large frozen weight matrix W is updated by a delta that factors into a tall thin matrix B of shape d by r and a wide thin matrix A of shape r by k, with r far smaller than d and k, so the trainable parameters occupy only a thin slice of the full square.</desc>
  <rect x="40" y="70" width="180" height="180" fill="none" stroke="currentColor" stroke-width="2"/>
  <text x="130" y="166" text-anchor="middle" fill="currentColor">W (frozen)</text>
  <text x="130" y="58" text-anchor="middle" fill="currentColor" font-size="13">d x k</text>
  <text x="248" y="166" text-anchor="middle" fill="currentColor" font-size="20">+</text>
  <text x="430" y="58" text-anchor="middle" fill="currentColor">&#916;W = B A</text>
  <rect x="300" y="70" width="40" height="180" fill="none" stroke="currentColor" stroke-width="2"/>
  <text x="320" y="166" text-anchor="middle" fill="currentColor" font-size="13">B</text>
  <text x="320" y="270" text-anchor="middle" fill="currentColor" font-size="13">d x r</text>
  <text x="362" y="166" text-anchor="middle" fill="currentColor" font-size="20">&#183;</text>
  <rect x="384" y="70" width="180" height="40" fill="none" stroke="currentColor" stroke-width="2"/>
  <text x="474" y="95" text-anchor="middle" fill="currentColor" font-size="13">A</text>
  <text x="474" y="130" text-anchor="middle" fill="currentColor" font-size="13">r x k</text>
  <text x="474" y="210" text-anchor="middle" fill="currentColor" font-size="13">r &#8810; d, k</text>
</svg>

LoRA freezes W and learns only the update ΔW = B A. Because the rank r is far below d and k, the trainable factors B and A occupy a thin slice of the full square, so the update lives in a tiny subspace.

The implication is that adaptation is not "learning a new function" but selecting a point on a low-dimensional manifold of functions the pretrained model already implicitly contains.

### 2. Dimensional redundancy: diversity on Query, redundancy on KV

Attention exhibits an asymmetry: the Query side benefits from *diversity* (many heads asking different questions), while the Key/Value side is heavily *redundant* across heads. Call it "diversity on the Query side, redundancy on the KV side."

This asymmetry predicts why the two dominant families of KV compression behave so differently. MQA and GQA reduce the number of KV heads outright, which means they are cutting *function*, and quality tends to degrade because you have removed capacity, not just slack. DeepSeek's Multi-head Latent Attention (MLA) instead projects the KV representation into a low-dimensional latent vector and reconstructs it on the fly ([DeepSeek-AI, 2024](#ref-deepseek-2024)). The paper reports this cuts the KV cache by 93.3% relative to the same team's dense DeepSeek 67B *while improving over standard MHA on quality*. That last clause matters most: a compression method that *raises* quality is removing slack, not function. MLA is **compressing redundancy** while head-reduction is **cutting function**. The fact that MLA can shrink the cache by an order of magnitude without the quality collapse that aggressive head-reduction causes is evidence that the KV side was structured-redundant all along: redundant *enough* to be projected onto a latent rather than merely pruned away.

### 3. Numerical redundancy: the bits don't matter because the basin is flat

Take a model trained in 16-bit precision and round every weight to 4 bits. You have discarded three-quarters of the numerical information in every parameter, which should be catastrophic. In practice the degradation is often negligible: GPTQ pushes 175B-parameter models to 3–4 bits with negligible accuracy loss ([Frantar et al., 2022](#ref-frantar-2022)), and AWQ shows that *protecting only ~1% of (activation-salient) weight channels* is enough to keep error small ([Lin et al., 2023](#ref-lin-2023)), which is itself a statement that the other 99% are numerically slack.

"Neural nets are robust to noise" is true but shallow. The sharper WHY offered here is a proposed mechanism, not a proven theorem, and it is geometric: the loss landscape around a well-trained solution is unusually *flat* in most directions, so quantization does not move you to a worse function. It moves your foot to a nearby grid point *inside the same basin of attraction* (the same low-loss valley the optimizer settled into). Low-precision rounding is a perturbation, and a flat minimum is by definition a region where perturbations barely change the loss (the flat-vs-sharp-minima generalization picture goes back to [Keskar et al., 2017](#ref-keskar-2017)). On this reading, quantization robustness and flat minima are closely tied: two views of the same underlying compressibility. The curvature is not uniform, though. AWQ's finding that protecting ~1% of channels suffices says the basin is sharply curved along a salient few directions while flat along the rest, which is why those channels need protecting in the first place. The redundancy is structured, not isotropic, and a small salient subset still carries most of the function. A competing account reaches the same salient-channel prediction from a different direction: if features are stored in superposition along near-orthogonal directions, then both low-bit rounding and low-rank projection are cheap precisely because most directions carry little function, while the few that do are exactly the channels AWQ protects.

### 4. Capacity redundancy: distillation and MoE

A large model, in the course of training, explores the topology of the data manifold: where the clusters are, where the decision boundaries bend, which directions are noise. **Distillation** transfers a map of that topology to a small model ([Hinton et al., 2015](#ref-hinton-2015)). Soft targets carry the relative structure over wrong answers (the "dark knowledge") and act as an implicit regularizer, smoothing away the teacher's overconfident idiosyncrasies. The student is not merely imitating; it is learning from a curriculum the teacher paid full price to discover.

**Mixture-of-Experts** attacks redundancy from the compute side. DeepSeek-V2's 236B total / 21B active design ([DeepSeek-AI, 2024](#ref-deepseek-2024)) activates under 10% of parameters per token. The architecture is, in effect, asserting that *most parameters are irrelevant to most inputs*, that capacity is conditionally redundant. MoE doesn't shrink the model; it refuses to *pay* for the parts of the model a given token doesn't need.

### 5. Solution-space redundancy: model merging

This is the most counter-intuitive form. Take two checkpoints fine-tuned from the same base model on *different* tasks, and simply average their weights. The merged model often inherits *both* skills, with no training at all. Two distinct facts have to hold for this to work, and the argument is clearer if we keep them apart.

**Why the averaged model is still a good model at all.** Because both checkpoints started from the same pretrained initialization, they tend to land in the *same* low-loss basin: you can interpolate between them without the loss spiking. This is *linear mode connectivity*, a statement about the *geometry* of the loss landscape, in which the fine-tuned solutions occupy one connected, well-behaved region.

**Why the average keeps *both* skills instead of the two updates cancelling.** Each task's update (the delta from the base weights) is *sparse* and *small*: DARE shows you can drop 90–99% of a delta's parameters and rescale the rest with no measurable loss ([Yu et al., 2023](#ref-yu-2023)). Different tasks' deltas also point in *largely* different directions, so they mostly don't interfere. *Mostly* is the operative word: they overlap enough that naive averaging does degrade, which is exactly why TIES-Merging first trims redundant entries and reconciles sign disagreements before merging ([Yadav et al., 2023](#ref-yadav-2023)). The need for that cleanup is itself evidence that the deltas are *compressible and near-orthogonal*, not perfectly disjoint.

There is a limit to how far the merging lever and the low-rank lever can be pulled at once. Low-rank compression and merging look like two faces of the same redundancy, but the two can interfere. [Alipour & Amiri, 2025](#ref-alipour-2025) show that applying conventional merging to weights that have *already* been low-rank compressed causes severe degradation, and propose recovering the individual task models from a shared basis instead of collapsing them into one set of weights. The near-orthogonality that makes naive averaging "free" is a property of the *full* deltas; once you compress those deltas into a low-rank form, the directions are no longer spread out enough to stay out of each other's way, and the free lunch is withdrawn. Redundancy is one phenomenon, but the levers that cash it in are not all simultaneously compatible.

Model merging is the cleanest *demonstration* of the thesis, because it spends no gradient steps. That weight arithmetic yields a working model proves only the *first* fact: connectivity, a shared benign basin. *Low effective dimension* is the *second* fact, and it is supplied by the merge-specific evidence (DARE's droppable deltas, TIES's sign-aligned core, the near-orthogonality of task directions), not by the bare fact that averaging works. Connectivity and low effective dimension are distinct properties: merging gives the first for free, and argues the second from the *structure* of the deltas.

## Why it's true: over-parameterization → flat minima → compressibility


Why is the effective dimension so much smaller than the nominal one? The causal story runs in one direction, and it is important to get the direction right, because it explains why we can't simply skip the over-parameterization.

**Over-parameterization buys a large exploration space.** With far more parameters than the task strictly requires, gradient descent has an enormous number of low-loss configurations to settle into. Crucially, in this regime the minima that SGD finds are overwhelmingly *flat*: wide basins rather than sharp pits. This is partly selection (sharp minima are unstable under SGD's noise and get filtered out) and partly counting (flat regions occupy vastly more volume).

<svg viewBox="0 0 600 300" role="img" aria-labelledby="fig-minima-title fig-minima-desc" width="100%" style="max-width:540px;height:auto;display:block;margin:1.5rem auto;font-size:14px;">
  <title id="fig-minima-title">Flat minimum versus sharp minimum</title>
  <desc id="fig-minima-desc">Two loss basins reaching a similar low value: a wide, shallow-walled flat minimum and a narrow, steep sharp minimum. A horizontal step of the same size barely raises the loss in the flat basin but jumps sharply in the sharp basin.</desc>
  <line x1="64" y1="48" x2="64" y2="244" stroke="currentColor" stroke-width="1.5"/>
  <line x1="64" y1="244" x2="572" y2="244" stroke="currentColor" stroke-width="1.5"/>
  <text x="56" y="54" text-anchor="end" fill="currentColor">loss</text>
  <text x="568" y="262" text-anchor="end" fill="currentColor">weight space</text>
  <text x="180" y="40" text-anchor="middle" fill="currentColor">flat minimum</text>
  <text x="452" y="40" text-anchor="middle" fill="currentColor">sharp minimum</text>
  <line x1="64" y1="214" x2="572" y2="214" stroke="currentColor" stroke-width="0.75" stroke-dasharray="5 5" opacity="0.4"/>
  <path d="M 96 70 C 140 70, 160 212, 180 214 C 200 212, 220 70, 264 70" fill="none" stroke="currentColor" stroke-width="2"/>
  <path d="M 418 70 C 438 70, 446 212, 452 216 C 458 212, 466 70, 486 70" fill="none" stroke="currentColor" stroke-width="2"/>
  <circle cx="180" cy="214" r="3" fill="currentColor"/>
  <line x1="180" y1="214" x2="214" y2="210" stroke="currentColor" stroke-width="1.4"/>
  <circle cx="214" cy="210" r="3" fill="currentColor" opacity="0.5"/>
  <circle cx="452" cy="216" r="3" fill="currentColor"/>
  <line x1="452" y1="216" x2="486" y2="120" stroke="currentColor" stroke-width="1.4"/>
  <circle cx="486" cy="120" r="3" fill="currentColor" opacity="0.5"/>
</svg>

A flat and a sharp minimum reaching the same low loss. In the flat basin a small step in weight space barely changes the loss, so many parameter settings encode the same function and the solution can be quantized, low-rank-projected, or merged with little damage. In the sharp basin the identical step sends the loss climbing, so the function is pinned to precise weights and resists compression.

**Flat minima generalize.** This is the standard PAC-Bayes[^pacbayes] / minimum-description-length[^mdl] intuition: a flat minimum is one that can be specified with few bits, because nearby parameter settings are equally good and you don't need to pin the weights precisely. Low description length ⇒ better generalization. This intuition has recently been turned into a theorem for exactly the regime the thesis cares about: [Zakerinia et al., 2025](#ref-zakerinia-2025) derive the first *non-vacuous* PAC-Bayes generalization bounds for deep multi-task networks, by combining random expansion, weight compression, and PAC-Bayesian analysis, and show that high-accuracy multi-task solutions occupy a far smaller intrinsic dimension than single-task learning needs. The handwave between "low intrinsic dimension" and "good generalization" is now a derived bound, not just an analogy, and it lands directly on the case where one model carries several capabilities at once. (One caveat: "flatness" is not a coordinate-free quantity. [Dinh et al., 2017](#ref-dinh-2017) showed you can *reparameterize* a network, rescaling its weights in a way that leaves the input→output function identical (e.g. multiply one layer by 10 and divide the next by 10), and thereby make the very same minimum look arbitrarily 'sharp,' so naive flatness is a heuristic, not a theorem. The PAC-Bayes version survives this objection only when flatness is measured in a *parameterization-aware* way, one that is not fooled by such rescalings. The argument here therefore rests on this intuition rather than on a formal proof.)

**Flat minima are compressible by construction.** Here the loop closes. A flat minimum is a region where many parameter configurations yield the same function. That is the *definition* of redundancy. Quantization, low-rank adaptation, pruning, and merging are all just different ways of choosing a *cheaper representative* of the flat region you already landed in. The lottery-ticket hypothesis ([Frankle & Carbin, 2019](#ref-frankle-2019)) is a related compressibility phenomenon (sparse and init-dependent rather than low-rank or flat, but telling the same story): inside the over-parameterized network there exists a small subnetwork that, trained in isolation from its original initialization, matches the whole. The winning ticket is the low-effective-dimension core that the over-parameterized lottery was needed to *find*, not to *contain*.

Stated in rate-distortion[^ratedistortion] terms: training operates in a high-rate regime to find a good function; once found, the function tolerates heavy lossy compression because it sits in a low-distortion-sensitivity region. You cannot run the compression *first* because, before training, you don't know which low-dimensional region is the good one. The over-parameterized search is the cost of finding it.

## Three consequences

These are pulled out of the flow because they bear most directly on practice.

**1. "Bigger = easier to quantize" is true, but it is *not* the whole truth, and the missing variable is undertraining.** The familiar version has one variable: larger models have flatter minima and more *distributed* codes (information spread redundantly across many weights rather than concentrated in a few), so they degrade more gracefully under low-bit quantization, while smaller models have less slack to spend. The model-size half checks out empirically: across 1500+ checkpoints, quantization-induced degradation *shrinks* with model size ([Ouyang et al., 2024](#ref-ouyang-2024)). But the same study adds the second variable it leaves out: degradation *grows* with training tokens. A model trained on far more data has *spent* its numerical slack; the flat-basin headroom is consumed by training, not granted by scale alone. Scaling Laws for Precision ([Kumar et al., 2024](#ref-kumar-2024)) reaches the matching conclusion from the training side: post-training-quantization damage rises with pretraining data, to the point where additional data can become *actively harmful* if you intend to quantize, and there is a finite compute-optimal precision rather than an "arbitrarily low bits are fine" regime. This is not confined to post-training quantization either: a QAT scaling law ([Chen et al., 2025](#ref-chen-2025)) fits quantization error as a function of model size, data, and group size, and finds the same direction of effect, error falling with parameters but *rising* with training tokens, so the tokens-spend-your-slack relationship carries over from quantize-afterward to train-while-quantizing. So the full picture is two-dimensional: robustness scales *up* with parameters and *down* with tokens-per-parameter. "Bigger is easier to quantize" is shorthand that silently assumes fixed training intensity; today's heavily-overtrained small models are the worst case, which the one-variable view mispredicts. This is a genuine limit on the numerical-redundancy claim, not a footnote.

<svg viewBox="0 0 600 340" role="img" aria-labelledby="fig-quant-title fig-quant-desc" width="100%" style="max-width:560px;height:auto;display:block;margin:1.5rem auto;font-size:14px;">
  <title id="fig-quant-title">Quantization degradation versus model size, for two training intensities</title>
  <desc id="fig-quant-desc">Quantization-induced degradation falls as model size grows, shown by two downward curves. The heavily-trained curve sits above the lightly-trained one across the whole range, because more training tokens per parameter spend the model's numerical slack.</desc>
  <line x1="90" y1="40" x2="90" y2="270" stroke="currentColor" stroke-width="1.5"/>
  <line x1="90" y1="270" x2="560" y2="270" stroke="currentColor" stroke-width="1.5"/>
  <text x="34" y="155" text-anchor="middle" fill="currentColor" transform="rotate(-90 34 155)">quantization degradation</text>
  <text x="325" y="300" text-anchor="middle" fill="currentColor">model size (parameters)</text>
  <path d="M 120 90 C 220 150, 320 195, 540 230" fill="none" stroke="currentColor" stroke-width="2.5"/>
  <path d="M 120 175 C 220 215, 320 240, 540 256" fill="none" stroke="currentColor" stroke-width="2.5" stroke-dasharray="6 5"/>
  <line x1="380" y1="62" x2="416" y2="62" stroke="currentColor" stroke-width="2.5"/>
  <text x="424" y="67" text-anchor="start" fill="currentColor" font-size="13">heavily trained</text>
  <line x1="380" y1="92" x2="416" y2="92" stroke="currentColor" stroke-width="2.5" stroke-dasharray="6 5"/>
  <text x="424" y="97" text-anchor="start" fill="currentColor" font-size="13">lightly trained</text>
</svg>

Quantization degradation falls as models grow, but the heavily-trained curve sits above the lightly-trained one everywhere: more tokens per parameter spend the numerical slack that scale provides, so today's overtrained small models are the worst case.

**2. Training and inference have opposite redundancy needs.** Training *needs* redundancy: the large exploration space is what lets SGD find flat minima in the first place. Inference can *shed* it: the function you ended up with occupies a thin slice of that space, and serving it doesn't require the scaffolding that built it. This is why "train big, then compress" out-competed "train small directly" for a decade: because the two are not rival strategies for the same goal but methods matched to two phases with opposite requirements. Native low-bit training, discussed in point 3, is what puts this reading under pressure: if a model never needs the redundant exploration phase, the two-phase picture loses its footing.

**3. BitNet b1.58 is quietly destabilizing the whole picture.** Native low-bit *training* (training directly in *ternary* precision, with weights restricted to three values, −1, 0, +1, rather than training in high precision and quantizing afterward) challenges the claim that over-parameterization is *essential*. BitNet b1.58 ([Ma et al., 2024](#ref-ma-2024)) and the from-scratch BitNet b1.58 2B4T ([Ma et al., 2025](#ref-ma-2025), a 2B-parameter model trained on 4T tokens) report quality on par with full-precision models of the same size. If a model can be trained at ~1.58 bits and reach competitive quality, then the high-precision exploration phase may never have been necessary; it may be an artifact of immature training methodology rather than a law of nature. One important caveat keeps this from settling the question: BitNet keeps high-precision *latent* weights and gradients during training and only the *forward* weights are ternary, so the high-rate search arguably still happens, just in a different place. The open question stands: is "waste-first" a fundamental feature of learning, or just the only method we have known how to make work?

There is also a concrete *floor* to numerical redundancy, which the bits-don't-matter framing tends to leave unstated. A unified 1-to-4-bit quantization study, ParetoQ ([Liu et al., 2025](#ref-liu-2025)), finds a sharp learning transition between 2 and 3 bits: at 3 bits and above, the fine-tuned model stays close to its original pretrained distribution (it is shedding slack), while at 2 bits and below the learned representations change drastically (it is relearning the function). On their Pareto frontier, ternary, 2-bit, and 3-bit are all comparable and all beat both 4-bit and binary. So the slack does not thin out smoothly to zero; it runs out at a measurable boundary around 2–3 bits, which is also roughly where BitNet's 1.58-bit regime sits, on the far side of the transition where representations are being learned rather than merely rounded.

## What remains open

Several questions follow from this picture, and none is settled.

The deepest is whether the over-parameterized search is truly necessary or merely the only recipe that has worked so far. If the good solutions occupy a low-dimensional manifold, there ought to be a way to train *on* that manifold directly rather than wasting capacity and compressing afterward. Native low-bit training is the live test of this: BitNet ([Ma et al., 2024](#ref-ma-2024); [Ma et al., 2025](#ref-ma-2025)) trains close to ternary precision and reaches competitive quality, which suggests the high-precision phase may be methodological habit rather than a law of learning. The caveat that BitNet keeps high-precision latent weights during training is exactly what keeps the question open: the high-rate search may simply have moved rather than disappeared. Low-rank-plus-sparse pretraining pushes in the same direction: LOST ([Li et al., 2025](#ref-li-2025)) trains on a low-rank plus sparse structure and reaches quality competitive with full-rank pretraining, but the sparse complement is not optional, it is there because pure low-rank loses too much expressiveness, which is itself a sign that the good-solution set is low-dimensional but not *cleanly* low-rank. What is at stake is the entire "waste-first" story; if it falls, the essential version of the thesis goes with it and only the weaker empirical version survives.

Underneath that is a question the field has mostly answered empirically but not mathematically: what *is* the good-solution manifold? The intrinsic-dimensionality work ([Aghajanyan et al., 2020](#ref-aghajanyan-2020)) shows the effective rank of adaptation shrinks as base models grow, which hints at a direct relationship between pretraining scale and the dimensionality downstream tasks actually use. The multi-task generalization bounds of [Zakerinia et al., 2025](#ref-zakerinia-2025) take a step from empirical regularity toward derived consequence, by tying the dimensionality a multi-task solution occupies to a provable generalization guarantee, but an explicit characterization of the set of good solutions for a given architecture and data distribution remains out of reach, and without it the effective-dimension claim stays a robust empirical regularity in most settings rather than a fully derived consequence. A task family where intrinsic dimension *rose* with scale would be the most informative anomaly, because it would mark where the regularity breaks.

A third open question concerns the mechanism behind numerical redundancy. The picture rests on flatness causing quantization robustness, but flatness is notoriously hard to pin down in a coordinate-free way ([Dinh et al., 2017](#ref-dinh-2017)), so the causal link is asserted more than measured. Whether basin curvature genuinely predicts the bit-width at which a model collapses is the crux; if a model could be quantization-robust while sitting in a sharp basin, the mechanism would need rethinking even though the practical compressibility would remain.

Finally there is the geometry of skill composition. Model merging works because task deltas are sparse and near-orthogonal, but orthogonal directions are a finite resource, so there must be a point at which adding tasks stops degrading gracefully and starts colliding. That resource is consumed not only by adding tasks but by compressing the deltas: [Alipour & Amiri, 2025](#ref-alipour-2025) find that merging already low-rank weights degrades badly, because compression eats into the near-orthogonality merging relies on, which means the merging lever and the low-rank lever draw on a shared budget rather than composing freely. Where that boundary sits, how it scales with base-model size, and how much of it compression spends in advance, would map the dimensionality of the "skills basis" the over-parameterized model can hold at once, and it bears directly on how far merging can substitute for joint training.

---

## Recent Literature (2024–2026)

The following papers from the recent literature bear directly on the effective-dimension thesis. Each is grouped by whether it primarily **supports**, **challenges/nuances**, or **extends** the argument.

### Supporting

- <a id="ref-deepseek-2024"></a>**DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model.** DeepSeek-AI, 2024. arXiv:2405.04434. <https://arxiv.org/abs/2405.04434>. Introduces Multi-head Latent Attention (MLA), which uses low-rank joint KV compression to cut the KV cache by 93.3% (vs. the dense DeepSeek 67B) while *improving* over standard MHA quality; direct evidence that the KV side is structured-redundant and compressible rather than functionally minimal (the "compress redundancy vs. cut function" distinction). The 236B-total / 21B-active design also instantiates the MoE capacity-redundancy claim (under 10% activated per token).

- <a id="ref-gargiulo-2024"></a>**Task Singular Vectors: Reducing Task Interference in Model Merging.** Gargiulo et al., 2024. arXiv:2412.00081. <https://arxiv.org/abs/2412.00081>. Shows layer task matrices are *inherently low-rank*: TSV-Compress retains 99% accuracy at 10% of original size, and merging interference is best understood as overlap between low-dimensional singular subspaces. This is almost a literal restatement of the solution-space-redundancy and "near-orthogonal task deltas" predictions.

- <a id="ref-xia-2025"></a>**Efficiently Training a Flat Neural Network Before It Has Been Quantized.** Xia, Pang & Cai, 2025. arXiv:2511.01462. <https://arxiv.org/abs/2511.01462>. Argues that "a flat full-precision neural network is crucial for low-bit quantization," and trains for flatness (modeling activation/weight quantization error as injected Gaussian noise) as a precondition that enables better post-training quantization. This operationalizes the flatness→quantization-robustness mechanism as a *causal, controllable lever* rather than a passive correlate, exactly what the "Why it's true" section conjectures. (Caveat: they label this ongoing work, so treat it as suggestive rather than settled.)

- <a id="ref-panda-2024"></a>**Lottery Ticket Adaptation: Mitigating Destructive Interference in LLMs.** Panda et al., 2024. arXiv:2406.16797. <https://arxiv.org/abs/2406.16797>. Finds that adapting only a sparse "winning ticket" subnetwork preserves multi-task ability and avoids destructive interference, supporting the claim that the task-relevant effective core is a small subnetwork inside the over-parameterized whole.

- <a id="ref-zakerinia-2025"></a>**From Low Intrinsic Dimensionality to Non-Vacuous Generalization Bounds in Deep Multi-Task Learning.** Zakerinia, Ghobadi & Lampert, 2025. arXiv:2501.19067. <https://arxiv.org/abs/2501.19067>. Derives the first non-vacuous PAC-Bayes generalization bounds for deep multi-task networks, via random expansion, weight compression, and PAC-Bayesian analysis, and shows high-accuracy multi-task solutions occupy far smaller intrinsic dimension than single-task learning needs. Turns the "low intrinsic dimension ⇒ generalization" intuition of the "Why it's true" section into a proven bound, and speaks directly to the open question of what the good-solution manifold is.

### Challenging / Nuancing

- <a id="ref-kumar-2024"></a>**Scaling Laws for Precision.** Kumar, Ankner, et al., 2024. arXiv:2411.04330. <https://arxiv.org/abs/2411.04330>. Fits precision-aware scaling laws over 465+ pretraining runs and finds that the *benefit* of low precision is bounded: post-training-quantization degradation *increases* as a model is trained on more data, to the point where additional pretraining data can become "actively harmful" for a model you intend to quantize, and there is a finite compute-optimal precision rather than an arbitrarily-low one. This nuances the "bits don't matter" framing: numerical redundancy is real but finite and data-dependent.

- <a id="ref-chen-2025"></a>**Scaling Law for Quantization-Aware Training.** Chen et al., 2025. arXiv:2505.14302. <https://arxiv.org/abs/2505.14302>. Fits a unified QAT scaling law in model size, training data, and quantization group size, finding quantization error falls with model size but *rises* with training tokens and coarser granularity. Carries the "tokens spend your numerical slack" relationship from post-training quantization (Kumar, Ouyang) over to quantization-aware training.

- <a id="ref-liu-2025"></a>**ParetoQ: Improving Scaling Laws in Extremely Low-bit LLM Quantization.** Liu et al., 2025 (NeurIPS 2025). arXiv:2502.02631. <https://arxiv.org/abs/2502.02631>. A unified 1-to-4-bit quantization framework finding a sharp learning transition between 2 and 3 bits: at ≥3 bits the model stays near its pretrained distribution, while at ≤2 bits representations change drastically; ternary, 2-bit, and 3-bit are comparable on the Pareto frontier and beat both 4-bit and binary. Gives the numerical-redundancy floor a measured location (around 2–3 bits) the "bits don't matter" framing otherwise leaves open.

- <a id="ref-alipour-2025"></a>**Towards Reversible Model Merging For Low-rank Weights.** Alipour & Amiri, 2025. arXiv:2510.14163. <https://arxiv.org/abs/2510.14163>. Shows that applying conventional merging to already low-rank/compressed weights causes severe degradation, and recovers task models from a shared basis instead of collapsing them into one weight set. A counter-result to treating low-rank compression and merging as freely composable: the near-orthogonality merging relies on breaks down once deltas are compressed, so the two redundancy levers can interfere.

- <a id="ref-ouyang-2024"></a>**Low-Bit Quantization Favors Undertrained LLMs: Scaling Laws for Quantized LLMs with 100T Training Tokens.** Ouyang et al., 2024 (ACL 2025). arXiv:2411.17691. <https://arxiv.org/abs/2411.17691>. Across 1500+ checkpoints, quantization-induced degradation *grows* with training tokens and *shrinks* with model size. This both supports point #1 (bigger = easier to quantize) and sharply challenges the over-broad version of numerical redundancy: a fully-trained model has *spent* its slack, so the flat-basin headroom is consumed by training, not granted by scale alone.

- <a id="ref-ma-2025"></a>**BitNet b1.58 2B4T Technical Report.** Ma, Wang, Huang, et al. (Microsoft Research), 2025. arXiv:2504.12285. <https://arxiv.org/abs/2504.12285>. The first open native 1-bit LLM trained from scratch (2B params, 4T tokens) reaching full-precision-comparable quality. This is the central challenge to the *essential* version of the thesis: if you can train directly in ternary precision and never run a high-precision exploration phase, then "waste-first" may be methodological habit rather than a law of learning. (Lineage: "The Era of 1-bit LLMs," Ma et al., 2024, arXiv:2402.17764.)

### Extending

- <a id="ref-yadav-2024"></a>**What Matters for Model Merging at Scale?** Yadav et al., 2024. arXiv:2410.03617. <https://arxiv.org/abs/2410.03617>. Empirically maps how merging behaves as model size and number of tasks grow, finding that larger base models merge *better* and tolerate *more* tasks before interference, extending the orthogonality/cliff prediction to the scaling regime and tying solution-space redundancy back to over-parameterization.

- <a id="ref-2508-11020"></a>**Quantization vs Pruning: Insights from the Strong Lottery Ticket Hypothesis.** 2025. arXiv:2508.11020. <https://arxiv.org/abs/2508.11020>. Proves that any quantized target network can be recovered by pruning a larger random network in finite precision, unifying two forms of redundancy (numerical and capacity) under one theoretical roof, exactly the kind of "explicit characterization of the low-dim core" the directions above call for.

- <a id="ref-2506-16506"></a>**Subspace-Boosted Model Merging.** 2025. arXiv:2506.16506. <https://arxiv.org/abs/2506.16506>. Treats merging explicitly as operating in a shared low-dimensional subspace and boosts it by preventing subspace collapse, advancing the program of characterizing the "good-solution manifold" geometrically rather than empirically.

- <a id="ref-li-2025"></a>**LOST: Low-rank and Sparse Pre-training for Large Language Models.** Li et al., 2025. arXiv:2508.02668. <https://arxiv.org/abs/2508.02668>. Pretrains on a combined low-rank plus sparse structure and reaches quality competitive with full-rank pretraining; the sparse complement is needed because pure low-rank loses too much expressiveness. A step toward "train on the low-dimensional manifold directly," and evidence that the good-solution set is low-dimensional but not cleanly low-rank.

### Cited above, foundational

- <a id="ref-hu-2021"></a>**LoRA: Low-Rank Adaptation of Large Language Models.** Hu et al., 2021. arXiv:2106.09685. <https://arxiv.org/abs/2106.09685>. Adaptation deltas are extremely low-rank; rank-8 updates frequently match full fine-tuning. Primary source for directional redundancy.

- <a id="ref-aghajanyan-2020"></a>**Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning.** Aghajanyan, Zettlemoyer & Gupta, 2020. arXiv:2012.13255. <https://arxiv.org/abs/2012.13255>. A low-dimensional reparameterization of fine-tuning matches the full parameter space (~200 params reach 90% of full fine-tuning on MRPC for RoBERTa), and larger pretrained models have lower intrinsic dimension. The empirical backbone of "pretraining pays the dimensional cost in advance."

- <a id="ref-frantar-2022"></a>**GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers.** Frantar, Ashkboos, Hoefler & Alistarh, 2022. arXiv:2210.17323. <https://arxiv.org/abs/2210.17323>. Pushes 175B-parameter models to 3–4 bits with negligible accuracy loss. Evidence for numerical redundancy.

- <a id="ref-lin-2023"></a>**AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration.** Lin et al., 2023. arXiv:2306.00978. <https://arxiv.org/abs/2306.00978>. Protecting only ~1% of activation-salient weight channels keeps quantization error small, showing the redundancy is structured rather than uniform.

- <a id="ref-keskar-2017"></a>**On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima.** Keskar et al., 2017. arXiv:1609.04836. <https://arxiv.org/abs/1609.04836>. The flat-vs-sharp-minima generalization picture used in the numerical-redundancy mechanism.

- <a id="ref-hinton-2015"></a>**Distilling the Knowledge in a Neural Network.** Hinton, Vinyals & Dean, 2015. arXiv:1503.02531. <https://arxiv.org/abs/1503.02531>. Soft targets transfer the teacher's "dark knowledge" and act as an implicit regularizer. Source for the distillation half of capacity redundancy.

- <a id="ref-yu-2023"></a>**Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch (DARE).** Yu et al., 2023. arXiv:2311.03099. <https://arxiv.org/abs/2311.03099>. Dropping 90–99% of a delta's parameters and rescaling the rest is lossless, showing task deltas are sparse and compressible.

- <a id="ref-yadav-2023"></a>**TIES-Merging: Resolving Interference When Merging Models.** Yadav et al., 2023. arXiv:2306.01708. <https://arxiv.org/abs/2306.01708>. Trims redundant entries and reconciles sign disagreements before merging; the need for this cleanup is evidence that deltas are near-orthogonal but not perfectly disjoint.

- <a id="ref-frankle-2019"></a>**The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks.** Frankle & Carbin, 2019. arXiv:1803.03635. <https://arxiv.org/abs/1803.03635>. A small subnetwork trained from its original initialization matches the whole network, the discrete version of "flat minima are compressible."

- <a id="ref-dinh-2017"></a>**Sharp Minima Can Generalize For Deep Nets.** Dinh et al., 2017. arXiv:1703.04933. <https://arxiv.org/abs/1703.04933>. Reparameterization can make the same minimum look arbitrarily sharp or flat, so naive flatness is not coordinate-free; the caveat on the PAC-Bayes argument.

- <a id="ref-ma-2024"></a>**The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits (BitNet b1.58).** Ma et al., 2024. arXiv:2402.17764. <https://arxiv.org/abs/2402.17764>. Ternary-precision training reaching quality on par with full-precision models of the same size; the lineage of the waste-first challenge.

[^mdl]: **Minimum description length (MDL)**: an information-theory principle that the best model is the one letting you describe the data in the fewest total bits (model + leftover error). Used loosely here: a *flat* minimum takes fewer bits to pin down, since you needn't specify the weights precisely, so by MDL it should generalize better.
[^pacbayes]: **PAC-Bayes**: a branch of learning theory that bounds generalization error in terms of how *spread out* the distribution over good solutions is. Flat minima correspond to wider distributions, which is the formal link to generalization. The intuition is all you need here: robust-to-perturbation ⇒ generalizes.
[^ratedistortion]: **Rate–distortion**: the information-theory account of lossy compression, the trade-off between the bits you keep (the *rate*) and the error you introduce (the *distortion*). A *high-rate regime* means spending many bits (high precision), which is appropriate during training, before you know which information is disposable.
