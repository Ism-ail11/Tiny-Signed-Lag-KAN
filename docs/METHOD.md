# Model and explanation

## Landmark geometry

All adapters yield a common hand/pose interface. MediaPipe-style hand points are transformed into a wrist-centered, palm-scale local coordinate system for shape, while wrist position uses shoulder-centered coordinates when available. LSA64 uses an image-relative frame because its pose release has hands only. The LIBRAS-UFOP pose stream also uses eyebrow, eyelid, and lip coordinates, centered on the outer eye corners and scaled by the median eye-corner distance. Missing tracks retain observation masks. Event profiles weight signed increments by local confidence and use a saturating total-motion weight to reduce the influence of very small observed movements.

Each clip has 22 scalar articulatory tracks and 64 candidate event pairs. The features cover wrist direction and depth, finger opening and closing, thumb–index distance, palm normal changes, proximity to the nose region, and two-hand coordination. For a fixed, continuously observed path, changing the rate jointly across all articulators leaves its normalized cumulative arc length unchanged. Discretization, resampling, changes in detector confidence, and the ordinary-time pose stream can matter in measured video-level tests.

## Signed lags and spline edges

A weighted signed increment profile is constructed for each event on 24 motion-progress bins. A cross-correlation pairs the first event at progress `s` with the second at `s + δ`, yielding 47 signed lag cells. The opposite clock-time control uses the same event definitions and equally spaced elapsed-time bins. Each spline curve has eight coefficients on a symmetric cubic B-spline grid.

For hidden unit `k`, the dynamic input is `h[k] = bias[k] + sum_e sum_δ p[e,δ] φ[k,e](δ)`. The logit for a sign is the sum of another set of univariate spline responses on the hidden units plus an optional pose logit. The pose stream retains hand configuration and absolute features. Joint sign decisions add the two streams at the logit level.

## Pose and temporal encoding

The kinematic encoder shares weights across hands and combines palm-scaled coordinates with 10 fingertip distances and 10 finger-bend cosines per hand. The finger relations are weighted by the observation mask. A linear velocity projection and depthwise temporal convolutions capture changes at two temporal scales. Learned within-segment weights summarize eight ordered segments alongside the global mean and maximum. The temporal CNN initialization used in LSA64 has dilated temporal blocks and uses the same additive interface to the lag logits.

In the initial two-view protocol, training samples either elapsed-time or motion-progress pose per batch and inference averages their pose logits. The lag stream is evaluated once. Training perturbs orientation and scale coherently within a clip and tracks an exponential moving average of weights for validation. The compact model can initialize its pose encoder from a same-dataset temporal CNN or Transformer trained on the training split.

Paired-view fine-tuning presents both resamplings of each training clip in the same batch. In addition to classification and teacher supervision, the loss penalizes the divergence of each pose prediction from their shared mean probability distribution. The lag head continues to receive teacher supervision on the order and spacing attributions.

The calibrated model scores each pose view with complementary temporal or anatomical graph encoders. A global nonnegative weight is learned for each encoder and view. The weights minimize validation cross-entropy with penalties for large deviations from a balanced blend and for large differences between the two view weights of an encoder. The lag logits have a separately calibrated scale. The final class logits add the calibrated pose sum and the signed-lag logits. Thus fixing the pose contribution in a contrast leaves the same exact signed-lag decomposition.

Viewpoint augmentation applies the same bounded roll and yaw to the upper body, hand positions, and local hand geometry throughout a clip. It also varies the estimated depth scale. A temporal attention variant adds two narrow attention heads after the dilated convolution blocks. The residual projection starts at zero so that the inherited convolutional encoder produces its original logits at initialization.

## Compression

The trained dense teacher ranks complete pairs by the magnitude of its order and spacing contributions against validation-selected alternatives. Ranking averages within sign classes and uses an upper-quantile term to preserve cues important to a minority of signs. The compact and wider tiny students retain 24 and 32 pairs, respectively.

First-layer curves mix two learned even and two learned odd splines. The second layer evaluates three shared splines and factors the class weights through a small class embedding. No dense tensor of all expanded output splines is stored in the INT8 artifact. Weight-only quantization stores signed 8-bit arrays with FP32 scales and biases. The supplied CPU runner dequantizes on load and accumulates in FP32. Its serialized size and its in-memory parameter size are different measurements.

The student objective uses supervised cross-entropy, temperature-scaled logit distillation, and Smooth L1 matching of teacher and student attribution in negative, near-zero, and positive lag bands. Explanation matching is evaluated on training clips the teacher recognizes correctly. The same ground-truth label and teacher-selected rival are supplied to both models during attribution matching. Teacher pose features and student pose features contribute to the classification loss. Attribution loss supervises the dynamic branch.

The refinement also evaluates compact combinations of two complementary pose encoders. The mixing weights are folded into the trained classifiers. A combination of two KANs places each signed-lag spline head in its own hidden and rank blocks and keeps the resulting sum in one checkpoint. This construction preserves the weighted sum of the floating-point logits before INT8 export. The additive lag explanation applies directly to the exported weights. A single-encoder student can also learn from the validation-selected combined model's logits using training clips.

## Exact contrastive explanation

Fix the two sign logits and hold the pose stream constant. Symmetrize a pair’s observed distribution to retain its mass and absolute spacing while balancing precedence directions. An order attribution sums the change in the hidden input due to its antisymmetric edge contribution, weighted by the secant slope of the corresponding output margin spline. For a zero hidden-input change, the spline derivative is used. Applying the same rule from the empty-event reference to the symmetric distribution explains event presence and spacing.

The sum of all event/lag contributions equals the change of the selected logit margin, up to finite-precision calculation. This equality is checked against forward predictions on the deployed weights. Neutralization experiments measure whether the explanation ranking identifies the effects of interventions on the model. Explanations have the resolution of the input landmarks and event definitions.

## Related methods

Prior work includes the KAN architecture, DeepLIFT’s finite-change decomposition, and attribution-driven distillation. The sign-specific component here is the learned spline expectation over the signed distribution of named articulatory event pairs, together with the order-neutral contrast and its use as a training target.

- Liu et al., [KAN: Kolmogorov–Arnold Networks](https://arxiv.org/abs/2404.19756).
- Shrikumar et al., [Learning Important Features Through Propagating Activation Differences](https://proceedings.mlr.press/v70/shrikumar17a.html).
- Wu et al., [AD-KD: Attribution-Driven Knowledge Distillation for Language Model Compression](https://aclanthology.org/2023.acl-long.471/).
