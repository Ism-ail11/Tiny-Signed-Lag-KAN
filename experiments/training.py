"""Validation-selected training, clipping, distillation and deployment evaluation."""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel

from model_compression.quantization import enable_qat, export_int8, load_int8
from proposed_model.network import ModelConfig, SignedLagKAN
from xai.contrastive import bands, explain

from .metrics import bootstrap_accuracy, compute, confusion_foils, temperature


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 36
    batch: int = 96
    lr: float = 0.003
    weight_decay: float = 0.012
    patience: int = 12
    alpha: float = 0.0
    attribution: float = 0.0
    temperature: float = 2.0
    label_smoothing: float = 0.06
    noise: float = 0.024
    aux_lag: float = 0.12
    clock: bool = False
    arc_pose: bool = False
    qat: bool = False
    blend: float = 0.0
    kinematic_augment: bool = False
    sample_pose_view: bool = False
    ema_decay: float = 0.0
    logit_adjustment: float = 0.0
    pretrained_lr_scale: float = 1.0
    viewpoint_noise: float = 0.0
    validation_only: bool = False
    view_consistency: float = 0.0


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
                         encoding="utf8")
    temporary.replace(path)


def load_model(path, device="cpu"):
    state = torch.load(path, map_location=device, weights_only=True)
    model = SignedLagKAN(ModelConfig(**state["config"])).to(device)
    model.load_state_dict(state["model"])
    return model.eval()


def ordered_batches(indices, batch):
    return (indices[start:start + batch] for start in range(0, len(indices), batch))


def augmentation(pose, magnitude, kinematic=False, viewpoint_noise=0.0):
    if viewpoint_noise > 0:
        pose = perturb_viewpoint(pose, viewpoint_noise)
    if magnitude <= 0:
        return pose
    batch, duration, channels = pose.shape
    if not kinematic:
        jitter = torch.randn(batch, 1, channels, device=pose.device) * (magnitude * 1.15)
        noise = torch.randn_like(pose) * magnitude
        scale = 1 + torch.randn(batch, 1, channels, device=pose.device) * (magnitude * 1.8)
    amplitude = torch.randn(batch, 1, device=pose.device).clamp(-2, 2) * (magnitude * 2.6)
    axis = torch.linspace(-1, 1, duration, device=pose.device)[None]
    target = axis + amplitude * (1 - axis.square())
    grid = torch.stack((target, torch.zeros_like(target)), dim=-1)[:, None]
    warped = F.grid_sample(pose.transpose(1, 2).unsqueeze(2), grid, mode="bilinear",
                           padding_mode="border", align_corners=True).squeeze(2).transpose(1, 2)
    if kinematic:
        return perturb_geometry(warped, magnitude)
    return warped * scale + jitter + noise


def perturb_geometry(pose, magnitude):
    """Perturb position and hand orientation coherently, preserving observation masks."""
    batch = len(pose)
    hand = pose[..., 21:159].unflatten(-1, (2, 69))
    location, points, lengths, normal, observed = hand.split((3, 60, 2, 3, 1), dim=-1)
    gain = (torch.randn(batch, 1, 1, device=pose.device) * (1.6 * magnitude)).exp()
    palm_gain = (torch.randn(batch, 1, 2, 1, device=pose.device) * magnitude).exp()
    angle = torch.randn(batch, 1, 2, 1, device=pose.device) * (2.4 * magnitude)
    cosine, sine = angle.cos(), angle.sin()

    def rotate(value):
        x, y, z = value.unbind(-1)
        return torch.stack((cosine * x - sine * y, sine * x + cosine * y, z), dim=-1)

    points = rotate(points.unflatten(-1, (20, 3))).flatten(-2) * palm_gain
    normal = rotate(normal.unsqueeze(-2)).squeeze(-2)
    hand = torch.cat((location * gain.unsqueeze(-1), points, lengths * palm_gain,
                      normal, observed), dim=-1)
    return torch.cat((pose[..., :21] * gain, hand.flatten(-2), pose[..., 159:166] * gain,
                      pose[..., 166:]), dim=-1)


def perturb_viewpoint(pose, magnitude):
    """Apply clipwise rotations and modest changes in the landmark depth scale."""
    batch = len(pose)
    roll, yaw = (torch.randn(2, batch, 1, 1, device=pose.device) * magnitude).clamp(-0.35, 0.35)
    depth_gain = (torch.randn(batch, 1, 1, device=pose.device) * magnitude).exp()

    def rotate(points, stretch=False):
        x, y, z = points.unbind(-1)
        if stretch:
            z = z * depth_gain
        rotated_x = yaw.cos() * x + yaw.sin() * z
        rotated_z = yaw.cos() * z - yaw.sin() * x
        return torch.stack((roll.cos() * rotated_x - roll.sin() * y,
                            roll.sin() * rotated_x + roll.cos() * y, rotated_z), dim=-1)

    body = rotate(pose[..., :21].unflatten(-1, (7, 3)), stretch=True).flatten(-2)
    hands = pose[..., 21:159].unflatten(-1, (2, 69))
    locations, points, spans, normals, observed = hands.split((3, 60, 2, 3, 1), dim=-1)
    locations = rotate(locations, stretch=True)
    points = rotate(points.flatten(-2).unflatten(-1, (40, 3)), stretch=True).unflatten(-2, (2, 20))
    normals = rotate(normals)
    hands = torch.cat((locations, points.flatten(-2), spans, normals, observed), dim=-1).flatten(-2)
    difference = locations[..., 0, :] - locations[..., 1, :]
    joint = (pose[..., 159:161].abs().sum(-1, keepdim=True) > 0).to(pose.dtype)
    relative = torch.stack((-difference[..., :2].norm(dim=-1), difference[..., 1]), dim=-1) * joint
    mouth_center = rotate(pose[..., 161:164].unsqueeze(-2), stretch=True).squeeze(-2)
    return torch.cat((body, hands, relative, mouth_center, pose[..., 164:]), dim=-1)


@torch.no_grad()
def predict(model, data, split, device, batch, clock=False, arc_pose=False):
    model.eval()
    outputs = []
    gold = []
    for indices in ordered_batches(data.splits[split], batch):
        lag, pose, labels = data.batch(indices, device, clock=clock, arc_pose=arc_pose,
                                       dual_pose=model.config.pose_views == 2,
                                       include_lag=model.config.mode != "pose")
        logits = model(lag, pose)
        outputs.append(logits.cpu().numpy())
        gold.append(labels.cpu().numpy())
    return np.concatenate(outputs), np.concatenate(gold)


@torch.no_grad()
def teacher_targets(teacher, data, device, config, teacher_pose_arc, student_pairs):
    size = len(data.labels)
    logits = np.zeros((size, data.num_classes), dtype=np.float32)
    rivals = np.zeros(size, dtype=np.int64)
    target = np.zeros((size, 2, len(student_pairs), 3), dtype=np.float32)
    chosen = [teacher.config.pairs.index(pair) for pair in student_pairs]
    teacher.eval()
    for indices in ordered_batches(data.splits["train"], config.batch):
        lag, pose, labels = data.batch(indices, device, arc_pose=teacher_pose_arc, dual_pose=teacher.config.pose_views == 2)
        scores, _, static = teacher(lag, pose, return_parts=True)
        logits[indices] = scores.cpu().numpy()
        if config.attribution > 0:
            masked = scores.clone().scatter_(1, labels[:, None], -torch.inf)
            foil = masked.argmax(1)
            rivals[indices] = foil.cpu().numpy()
            for ref_index, reference in enumerate(("order", "spacing")):
                values = explain(teacher, lag, pose, labels, foil, reference, pose_logits=static)
                target[indices, ref_index] = bands(
                    values.contributions[:, chosen], teacher.lag_grid
                ).cpu().numpy()
    return logits, rivals, target


def train(model, data, config, directory, seed, device="cpu", teacher=None,
          teacher_pose_arc=False, initial=None, targets=None, checkpoint=True,
          pretrained_parameters=()):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model.to(device)
    if initial is not None:
        model.load_state_dict(initial.state_dict())
    if config.qat:
        enable_qat(model)
    if teacher is not None:
        if targets is None:
            targets = teacher_targets(teacher, data, device, config, teacher_pose_arc, model.config.pairs)
        teacher_logits, rivals, target = targets
    pretrained_parameters = set(pretrained_parameters)
    groups = {1.0: [], config.pretrained_lr_scale: []}
    for name, parameter in model.named_parameters():
        scale = config.pretrained_lr_scale if name in pretrained_parameters else 1.0
        groups[scale].append(parameter)
    optimizer = torch.optim.AdamW(
        [{"params": params, "lr_scale": scale} for scale, params in groups.items() if params],
        lr=config.lr, weight_decay=config.weight_decay,
    )
    averaged = None
    if config.ema_decay:
        averaged = AveragedModel(model, avg_fn=lambda old, new, _: old.lerp(new, 1 - config.ema_decay))
    best_state = None
    best_epoch = 0
    best_validation = (-1.0, -math.inf)
    history = []
    started = time.perf_counter()
    train_indices = data.splits["train"]
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
    prior = 0.0
    if config.logit_adjustment:
        counts = np.bincount(data.labels[train_indices], minlength=data.num_classes)
        prior = torch.from_numpy(np.log(counts.clip(min=1)).astype(np.float32)).to(device)
        prior = config.logit_adjustment * (prior - prior.mean())
    dual = model.config.pose_views == 2
    sample_view = config.sample_pose_view and dual
    if config.view_consistency and (not dual or sample_view or model.pose_encoder is None):
        raise ValueError("View consistency requires both pose views in every training batch.")
    uses_lag = model.config.mode != "pose"
    for epoch in range(1, config.epochs + 1):
        model.train()
        progress = (epoch - 1) / max(config.epochs - 1, 1)
        warmup = min(1, epoch / min(3, config.epochs))
        lr = config.lr * warmup * (0.13 + 0.87 * (1 + math.cos(math.pi * progress)) / 2)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr * param_group["lr_scale"]
        loss_sum = 0.0
        seen = 0
        for indices in ordered_batches(rng.permutation(train_indices), config.batch):
            arc = rng.random() < 0.5 if sample_view else config.arc_pose
            lag, pose, labels = data.batch(indices, device, clock=config.clock,
                                           arc_pose=arc, dual_pose=dual and not sample_view,
                                           include_lag=uses_lag)
            if dual and not sample_view:
                augmented = torch.cat([augmentation(view, config.noise, config.kinematic_augment,
                                                     config.viewpoint_noise)
                                       for view in pose.chunk(2, dim=1)], dim=1)
            else:
                augmented = augmentation(pose, config.noise, config.kinematic_augment,
                                         config.viewpoint_noise)
            mixing = config.blend > 0 and rng.random() < 0.45
            if mixing:
                blend = max(float(rng.beta(config.blend, config.blend)), 0.58)
                shuffle = torch.randperm(len(labels), device=device)
                class_pose = blend * augmented + (1 - blend) * augmented[shuffle]
                class_lag = blend * lag + (1 - blend) * lag[shuffle] if uses_lag else None
            else:
                class_pose, class_lag = augmented, lag
            result = model(class_lag, class_pose, return_parts=True, single_pose_view=sample_view,
                           return_pose_views=bool(config.view_consistency))
            logits, dynamic, static = result[:3]
            supervision = criterion(logits + prior, labels)
            lag_loss = criterion(dynamic + prior, labels) if model.config.mode != "pose" else logits.new_zeros(())
            if mixing:
                supervision = blend * supervision + (1 - blend) * criterion(logits + prior, labels[shuffle])
                if model.config.mode != "pose":
                    lag_loss = blend * lag_loss + (1 - blend) * criterion(dynamic + prior, labels[shuffle])
            loss = supervision + config.aux_lag * lag_loss
            if config.view_consistency:
                view_log_probs = (result[3] / config.temperature).log_softmax(-1)
                consensus = view_log_probs.detach().exp().mean(1, keepdim=True)
                agreement = F.kl_div(view_log_probs, consensus.expand_as(view_log_probs),
                                     reduction="batchmean") / view_log_probs.shape[1]
                loss = loss + config.view_consistency * config.temperature ** 2 * agreement
            if teacher is not None:
                targets_t = torch.from_numpy(teacher_logits[indices]).to(device)
                t = config.temperature
                probability = (targets_t / t).softmax(1)
                if mixing:
                    probability = blend * probability + (1 - blend) * probability[shuffle]
                distillation = F.kl_div((logits / t).log_softmax(1), probability, reduction="batchmean")
                loss = loss + config.alpha * t * t * distillation
                if config.attribution > 0:
                    foil = torch.from_numpy(rivals[indices]).to(device)
                    expected = torch.from_numpy(target[indices]).to(device)
                    correct = targets_t.argmax(1) == labels
                    if correct.any():
                        delta = []
                        for ref_index, reference in enumerate(("order", "spacing")):
                            values = explain(model, lag, pose, labels, foil, reference,
                                             pose_logits=torch.zeros_like(static))
                            actual = bands(values.contributions, model.lag_grid)
                            delta.append(F.smooth_l1_loss(actual[correct], expected[correct, ref_index],
                                                           beta=0.08))
                        loss = loss + config.attribution * (delta[0] + delta[1]) / 2
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
            if averaged is not None:
                averaged.update_parameters(model)
            seen += len(indices)
            loss_sum += float(loss.detach()) * len(indices)
        evaluated = averaged.module if averaged is not None else model
        validation, val_labels = predict(evaluated, data, "val", device, config.batch, config.clock, config.arc_pose)
        metrics = compute(validation, val_labels)
        criterion_value = (metrics["top1"], -metrics["nll"])
        if criterion_value > best_validation:
            best_validation = criterion_value
            best_epoch = epoch
            best_state = {key: tensor.detach().cpu().clone() for key, tensor in evaluated.state_dict().items()}
        history.append({"epoch": epoch, "train_loss": loss_sum / seen, "learning_rate": lr, **metrics})
        if epoch == 1 or epoch % 5 == 0 or epoch == config.epochs:
            print(f"{directory.parent.name}/{directory.name} e{epoch:02}: "
                  f"validation {metrics['top1']:.3f} best {best_validation[0]:.3f}", flush=True)
        if epoch - best_epoch >= config.patience and epoch >= min(config.epochs, 12):
            break
    model.load_state_dict(best_state)
    model.eval()
    if config.qat:
        from model_compression.quantization import finish_qat
        model = finish_qat(model)
    elapsed = time.perf_counter() - started
    pack_results(model, data, config, directory, seed, device, history, best_epoch, elapsed, checkpoint)
    return model


def pack_results(model, data, config, directory, seed, device, history=None, best_epoch=None,
                 elapsed=0.0, checkpoint=True, int8=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if checkpoint and not int8:
        output = directory / "model.pt"
        partial = output.with_suffix(".part")
        torch.save({"config": model.config.as_dict(), "model": model.state_dict()}, partial)
        partial.replace(output)
    elif int8:
        output = directory / "model.int8.npz"
        export_int8(model, output)
        model = load_int8(output, device)
    else:
        output = None
    return record_checkpoint(model, data, config, directory, seed, device, output,
                             history, best_epoch, elapsed)


def record_checkpoint(model, data, config, directory, seed, device, output,
                      history=None, best_epoch=None, elapsed=0.0):
    validation = predict(model, data, "val", device, config.batch, config.clock, config.arc_pose)
    test = None
    if not config.validation_only:
        test = predict(model, data, "test", device, config.batch, config.clock, config.arc_pose)
    return record_scores(directory, data, seed, validation, test, model=model.config.as_dict(),
                         training=asdict(config), output=output, history=history,
                         best_epoch=best_epoch, elapsed=elapsed,
                         parameters=sum(parameter.numel() for parameter in model.parameters()))


def record_scores(directory, data, seed, validation, test, *, model, training, output,
                  parameters, history=None, best_epoch=None, elapsed=0.0):
    val, val_labels = validation
    calibrated_temperature = temperature(val, val_labels)
    foils = confusion_foils(val, val_labels)
    partial = directory / "predictions.part.npz"
    arrays = {"validation_logits": val.astype("float16"), "validation_labels": val_labels,
              "validation_temperature": calibrated_temperature, "validation_decisions": val.argmax(1),
              "foils": foils}
    metrics = None
    if test is not None:
        test_logits, test_labels = test
        metrics = compute(test_logits, test_labels, calibrated_temperature, foils)
        metrics["top1_ci95"] = bootstrap_accuracy(test_logits, test_labels, seed)
        arrays.update(logits=test_logits.astype("float16"), labels=test_labels, indices=data.splits["test"],
                      decisions=test_logits.argmax(1))
    np.savez_compressed(partial, **arrays)
    partial.replace(directory / "predictions.npz")
    record = {
        "dataset": data.metadata["dataset"],
        "seed": seed,
        "model": model,
        "training": training,
        "validation": compute(val, val_labels, calibrated_temperature),
        "test": metrics,
        "best_epoch": best_epoch,
        "parameters": parameters,
        "checkpoint_bytes": output.stat().st_size if output is not None else None,
        "training_seconds": elapsed,
        "history": history or [],
    }
    write_json(directory / "metrics.json", record)
    return record
