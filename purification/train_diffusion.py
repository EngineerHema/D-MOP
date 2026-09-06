"""
Train the diffusion purifier on latents from a FROZEN, already-trained VAE.
All hyperparameters/paths come from configs/diffusion_config.yaml.

Usage:
    python train_diffusion.py --config configs/diffusion_config.yaml

TRAINING SIGNAL -- now TWO components:

  1. Noise-MSE (unchanged core DDPM objective, still attack-agnostic):
       frozen VAE encodes clean x -> z0 (no grad)
       forward diffusion (q_sample) adds random-timestep noise -> z_t, noise
       DiffusionPurifier predicts the noise given (z_t, t) -> noise_pred
       loss_noise = MSE(noise_pred, noise)

  2. Classifier-guided loss (NEW, optional via training.use_classifier_loss):
       Using the standard DDPM closed-form one-step estimate,
           z0_hat = (z_t - sqrt(1-a_bar_t) * noise_pred) / sqrt(a_bar_t)
       z0_hat is decoded through the FROZEN VAE decoder -> softmax probs
       -> differentiable forward through the FROZEN classifier -> cls_loss.
       This directly optimizes "does purifying this latent, even under
       attack, land on the correct classifier verdict" -- which noise-MSE
       alone has no way to know or optimize for.

       Trained on BOTH clean latents AND on-the-fly perturbed latents (see
       training.train_on_perturbed), so the model is explicitly pushed
       toward correct classification under attack, not just toward
       reproducing whatever the VAE originally encoded (clean OR perturbed
       samples reconstruct to the SAME correct label).

       NOTE: the on-the-fly perturbation here is a token-level random-swap
       proxy (mirrors data.perturb_sequence's logic, but operates directly
       on already-encoded id tensors since the DataLoader only yields ids,
       not raw mnemonics). It is NOT the real BMOP attack used to build
       your evaluation set. If you have real perturbed opcode files for
       the TRAINING split (paired by sha256, same idea as
       inference.py's clean/perturbed pairing), swapping those in instead
       of the synthetic proxy would be a stronger signal.

CAVEAT -- alphas_cumprod source: the closed-form z0_hat estimate above
requires the exact noise schedule (alphas_cumprod) DiffusionPurifier uses
internally. This file first tries to read it directly off the `diffusion`
object (several common attribute names); if none exist, it recomputes the
schedule locally from cfg.model (beta_start/beta_end/beta_schedule/
num_timesteps) and prints a loud warning. VERIFY THIS AGAINST models.py --
if the recomputed schedule doesn't exactly match what q_sample() uses
internally, the classifier-loss gradient will be computed against a wrong
z0_hat and silently mislead training.

CHECKPOINT SELECTION / EARLY STOPPING -- now PHASE-AWARE (was a bug before):

  During warmup (epoch <= cls_warmup_epochs, classifier_active == False):
      Selection and early stopping both key off val_noise_mse, exactly as
      before -- there's no classifier signal yet, so this is the only
      option.

  After warmup (classifier_active == True):
      Selection and early stopping SWITCH to hard-cls accuracy (the
      one-step z0_hat -> frozen VAE decoder -> frozen classifier metric,
      previously computed only as a diagnostic and never actually used).
      The score is min() over {clean, perturbed} x {benign, malicious}
      accuracy (perturbed included only if training.train_on_perturbed),
      i.e. the worst-case cell -- maximized.

      This switch uses a SEPARATE, freshly-instantiated EarlyStopper, so
      the "best" baseline and the stall counter both implicitly reset the
      moment classifier guidance turns on. Concretely this fixes the
      failure mode from the previous run: selecting/stopping on
      val_noise_mse the whole time meant noise-MSE rising (expected once
      the classifier loss is active and trading off against pure
      denoising) looked like "no improvement", so training stopped and
      `diffusion_best.pt` ended up pinned to the last warmup epoch --
      i.e. essentially a plain noise-MSE checkpoint that happened to have
      classifier-loss code paths wired up but never actually used them.
"""

import argparse
import math
import os
import random

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from config_loader import load_config, resolve_device
from data import build_datasets
from models import VAE, DiffusionPurifier
from utils import (save_checkpoint, print_metrics,
                    build_optimizer, build_scheduler, EarlyStopper)
from inference import load_model_weights, build_classifier  # eval-only loader + frozen classifier builder
from train_vae import classifier_forward_from_probs  # differentiable soft-embedding forward, reused as-is


# ---------------------------------------------------------------------------
# Noise schedule (needed for the closed-form z0_hat estimate used by the
# classifier loss). See module docstring CAVEAT above.
# ---------------------------------------------------------------------------
def compute_alphas_cumprod(beta_start, beta_end, num_timesteps, schedule, device):
    if schedule == "linear":
        betas = torch.linspace(beta_start, beta_end, num_timesteps, device=device)
    elif schedule == "cosine":
        s = 0.008
        steps = num_timesteps + 1
        t = torch.linspace(0, num_timesteps, steps, device=device) / num_timesteps
        ac = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
        ac = ac / ac[0]
        betas = (1 - (ac[1:] / ac[:-1])).clamp(max=0.999)
    else:
        raise ValueError(f"unknown beta_schedule: {schedule!r}")
    alphas = 1.0 - betas
    return torch.cumprod(alphas, dim=0)


def get_alphas_cumprod(diffusion, model_cfg, device):
    """Prefer the diffusion model's own schedule if it exposes one under a
    recognizable name; otherwise recompute from config and warn loudly.
    See module docstring CAVEAT -- this must match DiffusionPurifier's
    internal schedule exactly or the classifier-loss z0_hat estimate is
    silently wrong."""
    for attr_name in ("alphas_cumprod", "alpha_bars", "alphas_cumprod_buffer", "ac"):
        if hasattr(diffusion, attr_name):
            val = getattr(diffusion, attr_name)
            if torch.is_tensor(val) and val.numel() == model_cfg.num_timesteps:
                print(f"[diffusion] using diffusion.{attr_name} for the closed-form z0 estimate")
                return val.to(device)
    print(
        "[diffusion][WARN] no recognized alphas_cumprod attribute found on "
        "DiffusionPurifier -- recomputing locally from cfg.model "
        "(beta_start/beta_end/num_timesteps/beta_schedule). This MUST match "
        "the schedule used inside DiffusionPurifier.q_sample()/forward() "
        "exactly, or the classifier-loss gradient is computed against a "
        "wrong z0_hat. Verify against models.py before trusting these numbers."
    )
    return compute_alphas_cumprod(
        model_cfg.beta_start, model_cfg.beta_end, model_cfg.num_timesteps,
        model_cfg.beta_schedule, device,
    )


def z0_hat_from_noise_pred(z_t, noise_pred, t, alphas_cumprod):
    """Closed-form DDPM one-step estimate of z0 given (z_t, predicted noise, t).
    No multi-step rollout needed -- this is what makes the classifier loss
    cheap enough to run every training step."""
    ac_t = alphas_cumprod[t]
    ac_t = ac_t.view(z_t.size(0), *([1] * (z_t.dim() - 1)))
    return (z_t - (1 - ac_t).sqrt() * noise_pred) / ac_t.sqrt()


# ---------------------------------------------------------------------------
# On-the-fly token-level perturbation (proxy for a real attack -- see
# module docstring). Operates directly on encoded id tensors since the
# DataLoader only yields ids, not raw mnemonics.
# ---------------------------------------------------------------------------
def perturb_ids_batch(ids, pad_id, unk_id, vocab_size, n_swaps, rng, device):
    """Randomly swaps n_swaps non-pad positions per sample to a random
    non-pad/non-unk token id. Mirrors data.perturb_sequence's logic
    (excludes PAD/UNK as swap targets), but batched at the tensor level."""
    out = ids.clone()
    B, T = out.shape
    candidates = torch.tensor(
        [i for i in range(vocab_size) if i not in (pad_id, unk_id)],
        device=device,
    )
    for b in range(B):
        non_pad_positions = (out[b] != pad_id).nonzero(as_tuple=True)[0]
        if non_pad_positions.numel() == 0:
            continue
        k = min(n_swaps, non_pad_positions.numel())
        chosen_positions = non_pad_positions[
            torch.tensor(rng.sample(range(non_pad_positions.numel()), k), device=device)
        ]
        chosen_values = candidates[
            torch.tensor([rng.randrange(len(candidates)) for _ in range(k)], device=device)
        ]
        out[b, chosen_positions] = chosen_values
    return out


@torch.no_grad()
def evaluate(diffusion, vae, loader, device):
    """Plain noise-MSE on clean latents. Only used for checkpoint
    selection/early-stopping DURING WARMUP now -- see module docstring."""
    diffusion.eval()
    total_loss, n = 0.0, 0
    for x, _ in loader:
        x = x.to(device)
        mu, logvar = vae.encoder(x)
        z0 = vae.reparameterize(mu, logvar)
        B = z0.size(0)
        t = torch.randint(0, diffusion.timesteps, (B,), device=device)
        z_t, noise = diffusion.q_sample(z0, t)
        noise_pred = diffusion(z_t, t)
        loss = nn.functional.mse_loss(noise_pred, noise)
        total_loss += loss.item() * B
        n += B
    return total_loss / n


@torch.no_grad()
def evaluate_hard_cls_acc(diffusion, vae, classifier, loader, device, alphas_cumprod,
                           pad_id, unk_id, vocab_size, n_swaps, rng, train_on_perturbed):
    """Hard (argmax) decode of the one-step z0_hat estimate, run through the
    real classifier, per-class accuracy. Reported for both clean and (if
    enabled) perturbed val latents. This is now ALSO the checkpoint
    selection / early-stopping metric once classifier guidance is active
    (post-warmup) -- see module docstring and the caller in main()."""
    diffusion.eval()
    correct = {"clean": [0, 0], "perturbed": [0, 0]}
    total = {"clean": [0, 0], "perturbed": [0, 0]}

    for x, label in loader:
        x, label = x.to(device), label.to(device)
        variants = {"clean": x}
        if train_on_perturbed:
            variants["perturbed"] = perturb_ids_batch(x, pad_id, unk_id, vocab_size, n_swaps, rng, device)

        for name, ids in variants.items():
            mu, logvar = vae.encoder(ids)
            z0 = vae.reparameterize(mu, logvar)
            B = z0.size(0)
            t = torch.randint(0, diffusion.timesteps, (B,), device=device)
            z_t, noise = diffusion.q_sample(z0, t)
            noise_pred = diffusion(z_t, t)
            z0_hat = z0_hat_from_noise_pred(z_t, noise_pred, t, alphas_cumprod)
            recon_logits = vae.decoder(z0_hat)
            hard_ids = recon_logits.argmax(dim=-1)
            preds = classifier(hard_ids).argmax(dim=1)
            for c in (0, 1):
                m = label == c
                n_c = m.sum().item()
                if n_c:
                    correct[name][c] += ((preds == label) & m).sum().item()
                    total[name][c] += n_c

    out = {}
    for name in ("clean", "perturbed") if train_on_perturbed else ("clean",):
        out[f"{name}_benign"] = correct[name][0] / max(total[name][0], 1)
        out[f"{name}_malicious"] = correct[name][1] / max(total[name][1], 1)
    return out


def hard_cls_selection_score(hard_acc, train_on_perturbed):
    """Worst-case cell across {clean, perturbed} x {benign, malicious}
    hard-cls accuracy -- this is what gets MAXIMIZED for checkpoint
    selection/early-stopping once classifier guidance is active. Using the
    min (rather than e.g. an average) matches the intent of the diagnostic
    that was already being printed (`min(B,M)`), just extended to also
    cover the perturbed regime when it's part of training -- selecting a
    checkpoint that's great on clean but collapses under the synthetic
    attack would defeat the point of turning train_on_perturbed on."""
    keys = ["clean_benign", "clean_malicious"]
    if train_on_perturbed:
        keys += ["perturbed_benign", "perturbed_malicious"]
    return min(hard_acc[k] for k in keys)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/diffusion_config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    t = cfg.training
    device = resolve_device(t.device)
    torch.manual_seed(t.seed)

    datasets, vocab = build_datasets(cfg.data)
    train_loader = DataLoader(datasets["train"], batch_size=t.batch_size,
                               shuffle=True, num_workers=t.num_workers)
    val_loader = DataLoader(datasets["val"], batch_size=t.batch_size,
                             num_workers=t.num_workers)

    # --- load frozen VAE ---
    vae_cfg = load_config(cfg.vae.config_path)
    vae = VAE(vocab.size, vocab.pad_id, vae_cfg).to(device)
    load_model_weights(vae, cfg.vae.checkpoint_path, device)
    for p in vae.parameters():
        p.requires_grad = False
    vae.eval()

    diffusion = DiffusionPurifier(cfg).to(device)
    opt = build_optimizer(t.optimizer, diffusion.parameters(), t.learning_rate, t.weight_decay)
    sched = build_scheduler(t.lr_scheduler, opt, t.lr_patience, t.lr_factor, t.num_epochs)

    # Two independent stoppers: `stopper_warmup` governs early stopping while
    # classifier guidance is off (mode="min" on val_noise_mse, unchanged
    # behavior). `stopper_cls` governs it once classifier guidance turns on
    # (mode="max" on hard-cls score). Being a *separate* fresh instance is
    # what gives us the "reset the baseline at the warmup boundary" behavior
    # -- it has no memory of the warmup phase's val_noise_mse history.
    stopper_warmup = EarlyStopper(t.early_stopping_patience, mode="min")
    stopper_cls = EarlyStopper(t.early_stopping_patience, mode="max")

    best_ckpt = os.path.join(t.checkpoint_dir, "diffusion_best.pt")
    best_val_loss = float("inf")
    best_hard_score = float("-inf")

    # ---------------------------------------------------------
    # Classifier-guided loss setup
    # ---------------------------------------------------------
    use_classifier_loss = bool(t.get("use_classifier_loss", False))
    cls_weight = float(t.get("cls_weight", 1.0))
    cls_warmup_epochs = int(t.get("cls_warmup_epochs", 0))
    cls_weight_anneal_epochs = int(t.get("cls_weight_anneal_epochs", 0))
    cls_class_weights_cfg = t.get("cls_class_weights", None)
    cls_class_weights = (
        torch.tensor(cls_class_weights_cfg, dtype=torch.float, device=device)
        if cls_class_weights_cfg else None
    )
    train_on_perturbed = bool(t.get("train_on_perturbed", False))

    perturb_cfg = cfg.get("perturbation", {})
    n_swaps = int(perturb_cfg.get("n_swaps", 5))
    perturb_seed = int(perturb_cfg.get("seed", 123))
    rng = random.Random(perturb_seed)

    classifier = None
    alphas_cumprod = None
    if use_classifier_loss:
        if not cfg.get("classifier"):
            raise ValueError(
                "training.use_classifier_loss=true requires a top-level "
                "`classifier:` section in diffusion_config.yaml (source_dir, "
                "config_path, model_class, checkpoint_path) -- same shape as "
                "inference_config.yaml's classifier section."
            )
        classifier = build_classifier(cfg, vocab, device)
        for p in classifier.parameters():
            p.requires_grad = False
        classifier.train()  # cudnn RNN backward needs train mode
        for m in classifier.modules():
            if isinstance(m, nn.Dropout):
                m.eval()  # force Dropout to eval, same pattern as train_vae.py

        # Same cudnn RNN backward requirement applies to the VAE decoder:
        # once classifier_active, gradients need to flow BACK THROUGH
        # vae.decoder(z0_hat) to reach the diffusion model, even though the
        # decoder's own weights stay frozen (requires_grad=False). cudnn's
        # RNN backward implementation refuses to run at all unless the
        # module is in .train() mode (it needs that to have retained the
        # right reserve buffers during the forward pass) -- this is exactly
        # what crashed at epoch 16 in the first run of this script, the
        # moment warmup ended and decoder backward was needed for the first
        # time. Force Dropout back to eval so the frozen model's actual
        # numeric behavior doesn't otherwise change; only its backward
        # capability is affected. vae.encoder forward calls stay wrapped in
        # torch.no_grad() everywhere in this file, so this has no effect on
        # the encoder side either way.
        vae.train()
        for m in vae.modules():
            if isinstance(m, nn.Dropout):
                m.eval()

        alphas_cumprod = get_alphas_cumprod(diffusion, cfg.model, device)

        print(
            f"[classifier-loss] enabled, cls_weight={cls_weight}, "
            f"cls_warmup_epochs={cls_warmup_epochs}, "
            f"cls_weight_anneal_epochs={cls_weight_anneal_epochs}, "
            f"cls_class_weights={cls_class_weights_cfg}, "
            f"train_on_perturbed={train_on_perturbed} (n_swaps={n_swaps}, seed={perturb_seed})"
        )

    # ---------------------------------------------------------
    # TensorBoard
    # ---------------------------------------------------------
    tb_dir = os.path.join(t.log_dir, "diffusion_tb")
    os.makedirs(tb_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=tb_dir)
    print(f"[tensorboard] logging to {tb_dir}")
    print(f"[tensorboard] run:  tensorboard --logdir {tb_dir}")

    global_step = 0

    for epoch in range(1, t.num_epochs + 1):
        diffusion.train()
        running_loss = running_noise_loss = running_cls_loss = 0.0
        running_n = 0

        classifier_active = use_classifier_loss and (epoch > cls_warmup_epochs)
        if use_classifier_loss and cls_warmup_epochs > 0 and epoch == cls_warmup_epochs + 1:
            print(
                f"[curriculum] epoch {epoch}: warmup complete, classifier loss now active -- "
                f"switching checkpoint selection / early stopping from val_noise_mse to "
                f"hard-cls score (min over clean/perturbed x benign/malicious accuracy)"
            )

        if classifier_active and cls_weight_anneal_epochs > 0:
            ramp = min(1.0, (epoch - cls_warmup_epochs) / cls_weight_anneal_epochs)
            cur_cls_weight = cls_weight * ramp
        else:
            cur_cls_weight = cls_weight if classifier_active else 0.0

        pbar = tqdm(train_loader, desc=f"[diffusion] epoch {epoch}/{t.num_epochs}")
        for x, label in pbar:
            x, label = x.to(device), label.to(device)

            with torch.no_grad():
                mu, logvar = vae.encoder(x)
                z0_clean = vae.reparameterize(mu, logvar)

                z0_pert = None
                if classifier_active and train_on_perturbed:
                    x_pert = perturb_ids_batch(
                        x, vocab.pad_id, vocab.unk_id, vocab.size, n_swaps, rng, device,
                    )
                    mu_p, logvar_p = vae.encoder(x_pert)
                    z0_pert = vae.reparameterize(mu_p, logvar_p)

            B = z0_clean.size(0)

            opt.zero_grad()

            # --- core noise-MSE objective on clean latents (unchanged) ---
            step_t = torch.randint(0, diffusion.timesteps, (B,), device=device)
            z_t, noise = diffusion.q_sample(z0_clean, step_t)
            noise_pred = diffusion(z_t, step_t)
            noise_loss = nn.functional.mse_loss(noise_pred, noise)
            loss = noise_loss

            cls_loss_val = None
            if classifier_active:
                z0_hat_clean = z0_hat_from_noise_pred(z_t, noise_pred, step_t, alphas_cumprod)
                recon_logits_clean = vae.decoder(z0_hat_clean)
                probs_clean = torch.softmax(recon_logits_clean, dim=-1)
                cls_logits_clean = classifier_forward_from_probs(classifier, probs_clean)
                cls_loss = nn.functional.cross_entropy(cls_logits_clean, label, weight=cls_class_weights)

                if z0_pert is not None:
                    step_t2 = torch.randint(0, diffusion.timesteps, (B,), device=device)
                    z_t2, noise2 = diffusion.q_sample(z0_pert, step_t2)
                    noise_pred2 = diffusion(z_t2, step_t2)
                    # Also fold the perturbed branch's noise-MSE into the
                    # core objective, so the model learns to denoise
                    # perturbed latents too, not just clean ones.
                    noise_loss = noise_loss + nn.functional.mse_loss(noise_pred2, noise2)
                    loss = noise_loss

                    z0_hat_pert = z0_hat_from_noise_pred(z_t2, noise_pred2, step_t2, alphas_cumprod)
                    recon_logits_pert = vae.decoder(z0_hat_pert)
                    probs_pert = torch.softmax(recon_logits_pert, dim=-1)
                    cls_logits_pert = classifier_forward_from_probs(classifier, probs_pert)
                    cls_loss_pert = nn.functional.cross_entropy(cls_logits_pert, label, weight=cls_class_weights)
                    cls_loss = (cls_loss + cls_loss_pert) / 2.0

                cls_loss_val = cls_loss.item()
                loss = loss + cur_cls_weight * cls_loss

            loss.backward()
            if t.grad_clip_norm:
                nn.utils.clip_grad_norm_(diffusion.parameters(), t.grad_clip_norm)
            opt.step()

            running_loss += loss.item() * B
            running_noise_loss += noise_loss.item() * B
            if cls_loss_val is not None:
                running_cls_loss += cls_loss_val * B
            running_n += B

            postfix = dict(loss=loss.item(), noise_mse=noise_loss.item())
            if cls_loss_val is not None:
                postfix.update(cls_loss=cls_loss_val, cls_w=round(cur_cls_weight, 3))
            elif use_classifier_loss:
                postfix["warmup"] = f"{epoch}/{cls_warmup_epochs}"
            pbar.set_postfix(**postfix)

            writer.add_scalar("loss/train_step_total", loss.item(), global_step)
            writer.add_scalar("loss/train_step_noise", noise_loss.item(), global_step)
            if cls_loss_val is not None:
                writer.add_scalar("loss/train_step_cls", cls_loss_val, global_step)
            global_step += 1

        train_loss = running_loss / running_n
        train_noise_loss = running_noise_loss / running_n
        val_loss = evaluate(diffusion, vae, val_loader, device)

        epoch_metrics = {
            "train_loss_total": train_loss,
            "train_noise_mse": train_noise_loss,
            "val_noise_mse": val_loss,
        }
        if classifier_active:
            epoch_metrics["train_cls_loss"] = running_cls_loss / running_n
            epoch_metrics["cls_weight_current"] = cur_cls_weight

        print_metrics(f"epoch {epoch}", epoch_metrics)

        # --- hard classifier accuracy: diagnostic during warmup, but the
        # ACTUAL selection/early-stop metric once classifier_active (below) ---
        hard_acc = None
        if classifier_active:
            hard_acc = evaluate_hard_cls_acc(
                diffusion, vae, classifier, val_loader, device, alphas_cumprod,
                vocab.pad_id, vocab.unk_id, vocab.size, n_swaps, rng, train_on_perturbed,
            )
            print(f"  [hard-val, one-step z0_hat] {hard_acc}")
            for k, v in hard_acc.items():
                writer.add_scalar(f"hard_cls_acc/{k}", v, epoch)

        current_lr = opt.param_groups[0]["lr"]
        writer.add_scalar("loss/train_epoch_total", train_loss, epoch)
        writer.add_scalar("loss/train_epoch_noise", train_noise_loss, epoch)
        writer.add_scalar("loss/val_epoch_noise", val_loss, epoch)
        writer.add_scalar("lr", current_lr, epoch)
        writer.add_scalar("curriculum/classifier_active", float(classifier_active), epoch)
        writer.flush()

        if sched is not None:
            if t.lr_scheduler == "reduce_on_plateau":
                sched.step(val_loss)
            else:
                sched.step()

        # ---------------------------------------------------------------
        # Checkpoint selection / early stopping -- PHASE-AWARE.
        #
        # Warmup phase: unchanged, select/stop on val_noise_mse.
        #
        # Classifier-active phase: select/stop on hard-cls score instead.
        # Using `stopper_cls` (a fresh EarlyStopper never stepped during
        # warmup) means the patience counter and "best" baseline both
        # naturally reset the moment this phase begins -- we don't want
        # a plateau in val_noise_mse from *before* classifier guidance
        # turned on counting against the classifier-guided phase's patience.
        # ---------------------------------------------------------------
        if not classifier_active:
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    model=diffusion, optimizer=opt, epoch=epoch, path=best_ckpt,
                    val_loss=val_loss, val_acc=None,
                )
                print(f"[best] New best val_noise_mse (warmup phase): {val_loss:.6f}")
            stop = stopper_warmup.step(val_loss)
        else:
            hard_score = hard_cls_selection_score(hard_acc, train_on_perturbed)
            if hard_score > best_hard_score:
                best_hard_score = hard_score
                save_checkpoint(
                    model=diffusion, optimizer=opt, epoch=epoch, path=best_ckpt,
                    val_loss=val_loss, val_acc=hard_score,
                )
                print(
                    f"[best] New best hard-cls score (worst-case cell)={hard_score:.4f} "
                    f"(val_noise_mse={val_loss:.6f}, not used for selection in this phase)"
                )
            stop = stopper_cls.step(hard_score)

        if epoch % cfg.logging.save_every_n_epochs == 0:
            save_checkpoint(
                model=diffusion, optimizer=opt, epoch=epoch,
                path=os.path.join(t.checkpoint_dir, f"diffusion_epoch{epoch}.pt"),
                val_loss=val_loss, val_acc=(hard_acc and hard_cls_selection_score(hard_acc, train_on_perturbed)),
            )

        if stop:
            metric_name = "val_noise_mse" if not classifier_active else "hard-cls score"
            print(f"[early stop] no improvement in {metric_name} for {t.early_stopping_patience} epochs, stopping.")
            break

    writer.close()
    print_metrics(
        "diffusion training complete",
        {"best_val_noise_mse (warmup phase)": best_val_loss,
         "best_hard_cls_score (post-warmup phase)": best_hard_score},
    )


if __name__ == "__main__":
    main()