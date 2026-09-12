"""
Train diffusion purifier on frozen VAE latents.

Usage:
    python -u train_diffusion.py --config configs/diffusion_config.yaml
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
from utils import (
    save_checkpoint, load_checkpoint, print_metrics,
    build_optimizer, build_scheduler, EarlyStopper,
)
from inference import load_model_weights, build_classifier

try:
    from train_vae import classifier_forward_from_soft as classifier_forward_from_probs
except ImportError:
    try:
        from train_vae import classifier_forward_from_probs
    except ImportError:
        classifier_forward_from_probs = None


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
    return torch.cumprod(1.0 - betas, dim=0)


def get_alphas_cumprod(diffusion, model_cfg, device):
    for name in ("alphas_cumprod", "alpha_bars", "alphas_cumprod_buffer", "ac"):
        if hasattr(diffusion, name):
            val = getattr(diffusion, name)
            if torch.is_tensor(val) and val.numel() == model_cfg.num_timesteps:
                print(f"[diffusion] using diffusion.{name}")
                return val.to(device)
    print("[diffusion][WARN] recomputing alphas_cumprod from config")
    return compute_alphas_cumprod(
        model_cfg.beta_start, model_cfg.beta_end, model_cfg.num_timesteps,
        model_cfg.beta_schedule, device,
    )


def z0_hat_from_noise_pred(z_t, noise_pred, t, alphas_cumprod):
    ac_t = alphas_cumprod[t].view(z_t.size(0), *([1] * (z_t.dim() - 1)))
    return (z_t - (1 - ac_t).sqrt() * noise_pred) / ac_t.sqrt().clamp(min=1e-5)


def perturb_ids_batch(ids, pad_id, unk_id, vocab_size, n_swaps, rng, device):
    out = ids.clone()
    candidates = torch.tensor(
        [i for i in range(vocab_size) if i not in (pad_id, unk_id)],
        device=device,
    )
    for b in range(out.size(0)):
        non_pad = (out[b] != pad_id).nonzero(as_tuple=True)[0]
        if non_pad.numel() == 0:
            continue
        k = min(n_swaps, non_pad.numel())
        pos = non_pad[torch.tensor(rng.sample(range(non_pad.numel()), k), device=device)]
        vals = candidates[
            torch.tensor([rng.randrange(len(candidates)) for _ in range(k)], device=device)
        ]
        out[b, pos] = vals
    return out


@torch.no_grad()
def short_purify(diffusion, z0, alphas_cumprod, steps=30):
    device = z0.device
    B = z0.size(0)
    T = alphas_cumprod.size(0)
    t_start = min(T - 1, max(steps * 2, 80))
    t = torch.full((B,), t_start, device=device, dtype=torch.long)
    noise = torch.randn_like(z0)
    ac = alphas_cumprod[t].view(B, *([1] * (z0.dim() - 1)))
    z = ac.sqrt() * z0 + (1 - ac).sqrt() * noise
    times = torch.linspace(t_start, 0, steps + 1, device=device).long()
    for i in range(steps):
        t_cur = times[i]
        t_next = times[i + 1]
        t_batch = torch.full((B,), int(t_cur.item()), device=device, dtype=torch.long)
        noise_pred = diffusion(z, t_batch)
        z0_hat = z0_hat_from_noise_pred(z, noise_pred, t_batch, alphas_cumprod)
        ac_cur = alphas_cumprod[t_cur]
        ac_next = alphas_cumprod[t_next] if t_next > 0 else torch.tensor(1.0, device=device)
        pred_eps = (z - ac_cur.sqrt() * z0_hat) / (1 - ac_cur).sqrt().clamp(min=1e-5)
        z = ac_next.sqrt() * z0_hat + (1 - ac_next).sqrt() * pred_eps
    return z


@torch.no_grad()
def evaluate(diffusion, vae, loader, device, max_batches=None):
    diffusion.eval()
    total_loss, n = 0.0, 0
    for step, (x, _) in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break
        x = x.to(device)
        mu, logvar = vae.encoder(x)
        z0 = vae.reparameterize(mu, logvar)
        B = z0.size(0)
        t = torch.randint(0, diffusion.timesteps, (B,), device=device)
        z_t, noise = diffusion.q_sample(z0, t)
        noise_pred = diffusion(z_t, t)
        total_loss += nn.functional.mse_loss(noise_pred, noise).item() * B
        n += B
    return total_loss / max(n, 1)


@torch.no_grad()
def evaluate_hard_cls_acc(
    diffusion, vae, classifier, loader, device, alphas_cumprod,
    pad_id, unk_id, vocab_size, n_swaps, rng, train_on_perturbed,
    hard_val_steps=30, max_batches=None,
):
    diffusion.eval()
    correct = {"clean": [0, 0], "perturbed": [0, 0]}
    total = {"clean": [0, 0], "perturbed": [0, 0]}
    for step, (x, label) in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break
        x, label = x.to(device), label.to(device)
        variants = {"clean": x}
        if train_on_perturbed:
            variants["perturbed"] = perturb_ids_batch(
                x, pad_id, unk_id, vocab_size, n_swaps, rng, device,
            )
        for name, ids in variants.items():
            mu, logvar = vae.encoder(ids)
            z0 = vae.reparameterize(mu, logvar)
            z_purified = short_purify(diffusion, z0, alphas_cumprod, steps=hard_val_steps)
            hard_ids = vae.decoder(z_purified).argmax(dim=-1)
            preds = classifier(hard_ids).argmax(dim=1)
            for c in (0, 1):
                m = label == c
                n_c = m.sum().item()
                if n_c:
                    correct[name][c] += ((preds == label) & m).sum().item()
                    total[name][c] += n_c
    names = ("clean", "perturbed") if train_on_perturbed else ("clean",)
    return {
        f"{name}_{tag}": correct[name][i] / max(total[name][i], 1)
        for name in names
        for i, tag in enumerate(("benign", "malicious"))
    }


def hard_cls_selection_score(hard_acc, train_on_perturbed=True):
    cb = hard_acc.get("clean_benign", 0.0)
    pb = hard_acc.get("perturbed_benign", 0.0)
    cm = hard_acc.get("clean_malicious", 0.0)
    pm = hard_acc.get("perturbed_malicious", 0.0)
    worst_benign = min(cb, pb) if train_on_perturbed else cb
    worst_mal = min(cm, pm) if train_on_perturbed else cm
    if worst_mal >= 0.75:
        return 0.25 * worst_mal + 0.75 * worst_benign
    return 0.45 * worst_mal + 0.55 * worst_benign


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/diffusion_config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    t = cfg.training
    device = resolve_device(t.device)
    torch.manual_seed(t.seed)

    max_train_batches = t.get("max_train_batches", None)
    max_val_batches = t.get("max_val_batches", 50)
    cls_every_n = int(t.get("cls_every_n_steps", 1))
    pert_every_n = int(t.get("perturbed_every_n_steps", 1))
    hard_val_steps = int(cfg.get("purification", {}).get("hard_val_steps", 30))

    datasets, vocab = build_datasets(cfg.data)
    train_loader = DataLoader(
        datasets["train"], batch_size=t.batch_size,
        shuffle=True, num_workers=t.num_workers, pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        datasets["val"], batch_size=t.batch_size,
        num_workers=t.num_workers, pin_memory=(device.type == "cuda"),
    )

    vae_cfg = load_config(cfg.vae.config_path)
    bos_id = getattr(vocab, "bos_id", None) or vocab.pad_id
    try:
        vae = VAE(vocab.size, vocab.pad_id, bos_id, vae_cfg).to(device)
    except TypeError:
        vae = VAE(vocab.size, vocab.pad_id, vae_cfg).to(device)
    load_model_weights(vae, cfg.vae.checkpoint_path, device)
    for p in vae.parameters():
        p.requires_grad = False
    vae.eval()

    vae_latent = getattr(vae_cfg.model, "latent_dim", None)
    if vae_latent is not None and int(vae_latent) != int(cfg.model.latent_dim):
        raise ValueError(
            f"latent_dim mismatch: VAE={vae_latent} vs diffusion={cfg.model.latent_dim}"
        )

    diffusion = DiffusionPurifier(cfg).to(device)
    opt = build_optimizer(t.optimizer, diffusion.parameters(), t.learning_rate, t.weight_decay)
    sched = build_scheduler(t.lr_scheduler, opt, t.lr_patience, t.lr_factor, t.num_epochs)

    stopper_warmup = EarlyStopper(t.early_stopping_patience, mode="min")
    stopper_cls = EarlyStopper(t.early_stopping_patience, mode="max")
    best_ckpt = os.path.join(t.checkpoint_dir, "diffusion_best.pt")
    os.makedirs(t.checkpoint_dir, exist_ok=True)

    use_classifier_loss = bool(t.get("use_classifier_loss", False))
    cls_weight = float(t.get("cls_weight", 1.0))
    cls_warmup_epochs = int(t.get("cls_warmup_epochs", 0))
    cls_weight_anneal_epochs = int(t.get("cls_weight_anneal_epochs", 0))
    cls_w_cfg = t.get("cls_class_weights", None)
    cls_class_weights = (
        torch.tensor(cls_w_cfg, dtype=torch.float, device=device) if cls_w_cfg else None
    )
    train_on_perturbed = bool(t.get("train_on_perturbed", False))
    perturb_cfg = cfg.get("perturbation", {})
    n_swaps = int(perturb_cfg.get("n_swaps", 5))
    rng = random.Random(int(perturb_cfg.get("seed", 123)))
    latent_noise_std = float(t.get("latent_noise_std", 0.0))
    latent_noise_prob = float(t.get("latent_noise_prob", 0.0))

    classifier = None
    alphas_cumprod = None
    if use_classifier_loss:
        if classifier_forward_from_probs is None:
            raise ImportError("Need classifier_forward_from_soft/probs from train_vae.py")
        if not cfg.get("classifier"):
            raise ValueError("use_classifier_loss=true requires classifier: section")
        classifier = build_classifier(cfg, vocab, device)
        for p in classifier.parameters():
            p.requires_grad = False
        classifier.train()
        for m in classifier.modules():
            if isinstance(m, nn.Dropout):
                m.eval()
        vae.train()
        for m in vae.modules():
            if isinstance(m, nn.Dropout):
                m.eval()
        alphas_cumprod = get_alphas_cumprod(diffusion, cfg.model, device)
        print(
            f"[cls] w={cls_weight} warmup={cls_warmup_epochs} anneal={cls_weight_anneal_epochs} "
            f"class_w={cls_w_cfg} perturbed={train_on_perturbed} n_swaps={n_swaps} "
            f"cls_every={cls_every_n} pert_every={pert_every_n} hard_val_steps={hard_val_steps}"
        )

    print(
        f"[caps] max_train_batches={max_train_batches} max_val_batches={max_val_batches} "
        f"batch_size={t.batch_size}"
    )

    tb_dir = os.path.join(t.log_dir, "diffusion_tb")
    os.makedirs(tb_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=tb_dir)
    global_step = 0

    start_epoch = 1
    best_val_loss = float("inf")
    best_hard_score = float("-inf")

    resume_path = None
    if os.path.isfile(best_ckpt):
        resume_path = best_ckpt
    else:
        epoch20 = os.path.join(t.checkpoint_dir, "diffusion_epoch20.pt")
        if os.path.isfile(epoch20):
            resume_path = epoch20

    if resume_path is not None:
        try:
            diffusion, opt, saved_epoch, saved_val_loss, saved_val_acc = load_checkpoint(
                diffusion, opt, resume_path, device
            )
            start_epoch = saved_epoch + 1
            if saved_val_loss is not None:
                best_val_loss = saved_val_loss
            if saved_val_acc is not None:
                best_hard_score = saved_val_acc
            print(f"[resume] {resume_path} epoch={saved_epoch} -> continue from {start_epoch}")
        except Exception as e:
            print(f"[resume] failed on {resume_path}: {e}")
            start_epoch = 1
    else:
        print("[train] no checkpoint found, starting from epoch 1")

    if start_epoch > t.num_epochs:
        print("[train] already past num_epochs, exiting")
        return

    for epoch in range(start_epoch, t.num_epochs + 1):
        diffusion.train()
        running_loss = running_noise = running_cls = 0.0
        running_n = 0

        classifier_active = use_classifier_loss and (epoch > cls_warmup_epochs)
        if use_classifier_loss and epoch == cls_warmup_epochs + 1:
            print(f"[curriculum] epoch {epoch}: classifier ON -> hard-cls (short_purify)")

        if classifier_active and cls_weight_anneal_epochs > 0:
            ramp = min(1.0, (epoch - cls_warmup_epochs) / cls_weight_anneal_epochs)
            cur_cls_w = cls_weight * ramp
        else:
            cur_cls_w = cls_weight if classifier_active else 0.0

        pbar = tqdm(train_loader, desc=f"[diffusion] {epoch}/{t.num_epochs}")
        for step, (x, label) in enumerate(pbar):
            if max_train_batches is not None and step >= max_train_batches:
                break

            x = x.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)

            with torch.no_grad():
                mu, logvar = vae.encoder(x)
                z0_clean = vae.reparameterize(mu, logvar)
                if latent_noise_std > 0 and random.random() < latent_noise_prob:
                    z0_clean = z0_clean + latent_noise_std * torch.randn_like(z0_clean)

                z0_pert = None
                do_pert = (
                    classifier_active and train_on_perturbed
                    and (global_step % pert_every_n == 0)
                )
                if do_pert:
                    x_pert = perturb_ids_batch(
                        x, vocab.pad_id, vocab.unk_id, vocab.size, n_swaps, rng, device,
                    )
                    mu_p, logvar_p = vae.encoder(x_pert)
                    z0_pert = vae.reparameterize(mu_p, logvar_p)

            B = z0_clean.size(0)
            opt.zero_grad(set_to_none=True)

            t_step = torch.randint(0, diffusion.timesteps, (B,), device=device)
            z_t, noise = diffusion.q_sample(z0_clean, t_step)
            noise_pred = diffusion(z_t, t_step)
            noise_loss = nn.functional.mse_loss(noise_pred, noise)
            loss = noise_loss
            cls_val = None

            do_cls = classifier_active and (global_step % cls_every_n == 0)
            if do_cls:
                z0_hat = z0_hat_from_noise_pred(z_t, noise_pred, t_step, alphas_cumprod)
                logits = vae.decoder(z0_hat)
                probs_soft = torch.softmax(logits / 0.7, dim=-1)
                hard_ids = logits.argmax(dim=-1)
                probs_hard = nn.functional.one_hot(
                    hard_ids, num_classes=logits.size(-1)
                ).float()
                probs = 0.55 * probs_soft + 0.45 * probs_hard
                cls_logits = classifier_forward_from_probs(classifier, probs)
                cls_loss = nn.functional.cross_entropy(
                    cls_logits, label, weight=cls_class_weights,
                )

                if z0_pert is not None:
                    t2 = torch.randint(0, diffusion.timesteps, (B,), device=device)
                    z_t2, noise2 = diffusion.q_sample(z0_pert, t2)
                    noise_pred2 = diffusion(z_t2, t2)
                    noise_loss = noise_loss + nn.functional.mse_loss(noise_pred2, noise2)
                    loss = noise_loss
                    z0_hat_p = z0_hat_from_noise_pred(z_t2, noise_pred2, t2, alphas_cumprod)
                    logits_p = vae.decoder(z0_hat_p)
                    probs_soft_p = torch.softmax(logits_p / 0.7, dim=-1)
                    hard_ids_p = logits_p.argmax(dim=-1)
                    probs_hard_p = nn.functional.one_hot(
                        hard_ids_p, num_classes=logits_p.size(-1)
                    ).float()
                    probs_p = 0.55 * probs_soft_p + 0.45 * probs_hard_p
                    cls_logits_p = classifier_forward_from_probs(classifier, probs_p)
                    cls_loss = 0.5 * (
                        cls_loss
                        + nn.functional.cross_entropy(
                            cls_logits_p, label, weight=cls_class_weights,
                        )
                    )

                cls_val = cls_loss.item()
                loss = loss + cur_cls_w * cls_loss

            loss.backward()
            if t.grad_clip_norm:
                nn.utils.clip_grad_norm_(diffusion.parameters(), t.grad_clip_norm)
            opt.step()

            running_loss += loss.item() * B
            running_noise += noise_loss.item() * B
            if cls_val is not None:
                running_cls += cls_val * B
            running_n += B

            postfix = {"loss": f"{loss.item():.3f}", "n_mse": f"{noise_loss.item():.3f}"}
            if cls_val is not None:
                postfix["cls"] = f"{cls_val:.3f}"
                postfix["cls_w"] = f"{cur_cls_w:.3f}"
            elif use_classifier_loss and not classifier_active:
                postfix["warmup"] = f"{epoch}/{cls_warmup_epochs}"
            pbar.set_postfix(**postfix)

            writer.add_scalar("loss/step_total", loss.item(), global_step)
            writer.add_scalar("loss/step_noise", noise_loss.item(), global_step)
            if cls_val is not None:
                writer.add_scalar("loss/step_cls", cls_val, global_step)
            global_step += 1

        train_loss = running_loss / max(running_n, 1)
        train_noise = running_noise / max(running_n, 1)
        val_loss = evaluate(diffusion, vae, val_loader, device, max_batches=max_val_batches)

        metrics = {
            "train_loss": train_loss,
            "train_noise_mse": train_noise,
            "val_noise_mse": val_loss,
        }
        if classifier_active and running_cls > 0:
            metrics["train_cls_loss"] = running_cls / max(running_n, 1)
            metrics["cls_weight"] = cur_cls_w
        print_metrics(f"epoch {epoch}", metrics)

        hard_acc = None
        if classifier_active:
            hard_acc = evaluate_hard_cls_acc(
                diffusion, vae, classifier, val_loader, device, alphas_cumprod,
                vocab.pad_id, vocab.unk_id, vocab.size, n_swaps, rng,
                train_on_perturbed, hard_val_steps=hard_val_steps,
                max_batches=max_val_batches,
            )
            print(f"  [hard-val] {hard_acc}")
            for k, v in hard_acc.items():
                writer.add_scalar(f"hard_cls/{k}", v, epoch)

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val_noise", val_loss, epoch)
        writer.add_scalar("lr", opt.param_groups[0]["lr"], epoch)
        writer.flush()

        if sched is not None:
            if t.lr_scheduler == "reduce_on_plateau":
                sched.step(val_loss)
            else:
                sched.step()

        if not classifier_active:
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    model=diffusion, optimizer=opt, epoch=epoch, path=best_ckpt,
                    val_loss=val_loss, val_acc=None,
                )
                print(f"[best] val_noise_mse={val_loss:.6f}")
            stop = stopper_warmup.step(val_loss)
        else:
            score = hard_cls_selection_score(hard_acc, train_on_perturbed)
            if score > best_hard_score:
                best_hard_score = score
                save_checkpoint(
                    model=diffusion, optimizer=opt, epoch=epoch, path=best_ckpt,
                    val_loss=val_loss, val_acc=score,
                )
                print(f"[best] hard-cls={score:.4f}")
            stop = stopper_cls.step(score)

        if epoch % int(cfg.logging.save_every_n_epochs) == 0:
            save_checkpoint(
                model=diffusion, optimizer=opt, epoch=epoch,
                path=os.path.join(t.checkpoint_dir, f"diffusion_epoch{epoch}.pt"),
                val_loss=val_loss,
                val_acc=(hard_acc and hard_cls_selection_score(hard_acc, train_on_perturbed)),
            )

        if stop:
            print(f"[early stop] patience={t.early_stopping_patience}")
            break

    writer.close()
    print_metrics("done", {
        "best_val_noise_mse": best_val_loss,
        "best_hard_cls_score": best_hard_score,
    })


if __name__ == "__main__":
    main()