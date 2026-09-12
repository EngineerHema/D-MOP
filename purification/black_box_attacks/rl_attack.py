"""Black-box RL-style sequential attack (gym-malware spirit: Anderson et al. 2018)."""

from __future__ import annotations

import random
from typing import List, Tuple

import torch
import torch.nn.functional as F


def _positions(ids, pad_id):
    return (ids != pad_id).nonzero(as_tuple=True)[0].tolist()


def _apply_action(ids, action, pad_id, unk_id, vocab_size, rng):
    out = ids.clone()
    cand = [i for i in range(vocab_size) if i not in (pad_id, unk_id)]
    pos = _positions(out, pad_id)
    if not pos or not cand:
        return out
    if action == "swap":
        i = rng.choice(pos)
        out[i] = cand[rng.randrange(len(cand))]
    elif action == "delete" and len(pos) > 4:
        i = rng.choice(pos)
        seq = out.tolist()
        del seq[i]
        seq.append(pad_id)
        out = torch.tensor(seq, device=ids.device, dtype=ids.dtype)
    elif action == "insert":
        pads = (out == pad_id).nonzero(as_tuple=True)[0].tolist()
        i = rng.choice(pos)
        tok = cand[rng.randrange(len(cand))]
        seq = out.tolist()
        if pads:
            seq = seq[:i] + [tok] + seq[i:-1]
        else:
            seq[i] = tok
        out = torch.tensor(seq, device=ids.device, dtype=ids.dtype)
    else:
        i = rng.choice(pos)
        out[i] = cand[rng.randrange(len(cand))]
    return out


@torch.no_grad()
def _true_conf(classifier, ids, label):
    logits = classifier(ids.view(1, -1))
    probs = F.softmax(logits, dim=-1)[0]
    pred = int(logits.argmax(dim=-1).item())
    return float(probs[label].item()), pred != label


def rl_attack(
    classifier,
    ids: torch.Tensor,
    label: int,
    pad_id: int,
    unk_id: int,
    vocab_size: int,
    device: torch.device,
    max_steps: int = 40,
    n_action_samples: int = 8,
    edit_penalty: float = 0.02,
    seed: int = 0,
) -> Tuple[torch.Tensor, dict]:
    rng = random.Random(seed)
    classifier.eval()
    x = ids.detach().to(device).long().view(-1)
    actions = ["swap", "swap", "insert", "delete"]

    conf0, flipped = _true_conf(classifier, x, label)
    if flipped:
        return x, {"success": True, "steps": 0, "conf_start": conf0, "conf_end": conf0}

    best = x.clone()
    best_conf = conf0
    success = False
    step_done = 0

    for step in range(max_steps):
        step_done = step + 1
        candidates = []
        for _ in range(n_action_samples):
            a = rng.choice(actions)
            x2 = _apply_action(x, a, pad_id, unk_id, vocab_size, rng)
            conf, fl = _true_conf(classifier, x2, label)
            reward = (best_conf - conf) + (1.0 if fl else 0.0) - edit_penalty
            candidates.append((reward, conf, fl, x2))
        candidates.sort(key=lambda t: t[0], reverse=True)
        _, conf, fl, x_new = candidates[0]
        if conf < best_conf or fl:
            x = x_new
            best_conf = conf
            best = x.clone()
        if fl:
            success = True
            break

    return best, {
        "success": success,
        "steps": step_done,
        "conf_start": conf0,
        "conf_end": best_conf,
    }