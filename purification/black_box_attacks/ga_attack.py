"""Black-box genetic algorithm attack on opcode sequences (Alzantot-style)."""

from __future__ import annotations

import random
from typing import List, Tuple

import torch
import torch.nn.functional as F


def _non_pad_positions(ids: torch.Tensor, pad_id: int) -> List[int]:
    return (ids != pad_id).nonzero(as_tuple=True)[0].tolist()


def _mutate(ids, pad_id, unk_id, vocab_size, n_edits, rng):
    out = ids.clone()
    candidates = [i for i in range(vocab_size) if i not in (pad_id, unk_id)]
    if not candidates:
        return out
    for _ in range(n_edits):
        pos = _non_pad_positions(out, pad_id)
        if not pos:
            break
        op = rng.choice(["swap", "swap", "insert", "delete"])
        if op == "swap":
            i = rng.choice(pos)
            out[i] = candidates[rng.randrange(len(candidates))]
        elif op == "delete" and len(pos) > 4:
            i = rng.choice(pos)
            seq = out.tolist()
            del seq[i]
            seq.append(pad_id)
            out = torch.tensor(seq, device=ids.device, dtype=ids.dtype)
        else:
            pads = (out == pad_id).nonzero(as_tuple=True)[0].tolist()
            i = rng.choice(pos)
            tok = candidates[rng.randrange(len(candidates))]
            seq = out.tolist()
            if pads:
                seq = seq[:i] + [tok] + seq[i:-1]
            else:
                seq[i] = tok
            out = torch.tensor(seq, device=ids.device, dtype=ids.dtype)
    return out


def _crossover(a, b, pad_id, rng):
    la = len(_non_pad_positions(a, pad_id))
    lb = len(_non_pad_positions(b, pad_id))
    if min(la, lb) < 2:
        return a.clone()
    cut = rng.randrange(1, min(la, lb))
    child = a.clone()
    child[cut:lb] = b[cut:lb]
    return child


@torch.no_grad()
def _attack_score(classifier, ids_batch, true_labels):
    logits = classifier(ids_batch)
    probs = F.softmax(logits, dim=-1)
    true_conf = probs.gather(1, true_labels.view(-1, 1)).squeeze(1)
    pred = logits.argmax(dim=-1)
    flipped = (pred != true_labels).float()
    return flipped * 10.0 + (1.0 - true_conf)


def genetic_attack(
    classifier,
    ids: torch.Tensor,
    label: int,
    pad_id: int,
    unk_id: int,
    vocab_size: int,
    device: torch.device,
    pop_size: int = 30,
    generations: int = 40,
    edits_per_mutate: int = 2,
    elite: int = 4,
    seed: int = 0,
) -> Tuple[torch.Tensor, dict]:
    rng = random.Random(seed)
    classifier.eval()
    x0 = ids.detach().to(device).long().view(-1)
    y = torch.tensor([label], device=device, dtype=torch.long)

    pop = [x0.clone()]
    for _ in range(pop_size - 1):
        pop.append(
            _mutate(x0, pad_id, unk_id, vocab_size, edits_per_mutate + rng.randint(0, 2), rng)
        )

    best = x0.clone()
    best_score = -1e9
    success = False
    gen_done = 0

    for gen in range(generations):
        gen_done = gen + 1
        batch = torch.stack(pop, dim=0)
        scores = _attack_score(classifier, batch, y.expand(batch.size(0)))
        order = scores.argsort(descending=True)
        ranked = [pop[i] for i in order.tolist()]
        scores_sorted = scores[order]

        if scores_sorted[0].item() > best_score:
            best_score = scores_sorted[0].item()
            best = ranked[0].clone()
        if scores_sorted[0].item() >= 10.0:
            success = True
            best = ranked[0].clone()
            break

        next_pop = ranked[:elite]
        while len(next_pop) < pop_size:
            if rng.random() < 0.7 and len(ranked) >= 2:
                p1, p2 = rng.sample(ranked[: max(elite * 3, 8)], 2)
                child = _crossover(p1, p2, pad_id, rng)
            else:
                child = ranked[rng.randrange(min(len(ranked), 12))].clone()
            child = _mutate(child, pad_id, unk_id, vocab_size, edits_per_mutate, rng)
            next_pop.append(child)
        pop = next_pop

    return best, {"success": success, "best_score": best_score, "generations": gen_done}