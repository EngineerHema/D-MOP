"""
Static, non-search obfuscation transforms operating on opcode mnemonic
sequences (the same "list of mnemonic strings" representation the rest of
this repo passes around before vocab.encode()).

These are heuristic, mnemonic-level approximations of the kinds of changes
real obfuscators/packers introduce: junk-instruction insertion, dead-code
blocks, peephole-style "often interchangeable" mnemonic substitution, and
local reordering. Because the underlying data here is a flat mnemonic
stream with no operand or control-flow information, none of these
transforms are verified to preserve program semantics on real bytecode —
they exist purely to produce plausible-looking obfuscated *token
sequences* to stress-test a mnemonic-sequence classifier/purifier, the
same role random_swap / GA / RL already play in this repo.

Combine with a search-based attack (GA/RL) by using static_obfuscate() to
pick the *starting point* for the search instead of the raw clean
sequence — see --attack static_ga / static_rl in
generate_experimental_attacks.py.
"""

from __future__ import annotations

import random
from typing import Dict, List, Sequence

# Candidate mnemonics for junk / dead-code insertion. Filtered against the
# model's actual vocabulary at call time via build_junk_pool() — edit this
# list if your opcode vocabulary uses different mnemonic spellings (ARM,
# bytecode categories, a different disassembler's naming, ...).
DEFAULT_JUNK_CANDIDATES = [
    "nop", "push", "pop", "mov", "lea", "xchg", "clc", "cld", "cmc",
]

# Heuristic "often functionally interchangeable" mnemonic groups. Each group
# is treated as an equivalence class: any member may be substituted for any
# other member. This is NOT semantically verified — it's a coarse stand-in
# for peephole-substitution obfuscation. Trim groups you don't trust for
# your threat model (e.g. "call"/"jmp" is a very coarse pairing).
DEFAULT_EQUIV_GROUPS = [
    ["je", "jz"],
    ["jne", "jnz"],
    ["jg", "jnle"],
    ["jl", "jnge"],
    ["jle", "jng"],
    ["jge", "jnl"],
    ["mov", "lea"],
    ["add", "lea"],
    ["test", "and"],
    ["push", "sub"],
    ["pop", "add"],
]


def _vocab_tokens(vocab) -> List[str]:
    """Best-effort extraction of the mnemonic string list from a Vocab object.
    Mirrors the id2tok/itos lookup already used in
    generate_experimental_attacks.py's ids_to_records()."""
    id2tok = getattr(vocab, "id2tok", None) or getattr(vocab, "itos", None)
    specials = {
        getattr(vocab, "pad_token", "<PAD>"),
        getattr(vocab, "unk_token", "<UNK>"),
        getattr(vocab, "bos_token", "<BOS>"),
        getattr(vocab, "eos_token", "<EOS>"),
    }
    if isinstance(id2tok, dict):
        toks = list(id2tok.values())
    elif isinstance(id2tok, (list, tuple)):
        toks = list(id2tok)
    else:
        toks = []
    return [
        t for t in toks
        if t not in specials and not (isinstance(t, str) and t.startswith("<"))
    ]


def build_junk_pool(
    vocab, candidates: Sequence[str] = DEFAULT_JUNK_CANDIDATES
) -> List[str]:
    """Intersect the candidate junk mnemonics with what's actually in the
    vocab. Falls back to a slice of arbitrary vocab tokens (with a warning)
    if none of the candidates are present, so the transform still does
    *something* rather than silently no-op'ing."""
    vtoks = set(_vocab_tokens(vocab))
    pool = [t for t in candidates if t in vtoks]
    if not pool:
        pool = list(vtoks)[:50]
        print(
            "[static_transforms] warning: none of DEFAULT_JUNK_CANDIDATES "
            f"found in vocab; falling back to {len(pool)} arbitrary vocab "
            "tokens as junk pool. Edit DEFAULT_JUNK_CANDIDATES to match your "
            "mnemonic vocabulary for more realistic junk insertion."
        )
    return pool


def build_equiv_table(
    vocab, groups: Sequence[Sequence[str]] = DEFAULT_EQUIV_GROUPS
) -> Dict[str, List[str]]:
    """Build a {mnemonic: [alternatives]} table from DEFAULT_EQUIV_GROUPS,
    keeping only entries where >=2 members of a group exist in the vocab.
    A mnemonic that shows up in more than one group (e.g. "lea" in both
    ["mov","lea"] and ["add","lea"]) accumulates alternatives from every
    group it's in, rather than the later group silently overwriting the
    earlier one."""
    vtoks = set(_vocab_tokens(vocab))
    table: Dict[str, List[str]] = {}
    for group in groups:
        present = [t for t in group if t in vtoks]
        if len(present) < 2:
            continue
        for t in present:
            alts = table.setdefault(t, [])
            for o in present:
                if o != t and o not in alts:
                    alts.append(o)
    if not table:
        print(
            "[static_transforms] warning: no DEFAULT_EQUIV_GROUPS overlap "
            "with vocab; substitute_equivalent() will be a no-op. Edit "
            "DEFAULT_EQUIV_GROUPS to match your mnemonic vocabulary."
        )
    return table


def insert_junk(
    mnemonics: List[str],
    junk_pool: Sequence[str],
    rng: random.Random,
    n_insertions: int,
) -> List[str]:
    """Insert n_insertions single junk mnemonics at random positions."""
    if not junk_pool or n_insertions <= 0 or not mnemonics:
        return list(mnemonics)
    out = list(mnemonics)
    for _ in range(n_insertions):
        pos = rng.randint(0, len(out))
        out.insert(pos, rng.choice(junk_pool))
    return out


def insert_dead_code_blocks(
    mnemonics: List[str],
    junk_pool: Sequence[str],
    rng: random.Random,
    n_blocks: int,
    block_len_range=(2, 5),
) -> List[str]:
    """Insert n_blocks contiguous runs of junk_pool mnemonics (simulating
    dead-code blocks a packer might insert) at random positions."""
    if not junk_pool or n_blocks <= 0 or not mnemonics:
        return list(mnemonics)
    out = list(mnemonics)
    lo, hi = block_len_range
    for _ in range(n_blocks):
        block_len = rng.randint(lo, hi)
        block = [rng.choice(junk_pool) for _ in range(block_len)]
        pos = rng.randint(0, len(out))
        out[pos:pos] = block
    return out


def substitute_equivalent(
    mnemonics: List[str],
    equiv_table: Dict[str, List[str]],
    rng: random.Random,
    prob: float,
) -> List[str]:
    """For each mnemonic that has an equivalence-class entry, swap it for a
    random alternative with probability `prob`."""
    if not equiv_table or prob <= 0 or not mnemonics:
        return list(mnemonics)
    out = []
    for m in mnemonics:
        alts = equiv_table.get(m)
        if alts and rng.random() < prob:
            out.append(rng.choice(alts))
        else:
            out.append(m)
    return out


def reorder_windows(
    mnemonics: List[str],
    rng: random.Random,
    window: int = 3,
    n_swaps: int = 3,
) -> List[str]:
    """Shuffle order within n_swaps random small windows of size `window`.
    Kept deliberately local/small — this repo has no dataflow info to know
    which instructions are actually reorder-safe, so a small window limits
    how much any one reorder can plausibly break semantics."""
    if window < 2 or n_swaps <= 0 or len(mnemonics) < window:
        return list(mnemonics)
    out = list(mnemonics)
    for _ in range(n_swaps):
        start = rng.randint(0, len(out) - window)
        sub = out[start : start + window]
        rng.shuffle(sub)
        out[start : start + window] = sub
    return out


INTENSITY_PRESETS = {
    "light": dict(n_junk=2, n_dead_blocks=0, sub_prob=0.10, reorder_window=2, reorder_swaps=1),
    "medium": dict(n_junk=5, n_dead_blocks=1, sub_prob=0.25, reorder_window=3, reorder_swaps=3),
    "heavy": dict(n_junk=10, n_dead_blocks=3, sub_prob=0.40, reorder_window=4, reorder_swaps=6),
}


def static_obfuscate(
    mnemonics: List[str],
    vocab,
    rng: random.Random,
    intensity: str = "medium",
    n_junk: int = None,
    n_dead_blocks: int = None,
    dead_block_len_range=(2, 5),
    sub_prob: float = None,
    reorder_window: int = None,
    reorder_swaps: int = None,
    junk_pool: Sequence[str] = None,
    equiv_table: Dict[str, List[str]] = None,
) -> List[str]:
    """
    Apply a bundle of static, non-search obfuscation transforms in sequence:
    substitution -> reordering -> dead-code blocks -> junk insertion.

    Any of n_junk / n_dead_blocks / sub_prob / reorder_window / reorder_swaps
    left as None is filled from INTENSITY_PRESETS[intensity]. Pass junk_pool /
    equiv_table explicitly to reuse them across many calls instead of
    rebuilding from the vocab every time (they don't depend on the sample).
    """
    preset = INTENSITY_PRESETS.get(intensity, INTENSITY_PRESETS["medium"])
    n_junk = preset["n_junk"] if n_junk is None else n_junk
    n_dead_blocks = preset["n_dead_blocks"] if n_dead_blocks is None else n_dead_blocks
    sub_prob = preset["sub_prob"] if sub_prob is None else sub_prob
    reorder_window = preset["reorder_window"] if reorder_window is None else reorder_window
    reorder_swaps = preset["reorder_swaps"] if reorder_swaps is None else reorder_swaps

    junk_pool = junk_pool if junk_pool is not None else build_junk_pool(vocab)
    equiv_table = equiv_table if equiv_table is not None else build_equiv_table(vocab)

    out = list(mnemonics)
    out = substitute_equivalent(out, equiv_table, rng, sub_prob)
    out = reorder_windows(out, rng, window=reorder_window, n_swaps=reorder_swaps)
    out = insert_dead_code_blocks(out, junk_pool, rng, n_dead_blocks, dead_block_len_range)
    out = insert_junk(out, junk_pool, rng, n_junk)
    return out