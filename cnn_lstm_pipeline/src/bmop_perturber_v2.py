import random


class OpcodePerturberV2:
    """
    Extends the fixed-rate BMOP perturbation with two things the paper's
    reported success rates actually depend on:

      1. Priority ordering: substitute/inject in order of SHAP importance
         magnitude, not uniformly at random. The paper explicitly picks
         the *most significant* features first (Fig. 3/4) -- a flat
         random rate wastes budget on low-impact opcodes.

      2. Query-based iteration: after each pass, re-run the sample through
         your trained classifier and stop as soon as it flips (or budget
         is exhausted). Random single-pass rates only "hope" for the
         70-85% success rates in the paper; iterating against the actual
         model is how those numbers were produced.

    This still edits abstracted opcode sequences (dicts with "mnemonic"),
    not raw binary bytes. Substitution semantic-safety caveats from the
    equivalence table still apply -- ordering and iteration only change
    *which* opcodes get touched and *how many passes*, not whether a
    given substitution is actually safe to apply in real code.
    """

    def __init__(self, equiv_table, seed=42):
        self.equiv_table = equiv_table
        random.seed(seed)

    def _order_by_importance(self, ops, shap_scores):
        """
        ops: iterable of opcode mnemonics
        shap_scores: dict[mnemonic -> abs(SHAP value) or importance score]
        Returns ops sorted most-important first. Unknown ops sink to the end.
        """
        return sorted(ops, key=lambda m: -shap_scores.get(m, 0.0))

    def targeted_substitute(self, instructions, malicious_shap, max_subs=None):
        """
        Walk the instruction list and substitute occurrences of malicious
        opcodes, prioritizing the highest-|SHAP| opcodes first across the
        whole sample rather than a flat per-instruction random rate.

        malicious_shap: dict[mnemonic -> importance score] (higher = more
        malicious-signal, e.g. mean |SHAP| for that feature from your
        trained model's explainer).
        """
        priority_ops = [
            m for m in self._order_by_importance(malicious_shap.keys(), malicious_shap)
            if m in self.equiv_table
        ]
        priority_rank = {m: i for i, m in enumerate(priority_ops)}

        # Find every candidate instruction, ranked by its opcode's importance
        candidates = [
            idx for idx, instr in enumerate(instructions)
            if str(instr.get("mnemonic", "")).lower() in priority_rank
        ]
        candidates.sort(key=lambda idx: priority_rank[str(instructions[idx]["mnemonic"]).lower()])

        if max_subs is not None:
            candidates = candidates[:max_subs]
        candidates = set(candidates)

        out = []
        n_subs = 0
        for idx, instr in enumerate(instructions):
            mnem = str(instr.get("mnemonic", "")).lower()
            if idx in candidates:
                replacement = random.choice(self.equiv_table[mnem])
                for rep in replacement:
                    out.append({"mnemonic": rep, "op_str": None})
                n_subs += 1
            else:
                out.append(instr)
        return out, n_subs

    def targeted_inject(self, instructions, benign_shap, budget):
        """
        Inject the highest-|SHAP| benign opcodes (most goodware-signal)
        rather than uniform-random picks from the benign list, up to
        `budget` insertions, spread through the sequence.
        """
        if budget <= 0 or not benign_shap:
            return list(instructions)

        priority_ops = self._order_by_importance(benign_shap.keys(), benign_shap)
        pool = (priority_ops * ((budget // max(len(priority_ops), 1)) + 1))[:budget]
        random.shuffle(pool)  # spread positions, but pool composition stays priority-weighted

        out = []
        pool_iter = iter(pool)
        insert_every = max(1, len(instructions) // max(budget, 1))
        for i, instr in enumerate(instructions):
            out.append(instr)
            if budget > 0 and (i + 1) % insert_every == 0:
                try:
                    op = next(pool_iter)
                except StopIteration:
                    continue
                out.append({"mnemonic": op, "op_str": None})
                budget -= 1
        # flush any remainder
        for op in pool_iter:
            out.append({"mnemonic": op, "op_str": None})
        return out

    def iterative_bmop(self, instructions, malicious_shap, benign_shap,
                        predict_fn, threshold=0.5, max_rounds=6,
                        subs_per_round=3, inject_per_round=3):
        """
        Query-guided loop: alternate targeted substitution / injection in
        small increments, re-scoring with the user's own trained
        classifier after each round, and stop as soon as the sample flips
        below `threshold` or the round budget is used up.

        predict_fn: callable(instructions) -> float malicious probability,
        using YOUR trained model (this is the piece only you can supply --
        it's your classifier + your feature extraction, e.g.
            def predict_fn(instrs):
                feats = extract_ngram_tfidf(instrs, vectorizer)
                return model.predict_proba(feats)[0, 1]

        Returns (final_instructions, history) where history is a list of
        (round_num, n_subs_so_far, n_injects_so_far, probability) so you
        can reproduce the paper's Table 4-6 style reporting directly.
        """
        current = list(instructions)
        history = []

        total_subs = 0
        total_injects = 0
        prob = predict_fn(current)
        history.append((0, total_subs, total_injects, prob))

        for rnd in range(1, max_rounds + 1):
            if prob < threshold:
                break

            current, n_subs = self.targeted_substitute(
                current, malicious_shap, max_subs=subs_per_round
            )
            total_subs += n_subs

            current = self.targeted_inject(
                current, benign_shap, budget=inject_per_round
            )
            total_injects += inject_per_round

            prob = predict_fn(current)
            history.append((rnd, total_subs, total_injects, prob))

            if n_subs == 0 and inject_per_round == 0:
                # nothing left to try
                break

        return current, history
