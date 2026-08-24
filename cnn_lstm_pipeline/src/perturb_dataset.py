import os
import json
import random


class OpcodePerturber:
    def __init__(self, seed=42):
        random.seed(seed)
        self.substitutions = {
            "xor": "sub",
            "sub": "xor",
            "inc": "add",
            "dec": "sub",
            "test": "cmp",
        }

    # -----------------------------------------------------------------
    # Baseline strategies
    # -----------------------------------------------------------------

    def insert_nops(self, instructions, rate=0.15):
        perturbed = []
        for instr in instructions:
            perturbed.append(instr)
            if random.random() < rate:
                perturbed.append({"mnemonic": "nop", "op_str": None})
        return perturbed

    def substitute_opcodes(self, instructions, rate=0.20):
        perturbed = []
        for instr in instructions:
            new_instr = dict(instr)
            mnem = new_instr.get("mnemonic", "").lower()
            if mnem in self.substitutions and random.random() < rate:
                new_instr["mnemonic"] = self.substitutions[mnem]
            perturbed.append(new_instr)
        return perturbed

    def insert_dead_code(self, instructions, rate=0.05):
        dead_blocks = [
            [{"mnemonic": "push", "op_str": None}, {"mnemonic": "pop", "op_str": None}],
            [{"mnemonic": "nop", "op_str": None}],
        ]
        perturbed = []
        for instr in instructions:
            perturbed.append(instr)
            if random.random() < rate:
                block = random.choice(dead_blocks)
                perturbed.extend(block)
        return perturbed

    # NOTE: BMOP-style (SHAP-priority substitution/injection + query-guided
    # iterative_bmop loop) has been removed from this file. That logic now
    # lives solely in evaluate_bmop.py, so there is one source of truth for
    # the attack algorithm instead of two copies that can drift apart. If
    # you need the BMOP equivalence table or the targeted_substitute /
    # targeted_inject / iterative_bmop methods, see evaluate_bmop.py.


def get_sample_filepath(directory, sha256):
    """Checks for .json first, then .jsonl as a fallback."""
    json_path = os.path.join(directory, f"{sha256}.json")
    if os.path.exists(json_path):
        return json_path
    jsonl_path = os.path.join(directory, f"{sha256}.jsonl")
    if os.path.exists(jsonl_path):
        return jsonl_path
    return json_path


def load_samples(input_dir):
    """Loads samples + labels from manifest.jsonl (or scans the dir if absent)."""
    input_manifest = os.path.join(input_dir, "manifest.jsonl")
    if os.path.exists(input_manifest):
        with open(input_manifest, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    entries = []
    for f in os.listdir(input_dir):
        if (f.endswith(".json") or f.endswith(".jsonl")) and f != "manifest.jsonl":
            entries.append({"sha256": os.path.splitext(f)[0]})
    return entries


def perturb_dataset(input_dir, output_dir, strategy="nop", rate=0.15, seed=42):
    """
    strategy: "nop" | "substitute" | "dead_code" | "combined"

    (BMOP-style perturbation is no longer available here -- run
    evaluate_bmop.py directly for that, which both performs the attack
    and reports accuracy-after-attack metrics.)
    """
    os.makedirs(output_dir, exist_ok=True)
    perturber = OpcodePerturber(seed=seed)

    if not os.path.exists(input_dir):
        print(f"[error] Input directory does not exist: {input_dir}")
        return

    samples = load_samples(input_dir)
    print(f"Applying '{strategy}' perturbation on {len(samples)} samples from: {input_dir}")

    manifest_entries = []

    for sample in samples:
        raw_sha = sample.get("sha256", "")
        clean_sha = raw_sha.replace(".jsonl", "").replace(".json", "")

        src_file = get_sample_filepath(input_dir, clean_sha)
        dst_file = os.path.join(output_dir, f"{clean_sha}.json")

        if not os.path.exists(src_file):
            print(f"[warning] File not found for SHA256: {clean_sha}")
            continue

        with open(src_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        if strategy == "nop":
            perturbed_data = perturber.insert_nops(data, rate=rate)
        elif strategy == "substitute":
            perturbed_data = perturber.substitute_opcodes(data, rate=rate)
        elif strategy == "dead_code":
            perturbed_data = perturber.insert_dead_code(data, rate=rate)
        elif strategy == "combined":
            interim = perturber.substitute_opcodes(data, rate=rate / 2)
            perturbed_data = perturber.insert_nops(interim, rate=rate / 2)
        else:
            print(f"[warning] Unknown strategy '{strategy}', copying data unchanged. "
                  f"(Valid: nop, substitute, dead_code, combined)")
            perturbed_data = data

        with open(dst_file, "w", encoding="utf-8") as f:
            json.dump(perturbed_data, f)

        sample_copy = dict(sample)
        sample_copy["sha256"] = clean_sha
        sample_copy["num_instructions"] = len(perturbed_data)
        manifest_entries.append(sample_copy)

    with open(os.path.join(output_dir, "manifest.jsonl"), "w", encoding="utf-8") as f:
        for entry in manifest_entries:
            f.write(json.dumps(entry) + "\n")

    print(f"[success] Generated {len(manifest_entries)} perturbed samples in {output_dir}\n")


if __name__ == "__main__":
    input_directory = r"D:\Knights\test\normal_test"

    strategies = [
        ("nop", r"D:\Knights\test\nop_test"),
        ("substitute", r"D:\Knights\test\substitute_test"),
        ("dead_code", r"D:\Knights\test\dead_code_test"),
        ("combined", r"D:\Knights\test\combined_test"),
    ]

    for strat, out_dir in strategies:
        perturb_dataset(
            input_dir=input_directory,
            output_dir=out_dir,
            strategy=strat,
            rate=0.15,
        )

    # For BMOP-style perturbation + evasion evaluation, run evaluate_bmop.py
    # directly instead -- it owns iterative_bmop end-to-end now:
    #
    #   python evaluate_bmop.py "D:\Knights\test\manifest.jsonl" \
    #       "D:\Knights\test\normal_test" "D:\Knights\test\BMOP_test2"