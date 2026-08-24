"""
Compute per-opcode malicious/benign importance using shap.GradientExplainer
against your trained CNN-LSTM -- the direct SHAP-library adaptation of
BMOP's TreeExplainer step (Li et al., 2020), swapped from an XGBoost/TF-IDF
victim to a differentiable embedding + CNN + LSTM victim.

Why GradientExplainer and not TreeExplainer: TreeExplainer walks decision
tree splits to compute exact Shapley values -- there's no tree here.
GradientExplainer computes expected gradients (a SHAP-consistent
approximation built on integrated gradients) against a background/reference
distribution, and works for any differentiable PyTorch/TF model. SHAP needs
a differentiable, tensor-in/tensor-out callable, so the "input" it explains
here is the *embedding* tensor (output of nn.Embedding), not the discrete
opcode ids -- ids have no gradient. Everything downstream of the embedding
layer (conv branches, LSTM, classifier head) is wrapped into one submodule
for SHAP to treat as the function it's explaining.

pip install shap   (if not already installed)

Usage:
    python compute_opcode_importance.py \
        --config path/to/config.yaml \
        --checkpoint path/to/best.pt \
        --top_k 50 \
        --out_dir .

Output: malicious_ops.json / benign_ops.json -- ranked opcode mnemonic
lists consumed directly by perturb_dataset.py's "bmop" strategy.

Note: explains ALL malicious val samples (no subsampling). With a large
val set and nsamples in the tens, this can take a long time, especially
with cuDNN disabled (see the note in compute_shap_opcode_importance below).
If you want to cap runtime later, that's a --max_explain_samples flag to
add back in, not something baked into this version on purpose.
"""

import argparse
import json
import collections

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import shap

from src.config import Config
from src.data_index import build_sample_index, stratified_split
from src.vocab import load_vocab, PAD_ID
from src.dataset import OpcodeDataset, collate_fn
from src.model import CNNLSTMClassifier
from src.metrics import load_checkpoint


class EmbeddingToLogits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, embeds):
        x = embeds.transpose(1, 2)
        branch_outputs = [self.model.conv_activation(conv(x)) for conv in self.model.conv_branches]
        x = torch.cat(branch_outputs, dim=1)
        x = self.model.conv_dropout(x)
        x = x.transpose(1, 2)
        lstm_out, (h_n, c_n) = self.model.lstm(x)
        if self.model.lstm.bidirectional:
            final_hidden = torch.cat([h_n[-2], h_n[-1]], dim=1)
        else:
            final_hidden = h_n[-1]
        logits = self.model.classifier(final_hidden)
        return logits[:, 1:2]          # ← only the malicious logit (shape (batch, 1))

def build_background(bg_dataloader, model, device, n_background=64):
    """
    Sample a background/reference embedding batch for GradientExplainer --
    the reference distribution expected-gradients integrates against.
    Drawn from the TRAIN split, kept separate from the samples being
    explained (matches SHAP's usual background/explain separation).
    """
    collected = []
    total = 0
    for batch in bg_dataloader:
        input_ids = batch["input_ids"].to(device)
        with torch.no_grad():
            embeds = model.embedding(input_ids)
        collected.append(embeds)
        total += embeds.size(0)
        if total >= n_background:
            break
    return torch.cat(collected, dim=0)[:n_background]


def compute_shap_opcode_importance(model, explain_dataloader, background, device,
                                    min_occurrences=5, nsamples=50):
    """
    Runs shap.GradientExplainer over malicious-labeled samples and
    aggregates signed SHAP values per opcode id.

    Returns {opcode_id: mean_signed_shap_for_malicious_class}.
    Positive -> this opcode pushes the model toward the malicious label.
    Negative -> pushes toward benign. Directly analogous to BMOP's
    malicious_ngrams / benign_ngrams split from TreeExplainer output.
    """
    model.eval()
    wrapped = EmbeddingToLogits(model).to(device)
    explainer = shap.GradientExplainer(wrapped, background)
    embed_dim = model.embedding.embedding_dim

    id_to_score = collections.defaultdict(float)
    id_to_count = collections.defaultdict(int)

    # cuDNN's fused RNN kernel only allocates the "reserve space" buffer it
    # needs for backward during a TRAINING-mode forward pass. model.eval()
    # skips that allocation (a normal inference optimization), but
    # GradientExplainer calls torch.autograd.grad() through the LSTM
    # regardless -- cuDNN refuses with "cudnn RNN backward can only be
    # called in training mode". This is a kernel-selection quirk, not a
    # dropout/batchnorm issue: model.eval() is still in effect (self.training
    # is False, so dropout stays off), we're only forcing PyTorch onto its
    # generic non-cuDNN LSTM implementation, which supports backward in any
    # mode. Slower per step, but correct, and scoped only to this loop --
    # training and normal inference elsewhere still use cuDNN.
    with torch.backends.cudnn.flags(enabled=False):
        progress = tqdm(
            explain_dataloader,
            total=len(explain_dataloader),
            desc="SHAP explain",
            unit="batch",
        )
        for batch_idx, batch in enumerate(progress):
            input_ids = batch["input_ids"].to(device)

            with torch.no_grad():
                embeds = model.embedding(input_ids)

            # shap_values: list of arrays, one per output class, shaped like
            # the explained input in principle -- (batch, seq_len, emb_dim).
            # In practice shap's GradientExplainer PyTorch backend can return
            # this with axes in a different order than the input tensor it
            # was given (a known rough edge, especially when the wrapped
            # forward function transposes the tensor early, as ours does for
            # the conv layers). Rather than assume axis=-1 is the embedding
            # dim, detect it explicitly by matching against the model's
            # actual embedding_dim, and sum over whichever axis that is.
            shap_values = explainer.shap_values(embeds, nsamples=nsamples)
            malicious_shap = shap_values[1]  # class index 1 = malicious

            if batch_idx == 0:
                tqdm.write(f"[shap debug] embeds.shape={tuple(embeds.shape)} "
                           f"malicious_shap.shape={tuple(malicious_shap.shape)} "
                           f"embedding_dim={embed_dim}")

            if malicious_shap.shape[-1] == embed_dim:
                per_token = malicious_shap.sum(axis=-1)         # (batch, seq_len)
            elif malicious_shap.ndim == 3 and malicious_shap.shape[1] == embed_dim:
                per_token = malicious_shap.sum(axis=1)          # (batch, seq_len)
            else:
                raise RuntimeError(
                    f"Can't locate the embedding-dim axis in shap_values with "
                    f"shape {malicious_shap.shape} (expected {embed_dim} on "
                    f"axis 1 or axis -1). Compare against the printed "
                    f"embeds.shape above -- the axis ordering shap returned "
                    f"doesn't match either convention this code checks for."
                )

            ids_cpu = input_ids.detach().cpu().numpy()
            seq_len = min(ids_cpu.shape[1], per_token.shape[1])
            for b in range(ids_cpu.shape[0]):
                for t in range(seq_len):
                    tok_id = int(ids_cpu[b, t])
                    if tok_id == PAD_ID:
                        continue
                    id_to_score[tok_id] += float(per_token[b, t])
                    id_to_count[tok_id] += 1

            progress.set_postfix(unique_opcodes=len(id_to_score))

    return {
        tok_id: id_to_score[tok_id] / id_to_count[tok_id]
        for tok_id in id_to_score
        if id_to_count[tok_id] >= min_occurrences
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--n_background", type=int, default=64)
    parser.add_argument(
        "--explain_batch_size", type=int, default=8,
        help="Keep small -- GradientExplainer reruns forward/backward `nsamples` "
             "times per explained input; large batches get slow/OOM fast."
    )
    parser.add_argument(
        "--nsamples", type=int, default=50,
        help="Interpolation steps per input for the expected-gradients estimate."
    )
    parser.add_argument("--out_dir", default="./op_importance")
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config)
    device = torch.device(cfg.training.device if torch.cuda.is_available() else "cpu")

    vocab = load_vocab(cfg.data.vocab_path)
    id_to_op = {v: k for k, v in vocab.items()}

    samples = build_sample_index(cfg.data.manifest_paths, cfg.data.opcode_dirs, cfg.data.min_seq_len)
    train_samples, val_samples, _ = stratified_split(
        samples, cfg.data.train_split, cfg.data.val_split, cfg.data.test_split, cfg.data.split_seed
    )

    cfg.model.vocab_size = len(vocab)
    model = CNNLSTMClassifier(cfg.model).to(device)
    load_checkpoint(args.checkpoint, model, map_location=device)
    model.eval()

    # Background: independent reference batch from the train split.
    bg_ds = OpcodeDataset(train_samples, vocab, cfg.data.max_seq_len)
    bg_dl = DataLoader(bg_ds, batch_size=args.n_background, shuffle=True, collate_fn=collate_fn)
    background = build_background(bg_dl, model, device, n_background=args.n_background)

    # Explain ALL malicious val samples -- no subsampling.
    malicious_val_samples = [s for s in val_samples if s.label == 1]
    print(f"[shap] explaining {len(malicious_val_samples)} malicious val samples "
          f"against a background of {background.size(0)}")

    explain_ds = OpcodeDataset(malicious_val_samples, vocab, cfg.data.max_seq_len)
    explain_dl = DataLoader(explain_ds, batch_size=args.explain_batch_size,
                             shuffle=False, collate_fn=collate_fn)

    scores = compute_shap_opcode_importance(
        model, explain_dl, background, device, nsamples=args.nsamples
    )

    ranked = sorted(scores.items(), key=lambda kv: kv[1])
    benign_ops = [id_to_op[i] for i, s in ranked[:args.top_k] if i in id_to_op]
    malicious_ops = [id_to_op[i] for i, s in ranked[::-1][:args.top_k] if i in id_to_op]

    with open(f"{args.out_dir}/malicious_ops.json", "w") as f:
        json.dump(malicious_ops, f, indent=2)
    with open(f"{args.out_dir}/benign_ops.json", "w") as f:
        json.dump(benign_ops, f, indent=2)

    print("Top malicious-signal opcodes (SHAP):", malicious_ops[:10])
    print("Top benign-signal opcodes (SHAP):", benign_ops[:10])


if __name__ == "__main__":
    main()