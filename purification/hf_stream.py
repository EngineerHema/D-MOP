"""
On-demand shard fetcher for opcode data hosted on Hugging Face Hub as tar
shards. Downloads + extracts a shard only when a sample from it is first
requested, keeps a bounded local cache (LRU eviction of whole shards) so we
never need the full dataset on disk at once.

Requires an index file per category mapping "<sha256>.json" -> "<shard>.tar",
built at upload time (see build_index.py) and uploaded to the same HF
dataset repo.
"""
import json
import os
import random
import shutil
import tarfile
from collections import OrderedDict
from pathlib import Path

from filelock import FileLock
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import disable_progress_bars

# Silence huggingface_hub's own per-file tqdm bars (the noisy
# "downloading bytes: ####|" / "reconstructing file: ####|" lines). We print
# our own single-line notice around each shard download instead, so shard
# fetches don't compete for terminal space with the epoch progress bar in
# train_vae.py.
disable_progress_bars()


# Tracks whether we're currently in a "paused for download" stretch, shared
# across every HFShardStore instance/category (a training step can pull from
# several categories). We only want ONE print at the start of a pause, not
# one per shard -- so this resets (silently) the moment a shard is served
# from cache without needing a download, since that's what actually means
# training is moving again; it gets set again the next time a real pause
# starts.
class _PauseTracker:
    active = False


def _mark_resumed():
    _PauseTracker.active = False


def _mark_paused():
    """Prints the pause notice once per pause; no-op on repeat calls until
    _mark_resumed() is called in between."""
    if not _PauseTracker.active:
        print("[stream] pausing to download data...", flush=True)
        _PauseTracker.active = True


class HFShardStore:
    """Handles ONE category (e.g. "opcode", "normal_test", "BMOP_test2").

    File layout expected in the HF dataset repo:
        <category>_index.json      -> {"<sha256>.json": "<category>_0000.tar", ...}
        <category>_0000.tar, <category>_0001.tar, ...
    """

    def __init__(self, repo_id, category, cache_dir, max_cache_gb=8.0, repo_type="dataset"):
        self.repo_id = repo_id
        self.category = category
        self.repo_type = repo_type
        self.cache_dir = Path(cache_dir) / category
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # max_cache_gb=None (or <=0) means "unlimited" -- once you've got
        # disk space for the whole dataset, every shard downloads exactly
        # once and is kept forever; eviction is skipped entirely (not just
        # a huge budget that never gets hit -- the eviction scan/lock is
        # bypassed outright, so there's no per-download overhead either).
        if max_cache_gb is None or max_cache_gb <= 0:
            self.max_cache_bytes = None
        else:
            self.max_cache_bytes = int(max_cache_gb * 1024**3)

        index_path = hf_hub_download(
            repo_id=repo_id,
            filename=f"{category}_index.json",
            repo_type=repo_type,
        )
        with open(index_path) as f:
            self.index = json.load(f)

        self._shard_dirs = OrderedDict()

    def exists(self, sha256):
        return f"{sha256}.json" in self.index

    def _extract_dir_for(self, shard_name):
        return self.cache_dir / Path(shard_name).stem

    def _touch(self, path):
        """Bump a shard dir's mtime so it reads as 'recently used' for LRU
        purposes -- this is what lets eviction stay correct across
        DataLoader worker processes (mtime is visible on disk to all of
        them, unlike an in-memory OrderedDict local to one process)."""
        try:
            os.utime(path, None)
        except OSError:
            pass

    def _extracted_shard_dirs(self):
        """Scan cache_dir directly for extracted shard directories. Unlike
        tracking only what THIS instance has touched, this reflects what
        every worker process sharing this cache_dir has downloaded, so
        eviction can actually keep total on-disk usage under max_cache_gb
        regardless of num_workers."""
        dirs = []
        for d in self.cache_dir.iterdir():
            if not d.is_dir():
                continue
            if d.name.startswith("_tars_tmp") or d.name.startswith("_extracting_"):
                continue
            dirs.append(d)
        return dirs

    def _ensure_shard(self, shard_name):
        extract_dir = self._extract_dir_for(shard_name)

        if extract_dir.exists():
            _mark_resumed()  # served from cache -- training is moving, not paused
            self._touch(extract_dir)
            self._shard_dirs[shard_name] = extract_dir
            self._shard_dirs.move_to_end(shard_name)
            return extract_dir

        lock_path = self.cache_dir / f".{shard_name}.lock"

        with FileLock(str(lock_path)):
            # Another worker/process may have created it while we waited.
            if extract_dir.exists():
                _mark_resumed()
                self._touch(extract_dir)
                self._shard_dirs[shard_name] = extract_dir
                self._shard_dirs.move_to_end(shard_name)
                return extract_dir

            # Make room before downloading.
            self._evict_if_needed(headroom_bytes=1.5 * 1024**3)

            tmp_download_dir = self.cache_dir / "_tars_tmp"
            tmp_download_dir.mkdir(parents=True, exist_ok=True)

            # One print per pause, not one per shard -- see _PauseTracker.
            _mark_paused()

            tar_local = hf_hub_download(
                repo_id=self.repo_id,
                filename=shard_name,
                repo_type=self.repo_type,
                local_dir=str(tmp_download_dir),
            )

            tmp_extract_dir = self.cache_dir / f"_extracting_{Path(shard_name).stem}"

            if tmp_extract_dir.exists():
                shutil.rmtree(tmp_extract_dir, ignore_errors=True)

            tmp_extract_dir.mkdir(parents=True)

            try:
                with tarfile.open(tar_local) as tar:
                    tar.extractall(tmp_extract_dir)

                # Atomic rename after extraction completes.
                os.replace(tmp_extract_dir, extract_dir)

            except Exception:
                shutil.rmtree(tmp_extract_dir, ignore_errors=True)
                raise

            finally:
                # Delete the downloaded tar immediately.
                try:
                    os.remove(tar_local)
                except OSError:
                    pass

        self._touch(extract_dir)
        self._shard_dirs[shard_name] = extract_dir
        self._evict_if_needed()

        return extract_dir

    def _current_cache_bytes(self, dirs=None):
        if dirs is None:
            dirs = self._extracted_shard_dirs()

        total = 0
        for d in dirs:
            for f in d.rglob("*"):
                if f.is_file():
                    total += f.stat().st_size

        return total

    def _evict_if_needed(self, headroom_bytes=0):
        """Evict least-recently-touched shards (by on-disk mtime) until
        under budget. Scans the shared cache_dir rather than this
        instance's own bookkeeping, and takes its own lock, so this is
        safe to call concurrently from multiple DataLoader workers.

        No-op when max_cache_bytes is None (unlimited cache): every shard
        just accumulates on disk and is downloaded at most once."""
        if self.max_cache_bytes is None:
            return

        budget = self.max_cache_bytes - headroom_bytes
        evict_lock_path = self.cache_dir / ".evict.lock"

        with FileLock(str(evict_lock_path)):
            dirs = self._extracted_shard_dirs()
            dirs.sort(key=lambda d: d.stat().st_mtime)  # oldest-touched first

            total = self._current_cache_bytes(dirs)
            i = 0
            while total > budget and i < len(dirs):
                victim = dirs[i]
                i += 1
                victim_bytes = sum(f.stat().st_size for f in victim.rglob("*") if f.is_file())
                shutil.rmtree(victim, ignore_errors=True)
                total -= victim_bytes
                self._shard_dirs.pop(victim.name, None)

    def get_path(self, sha256):
        """Returns local path to <sha256>.json."""

        filename = f"{sha256}.json"
        shard_name = self.index[filename]

        extract_dir = self._ensure_shard(shard_name)

        return extract_dir / filename


def build_opcode_sources(data_cfg):
    """Returns opcode sources."""

    if not data_cfg.get("use_hf_streaming", False):
        return list(data_cfg.opcode_dirs)

    repo_id = data_cfg.hf_repo_id
    cache_dir = data_cfg.get("cache_dir", "./hf_cache")

    # cache_max_gb: null (or omitted with no default meaningful to you) ->
    # unlimited cache, i.e. download the whole dataset once and keep it.
    raw_max_cache_gb = data_cfg.get("cache_max_gb", 8.0)
    max_cache_gb = float(raw_max_cache_gb) if raw_max_cache_gb is not None else None

    categories = data_cfg.hf_opcode_categories

    return [
        HFShardStore(
            repo_id,
            cat,
            cache_dir,
            max_cache_gb=max_cache_gb,
        )
        for cat in categories
    ]


def resolve_manifest_paths(data_cfg):
    """Resolve manifest paths."""

    if not data_cfg.get("use_hf_streaming", False):
        return list(data_cfg.manifest_paths)

    repo_id = data_cfg.hf_repo_id

    return [
        hf_hub_download(
            repo_id=repo_id,
            filename=fname,
            repo_type="dataset",
        )
        for fname in data_cfg.hf_manifest_files
    ]


def _grouped_batch_count(shard_names, shard_to_indices, batch_size, shards_in_flight):
    """Number of batches produced by chunking shards_in_flight-sized GROUPS
    of shards (matching how __iter__ actually concatenates a group before
    slicing into batches), rather than summing ceil(shard_size/batch_size)
    per individual shard -- the latter overcounts whenever a group's
    per-shard remainders would otherwise combine into shared batches.
    """
    total = 0
    for i in range(0, len(shard_names), shards_in_flight):
        group = shard_names[i:i + shards_in_flight]
        group_size = sum(len(shard_to_indices[s]) for s in group)
        if group_size:
            total += (group_size + batch_size - 1) // batch_size
    return total


class ShardLocalBatchSampler:
    """
    Training sampler that groups samples by shard.

    Samples are selected according to the supplied sample weights (same
    class-balancing weights train_vae.py would otherwise hand to a plain
    WeightedRandomSampler), but batches are constructed from a limited
    number of shards at a time so only `shards_in_flight` shards need to be
    resident on disk at once.

    Balancing is done WITHIN each shard group (weighted sampling with
    replacement, same count as the group's raw size) rather than globally,
    since only the samples in the currently-loaded shards are available to
    draw from at any point in an epoch. This keeps shard locality intact
    while still oversampling the minority class every epoch.
    """

    def __init__(
        self,
        indexed,
        sample_weights,
        batch_size,
        shards_in_flight=2,
    ):
        self.batch_size = batch_size
        self.shards_in_flight = shards_in_flight

        shard_to_indices = {}

        for idx, (opcode_source, _label, sha256) in enumerate(indexed):
            shard_name = opcode_source.index[f"{sha256}.json"]

            shard_to_indices.setdefault(shard_name, []).append(idx)

        self.shard_to_indices = shard_to_indices
        self.shard_names = list(shard_to_indices.keys())

        self.sample_weights = sample_weights

    def __iter__(self):
        # Shuffle shard order each epoch.
        shard_names = self.shard_names.copy()
        random.shuffle(shard_names)

        for i in range(0, len(shard_names), self.shards_in_flight):
            group = shard_names[i:i + self.shards_in_flight]

            indices = []

            for shard_name in group:
                indices.extend(self.shard_to_indices[shard_name])

            if not indices:
                continue

            # Weighted resample WITH replacement, restricted to the samples
            # in this shard group -- mirrors WeightedRandomSampler's
            # per-sample class weighting (used in the non-streaming path)
            # while only ever touching the shards currently on disk.
            weights = [self.sample_weights[idx] for idx in indices]
            sampled = random.choices(indices, weights=weights, k=len(indices))

            # Create batches.
            for start in range(0, len(sampled), self.batch_size):
                yield sampled[start:start + self.batch_size]

    def __len__(self):
        # Shard order is reshuffled every epoch, so this is an estimate
        # (grouping, and therefore exact remainder-packing, varies epoch to
        # epoch) -- but using the stored order to form groups is a much
        # tighter estimate than summing per-shard batch counts.
        return _grouped_batch_count(
            self.shard_names, self.shard_to_indices, self.batch_size, self.shards_in_flight,
        )


class ShardLocalEvalBatchSampler:
    """
    Evaluation sampler that groups samples by shard.

    Unlike training:
      - no random sampling
      - no replacement
      - no class weighting

    Every validation/test sample is evaluated exactly once.

    Only shards_in_flight shards are processed at a time.
    """

    def __init__(
        self,
        indexed,
        batch_size,
        shards_in_flight=2,
    ):
        self.batch_size = batch_size
        self.shards_in_flight = shards_in_flight

        shard_to_indices = {}

        for idx, (opcode_source, _label, sha256) in enumerate(indexed):
            shard_name = opcode_source.index[f"{sha256}.json"]

            shard_to_indices.setdefault(shard_name, []).append(idx)

        self.shard_to_indices = shard_to_indices
        self.shard_names = list(shard_to_indices.keys())

    def __iter__(self):
        # Deterministic order for validation/test.
        for i in range(
            0,
            len(self.shard_names),
            self.shards_in_flight,
        ):
            group = self.shard_names[
                i:i + self.shards_in_flight
            ]

            indices = []

            for shard_name in group:
                indices.extend(
                    self.shard_to_indices[shard_name]
                )

            for start in range(
                0,
                len(indices),
                self.batch_size,
            ):
                yield indices[
                    start:start + self.batch_size
                ]

    def __len__(self):
        # Eval order is deterministic (no shuffling), so this exactly
        # matches the number of batches __iter__ actually yields.
        return _grouped_batch_count(
            self.shard_names, self.shard_to_indices, self.batch_size, self.shards_in_flight,
        )