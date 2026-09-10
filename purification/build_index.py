"""
Rebuilds the sha256 -> shard_filename index for each category, purely from
the ORIGINAL local source folders (not the tars, which don't need to exist
locally anymore -- they're already uploaded to Hugging Face). This works
because the tar-building step sorted files and chunked them into fixed-size
groups deterministically, so replaying that same sort+chunk here reproduces
the exact same mapping.

Requires: the original source folders (opcode_representation, BMOP_test,
etc.) still present locally. Does NOT require the tar files.
"""
import json
from pathlib import Path
from huggingface_hub import upload_file

REPO_ID = "HemaTheHema/D-mop"
SHARD_FILE_COUNT = 5000
OUT_DIR = Path("D:/Knights/index_tmp")
OUT_DIR.mkdir(exist_ok=True)


def build_and_upload_index(category, src_dir, pattern="*"):
    files = sorted(f for f in Path(src_dir).glob(pattern) if f.is_file())
    index = {}
    for i, f in enumerate(files):
        shard_num = i // SHARD_FILE_COUNT
        shard_name = f"{category}_{shard_num:04d}.tar"
        index[f.name] = shard_name  # f.name == "<sha256>.json"

    out_path = OUT_DIR / f"{category}_index.json"
    out_path.write_text(json.dumps(index))
    upload_file(
        path_or_fileobj=str(out_path),
        path_in_repo=f"{category}_index.json",
        repo_id=REPO_ID,
        repo_type="dataset",
    )
    print(f"{category}: indexed {len(index)} files -> uploaded {category}_index.json")


build_and_upload_index("opcode", "D:/Knights/data/opcode_representation", "*.json")
build_and_upload_index("normal_test", "D:/Knights/test/normal_test")
build_and_upload_index("BMOP_test2", "D:/Knights/test/BMOP_test2")
# build_and_upload_index("BMOP_test_hard", "D:/Knights/test/BMOP_test_hard")
# build_and_upload_index("BMOP_test", "D:/Knights/test/BMOP_test")