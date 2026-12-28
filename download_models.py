"""Explicitly provision both pinned local snapshots."""

from huggingface_hub import snapshot_download

MODEL = "minishlab/potion-base-2M"
REVISION = "389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da"
CROSS = "cross-encoder/ms-marco-MiniLM-L6-v2"
CROSS_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"

if __name__ == "__main__":
    for name, revision, folder in [
        (MODEL, REVISION, ".model"),
        (CROSS, CROSS_REVISION, ".reranker"),
    ]:
        snapshot_download(
            name,
            revision=revision,
            local_dir=folder,
            allow_patterns=["*.json", "model.safetensors", "vocab.txt"],
        )
