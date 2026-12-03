import re
from functools import lru_cache

def exact_id(query):
    q = query.strip().upper()
    if re.fullmatch(r"[0-9]{6,}",q):
        return "MDR-"+q
    if re.fullmatch(r"Z-[0-9]+-[0-9]+|MDR-[0-9]+",q):
        return q
    return None

MODEL = "minishlab/potion-base-2M"
REVISION = "389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da"


def embedding_search(local, docs):
    import numpy as np
    from model2vec import StaticModel
    from huggingface_hub import snapshot_download
    path = local or snapshot_download(MODEL, revision=REVISION, ignore_patterns=["onnx/*"])
    model = StaticModel.from_pretrained(path)
    vectors = model.encode([d.page_content for d in docs])
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)

    def rank(query):
        identity = exact_id(query)
        if identity:
            return [d.metadata["id"] for d in docs if d.metadata["id"] == identity]
        vector = model.encode([query])[0]
        scores = vectors @ vector / max(np.linalg.norm(vector), 1e-12)
        return [docs[i].metadata["id"] for i in np.argsort(-scores, kind="stable") if scores[i] >= .45]
    return rank


