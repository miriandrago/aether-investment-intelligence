"""Local hybrid retrieval: BM25 + normalized dense vectors, fused by rank."""
import hashlib
import json
from functools import lru_cache
import numpy as np

MODEL="BAAI/bge-small-en-v1.5"
@lru_cache(maxsize=1)
def embedder():
    from fastembed import TextEmbedding
    return TextEmbedding(model_name=MODEL,threads=2)

def texts(corpus):
    return tuple(" ".join(str(x.get(k,"")) for k in ("title","locator","summary","tags")) for x in corpus)

@lru_cache(maxsize=2)
def document_vectors(passages):
    values=np.asarray(list(embedder().embed(list(passages))),dtype=np.float32)
    return values/np.maximum(np.linalg.norm(values,axis=1,keepdims=True),1e-12)

def dense_scores(question,corpus):
    docs=document_vectors(texts(corpus))
    query=np.asarray(next(iter(embedder().query_embed(question))),dtype=np.float32)
    query=query/max(float(np.linalg.norm(query)),1e-12)
    return (docs@query).tolist()

def hybrid(question,corpus,lexical,k=3,score_fn=dense_scores):
    """RRF over lexical and dense candidates; heuristic threshold is not calibrated."""
    similarities=score_fn(question,corpus)
    if len(similarities)!=len(corpus) or not all(np.isfinite(v) for v in similarities):
        raise ValueError("Invalid embedding scores")
    lex={e["id"]:i+1 for i,e in enumerate(lexical)}
    dense=sorted(range(len(corpus)),key=lambda i:(-similarities[i],corpus[i]["id"]))[:max(k*3,10)]
    dr={corpus[i]["id"]:j+1 for j,i in enumerate(dense) if similarities[i]>=.62}
    scored=[]
    for i,e in enumerate(corpus):
        eid=e["id"]
        if eid not in lex and eid not in dr:
            continue
        score=(1/(60+lex[eid]) if eid in lex else 0)+(1/(60+dr[eid]) if eid in dr else 0)
        scored.append({**e,"score":round(score,6),"cosine":round(float(similarities[i]),5),"retrieval":"hybrid_rrf","embedding_model":MODEL})
    return sorted(scored,key=lambda e:(-e["score"],-e["cosine"],e["id"]))[:k]
