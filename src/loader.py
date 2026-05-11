"""
Loader — carrega e pré-processa os arquivos de referência.
Otimizado para compartilhamento de memoria (mmap) e busca por produto escalar.
"""

import gzip
import orjson
import os
import time
import numpy as np


def _resources_path(filename: str) -> str:
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, "resources", filename)


def load_references(path: str | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Retorna (vectors, is_fraud, norms_sq, index_data).
    Usa mmap para compartilhar memoria entre instâncias.
    """
    if path is None:
        path = _resources_path("references.json.gz")

    cache_dir = os.path.join(os.path.dirname(path), "cache")
    vectors_cache = os.path.join(cache_dir, "vectors_f32.npy")
    labels_cache = os.path.join(cache_dir, "is_fraud.npy")
    norms_cache = os.path.join(cache_dir, "norms_sq_f32.npy")
    
    # Novos arquivos para ANN
    centroids_cache = os.path.join(cache_dir, "centroids.npy")
    offsets_cache = os.path.join(cache_dir, "cluster_offsets.npy")
    sorted_vectors_cache = os.path.join(cache_dir, "sorted_vectors.npy")
    sorted_labels_cache = os.path.join(cache_dir, "sorted_labels.npy")
    sorted_norms_cache = os.path.join(cache_dir, "sorted_norms_sq.npy")

    all_cached = all(os.path.exists(p) for p in [
        vectors_cache, labels_cache, norms_cache,
        centroids_cache, offsets_cache, 
        sorted_vectors_cache, sorted_labels_cache, sorted_norms_cache
    ])

    if all_cached:
        print("Carregando index ANN do cache (mmap)...", flush=True)
        index_data = {
            "centroids": np.load(centroids_cache),
            "offsets": np.load(offsets_cache),
            "vectors": np.load(sorted_vectors_cache, mmap_mode='r'),
            "labels": np.load(sorted_labels_cache, mmap_mode='r'),
            "norms_sq": np.load(sorted_norms_cache, mmap_mode='r'),
        }
        print(f"  -> {index_data['centroids'].shape[0]} clusters mapeados", flush=True)
        return None, None, None, index_data

    # Se não houver cache, carrega o original e gera o index
    print(f"Carregando referencias e gerando index em {path}...", flush=True)
    t0 = time.time()

    with gzip.open(path, "rt", encoding="utf-8") as f:
        data = orjson.loads(f.read())

    n = len(data)
    vectors = np.empty((n, 14), dtype=np.float32)
    is_fraud = np.empty(n, dtype=np.bool_)

    for i, entry in enumerate(data):
        vectors[i] = entry["vector"]
        is_fraud[i] = entry["label"] == "fraud"

    norms_sq = np.sum(vectors * vectors, axis=1).astype(np.float32)

    # Gerar Index ANN (IVF)
    num_clusters = 1024
    print(f"  Gerando {num_clusters} clusters (ANN)...", flush=True)
    
    # Mini-batch K-Means simplificado
    # 1. Centroids iniciais aleatórios (usando amostragem maior)
    indices = np.random.choice(n, num_clusters, replace=False)
    centroids = vectors[indices].copy()
    
    # 2. Mais iterações de refinamento para melhor equilíbrio
    for i in range(5):
        # Amostragem maior para melhor convergência
        sample = vectors[::5] 
        dots = np.dot(sample, centroids.T)
        assign = np.argmax(dots, axis=1)
        for c in range(num_clusters):
            mask = (assign == c)
            if np.any(mask):
                centroids[c] = np.mean(sample[mask], axis=0)
        print(f"    Iteração {i+1}/5 concluída", flush=True)

    # 3. Atribuição final para todos
    print("  Atribuindo vetores aos clusters...", flush=True)
    assignments = np.empty(n, dtype=np.int32)
    batch_size = 100000
    for i in range(0, n, batch_size):
        batch = vectors[i:i+batch_size]
        # Distância Euclidiana ao quadrado: ||a-b||^2 = ||a||^2 + ||b||^2 - 2<a,b>
        c_norms_sq = np.sum(centroids * centroids, axis=1)
        dist_sq = norms_sq[i:i+batch_size, np.newaxis] + c_norms_sq - 2.0 * np.dot(batch, centroids.T)
        assignments[i:i+batch_size] = np.argmin(dist_sq, axis=1)

    # 4. Ordenar dados por cluster para mmap eficiente
    sort_idx = np.argsort(assignments)
    sorted_vectors = vectors[sort_idx]
    sorted_labels = is_fraud[sort_idx]
    sorted_norms = norms_sq[sort_idx]
    
    offsets = np.zeros(num_clusters + 1, dtype=np.int32)
    counts = np.bincount(assignments, minlength=num_clusters)
    offsets[1:] = np.cumsum(counts)

    os.makedirs(cache_dir, exist_ok=True)
    np.save(centroids_cache, centroids)
    np.save(offsets_cache, offsets)
    np.save(sorted_vectors_cache, sorted_vectors)
    np.save(sorted_labels_cache, sorted_labels)
    np.save(sorted_norms_cache, sorted_norms)
    
    np.save(vectors_cache, vectors)
    np.save(labels_cache, is_fraud)
    np.save(norms_cache, norms_sq)

    print(f"  -> Index salvo. Tempo total: {time.time()-t0:.1f}s", flush=True)
    
    return None, None, None, {
        "centroids": centroids,
        "offsets": offsets,
        "vectors": np.load(sorted_vectors_cache, mmap_mode='r'),
        "labels": np.load(sorted_labels_cache, mmap_mode='r'),
        "norms_sq": np.load(sorted_norms_cache, mmap_mode='r'),
    }


def load_mcc_risk(path: str | None = None) -> dict[str, float]:
    if path is None:
        path = _resources_path("mcc_risk.json")
    with open(path, "r", encoding="utf-8") as f:
        return orjson.loads(f.read())


def load_normalization(path: str | None = None) -> dict[str, float]:
    if path is None:
        path = _resources_path("normalization.json")
    with open(path, "r", encoding="utf-8") as f:
        return orjson.loads(f.read())

