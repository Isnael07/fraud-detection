import numpy as np


class IVFSearch:
    def __init__(self, index_data: dict, k: int = 5):
        self.centroids = index_data["centroids"]
        self.offsets = index_data["offsets"]
        self.vectors = index_data["vectors"]  # Espera-se que esteja ordenado por cluster
        self.labels = index_data["labels"]
        self.norms_sq = index_data["norms_sq"]

        self.k = k
        self.centroid_norms_sq = np.sum(self.centroids ** 2, axis=1)

    def fraud_score(self, q: np.ndarray) -> float:
        # q já é np.ndarray (float32) vindo do vectorize
        q_norm_sq = np.dot(q, q)

        # 1. Busca de Clusters (nprobe=1 para velocidade máxima)
        dots_c = np.dot(self.centroids, q)
        dist_to_centroids = q_norm_sq + self.centroid_norms_sq - 2.0 * dots_c

        # Seleciona apenas o cluster mais próximo (nprobe=1)
        c = np.argmin(dist_to_centroids)

        # OTIMIZAÇÃO PARA K=1: Caminho direto sem loops
        if self.k == 1:
            start, end = self.offsets[c], self.offsets[c + 1]
            if start == end: return 0.0

            v_slice = self.vectors[start:end]
            n_slice = self.norms_sq[start:end]
            
            # d = n_slice - 2.0 * <v,q> + q_norm_sq
            # n_slice e <v,q> são vetores de tamanho 'cluster_size'
            d_part = n_slice - 2.0 * np.dot(v_slice, q)
            
            # Só nos interessa o índice do mínimo
            idx = np.argmin(d_part)
            return 1.0 if self.labels[start + idx] else 0.0

        # Caso geral para K > 1 (se necessário no futuro)
        start, end = self.offsets[c], self.offsets[c + 1]
        if start == end: return 0.0
        
        v_slice = self.vectors[start:end]
        n_slice = self.norms_sq[start:end]
        l_slice = self.labels[start:end]

        dist_sq = n_slice + q_norm_sq - 2.0 * np.dot(v_slice, q)

        k_actual = min(self.k, len(dist_sq))
        top_k_idx = np.argpartition(dist_sq, k_actual - 1)[:k_actual]

        return float(np.sum(l_slice[top_k_idx])) / self.k