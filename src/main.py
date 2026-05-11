"""
Entry point — inicializa aplicação ASGI.
"""

import os
import sys

# Adicionar raiz do projeto ao path
sys.path.insert(
    0,
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

from src.loader import (
    load_references,
    load_mcc_risk,
    load_normalization,
)

from src.search import IVFSearch
from src.server import FraudDetectionApp

print("=" * 60)
print("Rinha de Backend 2026 -- Deteccao de Fraude")
print("=" * 60)

# Carregar dados
print("\n[1/3] Carregando dados...")
mcc_risk = load_mcc_risk()
norm = load_normalization()
_, _, _, index_data = load_references()

# Inicializar busca
print("\n[2/3] Inicializando motor de busca...")
search_engine = IVFSearch(
    index_data,
    k=1
)

# Criar app ASGI
print("\n[3/3] Criando aplicação ASGI...")
app = FraudDetectionApp(
    search_engine,
    mcc_risk,
    norm
)

print("\n-> Aplicação pronta!")
print("=" * 60)