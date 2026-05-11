import numpy as np
from datetime import datetime

# Cache global para evitar chamadas lentas de datetime
_WEEKDAY_CACHE = {}

def vectorize(payload: dict, mcc_risk: dict, norm: dict) -> np.ndarray:
    tx = payload["transaction"]
    customer = payload["customer"]
    merchant = payload["merchant"]
    terminal = payload["terminal"]
    last_tx = payload.get("last_transaction")

    # OTIMIZAÇÃO EXTREMA: Extrair hora manualmente via fatiamento (s[11:13])
    # String format: "2026-05-11T19:59:52Z"
    ts_str = tx["requested_at"]
    hour = int(ts_str[11:13])
    
    # Cache para o dia da semana baseado apenas na parte da data
    date_part = ts_str[:10]
    weekday = _WEEKDAY_CACHE.get(date_part)
    if weekday is None:
        weekday = datetime.fromisoformat(date_part).weekday()
        _WEEKDAY_CACHE[date_part] = weekday

    # [0]-[4] Cálculos diretos
    v = np.empty(14, dtype=np.float32)
    
    amount = tx["amount"]
    v[0] = min(max(amount / norm["max_amount"], 0.0), 1.0)
    v[1] = min(max(tx["installments"] / norm["max_installments"], 0.0), 1.0)
    v[2] = min(max((amount / customer["avg_amount"]) / norm["amount_vs_avg_ratio"], 0.0), 1.0)
    v[3] = hour / 23.0
    v[4] = weekday / 6.0

    # [5]-[6] Lógica de transação anterior
    if last_tx:
        # Aqui ainda precisamos do datetime para o timestamp total, 
        # mas apenas quando há last_tx
        req_ts = datetime.fromisoformat(ts_str).timestamp()
        last_ts = datetime.fromisoformat(last_tx["timestamp"]).timestamp()
        minutes = (req_ts - last_ts) / 60.0
        v[5] = min(max(minutes / norm["max_minutes"], 0.0), 1.0)
        v[6] = min(max(last_tx["km_from_current"] / norm["max_km"], 0.0), 1.0)
    else:
        v[5] = -1.0
        v[6] = -1.0

    # [7]-[13] Demais campos
    m_km = norm["max_km"]
    v[7] = min(max(terminal["km_from_home"] / m_km, 0.0), 1.0)
    v[8] = min(max(customer["tx_count_24h"] / norm["max_tx_count_24h"], 0.0), 1.0)
    v[9] = 1.0 if terminal["is_online"] else 0.0
    v[10] = 1.0 if terminal["card_present"] else 0.0
    
    known = customer["known_merchants"]
    if isinstance(known, list):
        known = set(known)
    v[11] = 0.0 if merchant["id"] in known else 1.0
    
    v[12] = mcc_risk.get(merchant["mcc"], 0.5)
    v[13] = min(max(merchant["avg_amount"] / norm["max_merchant_avg_amount"], 0.0), 1.0)

    return v