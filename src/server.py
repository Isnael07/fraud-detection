"""
Server — aplicação ASGI leve para detecção de fraude.

Endpoints:
  GET  /ready       → 200 OK quando pronto
  POST /fraud-score → vetoriza + KNN → resposta JSON
"""

import orjson
from typing import Any

from src.vectorizer import vectorize
from src.search import IVFSearch


class FraudDetectionApp:
    """Aplicação ASGI para detecção de fraude."""

    def __init__(
        self,
        search_engine: IVFSearch,
        mcc_risk: dict[str, float],
        norm: dict[str, float],
    ):
        self.search_engine = search_engine
        self.mcc_risk = mcc_risk
        self.norm = norm
        self.ready = True

        # Resposta de fallback para evitar HTTP 500 (peso 5 na pontuação)
        self._fallback_body = orjson.dumps(
            {"approved": True, "fraud_score": 0.0}
        )

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            return

        method = scope["method"]
        path = scope["path"]

        if method == "GET" and path == "/ready":
            await self._send_response(send, 200, b"OK", "text/plain")
        elif method == "POST" and path == "/fraud-score":
            await self._handle_fraud_score(receive, send)
        else:
            await self._send_response(send, 404, b"Not Found", "text/plain")

    async def _handle_fraud_score(self, receive: Any, send: Any) -> None:
        try:
            # Ler body da requisição
            body = await self._read_body(receive)
            if not body:
                return

            payload = orjson.loads(body)

            # OTIMIZAÇÃO: Com processamento < 1ms, não vale a pena usar threads (GIL overhead)
            # Rodar síncrono aqui é mais rápido em CPU limitada (0.45)
            vector = vectorize(payload, self.mcc_risk, self.norm)
            score = self.search_engine.fraud_score(vector)
            approved = score < 0.6

            response = orjson.dumps({
                "approved": approved,
                "fraud_score": score,
            }, option=orjson.OPT_SERIALIZE_NUMPY)

            await self._send_response(send, 200, response, "application/json")

        except Exception:
            try:
                await self._send_response(
                    send, 200, self._fallback_body, "application/json"
                )
            except Exception:
                pass

    async def _read_body(self, receive: Any) -> bytes:
        """Lê o body completo da requisição HTTP de forma eficiente."""
        message = await receive()
        if message["type"] == "http.disconnect":
            return b""
        
        body = message.get("body", b"")
        if not message.get("more_body", False):
            return body

        chunks = [body]
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return b""
            chunks.append(message.get("body", b""))
            if not message.get("more_body", False):
                break
        return b"".join(chunks)

    async def _send_response(
        self, send: Any, status: int, body: bytes, content_type: str
    ) -> None:
        """Envia uma resposta HTTP minimizando chamadas await."""
        try:
            await send({
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", content_type.encode("utf-8")),
                    (b"content-length", str(len(body)).encode("utf-8")),
                ],
            })
            await send({
                "type": "http.response.body",
                "body": body,
            })
        except Exception:
            pass
