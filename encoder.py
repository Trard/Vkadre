import ssl
import threading
import time
import httpx
from functools import lru_cache

import numpy as np


def unit(vector):
    v = np.asarray(vector, dtype=np.float32)
    if v.shape != (1024,):
        raise ValueError("Размерность эмбеддинга отличается от индексной")
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n == 0:
        raise ValueError("Некорректный эмбеддинг")
    return v / n


class Encoder:
    def __init__(self, key, work):
        self.key = key
        self.work = work
        self.retry_after = 0
        self.local_ready = False
        self.lock = threading.Lock()
        self.tls = ssl.create_default_context()
        cert = work / "mai-tls/root.pem"
        if cert.exists():
            self.tls.load_verify_locations(cafile=str(cert))

        self.http = httpx.Client(base_url="https://api-ai.mai.ru/v1/",
                                 headers={"Authorization":"Bearer "+key}, verify=self.tls,
                                 limits=httpx.Limits(keepalive_expiry=30))

    def mai(self,path,body,timeout):
        try:
            response=self.http.post(path,json=body,timeout=timeout)
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise OSError("МАИ не ответил на запрос") from error
        return response.json()

    @lru_cache(maxsize=256)
    def remote(self, texts):
        data = self.mai("embeddings", {"model": "bge-m3", "input": list(texts)}, 8)
        rows = sorted(data["data"], key=lambda row: row["index"])
        if [row["index"] for row in rows] != list(range(len(texts))):
            raise ValueError("МАИ вернул неполный пакет эмбеддингов")
        return np.stack([unit(row["embedding"]) for row in rows])

    def load_local(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        folder = self.work / "bge-runtime"
        self.tokenizer = Tokenizer.from_file(str(folder/"tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        self.session = ort.InferenceSession(str(folder/"model.onnx"), options, providers=["CPUExecutionProvider"])

    def local(self, text):
        encoding = self.tokenizer.encode(text)
        inputs = {"input_ids": encoding.ids, "attention_mask":encoding.attention_mask,
                  "token_type_ids":encoding.type_ids}
        tensors = {i.name: np.array([inputs[i.name]], dtype=np.int64) for i in self.session.get_inputs()}
        for output in self.session.run(None,tensors):
            if output.shape == (1,1024):
                return unit(output[0])
        raise ValueError("Модель не вернула вектор предложения")

    @lru_cache(maxsize=256)
    def local_cached(self, text):
        return self.local(text)

    def encode(self, texts):
        if self.key and time.monotonic() >= self.retry_after:
            try:
                return self.remote(tuple(texts)), "BGE-M3 · МАИ"
            except (OSError,ValueError,KeyError,IndexError,TypeError):
                self.retry_after = time.monotonic()+60
        if self.local_ready:
            return np.stack([self.local_cached(text) for text in texts]), "BGE-M3 · локально"
        raise RuntimeError("МАИ не вернул вектор запроса. Повторите поиск позже.")
