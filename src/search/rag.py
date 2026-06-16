"""
src/search/rag.py

Retrieval-Augmented Generation katmanı — vLLM backend.

vLLM, http://localhost:8000/v1 adresinde OpenAI-uyumlu bir API kapısı sunar.
openai kütüphanesi bu endpoint'e doğrudan bağlanır; gerçek bir API anahtarı gerekmez.

Ortam değişkenleri:
    VLLM_BASE_URL   (varsayılan: http://localhost:8000/v1)
    VLLM_MODEL      (varsayılan: mistral  — vLLM'e yüklenen modelin adı)
    VLLM_API_KEY    (varsayılan: EMPTY    — vLLM herhangi bir değeri kabul eder)
"""

import os

from openai import OpenAI

VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
VLLM_MODEL    = os.getenv("VLLM_MODEL",    "Qwen/Qwen3.5-9B")
VLLM_API_KEY  = os.getenv("VLLM_API_KEY",  "EMPTY")

# Modül seviyesinde tek client — bağlantı havuzu yeniden kullanılır
_client = OpenAI(base_url=VLLM_BASE_URL)

_SYSTEM_PROMPT = (
    "Sen bir İş Sağlığı ve Güvenliği (İSG) uzmanısın. "
    "Sana gelen İSG sorusuna, YALNIZCA aşağıda verilen yasal bağlam (context) "
    "metinlerine sadık kalarak cevap üret. "
    "Eğer bağlamda sorunun cevabı yoksa, uydurma cevap (hallucination) üretme "
    "ve 'Bu konuda resmi kaynaklarda yeterli bilgi bulunamadı' de. "
    "Cevabını Türkçe ver."
)


def _build_context(results: list[dict]) -> str:
    parts = []
    for i, r in enumerate(results, 1):
        lines = [f"[Kaynak {i}]"]
        if r.get("question"):
            lines.append(f"Soru: {r['question']}")
        if r.get("text"):
            lines.append(f"Bilgi: {r['text']}")
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def ask(
    query: str,
    search_results: list[dict],
    temperature: float = 0.1,
    max_tokens: int = 1024,
) -> str:
    """
    Retrieval sonuçlarını context olarak vLLM'e gönderir ve Türkçe cevap döner.

    Args:
        query:          Kullanıcının ISG sorusu.
        search_results: engine.search() çıktısı.
        temperature:    Düşük değer → daha tutarlı, deterministik cevap.
        max_tokens:     Maksimum üretilecek token sayısı.

    Returns:
        LLM'in ürettiği Türkçe cevap metni.

    Raises:
        RuntimeError: vLLM'e bağlanılamadığında veya API hatasında.
    """
    context = _build_context(search_results)

    if not context.strip():
        return "Bu konuda resmi kaynaklarda yeterli bilgi bulunamadı."

    user_message = f"Bağlam:\n{context}\n\nSoru: {query}"

    try:
        response = _client.chat.completions.create(
            model=VLLM_MODEL,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user",   "content": user_message},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content.strip()

    except Exception as exc:
        err = str(exc)
        if "connection" in err.lower() or "refused" in err.lower():
            raise RuntimeError(
                f"vLLM'e bagilanamadi ({VLLM_BASE_URL}). "
                "vLLM'in calistigini dogrulayin: vllm serve <model>"
            )
        raise RuntimeError(f"vLLM hatasi: {exc}") from exc
