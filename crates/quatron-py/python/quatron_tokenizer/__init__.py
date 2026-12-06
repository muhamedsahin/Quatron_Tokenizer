"""QuatronTokenizer: KoktenV2 (TR) + CodexTokenizer (22 dil Kod/Math) + EnglishTokenizer (EN).

Tek çatı, sıfır kopya (`Buffer` -> `numpy.asarray`), GIL serbest paralel toplu kodlama ve
nedensel (`available_at <= t`) 20 kanallı çok-alanlı tokenizer.
"""

from __future__ import annotations

from typing import Any

from ._quatron import (
    BOS,
    CHANNELS,
    CHAT_ASSISTANT,
    CHAT_SYSTEM,
    CHAT_USER,
    CLS,
    EOS,
    EOT,
    EXTRA_7,
    FIM_MIDDLE,
    FIM_PAD,
    FIM_PREFIX,
    FIM_SUFFIX,
    MASK,
    PAD,
    REGISTRY_JSON,
    SEP,
    STATUS,
    TARGETS,
    UNCH,
    UNK,
    Buffer,
    QuatronTokenizer,
    ShardSampler,
    Stream,
    UnifiedVocab,
    __version__,
    encode_corpus,
    verify_corpus,
)


def numpy(obj: Any) -> Any:
    """`Buffer` (veya içindeki dict/tuple) nesnelerini sıfır kopya `numpy.ndarray` görünümüne çevirir."""
    import numpy as np

    if isinstance(obj, Buffer):
        return np.asarray(obj)
    if isinstance(obj, dict):
        return {k: numpy(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(numpy(v) for v in obj)
    if isinstance(obj, list):
        return [numpy(v) for v in obj]
    return obj


__all__ = [
    "Buffer",
    "QuatronTokenizer",
    "Stream",
    "UnifiedVocab",
    "ShardSampler",
    "numpy",
    "encode_corpus",
    "verify_corpus",
    "UNCH",
    "CHANNELS",
    "STATUS",
    "TARGETS",
    "REGISTRY_JSON",
    "PAD",
    "UNK",
    "BOS",
    "EOS",
    "MASK",
    "SEP",
    "CLS",
    "EOT",
    "CHAT_USER",
    "CHAT_ASSISTANT",
    "CHAT_SYSTEM",
    "FIM_PREFIX",
    "FIM_MIDDLE",
    "FIM_SUFFIX",
    "FIM_PAD",
    "EXTRA_7",
    "__version__",
]
