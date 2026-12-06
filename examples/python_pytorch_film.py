"""QuatronTokenizer + PyTorch 20-Channel Zero-Init FiLM Example.

Shows how to consume `encode_vectors` output directly in PyTorch without
extra CPU allocations, enforcing the Quatron channel status rules:
  - status == 0 (Known)        -> value + status embeddings
  - status in {1, 2} (Amb/Unk) -> status embedding only
  - status in {3, 4} (Inap/Pen)-> zero contribution
  - token_id < 16 (control)    -> zero contribution
"""

from __future__ import annotations

import numpy as np
import quatron_tokenizer as qt


def build_numpy_film_inputs(text: str, target: int = 65536) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tok = qt.QuatronTokenizer(target=target)
    vec = qt.numpy(tok.encode_vectors(text, bos=True, eos=True))
    # Copy out of read-only Buffer only if PyTorch requires writable tensors, or use torch.from_numpy
    ids = np.array(vec["ids"], dtype=np.int64, copy=True)[None, :]         # (1, T)
    val = np.array(vec["value"], dtype=np.uint8, copy=True)[None, :, :]    # (1, T, 20)
    stat = np.array(vec["status"], dtype=np.uint8, copy=True)[None, :, :]  # (1, T, 20)
    return ids, val, stat


def run_torch_demo() -> None:
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        ids, val, stat = build_numpy_film_inputs("Merhaba Türkiye! def add(a, b): return a + b")
        print(f"PyTorch not installed; prepared NumPy arrays: ids={ids.shape}, val={val.shape}, stat={stat.shape}")
        return

    class Quatron20ChFilm(nn.Module):
        def __init__(self, film_dim: int = 32):
            super().__init__()
            self.val_table = nn.Embedding(4 * 20 * 256, film_dim)
            self.stat_table = nn.Embedding(4 * 20 * 5, film_dim)
            self.register_buffer("ch_ids", torch.arange(20, dtype=torch.long).view(1, 1, 20), persistent=False)

        def forward(self, token_ids: torch.Tensor, chan_val: torch.Tensor, chan_stat: torch.Tensor) -> torch.Tensor:
            domain = chan_val[..., 0].long().clamp(0, 3).unsqueeze(-1)
            val = chan_val.long().clamp(0, 255)
            stat = chan_stat.long().clamp(0, 4)

            content_mask = (token_ids >= 16).unsqueeze(-1)
            valid_mask = (stat <= 2) & content_mask
            known_mask = (stat == 0) & content_mask

            dom_ch = domain * 20 + self.ch_ids
            stat_idx = torch.where(valid_mask, dom_ch * 5 + stat, torch.zeros_like(stat))
            val_idx = torch.where(known_mask, dom_ch * 256 + val, torch.zeros_like(val))

            s_vec = self.stat_table(stat_idx) * valid_mask.unsqueeze(-1).float()
            v_vec = self.val_table(val_idx) * known_mask.unsqueeze(-1).float()
            n_valid = valid_mask.sum(dim=-1, keepdim=True).clamp_min(1).float()
            z = (s_vec + v_vec).sum(dim=2) * torch.rsqrt(n_valid)
            return z * content_mask.float()

    ids_np, val_np, stat_np = build_numpy_film_inputs(
        "<think>Adım 1</think>\nMerhaba Türkiye! ```rust\nfn main() {}\n```"
    )
    film = Quatron20ChFilm(film_dim=32)
    z = film(torch.from_numpy(ids_np), torch.from_numpy(val_np), torch.from_numpy(stat_np))
    assert torch.all(z[:, 0, :] == 0), "BOS control position must emit zero FiLM conditioning"
    print(f"PyTorch FiLM output shape={tuple(z.shape)}, params={sum(p.numel() for p in film.parameters()):,}")


if __name__ == "__main__":
    run_torch_demo()
