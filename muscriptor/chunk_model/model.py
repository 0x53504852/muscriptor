"""The transcription network: a decoder-only transformer over audio frames and note tokens.

The input of one decoding step is a sequence of up to 9 chunks (the earlier ones are the
context of the last one):

    start (2 vectors)
    per chunk: [231 log-mel frames | BOS | its tokens] (+ the cut-or-not vector between
               two chunks: CONTINUE when the next chunk follows in time, CUT otherwise)

Positions: sinusoidal positions restart at 0 in every chunk and a learned chunk-index
vector is added to every input of chunk i; rotary embeddings (RoPE) in the attention
take each input's index in the whole sequence.

Precision: on CUDA the decoder runs the network under bfloat16 autocast with a float32
residual stream, as in training and evaluation.
"""

import json
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn

from muscriptor.chunk_model.vocab import VOCAB, token_of_class

SAMPLE_RATE = 16_000
HOP_LENGTH = 160  # 100 frames per second
# the key of the JSON settings (ModelConfig) in a weights file's safetensors metadata
METADATA_KEY = "muscriptor"


@dataclass
class ModelConfig:
    """Network sizes and the decoding rules the weights were trained with (stored in the
    weights file, see scripts/convert_chunk_checkpoint.py)."""

    dim: int = 1024
    num_heads: int = 16
    num_layers: int = 24
    n_fft: int = 2048
    n_mels: int = 512
    max_chunks: int = 9
    # program tokens whose numbered players play one note at a time
    one_note_programs: list[int] = field(default_factory=list)
    # program tokens whose blocks always carry a player number
    numbered_programs: list[int] = field(default_factory=list)
    # {program token: the most notes one player of it plays at once}
    player_caps: dict[int, int] = field(default_factory=dict)
    # velocity models: dB width of a loudness class (None: no velocity classes)
    velocity_step_db: float | None = None

    @property
    def velocity(self) -> bool:
        return self.velocity_step_db is not None

    @classmethod
    def from_json(cls, text: str) -> "ModelConfig":
        cfg = cls(**json.loads(text))
        cfg.player_caps = {int(k): int(v) for k, v in cfg.player_caps.items()}
        return cfg

    def to_json(self) -> str:
        return json.dumps(self.__dict__, sort_keys=True)


def sin_embedding(
    positions: torch.Tensor, dim: int, max_period: float = 10_000
) -> torch.Tensor:
    half = dim // 2
    adim = torch.arange(half, device=positions.device, dtype=torch.float32)
    phase = positions.float()[..., None] / max_period ** (adim / (half - 1))
    return torch.cat([torch.cos(phase), torch.sin(phase)], dim=-1)


def rope_tables(pos: torch.Tensor, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """cos / sin [B, 1, T, head_dim / 2] of the row positions pos [B, T]."""
    inv = 10_000.0 ** (
        -torch.arange(0, head_dim, 2, device=pos.device, dtype=torch.float32) / head_dim
    )
    ang = pos.float()[..., None] * inv
    return torch.cos(ang)[:, None], torch.sin(ang)[:, None]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [B, H, T, head_dim] rotated on the pairs (2i, 2i + 1), in float32."""
    a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    out = torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1)
    return out.flatten(-2).to(x.dtype)


class MelSpectrogram(nn.Module):
    """Magnitude mel spectrogram (torchaudio's MelSpectrogram with power 1, htk mel scale,
    no normalisation); the window and the filterbank are buffers of the weights."""

    def __init__(self, n_fft: int, n_mels: int):
        super().__init__()
        self.n_fft = n_fft
        self.register_buffer("window", torch.zeros(n_fft))
        self.register_buffer("filterbank", torch.zeros(n_fft // 2 + 1, n_mels))

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """[B, N] -> [B, frames, n_mels]"""
        spec = torch.stft(
            wav,
            self.n_fft,
            hop_length=HOP_LENGTH,
            window=self.window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        return torch.matmul(spec.abs().transpose(-1, -2), self.filterbank)


class KVCache:
    """Keys and values of every layer for `length` positions, filled left to right."""

    def __init__(self, num_layers: int, length: int, key_valid: torch.Tensor):
        self.length = length
        self.k: list[torch.Tensor | None] = [None] * num_layers
        self.v: list[torch.Tensor | None] = [None] * num_layers
        self.offset = 0
        self.key_valid = key_valid  # [B, length] False on the left padding of a row

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        if self.k[layer] is None:
            B, H, _, D = k.shape
            self.k[layer] = k.new_empty(B, H, self.length, D)
            self.v[layer] = v.new_empty(B, H, self.length, D)
        end = self.offset + k.shape[2]
        self.k[layer][:, :, self.offset : end] = k
        self.v[layer][:, :, self.offset : end] = v
        return self.k[layer][:, :, :end], self.v[layer][:, :, :end]


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.in_proj_weight = nn.Parameter(torch.empty(3 * dim, dim))
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x, cache: KVCache, layer: int, rope, attn_mask=None):
        B, T, D = x.shape
        q, k, v = (
            F.linear(x, self.in_proj_weight)
            .view(B, T, 3, self.num_heads, -1)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = apply_rope(q, *rope), apply_rope(k, *rope), v.contiguous()
        k, v = cache.update(layer, k, v)
        if attn_mask is None:  # one new position: every valid key
            attn_mask = cache.key_valid[:, None, None, : k.shape[2]]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.out_proj(out.transpose(1, 2).reshape(B, T, D))


class TransformerLayer(nn.Module):
    """Pre-norm block, no biases, GELU feed-forward."""

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.self_attn = Attention(dim, num_heads)
        self.norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.norm2 = nn.LayerNorm(dim, eps=1e-5)
        self.linear1 = nn.Linear(dim, 4 * dim, bias=False)
        self.linear2 = nn.Linear(4 * dim, dim, bias=False)

    def forward(self, x, cache: KVCache, layer: int, rope, attn_mask=None):
        x = x + self.self_attn(self.norm1(x), cache, layer, rope, attn_mask)
        return x + self.linear2(F.gelu(self.linear1(self.norm2(x))))


class TranscriptionNetwork(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.mel = MelSpectrogram(cfg.n_fft, cfg.n_mels)
        self.audio_proj = nn.Linear(cfg.n_mels, cfg.dim)
        tokens = torch.tensor(token_of_class(cfg.velocity))
        self.card = len(tokens)
        class_of_token = torch.full((len(VOCAB),), -1)
        class_of_token[tokens] = torch.arange(self.card)
        self.register_buffer("token_of_class", tokens, persistent=False)
        self.register_buffer("class_of_token", class_of_token, persistent=False)
        self.start = nn.Parameter(torch.zeros(2, cfg.dim))
        self.emb = nn.Embedding(self.card + 1, cfg.dim)  # the last row is BOS
        self.chunk_sep = nn.Parameter(torch.zeros(2, cfg.dim))  # CUT, CONTINUE
        self.chunk_index = nn.Parameter(torch.zeros(cfg.max_chunks, cfg.dim))
        if cfg.velocity:  # added to every BOS when notes are written with velocities
            self.velocity_cond = nn.Parameter(torch.zeros(cfg.dim))
        self.layers = nn.ModuleList(
            TransformerLayer(cfg.dim, cfg.num_heads) for _ in range(cfg.num_layers)
        )
        self.out_norm = nn.LayerNorm(cfg.dim, eps=1e-5)
        self.linear = nn.Linear(cfg.dim, self.card, bias=False)

    @property
    def bos(self) -> int:
        return self.card

    @classmethod
    def load(cls, path, device: torch.device) -> "TranscriptionNetwork":
        with safe_open(str(path), "pt") as f:
            meta = f.metadata() or {}
        if METADATA_KEY not in meta:
            raise ValueError(
                f"{path} holds no model settings: convert the training weights with "
                "scripts/convert_chunk_checkpoint.py"
            )
        net = cls(ModelConfig.from_json(meta[METADATA_KEY]))
        net.load_state_dict(load_file(str(path), device=str(device)))
        return net.to(device).eval()

    def audio_frames(self, wav: torch.Tensor, valid: int) -> torch.Tensor:
        """[frames, dim] float32: the projected log-mel of a whole song wav [N]; frames
        from the `valid`-th sample on (the zero padding past the song) are zeros."""
        with torch.autocast(wav.device.type, enabled=False):
            mel = torch.log(self.mel(wav[None].float()) + 1e-6)
        x = self.audio_proj(mel)
        frames = torch.arange(x.shape[1], device=x.device)
        keep = (
            frames[None] < torch.tensor([valid], device=x.device)[:, None] / HOP_LENGTH
        )
        return (x * keep[..., None].to(x.dtype))[0].float()

    def embed(self, classes: torch.Tensor) -> torch.Tensor:
        return self.emb(classes).float()

    def forward(
        self, x, cache: KVCache, pos: torch.Tensor, rope_pos: torch.Tensor, mask=None
    ):
        """Hidden states of the last position of every row. x [B, T, dim]: the whole
        left-padded prefix (with its attention `mask`) or one new input per row; pos /
        rope_pos [B, cache length]: the absolute / row position of every index."""
        T, at = x.shape[1], cache.offset
        rope = rope_tables(rope_pos[:, at : at + T], self.cfg.dim // self.cfg.num_heads)
        x = x + sin_embedding(pos[:, at : at + T], x.shape[-1]).to(x.dtype)
        for i, layer in enumerate(self.layers):
            x = layer(x, cache, i, rope, mask)
        cache.offset += T
        return x[:, -1]

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return self.linear(self.out_norm(h)).float()


def prefix_mask(starts: torch.Tensor, length: int, dtype: torch.dtype) -> torch.Tensor:
    """Additive attention mask [B, 1, L, L] of left-padded rows: causal, and no row attends
    to its padding (a padding position attends to itself only)."""
    idx = torch.arange(length, device=starts.device)
    q, k = idx[None, :, None], idx[None, None, :]
    allowed = ((k <= q) & ((k >= starts[:, None, None]) | (k == q)))[:, None]
    mask = torch.zeros(allowed.shape, dtype=dtype, device=starts.device)
    return mask.masked_fill_(~allowed, float("-inf"))


def row_positions(starts: torch.Tensor, length: int) -> torch.Tensor:
    """[B, length] index of every position from its row's first real position (0 on padding)."""
    return (torch.arange(length, device=starts.device)[None] - starts[:, None]).clamp(
        min=0
    )


def bf16_autocast(device: torch.device):
    return torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    )
