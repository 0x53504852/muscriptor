"""Whole songs decoded chunk by chunk.

A song is cut into 2 s chunks; chunk n is decoded with up to 8 earlier chunks as its
context, in a sequence (muscriptor.chunk_model.model):

    start + context chunks (their audio and the tokens decoded for them) + chunk n

- Context: chunk n - 1 always, then a small cover of the song's players (the earlier
  chunks where the most players sound, so that the model sees every player it has
  written so far; kept from one chunk to the next while it still covers them all), then
  the most recent chunks, within 8 chunks and 4096 positions minus a reserve for the
  decoded chunk.
- Players are numbered per song; inside a sequence they are renumbered 1, 2, ... per
  instrument in order of first appearance in the context, and the decoded chunk's numbers
  are mapped back to the song's (a number the context does not hold is a new player).
- Chunk n continues chunk n - 1, so its prelude is forced: the notes chunk n - 1 leaves
  sounding. The first chunk decodes its prelude freely.
- Guidance: every row has an unconditional twin (the same sequence with the audio set to
  zero) and the logits are uncond + cfg_coef * (cond - uncond).
- A chunk that fills 768 tokens, or in which a player writes more than 100 notes (a
  decoding loop), is decoded again without context; that decode replaces it when it ends
  normally, otherwise the shorter of the two is kept, cut after its last complete note and
  with every block cut after 100 notes.

Several songs can be decoded together (chunk n of every song in one batch), as an
evaluation does; a song's notes then depend slightly on its batch (bfloat16 rounding).
"""

from collections.abc import Iterator
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from muscriptor.chunk_model import grammar as G
from muscriptor.chunk_model.masks import ChunkMasks
from muscriptor.chunk_model.model import (
    HOP_LENGTH,
    KVCache,
    TranscriptionNetwork,
    bf16_autocast,
    prefix_mask,
    row_positions,
)
from muscriptor.chunk_model.vocab import (
    DRUM_PROGRAM,
    EOS,
    MAX_PLAYERS,
    VELOCITY_CLASSES,
)

MAX_CONTEXT = 8  # earlier chunks in a sequence
MAX_LEN = 4096  # positions of a sequence
RESERVE = 400  # positions kept free for the decoded chunk
MAX_CHUNK_TOKENS = 768
RUNAWAY_NOTES = 100
START_LEN = 2  # the two start vectors of a sequence


@dataclass
class DecodeOptions:
    cfg_coef: float = 1.25
    temperature: float = 0.0  # 0: greedy
    velocity: bool = False  # write a loudness class per onset (velocity models only)


@dataclass
class Note:
    """A transcribed note. Times in seconds; program = the instrument's program token
    (128 for drums); player = its player number among the song's players of that
    instrument (0: drums, or an instrument written without numbers); velocity = MIDI
    velocity (velocity models with velocity on; None otherwise)."""

    is_drum: bool
    program: int
    onset: float
    offset: float
    pitch: int
    player: int = 0
    velocity: int | None = None


def velocity_of_class(c: int, step_db: float) -> int:
    """MIDI velocity of a loudness class (1..32, uniform in dB, the top one ending at the
    level of velocity 127): the centre of its bin, with amplitude ~ velocity^2."""
    db = (c - VELOCITY_CLASSES - 0.5) * step_db
    return int(min(127, max(1, round(127 * 10 ** (db / 40)))))


@dataclass
class _Song:
    """Decoding state of one song. Per decoded chunk: its tokens (players numbered as in
    its sequence), the map {(program, number in the sequence): song number} and the notes
    each song player has there."""

    wav: torch.Tensor
    n: int  # chunks
    mel: torch.Tensor | None = None
    decoded: list[list[int]] = field(default_factory=list)
    maps: list[dict] = field(default_factory=list)
    shown: list[dict] = field(default_factory=list)
    next_num: dict = field(default_factory=dict)  # program -> largest song number used
    kept: list[int] = field(default_factory=list)  # the cover (chunk n - 1 aside)
    cover_players: frozenset = frozenset()  # the players the cover was chosen for

    def song_player(self, c: int, p: int, k: int) -> tuple[int, int]:
        return (p, self.maps[c].get((p, k), k)) if k else (p, 0)


def num_chunks(samples: int) -> int:
    return max(1, -(-samples // (G.CHUNK_TICKS * HOP_LENGTH)))


def _greedy_cover(shown: dict, players: set) -> list[int]:
    """Chunks covering `players`: each time the chunk showing the most uncovered players;
    ties: the largest smallest note count among them, then the most of them with >= 2
    notes, then the most recent."""
    remaining = set(players)
    chosen: list[int] = []
    while remaining:
        best = None
        for c, sh in shown.items():
            if c in chosen:
                continue
            new = remaining & set(sh)
            if not new:
                continue
            key = (len(new), min(sh[q] for q in new), sum(sh[q] >= 2 for q in new), c)
            if best is None or key > best[0]:
                best = (key, c, new)
        if best is None:
            break
        chosen.append(best[1])
        remaining -= best[2]
    return chosen


def _select_context(st: _Song, n: int) -> list[int]:
    if n == 0:
        return []
    budget = MAX_LEN - RESERVE

    def cost(c):
        return G.CHUNK_FRAMES + 2 + len(st.decoded[c])

    shown = {c: st.shown[c] for c in range(n)}
    players = frozenset().union(*(set(sh) for sh in shown.values()))
    prev = n - 1
    kept = [c for c in st.kept if c != prev]
    covered = set(shown[prev]).union(*(set(shown[c]) for c in kept))
    fits = (
        len(kept) + 1 <= MAX_CONTEXT
        and START_LEN + sum(map(cost, [prev] + kept)) <= budget
    )
    if players != st.cover_players or not players <= covered or not fits:
        # (the cover is taken among the chunks before n - 1, for every player, including
        # those n - 1 shows: the rule the model was evaluated with)
        others = {c: sh for c, sh in shown.items() if c != prev}
        kept, st.cover_players = _greedy_cover(others, set(players)), players
    # chunk n - 1, then the cover (its chunks showing the fewest players dropped first)
    chosen, pos = [prev], START_LEN + cost(prev)
    for c in sorted(kept, key=lambda c: (-len(shown[c]), -c)):
        if len(chosen) < MAX_CONTEXT and pos + cost(c) <= budget:
            chosen.append(c)
            pos += cost(c)
    st.kept = [c for c in kept if c in chosen]
    for c in range(n - 2, -1, -1):  # recent chunks in the room left
        if c in chosen:
            continue
        if len(chosen) >= MAX_CONTEXT or pos + cost(c) > budget:
            break
        chosen.append(c)
        pos += cost(c)
    return sorted(chosen)


def _context_numbers(st: _Song, chosen: list[int]) -> dict:
    """{song player: number in the sequence}: 1, 2, ... per instrument in order of first
    appearance in the context's tokens (chunks in time order)."""
    out: dict = {}
    count: dict = {}
    for c in chosen:
        keys = [st.song_player(c, p, k) for p, k in G.chunk_players(st.decoded[c]) if k]
        for p, s in dict.fromkeys(x for x in keys if x not in out):
            if count.get(p, 0) < MAX_PLAYERS:
                count[p] = count.get(p, 0) + 1
                out[(p, s)] = count[p]
    return out


def _in_sequence(st: _Song, c: int, nums: dict) -> list[int]:
    """Context chunk c numbered as the sequence numbers its players."""
    return G.renumber(st.decoded[c], lambda p, k: nums.get(st.song_player(c, p, k)))[0]


def _map_back(st: _Song, tokens: list[int], nums: dict) -> dict:
    """{(program, number in the sequence): song number} of a decoded chunk; a number the
    context does not hold is a new player of the song."""
    out = {(p, k): s for (p, s), k in nums.items()}
    for p, k in sorted(G.chunk_players(tokens)):
        if k and (p, k) not in out:
            st.next_num[p] = st.next_num.get(p, 0) + 1
            out[(p, k)] = st.next_num[p]
    return out


def _numbered_like_context(tokens: list[int], context_players: set) -> list[int]:
    """A chunk decoded without context, numbered as a context: per instrument, its players
    in number order take the context's numbers in order, the others the next free ones."""
    ctx: dict = {}
    for q, k in context_players:
        if k:
            ctx.setdefault(q, set()).add(k)
    mine: dict = {}
    for q, k in G.chunk_players(tokens):
        if k:
            mine.setdefault(q, set()).add(k)
    m = {}
    for q, ks in mine.items():
        avail = sorted(ctx.get(q, set()))
        used = set(avail)
        for j, k in enumerate(sorted(ks)):
            if j < len(avail):
                m[(q, k)] = avail[j]
            elif max(used | {0}) + 1 <= MAX_PLAYERS:
                m[(q, k)] = max(used | {0}) + 1
                used.add(m[(q, k)])
    return G.renumber(tokens, lambda p, k: m.get((p, k)))[0]


class ChunkDecoder:
    def __init__(self, net: TranscriptionNetwork, options: DecodeOptions):
        if options.velocity and not net.cfg.velocity:
            raise ValueError("these weights have no velocity classes")
        self.net, self.opt, self.cfg = net, options, net.cfg
        self.device = next(net.parameters()).device
        self.one_note = frozenset(net.cfg.one_note_programs)

    def _row(
        self,
        st: _Song,
        n: int,
        chosen: list[int],
        nums: dict,
        forced: list[int],
        uncond: bool,
    ):
        """Inputs [L, dim], positions [L] and the chunk-index vector of the decoded chunk."""
        net = self.net
        bos = net.embed(torch.tensor([net.bos], device=self.device))
        if self.opt.velocity:
            bos = bos + net.velocity_cond.float()[None]
        parts, pos = [net.start.float()], [torch.arange(START_LEN, device=self.device)]
        seq = chosen + [n]
        for i, c in enumerate(seq):
            a = st.mel[c * G.CHUNK_TICKS : c * G.CHUNK_TICKS + G.CHUNK_FRAMES]
            if a.shape[0] < G.CHUNK_FRAMES:
                a = F.pad(a, (0, 0, 0, G.CHUNK_FRAMES - a.shape[0]))
            if uncond:
                a = torch.zeros_like(a)
            toks = _in_sequence(st, c, nums) if i < len(chosen) else forced
            blk = [a, bos]
            if toks:
                cls = net.class_of_token[torch.tensor(toks, device=self.device)]
                blk.append(net.embed(cls))
            if i < len(chosen):  # CONTINUE when the next chunk follows this one
                blk.append(net.chunk_sep[int(seq[i + 1] == c + 1)][None].float())
            blk = torch.cat(blk) + net.chunk_index[i].float()
            pos.append(torch.arange(blk.shape[0], device=self.device))
            parts.append(blk)
        return torch.cat(parts), torch.cat(pos), net.chunk_index[len(chosen)].float()

    def _rows(self, st, n, chosen, nums, forced):
        rows = [self._row(st, n, chosen, nums, forced, False)]
        if self.opt.cfg_coef != 1.0:
            rows.append(self._row(st, n, chosen, nums, forced, True))
        return rows

    @torch.no_grad()
    def _generate(self, rows: list, forced: list[list[int]]) -> tuple[list, list]:
        """Decodes one chunk per output row (rows: their inputs, each followed by its
        unconditional twin with guidance). Returns (tokens per row, starting with its
        forced prelude and ending with EOS; whether the row hit MAX_CHUNK_TOKENS)."""
        net, dev, cfg = self.net, self.device, self.opt.cfg_coef != 1.0
        B, R = len(forced), len(rows)
        L = max(r[0].shape[0] for r in rows)
        x = rows[0][0].new_zeros(R, L, rows[0][0].shape[1])
        pos = torch.zeros(R, L + MAX_CHUNK_TOKENS, dtype=torch.long, device=dev)
        starts = torch.zeros(R, dtype=torch.long, device=dev)
        adds = torch.zeros(R, x.shape[2], device=dev)
        for i, (xi, pi, add) in enumerate(rows):  # rows left-padded to the longest
            m = xi.shape[0]
            x[i, L - m :] = xi
            pos[i, L - m : L] = pi
            pos[i, L:] = pi[-1] + 1 + torch.arange(MAX_CHUNK_TOKENS, device=dev)
            starts[i] = L - m
            adds[i] = add
        length = L + MAX_CHUNK_TOKENS
        cache = KVCache(
            len(net.layers),
            length,
            torch.arange(length, device=dev)[None] >= starts[:, None],
        )
        rope_pos = row_positions(starts, length)
        # the attention mask in the dtype of the attention (bf16_autocast on CUDA)
        dtype = torch.bfloat16 if dev.type == "cuda" else x.dtype
        h = net(x, cache, pos, rope_pos, prefix_mask(starts, L, dtype))
        masks = ChunkMasks(net, forced, dev, self.cfg, self.opt.velocity)
        out = [list(f) for f in forced]
        for _ in range(MAX_CHUNK_TOKENS):
            logits = net.logits(h)
            if cfg:
                logits = logits[1::2] + self.opt.cfg_coef * (
                    logits[0::2] - logits[1::2]
                )
            masked = masks.mask(logits)
            if self.opt.temperature > 0:
                probs = torch.softmax(masked / self.opt.temperature, dim=-1)
                cls = torch.multinomial(probs, 1)[:, 0]
            else:
                cls = masked.argmax(dim=-1)
            toks = masks.tok_of_cls[cls].tolist()
            for b in range(B):
                if masks.phase[b] != "done":
                    out[b].append(toks[b])
            masks.push(toks)
            if masks.all_done:
                break
            emb = net.embed(cls)
            if cfg:
                emb = emb.repeat_interleave(2, 0)
            h = net((emb + adds)[:, None], cache, pos, rope_pos)
        truncated = [False] * B
        for b in range(B):
            if masks.phase[b] == "prelude":
                out[b].append(G.PRELUDE_END)
            if out[b][-1:] != [EOS]:
                out[b].append(EOS)
                truncated[b] = True
        return out, truncated

    def _runaway(self, tokens: list[int]) -> bool:
        return any(
            v > RUNAWAY_NOTES for v in G.note_counts(tokens, self.one_note).values()
        )

    def _clean(self, tokens: list[int], truncated: bool) -> list[int]:
        if truncated:
            tokens = G.cut_last_note(tokens)
        return G.cap_notes(tokens, RUNAWAY_NOTES, self.one_note)

    def _fallback(self, sts, n, toks, truncated, redo, contexts) -> list:
        """Chunks flagged in `redo` decoded again without context (module docstring);
        contexts: per song, its context chunks and their numbering in the sequence."""
        if n == 0:  # no context: the chunk was already decoded alone
            return [
                self._clean(t, tr) if r else t
                for t, tr, r in zip(toks, truncated, redo)
            ]
        need = [i for i, r in enumerate(redo) if r]
        rows = [r for i in need for r in self._rows(sts[i], n, [], {}, [])]
        alone, alone_trunc = self._generate(rows, [[] for _ in need])
        toks = list(toks)
        for i, ta, tra in zip(need, alone, alone_trunc):
            chosen, nums = contexts[i]
            players = {
                key
                for c in chosen
                for key in G.chunk_players(_in_sequence(sts[i], c, nums))
            }
            if not tra and not self._runaway(ta):
                toks[i] = _numbered_like_context(ta, players)
                continue
            a = self._clean(toks[i], truncated[i])
            b = _numbered_like_context(self._clean(ta, tra), players)
            toks[i] = b if len(b) < len(a) else a
        return toks

    @torch.no_grad()
    def decode(
        self, wavs: list[torch.Tensor]
    ) -> Iterator[list[tuple[int, list[int], dict]]]:
        """Songs (mono 16 kHz audio [N]) -> after each chunk index n, [(song index, the
        chunk's tokens, {(program, own number): song number})] of the songs still running."""
        sts = []
        for wav in wavs:
            st = _Song(wav, num_chunks(wav.shape[-1]))
            need = (G.CHUNK_TICKS * st.n + G.LOOKAHEAD_FRAMES) * HOP_LENGTH
            valid = min(need, wav.shape[-1])
            with bf16_autocast(self.device):
                padded = F.pad(wav[:need], (0, need - valid)).to(self.device)
                st.mel = self.net.audio_frames(padded, valid)
            sts.append(st)
        for n in range(max(st.n for st in sts)):
            with bf16_autocast(self.device):
                done = self._decode_chunk(
                    [(i, st) for i, st in enumerate(sts) if n < st.n], n
                )
            yield done

    def _decode_chunk(self, active: list[tuple[int, _Song]], n: int) -> list:
        rows, forced, contexts = [], [], []
        for _, st in active:
            chosen = _select_context(st, n)
            nums = _context_numbers(st, chosen)
            f = []
            if chosen:  # chunk n continues chunk n - 1: what n - 1 leaves sounding
                prev = _in_sequence(st, n - 1, nums)
                f = G.prelude_tokens(G.sounding_end(prev, self.one_note))
            rows += self._rows(st, n, chosen, nums, f)
            forced.append(f)
            contexts.append((chosen, nums))
        toks, trunc = self._generate(rows, forced)
        redo = [tr or self._runaway(t) for t, tr in zip(toks, trunc)]
        if any(redo):
            toks = self._fallback(
                [st for _, st in active], n, toks, trunc, redo, contexts
            )
        done = []
        for (i, st), tk, (_, nums) in zip(active, toks, contexts):
            st.maps.append(_map_back(st, tk, nums))
            st.decoded.append(tk)
            counts = G.note_counts(tk, self.one_note)
            st.shown.append(
                {st.song_player(n, p, k): v for (p, k), v in counts.items()}
            )
            done.append((i, tk, st.maps[-1]))
        return done


class Stitcher:
    """Reads a song's decoded chunks back into notes, chunk after chunk: a note sounding at
    the end of a chunk continues when the next prelude holds it and ends at the border
    otherwise; a prelude note not sounding before starts at the chunk start."""

    def __init__(self, one_note: frozenset, velocity_step_db: float | None = None):
        self.one_note, self.step_db = one_note, velocity_step_db
        # sounding notes: (program, song player, pitch) -> (onset, velocity class)
        self.active: dict[tuple, tuple[float, int | None]] = {}
        self.c = 0  # chunks read

    def _velocity(self, vel_class: int | None) -> int | None:
        if vel_class is None or self.step_db is None:
            return None
        return velocity_of_class(vel_class, self.step_db)

    def _close(self, key, t: float) -> Note | None:
        """The note of `key` ended at t (None when it would have no length)."""
        on, vc = self.active.pop(key)
        if t <= on:
            return None
        return Note(False, key[0], on, t, key[2], key[1], self._velocity(vc))

    def chunk(self, tokens: list[int], mp: dict) -> tuple[list[Note], list[Note]]:
        """(the notes that ended in this chunk and its drum hits, the notes that started in
        it and still sound at its end, their offset provisionally the chunk end)."""
        s, end = self.c * G.CHUNK_TICKS / 100, (self.c + 1) * G.CHUNK_TICKS / 100

        def key_of(p, k, pitch):
            return (p, mp.get((p, k), k) if k else 0, pitch)

        events, held, _ = G.read_chunk(tokens, s, self.one_note)
        done: list[Note | None] = []
        tied = {key_of(p, k, pitch) for (p, k), pitch in held}
        for key in [k for k in self.active if k not in tied]:
            done.append(self._close(key, s))
        opened = []
        for key in tied:
            if key not in self.active:
                self.active[key] = (s, None)
                opened.append(key)
        for e in events:
            if e.is_drum:
                vel = self._velocity(e.vel_class)
                done.append(
                    Note(True, DRUM_PROGRAM, e.time, e.time + 0.01, e.pitch, 0, vel)
                )
                continue
            key = key_of(e.program, e.player, e.pitch)
            if key in self.active:
                done.append(self._close(key, e.time))
            if e.velocity:
                self.active[key] = (e.time, e.vel_class)
                opened.append(key)
        self.c += 1
        sounding = []
        for key in dict.fromkeys(opened):
            if key in self.active:
                on, vc = self.active[key]
                sounding.append(
                    Note(False, key[0], on, end, key[2], key[1], self._velocity(vc))
                )
        return [x for x in done if x is not None], sounding

    def finish(self) -> list[Note]:
        """The notes still sounding after the last chunk, ended there."""
        end = self.c * G.CHUNK_TICKS / 100
        return [
            x for x in (self._close(k, end) for k in list(self.active)) if x is not None
        ]


def sort_notes(notes: list[Note]) -> list[Note]:
    return sorted(notes, key=lambda m: (m.onset, m.is_drum, m.program, m.pitch))
