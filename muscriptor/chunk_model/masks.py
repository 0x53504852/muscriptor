"""Decoding masks: the tokens a chunk may write next, given what it has written.

Every decoding step masks (sets to -inf) the logits of the tokens the chunk format
(muscriptor.chunk_model.grammar) does not allow, so that greedy decoding always writes a readable
chunk:

- a FREE prelude (song start, or a chunk decoded without context) follows
  `PreludeGrammar`; a prelude that continues the previous chunk is forced, not decoded;
- the notes section follows `NotesMask`: one block per player and never twice, a header
  then content, times increasing, the polyphonic / one-note / drum event rules, the
  instruments that always carry a player number, the per-player polyphony caps (e.g. six
  notes for a guitar player) and, for velocity models with velocity on, a loudness
  class at every onset tick. EOS is only allowed where it is more likely than opening any
  other block (the total probability of the headers still allowed);
- two chunk rules: a pitched block starts with a shift (its held notes come from the
  prelude), and times stay inside the chunk.

`ChunkMasks` holds the state of a batch of rows and applies all of it. A row the masks
would leave with no allowed token keeps its unmasked logits.
"""

import torch

from muscriptor.chunk_model.grammar import CHUNK_TICKS, split_chunk
from muscriptor.chunk_model.vocab import (
    DRUM0,
    DRUM_PROGRAM,
    EOS,
    MAX_PLAYERS,
    MAX_SHIFT_STEPS,
    NUM_PROGRAM_TOKENS,
    PAD,
    PITCH0,
    PLAYER0,
    PLAYER_IDS,
    PRELUDE_END,
    PROGRAM0,
    SHIFT0,
    UNK,
    VEL0,
    VEL1,
    VELCLASS0,
    VELOCITY_CLASSES,
    VELOCITY_IDS,
    kind,
    value,
)

NONE = NUM_PROGRAM_TOKENS  # program state before the first header
_INF = 1 << 20  # "no cap"


class PreludeGrammar:
    """A free prelude: [header pitch+]* PRELUDE_END, players strictly sorted by (program,
    number), pitches strictly increasing, at most a player's cap (one for a one-note
    player), numbered programs always numbered, numbers 1..8, no drums."""

    def __init__(self, numbered: frozenset, one_note: frozenset, caps: dict[int, int]):
        self.numbered, self.one_note, self.caps = numbered, one_note, caps
        self.last = (-1, 0)  # the last complete header
        self.p, self.k, self.pitches = None, 0, []
        self.phase = "head"  # head | after_program | after_player | after_pitch | done
        self.entries: dict = {}

    def _close(self):
        if self.p is not None:
            self.entries[(self.p, self.k)] = list(self.pitches)
            self.last = (self.p, self.k)
        self.p, self.k, self.pitches = None, 0, []

    def _heads(self, last) -> list[int]:
        lp, lk = last
        return [
            PROGRAM0 + p
            for p in range(NUM_PROGRAM_TOKENS)
            if p != DRUM_PROGRAM and p >= lp and (p != lp or (lk and lk < MAX_PLAYERS))
        ]

    def _cap(self) -> int:
        if self.k and self.p in self.one_note:
            return 1
        return self.caps.get(self.p, 128) if self.k else 128

    def allowed(self) -> list[int]:
        if self.phase == "head":
            return self._heads(self.last) + [PRELUDE_END]
        if self.phase == "after_program":
            lo = self.last[1] if self.p == self.last[0] else 0
            players = [PLAYER0 + k - 1 for k in range(lo + 1, MAX_PLAYERS + 1)]
            if self.p in self.numbered or self.p == self.last[0]:
                return players
            return players + [PITCH0 + q for q in range(128)]
        if self.phase == "after_player":
            return [PITCH0 + q for q in range(128)]
        out = []
        if len(self.pitches) < self._cap():
            out += [PITCH0 + q for q in range(self.pitches[-1] + 1, 128)]
        return out + self._heads((self.p, self.k)) + [PRELUDE_END]

    def push(self, t: int):
        k = kind(t)
        if t == PRELUDE_END:
            self._close()
            self.phase = "done"
        elif k == "program":
            self._close()
            self.p, self.k, self.pitches = value(t), 0, []
            self.phase = "after_program"
        elif k == "player":
            self.k = value(t)
            self.phase = "after_player"
        elif k == "pitch":
            self.pitches.append(value(t))
            self.phase = "after_pitch"


class NotesMask:
    """The notes-section grammar and caps of R rows (state on the device)."""

    def __init__(
        self, net, rows: int, device, numbered, one_note, caps, velocity: bool
    ):
        cot = net.class_of_token.to(device)
        tok = net.token_of_class.to(device)
        self.card = card = net.card
        self.velocity = velocity

        def cls_mask(ids):
            m = torch.zeros(card, dtype=torch.bool, device=device)
            c = cot[torch.tensor(ids, device=device)]
            m[c[c >= 0]] = True
            return m

        prog_ids = list(range(PROGRAM0, PROGRAM0 + NUM_PROGRAM_TOKENS))
        self.is_prog = cls_mask(prog_ids)
        self.is_player = cls_mask(PLAYER_IDS)
        self.is_pitch = cls_mask(list(range(PITCH0, PITCH0 + 128)))
        self.is_drum = cls_mask(list(range(DRUM0, DRUM0 + 128)))
        self.is_vel = cls_mask([VEL0, VEL1])
        self.is_velc = cls_mask(VELOCITY_IDS)
        self.is_eos = cls_mask([EOS])
        self.never = cls_mask([PAD, UNK, PRELUDE_END])
        self.eos_cls = int(cot[EOS])
        self.vel0_cls, self.vel1_cls = int(cot[VEL0]), int(cot[VEL1])
        self.player_cls = cot[torch.tensor(PLAYER_IDS, device=device)]
        pc = cot[torch.tensor(prog_ids, device=device)]
        self.prog_tok = torch.nonzero(pc >= 0)[:, 0]
        self.prog_cls = pc[self.prog_tok]
        self.is_shift = (tok >= SHIFT0) & (tok < SHIFT0 + MAX_SHIFT_STEPS)
        self.shift_val = torch.where(self.is_shift, tok - SHIFT0, -1)
        is_pitch_tok = (tok >= PITCH0) & (tok < PITCH0 + 128)
        self.pitch_val = torch.where(is_pitch_tok, tok - PITCH0, 1 << 20)
        self.pitch_cls = cot[torch.arange(PITCH0, PITCH0 + 128, device=device)]
        self.pitch_ar = torch.arange(128, device=device)
        z = dict(device=device)
        self.need_player = torch.zeros(NUM_PROGRAM_TOKENS, dtype=torch.bool, **z)
        self.need_player[sorted(numbered)] = True
        self.one_note = torch.zeros(NUM_PROGRAM_TOKENS + 1, dtype=torch.bool, **z)
        self.one_note[sorted(one_note)] = True
        self.cap = torch.full((NUM_PROGRAM_TOKENS,), _INF, dtype=torch.long, **z)
        for p, c in caps.items():
            self.cap[p] = c
        self.ar = torch.arange(rows, **z)

        def flags():
            return torch.zeros(rows, dtype=torch.bool, **z)

        # per row: the current block (program, player number) and the headers used
        self.prog = torch.full((rows,), NONE, dtype=torch.long, **z)
        self.player = torch.zeros(rows, dtype=torch.long, **z)
        self.expect_player = flags()  # a program token was just written
        self.empty = flags()  # a header without content yet
        self.used = torch.zeros(
            rows, NUM_PROGRAM_TOKENS + 1, MAX_PLAYERS + 1, dtype=torch.bool, **z
        )
        # the block's last time, its held pitches (from the prelude) and last token kind
        self.tick = torch.zeros(rows, dtype=torch.long, **z)
        self.in_ties = flags()
        self.tie_last = torch.full((rows,), -1, dtype=torch.long, **z)
        self.after_shift, self.after_vel, self.after_velc = flags(), flags(), flags()
        self.drum_velc = flags()  # the drum tick has its velocity class
        # pitched blocks: a one-note player?, its sounding pitches, the pitches ended at
        # this tick, velocity 1 written at this tick, the last pitch of this tick
        self.mono = flags()
        self.snd = torch.zeros(rows, 128, dtype=torch.bool, **z)
        self.ended = torch.zeros(rows, 128, dtype=torch.bool, **z)
        self.on = flags()
        self.last_p = torch.full((rows,), -1, dtype=torch.long, **z)

    def _grammar(self, logits: torch.Tensor) -> torch.Tensor:
        R = logits.shape[0]
        prog, expect, empty, used = self.prog, self.expect_player, self.empty, self.used
        none, drum_blk = prog == NONE, prog == DRUM_PROGRAM
        # a program is closed once its unnumbered block or all its numbers are used
        plain_used = used[:, :NUM_PROGRAM_TOKENS, 0]
        players_used = used[:, :NUM_PROGRAM_TOKENS, 1:]
        full = plain_used | (players_used.any(-1) & players_used.all(-1))
        bad = torch.zeros(R, self.card, dtype=torch.bool, device=logits.device)
        bad[:, self.prog_cls] = full.index_select(1, self.prog_tok)
        is_prog, is_player, is_pitch, is_drum, is_vel, is_eos = (
            m[None]
            for m in (
                self.is_prog,
                self.is_player,
                self.is_pitch,
                self.is_drum,
                self.is_vel,
                self.is_eos,
            )
        )
        is_shift, velc = self.is_shift[None], self.is_velc[None]
        bad = bad | self.never[None]
        if not self.velocity:
            bad = bad | velc
        bad = bad | (none[:, None] & ~(is_prog | is_eos))
        bad = bad | (empty[:, None] & (is_prog | is_eos))
        bad = bad | (~none & ~drum_blk)[:, None] & is_drum
        bad = bad | drum_blk[:, None] & (is_pitch | is_vel)
        tick, in_ties, tie_last = self.tick, self.in_ties, self.tie_last
        bad = bad | (~none)[:, None] & is_shift & (
            self.shift_val[None] <= tick[:, None]
        )
        bad = bad | (~none & ~drum_blk & in_ties)[:, None] & (
            self.pitch_val[None] <= tie_last[:, None]
        )
        # player numbers: right after a program token, an unused one, never for drums;
        # a program already numbered in this chunk, or one that is always numbered,
        # takes a number
        cur_used = used[self.ar[:R], prog.clamp(max=NUM_PROGRAM_TOKENS - 1)]
        ok = expect[:, None] & ~cur_used[:, 1:] & ~drum_blk[:, None]
        split = cur_used[:, 1:].any(-1) & expect & ~drum_blk
        bad = bad | split[:, None] & ~is_player
        bad[:, self.player_cls] |= ~ok
        need = expect & self.need_player[prog.clamp(max=NUM_PROGRAM_TOKENS - 1)]
        bad = bad | need[:, None] & ~is_player
        # pitched blocks
        pitched = ~none & ~drum_blk
        mono, on, last_p = self.mono, self.on, self.last_p
        snd, ended = self.snd, self.ended
        a_shift, a_vel, a_velc = self.after_shift, self.after_vel, self.after_velc
        poly = pitched & ~mono
        bad = bad | (pitched & in_ties)[:, None] & is_vel
        # an open tick (after a shift; after a polyphonic velocity 1) needs its event
        pending = pitched & (a_shift | (a_vel & on & ~mono))
        bad = bad | pending[:, None] & (is_shift | is_prog | is_eos)
        can_on = poly & ~in_ties & ~on & (~ended).any(-1)
        can_rest = mono & a_shift & snd.any(-1)
        bad[:, self.vel1_cls] |= pitched & ~can_on
        bad[:, self.vel0_cls] |= pitched & ~can_rest
        le_last = self.pitch_ar[None] <= last_p[:, None]
        start_ok = a_velc if self.velocity else a_shift  # a one-note start
        pbad = (mono & in_ties & (tie_last >= 0))[:, None] | (
            mono & ~in_ties & ~start_ok
        )[:, None]
        pbad = pbad | (poly & ~in_ties & ~on)[:, None] & (~snd | le_last)  # an end
        pbad = pbad | (poly & on)[:, None] & (ended | le_last)  # a start
        bad[:, self.pitch_cls] |= pbad
        if self.velocity:
            # a class where velocity 1 / a one-note start / a drum tick was
            drum_velc = self.drum_velc
            bad[:, self.vel1_cls] = True
            bad = bad | (pitched & in_ties)[:, None] & velc
            bad = bad | (poly & ~can_on)[:, None] & velc
            bad = bad | (mono & ~a_shift)[:, None] & velc
            bad = bad | (mono & a_velc)[:, None] & ~is_pitch
            bad = bad | (drum_blk & ~drum_velc)[:, None] & is_drum
            bad = bad | (drum_blk & drum_velc)[:, None] & velc
            bad = bad | (drum_blk & a_velc)[:, None] & ~is_drum
            bad = bad | (drum_blk & a_shift)[:, None] & ~velc
        out = logits.masked_fill(bad, -float("inf"))
        # EOS only where it beats the total probability of opening another block
        heads = out.masked_fill(~is_prog, -float("inf"))
        kill = (~expect & ~empty) & (
            torch.logsumexp(heads, dim=-1) > out[:, self.eos_cls]
        )
        return out.masked_fill(kill[:, None] & is_eos, -float("inf"))

    def _caps(self, logits: torch.Tensor) -> torch.Tensor:
        """A player at its cap starts no other pitch (re-attacks of a sounding pitch stay)."""
        pitched = (self.prog != NONE) & (self.prog != DRUM_PROGRAM)
        start_ok = self.after_velc if self.velocity else self.after_shift
        mono, snd = self.mono, self.snd
        start = pitched & (self.in_ties | (~mono & self.on) | (mono & start_ok))
        cap = torch.where(
            self.player > 0, self.cap[self.prog.clamp(max=NUM_PROGRAM_TOKENS - 1)], _INF
        )
        bad = (start & ~mono & (snd.sum(-1) >= cap))[:, None] & ~snd
        masked = logits.index_add(
            1, self.pitch_cls, torch.where(bad, -float("inf"), 0.0)
        )
        return _keep_some(masked, logits)

    def mask(self, logits: torch.Tensor) -> torch.Tensor:
        return self._caps(_keep_some(self._grammar(logits), logits))

    def update(self, token: torch.Tensor, live: torch.Tensor):
        """After a step: token [R] (token ids), live [R] (rows in their notes section)."""
        prog, expect, empty = self.prog, self.expect_player, self.empty
        in_ties, mono, on = self.in_ties, self.mono, self.on
        is_prog = live & (token >= PROGRAM0) & (token < PROGRAM0 + NUM_PROGRAM_TOKENS)
        is_player = live & (token >= PLAYER0) & (token < PLAYER0 + MAX_PLAYERS)
        is_shift = live & (token >= SHIFT0) & (token < SHIFT0 + MAX_SHIFT_STEPS)
        is_pitch = live & (token >= PITCH0) & (token < PITCH0 + 128)
        is_drum = live & (token >= DRUM0) & (token < DRUM0 + 128)
        velc_tok = (token >= VELCLASS0) & (token < VELCLASS0 + VELOCITY_CLASSES)
        is_velc = live & velc_tok
        is_vel = live & ((token == VEL0) | (token == VEL1))
        content = is_shift | is_pitch | is_drum | is_vel | is_velc
        # the header of the previous step is now complete: (P, k) or (P, unnumbered)
        k = torch.where(is_player, token - PLAYER0 + 1, 0)
        flat = self.used.view(-1)
        idx = (self.ar * (NUM_PROGRAM_TOKENS + 1) + prog) * (MAX_PLAYERS + 1) + k
        flat.index_copy_(0, idx, flat.index_select(0, idx) | (expect & live))
        drum_tok = token == PROGRAM0 + DRUM_PROGRAM
        self.prog = torch.where(is_prog, token - PROGRAM0, prog)
        self.player = torch.where(
            is_player, token - PLAYER0 + 1, torch.where(is_prog, 0, self.player)
        )
        self.expect_player = is_prog | (expect & ~live)
        self.empty = torch.where(is_prog, True, torch.where(content, False, empty))
        self.tie_last = torch.where(
            is_prog, -1, torch.where(is_pitch & in_ties, token - PITCH0, self.tie_last)
        )
        # a pitched block's ticks start at -1 (("shift", 0) is an event at the chunk start)
        self.tick = torch.where(
            is_prog,
            torch.where(drum_tok, 0, -1),
            torch.where(is_shift, token - SHIFT0, self.tick),
        )
        self.in_ties = torch.where(is_prog, ~drum_tok, in_ties & ~(is_shift | is_drum))
        self.after_shift = torch.where(live, is_shift, self.after_shift)
        self.after_vel = torch.where(live, is_vel | is_velc, self.after_vel)
        self.after_velc = torch.where(live, is_velc, self.after_velc)
        self.drum_velc = torch.where(
            is_prog | is_shift, False, self.drum_velc | is_velc
        )
        # the block's sounding pitches, read with the state before this token
        vel0 = live & (token == VEL0)
        vel1 = live & (token == VEL1) | (is_velc & ~mono & (prog != DRUM_PROGRAM))
        pitch = torch.where(is_pitch, token - PITCH0, -1)
        onehot = self.pitch_ar[None] == pitch[:, None]
        start = is_pitch & (in_ties | mono | on)
        end = is_pitch & ~in_ties & ~mono & ~on
        clear = is_prog | (vel0 & mono) | (is_pitch & mono & ~in_ties)
        self.snd = (self.snd & ~clear[:, None] & ~(onehot & end[:, None])) | (
            onehot & start[:, None]
        )
        self.ended = (self.ended & ~(is_shift | is_prog)[:, None]) | (
            onehot & end[:, None]
        )
        self.on = torch.where(is_prog | is_shift, False, on | vel1)
        self.last_p = torch.where(
            is_prog | is_shift | vel1,
            -1,
            torch.where(is_pitch & ~in_ties, pitch, self.last_p),
        )
        self.mono = torch.where(
            is_prog,
            False,
            torch.where(is_player & expect, self.one_note[prog.clamp(max=NONE)], mono),
        )


def _keep_some(masked: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """masked, except on rows where it allows nothing: those keep `logits`."""
    return torch.where(
        torch.isfinite(masked.max(dim=-1).values)[:, None], masked, logits
    )


class ChunkMasks:
    """Masks of a batch of B rows decoding one chunk each. forced[b]: the prelude row b
    starts with (its notes section is decoded), [] when its prelude is decoded too."""

    def __init__(self, net, forced: list[list[int]], device, cfg, velocity: bool):
        self.device = device
        self.cot = net.class_of_token.to(device)
        self.tok_of_cls = net.token_of_class.to(device)
        self.numbered = frozenset(cfg.numbered_programs)
        self.one_note = frozenset(cfg.one_note_programs)
        self.caps = dict(cfg.player_caps)
        B = len(forced)
        self.notes = NotesMask(
            net, B, device, self.numbered, self.one_note, self.caps, velocity
        )
        tok = self.tok_of_cls
        is_shift = (tok >= SHIFT0) & (tok < SHIFT0 + MAX_SHIFT_STEPS)
        is_player = (tok >= PLAYER0) & (tok < PLAYER0 + MAX_PLAYERS)
        # allowed after a pitched header, before its first shift
        self.first_ok = is_shift | is_player
        self.late_shift = is_shift & (tok - SHIFT0 >= CHUNK_TICKS)
        self.phase: list[str] = []  # per row: prelude | notes | done
        self.prelude: list[PreludeGrammar | None] = []
        self.held: list[dict] = []  # per row: the prelude's {player: pitches}
        self.cur_p: list[int | None] = [None] * B
        self.wait_player = [False] * B
        for f in forced:
            if f:
                self.held.append(dict(split_chunk(f)[0]))
                self.prelude.append(None)
                self.phase.append("notes")
            else:
                self.held.append({})
                self.prelude.append(
                    PreludeGrammar(self.numbered, self.one_note, self.caps)
                )
                self.phase.append("prelude")

    @property
    def all_done(self) -> bool:
        return all(p == "done" for p in self.phase)

    def mask(self, logits: torch.Tensor) -> torch.Tensor:
        out = logits.clone()
        notes_rows = [b for b, p in enumerate(self.phase) if p == "notes"]
        if notes_rows:
            gm = self.notes.mask(logits)
            nm = self.notes
            pitched = (nm.prog != NONE) & (nm.prog != DRUM_PROGRAM)
            bad = (pitched & nm.in_ties)[:, None] & ~self.first_ok[None]
            gm = _keep_some(
                gm.masked_fill(bad | self.late_shift[None], -float("inf")), gm
            )
            idx = torch.tensor(notes_rows, device=logits.device)
            out[idx] = gm[idx]
        for b, p in enumerate(self.phase):
            if p == "prelude":
                cls = self.cot[
                    torch.tensor(self.prelude[b].allowed(), device=logits.device)
                ]
                keep = torch.zeros(
                    logits.shape[1], dtype=torch.bool, device=logits.device
                )
                keep[cls[cls >= 0]] = True
                out[b] = logits[b].masked_fill(~keep, -float("inf"))
        return out

    def push(self, tokens: list[int]):
        """The token each row wrote (rows done: ignored)."""
        live = [p == "notes" for p in self.phase]
        if any(live):
            self.notes.update(self._t(tokens), self._t(live))
        feed: dict[int, list[int]] = {}
        for b, t in enumerate(tokens):
            if self.phase[b] == "prelude":
                g = self.prelude[b]
                g.push(t)
                if g.phase == "done":
                    self.held[b] = dict(g.entries)
                    self.phase[b] = "notes"
            elif self.phase[b] == "notes":
                if t == EOS:
                    self.phase[b] = "done"
                    continue
                held = self.held[b]
                if kind(t) == "program":
                    p = value(t)
                    self.cur_p[b], self.wait_player[b] = p, False
                    if p == DRUM_PROGRAM:
                        continue
                    numbered = any(k for (q, k) in held if q == p)
                    if p in self.numbered or (numbered and (p, 0) not in held):
                        self.wait_player[b] = True
                    elif (p, 0) in held:
                        feed[b] = held[(p, 0)]
                elif kind(t) == "player" and self.wait_player[b]:
                    self.wait_player[b] = False
                    if (self.cur_p[b], value(t)) in held:
                        feed[b] = held[(self.cur_p[b], value(t))]
                else:
                    self.wait_player[b] = False
        # a player's prelude pitches are its block's held notes once its header is written
        B = len(tokens)
        for j in range(max((len(v) for v in feed.values()), default=0)):
            on = [b in feed and j < len(feed[b]) for b in range(B)]
            ts = [PITCH0 + feed[b][j] if on[b] else EOS for b in range(B)]
            self.notes.update(self._t(ts), self._t(on))

    def _t(self, x: list) -> torch.Tensor:
        return torch.tensor(x, device=self.device)
