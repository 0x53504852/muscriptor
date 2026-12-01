"""The token format of one 2 s chunk, and how a chunk reads back into note events.

A chunk is written as

    prelude  PRELUDE_END  notes  EOS

- prelude: the notes still sounding at the chunk start, per player: header + pitches
  (strictly increasing), players sorted by (program token, number). No drums.
- notes: one block per player, header + events in time order. A header is
  ("program", P) [("player", k)]; a player number k (1..8) tells several players of one
  instrument apart. Times are ("shift", t), t = 0..199 ticks from the chunk start.
  - drums: [("shift", t)] ("drum", d)+
  - one-note players (a numbered player of a one-note program, e.g. a singer):
    ("shift", t) ("pitch", p) = p starts at t, ending the previous note;
    ("shift", t) ("velocity", 0) = the sounding note ends at t.
  - polyphonic players, per tick: ("shift", t), the pitches that end at t, then
    ("velocity", 1) and the pitches that start at t (a start of a sounding pitch is a
    re-attack).
  A pitched block starts with a shift: a pitch before the first shift would be a held
  note (the decoder reads the prelude pitches of a player as such).
- velocity models, with velocity on: a polyphonic ("velocity", 1) is replaced by
  ("vel", c), a one-note start is ("shift", t) ("vel", c) ("pitch", p), and every drum
  tick starts with ("vel", c); c is one of 32 loudness classes.

Players are keyed (program token, number), number 0 for a block without a number.
"""

from dataclasses import dataclass

from muscriptor.chunk_model.vocab import (
    DRUM_PROGRAM,
    EOS,
    MAX_PLAYERS,
    PITCH0,
    PLAYER0,
    PRELUDE_END,
    PROGRAM0,
    kind,
    program_token,
    value,
)

CHUNK_TICKS = 200  # 2 s of 10 ms ticks
LOOKAHEAD_FRAMES = 31  # 0.3 s of audio after the chunk + the frame centred at its end
CHUNK_FRAMES = CHUNK_TICKS + LOOKAHEAD_FRAMES

Player = tuple[int, int]  # (program token, number); number 0: an unnumbered block


@dataclass
class NoteEvent:
    """An onset (velocity 1) or an offset (velocity 0) of a player's pitch, or a drum hit."""

    is_drum: bool
    program: int
    player: int
    time: float
    velocity: int
    pitch: int
    vel_class: int | None = None  # velocity models: the loudness class of an onset


def header_tokens(program: int, player: int = 0) -> list[int]:
    p = program_token(program)
    out = [PROGRAM0 + p]
    if player:
        if p == DRUM_PROGRAM:
            raise ValueError("drums have no player numbers")
        out.append(PLAYER0 + player - 1)
    return out


def split_chunk(tokens: list[int]) -> tuple[list, list, bool]:
    """(prelude [(player, pitches)], notes blocks [(player, body)], has EOS). Lenient, as
    the model may write anything where the masks leave it a free choice: without
    PRELUDE_END everything is read as notes, unexpected tokens are skipped."""
    cut = tokens.index(PRELUDE_END) if PRELUDE_END in tokens else -1
    end = next((j for j, t in enumerate(tokens) if t == EOS), len(tokens))
    prelude: list[tuple[Player, list[int]]] = []
    i = 0
    while i < cut:
        t = tokens[i]
        if kind(t) == "program":
            p, k = value(t), 0
            if i + 1 < cut and kind(tokens[i + 1]) == "player":
                k = value(tokens[i + 1])
                i += 1
            prelude.append(((p, k), []))
        elif kind(t) == "pitch" and prelude:
            prelude[-1][1].append(value(t))
        i += 1
    blocks: list[tuple[Player, list[int]]] = []
    i = cut + 1
    while i < end:
        t = tokens[i]
        if kind(t) == "program":
            p, k = value(t), 0
            if i + 1 < end and kind(tokens[i + 1]) == "player":
                k = value(tokens[i + 1])
                i += 1
            blocks.append(((p, k), []))
        elif kind(t) != "tie" and blocks:
            blocks[-1][1].append(t)
        i += 1
    return prelude, blocks, end < len(tokens)


def chunk_players(tokens: list[int]) -> list[Player]:
    """The players a chunk writes (prelude, then notes blocks), in order, once each."""
    prelude, blocks, _ = split_chunk(tokens)
    out: list[Player] = []
    for key, _ in prelude + blocks:
        if key not in out:
            out.append(key)
    return out


def renumber(tokens: list[int], f) -> tuple[list[int], int]:
    """The chunk with every numbered player (P, k) written (P, f(P, k)) (None: left out),
    the prelude re-sorted. Returns (tokens, players left out)."""
    prelude, blocks, has_eos = split_chunk(tokens)
    dropped = 0
    pre = []
    for (p, k), ps in prelude:
        k2 = f(p, k) if k else 0
        if k2 is None:
            dropped += 1
            continue
        pre.append(((p, k2), ps))
    pre.sort(key=lambda x: x[0])
    out = []
    for (p, k), ps in pre:
        out += header_tokens(p, k) + [PITCH0 + q for q in ps]
    out.append(PRELUDE_END)
    for (p, k), body in blocks:
        k2 = f(p, k) if k else 0
        if k2 is None:
            dropped += 1
            continue
        out += header_tokens(p, k2) + body
    if has_eos:
        out.append(EOS)
    return out, dropped


def prelude_tokens(sounding: list[tuple[Player, int]]) -> list[int]:
    """The prelude (with PRELUDE_END) of the notes sounding at a chunk start [(player, pitch)]."""
    by: dict[Player, list[int]] = {}
    for key, pitch in sounding:
        by.setdefault(key, []).append(pitch)
    out = []
    for p, k in sorted(by):
        out += header_tokens(p, k) + [PITCH0 + q for q in sorted(set(by[(p, k)]))]
    return out + [PRELUDE_END]


def _window(tokens: list[int]) -> list[int]:
    """The chunk as one block per player, each player's prelude pitches written as the held
    pitches right after its header (the form read_chunk reads)."""
    prelude, blocks, has_eos = split_chunk(tokens)
    held = dict(prelude)
    out: list[int] = []
    done = set()
    for key, body in blocks:
        ties = held.get(key, []) if key not in done else []
        out += header_tokens(*key) + [PITCH0 + q for q in ties] + body
        done.add(key)
    for key, pitches in prelude:
        if key not in done:
            out += header_tokens(*key) + [PITCH0 + q for q in pitches]
            done.add(key)
    if has_eos:
        out.append(EOS)
    return out


def _player_order(p: int, k: int) -> int:
    # unnumbered blocks before numbered players (the training repository's decoder order,
    # which fixes the order of notes that start together)
    return p if not k else 10_000 + p * MAX_PLAYERS + k - 1


def _event_order(e: NoteEvent) -> tuple:
    # at one time: pitched before drums, offsets before onsets
    return (e.time, e.is_drum, _player_order(e.program, e.player), e.velocity, e.pitch)


def read_chunk(tokens: list[int], start_time: float, one_note: frozenset):
    """The note events of a chunk starting at start_time (s). Returns (events in time
    order, held [(player, pitch)] from the prelude, sounding {(player, pitch)} at the
    chunk's end). Tokens the grammar does not allow where they stand are read leniently
    (skipped, or as the nearest valid event)."""
    tokens = _window(tokens)
    events: list[NoteEvent] = []
    held: list[tuple[Player, int]] = []
    active: set[tuple[Player, int]] = set()
    seen: set[Player] = set()
    snd: dict[Player, set[int]] = {}
    cur: set[int] = set()
    start_tick = round(start_time * 100)
    key: Player | None = None
    drum_block = mono = in_ties = on = False
    tick = start_tick
    vel_class = None

    def emit(pitch: int, vel: int):
        e = NoteEvent(False, key[0], key[1], tick / 100, vel, pitch)
        if vel:
            e.vel_class = vel_class
            active.add((key, pitch))
            cur.add(pitch)
        else:
            active.discard((key, pitch))
            cur.discard(pitch)
        events.append(e)

    i, n = 0, len(tokens)
    while i < n:
        t = tokens[i]
        k = kind(t)
        i += 1
        if k == "EOS":
            break
        if k == "program":
            p, num = value(t), 0
            if i < n and kind(tokens[i]) == "player":
                if p != DRUM_PROGRAM:
                    num = value(tokens[i])
                i += 1
            repeated = (p, num) in seen
            seen.add((p, num))
            key, drum_block = (p, num), p == DRUM_PROGRAM
            mono = bool(num) and p in one_note
            in_ties = not drum_block and not repeated
            tick = start_tick if drum_block else start_tick - 1
            on = False
            vel_class = None
            cur = snd.setdefault(key, set())
        elif key is None or k in ("PAD", "UNK", "out", "player", "tie"):
            continue
        elif k == "shift":
            v = value(t)
            if drum_block and v <= 0:
                continue
            tick = start_tick + v
            in_ties, on = False, False
            vel_class = None
        elif k == "vel":
            vel_class = value(t)
            if not in_ties and not drum_block and not mono:
                on = True
        elif k == "velocity":
            if not drum_block and not in_ties:
                if mono and value(t) == 0:
                    for q in sorted(cur):
                        emit(q, 0)
                elif not mono and value(t) == 1:
                    on = True
        elif k == "drum":
            in_ties = False
            e = NoteEvent(True, DRUM_PROGRAM, 0, tick / 100, 1, value(t))
            e.vel_class = vel_class
            events.append(e)
        elif k == "pitch" and not drum_block:
            pitch = value(t)
            if in_ties:
                held.append((key, pitch))
                active.add((key, pitch))
                cur.add(pitch)
                continue
            if mono:
                for q in sorted(cur):
                    emit(q, 0)
                emit(pitch, 1)
                vel_class = None
            elif on:
                if pitch in cur:  # a re-attack: its end is implied
                    emit(pitch, 0)
                emit(pitch, 1)
            elif pitch in cur:
                emit(pitch, 0)
    events.sort(key=_event_order)
    held.sort(key=lambda x: (_player_order(*x[0]), x[1]))
    return events, held, active


def sounding_end(tokens: list[int], one_note: frozenset) -> list[tuple[Player, int]]:
    """The notes sounding at the end of a chunk, sorted: the next chunk's prelude."""
    return sorted(read_chunk(tokens, 0.0, one_note)[2])


def block_roles(body: list[int], mono: bool) -> list[str]:
    """The role of each token of a pitched block body: "shift", "on" (velocity 1 or a
    polyphonic class), "vel" (a one-note class), "rest", "start", "re" (a re-attack),
    "end", "drum" or "bad"."""
    roles = []
    snd: set[int] = set()
    in_ties, on = True, False
    for t in body:
        k = kind(t)
        if k == "vel":
            if in_ties:
                roles.append("bad")
            elif mono:
                roles.append("vel")
            else:
                roles.append("on")
                on = True
        elif k == "shift":
            roles.append("shift")
            in_ties, on = False, False
        elif k == "velocity":
            v = value(t)
            if in_ties:
                roles.append("bad")
            elif mono and v == 0:
                roles.append("rest")
                snd.clear()
            elif not mono and v == 1:
                roles.append("on")
                on = True
            else:
                roles.append("bad")
        elif k == "pitch":
            p = value(t)
            if in_ties:
                roles.append("tie")
                snd.add(p)
            elif mono:
                roles.append("re" if p in snd else "start")
                snd = {p}
            elif on:
                roles.append("re" if p in snd else "start")
                snd.add(p)
            else:
                roles.append("end" if p in snd else "bad")
                snd.discard(p)
        elif k == "drum":
            roles.append("drum")
        else:
            roles.append("bad")
    return roles


def block_starts(body: list[int], key: Player, one_note: frozenset) -> list[int]:
    """Positions in a notes block body of its note starts (re-attacks and drum hits included)."""
    p, k = key
    if p == DRUM_PROGRAM:
        return [j for j, t in enumerate(body) if kind(t) == "drum"]
    roles = block_roles(body, bool(k) and p in one_note)
    return [j for j, r in enumerate(roles) if r in ("start", "re")]


def note_counts(tokens: list[int], one_note: frozenset) -> dict[Player, int]:
    """{player: notes it has in the chunk}: held notes + starts, at least 1."""
    prelude, blocks, _ = split_chunk(tokens)
    out: dict[Player, int] = {}
    for key, ps in prelude:
        out[key] = out.get(key, 0) + len(ps)
    for key, body in blocks:
        out[key] = out.get(key, 0) + len(block_starts(body, key, one_note))
    return {key: max(1, v) for key, v in out.items()}


def cut_last_note(tokens: list[int]) -> list[int]:
    """A chunk cut after its last complete note event (pitch or drum token), then EOS."""
    if PRELUDE_END not in tokens:
        return [PRELUDE_END, EOS]
    cut = tokens.index(PRELUDE_END)
    body = [t for t in tokens[cut + 1 :] if t != EOS]
    last = max(
        (j for j, t in enumerate(body) if kind(t) in ("pitch", "drum")), default=-1
    )
    return tokens[: cut + 1] + body[: last + 1] + [EOS]


def cap_notes(tokens: list[int], limit: int, one_note: frozenset) -> list[int]:
    """A chunk with every notes block cut right after its first `limit` note starts."""
    if PRELUDE_END not in tokens:
        return tokens
    _, blocks, has_eos = split_chunk(tokens)
    out = list(tokens[: tokens.index(PRELUDE_END) + 1])
    for key, body in blocks:
        starts = block_starts(body, key, one_note)
        if len(starts) > limit:
            body = body[: starts[limit - 1] + 1]
        out += header_tokens(*key) + body
    if has_eos:
        out.append(EOS)
    return out
