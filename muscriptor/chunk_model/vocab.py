"""Token vocabulary and instrument tables of the transcription model.

Token ids (MT3 events, then the player numbers and the velocity classes):
    PAD 0, EOS 1, UNK 2, ("shift", 0..1000) in 10 ms ticks, ("pitch", 0..127),
    ("velocity", 0..1), ("tie", 0), ("program", 0..129) (128 = drums), ("drum", 0..127),
    ("player", 1..8), ("vel", 1..32).
The model has output classes for a subset of them (`TOKEN_OF_CLASS`); the embedding table
has one more row, the BOS input.

Instruments are written as program tokens: every General MIDI program of an MT3
instrument group is written as the first program of its group (`PROGRAM_TOKEN`), so one
program token stands for one instrument group (programs outside the groups are their own
token).
"""

from muscriptor.tokenizer.mt3 import MT3_FULL_PLUS_GROUP_NAMES, get_group_program_map

DRUM_PROGRAM = 128
MAX_SHIFT_STEPS = 1001
MAX_PLAYERS = 8
VELOCITY_CLASSES = 32
FRAME_RATE = 100  # ticks per second
NUM_PROGRAM_TOKENS = 130


def _build() -> list[tuple[str, int]]:
    ranges = [
        ("PAD", 0, 0),
        ("EOS", 0, 0),
        ("UNK", 0, 0),
        ("shift", 0, MAX_SHIFT_STEPS - 1),
    ]
    ranges += [("pitch", 0, 127), ("velocity", 0, 1), ("tie", 0, 0)]
    ranges += [("program", 0, NUM_PROGRAM_TOKENS - 1), ("drum", 0, 127)]
    ranges += [("player", 1, MAX_PLAYERS), ("vel", 1, VELOCITY_CLASSES)]
    return [(kind, v) for kind, lo, hi in ranges for v in range(lo, hi + 1)]


VOCAB = _build()
TOKEN_ID = {e: i for i, e in enumerate(VOCAB)}
PAD, EOS, UNK = TOKEN_ID[("PAD", 0)], TOKEN_ID[("EOS", 0)], TOKEN_ID[("UNK", 0)]
SHIFT0, PITCH0, DRUM0 = (
    TOKEN_ID[("shift", 0)],
    TOKEN_ID[("pitch", 0)],
    TOKEN_ID[("drum", 0)],
)
VEL0, VEL1 = TOKEN_ID[("velocity", 0)], TOKEN_ID[("velocity", 1)]
PROGRAM0, PLAYER0, VELCLASS0 = (
    TOKEN_ID[("program", 0)],
    TOKEN_ID[("player", 1)],
    TOKEN_ID[("vel", 1)],
)
# The tie token closes a chunk's prelude (the notes sounding at its start).
PRELUDE_END = TOKEN_ID[("tie", 0)]


def kind(t: int) -> str:
    return VOCAB[t][0] if 0 <= t < len(VOCAB) else "out"


def value(t: int) -> int:
    return VOCAB[t][1]


# The MT3_FULL_PLUS instrument groups and their names, as the window model has them.
_GROUP_PROGRAMS = get_group_program_map("MT3_FULL_PLUS", "OMIT", is_mt3=True)
INSTRUMENT_GROUPS: list[tuple[str, list[int]]] = [
    (name, _GROUP_PROGRAMS[gid]) for name, gid in MT3_FULL_PLUS_GROUP_NAMES.items()
]
PROGRAM_TOKEN = {p: programs[0] for _, programs in INSTRUMENT_GROUPS for p in programs}
INSTRUMENT_NAMES = {programs[0]: name for name, programs in INSTRUMENT_GROUPS}
INSTRUMENT_NAMES[DRUM_PROGRAM] = "drums"


def program_token(program: int) -> int:
    return PROGRAM_TOKEN.get(program, program)


def instrument_name(token: int) -> str:
    return INSTRUMENT_NAMES.get(token, f"program_{token}")


# Output classes: PAD, EOS, shifts up to 5 s, pitches, velocities, tie, the program
# tokens and drums; then the player numbers and (velocity models) the velocity classes.
COMPACT_IDS = [PAD, EOS] + [
    i
    for i, (k, v) in enumerate(VOCAB)
    if (k == "shift" and v <= 5 * FRAME_RATE)
    or k in ("pitch", "velocity", "tie", "drum")
    or (k == "program" and program_token(v) == v)
]
PLAYER_IDS = [PLAYER0 + j for j in range(MAX_PLAYERS)]
VELOCITY_IDS = [VELCLASS0 + j for j in range(VELOCITY_CLASSES)]


def token_of_class(velocity: bool) -> list[int]:
    return COMPACT_IDS + PLAYER_IDS + (VELOCITY_IDS if velocity else [])
