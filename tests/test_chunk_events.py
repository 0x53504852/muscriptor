"""Hermetic tests of the chunk model's stitching and the event stream: hand-written chunks, no
model, no audio."""

from muscriptor.chunk_model.decoder import Note, Stitcher
from muscriptor.chunk_model.events import EventStream
from muscriptor.chunk_model.grammar import header_tokens
from muscriptor.chunk_model.vocab import (
    DRUM0,
    DRUM_PROGRAM,
    EOS,
    PITCH0,
    PRELUDE_END,
    SHIFT0,
    VEL0,
    VEL1,
)
from muscriptor.events import NoteEndEvent, NoteStartEvent

PIANO, VOICE = 0, 52
ONE_NOTE = frozenset({VOICE})


def _chunks(*chunks):
    """Stitch chunks whose player numbers are the song's."""
    st = Stitcher(ONE_NOTE)
    out = []
    for tokens in chunks:
        players = {(p, k): k for p in (PIANO, VOICE) for k in range(1, 9)}
        out.append(st.chunk(tokens, players))
    return out, st.finish()


def test_note_inside_one_chunk():
    chunk = [PRELUDE_END, *header_tokens(PIANO, 1), SHIFT0 + 10, VEL1, PITCH0 + 60]
    chunk += [SHIFT0 + 50, PITCH0 + 60, EOS]
    [(ended, sounding)], rest = _chunks(chunk)
    assert ended == [Note(False, PIANO, 0.1, 0.5, 60, 1)]
    assert sounding == [] and rest == []


def test_note_held_into_the_next_chunk():
    c0 = [PRELUDE_END, *header_tokens(PIANO, 1), SHIFT0 + 150, VEL1, PITCH0 + 62, EOS]
    c1 = [*header_tokens(PIANO, 1), PITCH0 + 62, PRELUDE_END]
    c1 += [*header_tokens(PIANO, 1), SHIFT0 + 30, PITCH0 + 62, EOS]
    [(e0, s0), (e1, s1)], rest = _chunks(c0, c1)
    assert e0 == [] and s0[0].onset == 1.5
    assert e1 == [Note(False, PIANO, 1.5, 2.3, 62, 1)]
    assert rest == []


def test_note_not_in_the_next_prelude_ends_at_the_border():
    c0 = [PRELUDE_END, *header_tokens(PIANO, 1), SHIFT0 + 150, VEL1, PITCH0 + 62, EOS]
    c1 = [PRELUDE_END, EOS]
    [(_, _), (e1, _)], _ = _chunks(c0, c1)
    assert e1 == [Note(False, PIANO, 1.5, 2.0, 62, 1)]


def test_one_note_player_and_rest():
    chunk = [PRELUDE_END, *header_tokens(VOICE, 2), SHIFT0 + 10, PITCH0 + 60]
    chunk += [SHIFT0 + 20, PITCH0 + 62, SHIFT0 + 40, VEL0, EOS]
    [(ended, _)], _ = _chunks(chunk)
    assert ended == [
        Note(False, VOICE, 0.1, 0.2, 60, 2),
        Note(False, VOICE, 0.2, 0.4, 62, 2),
    ]


def test_drum_hits_last_10_ms():
    chunk = [PRELUDE_END, *header_tokens(DRUM_PROGRAM), DRUM0 + 36, SHIFT0 + 50]
    chunk += [DRUM0 + 38, EOS]
    [(ended, _)], _ = _chunks(chunk)
    assert [(n.is_drum, n.pitch, n.onset) for n in ended] == [
        (True, 36, 0.0),
        (True, 38, 0.5),
    ]
    assert all(abs(n.offset - n.onset - 0.01) < 1e-9 for n in ended)


def test_notes_still_sounding_end_with_the_song():
    chunk = [PRELUDE_END, *header_tokens(PIANO, 1), SHIFT0 + 10, VEL1, PITCH0 + 64, EOS]
    _, rest = _chunks(chunk)
    assert rest == [Note(False, PIANO, 0.1, 2.0, 64, 1)]


def test_event_stream_pairs_starts_and_ends():
    stream = EventStream()
    sounding = Note(False, PIANO, 1.5, 2.0, 62, 1)
    ev0 = list(stream.notes([Note(True, DRUM_PROGRAM, 0.5, 0.51, 36)], [sounding]))
    ev1 = list(stream.notes([Note(False, PIANO, 1.5, 2.3, 62, 1)]))
    starts = [e for e in ev0 + ev1 if isinstance(e, NoteStartEvent)]
    ends = [e for e in ev0 + ev1 if isinstance(e, NoteEndEvent)]
    assert [s.instrument for s in starts] == ["drums", "acoustic_piano"]
    assert starts[1].player == 1
    assert {s.index for s in starts} == {e.start_event_index for e in ends}
    assert ev1 == [NoteEndEvent(2.3, starts[1])]


def test_events_are_in_time_order():
    stream = EventStream()
    notes = [Note(False, PIANO, 0.3, 0.9, 60, 1), Note(False, PIANO, 0.1, 0.5, 64, 1)]
    times = [
        e.start_time if isinstance(e, NoteStartEvent) else e.end_time
        for e in stream.notes(notes)
    ]
    assert times == sorted(times)
