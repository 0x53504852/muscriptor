"""Streaming events of the chunk model: main's events, the start event with the player
number and the velocity added (muscriptor.events)."""

from collections.abc import Iterator
from dataclasses import dataclass

from muscriptor.chunk_model.decoder import Note
from muscriptor.chunk_model.vocab import instrument_name
from muscriptor.events import NoteEndEvent, NoteStartEvent


@dataclass
class PlayerNoteStartEvent(NoteStartEvent):
    # The player among the song's players of this instrument (1, 2, ...); 0 for drums
    # and for instruments the model writes without player numbers.
    player: int = 0
    # MIDI velocity (weights with velocity classes, velocity on); None otherwise.
    velocity: int | None = None


class EventStream:
    """Turns notes into start / end events, as soon as each is known: `notes()` takes the
    notes that ended (complete) and the notes that started and are still sounding."""

    def __init__(self):
        self._open: dict[tuple, PlayerNoteStartEvent] = {}  # (program, player, pitch)
        self._next_index = 0

    def _start(self, note: Note) -> PlayerNoteStartEvent:
        ev = PlayerNoteStartEvent(
            note.pitch,
            note.onset,
            self._next_index,
            instrument_name(note.program),
            note.player,
            note.velocity,
        )
        self._next_index += 1
        return ev

    def notes(
        self, ended: list[Note], sounding: list[Note] = ()
    ) -> Iterator[PlayerNoteStartEvent | NoteEndEvent]:
        """Events in time order (an end before a start at the same time)."""
        events: list[tuple[float, int, NoteStartEvent | NoteEndEvent]] = []
        for n in ended:
            key = (n.program, n.player, n.pitch)
            start = None if n.is_drum else self._open.pop(key, None)
            if start is None:
                start = self._start(n)
                events.append((n.onset, 1, start))
            events.append((n.offset, 0, NoteEndEvent(n.offset, start)))
        for n in sounding:
            start = self._start(n)
            self._open[(n.program, n.player, n.pitch)] = start
            events.append((n.onset, 1, start))
        events.sort(key=lambda e: (e[0], e[1]))
        yield from (ev for _, _, ev in events)
