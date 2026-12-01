"""MIDI output utilities."""

from pathlib import Path

from mido import Message, MetaMessage, MidiFile, MidiTrack, bpm2tempo, second2tick

from muscriptor.chunk_model.decoder import Note
from muscriptor.chunk_model.vocab import instrument_name

DRUM_CHANNEL = 9


def track_name(is_drum: bool, program: int, player: int) -> str:
    """The instrument name, with the player number when the instrument has numbered players."""
    name = "drums" if is_drum else instrument_name(program)
    return f"{name} {player}" if player else name


def notes_to_midi(
    notes: list[Note],
    velocity: int = 100,
    tempo_bpm: int = 120,
    ticks_per_beat: int = 480,
) -> MidiFile:
    """A type-1 MIDI file: a tempo track, then one track per player (instrument + player
    number), drums on channel 10. `velocity` is used for notes without a velocity."""
    tempo = bpm2tempo(tempo_bpm)
    midi = MidiFile(type=1, ticks_per_beat=ticks_per_beat)
    midi.tracks.append(MidiTrack([MetaMessage("set_tempo", tempo=tempo, time=0)]))
    players: dict[tuple, list[Note]] = {}
    for n in notes:
        players.setdefault((n.is_drum, n.program, n.player), []).append(n)
    free = [c for c in range(16) if c != DRUM_CHANNEL]
    first_channel: dict[int, int] = {}  # program -> the channel of its first player
    for is_drum, program, player in sorted(players):
        if is_drum:
            channel = DRUM_CHANNEL
        elif free:
            # a channel per player while they last, then shared within an instrument
            channel = free.pop(0)
            first_channel.setdefault(program, channel)
        else:
            channel = first_channel.get(program, 15)
        track = MidiTrack(
            [MetaMessage("track_name", name=track_name(is_drum, program, player))]
        )
        track.append(
            Message(
                "program_change",
                program=0 if is_drum else min(program, 127),
                channel=channel,
            )
        )
        events = []  # (tick, off 0 / on 1, pitch, velocity)
        for n in players[(is_drum, program, player)]:
            v = n.velocity if n.velocity is not None else velocity
            events.append(
                (round(second2tick(n.onset, ticks_per_beat, tempo)), 1, n.pitch, v)
            )
            events.append(
                (round(second2tick(n.offset, ticks_per_beat, tempo)), 0, n.pitch, 0)
            )
        now = 0
        for tick, on, pitch, v in sorted(events):
            kind = "note_on" if on else "note_off"
            track.append(
                Message(kind, note=pitch, velocity=v, channel=channel, time=tick - now)
            )
            now = tick
        midi.tracks.append(track)
    return midi


def save_midi(notes: list[Note], path: str | Path, **kwargs) -> None:
    """Save notes as a MIDI file (see `notes_to_midi`)."""
    notes_to_midi(notes, **kwargs).save(str(path))
