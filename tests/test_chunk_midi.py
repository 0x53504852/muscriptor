"""Tests for muscriptor/chunk_model/midi.py (one track per player)."""

import tempfile
from pathlib import Path

from mido import MidiFile

from muscriptor.chunk_model.decoder import Note
from muscriptor.chunk_model.midi import notes_to_midi, save_midi


def _sample_notes():
    return [
        Note(False, 24, 0.0, 0.5, 60, 1),
        Note(False, 24, 0.5, 1.0, 64, 2, velocity=40),
        Note(False, 0, 0.0, 1.0, 48),
        Note(True, 128, 0.0, 0.01, 36),
    ]


def _tracks(midi: MidiFile) -> dict[str, list]:
    out = {}
    for track in midi.tracks[1:]:
        name = next(m.name for m in track if m.type == "track_name")
        out[name] = [m for m in track if m.type in ("note_on", "note_off")]
    return out


def test_one_track_per_player():
    tracks = _tracks(notes_to_midi(_sample_notes()))
    assert set(tracks) == {
        "acoustic_piano",
        "acoustic_guitar 1",
        "acoustic_guitar 2",
        "drums",
    }


def test_drums_on_channel_10_others_not():
    tracks = _tracks(notes_to_midi(_sample_notes()))
    assert {m.channel for m in tracks["drums"]} == {9}
    others = {m.channel for name, ms in tracks.items() if name != "drums" for m in ms}
    assert 9 not in others and len(others) == 3


def test_velocities():
    tracks = _tracks(notes_to_midi(_sample_notes(), velocity=90))
    assert [m.velocity for m in tracks["acoustic_guitar 2"] if m.type == "note_on"] == [
        40
    ]
    assert [m.velocity for m in tracks["acoustic_guitar 1"] if m.type == "note_on"] == [
        90
    ]


def test_note_times():
    midi = notes_to_midi(_sample_notes(), tempo_bpm=120)
    piano = _tracks(midi)["acoustic_piano"]
    assert [(m.type, m.time) for m in piano] == [("note_on", 0), ("note_off", 960)]


def test_many_players_share_channels():
    notes = [Note(False, 24, 0.0, 1.0, 40 + i, i % 8 + 1) for i in range(8)]
    notes += [
        Note(False, p, 0.0, 1.0, 60, 1) for p in (0, 2, 8, 16, 26, 29, 32, 40, 41)
    ]
    midi = notes_to_midi(notes)
    assert len(midi.tracks) == 1 + 17
    assert all(
        0 <= m.channel < 16 for t in midi.tracks for m in t if hasattr(m, "channel")
    )


def test_notes_to_midi_empty_notes():
    assert len(notes_to_midi([]).tracks) == 1


def test_save_midi_is_valid_midi():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "out.mid"
        save_midi(_sample_notes(), path)
        assert len(MidiFile(str(path)).tracks) == 5
