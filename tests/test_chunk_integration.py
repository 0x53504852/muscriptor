"""Chunk model integration tests: load a model and transcribe.

The API tests run on the CPU with the tiny random-weight model of tests/chunk_fixtures/
(its notes mean nothing, the API's guarantees still hold). The `integration` tests need
the real weights: MUSCRIPTOR_CHUNK_WEIGHTS, the converted weights file (skipped without
it); with MUSCRIPTOR_REFERENCE_AUDIO and MUSCRIPTOR_REFERENCE_CSV they also check the
notes against the training repository's decode of the same song, which must be equal
when the reference decoded that song alone (guidance 1.25), e.g. Bach10
07-HerrGott.wav and its CSV of the reference evaluation.

Run with: pytest tests/test_chunk_integration.py -v
"""

import csv
import json
import os
import tempfile
import wave
from pathlib import Path

import pytest
import torch

from muscriptor.chunk_model import ChunkTranscriptionModel
from muscriptor.events import NoteEndEvent, NoteStartEvent

FIXTURES = Path(__file__).parent / "chunk_fixtures"
TINY_AUDIO = FIXTURES / "tiny_audio.wav"
_SAMPLE_RATE = 16000


@pytest.fixture(scope="module")
def tiny_model():
    return ChunkTranscriptionModel.load_model(
        FIXTURES / "tiny_model.safetensors", "cpu"
    )


@pytest.fixture(scope="module")
def transcription_model():
    """The real chunk model (GPU when available)."""
    path = os.environ.get("MUSCRIPTOR_CHUNK_WEIGHTS", "")
    if not (path and Path(path).exists()):
        pytest.skip("set MUSCRIPTOR_CHUNK_WEIGHTS to the converted weights file")
    return ChunkTranscriptionModel.load_model(path)


@pytest.fixture(scope="module")
def silence():
    return torch.zeros(1, _SAMPLE_RATE * 3)


@pytest.fixture(scope="module")
def noise():
    torch.manual_seed(0)
    return torch.randn(1, _SAMPLE_RATE * 5) * 0.01


def _assert_start_end_invariants(events):
    starts = [e for e in events if isinstance(e, NoteStartEvent)]
    ends = [e for e in events if isinstance(e, NoteEndEvent)]
    assert len(starts) == len(ends), "every NoteStart must have a matching NoteEnd"
    seen = set()
    for e in events:
        if isinstance(e, NoteStartEvent):
            seen.add(e.index)
        else:
            assert e.start_event_index in seen, "an end comes after its start"
            assert e.end_time > e.start_event.start_time
    assert len(seen) == len(starts), "indices must be unique"


# ---------------------------------------------------------------------------
# The API, tiny model
# ---------------------------------------------------------------------------


def test_model_is_eval(tiny_model):
    assert not tiny_model._net.training


def test_load_wav_shapes_and_resampling(tiny_model):
    assert tiny_model._load_wav((torch.zeros(_SAMPLE_RATE), _SAMPLE_RATE)).shape == (
        16000,
    )
    assert tiny_model._load_wav((torch.zeros(2, _SAMPLE_RATE), _SAMPLE_RATE)).dim() == 1
    assert tiny_model._load_wav((torch.zeros(1, 44100), 44100)).shape == (16000,)


def test_transcribe_events(tiny_model, noise):
    events = list(tiny_model.transcribe((noise, _SAMPLE_RATE)))
    _assert_start_end_invariants(events)
    for ev in events:
        if isinstance(ev, NoteStartEvent):
            assert 0 <= ev.pitch <= 127 and ev.start_time >= 0.0 and ev.instrument
            assert ev.velocity is None  # no velocity classes in these weights


def test_transcribe_silence(tiny_model, silence):
    _assert_start_end_invariants(list(tiny_model.transcribe((silence, _SAMPLE_RATE))))


def test_transcribe_file_and_tensor_agree(tiny_model):
    from muscriptor.chunk_model.transcriber import load_audio

    a = tiny_model.transcribe_notes(TINY_AUDIO)
    b = tiny_model.transcribe_notes((load_audio(TINY_AUDIO), _SAMPLE_RATE))
    assert a == b and a


def test_transcribe_vote_events(tiny_model, noise):
    _assert_start_end_invariants(
        list(tiny_model.transcribe((noise, _SAMPLE_RATE), vote=True))
    )


def test_velocity_needs_velocity_weights(tiny_model, silence):
    with pytest.raises(ValueError):
        tiny_model.transcribe_notes((silence, _SAMPLE_RATE), velocity=True)


def test_velocity_model_writes_velocities():
    model = ChunkTranscriptionModel.load_model(
        FIXTURES / "tiny_velocity_model.safetensors", "cpu"
    )
    with_vel = [n.velocity for n in model.transcribe_notes(TINY_AUDIO)]
    # (a note whose onset was not decoded, e.g. held at the start of a chunk decoded
    # again without context, has no velocity)
    assert sum(v is not None for v in with_vel) > len(with_vel) / 2
    assert all(1 <= v <= 127 for v in with_vel if v is not None)
    assert all(
        n.velocity is None for n in model.transcribe_notes(TINY_AUDIO, velocity=False)
    )


def test_transcribe_to_midi_is_valid(tiny_model):
    from mido import MidiFile

    with tempfile.TemporaryDirectory() as tmpdir:
        out = Path(tmpdir) / "out.mid"
        out.write_bytes(tiny_model.transcribe_to_midi(TINY_AUDIO))
        midi = MidiFile(str(out))
        assert midi.type == 1 and len(midi.tracks) > 1


def test_cli_json_output(monkeypatch):
    """End-to-end: `muscriptor transcribe --model-type chunk --format json` writes a valid
    event list with the player and velocity fields."""
    from typer.testing import CliRunner

    from muscriptor import main as cli_main

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "in.wav"
        with wave.open(str(wav_path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(_SAMPLE_RATE)
            w.writeframes(TINY_AUDIO.read_bytes()[44:])
        out_path = Path(tmpdir) / "out.json"

        result = CliRunner().invoke(
            cli_main.app,
            [
                "transcribe",
                str(wav_path),
                "-o",
                str(out_path),
                "--format",
                "json",
                "--model-type",
                "chunk",
                "--model",
                str(FIXTURES / "tiny_model.safetensors"),
                "--device",
                "cpu",
            ],
        )
        assert result.exit_code == 0, result.output

        events = json.loads(out_path.read_text())
        assert events
        seen_starts: dict[int, dict] = {}
        for e in events:
            if e["type"] == "start":
                assert set(e) == {
                    "type",
                    "pitch",
                    "start_time",
                    "index",
                    "instrument",
                    "player",
                    "velocity",
                }
                seen_starts[e["index"]] = e
            else:
                assert set(e) == {"type", "end_time", "start_event_index"}
                start = seen_starts.pop(e["start_event_index"])
                assert e["end_time"] > start["start_time"]
        assert seen_starts == {}, "every start should have an end"


# ---------------------------------------------------------------------------
# The real weights
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_real_model_transcribes_noise(transcription_model, noise):
    _assert_start_end_invariants(
        list(transcription_model.transcribe((noise, _SAMPLE_RATE)))
    )


@pytest.mark.integration
def test_real_model_equals_reference_csv(transcription_model):
    audio = os.environ.get("MUSCRIPTOR_REFERENCE_AUDIO")
    ref_csv = os.environ.get("MUSCRIPTOR_REFERENCE_CSV")
    if not (audio and ref_csv and Path(audio).exists() and Path(ref_csv).exists()):
        pytest.skip("set MUSCRIPTOR_REFERENCE_AUDIO and MUSCRIPTOR_REFERENCE_CSV")
    with open(ref_csv) as f:
        want = [
            (
                r["is_drum"] == "True",
                int(r["program"]),
                float(r["onset"]),
                float(r["offset"]),
                int(r["pitch"]),
                int(r.get("inst", "0") or 0),
            )
            for r in csv.DictReader(f)
        ]
    notes = transcription_model.transcribe_notes(audio)
    got = [(n.is_drum, n.program, n.onset, n.offset, n.pitch, n.player) for n in notes]
    assert got == want


def test_cli_refuses_options_of_the_other_model():
    from typer.testing import CliRunner

    from muscriptor import main as cli_main

    for args in (
        ["--model-type", "chunk", "--instruments", "voice", "--model", "x"],
        ["--vote"],
        ["--no-velocity"],
        ["--model-type", "chunk"],  # (no weights file)
    ):
        result = CliRunner().invoke(
            cli_main.app, ["transcribe", str(TINY_AUDIO), *args]
        )
        assert result.exit_code == 1, args


def test_server_with_the_chunk_model(tiny_model):
    """Same endpoints: no instruments listed, an instrument prompt refused, events with
    the player and velocity fields."""
    from fastapi.testclient import TestClient

    from muscriptor.server import create_app

    client = TestClient(create_app(tiny_model))
    assert client.get("/instruments").json() == {"instruments": []}
    wav = TINY_AUDIO.read_bytes()
    files = {"file": ("a.wav", wav, "audio/wav")}
    assert (
        client.post(
            "/transcribe", files=files, data={"instruments": ["voice"]}
        ).status_code
        == 400
    )
    resp = client.post("/transcribe", files=files)
    events = [
        json.loads(x[6:]) for x in resp.text.split("\n\n") if x.startswith("data: ")
    ]
    starts = [e for e in events if e["type"] == "start"]
    assert starts and set(starts[0]) == {
        "type",
        "pitch",
        "start_time",
        "index",
        "instrument",
        "player",
        "velocity",
    }
