"""The chunk model's decoder against the training repository's decoder, without the real
weights.

tests/chunk_fixtures/ holds a tiny model of the same architecture with random weights (dim 32,
2 layers) and what the training repository's chunk decoder wrote for tiny_audio.wav on
the CPU, with the released recipe (guidance 1.25, greedy, the cover context, the truncation
and runaway fallbacks, the reference model's grammar settings): every chunk's tokens, its
player map and the stitched notes. A random model writes long, odd chunks, so this covers
the masks, the context selection, the numbering, the fallbacks and the stitching. The
velocity fixture is the same with a velocity model, velocity on. The vote fixture holds
four real decodes of a Bach10 song by the reference model and their vote.
"""

import json
from pathlib import Path

import pytest
import torch

from muscriptor.chunk_model import ChunkTranscriptionModel
from muscriptor.chunk_model import grammar as G
from muscriptor.chunk_model.decoder import (
    ChunkDecoder,
    DecodeOptions,
    Note,
    Stitcher,
    sort_notes,
)
from muscriptor.chunk_model.transcriber import load_audio
from muscriptor.chunk_model.vote import vote

FIXTURES = Path(__file__).parent / "chunk_fixtures"


def _reference(name: str) -> dict:
    return json.loads((FIXTURES / f"{name}_reference.json").read_text())


@pytest.fixture(scope="module", params=["tiny", "tiny_velocity"])
def decoded(request):
    model = ChunkTranscriptionModel.load_model(
        FIXTURES / f"{request.param}_model.safetensors", "cpu"
    )
    velocity = model.has_velocity
    wav = load_audio(FIXTURES / "tiny_audio.wav")
    chunks, maps = [], []
    for done in ChunkDecoder(model._net, DecodeOptions(velocity=velocity)).decode(
        [wav]
    ):
        for _, tokens, players in done:
            chunks.append(tokens)
            maps.append(players)
    notes = model.transcribe_notes(FIXTURES / "tiny_audio.wav")
    return _reference(request.param), chunks, maps, notes, model


def test_chunk_tokens_equal_reference(decoded):
    ref, chunks, _, _, _ = decoded
    assert chunks == ref["chunks"]


def test_player_maps_equal_reference(decoded):
    ref, _, maps, _, _ = decoded
    want = [{(p, k): s for p, k, s in m} for m in ref["maps"]]
    assert maps == want


def test_notes_equal_reference(decoded):
    ref, _, _, notes, _ = decoded
    got = [
        [n.is_drum, n.program, n.onset, n.offset, n.pitch, n.player, n.velocity]
        for n in notes
    ]
    assert got == ref["notes"]


def test_chunk_functions_equal_reference(decoded):
    ref, chunks, _, _, model = decoded
    one_note = frozenset(model._net.cfg.one_note_programs)
    for tokens, want in zip(chunks, ref["grammar"]):
        counts = [[p, k, v] for (p, k), v in G.note_counts(tokens, one_note).items()]
        assert counts == want["counts"]
        assert G.cap_notes(tokens, 3, one_note) == want["capped"]
        assert G.cut_last_note(tokens) == want["cut"]
        assert [[p, k, q] for (p, k), q in G.sounding_end(tokens, one_note)] == want[
            "sounding"
        ]


def test_events_rebuild_the_notes(decoded):
    """The event stream (chunk by chunk) gives the notes transcribe_notes gives."""
    _, _, _, notes, model = decoded
    from muscriptor.events import NoteStartEvent

    ends = [
        e
        for e in model.transcribe(FIXTURES / "tiny_audio.wav")
        if not isinstance(e, NoteStartEvent)
    ]
    got = sorted(
        (
            e.start_event.pitch,
            e.start_event.start_time,
            e.end_time,
            e.start_event.player,
        )
        for e in ends
    )
    assert got == sorted((n.pitch, n.onset, n.offset, n.player) for n in notes)


def test_vote_equals_reference():
    ref = json.loads((FIXTURES / "vote_reference.json").read_text())
    decodes = [[Note(*row) for row in d] for d in ref["decodes"]]
    got = [
        [n.is_drum, n.program, n.onset, n.offset, n.pitch, n.player]
        for n in vote(decodes)
    ]
    assert got == ref["vote"]


def test_stitcher_reads_reference_chunks():
    """The reference's chunks and maps, stitched by the package, give the reference notes."""
    ref = _reference("tiny")
    st = Stitcher(frozenset(json.loads(_settings("tiny"))["one_note_programs"]))
    notes = []
    for tokens, m in zip(ref["chunks"], ref["maps"]):
        notes += st.chunk(tokens, {(p, k): s for p, k, s in m})[0]
    got = [
        [n.is_drum, n.program, n.onset, n.offset, n.pitch, n.player, n.velocity]
        for n in sort_notes(notes + st.finish())
    ]
    assert got == ref["notes"]


def _settings(name: str) -> str:
    from safetensors import safe_open

    with safe_open(str(FIXTURES / f"{name}_model.safetensors"), "pt") as f:
        return f.metadata()["muscriptor"]


def test_vote_option_runs_on_tiny_model():
    model = ChunkTranscriptionModel.load_model(
        FIXTURES / "tiny_model.safetensors", "cpu"
    )
    notes = model.transcribe_notes(FIXTURES / "tiny_audio.wav", vote=True)
    assert all(n.offset > n.onset for n in notes)
    assert torch.is_tensor(model._load_wav(FIXTURES / "tiny_audio.wav"))
