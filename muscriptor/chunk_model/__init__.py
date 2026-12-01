"""The chunk model: a song transcribed 2 s at a time, each chunk with up to 8 earlier
chunks as context, one block of notes per player (numbered players of an instrument),
optionally note velocities. See the README ("The chunk model")."""

from muscriptor.chunk_model.decoder import Note
from muscriptor.chunk_model.events import PlayerNoteStartEvent
from muscriptor.chunk_model.transcriber import ChunkTranscriptionModel

__all__ = ["ChunkTranscriptionModel", "Note", "PlayerNoteStartEvent"]
