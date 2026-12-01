"""ChunkTranscriptionModel: the user-facing entry point of the chunk model, with the
methods of muscriptor.TranscriptionModel (transcribe, transcribe_to_midi)."""

import io
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import julius
import torch

from muscriptor.chunk_model.decoder import (
    ChunkDecoder,
    DecodeOptions,
    Note,
    Stitcher,
    sort_notes,
)
from muscriptor.chunk_model.events import EventStream, PlayerNoteStartEvent
from muscriptor.chunk_model.midi import notes_to_midi
from muscriptor.chunk_model.model import SAMPLE_RATE, TranscriptionNetwork
from muscriptor.chunk_model.vote import GRID_SHIFTS, shifted, unshift, vote
from muscriptor.events import NoteEndEvent
from muscriptor.utils.audio import _read_non_wav_file, _read_wav_file

Audio = str | Path | tuple[torch.Tensor, int]


def load_audio(path: str | Path) -> torch.Tensor:
    """Mono float32 audio at 16 kHz [T]: the file read as muscriptor.utils.audio reads it
    (WAV by the standard library, other formats by soundfile), the channels averaged and
    resampled with julius, as the model's training and evaluation audio was."""
    if Path(path).suffix.lower() == ".wav":
        wav, sr = _read_wav_file(str(path))
    else:
        wav, sr = _read_non_wav_file(str(path))
    return _mono_16k(wav, sr)


def _mono_16k(wav: torch.Tensor, sample_rate: int) -> torch.Tensor:
    wav = wav.mean(dim=0) if wav.dim() == 2 else wav
    if sample_rate != SAMPLE_RATE:
        wav = julius.resample_frac(wav, int(sample_rate), SAMPLE_RATE)
    return wav


class ChunkTranscriptionModel:
    """Transcribes audio with the chunk model (2 s chunks, numbered players).

    Example::

        from pathlib import Path

        model = ChunkTranscriptionModel.load_model("muscriptor_chunk_weights.safetensors")
        for event in model.transcribe("audio.wav"):
            print(event)

        Path("out.mid").write_bytes(model.transcribe_to_midi("audio.wav"))
    """

    # (the server offers the instrument prompt only to models that take one)
    takes_instrument_prompt = False

    def __init__(self, net: TranscriptionNetwork, device: torch.device):
        self._net = net
        self._device = device

    @classmethod
    def load_model(
        cls,
        weights_path: str | Path,
        device: str | torch.device | None = None,
    ) -> "ChunkTranscriptionModel":
        """Load weights converted by scripts/convert_chunk_checkpoint.py. device defaults to
        CUDA if available."""
        if weights_path is None:
            raise ValueError("the chunk model needs a weights file (weights_path)")
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        device = torch.device(device)
        net = TranscriptionNetwork.load(Path(weights_path), device)
        net.requires_grad_(False)
        return cls(net, device)

    @property
    def has_velocity(self) -> bool:
        """Whether the weights can write note velocities."""
        return self._net.cfg.velocity

    def transcribe(
        self,
        audio: Audio,
        use_sampling: bool = False,
        temperature: float = 1.0,
        cfg_coef: float = 1.25,
        vote: bool = False,
        velocity: bool | None = None,
    ) -> Iterator[PlayerNoteStartEvent | NoteEndEvent]:
        """Transcribe audio into a stream of note events.

        See the README for the arguments. A single decode streams its events chunk by
        chunk (2 s of audio each): the events of a chunk are in time order and arrive
        once the chunk is decoded. With vote=True the events arrive at the end.
        """
        wav = self._load_wav(audio)
        options = self._options(use_sampling, temperature, cfg_coef, velocity)
        stream = EventStream()
        if vote:
            yield from stream.notes(self._vote(wav, options))
            return
        stitcher = self._stitcher(options)
        t0 = time.perf_counter()
        for done in ChunkDecoder(self._net, options).decode([wav]):
            for _, tokens, players in done:
                yield from stream.notes(*stitcher.chunk(tokens, players))
        yield from stream.notes(stitcher.finish())
        self._log(wav, t0)

    def transcribe_notes(
        self,
        audio: Audio,
        use_sampling: bool = False,
        temperature: float = 1.0,
        cfg_coef: float = 1.25,
        vote: bool = False,
        velocity: bool | None = None,
    ) -> list[Note]:
        """Same as `transcribe`, but returns the notes, sorted by onset."""
        wav = self._load_wav(audio)
        options = self._options(use_sampling, temperature, cfg_coef, velocity)
        if vote:
            return self._vote(wav, options)
        t0 = time.perf_counter()
        notes = self._decode([wav], options)[0]
        self._log(wav, t0)
        return notes

    def transcribe_to_midi(
        self,
        audio: Audio,
        use_sampling: bool = False,
        temperature: float = 1.0,
        cfg_coef: float = 1.25,
        vote: bool = False,
        velocity: bool | None = None,
    ) -> bytes:
        """Same as `transcribe`, but returns a MIDI file as bytes: one track per player
        (instrument name + player number), drums on channel 10."""
        notes = self.transcribe_notes(
            audio, use_sampling, temperature, cfg_coef, vote, velocity
        )
        buf = io.BytesIO()
        notes_to_midi(notes).save(file=buf)
        return buf.getvalue()

    # ------------------------------------------------------------------
    def _options(self, use_sampling, temperature, cfg_coef, velocity) -> DecodeOptions:
        if velocity and not self.has_velocity:
            raise ValueError("these weights have no velocity classes (velocity=True)")
        return DecodeOptions(
            cfg_coef=cfg_coef,
            temperature=temperature if use_sampling else 0.0,
            velocity=self.has_velocity if velocity is None else velocity,
        )

    def _stitcher(self, options: DecodeOptions) -> Stitcher:
        cfg = self._net.cfg
        step = cfg.velocity_step_db if options.velocity else None
        return Stitcher(frozenset(cfg.one_note_programs), step)

    def _decode(
        self, wavs: list[torch.Tensor], options: DecodeOptions
    ) -> list[list[Note]]:
        """Songs decoded together (one batch); their notes, sorted."""
        stitchers = [self._stitcher(options) for _ in wavs]
        notes: list[list[Note]] = [[] for _ in wavs]
        for done in ChunkDecoder(self._net, options).decode(wavs):
            for i, tokens, players in done:
                notes[i] += stitchers[i].chunk(tokens, players)[0]
        return [sort_notes(n + s.finish()) for n, s in zip(notes, stitchers)]

    def _vote(self, wav: torch.Tensor, options: DecodeOptions) -> list[Note]:
        # each grid decoded alone, as a single decode is: decoded together in one batch
        # they would take about the time of one decode, but bfloat16 rounds differently
        # in another batch shape and the notes would differ from separate decodes
        t0 = time.perf_counter()
        decodes = [self._decode([shifted(wav, s)], options)[0] for s in GRID_SHIFTS]
        notes = vote([unshift(n, s) for n, s in zip(decodes, GRID_SHIFTS)])
        self._log(wav, t0, "vote of 4 grids")
        return notes

    def _log(self, wav: torch.Tensor, t0: float, what: str = "transcribe"):
        print(
            f"[muscriptor] {what}: {time.perf_counter() - t0:.2f}s "
            f"({wav.shape[-1] / SAMPLE_RATE:.1f}s audio)",
            file=sys.stderr,
        )

    def _load_wav(self, audio: Audio) -> torch.Tensor:
        """Mono float32 waveform at 16 kHz, shape [T] (on the CPU)."""
        if isinstance(audio, (str, Path)):
            return load_audio(audio)
        wav, sample_rate = audio
        wav = wav.detach().float().cpu()
        if wav.dim() == 3:
            wav = wav.squeeze(0)
        return _mono_16k(wav, sample_rate)
