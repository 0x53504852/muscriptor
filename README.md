# muscriptor

Audio-to-MIDI transcription using a transformer language model.

## Installation

```bash
pip install -e .
```

## Usage

```python
from pathlib import Path
from muscriptor import TranscriptionModel

model = TranscriptionModel.load_model("muscriptor_weights.safetensors")

# Stream events as they're transcribed
for event in model.transcribe("audio.wav"):
    print(event)

# Or get a MIDI file directly
midi_bytes = model.transcribe_to_midi("audio.wav")
Path("out.mid").write_bytes(midi_bytes)
```

```python
from dataclasses import dataclass
from typing import Generator


@dataclass
class NoteStartEvent:
    pitch: int
    # Start of the note in seconds, from the beginning of the audio.
    start_time: float
    # A unique index for this note, used to match the corresponding
    # NoteEndEvent.
    index: int
    instrument: str


@dataclass
class NoteEndEvent:
    end_time: float
    # The NoteStartEvent this end matches. Convenient for consumers —
    # when serializing (e.g. to JSON) drop this field and rely on
    # `start_event_index` to refer back to the start by id.
    start_event: NoteStartEvent

    @property
    def start_event_index(self) -> int:
        return self.start_event.index


class TranscriptionModel:
    ...
    def transcribe(
            self,
            audio: str | Path | tuple[torch.Tensor, int],
            use_sampling: bool = False,
            temperature: float = 1.0,
            cfg_coef: float = 2.0,
            instrument_group: str | None = None,
            dataset_name: str | None = None,
            batch_size: int | None = None,
            no_eos_is_ok: bool = False,
        ) -> Generator[NoteStartEvent | NoteEndEvent, None, None]:
        """Transcribe audio into a stream of note events.

        Args:
            audio: Path to an audio file, or a tuple `(tensor, sample_rate)`
                with a float tensor of shape [T] or [1, T] at `sample_rate`
                Hz. The tuple form is useful when the audio is already
                loaded in memory.
            use_sampling: Use temperature sampling instead of greedy decoding.
            temperature: Sampling temperature (only used when use_sampling=True).
            cfg_coef: Classifier-free guidance coefficient.
            instrument_group: Optional instrument group conditioning string.
            dataset_name: Optional dataset name conditioning string.
            batch_size: Number of 5-second chunks processed per forward
                pass. `None` (default) picks a value based on the device:
                1 on CPU, 4 on GPU. Use `batch_size=1` for the lowest
                streaming latency — larger batches process several chunks
                together, so events belonging to later chunks of a batch
                won't arrive until the whole batch finishes. Within a
                batch, events are always yielded in temporal order; all
                events from chunk N are emitted before any event from
                chunk N+1.
            no_eos_is_ok: If True, a chunk that doesn't emit EOS within
                the generation budget produces a warning instead of raising.

        Returns:
            Generator of NoteStartEvent and NoteEndEvent objects. Every
            NoteStartEvent is guaranteed to be followed by exactly one
            matching NoteEndEvent later in the stream (with the same
            `index`). Drum hits appear as a NoteStartEvent immediately
            followed by its matching NoteEndEvent at the same start time
            plus a tiny duration. Note: this tokenizer does not preserve
            velocity (loudness) — only onset/offset timing, pitch, and
            instrument are recovered.
        """

    def transcribe_to_midi(
            self,
            audio: str | Path | tuple[torch.Tensor, int],
            use_sampling: bool = False,
            temperature: float = 1.0,
            cfg_coef: float = 2.0,
            instrument_group: str | None = None,
            dataset_name: str | None = None,
            batch_size: int | None = None,
            no_eos_is_ok: bool = False,
        ) -> bytes:
        """Same as `transcribe`, but returns a MIDI file as bytes instead
        of a generator of events. Useful when you want to save the MIDI
        to disk or send it over a network without going through the
        event stream.
        """
```


## CLI

```bash
muscriptor transcribe audio.wav -o out.mid
```

## Web UI

A browser client is included under `web/`. The FastAPI server serves both
the UI and a POST `/transcribe` endpoint that streams `NoteStart`/`NoteEnd`
events back as Server-Sent Events. The UI accepts a WAV via drag-and-drop,
renders a live piano roll while events arrive, auto-plays once enough notes
are available, and crossfades between the original WAV and the synthesized
MIDI playback.

### One-time setup

```bash
uv sync
cd web && npm install && npm run build && cd ..
```

`npm run build` is required once — the FastAPI server auto-mounts
`web/dist/` if it exists.

### Run

```bash
uv run muscriptor serve \
    --model ./muscriptor_weights_8f59580c_750.safetensors \
    --device cuda \
    --host 0.0.0.0 \
    --port 8000
```

Then open <http://127.0.0.1:8000/> (or the LAN address of the host) and drop
a WAV onto the page.

- Drop `--device cuda` if running CPU-only.
- `--host 0.0.0.0` makes it reachable on the LAN; the default `127.0.0.1`
  is local-only.
- The first transcription downloads ~5 MB of General-MIDI soundfonts and
  TR-808 drum samples from `gleitz.github.io` and `smpldsnds.github.io`
  (cached by the browser thereafter), so working outbound HTTPS is
  required on the first run.

## The chunk model

The package runs two models. Everything above is the **window model**
(`TranscriptionModel`, 5 s windows, optional instrument prompt), and it stays the default
everywhere: nothing changes for a user who does not ask for the other one. The **chunk
model** (`ChunkTranscriptionModel`) listens to a song 2 seconds at a time and writes, for
each 2 s chunk, the notes of every instrument it hears, one block per *player*: two
guitars, a lead and a backing singer or four string players are separate numbered players
of their instrument. Every chunk is decoded with up to eight earlier chunks (their audio and
the notes written for them) as context, so instruments and player numbers stay consistent
over the song. It takes no instrument prompt.

### Weights

Its weights are one `.safetensors` file. Weights saved by the training repository
(`model_step*.safetensors` next to their `decode_config.json`) are converted once:

```bash
uv run python scripts/convert_chunk_checkpoint.py /path/to/run/model_step00000600.safetensors muscriptor_chunk_weights.safetensors
```

### Choosing the model

```python
from muscriptor import ChunkTranscriptionModel

model = ChunkTranscriptionModel.load_model("muscriptor_chunk_weights.safetensors")
for event in model.transcribe("audio.wav"):  # PlayerNoteStartEvent / NoteEndEvent
    print(event)
notes = model.transcribe_notes("audio.wav")  # muscriptor.chunk_model.Note
Path("out.mid").write_bytes(model.transcribe_to_midi("audio.wav"))
```

```bash
muscriptor transcribe audio.wav --model-type chunk -m muscriptor_chunk_weights.safetensors -o out.mid
muscriptor transcribe audio.wav --model-type chunk -m muscriptor_chunk_weights.safetensors -o out.mid --vote
muscriptor serve --model-type chunk -m muscriptor_chunk_weights.safetensors --device cuda
```

`--model-type` is `window` (the default) or `chunk`; the chunk model always needs `--model`
(no weights are downloaded for it). The server runs the model it was started with, on the
same endpoints: with the chunk model, `GET /instruments` lists no instrument and
`POST /transcribe` refuses an instrument prompt (400); its events carry the player number
and the velocity. The web app works unchanged with either server (its instrument list is
then empty).

Arguments of `transcribe`, `transcribe_notes` and `transcribe_to_midi` (CLI options in
brackets):

- `cfg_coef` (`--cfg-coef`, default 1.25 for this model): classifier-free guidance; every
  chunk is decoded with and without its audio, the logits are
  `uncond + cfg_coef * (cond - uncond)`.
- `vote` (`--vote`, default False): the shifted-grid vote, below.
- `velocity` (`--velocity/--no-velocity`, default: on when the weights can): note
  velocities, below.
- `use_sampling`, `temperature` (`--sampling`, `--temperature`): sample instead of the
  greedy decoding the model was evaluated with.

The window model's `instrument_group`, `dataset_name`, `batch_size` and `no_eos_is_ok`
(`--instruments`, `--batch-size`, `--no-eos-is-ok`) have no meaning here and are refused
with `--model-type chunk`; `--vote` and `--velocity` are refused with the window model.
Audio goes through the same readers as the window model's (WAV by the standard library,
other formats by `soundfile`), then is resampled to 16 kHz with julius, as the chunk
model's training and evaluation audio was.

### Output

```python
@dataclass
class Note:  # muscriptor.chunk_model.Note (transcribe_notes)
    is_drum: bool
    program: int  # the instrument's program token (General MIDI program; 128 = drums)
    onset: float  # seconds
    offset: float  # seconds (drum hits last 10 ms)
    pitch: int  # MIDI pitch (drums: the General MIDI drum key)
    player: int = 0  # 1, 2, ... among the song's players of this instrument; 0 for drums
    velocity: int | None = None  # MIDI velocity, with velocity on


@dataclass
class PlayerNoteStartEvent(NoteStartEvent):  # transcribe
    player: int = 0
    velocity: int | None = None
```

Instruments are the window model's 36 MT3 instrument groups (a note is reported with the
first General MIDI program of its group, `instrument` with the group's name) plus single
programs. The numbered instruments (most pitched instruments; the list travels with the
weights) always carry a player number. A player of a one-note instrument (voice, brass,
reeds, pipes) plays one note at a time, and polyphonic players are capped (six notes for a
guitar player, four for a bass or a bowed-string player, ...).

`transcribe` yields every start event before its matching `NoteEndEvent`; the events of a
2 s chunk arrive, in time order, once the chunk is decoded. The MIDI file
(`transcribe_to_midi`, type 1) has one track per player, named after the instrument and the
player number ("acoustic_guitar 2"), drums on channel 10.

### The shifted-grid vote

`vote=True` decodes the song four times, on chunk grids shifted by 0, 0.5, 1 and 1.5 s
(the song preceded by that much silence, the notes moved back), and keeps a note when at
least two of the four decodes write it (same pitch, onsets within 50 ms), with the
unshifted decode's instrument and player numbering. In the model's evaluation it raised
the note-onset F1 by 0.1 to 3.5 points depending on the test set (band songs 0.683 →
0.695, URMP 0.862 → 0.897, Bach10 0.893 → 0.913). It costs four decodes, one after the
other (each grid is decoded alone, as a single decode is, so that the vote gives the same
notes as the training repository's decoder; decoding the four grids in one batch would
take about the time of one decode, but bfloat16 rounds differently in another batch shape
and the notes would differ slightly). The events then arrive at the end.

### Velocity

Weights trained with velocity classes (`model.has_velocity`) write a loudness class with
every onset when `velocity` is on (the default for such weights): `Note.velocity` and the
MIDI velocities follow. The classes are 32 levels 1.5 dB apart; a note gets the MIDI
velocity of its class's centre, and a chord shares one velocity. A note whose onset was
not written (held at the start of a chunk that was decoded again without context, rare)
has none. With velocity off, or with weights without the classes, notes have no velocity
and the MIDI file uses velocity 100.

### Limits

- Decoding is sequential over the chunks (each needs the previous ones), about real time
  on one H100 (measured: 149 to 164 s for 2.7 and 5.6-minute band songs, 138 s for a
  3.6-minute pop song, 115 s for a 3.2-minute piano piece; peak GPU memory 3.5 GB). Long
  recordings take a long time on a CPU.
- Results depend on how songs are batched: on a GPU the network runs in bfloat16, and a
  greedy decode that flips one close choice continues differently, chunk after chunk. A
  song decoded by this package equals the training repository's decode of the same song
  decoded alone. In the model's evaluation (batches of up to 16 songs), two dense band
  songs agreed with their decode alone on 86 % and 89 % of the note onsets (F1), seven
  other songs (piano, pop, guitar, strings, choir, MIDI renders) on 95 to 100 %.
- Times are on a 10 ms grid. Drums are hits without duration.
- Player numbers are consistent within a song, not across songs, and an instrument has at
  most 8 players.
- The model was evaluated on MP3s decoded by ffmpeg; `soundfile` (libsndfile) decodes them
  here, which can differ by a few samples.
- Not offered for this model: the instrument prompt and `list-instruments`, the weights
  download (no published weights yet).

### Tests

`tests/test_chunk_reference.py` checks the decoder token for token against the training
repository's decoder, on a tiny random-weight model of the same architecture
(`tests/chunk_fixtures/`, made with the training repository's code). The tests marked
`integration` in `tests/test_chunk_integration.py` need the real weights: set
`MUSCRIPTOR_CHUNK_WEIGHTS` to the converted weights file (and, to compare with a decode of
the training repository, `MUSCRIPTOR_REFERENCE_AUDIO` and `MUSCRIPTOR_REFERENCE_CSV`).
