"""Convert a training run's weights into the single weights file of the chunk model.

The training repository saves `model_step*.safetensors` next to the run's
`decode_config.json` (the token grammar, the instruments that always carry a player
number, the polyphony caps and, for velocity models, the loudness classes). This script
writes one file: the tensors under the names of
`muscriptor.chunk_model.model.TranscriptionNetwork`,
and those settings as JSON in the safetensors metadata.

    uv run python scripts/convert_chunk_checkpoint.py \\
        /path/to/run/model_step00000600.safetensors \\
        muscriptor_chunk_weights.safetensors

Only weights of the 2 s chunk model with RoPE and the compact instrument-major grammar are
accepted (the run's decode_config.json says so); anything else is refused.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from muscriptor.chunk_model.model import METADATA_KEY, ModelConfig, TranscriptionNetwork
from muscriptor.chunk_model.vocab import DRUM_PROGRAM, program_token

MODEL_SIZES = {
    "small": dict(dim=768, num_heads=12, num_layers=14),
    "medium": dict(dim=1024, num_heads=16, num_layers=24),
    "large": dict(dim=1536, num_heads=24, num_layers=48),
}
# The per-player polyphony caps of the training code, by General MIDI program, for runs
# whose decode_config.json does not record its own table: one note for singers, brass,
# reeds and pipes, 6 for guitars, 4 for basses and bowed strings, 5 for the banjo.
DEFAULT_CAPS = {
    **{p: 1 for p in (53, 56, 57, 58, 59, 60, *range(64, 80), 111)},
    **{p: 6 for p in range(24, 32)},
    **{p: 4 for p in range(32, 40)},
    105: 5,
    **{p: 4 for p in range(40, 44)},
}
# The one-note programs of runs that do not record them (compact grammar version 1).
ONE_NOTE_V1 = [52, 56, 57, 58, 60, 64, 66, 67, 68, 69, 70, 71, 72, 111]
EXPECTED = dict(
    compact_vocab=True,
    extra_tokens=8,
    token_order="instrument",
    event_order="compact",
    chunks=True,
    chunk_positions="restart",
    rope="on",
)


def player_caps(caps: dict[int, int]) -> dict[int, int]:
    """{program token: cap of one player}: the smallest cap of the token's programs."""
    out: dict[int, int] = {}
    for p, c in caps.items():
        if c > 0:
            t = program_token(int(p))
            out[t] = min(out.get(t, c), int(c))
    return dict(sorted(out.items()))


def config_of(decode_config: dict, state: dict) -> ModelConfig:
    model, ev = decode_config["model"], decode_config.get("eval", {})
    bad = {k: model.get(k) for k, v in EXPECTED.items() if model.get(k) != v}
    if int(model.get("chunk_ticks", 200)) != 200:
        bad["chunk_ticks"] = model["chunk_ticks"]
    if model.get("chunk_number_order", "written") != "written":
        bad["chunk_number_order"] = model["chunk_number_order"]
    if int(model.get("compact_version", 1)) != 1:
        bad["compact_version"] = model["compact_version"]
    if not ev.get("always_number"):
        bad["eval.always_number"] = ev.get("always_number")
    if bad:
        raise SystemExit(f"not a weights file of the 2 s RoPE chunk model: {bad}")
    # (a voice written 129 in the training data is program 53)
    numbered = {
        program_token(53 if int(g) == 129 else int(g)) for g in ev["number_groups"]
    }
    numbered.discard(DRUM_PROGRAM)
    caps = {int(k): int(v) for k, v in (ev.get("poly_caps") or DEFAULT_CAPS).items()}
    velocity = model.get("velocity")
    if velocity and (velocity.get("version"), velocity.get("classes")) != (1, 32):
        raise SystemExit(f"unknown velocity classes {velocity}")
    if bool(velocity) != ("velocity_cond" in state):
        raise SystemExit("the weights and decode_config.json disagree on velocity")
    return ModelConfig(
        **MODEL_SIZES[decode_config.get("model_size", "medium")],
        max_chunks=int(model.get("max_chunks", 9)),
        one_note_programs=sorted(
            int(t) for t in model.get("one_note_tokens", ONE_NOTE_V1)
        ),
        numbered_programs=sorted(numbered),
        player_caps=player_caps(caps),
        velocity_step_db=float(velocity["step_db"]) if velocity else None,
    )


def convert(state: dict) -> dict[str, torch.Tensor]:
    audio = "condition_provider.conditioners.self_wav."
    cond = "condition_provider.conditioners."
    if float(state["transformer.rope_scale"]) != 1.0:
        raise SystemExit("RoPE was still ramping up in these weights (rope_scale != 1)")
    out = {
        "mel.window": state[audio + "mel_spec_transform.spectrogram.window"],
        "mel.filterbank": state[audio + "mel_spec_transform.mel_scale.fb"],
        "audio_proj.weight": state[audio + "output_proj.weight"],
        "audio_proj.bias": state[audio + "output_proj.bias"],
        # the sequence start: the null dataset id and the null instrument prompt of training
        "start": torch.stack(
            [
                state[cond + "dataset_name.embed.weight"][1],
                state[cond + "instrument_group.embed.weight"][1],
            ]
        ),
    }
    for k, v in state.items():
        if k.startswith("transformer.layers."):
            out[k.removeprefix("transformer.")] = v
        elif k in ("emb.weight", "linear.weight", "out_norm.weight", "out_norm.bias"):
            out[k] = v
        elif k in ("chunk_sep", "chunk_index", "velocity_cond"):
            out[k] = v
    return {k: v.float().contiguous() for k, v in out.items()}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("weights", type=Path, help="the run's model_step*.safetensors")
    parser.add_argument("output", type=Path, help="the converted .safetensors file")
    parser.add_argument(
        "--decode-config",
        type=Path,
        default=None,
        help="the run's decode_config.json (default: next to the weights)",
    )
    args = parser.parse_args()
    dc = args.decode_config or args.weights.parent / "decode_config.json"
    if not dc.exists():
        print(f"Error: {dc} not found", file=sys.stderr)
        sys.exit(1)
    state = load_file(str(args.weights))
    cfg = config_of(json.loads(dc.read_text()), state)
    save_file(convert(state), str(args.output), metadata={METADATA_KEY: cfg.to_json()})
    # loads as the package loads it: every tensor has its place
    TranscriptionNetwork.load(args.output, torch.device("cpu"))
    print(f"Saved {args.output}: {cfg.to_json()}")


if __name__ == "__main__":
    main()
