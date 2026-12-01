"""The shifted-grid vote: the song decoded on four chunk grids, a note kept when two of
the four decodes write it.

Decode g hears the song after `GRID_SHIFTS[g]` seconds of silence, so its 2 s chunk
borders fall elsewhere in the music; its notes are moved back onto the song's clock (a note
starting in the added silence is dropped). Notes of the same kind (drum or pitched) and
pitch whose onsets lie within 50 ms are one cluster (at most one note per decode); a
cluster written by at least two decodes is kept, as the note of the unshifted decode when
it has one, else of the first decode that has it. A note taken from a shifted decode gets
the instrument and player of the unshifted decode's player it shares the most clusters
with (it keeps its own when they share none).
"""

from collections import Counter, defaultdict
from dataclasses import replace

import torch

from muscriptor.chunk_model.decoder import Note, sort_notes
from muscriptor.chunk_model.model import SAMPLE_RATE

GRID_SHIFTS = (0.0, 0.5, 1.0, 1.5)
MIN_VOTES = 2
TOLERANCE = 0.05  # s


def shifted(wav: torch.Tensor, shift: float) -> torch.Tensor:
    pad = int(round(shift * SAMPLE_RATE))
    return torch.cat([wav.new_zeros(pad), wav]) if pad else wav


def unshift(notes: list[Note], shift: float) -> list[Note]:
    dt = int(round(shift * SAMPLE_RATE)) / SAMPLE_RATE
    if not dt:
        return notes
    return [
        replace(n, onset=max(n.onset - dt, 0.0), offset=max(n.offset - dt, 0.0))
        for n in notes
        if n.onset - dt >= -0.02
    ]


def vote(decodes: list[list[Note]]) -> list[Note]:
    """decodes[0]: the unshifted decode; every decode's notes in their sorted order."""
    by = defaultdict(list)
    for i, notes in enumerate(decodes):
        for n in notes:
            by[(n.is_drum, n.pitch)].append((n.onset, i, n))
    clusters = []
    for items in by.values():
        items.sort(key=lambda x: (x[0], x[1]))
        used = [False] * len(items)
        for a in range(len(items)):
            if used[a]:
                continue
            used[a] = True
            cluster = {items[a][1]: items[a][2]}
            for b in range(a + 1, len(items)):
                if items[b][0] - items[a][0] > TOLERANCE:
                    break
                if not used[b] and items[b][1] not in cluster:
                    cluster[items[b][1]] = items[b][2]
                    used[b] = True
            clusters.append(cluster)

    def player(n: Note) -> tuple:
        return n.is_drum, n.program, n.player

    # (decode, its player) -> the unshifted decode's players sharing its clusters
    shared = defaultdict(Counter)
    for cluster in clusters:
        if 0 in cluster:
            for i, n in cluster.items():
                if i:
                    shared[(i, player(n))][player(cluster[0])] += 1
    kept = []
    for cluster in clusters:
        if len(cluster) < MIN_VOTES:
            continue
        i = min(cluster)
        n = cluster[i]
        if i and shared.get((i, player(n))):
            _, program, k = shared[(i, player(n))].most_common(1)[0][0]
            n = replace(n, program=program, player=k)
        kept.append(n)
    return sort_notes(kept)
