"""Export one figure drawn once per frame as a looping GIF of delta frames.

Responsibilities:
  - Estimate the memory of an export and refuse one above the limit before anything is drawn
  - Draw every frame on one reused figure, report the progress and write the file through the shared export allocator
  - Fit a palette to the pixels equal in every frame and one to each frame's changed pixels, and encode only these

Design principles:
  - A pixel equal in every frame decodes alike in every frame, so colour bars, text and background never shimmer
  - Runtime and memory of the palette step are bounded whatever the frames contain
  - The view owns what a frame shows and which values its frames stand for

This module does NOT:
  - Choose colour scales, times or titles
  - Name or place export files; ``analysis_ui_notebook.write_export`` does
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import PillowWriter
from PIL import Image

from . import analysis_ui_notebook as notebook

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import IO

    from matplotlib.figure import Figure

    from . import analysis_ui_controls as ui_controls

# Owner 14.11.: tick labels sharp. One frame per time of the evaluated chain: three states over 169 frames (a 1 h step
# over 168 h) need about 1.2 GB and stay under the memory limit; 337 (0.5 h) or 673 frames (0.25 h) are refused.
DPI = 100
DEFAULT_FPS: Final = 3  # of a viewer's fps field, which is bounded to 1 to 10
MEMORY_LIMIT_BYTES = 1_500_000_000
_BYTES_PER_PIXEL = 4  # Pillow keeps RGB and RGBA frames at four bytes per pixel
# Beside the stored frames: renderer buffer 4, first or previous frame's colour keys 4, one RGB conversion with its
# raw bytes and colour keys 12, and the unchanged- or changed-pixel mask 1.
_WORKING_BYTES_PER_PIXEL = 21
_COLOUR_KEYS = 1 << 24  # every 24-bit RGB colour
_COUNT_CHUNK = 1 << 18  # colour keys counted per sort
_PALETTE_SIZE = 256
_STATIC_ENTRIES = 160  # frame 0's entries for pixels equal in every frame; its maps get the other 96
_TRANSPARENT_INDEX = 255  # unchanged pixels of a later frame; its changed pixels use the 255 entries below
_KEEP_DISPOSAL = 1  # "do not dispose": a later frame's transparent pixels show the frames before
_RESCUE_SHARE = 8  # one in eight entries goes to the colour farthest from all entries
_CANDIDATE_CAP = 1 << 16  # more distinct colours are merged into coarser RGB bins
_KMEANS_ITERATIONS = 20
_DISTANCE_BLOCK = 1 << 12  # colours per block of palette distances
_PALETTE_STEP_BYTES = (
    _COLOUR_KEYS * (4 + 1)  # pixel-count table and colour-to-index table
    + _COUNT_CHUNK * 64  # one chunk's sorted keys, mask, indices and counts
    + (1 << 18) * 6 * 8  # coarse-bin sums, their occupancy and one bin count at four values per channel
    + _CANDIDATE_CAP * 16 * 8  # candidate colours, counts, labels, distances and their temporaries
    + _DISTANCE_BLOCK * _PALETTE_SIZE * 8 * 3  # one block of distances, its channel difference and square
    + (1 << 16) * 8 * 8  # one blue plane: its counts, keys, colours and per-plane bin weights
)
_PROGRESS_STEP = 10


def _peak_bytes(frame_count: int, frame_pixels: int) -> int:
    """Return an upper bound of one GIF export's memory: stored and working frames plus the bounded palette step."""
    return (frame_count * _BYTES_PER_PIXEL + _WORKING_BYTES_PER_PIXEL) * frame_pixels + _PALETTE_STEP_BYTES


def _rgb_keys(frame: Image.Image) -> np.ndarray:
    """Return the 24-bit RGB key (red + 256 green + 65536 blue) of every pixel of one frame in row-major order."""
    rgb = frame if frame.mode == "RGB" else frame.convert("RGB")
    return np.frombuffer(rgb.tobytes("raw", "RGBX"), dtype="<u4") & 0xFFFFFF


def _key_colours(keys: np.ndarray) -> np.ndarray:
    """Return the RGB rows of 24-bit colour keys as floats."""
    return np.stack([(keys >> shift) & 0xFF for shift in (0, 8, 16)], axis=1).astype(np.float64)


def _squared_distances(colours: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """Return the squared RGB distance of every colour to one centre."""
    return ((colours - centre) ** 2).sum(axis=1)


def _nearest_entries(colours: np.ndarray, entries: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the nearest entry and its squared distance for every colour, in blocks of bounded size (exact for integers)."""
    labels = np.empty(len(colours), dtype=np.intp)
    distances = np.empty(len(colours))
    for start in range(0, len(colours), _DISTANCE_BLOCK):
        block = colours[start : start + _DISTANCE_BLOCK]
        squared = np.zeros((len(block), len(entries)))
        for channel in range(3):
            squared += np.subtract.outer(block[:, channel], entries[:, channel]) ** 2
        labels[start : start + len(block)] = squared.argmin(axis=1)
        distances[start : start + len(block)] = squared.min(axis=1)
    return labels, distances


def _count_colours(counts: np.ndarray, keys: np.ndarray) -> None:
    """Add the exact pixel count of every 24-bit colour key to ``counts``; chunks bound the sorting memory whatever the colours."""
    for start in range(0, keys.size, _COUNT_CHUNK):
        colours, chunk_counts = np.unique(keys[start : start + _COUNT_CHUNK], return_counts=True)
        counts[colours] += chunk_counts.astype(np.uint32)


def _candidates(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Return candidate colours and their pixel counts: the distinct colours, or above the cap coarser RGB bins.

    A bin (4 or, if still too many, 8 values per channel) carries the summed counts and the count-weighted mean
    colour of its members, so runtime and memory stay bounded whatever the frames contain.
    """
    if np.count_nonzero(counts) <= _CANDIDATE_CAP:
        keys = np.flatnonzero(counts)
        return _key_colours(keys), counts[keys].astype(np.float64)
    shift = 2 if np.count_nonzero(counts.reshape(64, 4, 64, 4, 64, 4).any(axis=(1, 3, 5))) <= _CANDIDATE_CAP else 3
    side = 256 >> shift
    green, red = np.divmod(np.arange(1 << 16), 256)
    plane_bins = (green >> shift) * side + (red >> shift)
    sums = np.zeros((side**3, 4))  # pixels and red, green, blue sums per bin
    for blue, plane in enumerate(counts.reshape(256, 1 << 16)):
        pixels = plane.astype(np.float64)
        start = (blue >> shift) * side * side
        for column, weights in enumerate((pixels, pixels * red, pixels * green, pixels * blue)):
            sums[start : start + side * side, column] += np.bincount(plane_bins, weights=weights, minlength=side * side)
    occupied = sums[:, 0] > 0
    return sums[occupied, 1:] / sums[occupied, :1], sums[occupied, 0]


def _palette_entries(colours: np.ndarray, weights: np.ndarray, fixed: np.ndarray, size: int) -> np.ndarray:
    """
    Return the ``fixed`` entries followed by at most ``size - len(fixed)`` entries for weighted candidate colours.

    Without fixed entries the heaviest candidate (the background) becomes one, exact. When the free entries hold every
    candidate no fixed entry matches, all are kept exactly. Otherwise weighted Lloyd k-means places all free entries
    but the rescue share where the weight is, while the fixed entries stay; it starts from a deterministic
    farthest-point traversal that weights each squared distance with the candidate's weight and stops after a fixed
    number of iterations. Each rescue entry then goes to the candidate farthest from all entries, so a rare colour
    never maps to another hue.
    """
    if len(colours) == 0:
        return fixed
    if len(fixed) == 0:
        fixed = colours[[int(np.argmax(weights))]].round()
    free = size - len(fixed)
    distance = _nearest_entries(colours, fixed)[1]
    if np.count_nonzero(distance) <= free:
        return np.vstack((fixed, colours[distance > 0].round()))
    rescue = free // _RESCUE_SHARE
    chosen: list[int] = []
    while len(chosen) < free - rescue:
        chosen.append(int(np.argmax(weights * distance)))
        distance = np.minimum(distance, _squared_distances(colours, colours[chosen[-1]]))
    centres = np.vstack((fixed, colours[chosen]))
    movable = np.arange(len(centres)) >= len(fixed)
    for _iteration in range(_KMEANS_ITERATIONS):
        labels = _nearest_entries(colours, centres)[0]
        mass = np.bincount(labels, weights=weights, minlength=len(centres))
        moved = movable & (mass > 0)
        updated = centres.copy()
        for channel in range(3):
            sums = np.bincount(labels, weights=weights * colours[:, channel], minlength=len(centres))
            updated[moved, channel] = sums[moved] / mass[moved]
        if np.array_equal(updated, centres):
            break
        centres = updated
    entries = centres.round()
    residual = _nearest_entries(colours, entries)[1]
    for _rescue in range(rescue):
        farthest = int(np.argmax(residual))
        if residual[farthest] == 0.0:
            break
        entries = np.vstack((entries, colours[farthest].round()))
        residual = np.minimum(residual, _squared_distances(colours, entries[-1]))
    return entries


def _colour_candidates(keys: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the candidate colours of the colour keys and their pixel counts; ``counts`` is a reused scratch table."""
    counts.fill(0)
    _count_colours(counts, keys)
    return _candidates(counts)


def _nearest_indices(keys: np.ndarray, entries: np.ndarray, counts: np.ndarray, table: np.ndarray) -> np.ndarray:
    """Return each colour key's nearest-entry index; ``counts`` and ``table`` are reused scratch tables over all colours."""
    counts.fill(0)
    _count_colours(counts, keys)
    for blue, plane in enumerate(counts.reshape(256, 1 << 16)):  # one blue plane at a time bounds the memory
        present = np.flatnonzero(plane) + (blue << 16)
        if present.size:
            table[present] = _nearest_entries(_key_colours(present), entries)[0]
    return table[keys]


def _index_frames(frames: list[Image.Image]) -> None:
    """
    Replace every frame in place by palette indices for an animation of delta frames, without dithering.

    Frame 0 is complete. Its first entries are fitted to the pixels equal in every frame (colour bars, text,
    background), weighted with the square root of their pixel counts so that thin bars get entries beside the
    large background; the remaining entries are fitted, pixel-weighted, to its other pixels (the maps at t = 0),
    and each pixel takes its nearest entry. Each later frame encodes only the pixels whose RGB differs from the
    previous frame, with up to 255 pixel-weighted entries fitted to those pixels; every other pixel takes the
    transparent index 255. Written with disposal 1 ("do not dispose"), an unchanged pixel keeps its earlier decode:
    colour bars, text and background decode alike in every frame, and changing maps get a nearly full palette in
    every later frame. Frame 0 redraws every pixel when the animation loops.
    """
    counts = np.zeros(_COLOUR_KEYS, dtype=np.uint32)
    table = np.zeros(_COLOUR_KEYS, dtype=np.uint8)
    previous = _rgb_keys(frames[0])
    static = np.ones(previous.size, dtype=bool)
    for frame in frames[1:]:
        static &= _rgb_keys(frame) == previous
    colours, pixels = _colour_candidates(previous[static], counts)
    shared = _PALETTE_SIZE if static.all() else _STATIC_ENTRIES
    entries = _palette_entries(colours, np.sqrt(pixels), np.empty((0, 3)), shared)
    colours, pixels = _colour_candidates(previous[~static], counts)
    entries = _palette_entries(colours, pixels, entries, _PALETTE_SIZE)
    del static, colours, pixels
    first = Image.fromarray(_nearest_indices(previous, entries, counts, table).reshape(frames[0].height, frames[0].width))
    first.putpalette(entries.astype(np.uint8).tobytes())
    frames[0] = first  # the original is released once indexed
    for index in range(1, len(frames)):
        frame = frames[index]
        keys = _rgb_keys(frame)
        changed = keys != previous
        selected = keys[changed]
        colours, pixels = _colour_candidates(selected, counts)
        entries = _palette_entries(colours, pixels, np.empty((0, 3)), _TRANSPARENT_INDEX)
        indices = np.full(keys.size, _TRANSPARENT_INDEX, dtype=np.uint8)
        indices[changed] = _nearest_indices(selected, entries, counts, table)
        del changed, selected
        indexed = Image.fromarray(indices.reshape(frame.height, frame.width))
        indexed.putpalette(np.vstack((entries, np.zeros((_PALETTE_SIZE - len(entries), 3)))).astype(np.uint8).tobytes())
        indexed.info["transparency"] = _TRANSPARENT_INDEX
        frames[index] = indexed
        previous = keys


class HandleGifWriter(PillowWriter):
    """Collect frames like PillowWriter, then write a GIF of delta frames through one already open handle."""

    _frames: list[Image.Image]

    def __init__(self, handle: IO[bytes], fps: int) -> None:
        """Write to ``handle`` at ``fps`` frames per second."""
        super().__init__(fps=fps)
        self._handle = handle

    def finish(self) -> None:
        """Write the collected frames as one looping GIF without reopening the reserved path."""
        # One palette over all frames leaves colours shown in a few frames too few entries, and a palette shared by
        # unchanged and changing pixels steps the colour bars; delta frames give each frame's changes their own palette.
        _index_frames(self._frames)
        # Another process could replace the reserved path after its exclusive creation; the open handle stays the reserved file.
        # optimize=False keeps each palette and transparent index as they are; frames after the first carry their palette
        # as a local colour table, and Pillow crops each to where it differs from the frame before.
        self._frames[0].save(
            self._handle,
            format="GIF",
            save_all=True,
            append_images=self._frames[1:],
            duration=int(1000 / self.fps),
            loop=0,
            disposal=_KEEP_DISPOSAL,
            optimize=False,
        )


def export_gif(
    status: ui_controls.StatusLine,
    *,
    stem: str,
    times: Sequence[float],
    size_in: tuple[float, float],
    prepare: Callable[[], tuple[Figure, Callable[[float], object]]],
    fps: int,
    progress_label: str,
    advice: str,
) -> None:
    """
    Export one frame per entry of ``times`` as a looping GIF, or refuse it when its frames would exceed the memory limit.

    Parameters
    ----------
    status : analysis_ui_controls.StatusLine
        Line that shows the refusal with ``advice``, the progress after ``progress_label`` and the outcome.
    stem : str
        File stem, which the shared export allocator completes.
    times : Sequence[float]
        Value each frame is drawn for, in order.
    size_in : tuple[float, float]
        Width and height of the figure in inches.
    prepare : Callable[[], tuple[Figure, Callable[[float], object]]]
        Returns the figure of that size and the function that draws one time on it; called after the admission, so a failure
        in it is reported like one of a frame.
    fps : int
        Frames per second.
    progress_label, advice : str
        Texts of the status line.

    """
    frame_bytes = _peak_bytes(len(times), round(size_in[0] * DPI) * round(size_in[1] * DPI))
    if frame_bytes > MEMORY_LIMIT_BYTES:
        status.set(
            f"[GIF] Refused: {len(times)} frames need about {frame_bytes / 1e9:.1f} GB (limit {MEMORY_LIMIT_BYTES / 1e9:.1f} GB). {advice}", "warning"
        )
        return

    def write(handle: IO[bytes]) -> None:
        figure, draw = prepare()
        try:
            # The writer keeps its frames in memory; the setup path only names the reserved file's folder.
            with HandleGifWriter(handle, fps).saving(figure, str(Path(handle.name)), DPI) as writer:
                for done, time in enumerate(times, start=1):
                    draw(time)
                    writer.grab_frame()
                    if done % _PROGRESS_STEP == 0 and done < len(times):
                        status.progress(f"[GIF] {progress_label}, frame", done, len(times))
        finally:
            plt.close(figure)

    notebook.write_export(status, stem=stem, suffix=".gif", write=write)
