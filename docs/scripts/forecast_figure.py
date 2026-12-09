"""Render the README forecast figure from a real aberrant run.

The series is ``realKnownCause/ec2_request_latency_system_failure`` from the
Numenta Anomaly Benchmark (Lavin and Ahmad, 2015): two weeks of readings from
a server in Amazon's US East data centre, one every five minutes, 4,032 in
all. The benchmark labels three windows in it. The last one is the complete
system failure that ends the series, caused by a documented failure of AWS API
servers.

``ResidualDetector`` wraps ``HoltWinters`` with a daily season and default
settings. Each reading is scored by how far it misses the forecast issued one
step earlier, in units of the forecast's spread, and only then learned. The
detector starts with no history and never sees a label.

The figure draws the scores from the moment the forecaster is ready. The three
highest peaks from then on fall in the three labelled windows, one in each,
and the script fails if they do not. Above the scores, three panels zoom in on
the hours around each peak: the readings, and the forecast band, two
spreads either side of the forecast that each reading was scored against.

Requires matplotlib, which is not an aberrant dependency::

    pip install aberrant matplotlib
    python docs/scripts/forecast_figure.py

Downloads the series from the benchmark's repository (about 120 kB, checksum
verified) and writes ``docs/img/forecast-light.svg`` and
``docs/img/forecast-dark.svg``.
"""

import csv
import hashlib
import io
import urllib.request
from datetime import datetime
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
from figure_style import THEMES, envelope, heading, save, use_theme

from aberrant.forecast import HoltWinters, ResidualDetector

DATA_URL = (
    "https://raw.githubusercontent.com/numenta/NAB/v1.1/"
    "data/realKnownCause/ec2_request_latency_system_failure.csv"
)
DATA_SHA256 = "98378580aa80157e057c61d59d81daddccc6c65a2c0c800e3f01f603b8215c3f"
PER_DAY = 288  # one reading every five minutes
BAND = 2.0  # forecast spreads drawn either side of the forecast
ZOOM = 36  # readings drawn on each side of a peak, three hours
SCORE_CEILING = 1.15  # top of the score axis; the highest score is drawn at 1
# The benchmark's windows (labels/combined_windows.json), named by date; the
# last is the failure that its description of the series (data/README.md) names.
LABELLED = {
    "Mar 14": ("2014-03-14 03:31", "2014-03-14 14:41"),
    "Mar 18": ("2014-03-18 17:06", "2014-03-19 04:16"),
    "System failure": ("2014-03-20 21:26", "2014-03-21 03:41"),
}


class Run(NamedTuple):
    """Each reading's score, the forecast it was scored against and its spread."""

    scores: np.ndarray
    forecast: np.ndarray
    spread: np.ndarray
    start: int


def load_series() -> tuple[list[datetime], np.ndarray]:
    """Download the series, verify it and return its times and readings."""
    with urllib.request.urlopen(DATA_URL, timeout=60) as response:
        payload = response.read()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != DATA_SHA256:
        raise RuntimeError(f"unexpected checksum {digest} for {DATA_URL}")
    rows = list(csv.DictReader(io.StringIO(payload.decode())))
    times = [datetime.strptime(row["timestamp"], "%Y-%m-%d %H:%M:%S") for row in rows]
    return times, np.array([float(row["value"]) for row in rows])


def score_series(values: np.ndarray) -> Run:
    """Score every reading against the forecast issued before it arrived."""
    detector = ResidualDetector(HoltWinters(season_length=PER_DAY), target="latency")
    scores = np.zeros(len(values))
    forecast = np.full(len(values), np.nan)
    spread = np.full(len(values), np.nan)
    start = None
    for index, value in enumerate(values):
        event = {"latency": float(value)}
        if start is None and detector.readiness.ready:
            start = index
        issued = detector.forecast_for(event)
        if issued is not None and issued.scale is not None:
            forecast[index] = issued.mean[0]
            spread[index] = issued.scale[0]
        scores[index] = detector.score_one(event)
        detector.learn_one(event)
    if start is None:
        raise RuntimeError("the forecaster never became ready")
    return Run(scores, forecast, spread, start)


def highest_peaks(run: Run, count: int) -> list[int]:
    """Return the highest scores that the figure draws, one per day."""
    peaks: list[int] = []
    for index in np.argsort(run.scores)[::-1]:
        apart = all(abs(index - peak) > PER_DAY for peak in peaks)
        if index >= run.start and apart:
            peaks.append(int(index))
        if len(peaks) == count:
            break
    return peaks


def name_peaks(times: list[datetime], peaks: list[int]) -> dict[str, int]:
    """Match each peak to the labelled window that holds it, or fail."""
    named = {}
    for name, (start, stop) in LABELLED.items():
        first = datetime.strptime(start, "%Y-%m-%d %H:%M")
        last = datetime.strptime(stop, "%Y-%m-%d %H:%M")
        inside = [peak for peak in peaks if first <= times[peak] <= last]
        if len(inside) != 1:
            raise RuntimeError(f"{len(inside)} of the highest peaks fall on {name}")
        named[name] = inside[0]
    return named


def day_ticks(times: list[datetime]) -> tuple[list[int], list[str]]:
    """Return the first reading of every other day and a label for it."""
    days = sorted({time.date() for time in times})[1::2]
    positions = [
        next(index for index, time in enumerate(times) if time.date() == day)
        for day in days
    ]
    return positions, [times[index].strftime("%b %-d") for index in positions]


def draw_zoom(
    ax: plt.Axes,
    colors: dict[str, str],
    values: np.ndarray,
    run: Run,
    peak: int,
) -> None:
    """Draw the readings around one peak inside their forecast band."""
    xs = np.arange(max(peak - ZOOM, 0), min(peak + ZOOM + 1, len(values)))
    ax.fill_between(
        xs,
        run.forecast[xs] - BAND * run.spread[xs],
        run.forecast[xs] + BAND * run.spread[xs],
        color=colors["zoom"],
        linewidth=0,
    )
    ax.plot(xs, values[xs], color=colors["line"], linewidth=0.9)
    ax.scatter(
        [peak], [values[peak]], s=30, color=colors["accent"], zorder=3, linewidth=0
    )
    ax.set_xlim(peak - ZOOM, min(peak + ZOOM, len(values) - 1))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines["bottom"].set_visible(False)


def draw_scores(
    ax: plt.Axes, colors: dict[str, str], run: Run, named: dict[str, int]
) -> None:
    """Draw the scores, mark their highest peaks and shade the zoomed hours."""
    scaled = run.scores / run.scores[run.start :].max()
    xs, ys = envelope(scaled[run.start :])
    ax.plot(xs + run.start, ys, color=colors["score"], linewidth=0.8)
    for peak in named.values():
        ax.axvspan(peak - ZOOM, peak + ZOOM, color=colors["zoom"], linewidth=0)
        ax.scatter(
            [peak], [scaled[peak]], s=30, color=colors["accent"], zorder=3, linewidth=0
        )
    ax.set_xlim(0, len(scaled))
    ax.set_ylim(0, SCORE_CEILING)
    ax.set_yticks([])


def render(
    times: list[datetime],
    values: np.ndarray,
    run: Run,
    named: dict[str, int],
    theme: str,
) -> None:
    """Write one themed SVG with a transparent background."""
    colors = use_theme(theme)
    fig = plt.figure(figsize=(9.6, 4.6))
    grid = fig.add_gridspec(
        3, len(named), height_ratios=[0.02, 1, 1.2], hspace=0.65, wspace=0.12
    )
    title_ax = fig.add_subplot(grid[0, :])
    title_ax.axis("off")
    heading(
        title_ax,
        colors,
        "The hours around each peak",
        "shaded: the forecast, two spreads either side",
        "muted",
    )
    for column, (name, peak) in enumerate(named.items()):
        zoom_ax = fig.add_subplot(grid[1, column])
        draw_zoom(zoom_ax, colors, values, run, peak)
        zoom_ax.set_title(name, loc="left", fontsize=10, pad=3)
    score_ax = fig.add_subplot(grid[2, :])
    draw_scores(score_ax, colors, run, named)
    heading(
        score_ax,
        colors,
        "HoltWinters forecast residual",
        "how far each reading misses its forecast",
        "muted",
    )
    score_ax.set_xticks(*day_ticks(times))
    save(fig, "forecast", theme)


def main() -> None:
    times, values = load_series()
    run = score_series(values)
    named = name_peaks(times, highest_peaks(run, len(LABELLED)))
    for theme in THEMES:
        render(times, values, run, named, theme)
    print(f"scores drawn from {times[run.start]:%Y-%m-%d %H:%M}")
    for name, peak in named.items():
        print(f"{name}: {times[peak]:%Y-%m-%d %H:%M}, score {run.scores[peak]:.2f}")


if __name__ == "__main__":
    main()
