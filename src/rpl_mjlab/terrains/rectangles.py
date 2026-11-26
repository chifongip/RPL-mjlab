"""Merge neighboring, same-height grid cells into rectangles."""

from itertools import groupby


def flat_rectangles(cells):
    """Yield lower and upper grid corners with the height at both."""
    runs = []
    for (z, x), row in groupby(
        sorted((z, x, y) for x, y, z in cells), lambda cell: cell[:2]
    ):
        columns = [cell[2] for cell in row]
        for _, run in groupby(enumerate(columns), lambda item: item[1] - item[0]):
            adjacent = [item[1] for item in run]
            runs.append((z, adjacent[0], adjacent[-1] + 1, x))
    for (z, y0, y1), rows in groupby(sorted(runs), lambda run: run[:3]):
        columns = [run[3] for run in rows]
        for _, run in groupby(enumerate(columns), lambda item: item[1] - item[0]):
            adjacent = [item[1] for item in run]
            yield (adjacent[0], y0, z), (adjacent[-1] + 1, y1, z)
