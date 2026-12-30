"""Fine-stack coverage checks for the two 20240910 recordings. No anatomical labels."""

import numpy as np
from scipy import fft


def bounds(first_pair, size):
    """I15–17 trial search windows, exclusive upper index, including int truncation."""
    if size < 24 or len(first_pair) not in (0, 2):
        raise ValueError("Expected a complete first pair or the initial search")
    if len(first_pair) == 0:
        return 3, size - 3
    middle = np.median(first_pair)
    return int(np.clip(middle - 10, 3, size - 20)), int(np.clip(middle + 10, 20, size - 3))


def constrained(profiles):
    """Test the later Python depth bounds in isolation on four unbounded scores."""
    if profiles.ndim != 2 or profiles.shape[0] != 4 or not np.isfinite(profiles).all():
        raise ValueError("Expected four complete score vectors")
    results = []
    for i, scores in enumerate(profiles):
        lo, stop = bounds([] if i < 2 else [r[2] for r in results[:2]], len(scores))
        results.append((lo, stop, lo + int(np.argmax(scores[lo:stop]))))
    return results


def closest(keys, indices, target):
    """Return all equally near command positions, preserving ties and many-to-one joins."""
    gap = abs(np.asarray(indices) - target)
    if not len(gap) or len(keys) != len(gap) or not np.isfinite(gap).all():
        raise ValueError("Incomplete coverage")
    return [int(k) for k, d in zip(keys, gap) if d == gap.min()], float(gap.min())


class StackSearch:
    """Older Python orientation. Slide the cropped trial over each anatomical slice."""

    def __init__(self, slices, margins):
        self.shape = slices.shape[1:]
        self.fft_shape = tuple(fft.next_fast_len(n, real=True) for n in self.shape)
        self.margins = margins
        self.spectra, self.scales = [], []
        h, w = [n - 2*m for n, m in zip(self.shape, margins)]

        def sums(x):
            p = np.pad(x.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
            return p[h:, w:] - p[:-h, w:] - p[h:, :-w] + p[:-h, :-w]

        for plane in slices:
            a = plane.astype(float)
            var = sums(a*a) - sums(a)**2/(h*w)
            if np.min(var) <= 0:
                raise ValueError("No contrast in reference")
            self.spectra.append(fft.rfft2(a, s=self.fft_shape))
            self.scales.append(np.sqrt(var))

    def score(self, image):
        if image.shape != self.shape:
            raise ValueError("Incompatible template")
        y, x = self.margins
        kernel = image[y:-y, x:-x].astype(float)
        kernel -= kernel.mean()
        norm = np.linalg.norm(kernel.ravel())
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("No contrast in trial")
        spec = fft.rfft2(kernel/norm, s=self.fft_shape).conj()
        result = []
        for f, scale in zip(self.spectra, self.scales):
            a = fft.irfft2(f*spec, s=self.fft_shape)[:2*y+1, :2*x+1]/scale
            i, j = np.unravel_index(a.argmax(), a.shape)
            result.append((a[i, j], i-y, j-x))
        return np.array(result)
