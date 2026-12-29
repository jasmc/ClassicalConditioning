"""Image-based checks of plane visits, independent of stimulus or protocol labels."""

import numpy as np
from scipy import fft, ndimage


def match_depth(images, stack, *, radius=12, chunk=4, fine=0.7, coarse=3.2):
    """Score each image against all stack slices, allowing bounded XY shifts.

    Inputs are (image, y, x), already binned on the same grid. Return the
    peak normalized correlation and its (dy, dx) per image and slice.
    A taper limits effects of circular FFT boundaries. Inspect maxima on
    the boundary of the depth or translation search separately.
    """
    images, stack = map(np.asarray, (images, stack))
    if (images.ndim != 3 or stack.ndim != 3 or not len(stack)
            or images.shape[1:] != stack.shape[1:]):
        raise ValueError("Expected image and stack batches on the same XY grid")
    h, w = images.shape[1:]
    if radius < 0 or 2 * radius >= min(h, w) or chunk < 1 or not 0 < fine < coarse:
        raise ValueError("Invalid spatial filter or shift search")
    taper = np.ones((h, w), dtype=np.float32)
    if radius:
        ramp = np.linspace(0, 1, radius, endpoint=False)
        taper[:radius] *= ramp[:, None]
        taper[-radius:] *= ramp[::-1, None]
        taper[:, :radius] *= ramp
        taper[:, -radius:] *= ramp[::-1]

    def transform(x):
        x = np.asarray(x, dtype=np.float32)
        band = (ndimage.gaussian_filter(x, (0, fine, fine))
                - ndimage.gaussian_filter(x, (0, coarse, coarse))) * taper
        band -= band.mean(axis=(1, 2), keepdims=True)
        norms = np.linalg.norm(band, axis=(1, 2), keepdims=True)
        if not np.all(np.isfinite(norms) & (norms > 0)):
            raise ValueError("Empty or nonfinite image contrast")
        return fft.rfft2(band / norms)

    ref = transform(stack).conj()
    axis = np.arange(-radius, radius + 1)
    scores = np.empty((len(images), len(stack)), dtype=np.float32)
    shifts = np.empty((*scores.shape, 2), dtype=np.int32)
    for i in range(0, len(images), chunk):
        part = slice(i, i + chunk)
        x = transform(images[part])
        corr = fft.irfft2(x[:, None] * ref[None], s=(h, w))
        local = corr[:, :, axis[:, None], axis].reshape(len(x), len(ref), -1)
        best = local.argmax(axis=2)
        scores[part] = np.take_along_axis(local, best[..., None], axis=2)[..., 0]
        shifts[part] = np.stack(np.divmod(best, len(axis)), axis=-1) - radius
    return scores, shifts
