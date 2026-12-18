"""Whole-frame amplitude mixing with real-FFT symmetry made numerically exact."""
import numpy as np
from PIL import Image


def real_spectrum(image):
    spectrum = np.fft.fft2(image)
    rows = (-np.arange(image.shape[0])) % image.shape[0]
    cols = (-np.arange(image.shape[1])) % image.shape[1]
    # A real image has conjugate-paired coefficients; remove only FFT roundoff.
    symmetric = .5 * (spectrum + np.conj(spectrum[rows][:, cols]))
    return symmetric, float(np.max(np.abs(symmetric-spectrum)))


def amplitude_mix(source, donor, weight, clip=True):
    source, donor = np.asarray(source), np.asarray(donor)
    if source.shape != donor.shape or source.ndim != 2 or not 0 <= weight <= 1:
        raise ValueError("Expected matching grayscale images and weight in [0,1]")
    if not np.isfinite(source).all() or not np.isfinite(donor).all():
        raise ValueError("Nonfinite input")
    if source.min() < 0 or source.max() > 1 or donor.min() < 0 or donor.max() > 1:
        raise ValueError("Input must be in [0,1]")
    if weight == 0:
        return source.copy(), dict(clipped_fraction=0., imaginary_residual=0.,
                                   source_FFT_roundoff_correction=0., donor_FFT_roundoff_correction=0.)
    a, error_a = real_spectrum(source)
    b, error_b = real_spectrum(donor)
    inverse = np.fft.ifft2(((1-weight)*np.abs(a)+weight*np.abs(b))*np.exp(1j*np.angle(a)))
    real = inverse.real
    info = dict(clipped_fraction=float(((real < 0)|(real > 1)).mean()),
                imaginary_residual=float(np.abs(inverse.imag).max()),
                source_FFT_roundoff_correction=error_a, donor_FFT_roundoff_correction=error_b)
    if info["imaginary_residual"] > 1e-8:
        raise ValueError("Unexpected imaginary residual")
    return np.clip(real, 0, 1) if clip else real, info


def whole_image(path, size=516):
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    gray = np.rint(rgb.mean(2)).astype(np.uint8)
    height, width = gray.shape
    side = max(height, width)
    canvas = np.zeros((side, side), dtype=np.uint8)
    y, x = (side-height)//2, (side-width)//2
    canvas[y:y+height, x:x+width] = gray
    return np.asarray(Image.fromarray(canvas).resize((size, size), Image.Resampling.BILINEAR)).copy()[None]
