"""From-scratch image-processing primitives (NumPy only).

Lecture mapping (see docs/ALGORITHMS_TR.md for the full explanation):

    color.py      W3  image formation, gray-level representation
    intensity.py  W4-W6  point operations s = T(r): negative, log, gamma, stretching
    histogram.py  W5-W7  histogram, equalization, local (CLAHE) equalization, Otsu
    filters.py    W8-W9  correlation/convolution, box/Gaussian/median, Laplacian,
                         unsharp masking / high-boost, Sobel gradient
    geometry.py   W4  geometric spatial transforms (affine, projective) with
                      inverse mapping and nearest / bilinear interpolation
"""

from . import color, intensity, histogram, filters, geometry  # noqa: F401
