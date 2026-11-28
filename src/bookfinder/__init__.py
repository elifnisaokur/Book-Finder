"""Vision-Based Book Finder (CENG471 term project).

Package layout
--------------
bookfinder.ip        Image-processing primitives implemented from scratch with NumPy
                     (each one mirrors a topic from the lectures and is unit-tested
                     against OpenCV as a reference implementation).
bookfinder.pipeline  The application stages: preprocessing -> spine detection ->
                     geometric rectification -> text enhancement -> OCR -> matching
                     -> localization.
"""

__version__ = "0.1.0"
