"""rftrace: UAV detection and identification from RF spectrograms.

Pipeline: IQ -> STFT frames -> detections -> tracks -> per-track type -> transmitter fingerprint.
Each stage is a package below; the formats on the seams live in ``rftrace.contracts``.
"""

__version__ = "0.1.0"
