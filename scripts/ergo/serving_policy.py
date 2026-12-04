"""Select request profiles and report routing work from explicitly traced short requests."""
import ctypes
from pathlib import Path

LONG_DRAFT_THRESHOLD = 98304
ANE_PROJECTION_ROWS = (8, 32)
RDMA_PROFILES = {"direct": 0, "optimized": 1, "coalesced": 2}


def select_width(requested, configured, prompt_length):
    if requested == "auto":
        return min(configured, 3) if prompt_length >= LONG_DRAFT_THRESHOLD else configured
    if type(requested) is not int or not 0 <= requested <= 8 or (requested and not configured):
        raise ValueError("draft_length must be 'auto' or 0 through 8 with a loaded drafter")
    return requested


class TransportProfile:
    def __init__(self):
        self.library = ctypes.CDLL(str(Path(__file__).resolve().parent / "libjaccl.dylib"))
        if self.library.ergo_rdma_protocol_version() != 2:
            raise RuntimeError("Ergo requires the version 2 RDMA transport")
        self.apply = self.library.ergo_rdma_set_profile
        self.apply.argtypes = [ctypes.c_int]
        self.apply.restype = None
        self.selected = None

    def select(self, profile):
        if self.selected != profile:
            self.apply(profile)
            self.selected = profile


def route_counts(records):
    import numpy as np

    counts = np.zeros((64, 256), dtype=np.int64)
    for layer, ids in records:
        counts[layer] += np.bincount(np.asarray(ids).ravel(), minlength=256)
    return counts[1:].tolist()
