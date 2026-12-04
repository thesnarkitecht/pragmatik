"""Find a full speculative block following a verified suffix in the input prompt."""
from array import array
from struct import Struct


class PromptLookup:
    # A short coincidence can waste a verifier cycle. Wait for six generated
    # tokens (including the anchor) to agree before bypassing the draft model.
    suffix = Struct("=6I")

    def __init__(self, prompt, block_size):
        self.tokens = array("I", prompt).tobytes()
        self.block = Struct(f"={block_size}I")

    def propose(self, generated):
        if len(generated) < 6:
            return None
        key = self.suffix.pack(*generated[-6:])
        # Exclude matches too close to the end to supply a complete block.
        end = len(self.tokens) - self.block.size
        while end >= len(key):
            pos = self.tokens.rfind(key, 0, end)
            if pos < 0:
                break
            if pos % 4 == 0:
                return self.block.unpack_from(self.tokens, pos + len(key))
            end = pos + len(key) - 1
        return None
