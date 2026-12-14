"""Pin the configuration, tensor index and prompt code independently of folder names."""
from dataclasses import dataclass
import hashlib
from pathlib import Path


@dataclass(frozen=True)
class Snapshot:
    model_id: str
    encoder_sha256: str


CONFIG_HASH = "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879"
SNAPSHOTS = {
    "74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8": Snapshot(
        "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "13231c592e958fb39e2af6001dae69d90e7a36b265702b9b390236fb387599e2",
    ),
    "defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e": Snapshot(
        "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "bd194ea0bb5f65f0ceb16d9c7264edcc78e7abfee39b3722d943813626c5487f",
    ),
}


def identify(root: Path) -> Snapshot:
    config = hashlib.sha256((root / "config.json").read_bytes()).hexdigest()
    index = hashlib.sha256((root / "model.safetensors.index.json").read_bytes()).hexdigest()
    if config != CONFIG_HASH or index not in SNAPSHOTS:
        raise ValueError("Expected the pinned DeepSeek V4.1 Flash 1017 or 1214 configuration and shard index")
    return SNAPSHOTS[index]
