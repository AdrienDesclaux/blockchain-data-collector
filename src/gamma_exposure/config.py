from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    symbols: tuple[str, ...]
    data_root: Path
    deribit_base_url: str
    snapshot_cadence_minutes: int
    http_timeout_seconds: float
    http_max_retries: int
    greek_batch_size: int

    @classmethod
    def from_env(cls) -> Config:
        return cls(
            symbols=tuple(os.environ.get("GEX_SYMBOLS", "BTC,ETH").split(",")),
            data_root=Path(os.environ.get("GEX_DATA_ROOT", "./data")).resolve(),
            deribit_base_url=os.environ.get(
                "GEX_DERIBIT_URL", "https://www.deribit.com/api/v2"
            ),
            snapshot_cadence_minutes=int(os.environ.get("GEX_CADENCE_MIN", "5")),
            http_timeout_seconds=float(os.environ.get("GEX_HTTP_TIMEOUT", "15")),
            http_max_retries=int(os.environ.get("GEX_HTTP_RETRIES", "3")),
            greek_batch_size=int(os.environ.get("GEX_GREEK_BATCH", "50")),
        )
