from near_jsonrpc_models.dump_config import DumpConfig
from near_jsonrpc_models.sync_concurrency import SyncConcurrency
from near_jsonrpc_models.sync_config import SyncConfig
from pydantic import BaseModel
from pydantic import conint


class StateSyncConfig(BaseModel):
    concurrency: SyncConcurrency = None
    # `none` value disables state dump to external storage.
    dump: DumpConfig | None = None
    # Zstd compression level for state parts.
    parts_compression_lvl: conint(ge=-2147483648, le=2147483647) = 1
    # A syncing node restarts from epoch sync when a verified height is more than
    # `epoch_length + stale_sync_hash_threshold` blocks above its sync hash.
    # During state sync the node can verify blocks only up to the end of the
    # epoch after its sync hash's epoch, so networks with short epochs must set
    # a lower value. Mainnet and testnet do not need to change it.
    stale_sync_hash_threshold: conint(ge=0, le=18446744073709551615) = 100
    sync: SyncConfig = None
