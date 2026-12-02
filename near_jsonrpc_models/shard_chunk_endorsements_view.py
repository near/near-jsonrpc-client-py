"""Chunk endorsements of one shard, summed over its chunk validators."""

from near_jsonrpc_models.shard_id import ShardId
from pydantic import BaseModel
from pydantic import conint


class ShardChunkEndorsementsView(BaseModel):
    # Number of chunk endorsements expected for this shard: one per chunk validator per block,
    # including blocks that miss the shard's chunk.
    num_expected_endorsements: conint(ge=0, le=18446744073709551615)
    # Number of chunk endorsements the blocks recorded for this shard.
    num_produced_endorsements: conint(ge=0, le=18446744073709551615)
    shard_id: ShardId
