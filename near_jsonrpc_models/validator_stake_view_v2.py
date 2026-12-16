from near_jsonrpc_models.account_id import AccountId
from near_jsonrpc_models.ml_dsa65public_key_handle import MlDsa65PublicKeyHandle
from near_jsonrpc_models.near_token import NearToken
from near_jsonrpc_models.public_key import PublicKey
from pydantic import BaseModel


class ValidatorStakeViewV2(BaseModel):
    account_id: AccountId
    # Hash of the validator's ML-DSA-65 public key.
    pq_key_hash: MlDsa65PublicKeyHandle
    public_key: PublicKey
    stake: NearToken
