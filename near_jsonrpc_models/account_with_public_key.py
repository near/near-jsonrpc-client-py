"""Account ID with one of its keys, named by public key or by handle."""

from near_jsonrpc_models.account_id import AccountId
from near_jsonrpc_models.public_key_or_handle import PublicKeyOrHandle
from pydantic import BaseModel


class AccountWithPublicKey(BaseModel):
    account_id: AccountId
    public_key: PublicKeyOrHandle
