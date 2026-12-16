from near_jsonrpc_models.account_id import AccountId
from near_jsonrpc_models.actions_validation_error import ActionsValidationError
from near_jsonrpc_models.block_reference import BlockReference
from near_jsonrpc_models.crypto_hash import CryptoHash
from near_jsonrpc_models.function_call_error import FunctionCallError
from near_jsonrpc_models.global_contract_identifier import GlobalContractIdentifier
from near_jsonrpc_models.public_key_or_handle import PublicKeyOrHandle
from near_jsonrpc_models.shard_id import ShardId
from near_jsonrpc_models.tx_execution_error import TxExecutionError
from pydantic import BaseModel
from pydantic import RootModel
from pydantic import conint
from typing import List
from typing import Literal
from typing import Union


class RpcQueryErrorNoSyncedBlocks(BaseModel):
    name: Literal['NO_SYNCED_BLOCKS']

class RpcQueryErrorUnavailableShardInfo(BaseModel):
    requested_shard_id: ShardId

class RpcQueryErrorUnavailableShard(BaseModel):
    info: RpcQueryErrorUnavailableShardInfo
    name: Literal['UNAVAILABLE_SHARD']

class RpcQueryErrorGarbageCollectedBlockInfo(BaseModel):
    block_hash: CryptoHash
    block_height: conint(ge=0, le=18446744073709551615)

class RpcQueryErrorGarbageCollectedBlock(BaseModel):
    info: RpcQueryErrorGarbageCollectedBlockInfo
    name: Literal['GARBAGE_COLLECTED_BLOCK']

class RpcQueryErrorUnknownBlockInfo(BaseModel):
    block_reference: BlockReference

class RpcQueryErrorUnknownBlock(BaseModel):
    info: RpcQueryErrorUnknownBlockInfo
    name: Literal['UNKNOWN_BLOCK']

class RpcQueryErrorInvalidAccountInfo(BaseModel):
    block_hash: CryptoHash
    block_height: conint(ge=0, le=18446744073709551615)
    requested_account_id: AccountId

class RpcQueryErrorInvalidAccount(BaseModel):
    info: RpcQueryErrorInvalidAccountInfo
    name: Literal['INVALID_ACCOUNT']

class RpcQueryErrorUnknownAccountInfo(BaseModel):
    block_hash: CryptoHash
    block_height: conint(ge=0, le=18446744073709551615)
    requested_account_id: AccountId

class RpcQueryErrorUnknownAccount(BaseModel):
    info: RpcQueryErrorUnknownAccountInfo
    name: Literal['UNKNOWN_ACCOUNT']

class RpcQueryErrorUninitializedAccountInfo(BaseModel):
    block_hash: CryptoHash
    block_height: conint(ge=0, le=18446744073709551615)
    requested_account_id: AccountId

class RpcQueryErrorUninitializedAccount(BaseModel):
    info: RpcQueryErrorUninitializedAccountInfo
    name: Literal['UNINITIALIZED_ACCOUNT']

class RpcQueryErrorInvalidStateInitInfo(BaseModel):
    block_hash: CryptoHash
    block_height: conint(ge=0, le=18446744073709551615)
    error: ActionsValidationError

class RpcQueryErrorInvalidStateInit(BaseModel):
    info: RpcQueryErrorInvalidStateInitInfo
    name: Literal['INVALID_STATE_INIT']

class RpcQueryErrorNoContractCodeInfo(BaseModel):
    block_hash: CryptoHash
    block_height: conint(ge=0, le=18446744073709551615)
    contract_account_id: AccountId

class RpcQueryErrorNoContractCode(BaseModel):
    info: RpcQueryErrorNoContractCodeInfo
    name: Literal['NO_CONTRACT_CODE']

class RpcQueryErrorTooLargeContractStateInfo(BaseModel):
    block_hash: CryptoHash
    block_height: conint(ge=0, le=18446744073709551615)
    contract_account_id: AccountId

class RpcQueryErrorTooLargeContractState(BaseModel):
    info: RpcQueryErrorTooLargeContractStateInfo
    name: Literal['TOO_LARGE_CONTRACT_STATE']

class RpcQueryErrorUnknownAccessKeyInfo(BaseModel):
    block_hash: CryptoHash
    block_height: conint(ge=0, le=18446744073709551615)
    public_key: PublicKeyOrHandle

class RpcQueryErrorUnknownAccessKey(BaseModel):
    info: RpcQueryErrorUnknownAccessKeyInfo
    name: Literal['UNKNOWN_ACCESS_KEY']

class RpcQueryErrorUnknownGasKeyInfo(BaseModel):
    block_hash: CryptoHash
    block_height: conint(ge=0, le=18446744073709551615)
    public_key: PublicKeyOrHandle

class RpcQueryErrorUnknownGasKey(BaseModel):
    info: RpcQueryErrorUnknownGasKeyInfo
    name: Literal['UNKNOWN_GAS_KEY']

class RpcQueryErrorTooManyAccessKeysInfo(BaseModel):
    block_hash: CryptoHash
    block_height: conint(ge=0, le=18446744073709551615)
    limit: conint(ge=0, le=4294967295)
    requested_account_id: AccountId

class RpcQueryErrorTooManyAccessKeys(BaseModel):
    info: RpcQueryErrorTooManyAccessKeysInfo
    name: Literal['TOO_MANY_ACCESS_KEYS']

class RpcQueryErrorContractExecutionErrorInfo(BaseModel):
    block_hash: CryptoHash
    block_height: conint(ge=0, le=18446744073709551615)
    error: FunctionCallError
    vm_error: str

class RpcQueryErrorContractExecutionError(BaseModel):
    info: RpcQueryErrorContractExecutionErrorInfo
    name: Literal['CONTRACT_EXECUTION_ERROR']

class RpcQueryErrorExternalCallRefusedInfo(BaseModel):
    block_hash: CryptoHash
    block_height: conint(ge=0, le=18446744073709551615)
    error: TxExecutionError
    # The logs of the contract's run. Empty for a call refused before its run.
    logs: List[str]

class RpcQueryErrorExternalCallRefused(BaseModel):
    info: RpcQueryErrorExternalCallRefusedInfo
    name: Literal['EXTERNAL_CALL_REFUSED']

class RpcQueryErrorNoGlobalContractCodeInfo(BaseModel):
    block_hash: CryptoHash
    block_height: conint(ge=0, le=18446744073709551615)
    identifier: GlobalContractIdentifier

class RpcQueryErrorNoGlobalContractCode(BaseModel):
    info: RpcQueryErrorNoGlobalContractCodeInfo
    name: Literal['NO_GLOBAL_CONTRACT_CODE']

class RpcQueryErrorInternalErrorInfo(BaseModel):
    error_message: str

class RpcQueryErrorInternalError(BaseModel):
    info: RpcQueryErrorInternalErrorInfo
    name: Literal['INTERNAL_ERROR']

class RpcQueryError(RootModel[Union[RpcQueryErrorNoSyncedBlocks, RpcQueryErrorUnavailableShard, RpcQueryErrorGarbageCollectedBlock, RpcQueryErrorUnknownBlock, RpcQueryErrorInvalidAccount, RpcQueryErrorUnknownAccount, RpcQueryErrorUninitializedAccount, RpcQueryErrorInvalidStateInit, RpcQueryErrorNoContractCode, RpcQueryErrorTooLargeContractState, RpcQueryErrorUnknownAccessKey, RpcQueryErrorUnknownGasKey, RpcQueryErrorTooManyAccessKeys, RpcQueryErrorContractExecutionError, RpcQueryErrorExternalCallRefused, RpcQueryErrorNoGlobalContractCode, RpcQueryErrorInternalError]]):
    pass

