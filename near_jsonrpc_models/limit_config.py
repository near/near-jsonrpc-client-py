"""Describes limits for VM and Runtime.
TODO #4139: consider switching to strongly-typed wrappers instead of raw quantities"""

from near_jsonrpc_models.near_gas import NearGas
from pydantic import BaseModel
from pydantic import conint


class LimitConfig(BaseModel):
    # The initial number of memory pages.
    # NOTE: It's not a limiter itself, but it's a value we use for initial_memory_pages.
    initial_memory_pages: conint(ge=0, le=4294967295) = None
    # Max number of actions per receipt.
    max_actions_per_receipt: conint(ge=0, le=18446744073709551615) = None
    # Max length of arguments in a function call action.
    max_arguments_length: conint(ge=0, le=18446744073709551615) = None
    # If present, stores max total number of basic blocks across all functions in a contract.
    # This caps total compilation time for a contract.
    max_blocks_per_contract: conint(ge=0, le=18446744073709551615) | None = None
    # If present, stores max number of basic blocks (block/loop/if) in a single function.
    # This caps per-function compilation time in Cranelift.
    max_blocks_per_function: conint(ge=0, le=18446744073709551615) | None = None
    # Max contract size
    max_contract_size: conint(ge=0, le=18446744073709551615) = None
    # Max number of `DeployContract` and `DeployGlobalContract` actions
    # combined within a single receipt.
    max_deploy_actions_per_receipt: conint(ge=0, le=18446744073709551615) = None
    # If present, stores the maximum sum of entries across all element
    # segments in a contract. Repeated and overlapping entries are counted
    # individually.
    max_element_segment_entries_per_contract: conint(ge=0, le=18446744073709551615) | None = None
    # If present, stores max number of element segments in a contract,
    # including empty segments.
    max_element_segments_per_contract: conint(ge=0, le=18446744073709551615) | None = None
    # If present, stores max number of elements in a single contract's table
    max_elements_per_contract_table: conint(ge=0, le=4294967295) | None = None
    # If present, stores max byte size of a single function body in a contract
    max_function_body_size: conint(ge=0, le=18446744073709551615) | None = None
    # If present, stores max number of functions in one contract
    max_functions_number_per_contract: conint(ge=0, le=18446744073709551615) | None = None
    # Max amount of gas that can be used, excluding gas attached to promises.
    max_gas_burnt: NearGas = None
    # Max amount of gas that can be burnt by an external contract call,
    # excluding gas attached to promises.
    max_gas_burnt_external: NearGas = None
    # Max number of gas key nonces the `AddKey` actions in one receipt may add,
    # in total, including the actions inside a delegate action.
    # 
    # Each nonce adds to the receipt's execution fees and so to its congestion
    # gas, but the send fee does not depend on the number of nonces.
    max_gas_key_nonces_added_per_receipt: conint(ge=0, le=18446744073709551615) = None
    # Max number of gas key nonces the actions in one receipt may remove, in
    # total. Checked at execution, because the count comes from state.
    # 
    # Removals are charged as compute only, and the chunk compute limit is
    # checked between receipts, so without this bound one receipt can use
    # many times the chunk compute limit.
    max_gas_key_nonces_removed_per_receipt: conint(ge=0, le=18446744073709551615) = None
    # If present, stores max number of globals (entries in the wasm global
    # section) a contract may declare.
    max_globals_per_contract: conint(ge=0, le=18446744073709551615) | None = None
    # If present, stores max byte size of the wasm code after gas instrumentation.
    # This prevents Cranelift's 24-bit SSA counter from overflowing on
    # pathologically large contracts.
    max_instrumented_code_size: conint(ge=0, le=18446744073709551615) | None = None
    # Max length of any method name (without terminating character).
    max_length_method_name: conint(ge=0, le=18446744073709551615) = None
    # Max length of returned data
    max_length_returned_data: conint(ge=0, le=18446744073709551615) = None
    # Max storage key size
    max_length_storage_key: conint(ge=0, le=18446744073709551615) = None
    # Max storage value size
    max_length_storage_value: conint(ge=0, le=18446744073709551615) = None
    # If present, stores max number of locals declared globally in one contract
    max_locals_per_contract: conint(ge=0, le=18446744073709551615) | None = None
    # What is the maximal memory pages amount is allowed to have for a contract.
    max_memory_pages: conint(ge=0, le=4294967295) = None
    # Max total length of all method names (including terminating character) for a function call
    # permission access key.
    max_number_bytes_method_names: conint(ge=0, le=18446744073709551615) = None
    # Max number of input data dependencies
    max_number_input_data_dependencies: conint(ge=0, le=18446744073709551615) = None
    # Maximum number of log entries.
    max_number_logs: conint(ge=0, le=18446744073709551615) = None
    # Maximum number of registers that can be used simultaneously.
    # 
    # Note that due to an implementation quirk [read: a bug] in VMLogic, if we
    # have this number of registers, no subsequent writes to the registers
    # will succeed even if they replace an existing register.
    max_number_registers: conint(ge=0, le=18446744073709551615) = None
    # If present, stores the max operand stack size (in bytes) at any point
    # during the execution of a single function. Per-function: not summed
    # across recursion. Computed by `finite_wasm::max_stack`.
    max_operand_stack_bytes_per_function: conint(ge=0, le=18446744073709551615) | None = None
    max_params_per_contract: conint(ge=0, le=18446744073709551615) | None = None
    max_params_per_function: conint(ge=0, le=18446744073709551615) | None = None
    # Max number of promises that a function call can create
    max_promises_per_function_call_action: conint(ge=0, le=18446744073709551615) = None
    # Max receipt size
    max_receipt_size: conint(ge=0, le=18446744073709551615) = None
    # Max combined size (in bytes) of the resolved promise inputs a single
    # receipt may consume.
    max_receipt_total_input_size: conint(ge=0, le=18446744073709551615) = None
    # Maximum number of bytes that can be stored in a single register.
    max_register_size: conint(ge=0, le=18446744073709551615) = None
    # How tall the stack is allowed to grow?
    # 
    # See <https://wiki.parity.io/WebAssembly-StackHeight> to find out how the stack frame cost
    # is calculated.
    max_stack_height: conint(ge=0, le=4294967295) = None
    # Max number of storage entries the `DeterministicStateInit` and
    # `UniversalStateInit` actions in one receipt may carry, in total.
    # 
    # Each entry costs `..._state_init_per_entry` to execute, which is counted
    # into the receipt's congestion gas whether or not it is ever burnt. Without
    # a cap one receipt reserves several times `max_congestion_outgoing_gas`,
    # pinning the sending shard at full outgoing congestion, which stops it
    # accepting transactions.
    max_state_init_entries: conint(ge=0, le=18446744073709551615) = None
    # If present, stores max number of tables declared globally in one contract
    max_tables_per_contract: conint(ge=0, le=4294967295) | None = None
    # Maximum total length in bytes of all log messages.
    max_total_log_length: conint(ge=0, le=18446744073709551615) = None
    # Max total prepaid gas for all function call actions per receipt.
    max_total_prepaid_gas: NearGas = None
    # Max transaction size
    max_transaction_size: conint(ge=0, le=18446744073709551615) = None
    # If present, stores max number of entries in the wasm type section that
    # a contract may declare.
    max_types_per_contract: conint(ge=0, le=18446744073709551615) | None = None
    # Max number of access keys the `UniversalStateInit` actions in one receipt
    # may commit to, in total.
    # 
    # Each committed key is priced as a full `AddKey`, at the send rate, so the
    # whole cost lands when a transaction is converted to a receipt. Without a
    # cap one transaction converts for more gas than a chunk has, and since
    # conversion happens before anything is charged, transaction selection
    # admits it anyway. The bound is per receipt because a receipt can carry
    # many byte-identical copies of a state init and pays for each of them.
    max_universal_state_init_keys: conint(ge=0, le=18446744073709551615) = None
    # Maximum number of bytes for payload passed over a yield resume.
    max_yield_payload_size: conint(ge=0, le=18446744073709551615) = None
    # If present, requires at least this many bytes of contract code per local.
    min_contract_size_per_local: conint(ge=0, le=18446744073709551615) | None = None
    # Hard limit on the size of storage proof generated while executing a single receipt.
    per_receipt_storage_proof_size_limit: conint(ge=0, le=4294967295) = None
    # Limit of memory used by registers.
    registers_memory_limit: conint(ge=0, le=18446744073709551615) = None
    # Number of blocks after which a yielded promise times out.
    yield_timeout_length_in_blocks: conint(ge=0, le=18446744073709551615) = None
