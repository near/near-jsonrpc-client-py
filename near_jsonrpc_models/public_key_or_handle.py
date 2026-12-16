"""A public key, or its handle as listed by `view_access_key_list`, e.g. `ml-dsa-65-hash:...`."""

from pydantic import BaseModel
from pydantic import RootModel


class PublicKeyOrHandle(RootModel[str]):
    pass

