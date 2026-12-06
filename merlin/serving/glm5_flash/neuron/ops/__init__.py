"""Plan 29: every NKI kernel built from these modules compiles under cache keys that cover its helper code
(`glmflash.neuron.nki_cache_key`); installed on first import of the package, before any kernel is compiled."""

from ..nki_cache_key import install as _install_nki_key_salt

_install_nki_key_salt()
