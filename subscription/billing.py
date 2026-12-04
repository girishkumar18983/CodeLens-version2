"""Optional billing-provider adapter loader; no payment processor is bundled."""
import importlib
import os
from typing import Protocol


class BillingAdapter(Protocol):
    def create_checkout_url(self, *, user_id: str, plan: str) -> str:
        """Create a provider-hosted checkout URL for a verified account and plan."""


def load_billing_adapter():
    """Load a deployment-provided adapter from ``module:factory`` configuration."""
    target = os.getenv("CODELENS_BILLING_ADAPTER", "").strip()
    if not target:
        return None
    if ":" not in target:
        raise ValueError("CODELENS_BILLING_ADAPTER must use module.path:factory format.")
    module_name, factory_name = target.split(":", 1)
    factory = getattr(importlib.import_module(module_name), factory_name)
    adapter = factory()
    if not callable(getattr(adapter, "create_checkout_url", None)):
        raise TypeError("Billing adapter must implement create_checkout_url(user_id=..., plan=...).")
    return adapter
