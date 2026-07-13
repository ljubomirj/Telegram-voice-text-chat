"""In-process mock backend for the four support flows.

The backend is deliberately small and data-file driven so workflow logic can be
tested without any network dependency. It also leaks the current prototype
boundary: the methods return user-facing English strings in `v1` style, which
means the mock is not fully presentation-neutral yet and could be cleaned up
further if more backend realism is needed.
"""

from __future__ import annotations

import json
from pathlib import Path


class MockBackend:
    def __init__(
        self,
        customers_path: Path,
        transactions_path: Path,
        vaults_path: Path,
        faq_path: Path,
    ) -> None:
        self.customers = self._load_by_key(customers_path, "customer_id")
        self.transactions = self._load_by_key(transactions_path, "transaction_id")
        self.vaults = self._load_by_key(vaults_path, "vault_id")
        self.faq_entries = json.loads(faq_path.read_text())

    @staticmethod
    def _load_by_key(path: Path, key: str) -> dict[str, dict]:
        rows = json.loads(path.read_text())
        return {str(row[key]): row for row in rows}

    def get_customer(self, customer_id: str) -> dict | None:
        return self.customers.get(customer_id)

    def verify_pin_recovery(self, customer_id: str) -> tuple[bool, str]:
        customer = self.get_customer(customer_id)
        if customer is None:
            return False, (
                f"I did not find customer {customer_id}. I'm sorry. "
                "Please check whether the customer ID is correct."
            )
        if customer.get("pin_locked"):
            return False, (
                "I found the customer, but PIN recovery is temporarily blocked in this case. "
                "This prototype would hand the case to support."
            )
        return True, "Customer verified for PIN recovery."

    def start_pin_reset(self, customer_id: str) -> tuple[bool, str]:
        customer = self.get_customer(customer_id)
        if customer is None:
            return False, "Customer not found."
        return True, f"PIN reset started for customer {customer_id}."

    def get_transaction(self, transaction_id: str) -> dict | None:
        return self.transactions.get(transaction_id)

    def check_refund_eligibility(self, transaction_id: str) -> tuple[bool, str]:
        txn = self.get_transaction(transaction_id)
        if txn is None:
            return False, (
                f"I did not find transaction {transaction_id}. I'm sorry. "
                "Please check whether the transaction ID is correct."
            )
        if txn.get("refundable") is not True:
            return False, "I found the transaction, but it is not eligible for refund."
        return True, "Transaction is eligible for refund."

    def submit_refund(self, transaction_id: str) -> tuple[bool, str]:
        txn = self.get_transaction(transaction_id)
        if txn is None:
            return False, (
                f"I did not find transaction {transaction_id}. I'm sorry. "
                "Please check whether the transaction ID is correct."
            )
        return True, f"Refund request submitted for transaction {transaction_id}."

    def get_savings_vault(self, customer_id: str, vault_id: str) -> dict | None:
        vault = self.vaults.get(vault_id)
        if vault is None:
            return None
        if str(vault.get("customer_id")) != customer_id:
            return None
        return vault

    def unlock_savings_vault(self, customer_id: str, vault_id: str) -> tuple[bool, str]:
        vault = self.get_savings_vault(customer_id, vault_id)
        if vault is None:
            return False, (
                f"I did not find savings vault {vault_id} for customer {customer_id}. I'm sorry. "
                "Please check whether the IDs are correct."
            )
        if not vault.get("locked", False):
            return False, f"I found savings vault {vault_id}, and it is already unlocked."
        if not vault.get("unlock_allowed", False):
            return False, f"I found savings vault {vault_id}, but I cannot unlock it automatically."
        return True, f"Savings vault {vault_id} unlocked for customer {customer_id}."

    def search_faq(self, query: str) -> str:
        q = query.lower()
        tokens = {token for token in q.replace("?", " ").split() if token}
        best_answer = None
        best_score = 0
        for row in self.faq_entries:
            hay = f"{row['question']} {row['answer']}".lower()
            score = sum(1 for token in tokens if token in hay)
            if score > best_score:
                best_score = score
                best_answer = row["answer"]
        if best_answer is not None and best_score > 0:
            return best_answer
        return "I do not have a precise answer for that. I would escalate this to support."
