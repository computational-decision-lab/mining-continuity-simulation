import unittest

import numpy as np

from powstudy.audit_contract import (
    EVENT_LEDGER_COLUMNS,
    ProtocolStateContract,
    ledger_schema,
    validate_ledger_array,
)
from powstudy.simulator import StudyConfig, run


class AuditContractTests(unittest.TestCase):
    def test_protocol_state_contract_declares_mainnet_scale(self):
        contract = ProtocolStateContract()
        self.assertEqual(contract.target_span_seconds, 1_209_600)
        self.assertTrue(all(contract.preconditions(1_000, 2_000, 10_000).values()))
        post = contract.postconditions(1_000, 2_000, 2 * contract.target_span_seconds, 10_000)
        self.assertTrue(all(post.values()))

    def test_event_ledger_has_stable_schema_and_fee_replay(self):
        config = StudyConfig(
            warmup_days=0,
            evaluation_days=2,
            decision_minutes=60,
            observation_lag_minutes=60,
            retarget_blocks=12,
        )
        result = run(config, np.array([.4, .8]), .6, 409,
                     policy_kinds=[0] * 5, collect_ledger=True)
        ledger = result["event_ledger"]
        self.assertEqual(ledger.shape[1], len(EVENT_LEDGER_COLUMNS))
        self.assertTrue(validate_ledger_array(ledger)["checks"]["all_pass"])
        self.assertEqual(ledger_schema()["schema_version"], "1.0")
        # Arrivals and expiry are carried by decision rows; service is carried
        # by block rows; the final queue value closes the identity.
        residual = (ledger[:, 11].sum() - ledger[:, 12].sum()
                    - ledger[:, 13].sum() - ledger[-1, 10])
        self.assertLess(abs(residual), 1e-9)
        self.assertGreater(np.sum(ledger[:, 2] == 1), 0)
        self.assertGreater(np.sum(ledger[:, 2] == 2), 0)

    def test_compiled_and_readable_event_ledgers_agree(self):
        config = StudyConfig(
            warmup_days=0,
            evaluation_days=2,
            decision_minutes=60,
            observation_lag_minutes=60,
            retarget_blocks=12,
        )
        compiled = run(config, np.array([.4, .8]), .6, 409,
                       policy_kinds=[0] * 5, collect_ledger=True)
        readable = run(config, np.array([.4, .8]), .6, 409,
                       policy_kinds=[0] * 5, collect_ledger=True,
                       python_reference=True)
        np.testing.assert_allclose(compiled["event_ledger"],
                                   readable["event_ledger"],
                                   rtol=1e-11, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
