import copy
from pathlib import Path
import subprocess
import sys
import unittest
from dataclasses import asdict

import numpy as np

from powstudy.audit_contract import ledger_schema
from powstudy.replay import REPLAY_ARTIFACT_VERSION, canonical_sha256, verify_replay_artifact
from powstudy.simulator import StudyConfig, miner_parameters, run


def make_artifact():
    config = StudyConfig(
        warmup_days=0,
        evaluation_days=2,
        decision_minutes=60,
        observation_lag_minutes=60,
        retarget_blocks=12,
        subsidy_btc=.6,
    )
    fees = np.asarray([.4, .8])
    external = np.asarray([.6, .4])
    subsidies = np.full(2, .6)
    result = run(
        config, fees, .6, 409, policy_kinds=[4, 1, 2, 1, 0],
        external_fees=external, subsidy_path=subsidies, collect_ledger=True,
    )
    inputs = {
        "config": asdict(config),
        "fee_loads": fees.tolist(),
        "reference_mean_fee": .6,
        "external_fees": external.tolist(),
        "subsidy_path": subsidies.tolist(),
        "seed": 409,
        "policy_kinds": [4, 1, 2, 1, 0],
        "miner_parameters": miner_parameters(config, .6).tolist(),
        "random_tapes": {
            "unit_exponential_hazards": [1.0],
            "winner_uniforms": [.5],
            "policy_uniforms": [[.5] * 5],
        },
    }
    return {
        "artifact_version": REPLAY_ARTIFACT_VERSION,
        "input_sha256": canonical_sha256(inputs),
        "inputs": inputs,
        "event_ledger_schema": ledger_schema(),
        "event_ledger": result["event_ledger"].tolist(),
        "reported": {
            "aggregate_ledger": result["ledger"].tolist(),
            "miners": result["miners"],
            "summary": result["summary"],
        },
    }


class ReplayArtifactTests(unittest.TestCase):
    def test_replay_oracle_imports_no_simulator_protocol_or_schema_helpers(self):
        root = Path(__file__).resolve().parents[1]
        probe = (
            "import sys; import powstudy.replay; "
            "forbidden = {'powstudy.simulator', 'powstudy.protocol', "
            "'powstudy.audit_contract'}; "
            "loaded = sorted(forbidden.intersection(sys.modules)); "
            "assert not loaded, loaded"
        )
        result = subprocess.run(
            [sys.executable, "-c", probe], cwd=root, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_independent_replay_closes_protocol_and_profit_checks(self):
        report = verify_replay_artifact(make_artifact())
        self.assertTrue(report["all_pass"], report)
        self.assertTrue(report["checks"]["retarget_reference_replay"])
        self.assertTrue(report["checks"]["independent_profit_reconstruction"])
        self.assertEqual(report["mutation_sensitivity"]["faults_rejected"], 3)

    def test_corrupted_retarget_row_is_rejected(self):
        artifact = make_artifact()
        corrupted = copy.deepcopy(artifact)
        for row in corrupted["event_ledger"]:
            if int(row[2]) == 2:
                row[6] *= 1.01
                break
        report = verify_replay_artifact(corrupted)
        self.assertFalse(report["checks"]["retarget_reference_replay"])
        self.assertFalse(report["all_pass"])


if __name__ == "__main__":
    unittest.main()
