import unittest

from evaluation.comparative_planning.runner import _validate_fuel_readout


class FuelReadoutValidationTests(unittest.TestCase):
    def test_vt_cpfm_accepts_either_execution_readout_setting(self):
        for enabled in (True, False):
            with self.subTest(fuel_enabled=enabled):
                _validate_fuel_readout("trace_k2_vt_cpfm", enabled)

    def test_k2_fuel_accepts_fuel_readout(self):
        _validate_fuel_readout("trace_k2_fuel", True)

    def test_k2_fuel_rejects_missing_fuel_readout(self):
        with self.assertRaisesRegex(ValueError, "fuel_enabled=False; expected True"):
            _validate_fuel_readout("trace_k2_fuel", False)


if __name__ == "__main__":
    unittest.main()
