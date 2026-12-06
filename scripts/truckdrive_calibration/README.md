# TRACE TruckDrive actuator calibration workflow

This workflow targets the separate TruckDrive articulated TruckSim model in
`configs/vehicles/truckdrive_calibration_v2.yaml`. It does not modify the legacy 3-Import /
15-Export `Truck_Simulation.py` contract or the 19-Export LTR probe.

## 0. Important interface contract

The current project uses three physical Import commands:

| Native Import index | Project command | Project unit |
|---:|---|---|
| 0 | `throttle_pct` | percent, normally limited to 0–35 |
| 1 | `brake_mpa` | MPa |
| 2 | `steering_wheel_deg` | steering-wheel degrees |

`io.imports` is explicit and can reorder the native vector. Each channel also
supports `scale` and `offset`. For example, if the active `.sim` dataset expects
normalized throttle in `[0, 1]`, set the throttle Import scale to `0.01`; do
not change the controller's physical command from percent to normalized units.
The default scale of `1.0` follows the current TruckDrive expert-collection
code path, which writes throttle percent to the native Import vector. Confirm
this against the selected TruckDrive `.sim` Import Variables list before
running the excitation profile.

The VehicleSim VS API reports Import/Export counts and positional values. It
does not provide a trustworthy semantic name list for the Export vector. The
current 37-Export map is therefore intentionally left unassigned in the YAML.
Do not copy the 19-channel `Trucksim_Simulation_ltr.py` map into this 37-channel
TruckDrive runtime. Use the raw probe and the active TruckSim Export Variables
list to fill the zero-based indices. The scripts preserve all raw channels as
`export_00` ... `export_36` even when no semantic map is configured.

## 1. Raw I/O probe

Run on the Windows machine with the matching TruckSim 2016.1 installation,
license, `.sim` file and solver DLL:

```bash
python -m scripts.truckdrive_calibration.run probe --seconds 2 --vx-init-kmh 20
```

The probe accepts the actual Export count reported by the `.sim` file. If it
reports a count other than 37, update `trucksim.expected_n_export` in
`configs/vehicles/truckdrive_calibration_v2.yaml` to the reported count before
running `open-loop`; the probe itself intentionally bypasses the fixed
Export-count contract. It writes:

- `outputs/truckdrive_calibration/io_probe.csv`
- `outputs/truckdrive_calibration/io_probe.json`
- `outputs/truckdrive_calibration/io_probe_export_stats.json`

The raw channel indices are zero-based. Compare the reported counts with the
active TruckSim Import/Export Variables lists.

## 2. Assign and inspect Export channels

Edit `configs/vehicles/truckdrive_calibration_v2.yaml` and assign verified
indices for at least these calibration signals:

- `cab_ax_g`
- `cab_vx_kmh`
- `cab_steer_left_deg`
- `cab_steer_right_deg`

For P3 Cab/Trailer trajectory consistency, also assign `cab_x_m`, `cab_y_m`,
`cab_yaw_deg`, `cab_vy_kmh`, `trailer_x_m`, `trailer_y_m`, and
`trailer_yaw_deg`. Enter `scale`/`offset` when the native units differ from the
names shown in the YAML. Never guess these indices from signal order in another
TruckSim model.

Run the open-loop sequence once with raw Export logging enabled:

```bash
python -m scripts.truckdrive_calibration.run open-loop
python -m scripts.truckdrive_calibration.run inspect-exports --csv outputs/truckdrive_calibration/open_loop.csv
```

`inspect-exports` ranks channels by variation and correlation with the three
input excitations. This is a diagnostic aid, not automatic semantic labeling.
Confirm every candidate channel in the TruckSim Export Variables list before
assigning it in YAML.

## 3. Open-loop actuator calibration

The default profile is intentionally conservative:

- throttle: 5%, 10%, 15%
- brake pressure: 0.15, 0.30, 0.45 MPa
- steering-wheel angle: -10, -5, +5, +10 degrees
- initial speed: 25 km/h

Check that these amplitudes are appropriate for the selected TruckSim model
and configured road before running. The script checks the profile caps before
sending any Import values.

```bash
python -m scripts.truckdrive_calibration.run open-loop
```

Output: `outputs/truckdrive_calibration/open_loop.csv` and its JSON metadata.
The CSV contains physical command values, native Import values, every raw
Export channel, and every configured semantic Export alias.

## 4. Parameter fitting

After the four required Export aliases are assigned and the open-loop run is
repeated:

```bash
python -m scripts.truckdrive_calibration.run fit --csv outputs/truckdrive_calibration/open_loop.csv
```

The fitter estimates:

- speed-conditioned longitudinal acceleration map from throttle, brake,
  speed and measured longitudinal acceleration;
- steering-wheel to front-wheel static gain, sign and zero offset;
- first-order longitudinal and steering response time constants;
- conservative initial PID gains for the first closed-loop trial.

It writes `actuator_fit_report.json` and `actuator_candidate.yaml`. The
candidate deliberately retains `calibrated: false` because fitting alone does
not establish closed-loop performance.

## 5. Closed-loop debugging

```bash
python -m scripts.truckdrive_calibration.run closed-loop \
  --candidate outputs/truckdrive_calibration/fit/actuator_candidate.yaml \
  --profile configs/calibration/truckdrive_closed_loop.yaml
```

The debug run records reference and measured acceleration/steering, native
commands, raw Exports, and mapped signals. It reports MAE, RMSE, maximum error
and actuator saturation fractions, and saves a tracking plot when Matplotlib
is available. Review sign, delay, steady-state bias, overshoot, rate limiting
and saturation before accepting the candidate.

Only after a satisfactory closed-loop run should the fitted `actuator` block
be copied into `configs/vehicles/truckdrive_calibration_v2.yaml` and `actuator.calibrated`
changed to `true`. Keep the original fit report and closed-loop output with the
experiment record.

## 6. TruckDrive trajectory consistency validation

The existing P3 diagnostic compares TruckDrive Cab/Trailer reference poses
against TruckSim replay. It requires the corresponding P1/P2 datasets, all
required semantic Export mappings, accepted actuator parameters, and verified
Cab/Trailer reference-point offsets.

```bash
python -m scripts.truckdrive_calibration.run consistency --preflight-only
python -m scripts.truckdrive_calibration.run consistency --num-windows 4
```

The diagnostic writes per-window raw Export vectors, reconstructed local
Cab/Trailer poses, metrics and plots. Reference offsets remain marked
provisional until the exported TruckSim reference points have been checked
against the TruckDrive bounding-box-center reference.

## 7. Tests and native limitations

Offline contract tests:

```bash
python -m pytest -q tests/test_truckdrive_actuator_calibration_v2.py
python -m compileall -q truckdrive_runtime scripts/truckdrive_calibration
```

These tests use a fake VS API. They validate vector dimensions, import scaling,
export decoding, controller limits and numerical fitting. They do not load the
TruckSim DLL. Actual DLL integration must be run on the Windows host with the
exact TruckSim model and license. `native_terminate` remains disabled by
default because the project documents a shutdown crash risk for the current
TruckSim 2016.1 solver DLL.
