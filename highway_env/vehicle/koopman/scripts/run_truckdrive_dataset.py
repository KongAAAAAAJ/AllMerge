"""CLI entry point for the independent TruckDrive Cab/Trailer dataset."""
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from highway_env.vehicle.koopman.data.collect_truckdrive import main

if __name__ == "__main__":
    raise SystemExit(main())
