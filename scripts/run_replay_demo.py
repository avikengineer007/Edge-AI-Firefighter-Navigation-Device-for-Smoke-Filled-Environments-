"""Laptop replay/mock demo (no hardware required)."""

from __future__ import annotations

import argparse
import cv2
from ffnav.app import FirefighterNavApp
from ffnav.config import load_config
from ffnav.drivers.radar import MockRadarDriver
from ffnav.drivers.thermal import MockThermalDriver


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline mock/replay demo.")
    parser.add_argument("--scenario", default="person", choices=["normal", "person", "fire", "saturated"])
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--gui", action="store_true", help="Show OpenCV window")
    args = parser.parse_args()

    cfg = load_config("configs/default.yaml")
    app = FirefighterNavApp(
        cfg,
        thermal=MockThermalDriver(scenario=args.scenario),
        radar=MockRadarDriver(scenario="close_obstacle" if args.scenario == "fire" else "clear"),
    )
    app.start()
    try:
        for i in range(args.frames):
            dec, lat_ms, vis = app.step(render=args.gui)
            print(f"[{i+1:02d}] cmd={dec.command:<7} reason={dec.reason:<28} lat={lat_ms:.2f} ms")
            if args.gui and vis is not None:
                cv2.imshow("FFNav Prototype", vis)
                if cv2.waitKey(100) & 0xFF == ord("q"):
                    break
    finally:
        app.stop()
        if args.gui:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
