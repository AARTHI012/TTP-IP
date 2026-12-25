"""
plant_simulator.py
--------------------
Stands in for the real-time OPC-UA/MQTT/Kafka ingestion layer. Produces one
plausible sensor tick per call, holding degradation state in memory across
calls so a running server behaves like a live, slowly-degrading unit.

Swap this module for a real Kafka consumer in production; the rest of the
backend (model_service, app.py) only depends on the dict shape returned by
`tick()`, not on how it was produced.
"""

import time
import random


class PlantSimulator:
    def __init__(self, seed: int = 11):
        self.rng = random.Random(seed)
        self.t = 0
        self.speed_setpoint = 3000
        self.equipment_wear = {
            "turbine": 0.0,
            "boiler": 0.0,
            "genr": 0.0,
            "pump": 0.0,
            "transformer": 0.0,
            "condenser": 0.0,
        }
        # drift rates -> how fast each component accumulates wear per tick
        self.drift = {
            "turbine": 0.0021, "boiler": 0.0009, "genr": 0.0004,
            "pump": 0.0031, "transformer": 0.0006, "condenser": 0.0011,
        }

    def tick(self) -> dict:
        self.t += 1
        for k in self.equipment_wear:
            self.equipment_wear[k] = min(1.0, self.equipment_wear[k] + self.drift[k])

        # occasional bearing-wear "event window" for demo purposes so the
        # anomaly detector has something real to catch during a live demo
        event_active = (self.t % 55 > 40) and (self.t % 55 < 52)
        event_bump = (self.t % 55 - 40) * 0.35 if event_active else 0.0

        speed_dev = (self.speed_setpoint - 3000) / 3000

        vibration = (2.0 + self.equipment_wear["turbine"] * 9
                     + abs(speed_dev) * 3
                     + self.rng.gauss(0, 0.15) + event_bump)
        bearing_temp = 65 + self.equipment_wear["turbine"] * 30 + self.rng.gauss(0, 1.5)
        boiler_temp = 540 + self.equipment_wear["boiler"] * 10 + self.rng.gauss(0, 2.5)
        steam_pressure = 150 - self.equipment_wear["boiler"] * 8 + self.rng.gauss(0, 1.0)
        gen_load = 90 + self.rng.gauss(0, 2) + 3 * (0.5 - abs(speed_dev))
        coal_feed = 42 + self.rng.gauss(0, 1.2)

        return {
            "t": self.t,
            "timestamp": time.time(),
            "gen_load_pct": round(gen_load, 2),
            "coal_feed_tph": round(coal_feed, 2),
            "turbine_vibration_mms": round(vibration, 3),
            "boiler_temp_c": round(boiler_temp, 2),
            "steam_pressure_bar": round(steam_pressure, 2),
            "bearing_temp_c": round(bearing_temp, 2),
            "speed_setpoint_rpm": self.speed_setpoint,
            "equipment_wear": dict(self.equipment_wear),
        }

    def set_speed(self, rpm: int):
        self.speed_setpoint = rpm
