"""
app.py
-------
TTP-IP backend API. Run with:

    uvicorn app:app --reload --port 8000

Endpoints:
    GET  /telemetry        -> latest simulated sensor reading
    GET  /health            -> per-equipment health score + RUL (turbine uses
                                trained models; others use labeled heuristic)
    POST /optimize           -> {"speed_rpm": int} -> recommended setpoint +
                                efficiency/wear trade-off
    POST /assistant/ask       -> {"question": str} -> grounded natural-language
                                answer referencing live model outputs
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from plant_simulator import PlantSimulator
import model_service as ms

app = FastAPI(title="TTP-IP Backend", version="0.1.0")

# Allow the static dashboard (opened as a local file or from any dev server)
# to call this API directly. Tighten this to specific origins in production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

sim = PlantSimulator()

# alarm log kept in memory for the demo session
_alarms: list[dict] = []
_alarm_seq = 0


def _log_alarm(sev: str, title: str, cause: str):
    global _alarm_seq
    if _alarms and _alarms[0]["title"] == title and sim.t - _alarms[0]["t"] < 6:
        return
    _alarm_seq += 1
    _alarms.insert(0, {"id": _alarm_seq, "sev": sev, "title": title, "cause": cause, "t": sim.t})
    del _alarms[12:]


class OptimizeRequest(BaseModel):
    speed_rpm: int


class AssistantRequest(BaseModel):
    question: str


def _current_health_snapshot() -> dict:
    reading = sim.tick()
    turbine_result = ms.score_turbine(reading)

    if turbine_result["is_outlier"]:
        sev = "critical" if turbine_result["health"] < 55 else "warning"
        _log_alarm(
            sev,
            "Turbine bearing wear-signature detected",
            f"Anomaly score {turbine_result['anomaly_score']} — Isolation Forest flags this "
            f"reading as outside the learned healthy envelope, consistent with early bearing wear.",
        )

    equipment = {"turbine": turbine_result}
    for name, wear in reading["equipment_wear"].items():
        if name == "turbine":
            continue
        equipment[name] = ms.score_heuristic_equipment(name, wear)

    return {"reading": reading, "equipment": equipment}


@app.get("/telemetry")
def telemetry():
    snap = _current_health_snapshot()
    return snap["reading"]


@app.get("/health")
def health():
    snap = _current_health_snapshot()
    return {"equipment": snap["equipment"], "alarms": _alarms}


def _evaluate_setpoint(rpm: int, base: int = 3000) -> dict:
    dev = (rpm - base) / base
    eff_delta = (-((dev * 8) ** 2) + abs(dev) * 0.4) * 100
    wear_delta = abs(dev) * 14 * 100
    return {"eff_delta_pct": round(eff_delta, 3), "wear_delta_pct": round(wear_delta, 3)}


def _recommend_setpoint(turbine_health: float) -> int:
    if turbine_health < 70:
        return 2950
    if turbine_health > 95:
        return 3010
    return 3000


@app.post("/optimize")
def optimize(req: OptimizeRequest):
    snap = _current_health_snapshot()
    turbine_health = snap["equipment"]["turbine"]["health"]
    recommended = _recommend_setpoint(turbine_health)
    tradeoff = _evaluate_setpoint(req.speed_rpm)

    if recommended < 3000:
        reason = (
            f"Turbine bearing health is {turbine_health:.0f}% with an elevated anomaly score. "
            f"Recommend easing the setpoint to {recommended} RPM — a small efficiency trade for "
            f"reduced bearing wear rate and extended remaining useful life."
        )
    elif recommended > 3000:
        reason = (
            f"Turbine bearing health is strong ({turbine_health:.0f}%) and no anomaly is flagged. "
            f"Recommend nudging the setpoint to {recommended} RPM to capture a small efficiency gain."
        )
    else:
        reason = (
            f"Current setpoint is already the best trade-off given present equipment health "
            f"({turbine_health:.0f}%). No change recommended."
        )

    return {
        "current_setpoint_rpm": sim.speed_setpoint,
        "recommended_setpoint_rpm": recommended,
        "requested_setpoint_rpm": req.speed_rpm,
        "tradeoff_at_requested_setpoint": tradeoff,
        "reasoning": reason,
    }


@app.post("/assistant/ask")
def assistant_ask(req: AssistantRequest):
    """
    Rule-based NLU grounded in live model outputs. This is the seam to swap
    in an LLM call (e.g. Claude API with function-calling into /telemetry,
    /health, /optimize) for production — the response contract stays the
    same: a natural-language string.
    """
    q = req.question.lower()
    snap = _current_health_snapshot()
    eq = snap["equipment"]
    reading = snap["reading"]

    if "vibrat" in q or ("turbine" in q and "why" in q):
        t = eq["turbine"]
        verdict = (
            "the anomaly model flags this as an early bearing-wear signature, not sensor noise"
            if t["is_outlier"] else "this is within the model's learned healthy envelope"
        )
        answer = (
            f"Turbine bearing health is {t['health']}% with vibration at "
            f"{reading['turbine_vibration_mms']} mm/s (anomaly score {t['anomaly_score']}). {verdict.capitalize()}."
        )
    elif "efficien" in q:
        avg_health = sum(v["health"] for v in eq.values()) / len(eq)
        rec = _recommend_setpoint(eq["turbine"]["health"])
        answer = (
            f"Average equipment health is {avg_health:.0f}%. The AI-recommended turbine setpoint is "
            f"{rec} RPM against the current {reading['speed_setpoint_rpm']} RPM — see the optimization "
            f"panel for the full efficiency-vs-wear trade-off."
        )
    elif "maintenance" in q or "priority" in q:
        ranked = sorted(eq.items(), key=lambda kv: kv[1]["rul_days"])[:3]
        answer = "Maintenance priority by remaining useful life: " + "; ".join(
            f"{i+1}. {name} — {v['rul_days']} days (health {v['health']}%)" for i, (name, v) in enumerate(ranked)
        )
    elif "transformer" in q:
        v = eq["transformer"]
        answer = f"Transformer health is {v['health']}% with an estimated RUL of {v['rul_days']} days."
    elif "boiler" in q:
        v = eq["boiler"]
        answer = (
            f"Boiler health is {v['health']}% (RUL {v['rul_days']} days). Current temperature "
            f"{reading['boiler_temp_c']}°C at {reading['steam_pressure_bar']} bar."
        )
    elif "pump" in q:
        v = eq["pump"]
        answer = f"Feed water pump health is {v['health']}%, RUL {v['rul_days']} days."
    elif "alert" in q or "alarm" in q:
        answer = (
            f"There are {len(_alarms)} active alarm cluster(s)." if _alarms
            else "No active anomaly clusters. All equipment within nominal statistical bands."
        )
    else:
        answer = (
            "I track live telemetry, model-derived equipment health/RUL, and optimizer "
            "recommendations. Try asking about vibration, efficiency, maintenance priority, "
            "or a specific component like transformer, boiler, or pump."
        )

    return {"answer": answer}


@app.get("/")
def root():
    return {"status": "ok", "service": "TTP-IP backend", "docs": "/docs"}
