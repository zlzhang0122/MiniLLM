"""Cooperative training limits. Queue time and post-training evaluation are excluded."""
import math
import threading
import time


def remaining(plan, state):
    limits = {}
    for key, unit in (("train_seconds", 1), ("gpu_hours", 3600)):
        maximum = plan.get("max_" + key)
        if maximum is not None:
            limits[key] = (maximum - state[key]) * unit
    if plan.get("max_cost") is not None:
        seconds = (plan["max_cost"] / plan["gpu_hour_price"] - state["gpu_hours"]) * 3600
        limits["gpu_hours"] = min(limits.get("gpu_hours", math.inf), seconds)
    return limits


def duration(limits, cards):
    seconds = limits.get("train_seconds", math.inf)
    if cards:
        seconds = min(seconds, limits.get("gpu_hours", math.inf) / cards)
    return seconds


def start(folder, state, stack):
    allocation = state["allocation"]
    devices = allocation.get("devices") or [allocation["device"]]
    cards = sum(d.startswith("cuda") for d in devices)
    seconds = duration(state["budget"], cards)
    state["meter"] = dict(start=time.monotonic(), cards=cards, seconds=seconds if math.isfinite(seconds) else None)
    if seconds < threading.TIMEOUT_MAX:
        timer = threading.Timer(seconds, (folder / "budget-stop").touch)
        timer.daemon = True
        timer.start()
        stack.callback(timer.cancel)


def finish(state):
    meter = state.pop("meter")
    elapsed = time.monotonic() - meter["start"]
    state.update(train_seconds=elapsed, gpu_hours=elapsed * meter["cards"] / 3600,
                 budget_exhausted=meter["seconds"] is not None and elapsed >= meter["seconds"])
