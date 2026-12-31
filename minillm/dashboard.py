"""Read-only projections for the authenticated management console."""
from pathlib import Path
from types import SimpleNamespace

from . import dispatch, jobs, registry, resources, services, tenants


def fields(row, *keys):
    return {key: row[key] for key in keys if key in row}


def experiments(root):
    for path in sorted((root / ".experiments").glob("*/status.json")):
        state = jobs.read_status(path.parent)
        yield dict(name=path.parent.name, metric=state["plan"]["metric"],
                   trials=len(state["plan"]["trials"]),
                   results=[fields(row, "job_id", "status", "scores", "parameters") for row in state["results"]],
                   **fields(state, "status", "ranking", "best", "current", "activated", "error"))


def graphs(root):
    for path in sorted((root / ".dags").glob("*/status.json")):
        state = jobs.read_status(path.parent)
        plan = state["plan"]
        nodes = []
        for name in plan["order"]:
            row = state["nodes"][name]
            nodes.append(dict(name=name, **fields(plan["nodes"][name], "needs", "when", "retries", "priority", "retry_delay_seconds"),
                              **fields(row, "job_id", "status", "source", "phase", "retry_at"),
                              history=[fields(h, "job_id", "status", "error") for h in row["history"]]))
        yield dict(name=path.parent.name, status=state["status"], nodes=nodes)


def snapshot(gateway, user, role, allowed):
    root = gateway.root / "jobs"
    db = gateway.root / "registry.sqlite" if gateway.tenant else Path(registry.DEFAULT_REGISTRY)
    models = registry.versions(db) if db.is_file() else {}
    tasks = []
    for state in jobs.list_jobs(root):
        plan = state["plan"]
        # The training worker publishes its checkpoint before releasing the resume lock.
        phase = state["status"]
        if phase in ("paused", "failed") and dispatch.alive(Path(plan["directory"])):
            phase = "pausing" if phase == "paused" else "stopping"
        tasks.append(dict(status=phase, **fields(plan, "job_id", "stage", "architecture", "device", "world_size"),
                          **fields(state, "progress", "loss", "error", "pause_requested", "cancel_requested"),
                          can_resume="budget" not in state and bool(state.get("checkpoint")) and ("workflow" not in plan or role == "operator"),
                          workflow=state.get("workflow", {}).get("status")))
    servers = services.list_services(SimpleNamespace(services_dir=gateway.root / "services"))
    inventory = resources.inventory(root)
    if gateway.tenant:
        inventory["quota"] = dict(**fields(tenants.limits(root), "max_running", "max_gpus"),
                                  reserved_gpus=tenants.in_use(root))
    return dict(user=user, role=role, tenant=gateway.tenant, actions=sorted(allowed.intersection(gateway.catalog)),
                jobs=tasks, queue=dispatch.show(SimpleNamespace(jobs_dir=root)), resources=inventory,
                models=[fields(m, "name", "created", "active", "aliases", "kind", "architecture")
                        for m in reversed(list(models.values()))],
                services=[fields(s, "name", "status", "deployment") for s in servers],
                experiments=list(experiments(root)), dags=list(graphs(root)))
