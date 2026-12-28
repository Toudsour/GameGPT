"""Expand an image/sequence/backbone design into reproducible training configs."""

import copy
import json
from itertools import product
from pathlib import Path

import torch
import yaml

from .cli import get_config
from .envs import make_screen
from .model import Agent


def designs(plan):
    base = get_config(Path(plan["base"]))
    base["env"]["native"] = True
    base["intrinsic"]["reference_size"] = plan["reference_size"]
    base["train"].update(
        chunk_size=plan["chunk_size"], parameter_limit=plan["parameter_limit"], save_every=40
    )
    cases = [
        (k, c, *r) for k, c, r in product(plan["backbones"], plan["contexts"], plan["resolutions"])
    ]
    screen = make_screen(base["env"])
    shape = screen.observation_space.shape
    actions = int(screen.action_space.n)
    screen.close()
    seen = set()
    for name, context, h, w in cases + plan.get("extra", []):
        key = f"{name}-c{context}-h{h}w{w}"
        if key in seen:
            raise ValueError(f"Duplicate trial {key}")
        seen.add(key)
        width, layers, heads = plan["backbones"][name]
        cfg = copy.deepcopy(base)
        cfg["model"].update(
            context=context,
            width=width,
            layers=layers,
            heads=heads,
            input_size=[h, w],
            visual_grid=plan["visual_grid"],
        )
        if any(a % b for a, b in zip(shape, (h, w), strict=True)):
            raise ValueError("Input must evenly divide the native frame")
        with torch.device("meta"):
            net = Agent(shape, actions, **cfg["model"])
        n = sum(p.numel() for p in net.parameters())
        if n > plan["parameter_limit"]:
            raise ValueError(f"{key} exceeds the parameter limit")
        yield dict(id=key, backbone=name, parameters=n, **cfg["model"]), cfg


def prepare(plan_path, directory):
    plan = yaml.safe_load(plan_path.read_text())
    rows = []
    for row, config in designs(plan):
        rows.append(row)
        for seed in plan["seeds"]:
            config["train"]["seed"] = seed
            path = directory / "configs" / str(seed) / (row["id"] + ".yaml")
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = yaml.safe_dump(config, sort_keys=False)
            if path.exists() and path.read_text() != payload:
                raise FileExistsError(f"Design already exists at {path}")
            path.write_text(payload)
    (directory / "design.json").write_text(json.dumps(dict(plan=plan, trials=rows), indent=2))
    print(
        len(rows),
        "designs, parameters between",
        min(r["parameters"] for r in rows),
        "and",
        max(r["parameters"] for r in rows),
    )


def objective(ranks):
    """40% source, 20% each of three development levels. No game score enters."""
    if len(ranks) != 4 or any(not 0 <= r <= 320 for r in ranks):
        raise ValueError("Expected four coverage ranks in [0, 320]")
    a, b, c, d = ranks
    return (a * a * b * c * d) ** 0.2


def promote(rows, anchor, count, stratified):
    """Cover every factor in round one; keep the strongest source policy in round two."""
    ordered = sorted(rows, key=lambda row: (-row["score"], row["parameters"], row["id"]))
    if anchor not in {row["id"] for row in rows} or len(ordered) < count:
        raise ValueError("Incomplete promotion pool")
    result = [anchor]
    if stratified:
        for factor in ("backbone", "context", "input_size"):
            seen = set()
            for row in ordered:
                key = str(row[factor])
                if key not in seen:
                    seen.add(key)
                    if row["id"] not in result:
                        result.append(row["id"])
    else:
        source = max(ordered, key=lambda row: row["source"])["id"]
        if source != anchor:
            result.append(source)
    if len(result) > count:
        raise ValueError("Not enough slots for the required controls")
    result.extend(row["id"] for row in ordered if row["id"] not in result)
    return result[:count]


def _save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def score(directory, budget, seed, device, workers, include=None):
    """Score completed checkpoints. Re-running picks up new trials and reuses verified hashes."""
    from hashlib import sha256
    from statistics import mean

    from .envs import screen_adapter
    from .envs.pool import Pool
    from .training.selection import measure, read_candidate, visual_rank

    design = json.loads((directory / "design.json").read_text())
    plan = design["plan"]
    k = plan["budgets"].index(budget)
    count = plan["cases"][k]
    workers = min(workers, count)
    if workers <= 0 or count % workers:
        raise ValueError("Workers must divide case count")
    source, *other = plan["development"]
    seed = str(seed)
    dest = directory / "scores" / seed / str(budget)
    dest.mkdir(parents=True, exist_ok=True)
    pool_cfg = None
    records = []
    for trial in design["trials"]:
        key = trial["id"]
        run = directory / "runs" / seed / key
        if include and key not in include:
            continue
        path = (
            run / f"policy-{budget:06d}.pt"
            if k < 2
            else directory / "representatives" / seed / key / "best.pt"
        )
        if not path.is_file():
            continue
        expected = get_config(directory / "configs" / seed / (key + ".yaml"))
        if pool_cfg is None:
            pool_cfg = expected["env"]
        stats = [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines()[:budget]]
        if len(stats) != budget or stats[-1]["iteration"] != budget:
            raise ValueError(f"Budget mismatch at {key}")
        f = dest / (key + ".json")
        digest = sha256(path.read_bytes()).hexdigest()
        record = dict(
            **trial,
            path=str(path),
            sha256=digest,
            budget=budget,
            seed=int(seed),
            cases=count,
            device=device,
            workers=workers,
            train10=mean(s["mean_coverage"] for s in stats[-10:]),
            levels={},
        )
        if f.exists():
            saved = json.loads(f.read_text())
            if any(saved[x] != record[x] for x in record if x != "levels"):
                raise ValueError(f"Score inputs changed at {key}")
            record = saved
        records.append(record)
    if not records:
        raise ValueError("No completed checkpoints at the requested budget")
    starts = screen_adapter(pool_cfg["name"]).start_cases("dev")[:count]
    if len(starts) != count:
        raise ValueError("Development split too small")
    for stage in [source, *other]:
        pending = [r for r in records if stage not in r["levels"]]
        if not pending:
            continue
        env = pool_cfg.copy()
        if stage != source:
            env["validation_stage"] = stage
        with Pool(env, workers, pixels_only=True) as pool:
            for r in pending:
                payload, data = read_candidate(r["path"])
                cfg = data["config"]
                expected = get_config(directory / "configs" / seed / (r["id"] + ".yaml"))
                if (
                    sha256(payload).hexdigest() != r["sha256"]
                    or cfg["env"] != pool_cfg
                    or cfg["model"] != expected["model"]
                    or cfg["intrinsic"] != expected["intrinsic"]
                    or cfg["train"]["seed"] != int(seed)
                    or data["shape"] != pool.shape
                    or data["actions"] != pool.actions
                ):
                    raise ValueError("Checkpoint does not match registered trial")
                model = Agent(pool.shape, pool.actions, **cfg["model"]).to(device).eval()
                model.load_state_dict(data["model"])
                if sum(p.numel() for p in model.parameters()) != r["parameters"]:
                    raise ValueError("Parameter count mismatch")
                scores = measure(pool, model, starts, device, reference_size=plan["reference_size"])
                r["levels"][stage] = dict(**visual_rank(scores), scores=scores)
                _save_json(dest / (r["id"] + ".json"), r)
                print(f"{stage} {r['id']} {r['levels'][stage]['rank']:.2f}", flush=True)
                del model, data, payload
    for r in records:
        ranks = [r["levels"][s]["rank"] for s in plan["development"]]
        g = objective(ranks)
        r.update(source=ranks[0], geometric=g, score=(g + r["train10"]) / 2 if k == 0 else g)
        _save_json(dest / (r["id"] + ".json"), r)
    print(f"Ranked {len(records)} policies at {budget}", flush=True)


def advance(directory, budget, seed):
    design = json.loads((directory / "design.json").read_text())
    plan = design["plan"]
    k = plan["budgets"].index(budget)
    if k >= len(plan["promote"]):
        raise ValueError("Final round has no automatic promotion")
    folder = directory / "scores" / str(seed)
    expected = (
        [r["id"] for r in design["trials"]]
        if not k
        else json.loads((folder / f"advance-{plan['budgets'][k - 1]}.json").read_text())["next"]
    )
    rows = [json.loads((folder / str(budget) / (name + ".json")).read_text()) for name in expected]
    chosen = promote(rows, plan["anchor"], plan["promote"][k], stratified=k == 0)
    report = dict(
        budget=budget,
        next=chosen,
        ranked=[
            {key: r[key] for key in ("id", "parameters", "train10", "source", "geometric", "score")}
            for r in sorted(rows, key=lambda r: -r["score"])
        ],
    )
    path = folder / f"advance-{budget}.json"
    if path.exists() and json.loads(path.read_text()) != report:
        raise ValueError("Promotion already recorded with different scores")
    _save_json(path, report)
    print(chosen)


def _trials(directory, seed, budget, include):
    design = json.loads((directory / "design.json").read_text())
    ids = [t["id"] for t in design["trials"]]
    plan = design["plan"]
    if seed not in plan["seeds"] or not 0 < budget <= plan["budgets"][-1]:
        raise ValueError("Choose a registered seed and a budget within this study")
    if include:
        if len(set(include)) != len(include) or not set(include) <= set(ids):
            raise ValueError("Use distinct trial names listed in design.json")
        return include
    if budget > plan["budgets"][0]:
        prev = max(k for k in plan["budgets"] if k < budget)
        return json.loads(
            (directory / "scores" / str(plan["seeds"][0]) / f"advance-{prev}.json").read_text()
        )["next"]
    return ids


def fit(directory, budget, seed, device, include=None):
    """Run a finite list serially, resuming only from complete update boundaries."""
    from .training.explore import run

    for key in _trials(directory, seed, budget, include):
        dest = directory / "runs" / str(seed) / key
        cfg = get_config(directory / "configs" / str(seed) / (key + ".yaml"))
        if (dest / f"policy-{budget:06d}.pt").is_file():
            print(f"{key} already at {budget}", flush=True)
            continue
        ckpt = dest / "latest.pt"
        current = (
            torch.load(ckpt, map_location="meta", weights_only=True)["iteration"]
            if ckpt.exists()
            else 0
        )
        if current >= budget:
            raise ValueError(f"{key} has passed update {budget} but its snapshot is missing")
        # Keep the same comparison snapshots even when jumping directly to the final budget.
        for end in sorted({140, 350, budget}):
            if current < end <= budget:
                cfg["train"]["updates"] = end
                print(f"Fitting {key} through update {end}", flush=True)
                run(cfg, dest, device, ckpt if ckpt.is_file() else None)
                if (dest / "STOP").exists():
                    return
                if device == "cuda":
                    torch.cuda.empty_cache()


def represent(directory, seed, device, include=None):
    """Choose a representative only on 1-1 development frames, before transfer."""
    from .checkpoint import average_policies
    from .training.selection import rank

    for key in _trials(directory, seed, 360, include):
        run = directory / "runs" / str(seed) / key
        out = directory / "representatives" / str(seed) / key
        if (out / "ranking.json").exists():
            if len(json.loads((out / "ranking.json").read_text())["candidates"]) == 4:
                continue
            raise RuntimeError(f"Incomplete ranking in {out}")
        averaged = run / "average-350-360.pt"
        if not averaged.exists():
            average_policies(run, [350, 360], averaged)
        paths = [run / f"policy-{i:06d}.pt" for i in (320, 350, 360)] + [averaged]
        rank(paths, out, device, 32, 32)


def finalists(directory):
    """Use only development coverage to nominate a control and two challengers."""
    plan = json.loads((directory / "design.json").read_text())["plan"]
    seed = plan["seeds"][0]
    folder = directory / "scores" / str(seed)
    _, second, last = plan["budgets"]
    keys = json.loads((folder / f"advance-{second}.json").read_text())["next"]
    rows = [json.loads((folder / str(last) / (key + ".json")).read_text()) for key in keys]
    ordered = sorted(rows, key=lambda r: (-r["score"], r["parameters"], r["id"]))
    fixed = [plan["anchor"]] + [r["id"] for r in ordered if r["id"] != plan["anchor"]][:2]
    return plan, ordered, fixed


def lock(directory):
    """Before any test scoring, lock the two-seed choice and the original seed's representative."""
    from hashlib import sha256
    from statistics import mean

    plan, rows, fixed = finalists(directory)
    if (directory / "frozen.json").exists():
        raise FileExistsError("The search is already locked.")
    records = []
    for key in fixed:
        trials = []
        for seed in plan["seeds"]:
            path = directory / "scores" / str(seed) / str(plan["budgets"][-1]) / (key + ".json")
            item = json.loads(path.read_text())
            rep = directory / "representatives" / str(seed) / key
            ranking = json.loads((rep / "ranking.json").read_text())
            if (
                sha256((rep / "best.pt").read_bytes()).hexdigest() != item["sha256"]
                or ranking["winner"] != item["sha256"]
                or len(ranking["candidates"]) != 4
                or item["id"] != key
                or item["seed"] != seed
            ):
                raise ValueError("Representative checkpoint mismatch")
            trials.append({k: item[k] for k in ("seed", "path", "sha256", "source", "score")})
        records.append(dict(id=key, mean=mean(t["score"] for t in trials), runs=trials))
    ranked = sorted(records, key=lambda r: -r["mean"])
    best = ranked[0]
    result = dict(
        winner=best["id"],
        primary=best["runs"][0],
        anchor=plan["anchor"],
        first_seed_order=[r["id"] for r in rows],
        ranked=ranked,
        proof="Unweighted mean of development scores over both seeds. Primary weights always from seed one.",
    )
    _save_json(directory / "frozen.json", result)
    print(json.dumps(result, indent=2))
