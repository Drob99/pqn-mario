"""Build self-contained HTML leaderboards for completed 5M Mario lambda runs.

Run from the repo root: python scripts/build_lambda_5m_leaderboards.py
All scores use the project's S definition: mean stages cleared by episodes
ending in the final 500k environment steps of each seed.
"""
from __future__ import annotations

import csv
import gzip
import html
import json
from datetime import datetime
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/data"
OUT = ROOT / "results/exploratory"
CONDITIONS = (
    ("fixed0", "Fixed λ = 0", "Fixed", "var_lambda/lam0", "runs/var_lambda/lam0"),
    ("fixed035", "Fixed λ = 0.35", "Fixed", "var_lambda/lam035", "runs/var_lambda/lam035"),
    ("fixed050", "Fixed λ = 0.5", "Fixed", "var_lambda/lam050", "runs/var_lambda/lam050"),
    ("fixed065", "Fixed λ = 0.65", "Fixed", "cand5m_pqn/ln_on", "runs/cand5m_pqn/ln_on"),
    ("fixed090", "Fixed λ = 0.9", "Fixed", "var_lambda/lam090", "runs/var_lambda/lam090"),
    ("fixed100", "Fixed λ = 1", "Fixed", "var_lambda/lam100", "runs/var_lambda/lam100"),
    ("staged", "Staged 1 → 0.65 → 0", "Changing", "lambda_decay/57140615/staged",
     "runs/lambda_decay/57140615/staged"),
    ("linear", "Linear 1 → 0.65", "Changing", "lambda_hold/57161535/linear",
     "runs/lambda_hold/57161535/linear"),
    ("cosine", "Cosine 1 → 0.65", "Changing", "lambda_hold/57161537/cosine",
     "runs/lambda_hold/57161537/cosine"),
    ("normal", "Normal near 0.65", "Changing", "lambda_hold/57161538/normal",
     "runs/lambda_hold/57161538/normal"),
    ("onclear", "λ = 1 on clear", "Changing", "lambda_on_clear/57173891/on_clear",
     "runs/lambda_on_clear/57173891/on_clear"),
    ("cosclear", "Cosine + λ = 1 on clear", "Changing",
     "lambda_cosine_on_clear/57180741/cosine_on_clear",
     "runs/lambda_cosine_on_clear/57180741/cosine_on_clear"),
)


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def read_run(data_path: str, summary_path: str, seed: int) -> dict:
    episodes = DATA / data_path / str(seed) / "episodes.csv.gz"
    updates = DATA / data_path / str(seed) / "updates.csv.gz"
    summary_file = ROOT / summary_path / str(seed) / "summary.json"
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    if (summary["total_env_steps"] < 5_000_000 or summary["stopped_nonfinite_at"] is not None
            or summary["guard_events"] != 0 or summary["seed"] != seed):
        raise ValueError(f"Incomplete or invalid 5M seed: {summary_file}")
    with gzip.open(episodes, "rt", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    with gzip.open(updates, "rt", encoding="utf-8", newline="") as stream:
        updates_count = sum(1 for _ in csv.DictReader(stream))
    end = max(int(row["env_steps"]) for row in rows)
    tail = [float(row["stages_cleared"]) for row in rows if int(row["env_steps"]) > end - 500_000]
    if not tail:
        raise ValueError(f"No final-window episodes: {episodes}")
    return {"seed": seed, "steps": summary["total_env_steps"], "episodes_in_window": len(tail),
            "score": mean(tail), "clear_1": sum(value >= 1 for value in tail) / len(tail),
            "updates": updates_count, "job_id": summary["slurm_job_id"],
            "git_commit": summary["git_commit"], "episodes_path": str(episodes.relative_to(ROOT)),
            "updates_path": str(updates.relative_to(ROOT)),
            "summary_path": str(summary_file.relative_to(ROOT))}


def collect() -> dict:
    groups = []
    for key, label, kind, data_path, summary_path in CONDITIONS:
        seeds = [read_run(data_path, summary_path, seed) for seed in (0, 1, 2)]
        groups.append({"key": key, "label": label, "kind": kind, "mean_s": mean(s["score"] for s in seeds),
                       "min_s": min(s["score"] for s in seeds), "max_s": max(s["score"] for s in seeds),
                       "seeds": seeds})
    fixed = next(group for group in groups if group["key"] == "fixed065")
    for group in groups:
        group["delta_vs_fixed065"] = group["mean_s"] - fixed["mean_s"]
        group["seed_pairs_higher"] = sum(a["score"] > b["score"]
                                         for a, b in zip(group["seeds"], fixed["seeds"]))
    return {"captured_at": datetime.now(ZoneInfo("Asia/Riyadh")).isoformat(),
            "metric": "S = mean stages_cleared for episodes ending in (last_episode_step - 500000, last_episode_step]",
            "conditions": groups}


def leaderboard(data: dict, *, changing_only: bool) -> str:
    groups = [group for group in data["conditions"]
              if not changing_only or group["kind"] == "Changing"]
    ranked = sorted(groups, key=lambda group: -group["mean_s"])
    best_changing = max((group for group in data["conditions"] if group["kind"] == "Changing"),
                        key=lambda group: group["mean_s"])
    fixed_ref = next(group for group in data["conditions"] if group["key"] == "fixed065")
    cards = (f"<div class='card'><span>Top changing-λ mean</span><strong>{best_changing['mean_s']:.3f}</strong>"
             f"<span>{esc(best_changing['label'])}</span></div>"
             f"<div class='card'><span>Fixed 0.65 reference</span><strong>{fixed_ref['mean_s']:.3f}</strong>"
             f"<span>mean stages cleared per episode</span></div>"
             f"<div class='card'><span>Completed runs</span><strong>{len(groups) * 3}</strong>"
             f"<span>{len(groups)} methods × 3 seeds × 5M steps</span></div>")
    rows = []
    for rank, group in enumerate(ranked, 1):
        seed_scores = " / ".join(f"{seed['score']:.3f}" for seed in group["seeds"])
        delta = group["delta_vs_fixed065"]
        width = min(100, 100 * group["mean_s"] / 1.4)
        rows.append(f"<tr><td>{rank}</td><td>{esc(group['label'])}<small>{esc(group['kind'])}</small></td>"
                    f"<td><b>{group['mean_s']:.3f}</b><span class='bar' style='width:{width:.1f}%'></span></td>"
                    f"<td>{group['min_s']:.3f}–{group['max_s']:.3f}</td>"
                    f"<td>{delta:+.3f}</td><td>{group['seed_pairs_higher']}/3</td>"
                    f"<td class='seeds'>{seed_scores}</td></tr>")
    title = "Changing-λ 5M leaderboard" if changing_only else "All 5M λ methods leaderboard"
    intro = ("Six completed schedules that change λ during training, ranked by final training score. "
             "The fixed λ = 0.65 result is the reference in the comparison columns."
             if changing_only else
             "Six changing-λ schedules and six fixed-λ settings, each with three completed 5M-step seeds. "
             "The ranking is descriptive; these later schedule comparisons were not pre-registered.")
    sibling = ("lambda-5m-all-methods-leaderboard.html" if changing_only else
               "lambda-5m-changing-schedules-leaderboard.html")
    sibling_label = "all fixed and changing methods" if changing_only else "changing schedules only"
    source_details = []
    for group in ranked:
        links = []
        for seed in group["seeds"]:
            episodes = "../" + seed["episodes_path"].removeprefix("results/")
            updates = "../" + seed["updates_path"].removeprefix("results/")
            summary = "../../" + seed["summary_path"]
            links.append(f"<li>Seed {seed['seed']} (S = {seed['score']:.3f}): "
                         f"<a href='{esc(episodes)}'>episodes</a> · "
                         f"<a href='{esc(updates)}'>updates</a> · "
                         f"<a href='{esc(summary)}'>summary</a></li>")
        source_details.append(f"<details><summary>{esc(group['label'])}</summary><ul>{''.join(links)}</ul></details>")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>
<style>
 :root {{ font-family:system-ui,sans-serif; color:#172b34; background:#f4f7f6; }}
 * {{ box-sizing:border-box; }} body {{ margin:0; }} main {{ max-width:1180px; margin:auto; padding:38px 22px 70px; }}
 h1 {{ font-size:clamp(2rem,4.5vw,3.4rem); letter-spacing:-.05em; margin:6px 0 8px; }}
 h2 {{ margin-top:38px; }} p {{ line-height:1.5; }} .eyebrow {{ color:#246783; font-size:.8rem; font-weight:800;
 letter-spacing:.12em; text-transform:uppercase; }} .lede,.note {{ color:#52646b; max-width:900px; }}
 .cards {{ display:grid; grid-template-columns:repeat(3,1fr); gap:14px; margin:25px 0; }}
 .card {{ background:white; border:1px solid #dce5e5; border-top:5px solid #276984; border-radius:15px; padding:19px; }}
 .card:nth-child(2) {{ border-top-color:#a96943; }} .card:nth-child(3) {{ border-top-color:#66805c; }}
 .card strong {{ display:block; font-size:2rem; margin:3px 0; }} .card span {{ color:#52646b; }}
 .wrap {{ overflow-x:auto; background:white; border:1px solid #dce5e5; border-radius:14px; }}
 table {{ width:100%; min-width:830px; border-collapse:collapse; font-variant-numeric:tabular-nums; }}
 th,td {{ padding:11px 13px; border-bottom:1px solid #e9efee; text-align:right; white-space:nowrap; }}
 th:first-child,td:first-child,th:nth-child(2),td:nth-child(2) {{ text-align:left; }}
 th {{ background:#f9fbfa; color:#597078; text-transform:uppercase; letter-spacing:.04em; font-size:.76rem; }}
 tr:last-child td {{ border-bottom:0; }} tr:hover td {{ background:#f8fbfa; }}
 td small {{ display:block; color:#6a7d80; font-size:.75rem; }} .bar {{ display:inline-block; height:7px;
 max-width:80px; margin-left:8px; vertical-align:middle; border-radius:9px; background:#276984; }}
 .seeds {{ font-size:.85rem; }} a {{ color:#145c77; }} .definitions {{ display:grid; grid-template-columns:1fr 1fr; gap:18px; }}
 .definitions p {{ margin:7px 0; }} code {{ background:#eaf1ef; padding:1px 3px; border-radius:4px; }}
 details {{ border-bottom:1px solid #dce5e5; padding:9px 2px; }} summary {{ cursor:pointer; font-weight:600; }}
 details ul {{ line-height:1.9; margin:8px 0; }}
 @media(max-width:750px) {{ .cards,.definitions {{ grid-template-columns:1fr; }} main {{ padding:25px 14px 60px; }} }}
</style></head><body><main>
<div class="eyebrow">Ibex · completed training · {esc(data['captured_at'])}</div>
<h1>{title}</h1><p class="lede">{intro}</p>
<p class="note">S is mean stages cleared per training episode over each seed's last 500,000 environment steps.
Means give each seed equal weight. Higher is better. <a href="{sibling}">View {sibling_label}</a>.</p>
<div class="cards">{cards}</div>
<div class="wrap"><table><thead><tr><th>Rank</th><th>Method</th><th>Mean S</th><th>Seed range</th>
<th>Δ vs fixed 0.65</th><th>Seed pairs higher</th><th>Seeds 0 / 1 / 2</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<p class="note">The paired count is descriptive. A positive mean alone does not establish a win under the project's
comparison rule; several changing-λ schedules were designed after seeing the fixed sweep.</p>
<h2>What the schedules do</h2><div class="definitions">
<div><p><b>Staged:</b> 1 → 0.65 by 300k steps; hold to 4M; → 0 by 4.5M.</p>
<p><b>Linear and cosine:</b> 1 → 0.65 by 1M steps, then hold.</p>
<p><b>Normal:</b> starts at 1, then samples around 0.65 with shrinking standard deviation.</p></div>
<div><p><b>On clear:</b> fixed 0.65, except an update containing a stage clear uses λ = 1.</p>
<p><b>Cosine + on clear:</b> the cosine ramp plus λ = 1 on clear updates.</p>
<p><b>Fixed settings:</b> one λ value for the whole run.</p></div></div>
<h2>Sources</h2><p class="note">The <a href="lambda-5m-snapshot.json">machine-readable snapshot</a>
lists every run's Slurm job, commit, compressed episodes and updates logs, and summary path.
All 36 seeds completed at least 5M steps with no non-finite stop or 2-1 guard event.
The staged run was already on this branch; the later five schedule variants were exported from their finished Ibex runs.
No checkpoint weights are included. A separate <a href="staged-lambda-vs-fixed-training.pdf">training plot (PDF)</a>
shows the staged schedule against fixed λ = 0.65.</p>
{''.join(source_details)}
</main></body></html>"""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = collect()
    (OUT / "lambda-5m-snapshot.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                                                  encoding="utf-8")
    for only, name in ((False, "lambda-5m-all-methods-leaderboard.html"),
                       (True, "lambda-5m-changing-schedules-leaderboard.html")):
        (OUT / name).write_text(leaderboard(data, changing_only=only), encoding="utf-8")
        print(OUT / name)


if __name__ == "__main__":
    main()
