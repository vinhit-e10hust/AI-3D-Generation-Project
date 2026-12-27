"""Offline HTML report with no plotting or web dependencies."""
from html import escape
from pathlib import Path

def fmt(value, suffix=""):
    return "N/A" if value is None else f"{value:.2f}{suffix}"

def bar(value):
    if value is None:
        return "N/A"
    return f'<div class="bar"><span style="width:{max(0,min(100,value)):.2f}%"></span></div>{value:.2f}%'

def render_dashboard(summaries):
    def label(r):
        path = Path(r["experiment"])
        return escape(f"{path.parent.name} / {r['model']} / {r['device']} / {r['steps']} steps / guidance {r['guidance_scale']}")
    def rows(scope):
        return "".join(
            "<tr><td>" + label(r) + "</td><td>" + escape(r["category"] or "All") + "</td>"
            f"<td>{r['successful']}/{r['planned']}</td><td>{r['failed']}</td><td>{r['incomplete']}</td>"
            f"<td>{bar(r['zero_boundary_pct'])}</td><td>{fmt(r['mean_boundary_ratio_pct'],'%')}</td>"
            f"<td>{bar(r['basic_pass_pct'])}</td><td>{fmt(r['nonmanifold_pct'],'%')}</td>"
            f"<td>{fmt(r['median_generation_seconds'],' s')}</td></tr>"
            for r in summaries if r["scope"] == scope
        )
    header = "<thead><tr><th>Experiment / configuration</th><th>Group</th><th>Success / planned</th><th>Failed</th><th>Incomplete</th><th>Zero boundary</th><th>Mean boundary ratio</th><th>Basic pass</th><th>Non-manifold present</th><th>Median generation</th></tr></thead>"
    sections = "".join(f'<section><h2>{title}</h2><div class="scroll"><table>{header}<tbody>{rows(scope)}</tbody></table></div></section>'
                       for title, scope in (("Overall", "overall"), ("By complexity", "category"), ("By prompt", "prompt")))
    return """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Mesh evaluation report</title>
<style>body{font:15px system-ui,sans-serif;background:#f5f7fa;color:#152735;margin:0;padding:28px}main{max-width:1450px;margin:auto}h1{margin:0 0 12px;font-size:28px}h2{font-size:20px}section{background:white;border:1px solid #dce2e8;border-radius:12px;padding:18px;margin:20px 0}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:left;padding:10px;border-bottom:1px solid #e7edf1;vertical-align:top}th{background:#eef3f6}td:first-child{min-width:190px}.bar{width:90px;background:#e3ebed;height:8px;border-radius:4px;overflow:hidden;margin:4px 0}.bar span{display:block;height:100%;background:#138579}.note{max-width:900px;color:#435667;line-height:1.5}</style></head><body><main><h1>3D mesh topology evaluation</h1>
<p class="note">Topology percentages use successful jobs only; failed and incomplete jobs are shown separately, not treated as valid closed meshes. Generation time is sampling plus decoding and excludes shared model initialization. Zero boundary does not certify a valid solid. Compare only matched prompts, seeds, settings and hardware; prompt fidelity is not evaluated here.</p>""" + sections + "</main></body></html>"
