"""Command line: `churnlab <stage>`. `churnlab all` reproduces every report from scratch."""

from __future__ import annotations

import typer

from churnlab import pipeline
from churnlab.config import load_config

app = typer.Typer(add_completion=False, help="Customer Churn & Retention Lab pipeline")


@app.command()
def generate(config: str = typer.Option(None, help="path to config YAML")):
    """Generate the synthetic subscription world (CLEARLY SIMULATED)."""
    pipeline.stage_generate(load_config(config))


@app.command()
def snapshots(config: str = None):
    """Run the SQL pipeline: weekly (account, Monday) snapshots with point-in-time features and labels."""
    pipeline.stage_snapshots(load_config(config))


@app.command()
def train(config: str = None, families: str = typer.Option(None, help="comma-separated subset")):
    """Tune on validation weeks, refit, score test weeks; fit the calibrated production model."""
    pipeline.stage_train(load_config(config), families.split(",") if families else None)


@app.command()
def calibrate(config: str = None):
    """Refit the production model and re-select its calibration (no model comparison rerun)."""
    from churnlab.pipeline import stage_calibrate

    sel = stage_calibrate(load_config(config))
    typer.echo(f"calibration: {sel['chosen']}")
    for r in sel["cv_table"]:
        typer.echo(
            f"  {r['method']:12s} log-loss {r['log_loss']:.5f}  tail err {r['tail_abs_error']:.4f}  "
            f"call-list weekly err {r['topk_weekly_abs_error']:.2f}  actual/expected {r['topk_actual_over_expected']:.2f}"
            f"{'' if r['rank_preserving'] else '  (reorders the list: not eligible)'}"
        )


@app.command()
def evaluate(config: str = None):
    """Write reports/evaluation_report.md (top-100 performance, leakage audit, error analysis)."""
    pipeline.stage_evaluate(load_config(config))


@app.command()
def benchmark(config: str = None):
    """Real-data benchmark report (KKBox): writes <reports_dir>/benchmark_report.md."""
    from churnlab.evaluation.real_benchmark import stage_benchmark

    stage_benchmark(load_config(config))


@app.command()
def score(
    week: str = typer.Option(None, help="scoring Monday YYYY-MM-DD (default: latest)"),
    config: str = None,
):
    """Produce the Monday top-100 list with reason codes."""
    pipeline.stage_score_week(load_config(config), week)


@app.command()
def experiment(config: str = None, n_sims: int = 300):
    """Design, simulate and analyse the retention experiment (LABELED SIMULATION)."""
    pipeline.stage_experiment(load_config(config), n_sims)


@app.command()
def monitor(config: str = None):
    """Weekly drift (PSI) and realized precision@100."""
    pipeline.stage_monitor(load_config(config))


@app.command("export-dashboards")
def export_dashboards(config: str = None):
    """CSV extracts for Tableau / Power BI."""
    pipeline.stage_export_dashboards(load_config(config))


@app.command("load-postgres")
def load_postgres(config: str = None, url: str = typer.Option(None, envvar="DATABASE_URL")):
    """Load raw tables, weekly lists and experiment assignments into PostgreSQL."""
    from churnlab.db.postgres import load_all

    load_all(load_config(config), url)


@app.command()
def briefs(config: str = None, week: str = None, limit: int = 10):
    """LLM call-prep briefs for the top of this week's list (offline fallback without an API key)."""
    from churnlab.llm.briefs import run_briefs

    run_briefs(load_config(config), week, limit)


@app.command("ticket-text")
def ticket_text(config: str = None):
    """NLP ablation: do ticket-text embedding features improve precision@100?"""
    from churnlab.llm.ticket_features import run_ticket_text_ablation

    run_ticket_text_ablation(load_config(config))


@app.command()
def ask(question: str, config: str = None):
    """Ask the retention-playbook assistant (RAG over docs/playbook + resolved tickets)."""
    from churnlab.llm.rag import PlaybookAssistant

    a = PlaybookAssistant(load_config(config))
    res = a.answer(question)
    typer.echo(res["answer"])
    typer.echo("\nSources: " + ", ".join(res["sources"]))


@app.command("rag-eval")
def rag_eval(config: str = None):
    """Retrieval and answer-quality evaluation of the playbook assistant."""
    from churnlab.llm.evaluation import run_rag_eval

    run_rag_eval(load_config(config))


@app.command("export-demo")
def export_demo(
    config: str = None,
    out: str = typer.Option(None, help="output folder (default: demo/bundle)"),
):
    """Write the data bundle the hosted demo is built from (commit it to update the live site)."""
    from pathlib import Path

    from churnlab.api.demo_bundle import DEFAULT_OUT, export

    m = export(Path(out) if out else DEFAULT_OUT, config)
    typer.echo(
        f"{m['weeks']} weeks, {m['accounts']} accounts, {m['bytes'] / 1e6:.1f} MB -> {m['out']}"
    )


@app.command("build-site")
def build_site(
    out: str = typer.Option(None, help="output folder (default: _site)"),
    bundle: str = typer.Option(None, help="data bundle (default: demo/bundle)"),
):
    """Build the hosted demo: the dashboard as a static site (GitHub Pages runs this on each push)."""
    from pathlib import Path

    from churnlab.api.static_site import BUNDLE, DEFAULT_SITE, build

    m = build(Path(out) if out else DEFAULT_SITE, Path(bundle) if bundle else BUNDLE)
    typer.echo(
        f"{m['weeks']} weeks, {m['accounts']} accounts, {m['files']} files, "
        f"{m['bytes'] / 1e6:.1f} MB -> {m['out']}"
    )


@app.command("all")
def run_all(config: str = None, n_sims: int = 300):
    """Reproduce everything: data -> snapshots -> models -> reports -> experiment -> monitoring."""
    cfg = load_config(config)
    pipeline.stage_generate(cfg)
    pipeline.stage_snapshots(cfg)
    pipeline.stage_train(cfg)
    pipeline.stage_evaluate(cfg)
    pipeline.stage_score_week(cfg, None)
    pipeline.stage_experiment(cfg, n_sims)
    pipeline.stage_monitor(cfg)
    pipeline.stage_export_dashboards(cfg)


if __name__ == "__main__":
    app()
