"""Typer command line entry point."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from xai_vit.config import AppConfig, load_config

app = typer.Typer(
    name="xai-vit",
    help="Reproducible explainability experiments for ViT-B/16.",
    no_args_is_help=True,
)

ConfigPath = Annotated[
    Path,
    typer.Option("--config", exists=True, dir_okay=False, readable=True, help="YAML config."),
]


def _config(path: Path) -> AppConfig:
    try:
        return load_config(path)
    except ValueError as exc:
        typer.echo(f"Configuration error: {exc}", err=True)
        raise typer.Exit(code=2) from exc


@app.command()
def subsample(config: ConfigPath) -> None:
    """Create the deterministic ImageNet validation subsample."""

    from xai_vit.pipeline import create_subsample

    create_subsample(_config(config))


@app.command()
def explain(
    config: ConfigPath,
    methods: Annotated[str | None, typer.Option(help="Comma-separated explainer names.")] = None,
    n_images: Annotated[int | None, typer.Option("--n-images", min=1)] = None,
    resume: Annotated[bool, typer.Option(help="Skip cached attributions.")] = False,
) -> None:
    """Generate attribution maps and predictions."""

    from xai_vit.pipeline import explain_images

    selected = methods.split(",") if methods else None
    explain_images(_config(config), methods=selected, n_images=n_images, resume=resume)


@app.command()
def evaluate(
    config: ConfigPath,
    methods: Annotated[str | None, typer.Option(help="Comma-separated explainer names.")] = None,
    n_images: Annotated[int | None, typer.Option("--n-images", min=1)] = None,
) -> None:
    """Evaluate cached attribution maps with insertion/deletion curves."""

    from xai_vit.pipeline import evaluate_images

    selected = methods.split(",") if methods else None
    evaluate_images(_config(config), methods=selected, n_images=n_images)


@app.command()
def report(config: ConfigPath) -> None:
    """Create statistics and report figures."""

    from xai_vit.pipeline import build_report

    build_report(_config(config))


@app.command()
def walkthrough(
    image: Annotated[Path, typer.Option("--image", exists=True, dir_okay=False, readable=True)],
    out: Annotated[Path, typer.Option("--out")],
    config: ConfigPath = Path("configs/default.yaml"),
) -> None:
    """Render per-stage walkthrough images for one input."""

    from xai_vit.pipeline import create_walkthrough

    create_walkthrough(_config(config), image=image, out=out)


@app.command("demo-cache")
def demo_cache(
    image: Annotated[Path, typer.Option("--image", exists=True, dir_okay=False, readable=True)],
    config: ConfigPath = Path("configs/demo.yaml"),
    methods: Annotated[
        str | None, typer.Option(help="Comma-separated explainer names for the cached profile.")
    ] = None,
    gallery_id: Annotated[
        str, typer.Option(help="Stable name for this curated bundled gallery image.")
    ] = "original-cat",
    title: Annotated[
        str | None, typer.Option(help="Optional short display title for the recent-images view.")
    ] = None,
    description: Annotated[
        str | None, typer.Option(help="Optional short description for the recent-images view.")
    ] = None,
) -> None:
    """Precompute a complete, non-benchmark gallery result for instant demo loading."""

    from xai_vit.demo_cache import precompute_gallery_cache

    selected = [name.strip() for name in methods.split(",")] if methods else None
    if selected is not None and (not selected or any(not name for name in selected)):
        typer.echo("--methods must be a non-empty comma-separated method list.", err=True)
        raise typer.Exit(code=2)

    def report_progress(method: str, completed: int, total: int) -> None:
        typer.echo(f"{method}: completed {completed}/{total}")

    try:
        outcome = precompute_gallery_cache(
            _config(config),
            image,
            methods=selected,
            gallery_id=gallery_id,
            display_name=title,
            description=description,
            progress=report_progress,
        )
    except ValueError as exc:
        typer.echo(f"Demo cache error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    state = "Reused" if outcome.reused else "Wrote"
    typer.echo(f"{state} presentation-only gallery cache: {outcome.path}")


@app.command("run-all")
def run_all(config: ConfigPath) -> None:
    """Run the configured pipeline in protocol order."""

    from xai_vit.pipeline import run_all as _run_all

    _run_all(_config(config))


def main() -> None:
    app()


if __name__ == "__main__":
    main()
