"""Command-line interface for LocalAI Scout."""

from __future__ import annotations

import json
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from localai_scout import __version__
from localai_scout.compatibility import assess_llm_fit
from localai_scout.estimator import estimate_llm_memory
from localai_scout.hardware import scan_hardware

app = typer.Typer(
    name="scout",
    help="Understand your hardware and plan local AI workloads.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def version() -> None:
    """Show the installed version."""
    console.print(f"LocalAI Scout {__version__}")


@app.command()
def scan(
    as_json: Annotated[bool, typer.Option("--json", help="Print the full JSON profile.")] = False,
    output: Annotated[str | None, typer.Option("--output", help="Write JSON to this path.")] = None,
) -> None:
    """Detect CPU, memory, operating system, GPUs and available runtimes."""
    profile = scan_hardware()
    rendered = json.dumps(profile.to_dict(), indent=2)
    if output:
        with open(output, "w", encoding="utf-8") as file:
            file.write(rendered + "\n")
        console.print(f"Hardware report written to {output}")
    if as_json:
        console.print(rendered)
        return

    table = Table(title="LocalAI Scout · Hardware profile")
    table.add_column("Component", style="cyan")
    table.add_column("Detected value")
    table.add_row("Operating system", f"{profile.system} {profile.release}")
    table.add_row("Architecture", profile.machine)
    table.add_row("Processor", profile.processor or "Unknown")
    table.add_row("CPU cores", f"{profile.physical_cores or '?'} physical / {profile.logical_cores} logical")
    table.add_row("System RAM", f"{profile.ram_total_mb / 1024:.1f} GiB total")
    table.add_row("Available RAM", f"{profile.ram_available_mb / 1024:.1f} GiB")
    if profile.gpus:
        for gpu in profile.gpus:
            memory = (
                f"{gpu.memory_total_mb} MB ({gpu.memory_type})"
                if gpu.memory_total_mb is not None
                else f"Unknown ({gpu.memory_type})"
            )
            table.add_row(f"{gpu.vendor} GPU", f"{gpu.name} · {memory}")
    else:
        table.add_row("GPU", "No supported GPU adapter detected")
    table.add_row("Runtimes", ", ".join(profile.runtimes) or "None detected")
    console.print(table)


@app.command()
def estimate(
    parameters: Annotated[float, typer.Option(help="Model parameters, in billions.")],
    bits: Annotated[int, typer.Option(help="Approximate weight precision in bits.")],
    context: Annotated[int, typer.Option(help="Context length in tokens.")],
    layers: Annotated[int, typer.Option(help="Transformer layer count.")],
    kv_heads: Annotated[int, typer.Option(help="Number of key/value heads.")],
    head_dim: Annotated[int, typer.Option(help="Attention head dimension.")],
    json_output: Annotated[bool, typer.Option("--json", help="Print machine-readable JSON.")] = False,
) -> None:
    """Estimate weights, KV cache, runtime overhead and safety reserve."""
    try:
        result = estimate_llm_memory(parameters, bits, context, layers, kv_heads, head_dim)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if json_output:
        console.print_json(json.dumps(result.to_dict()))
        return
    table = Table(title="Estimated memory budget")
    table.add_column("Category")
    table.add_column("GB", justify="right")
    for label, value in (
        ("Weights", result.weights_gb),
        ("KV cache", result.kv_cache_gb),
        ("Runtime overhead allowance", result.runtime_overhead_gb),
        ("Safety reserve", result.safety_reserve_gb),
        ("Estimated total", result.total_gb),
    ):
        table.add_row(label, f"{value:.2f}")
    console.print(table)
    console.print("[dim]Planning estimate only; actual runtime usage may differ.[/dim]")


@app.command()
def recommend(
    parameters: Annotated[float, typer.Option(help="Model parameters, in billions.")],
    bits: Annotated[int, typer.Option(help="Approximate weight precision in bits.")],
    context: Annotated[int, typer.Option(help="Context length in tokens.")],
    layers: Annotated[int, typer.Option(help="Transformer layer count.")],
    kv_heads: Annotated[int, typer.Option(help="Number of key/value heads.")],
    head_dim: Annotated[int, typer.Option(help="Attention head dimension.")],
    json_output: Annotated[bool, typer.Option("--json", help="Print machine-readable JSON.")] = False,
) -> None:
    """Estimate an LLM memory budget and assess likely hardware placement."""
    try:
        estimate_result = estimate_llm_memory(
            parameters, bits, context, layers, kv_heads, head_dim
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    assessment = assess_llm_fit(estimate_result, scan_hardware())
    payload = {
        "estimate": estimate_result.to_dict(),
        "assessment": assessment.to_dict(),
    }
    if json_output:
        console.print_json(json.dumps(payload))
        return

    table = Table(title="LocalAI Scout · Compatibility assessment")
    table.add_column("Field")
    table.add_column("Result")
    table.add_row("Recommendation", assessment.status.replace("_", " ").title())
    table.add_row("Suggested placement", assessment.placement)
    table.add_row("Estimated requirement", f"{assessment.required_gib:.2f} GiB")
    table.add_row(
        "Compared memory budget",
        f"{assessment.available_gib:.2f} GiB"
        if assessment.available_gib is not None else "Unknown",
    )
    table.add_row("Device", assessment.device or "System RAM / CPU")
    table.add_row("Confidence", assessment.confidence)
    console.print(table)
    console.print("\\n[bold]Why this result?[/bold]")
    for reason in assessment.reasons:
        console.print(f" • {reason}")
    console.print(
        "\\n[dim]Planning estimate only. Runtime support, other processes, "
        "architecture-specific buffers and actual offloading behavior can change the result.[/dim]"
    )


if __name__ == "__main__":
    app()
