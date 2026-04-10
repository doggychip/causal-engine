"""CLI for causal-engine."""

import sys
import json

def main():
    try:
        import click
    except ImportError:
        print("CLI requires click. Install with: pip install causal-engine[cli]")
        sys.exit(1)

    @click.group()
    @click.version_option(package_name="causal-engine")
    def cli():
        """causal-engine: Causal inference from the command line."""
        pass

    @cli.group()
    def discover():
        """Discover causal relationships from data."""
        pass

    @discover.command()
    @click.argument("csv_path")
    @click.option("--x", required=True, help="Column name for cause variable")
    @click.option("--y", required=True, help="Column name for effect variable")
    @click.option("--max-lag", default=5, help="Maximum lag to test (default: 5)")
    def granger(csv_path, x, y, max_lag):
        """Run Granger causality test on time series data."""
        import pandas as pd
        from .discovery.granger import granger_causality_test

        data = pd.read_csv(csv_path)
        if x not in data.columns or y not in data.columns:
            click.echo(f"Error: columns '{x}' or '{y}' not found in {csv_path}")
            sys.exit(1)

        f_stat, p_value, best_lag = granger_causality_test(
            data[x].values, data[y].values, max_lag=max_lag
        )
        click.echo(json.dumps({
            "test": "granger",
            "x": x, "y": y,
            "f_statistic": round(f_stat, 4),
            "p_value": round(p_value, 6),
            "best_lag": best_lag,
            "significant": p_value < 0.05,
        }, indent=2))

    @discover.command()
    @click.argument("csv_path")
    @click.option("--alpha", default=0.05, help="Significance level (default: 0.05)")
    @click.option("--columns", default=None, help="Comma-separated column names (default: all)")
    def pc(csv_path, alpha, columns):
        """Learn causal graph structure using the PC algorithm."""
        import pandas as pd
        from .discovery.pc_algorithm import pc_algorithm

        data = pd.read_csv(csv_path)
        variables = columns.split(",") if columns else list(data.columns)

        graph = pc_algorithm(data, variables=variables, alpha=alpha)
        edges = []
        for node_name in graph.nodes:
            node = graph.nodes[node_name]
            for edge in graph.get_edges_from(node_name) if hasattr(graph, 'get_edges_from') else []:
                edges.append({"from": edge.source, "to": edge.target, "type": edge.edge_type.name})

        click.echo(json.dumps({
            "algorithm": "pc",
            "alpha": alpha,
            "nodes": list(graph.nodes.keys()),
            "edges": edges,
        }, indent=2))

    @cli.command()
    @click.argument("csv_path")
    @click.option("--treatment", "-t", required=True, help="Treatment column")
    @click.option("--outcome", "-y", required=True, help="Outcome column")
    @click.option("--adjust", "-a", default=None, help="Comma-separated adjustment set columns")
    @click.option("--method", "-m", default="psm", type=click.Choice(["psm", "ipw", "dr", "dml"]),
                  help="Estimation method (default: psm)")
    def estimate(csv_path, treatment, outcome, adjust, method):
        """Estimate a causal effect from data."""
        import pandas as pd
        from .estimate.base import CausalEstimand
        from .estimate.propensity import PropensityScoreMatching, InverseProbabilityWeighting
        from .estimate.doubly_robust import DoublyRobustEstimator
        from .estimate.dml import DoubleMLEstimator

        data = pd.read_csv(csv_path)
        adjustment_set = set(adjust.split(",")) if adjust else set()

        estimand = CausalEstimand(
            treatment=treatment,
            outcome=outcome,
            adjustment_set=adjustment_set,
        )

        estimators = {
            "psm": PropensityScoreMatching,
            "ipw": InverseProbabilityWeighting,
            "dr": DoublyRobustEstimator,
            "dml": DoubleMLEstimator,
        }

        estimator = estimators[method]()
        result = estimator.estimate(data, estimand)

        click.echo(json.dumps({
            "method": result.method,
            "ate": round(result.value, 4),
            "std_error": round(result.std_error, 4),
            "confidence_interval": [round(x, 4) for x in result.confidence_interval],
            "p_value": round(result.p_value, 6) if result.p_value else None,
        }, indent=2))

    cli()


if __name__ == "__main__":
    main()
