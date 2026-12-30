import logging

import click
import numpy as np
from rich.console import Console
from rich.table import Table
from staliro import TestOptions, staliro
from staliro.specifications import Banquo

from .model import Model
from .optimizer import Optimizer
from .simulation import configurations


@click.command("mff-demo-rover")
@click.option("--n-initial", type=int, default=100)
@click.option("--budget", type=int, default=350)
@click.option("-v", "--verbose", is_flag=True)
def main(*, n_initial: int, budget: int, verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
    )

    model = Model(system_vars={"phi", "theta", "psi", "alt", "vt"})
    optimizer = Optimizer(tasks=configurations(), n_initial=n_initial, budget=budget)
    spec = Banquo.parse_stl("always (alt >= 0)")
    options = TestOptions(
        static_inputs={
            "alt": (1200, 2400),
            "vt": (500, 700),
            "phi": np.pi / 4 + np.array([-np.pi / 10, np.pi / 20]),
            "theta": -np.pi / 2 * 0.8 + np.array([0, np.pi / 10]),
            "psi": -np.pi / 4 + np.array([-np.pi / 4, np.pi / 4]),
        },
    )

    runs = staliro(model, spec, optimizer, options)
    console = Console()

    for i, run in enumerate(runs):
        console.rule(f"Run {i}")
        for j, iteration in enumerate(run.result.iterations):
            sample_ids = {s.uuid for s in iteration.samples}
            fals = [e for e in run.evaluations if e.inputs.sample.uuid in sample_ids and e.cost < 0]
            console.print(
                f"Iteration {j} contained {len(sample_ids)} samples and {len(fals)} falsifications"
            )

            if len(iteration.clusters) > 0:
                table = Table(title=f"Iteration {j} Centroids")
                table.add_column("Means")
                table.add_column("Covariance")

                for cluster in iteration.clusters:
                    variances = np.array2string(cluster.variances, precision=2)
                    means = np.array2string(cluster.means, precision=2)
                    table.add_row(means, variances)

                console.print(table)


if __name__ == "__main__":
    main()
