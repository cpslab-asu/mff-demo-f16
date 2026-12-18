import logging

from numpy import array, array2string, pi
from rich.console import Console
from rich.table import Table
from staliro import TestOptions, staliro
from staliro.specifications import Banquo

from .model import Model
from .optimizer import Optimizer
from .simulation import configurations


def main() -> None:
    logging.basicConfig(level=logging.DEBUG)

    model = Model(system_vars={"phi", "theta", "psi", "alt", "vt"})
    optimizer = Optimizer(tasks=configurations())
    spec = Banquo.parse_stl("always (alt >= 0)")
    options = TestOptions(
        static_inputs={
            "alt": (1200, 2400),
            "vt": (500, 700),
            "phi": pi / 4 + array([-pi / 10, pi / 20]),
            "theta": -pi / 2 * 0.8 + array([0, pi / 10]),
            "psi": -pi / 4 + array([-pi / 4, pi / 4]),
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
                    variances = array2string(cluster.variances, precision=2)
                    means = array2string(cluster.means, precision=2)
                    table.add_row(means, variances)

                console.print(table)






if __name__ == "__main__":
    main()
