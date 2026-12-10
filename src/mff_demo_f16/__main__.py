import logging

from matplotlib import pyplot as plt
from numpy import array, pi
from staliro import TestOptions, staliro
from staliro.specifications import Banquo

from .model import Model
from .optimizer import Optimizer
from .simulation import configurations


def main() -> None:
    logging.basicConfig(level=logging.DEBUG)
    model = Model(system_vars={"phi", "theta", "psi"})
    optimizer = Optimizer(tasks=configurations())
    spec = Banquo.parse_stl("always (alt >= 0)")
    options = TestOptions(
        static_inputs={
            "phi": pi / 4 + array([-pi / 20, pi / 30]),
            "theta": -pi / 2 * 0.8 + array([0, pi / 20]),
            "psi": -pi / 4 + array([-pi / 8, pi / 8]),
        },
    )
    result = staliro(model, spec, optimizer, options)
    fig, ax = plt.subplots()
    ax.plot([])
    
    plt.show()


if __name__ == "__main__":
    main()
