"""Let E. coli cells loose in a slope of food and measure how fast they drift up it (ezgillespz.moving).

    python examples/16_swimming_cells.py [--device cpu|gpu]

Each cell follows four rules. Food caught by its receptors quiets a signal; tags on the receptors (Me) make it busier;
one enzyme (CheR) adds tags while the signal is low, another (CheB) removes them while it is high, so the signal comes
back to where it was; a busy signal makes the motor tumble, and a tumble ends in a new direction at random. Nothing says
"go toward the food". Every event is simulated singly and exactly, although the food a swimming cell meets changes all
the time.

Measured: about 140 CheR, 240 CheB and 14,000 receptors a cell (Li & Hazelbauer 2004), a third of the receptors active
at rest (Shimizu, Tu & Berg 2010), the motor's steepness, power 10 (Cluzel et al. 2000). Published fits: teams of 6, 2 kT
a tag, half on at 0.5 tags a receptor, K = 18.2 uM (inactive) and 2935 uM (active). Chosen: the memory, 20 um/s, runs of
1 s and tumbles of 0.1 s at rest, the cap of 100 a second on the motor, straight runs, one motor for the cell."""
import argparse, math
import numpy as np
import ezgillespz as gg
from ezgillespz import moving

MEMORY = 10.0        # seconds the tags take to catch up with a change in food: try 1, then 100
CELLS = 200
SECONDS = 300.0
SLOPE = "100*exp(x/1000)"        # uM: 100 at the start, doubling every 693 um to the right
FLAT = "100"                     # the same food everywhere

CHER, CHEB, RECEPTORS, SPEED = 140, 240, 14000, 20.0
REST, W = 1 / 3, math.sqrt(10.0)
NET = """begin parameters
    1 kR %r
    2 kB %r
    3 W %r
    4 AK %r
end parameters
begin functions
    1 Signal() 1/(1+exp(12*(0.5-Tags/14000)+6*ln((1+Food/18.2)/(1+Food/(18.2/0.0062)))))
    2 add_tag() kR*(1-Signal())
    3 remove_tag() kB*Signal()/max(Tags,1)
    4 stop_run() min(W*(Signal()/AK)^5,100)
    5 stop_tumble() min(W*(AK/Signal())^5,100)
end functions
begin species
    1 CheR() 140
    2 CheB() 240
    3 Me() 19054
    4 Run() 1
    5 Tumble() 0
    6 Food() 1
end species
begin reactions
    1 1 1,3 add_tag
    2 2,3 2 remove_tag
    3 4 5 stop_run
    4 5 4 stop_tumble
end reactions
begin groups
    1 Tags 3
    2 Food 6
end groups
"""


def cells(field, food_at_start, n, seed, memory=MEMORY, same=False, x=0.0, y=0.0, log=()):
    """The network, the motion, and n cells: counts X and positions P. Each cell has its own enzyme numbers (Poisson;
    same=True: all alike), and starts running, with its tags settled to the food where it starts."""
    flux = RECEPTORS / (memory * REST * (1 - REST) * 12)
    kR, kB = REST * flux / CHER, (1 - REST) * flux / CHEB
    m = gg.NetModel(NET % (kR, kB, W, REST * W ** 0.2), "swimmer")
    rng = np.random.default_rng(seed)
    X = np.tile(m.x0, (n, 1)).astype(np.int32)
    if not same:
        X[:, 0], X[:, 1] = rng.poisson(CHER, n), rng.poisson(CHEB, n)
    rest = kR * X[:, 0] / (kR * X[:, 0] + kB * X[:, 1])                 # where this cell's two enzymes balance
    block = 6 * math.log((1 + food_at_start / 18.2) / (1 + food_at_start / (18.2 / 0.0062)))
    X[:, 2] = np.rint(RECEPTORS * (0.5 + (block - np.log((1 - rest) / rest)) / 12))
    mo = moving.Motion({"Food": field}, SPEED, moving="Run()", turns=[3], log=log)   # reaction 3: a tumble ends
    return m, mo, X, moving.start(n, seed, x, y)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "gpu"))
    device = ap.parse_args().device
    print("%d cells, %g s, memory %g s, swimming at %g um/s" % (CELLS, SECONDS, MEMORY, SPEED))
    for name, field in (("slope of food", SLOPE), ("no slope", FLAT)):
        m, mo, X, P = cells(field, 100.0, CELLS, seed=2027)
        moving.prepare(m, mo, X, P)
        out = moving.make_engine(m, mo, device).segment(X, P, seed=2027, tau=SECONDS, chunks=30)
        assert out["flag"] is None, out["flag"]
        x = out["P"][:, 0]                                               # how far right each cell ended up, um
        print("%-14s drift to the right %5.2f um/s (+- %.2f), tumbles %.2f per s" % (
            name, x.mean() / SECONDS, x.std() / SECONDS / CELLS ** 0.5, out["counts"][:, 2].mean() / SECONDS))
