"""Checks of evaluate_gid.idf1 on made-up boxes with known answers (no clip needed): python test_evaluate_gid.py"""
from evaluate_gid import idf1


def box(x):
    return (x, 0, x + 50, 100)


N = 10  # ticks; two people A and B, both seen by both cameras
GT = [[("A", box(0)), ("B", box(200))] for _ in range(2 * N)]  # first N = camera 1, last N = camera 2


def run(pred):
    return round(idf1(list(zip(GT, pred)))["idf1"], 6)


def check(name, got, want):
    assert got == want, f"{name}: got {got}, expected {want}"
    print(f"ok  {name}: {got}")


perfect = [[(1, box(0)), (2, box(200))] for _ in range(2 * N)]
check("perfect", run(perfect), 1.0)
# A is global ID 1 on camera 1 but 3 on camera 2: 10 of A's 20 boxes are wrong -> 2*30/(40+40)
check("cross-camera split of A costs", run(perfect[:N] + [[(3, box(0)), (2, box(200))]] * N), 0.75)
# both people get other IDs on camera 2 -> 2*20/80
check("no cross-camera matching at all", run(perfect[:N] + [[(3, box(0)), (4, box(200))]] * N), 0.5)
# B never detected -> 2*20/(40+20)
check("missed person costs", run([[(1, box(0))]] * (2 * N)), round(40 / 60, 6))
# one false box per tick -> 2*40/(40+60)
check("false boxes cost", run([f + [(9, box(600))] for f in perfect]), 0.8)
# A and B share one global ID -> only one of them can be matched to it: 2*20/80
check("wrong merge costs", run([[(1, box(0)), (1, box(200))]] * (2 * N)), 0.5)
check("nothing detected", run([[] for _ in range(2 * N)]), 0.0)
