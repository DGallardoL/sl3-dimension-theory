"""Runs the programs of this folder and writes what they print to <folder>/output/<name>.txt.

Usage:  python3 run_all.py [processes] [text]
Only the jobs whose name contains the text are run. With 4 processes everything takes less than 5 minutes.
Needs Python 3 with numpy, sympy and mpmath, and a C compiler (gcc).
"""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
S, M = "non-tempered-subgroups", "second-layer"
TAU = ("5.037559141802 5.423858437874 5.230708789838 4.998929212194 4.940984317783 "
       "4.844409493765 4.747834669747 4.651259845729")
JOBS = [
    # paper 1
    (S, "second_variation_exact", "python3 second_variation_exact.py"),
    (S, "second_variation", "python3 second_variation.py"),
    (S, "critical_parameters", "python3 critical_parameters.py"),
    (S, "lyapunov_gap_335", f"./lyapunov_gap 2 1000000 15 45 3 3 5 1 1 2 8 {TAU}"),
    (S, "lyapunov_gap_555", "./lyapunov_gap 3 1000000 15 45 5 5 5 2 2 2 2 24.138913001378 21.110427446475"),
    (S, "lyapunov_gap_999", "./lyapunov_gap 4 600000 15 45 9 9 9 4 4 4 2 173.69855631549 148.08909186225"),
    (S, "count_335", f"./count 16.5 0.6 3 3 5 1 1 2 count165.bin 8 {TAU} && python3 count_analysis.py count165.bin 16.5"),
    # paper 2
    (M, "separation_example_1", "python3 separation_exact.py 7/10 3/20 3/20 2/5 2/5 1/5 5"),
    (M, "rigorous_example_1", "python3 rigorous_numbers.py 7/10 3/20 3/20 2/5 2/5 1/5 9 6"),
    (M, "intersect_cert_example_2", "python3 intersect_cert.py 3/4 1/8 1/8 17/40 17/40 3/20 && "
                                    "python3 verify_intersect.py intersect_cert_cells.json"),
    (M, "rigorous_example_2", "python3 rigorous_numbers.py 3/4 1/8 1/8 17/40 17/40 3/20 11 6"),
    (M, "numerical_example_2", "python3 numerical_numbers.py 3/4 1/8 1/8 17/40 17/40 3/20 1.0949788"),
    (M, "rigorous_example_3", "python3 rigorous_numbers.py 7/9 1/9 1/9 2/5 2/5 1/5 11 1"),
    (M, "exact_checks", "python3 exact_checks.py"),
    (M, "entropy_enclosures", "python3 entropy_enclosures.py"),
    (M, "adjoint_span", "python3 adjoint_span.py"),
    (M, "table1_lyapunov", "python3 table1_lyapunov.py"),
    (M, "two_state_histogram", "python3 two_state_histogram.py 14 200 && python3 two_state_histogram.py 22 120"),
    (M, "asymmetric_example_II", "python3 asymmetric_examples.py II"),
    (M, "asymmetric_example_III", "python3 asymmetric_examples.py III"),
    (M, "box_entropy_check", "python3 box_entropy_check.py"),
    (M, "interior_example_exact", "python3 interior_example_exact.py"),
    (M, "n_state_lyapunov", "python3 n_state_lyapunov.py"),
    (M, "small_balls_generic", "python3 small_balls.py generic 1000"),
    (M, "small_balls_interior", "python3 small_balls.py interior 500"),
    (M, "small_balls_super", "python3 small_balls.py super 500"),
]


def run(job):
    folder, name, command = job
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    start = time.time()
    done = subprocess.run(command, shell=True, cwd=HERE / folder, env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out = HERE / folder / "output"
    out.mkdir(exist_ok=True)
    (out / f"{name}.txt").write_text(f"$ {command}\n{done.stdout}", encoding="utf8")
    print(f"{'ok  ' if done.returncode == 0 else 'FAIL'} {name} ({time.time() - start:.0f} s)", flush=True)
    return done.returncode == 0


if __name__ == "__main__":
    processes = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    text = sys.argv[2] if len(sys.argv) > 2 else ""
    for name in ("count", "lyapunov_gap"):
        subprocess.run(["gcc", "-O2", "-o", name, f"{name}.c", "-lm"], cwd=HERE / S, check=True)
    with ThreadPoolExecutor(processes) as pool:
        good = list(pool.map(run, [j for j in JOBS if text in j[1]]))
    print(f"{sum(good)} of {len(good)} programs finished without error")
    sys.exit(not all(good))
