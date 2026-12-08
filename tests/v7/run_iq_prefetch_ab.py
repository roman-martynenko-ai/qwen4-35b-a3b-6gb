#!/usr/bin/env python3
"""Run the CPU graph fixture in fresh processes. This does not run llama-server."""
import argparse
import json
import os
import pathlib
import re
import statistics
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("fixture", type=pathlib.Path)
parser.add_argument("--banks", type=int, default=14)
parser.add_argument("--threads", type=int, default=12)
parser.add_argument("--pairs", type=int, default=3)
parser.add_argument("--iters", type=int, default=None)
parser.add_argument("--rows", type=int, choices=(2,4,8), default=4)
parser.add_argument("--barrier-bypass", action="store_true", help="paired comparison behind V4 bypass; default is barriers ON")
args = parser.parse_args()
if not 1 <= args.pairs <= 12 or not 1 <= args.banks <= 24 or not 1 <= args.threads <= 64:
    parser.error("invalid positive pairs, banks, or threads")
iters = args.iters if args.iters is not None else args.banks * 32
if iters < 1:
    parser.error("iters <= 0")
fixture = args.fixture.resolve(strict=True)
base_env = os.environ.copy()
for var in ("QF_CPU_MMID_IQ_PREFETCH_TRACE","QF_CPU_MMID_NO_PREP_BARRIER_TRACE","GGML_CPU_TILED_MM_FORCE",
            "QF_CPU_FIXTURE_DUMP","QF_CPU_FIXTURE_BANKS","QF_CPU_FIXTURE_CASE"):
    base_env.pop(var, None)
base_env["QF_CPU_MMID_NO_PREP_BARRIER"] = str(int(args.barrier_bypass))
records = {}
cases = ("up_iq3xxs","down_iq3xxs","up_iq2s","down_iq2s")
with tempfile.TemporaryDirectory(prefix="qf-iq-prefetch-") as td:
    tmp = pathlib.Path(td)
    reference = tmp/"off.bin"
    candidate = tmp/"on.bin"
    env = dict(base_env)
    for path, mode in ((reference,0),(candidate, args.rows)):
        environ = dict(env, QF_CPU_MMID_IQ_PREFETCH_ROWS=str(mode), QF_CPU_FIXTURE_DUMP=str(path))
        subprocess.run([str(fixture),str(args.threads),"6"],env=environ,check=True)
    if reference.read_bytes() != candidate.read_bytes():
        raise SystemExit("bitwise parity failed on graph fixture")
    print("BITWISE PASS (raw F32 outputs, original and changed IDs for nine cases)", flush=True)

    for case in cases:
        env = dict(base_env, QF_CPU_FIXTURE_CASE=case,QF_CPU_FIXTURE_BANKS=str(args.banks))
        for path, mode in ((reference,0),(candidate, args.rows)):
            env_p = dict(env, QF_CPU_MMID_IQ_PREFETCH_ROWS=str(mode), QF_CPU_FIXTURE_DUMP=str(path))
            subprocess.run([str(fixture),str(args.threads),"32"],env=env_p,check=True,capture_output=True, text=True)
        if reference.read_bytes() != candidate.read_bytes():
            raise SystemExit(f"rotating-bank parity failed: {case}")
        ps = []
        for n in range(args.pairs):
            record = {}
            for mode in ([0,args.rows] if n % 2 == 0 else [args.rows,0]):
                proc = subprocess.run([str(fixture),str(args.threads),str(iters)],
                                      env=dict(env, QF_CPU_MMID_IQ_PREFETCH_ROWS=str(mode)),
                                      check=True,capture_output=True,text=True)
                print(proc.stdout.strip(), "lead=",mode, flush=True)
                result = re.search(r"footprint_MiB=(\d+\.\d+).*us=(\d+\.\d+) payload_GBs=(\d+\.\d+)", proc.stdout)
                if not result:
                    raise SystemExit(f"invalid fixture result: {case}")
                record[str(mode)] = dict(zip(("footprint_MiB","us","payload_GBs"),map(float,result.groups())))
            ps.append(record)
        records[case] = dict(pairs=ps, median_gain_percent=statistics.median(
            p["0"]["us"]/p[str(args.rows)]["us"]*100-100 for p in ps))
print(json.dumps(dict(threads=args.threads,banks=args.banks,iters=iters,rows=args.rows,
                      barrier_bypass=args.barrier_bypass, benchmarks=records),indent=2))
