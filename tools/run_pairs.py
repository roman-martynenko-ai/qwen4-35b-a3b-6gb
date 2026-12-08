#!/usr/bin/env python3
"""Compare the same V7 on-demand-bank configuration against actual V6 small/long banks."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import time
import uuid

def existing(value):
    return str(Path(value).resolve(strict=True))

def env_path(value):
    value = existing(value)
    if any(c in value for c in ";\r\n"):
        raise ValueError("plan path cannot contain semicolons or newlines (EnvSet protocol)")
    return value

def arms(args, context):
    common = dict(QF_SPARSE_DECODE="1",QF_V3_FUSIONS="1",
                  QF_CUDA_GRAPH_REPLAY="1",QF_SHARED_EXPERT_OVERLAP="1",
                  QF_PINNED_UPLOAD="0",QF_QSA_GATHER_SCORE="1",
                  QF_V4_TRANSITION_POLL="0",QF_CPU_MMID_NO_PREP_BARRIER="0",QF_SPARSE_GQA="0",
                  QF_V5_FA_COMPACT="1",QF_V5_GDN_POST="0",QF_CPU_IQ3S_PAIR="1")
    hot760,hot1400=env_path(args.hot760),env_path(args.hot1400)
    short_v6=dict(common,QF_FIXED_HOT_PLAN=hot760,QF_FIXED_HOT_MIB="768")
    long_v6=dict(common,QF_FIXED_HOT_PLAN=hot1400,QF_FIXED_HOT_MIB="1400",
                 QF_FIXED_HOT_RESERVE_MIB="850",QF_FIXED_HOT_SHORT_PLAN=hot760,
                 QF_FIXED_HOT_SHORT_MAX_TOKENS="4096")
    candidate=dict(short_v6,QF_FIXED_HOT_REQUEST_SWITCH="1",
                   QF_FIXED_HOT_LONG_PLAN=hot1400,QF_FIXED_HOT_LONG_MIB="1400",
                   QF_FIXED_HOT_LONG_RESERVE_MIB="850",
                   QF_FIXED_HOT_REQUEST_SHORT_TOKENS=str(args.short_max_tokens),
                   QF_V5_GDN_POST=str(int(args.gdn_post)),
                   QF_V7_GDN_CONV_STATE=str(int(args.gdn_state)),
                   QF_CPU_MMID_IQ_PREFETCH_ROWS=str(args.iq_prefetch))
    return {"accepted": (existing(args.v6),short_v6 if context=="2k" else long_v6),
            "v7": (existing(args.v7),candidate)}

def gate_env(args, context="125000"):
    # tf_gate calls llama_decode directly; only server completion admission
    # or an explicit llama_qf_prepare_request_hot_bank call can switch it.
    env=dict(arms(args, context)["v7"][1])
    normal={k:v for k,v in env.items()
            if not k.startswith(("QF_FIXED_HOT_REQUEST_","QF_FIXED_HOT_LONG_"))}
    if context=="125000":
        normal.update(QF_FIXED_HOT_PLAN=env["QF_FIXED_HOT_LONG_PLAN"],
                      QF_FIXED_HOT_MIB=env["QF_FIXED_HOT_LONG_MIB"],
                      QF_FIXED_HOT_RESERVE_MIB=env["QF_FIXED_HOT_LONG_RESERVE_MIB"])
    return normal

BENCH = re.compile(r"\bpp_n=(\d+)\s+pp=([0-9.]+)\s+gen_n=(\d+)\s+gen=([0-9.]+)"
                   r"\s+ttft=([0-9.]+)s\b[^\r\n]*?\bwin_min=([0-9.]+)\s+err=None\b")
VRAM = re.compile(r"max VRAM\s+(\d+)\s*M(?:i)?B", re.I)
SHARED = re.compile(r"max shared GPU\s+(\d+)\s*M(?:i)?B", re.I)
ABORT = re.compile(r"\bABORT\b|illegal memory access|CUDA error|out of memory",re.I)

def parse(output, context, total_mib=6143):
    candidates = [(int(n),float(pp),int(g),float(s),float(ttft),float(win)) for n,pp,g,s,ttft,win in BENCH.findall(output)]
    matches = [(n,pp,g,s,ttft,win) for n,pp,g,s,ttft,win in candidates
               if ((1024 <= n < 4096) if context=="2k" else 119000 <= n <= 127000)
               and g == 512 and min(pp,s,ttft,win) > 0]
    vram = [int(v) for v in VRAM.findall(output)]
    shared = [int(v) for v in SHARED.findall(output)]
    if len(matches)!=1 or not vram or not shared or ABORT.search(output):
        raise ValueError(f"invalid or missing benchmark/status/VRAM data: ctx={context} {matches=} {vram=}")
    n,pp,g,s,ttft,win=matches[0]
    return dict(prompt_tokens=n,generated_tokens=g,prefill_tps=pp,tps=s,ms_per_token=1000/s,
                ttft_s=ttft,win_min_tps=win,peak_vram_mib=max(vram),
                headroom_mib=total_mib-max(vram),shared_gpu_mib=max(shared))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-profile",required=True); p.add_argument("--args-file",required=True)
    p.add_argument("--v6",required=True); p.add_argument("--v7",required=True)
    p.add_argument("--hot760",required=True); p.add_argument("--hot1400",required=True)
    p.add_argument("--short-max-tokens",type=int,default=4096)
    p.add_argument("--vram-total-mib",type=int,default=6143,help="GPU total, round down")
    p.add_argument("--gdn-post",action="store_true",help="opt in only after independent replay validation")
    p.add_argument("--gdn-state",action="store_true",help="opt in to the new state-copy candidate after its CUDA test")
    p.add_argument("--iq-prefetch",type=int,choices=(0,2,4,8),default=0,help="experimental CPU prefetch distance")
    output=p.add_mutually_exclusive_group()
    output.add_argument("--candidate-env",action="store_true",help="print dynamic server candidate EnvSet, no run")
    output.add_argument("--gate-env",action="store_true",help="print equivalent STATIC active-bank EnvSet for a direct tf_gate; default 30K/long")
    p.add_argument("--ctx",choices=["both","2k","125000"],default="both")
    p.add_argument("--first",choices=["accepted","v7"],default="accepted")
    p.add_argument("--cool-seconds",type=int,default=120); p.add_argument("--ram-mib",type=int,default=18000)
    p.add_argument("--ram-timeout-seconds",type=int,default=7200)
    p.add_argument("--powershell",default="powershell")
    p.add_argument("--out",default="v7_pairs"); p.add_argument("--dry-run",action="store_true")
    a=p.parse_args()
    if not 2048<=a.short_max_tokens<=8192 or not 2000<=a.vram_total_mib<=131072 or min(a.cool_seconds,a.ram_mib,a.ram_timeout_seconds)<0:
        p.error("invalid short threshold, VRAM total or runner timeout")
    if Path(a.v6).resolve()==Path(a.v7).resolve():
        p.error("supply independent V6 and V7 binaries")
    if a.candidate_env or a.gate_env:
        env=arms(a,"2k")["v7"][1] if a.candidate_env else gate_env(a,"2k" if a.ctx=="2k" else "125000")
        print(";".join(f"{k}={v}" for k,v in env.items()))
        return 0
    runner,config=existing(a.run_profile),existing(a.args_file)
    contexts=("2k","125000") if a.ctx=="both" else (a.ctx,)
    order=(a.first,"v7" if a.first=="accepted" else "accepted")
    nonce=uuid.uuid4().hex[:10]
    out_dir=Path(a.out)/nonce
    clean={k:v for k,v in os.environ.items() if not k.upper().startswith(("QF_","GGML_CUDA_","LLAMA_ARG_"))}
    results={}
    for ctx in contexts:
        results[ctx]={}
        sets=arms(a,ctx)
        for arm in order:
            exe,env=sets[arm]
            tag=f"v7_{nonce}_{ctx}_{arm}"
            command=[a.powershell,"-NoProfile","-ExecutionPolicy","Bypass","-File",runner,"-ArgsFile",config,
                     "-Tag",tag,"-Ctx",ctx,"-Reps","1","-Gen","512","-Exe",exe,"-EnvSet",";".join(f"{k}={v}" for k,v in env.items())]
            if a.dry_run:
                print(json.dumps(command,ensure_ascii=False)); continue
            out_dir.mkdir(parents=True,exist_ok=True)
            time.sleep(a.cool_seconds)
            deadline=time.monotonic()+a.ram_timeout_seconds
            while a.ram_mib:
                free=subprocess.check_output([a.powershell,"-NoProfile","-Command",
                    "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1024)"],env=clean,text=True)
                if int(free.strip()) >= a.ram_mib: break
                if time.monotonic() >= deadline: raise SystemExit("RAM gate timed out")
                time.sleep(min(60,max(0,deadline-time.monotonic())))
            (out_dir/(tag+".json")).write_text(json.dumps(command,ensure_ascii=False,indent=2),encoding="utf-8")
            run=subprocess.run(command,env=clean,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            transcript=run.stdout.decode("utf-8-sig",errors="replace")
            (out_dir/(tag+".log")).write_bytes(run.stdout)
            if run.returncode: raise SystemExit(f"{tag}: runner returncode={run.returncode}; see {out_dir}")
            result=parse(transcript,ctx,a.vram_total_mib)
            results[ctx][arm]=result
            (out_dir/"results.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
            print(tag,result,flush=True)
            if result["headroom_mib"]<600: raise SystemExit(f"{tag}: observed dedicated VRAM headroom below 600 MiB")
            if len(results[ctx])==2:
                old,new=(results[ctx][arm] for arm in ("accepted","v7"))
                if any(old[k]!=new[k] for k in ("prompt_tokens","generated_tokens")):
                    raise SystemExit(f"{ctx}: unequal token counts, not a valid pair")
                if new["shared_gpu_mib"]>old["shared_gpu_mib"]:
                    raise SystemExit(f"{ctx}: candidate uses more shared GPU memory; inspect logs before promotion")
                print(f"{ctx}: V7/V6 throughput {new['tps']/old['tps']:.3f}x; "
                      f"win_min {old['win_min_tps']:.1f} -> {new['win_min_tps']:.1f}", flush=True)
    return 0

if __name__=="__main__": raise SystemExit(main())
