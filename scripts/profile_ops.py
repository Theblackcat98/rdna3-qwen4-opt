#!/usr/bin/env python3
"""Phase 0 profiler:
1. Measures raw ROCm0 (and optional Vulkan0) bandwidth on Qwen4-like MUL_MAT_ID & MUL_MAT
   quant types (IQ4_XS, IQ4_NL, Q4_K, Q4_0, Q6_K, Q8_0) via test-backend-ops perf.
2. Runs one safe llama-server decode with GGML_CUDA_GRAPH_DEBUG=1 and GGML_SCHED_DEBUG=2
   to capture exact HIP Graph capture/disable behavior and graph split counts.
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = "/home/nick/Documents/Models"
MODEL = f"{ROOT}/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"


def run_op_perf(bin_path: str, backend: str, out_path: str):
    """Benchmark MUL_MAT and MUL_MAT_ID across key quant types at decode batch=1."""
    cases = [
        # Built-in MoE decode (n=1, 8/128 experts, m=768, k=2048 — close to Qwen4 8/256 m=512 k=2048)
        ("MUL_MAT_ID(type_a=iq4_xs,type_b=f32,n_mats=128,n_used=8,b=0,m=768,n=1,k=2048,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0)", "MUL_MAT_ID IQ4_XS (m=768, k=2048, 8/128, n=1)"),
        ("MUL_MAT_ID(type_a=iq4_nl,type_b=f32,n_mats=128,n_used=8,b=0,m=768,n=1,k=2048,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0)", "MUL_MAT_ID IQ4_NL (m=768, k=2048, 8/128, n=1)"),
        ("MUL_MAT_ID(type_a=q4_K,type_b=f32,n_mats=128,n_used=8,b=0,m=768,n=1,k=2048,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0)",   "MUL_MAT_ID Q4_K   (m=768, k=2048, 8/128, n=1)"),
        ("MUL_MAT_ID(type_a=q4_0,type_b=f32,n_mats=128,n_used=8,b=0,m=768,n=1,k=2048,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0)",   "MUL_MAT_ID Q4_0   (m=768, k=2048, 8/128, n=1)"),
        ("MUL_MAT_ID(type_a=q3_K,type_b=f32,n_mats=128,n_used=8,b=0,m=768,n=1,k=2048,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0)",   "MUL_MAT_ID Q3_K   (m=768, k=2048, 8/128, n=1)"),
        ("MUL_MAT_ID(type_a=q8_0,type_b=f32,n_mats=128,n_used=8,b=0,m=768,n=1,k=2048,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0)",   "MUL_MAT_ID Q8_0   (m=768, k=2048, 8/128, n=1)"),
        # Dense decode matvec (m=4096, k=14336, n=1 — ~58.7M weights, highlights MMVQ quant gap on gfx1100)
        ("MUL_MAT(type_a=iq4_xs,type_b=f32,m=4096,n=1,k=14336,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0)", "MUL_MAT IQ4_XS (m=4096, k=14336, n=1)"),
        ("MUL_MAT(type_a=iq4_nl,type_b=f32,m=4096,n=1,k=14336,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0)", "MUL_MAT IQ4_NL (m=4096, k=14336, n=1)"),
        ("MUL_MAT(type_a=q4_K,type_b=f32,m=4096,n=1,k=14336,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0)",   "MUL_MAT Q4_K   (m=4096, k=14336, n=1)"),
        ("MUL_MAT(type_a=q4_0,type_b=f32,m=4096,n=1,k=14336,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0)",   "MUL_MAT Q4_0   (m=4096, k=14336, n=1)"),
        ("MUL_MAT(type_a=q6_K,type_b=f32,m=4096,n=1,k=14336,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0)",   "MUL_MAT Q6_K   (m=4096, k=14336, n=1)"),
        ("MUL_MAT(type_a=q8_0,type_b=f32,m=4096,n=1,k=14336,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0)",   "MUL_MAT Q8_0   (m=4096, k=14336, n=1)"),
    ]
    lines = [f"# Op Perf Microbenchmark ({backend})\n"]
    print(f"=== Running test-backend-ops perf on {backend} ===")
    for op_spec, desc in cases:
        res = subprocess.run(
            [bin_path, "perf", "-b", backend, "-o", op_spec],
            capture_output=True, text=True, timeout=60,
        )
        matched = [l.strip() for l in (res.stdout + "\n" + res.stderr).splitlines()
                   if "GB/s" in l or "GFLOPS" in l or "us" in l or "not supported" in l.lower()]
        summary = " | ".join(matched[-2:]) if matched else f"rc={res.returncode}"
        print(f"  {desc:48s} -> {summary}")
        lines.append(f"- **{desc}**: `{summary}`")
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def run_graph_debug(out_path: str):
    """Capture HIP Graph & scheduler split diagnostics on one safe 64K decode."""
    v0 = int(open("/sys/class/drm/card1/device/mem_info_vram_used").read()) // (1024 * 1024)
    if v0 > 2500:
        sys.exit(f"ABORT: card1 idle VRAM too high ({v0} MiB)")

    env = os.environ.copy()
    env["GGML_CUDA_GRAPH_DEBUG"] = "1"
    env["GGML_SCHED_DEBUG"] = "1"

    cmd = [
        f"{ROOT}/llama.cpp/build/bin/llama-server",
        "-m", MODEL,
        "--alias", "qwen4-35b-a3b",
        "-t", "8", "-tb", "16",
        "--device", "ROCm0",
        "--gpu-layers", "auto",
        "--fit", "on",
        "--fit-target", "2048",
        "--load-mode", "mmap",
        "--lazy-mode", "on",
        "-c", "65536", "-fa", "on", "-b", "2048", "-ub", "512", "-np", "1",
        "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
        "--jinja", "--reasoning-preserve",
        "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.0",
        "--verbose",
        "--host", "127.0.0.1", "--port", "8080",
    ]
    log_path = "/tmp/phase0_graph_debug.log"
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, preexec_fn=os.setsid)
        try:
            ready = False
            for _ in range(120):
                if proc.poll() is not None:
                    break
                try:
                    if urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=1).status == 200:
                        ready = True
                        break
                except Exception:
                    pass
                time.sleep(0.5)
            if not ready:
                raise RuntimeError("Server failed to start")
            req = urllib.request.Request(
                "http://127.0.0.1:8080/v1/chat/completions",
                data=json.dumps({
                    "model": "qwen4-35b-a3b",
                    "messages": [{"role": "user", "content": "Say hello in one sentence."}],
                    "max_tokens": 24,
                    "chat_template_kwargs": {"reasoning_effort": "low"},
                }).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=60) as r:
                d = json.loads(r.read().decode())
            print("  Graph-debug decode timings:", d.get("timings", {}))
        finally:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except OSError:
                pass
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except OSError:
                    pass
                proc.wait(timeout=5)

    log = open(log_path).read()
    os.remove(log_path)

    interesting = []
    for l in log.splitlines():
        low = l.lower()
        if any(k in low for k in ["cuda graph", "hip graph", "graph splits", "split #", "disabling cuda", "reused", "captured", "n_nodes", "sched_split", "nodes ="]):
            interesting.append(l.strip())

    # Deduplicate consecutive spam while keeping summary counts
    counts = {}
    sample = []
    for l in interesting:
        key = re.sub(r"\b\d+\b", "N", l)
        counts[key] = counts.get(key, 0) + 1
        if counts[key] <= 3:
            sample.append(l)

    with open(out_path, "w") as f:
        f.write("# HIP Graph & Scheduler Split Diagnostics (64K Safe Run)\n\n")
        f.write("## Pattern Frequencies\n")
        for k, v in sorted(counts.items(), key=lambda kv: -kv[1])[:30]:
            f.write(f"- `x{v}`: `{k}`\n")
        f.write("\n## Sample Log Lines\n```\n")
        f.write("\n".join(sample[:120]))
        f.write("\n```\n")
    print(f"  Wrote graph diagnostics ({len(interesting)} matched lines) to {out_path}")
    time.sleep(2.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["perf-hip", "perf-vulkan", "graph-debug", "all"], default="all")
    args = ap.parse_args()
    res_dir = f"{ROOT}/rdna3-qwen4-opt/results"
    os.makedirs(res_dir, exist_ok=True)
    if args.mode in ("perf-hip", "all"):
        run_op_perf(f"{ROOT}/llama.cpp/build/bin/test-backend-ops", "ROCm0", f"{res_dir}/op_perf_hip.md")
    if args.mode in ("perf-vulkan", "all"):
        vk_bin = f"{ROOT}/llama.cpp/build-vulkan/bin/test-backend-ops"
        if os.path.exists(vk_bin):
            run_op_perf(vk_bin, "Vulkan0", f"{res_dir}/op_perf_vulkan.md")
    if args.mode in ("graph-debug", "all"):
        run_graph_debug(f"{res_dir}/hip_graph_debug.md")


if __name__ == "__main__":
    main()
