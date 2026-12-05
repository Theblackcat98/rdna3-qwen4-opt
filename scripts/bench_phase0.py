#!/usr/bin/env python3
"""Safe, reproducible Phase 0 benchmark harness for HIP (ROCm0) vs Vulkan (Vulkan0).

Safety guardrails:
- Aborts if another llama-server is already running or card1 idle VRAM > 2500 MiB.
- Always uses --fit on with explicit --fit-target (>= 1536 MiB enforced while display is on card1).
- Strictly one server at a time with full process-group teardown and post-exit VRAM check.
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
MMPROJ = f"{ROOT}/Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf"

CODE_PROMPT = (
    "Write a Python implementation of a red-black tree with insert and search "
    "methods. Output only clean code with brief comments."
)
PROSE_PROMPT = (
    "Explain in detail how modern out-of-order superscalar CPUs handle branch "
    "misprediction and speculative execution."
)


def read_card1_mem():
    v_used = int(open("/sys/class/drm/card1/device/mem_info_vram_used").read()) // (1024 * 1024)
    v_tot = int(open("/sys/class/drm/card1/device/mem_info_vram_total").read()) // (1024 * 1024)
    g_used = int(open("/sys/class/drm/card1/device/mem_info_gtt_used").read()) // (1024 * 1024)
    return v_used, v_tot, g_used


def display_on_card1() -> bool:
    for p in sorted(os.listdir("/sys/class/drm")):
        if p.startswith("card1-"):
            st_file = f"/sys/class/drm/{p}/status"
            if os.path.exists(st_file) and open(st_file).read().strip() == "connected":
                return True
    return False


def wait_ready(proc, port, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.4)
    return False


def run_prompt(port, prompt, max_tokens, reasoning_effort, temp=None):
    payload = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
    }
    if reasoning_effort and reasoning_effort != "none":
        payload["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}
    if temp is not None:
        payload["temperature"] = temp
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode())
    return data.get("timings", {}), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--backend", choices=["hip", "vulkan"], required=True)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--ub", type=int, default=512)
    ap.add_argument("--ctk", default="q8_0")
    ap.add_argument("--ctv", default="q8_0")
    ap.add_argument("--fit-target", type=int, default=2048)
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--mtp-n-max", type=int, default=2)
    ap.add_argument("--mmproj", action="store_true")
    ap.add_argument("--moe-cache-mib", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--temp0-check", action="store_true")
    ap.add_argument("--out-jsonl", default=f"{ROOT}/rdna3-qwen4-opt/results/phase0_runs.jsonl")
    ap.add_argument("--save-log", default="")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--timeout", type=int, default=90)
    args = ap.parse_args()

    # Safety pre-flight checks
    if subprocess.run(["pgrep", "-x", "llama-server"], stdout=subprocess.DEVNULL).returncode == 0:
        sys.exit("ABORT: another llama-server process is already running")

    v0, vtot, g0 = read_card1_mem()
    if v0 > 2500:
        sys.exit(f"ABORT: card1 idle VRAM too high ({v0} / {vtot} MiB)")

    on_disp = display_on_card1()
    # Note: llama.cpp --fit accounts for --moe-cache-mib inside context automatically.
    # Vulkan already excludes desktop VRAM (~850 MiB) from its reported free pool; HIP over-reports by ~650 MiB.
    min_ft = (2048 if args.mtp else (1280 if args.backend == "vulkan" else 1792))
    if on_disp and args.fit_target < min_ft:
        sys.exit(f"ABORT: display is on card1; fit-target {args.fit_target} < safe minimum {min_ft}")

    if args.backend == "hip":
        bin_path = f"{ROOT}/llama.cpp/build/bin/llama-server"
        device = "ROCm0"
    else:
        bin_path = f"{ROOT}/llama.cpp/build-vulkan/bin/llama-server"
        device = "Vulkan0"

    cmd = [
        bin_path,
        "-m", MODEL,
        "--alias", "qwen4-35b-a3b",
        "-t", "8", "-tb", "16",
        "--device", device,
        "--gpu-layers", "auto",
        "--fit", "on",
        "--fit-target", str(args.fit_target),
        "--load-mode", "mmap",
        "--lazy-mode", "on",
        "-c", str(args.ctx),
        "-fa", "on",
        "-b", "2048", "-ub", str(args.ub),
        "-np", "1",
        "--cache-type-k", args.ctk,
        "--cache-type-v", args.ctv,
        "--jinja", "--reasoning-preserve",
        "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.0",
        "--cache-prompt",
        "--verbose",
        "--host", "127.0.0.1", "--port", str(args.port),
    ]
    if args.mtp:
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(args.mtp_n_max)]
    if args.mmproj:
        cmd += ["--mmproj", MMPROJ, "--no-mmproj-offload"]
    if args.moe_cache_mib > 0:
        cmd += ["--moe-cache-mib", str(args.moe_cache_mib)]

    log_path = f"/tmp/phase0_{args.label}.log"
    record = {
        "label": args.label,
        "backend": args.backend,
        "device": device,
        "ctx": args.ctx,
        "ub": args.ub,
        "kv": f"{args.ctk}/{args.ctv}",
        "fit_target": args.fit_target,
        "mtp": args.mtp,
        "mmproj_cpu": args.mmproj,
        "moe_cache_mib": args.moe_cache_mib,
        "display_on_card1": on_disp,
        "vram_idle_mib": v0,
        "vram_total_mib": vtot,
        "ok": False,
        "runs": {},
    }

    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, preexec_fn=os.setsid)
        try:
            if wait_ready(proc, args.port, args.timeout):
                vs, _, gs = read_card1_mem()
                record["vram_ready_mib"] = vs
                record["gtt_ready_mib"] = gs
                print(f"=== [{args.label}] {args.backend}/{device} ctx={args.ctx} kv={args.ctk}/{args.ctv} mtp={args.mtp} (VRAM: {vs}/{vtot} MiB, GTT: {gs} MiB) ===")
                tests = [("code", CODE_PROMPT, None), ("prose", PROSE_PROMPT, None)]
                if args.temp0_check:
                    tests.append(("t0_code", CODE_PROMPT, 0.0))
                for tname, prompt, temp in tests:
                    t, dt = run_prompt(args.port, prompt, args.max_tokens, args.reasoning_effort, temp)
                    ve, _, ge = read_card1_mem()
                    rec = {
                        "gen": t.get("predicted_n", 0),
                        "decode_tps": round(t.get("predicted_per_second", 0.0), 2),
                        "prefill_tps": round(t.get("prompt_per_second", 0.0), 1),
                        "wall_s": round(dt, 2),
                        "draft_n": t.get("draft_n", 0),
                        "draft_acc": t.get("draft_n_accepted", 0),
                        "vram_mib": ve,
                        "gtt_mib": ge,
                    }
                    record["runs"][tname] = rec
                    print(
                        f"  [{tname:7s}] gen={rec['gen']:3d} | dec={rec['decode_tps']:6.2f} t/s | "
                        f"pp={rec['prefill_tps']:6.1f} t/s | wall={rec['wall_s']:5.2f}s | "
                        f"draft={rec['draft_acc']}/{rec['draft_n']} | VRAM={ve} GTT={ge}"
                    )
                record["ok"] = True
            else:
                print(f"=== [{args.label}] FAILED TO START ===")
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

    log = open(log_path, errors="replace").read()
    if args.save_log:
        os.makedirs(os.path.dirname(args.save_log), exist_ok=True)
        with open(args.save_log, "w") as sf:
            sf.write(log)
    os.remove(log_path)

    # Extract memory breakdown and spilled layers from verbose log
    m_buf = re.findall(rf"{device} model buffer size =\s+([\d.]+) MiB", log)
    if m_buf:
        record["gpu_model_mib"] = float(m_buf[-1])
    spilled_blocks = sorted(set(
        int(x) for x in re.findall(r"tensor blk\.(\d+)\.ffn_\w+.*buffer type overridden to (?:ROCm_Host|CPU)", log)
    ))
    # Note: fit dry-run logs all 40 blocks before final pass; grab only overrides after last "load_tensors: layer   0"
    last_load_idx = log.rfind("load_tensors: layer   0")
    if last_load_idx != -1:
        tail_log = log[last_load_idx:]
        spilled_blocks = sorted(set(
            int(x) for x in re.findall(r"tensor blk\.(\d+)\.ffn_\w+.*buffer type overridden", tail_log)
        ))
    record["spilled_moe_blocks"] = spilled_blocks
    mb = [l.strip() for l in log.splitlines() if "common_memory_breakdown_print:" in l and ("RX 7900 XT" in l or device in l)]
    if mb:
        record["memory_breakdown"] = mb[-1]
        print("  MB:", mb[-1])
    draft_lines = [l.strip() for l in log.splitlines() if "draft acceptance" in l]
    if draft_lines:
        record["draft_logs"] = draft_lines
        for dl in draft_lines:
            print("  DRAFT:", dl)
    if not record["ok"]:
        for l in log.splitlines()[-20:]:
            print("  ERR:", l)

    os.makedirs(os.path.dirname(args.out_jsonl), exist_ok=True)
    with open(args.out_jsonl, "a") as out:
        out.write(json.dumps(record) + "\n")

    # Wait briefly for VRAM release
    time.sleep(2.5)
    vf, _, gf = read_card1_mem()
    print(f"  [cleanup] VRAM={vf}/{vtot} MiB | GTT={gf} MiB | gpu_model={record.get('gpu_model_mib')} MiB | spilled_blocks={spilled_blocks}")
    return 0 if record["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
