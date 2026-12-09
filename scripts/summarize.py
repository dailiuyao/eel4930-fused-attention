#!/usr/bin/env python3
"""Build results/summary.md from the raw logs of the check, bench and mgpu jobs.

usage: python3 scripts/summarize.py results/check_<id> results/bench_<id> [results/mgpu_<id>]

Every number in the summary is parsed from a log in those directories; nothing is typed in.
"""
import re
import statistics
import sys
from pathlib import Path

VERSIONS = ["v0", "v1", "v2", "v3", "v4", "v5", "v6"]
PEAK_TFLOPS = 30.3   # NVIDIA L4 datasheet, FP32
PEAK_GBS = 300.0     # NVIDIA L4 datasheet


def kv(line):
    """Parse 'KEY a=1 b=x ...' into a dict (values with quotes are kept whole)."""
    out = {}
    for m in re.finditer(r'(\w+)=("[^"]*"|\S+)', line):
        out[m.group(1)] = m.group(2).strip('"')
    return out


def lines(path, key):
    if not path.exists():
        return []
    return [kv(l) for l in path.read_text(errors="ignore").splitlines() if l.startswith(key + " ")]


def fnum(x):
    return float(x.replace(",", ""))


def check_section(cdir):
    md = ["## 1. Correctness (CPU FP64 reference, relative L2 error, tolerance 1e-4)", ""]
    files = sorted((cdir / "matrix").glob("*.txt"),
                   key=lambda p: [int(x) for x in re.findall(r"\d+", p.stem)])
    md.append("| B | H | N | d | seed | " + " | ".join(VERSIONS) + " | all |")
    md.append("| --- " * (6 + len(VERSIONS)) + "|")
    worst, total, passed = 0.0, 0, 0
    for f in files:
        cfg = lines(f, "CONFIG")[0]
        res = {r["version"]: r for r in lines(f, "RESULT")}
        cells = []
        for v in VERSIONS:
            r = res.get(v)
            if r is None:
                cells.append("—")
                continue
            total += 1
            ok = r["check"] == "PASS"
            passed += ok
            worst = max(worst, float(r["rel_l2"]))
            cells.append(f"{float(r['rel_l2']):.1e}" + ("" if ok else " **FAIL**"))
        done = lines(f, "DONE")
        md.append(f"| {cfg['B']} | {cfg['H']} | {cfg['N']} | {cfg['d']} | {cfg['seed']} | "
                  + " | ".join(cells) + f" | {done[0]['all_checks'] if done else 'n/a'} |")
    md += ["", f"{passed}/{total} version-size-seed checks pass; largest relative L2 error {worst:.2e}.", ""]

    md += ["### compute-sanitizer (ragged sizes)", ""]
    for f in sorted((cdir / "sanitizer").glob("*.txt")):
        summ = [l.strip() for l in f.read_text(errors="ignore").splitlines()
                if "ERROR SUMMARY" in l or "RACECHECK SUMMARY" in l]
        md.append(f"- `{f.stem}`: {'; '.join(summ) if summ else 'no summary line (see log)'}")
    md += ["", "### Injected bug (v3/v4 without the rescale of the partial output)", ""]
    for f in sorted((cdir / "bug").glob("*.txt")):
        for r in lines(f, "RESULT"):
            md.append(f"- `{f.stem}` {r['version']}: rel_l2 = {float(r['rel_l2']):.2e}, check = **{r['check']}**")
    md.append("")
    return md


def ncu_metrics(path):
    """{kernel_name: {metric: value}} from an ncu text report."""
    out, cur = {}, None
    for l in path.read_text(errors="ignore").splitlines():
        m = re.match(r"\s+(?:void )?(\w+)(?:<[^>]*>)?\(.*\)\s+\(\d+, \d+, \d+\)x\(\d+, \d+, \d+\)", l)
        if m:
            cur = m.group(1)
            out[cur] = {}
            continue
        if cur is None:
            continue
        m = re.match(r"\s{4}(\S[\w .()/%-]*?)\s{2,}(\S+)\s+([\d.,]+)\s*$", l)
        if m:
            name, unit, val = m.group(1).strip(), m.group(2), fnum(m.group(3))
            # Normalize: bytes to MB (ncu uses powers of 1000), time to microseconds.
            scale_b = {"byte": 1e-6, "Kbyte": 1e-3, "Mbyte": 1.0, "Gbyte": 1e3, "Tbyte": 1e6}
            scale_t = {"ns": 1e-3, "us": 1.0, "usecond": 1.0, "ms": 1e3, "msecond": 1e3, "s": 1e6}
            if unit in scale_b:
                val *= scale_b[unit]
            elif unit in scale_t:
                val *= scale_t[unit]
            out[cur][name] = val
    return out


def bench_section(bdir):
    md = []
    # Device, copy ceiling, occupancy.
    dev = lines(bdir / "main" / "round1.txt", "DEVICE")
    copy = lines(bdir / "copy_ceiling.txt", "COPY")
    md += ["## 2. Device and ceilings", ""]
    if dev:
        d = dev[0]
        md.append(f"- GPU: {d['name']}, compute capability {d['cc']}, {d['sms']} SMs, "
                  f"L2 {int(d['l2_bytes']) / 2**20:.0f} MiB, CUDA runtime {d['runtime']}, driver {d['driver']}")
    if copy:
        c = copy[0]
        md.append(f"- Measured copy ceiling (2 x 1 GiB buffers, median of 20): copy kernel "
                  f"**{c['kernel_gbs_median']} GB/s**, cudaMemcpy D2D {c['memcpy_gbs_median']} GB/s "
                  f"(datasheet {PEAK_GBS:.0f} GB/s)")
    md.append("")
    for dd in (64, 128):
        occ = lines(bdir / f"occupancy_d{dd}.txt", "KERNEL")
        if not occ:
            continue
        md += [f"### Theoretical occupancy, d = {dd} (cudaOccupancyMaxActiveBlocksPerMultiprocessor)", "",
               "| version | kernel | threads | regs | spill B | smem B | blocks/SM | limited by | occupancy |",
               "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |"]
        for k in occ:
            lim = {"threads": int(k["limit_threads"]), "registers": int(k["limit_regs"]),
                   "shared memory": int(k["limit_smem"])}
            limiter = ", ".join(n for n, x in lim.items() if x == int(k["blocks_per_sm"]))
            md.append(f"| {k['version']} | {k['name']} | {k['threads']} | {k['regs']} | {k['spill_bytes']} | "
                      f"{k['smem_bytes']} | {k['blocks_per_sm']} | {limiter} | {float(k['occupancy']):.0%} |")
        md.append("")

    # Timing size, three rounds.
    rounds = [bdir / "main" / f"round{r}.txt" for r in (1, 2, 3)]
    per = {v: [] for v in VERSIONS}
    for f in rounds:
        for t in lines(f, "TIME"):
            per[t["version"]].append(t)
    cfg = lines(rounds[0], "CONFIG")[0]
    gflop = float(cfg["gflop"])
    md += [f"## 3. Timing size B={cfg['B']} H={cfg['H']} N={cfg['N']} d={cfg['d']} "
           f"({gflop:.1f} GFLOP), 3 rounds x 20 reps after 3 warm-ups", "",
           "| version | round medians (ms) | median of rounds (ms) | IQR range (ms) | TFLOP/s | "
           "% of 30.3 TFLOP/s | speedup vs v0 | speedup vs previous |",
           "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |"]
    med = {}
    for v in VERSIONS:
        if not per[v]:
            continue
        meds = [float(t["median_ms"]) for t in per[v]]
        med[v] = statistics.median(meds)
    prev = None
    for v in VERSIONS:
        if v not in med:
            continue
        ts = per[v]
        lo = min(float(t["p25_ms"]) for t in ts)
        hi = max(float(t["p75_ms"]) for t in ts)
        tf = gflop / med[v]  # GFLOP / ms = TFLOP/s
        sp_prev = f"{med[prev] / med[v]:.2f}x" if prev else "—"
        rmeds = " / ".join("%.3f" % float(x["median_ms"]) for x in ts)
        md.append(f"| {v} | {rmeds} | **{med[v]:.3f}** | "
                  f"{lo:.3f}–{hi:.3f} | {tf:.2f} | {tf / PEAK_TFLOPS:.0%} | {med['v0'] / med[v]:.1f}x | {sp_prev} |")
        prev = v
    md.append("")
    md += ["Stage breakdown of the unfused versions (round medians, then their median, ms):", ""]
    stages = {}
    for f in rounds:
        for s in lines(f, "STAGE"):
            stages.setdefault((s["version"], s["stage"]), []).append(float(s["median_ms"]))
    for (v, st), ms in stages.items():
        md.append(f"- {v} {st}: {' / '.join('%.3f' % x for x in ms)} -> **{statistics.median(ms):.3f}**")
    md.append("")

    # End-to-end.
    md += ["## 4. End-to-end (pinned host buffers; H2D of Q, K, V + kernel + D2H of O)", ""]
    for v in ("v2", "v6"):
        e = lines(bdir / "main" / f"e2e_{v}.txt", "E2E")
        if e:
            e = e[0]
            k = float(e["kernel_ms"]); tot = float(e["total_ms"])
            md.append(f"- {v}: H2D {e['h2d_ms']} ms + kernel {e['kernel_ms']} ms + D2H {e['d2h_ms']} ms = "
                      f"**{e['total_ms']} ms**; CPU FP64 reference {e['cpu_ref_ms']} ms on {e['cpu_threads']} "
                      f"threads; end-to-end speedup **{e['speedup_vs_cpu']}x**; copies are "
                      f"{(tot - k) / tot:.0%} of the end-to-end time")
    md.append("")

    # GPU state.
    samples = bdir / "main" / "gpu_samples.csv"
    if samples.exists():
        rows = []
        for l in samples.read_text().splitlines():
            p = [x.strip() for x in l.split(",")]
            try:
                rows.append([float(x) for x in p[2:7]])
            except (ValueError, IndexError):
                pass
        busy = [r for r in rows if r[0] >= 90]
        if busy:
            sm = [r[1] for r in busy]; pw = [r[3] for r in busy]
            md += [f"GPU while busy during the 3 rounds ({len(busy)} samples at 100 ms, utilization >= 90%): "
                   f"SM clock {min(sm):.0f}–{max(sm):.0f} MHz (median {statistics.median(sm):.0f}), "
                   f"memory clock {statistics.median([r[2] for r in busy]):.0f} MHz, power median "
                   f"{statistics.median(pw):.1f} W, max {max(pw):.1f} W, max temperature {max(r[4] for r in busy):.0f} C.", ""]

    # Sweep.
    md += ["## 5. Sequence-length sweep (B=2, H=8, d=64; median of 10, ms)", "",
           "| N | GFLOP | " + " | ".join(VERSIONS) + " | v0 / v6 |", "| ---: " * (3 + len(VERSIONS)) + "|"]
    for N in (512, 1024, 2048, 4096, 8192):
        f = bdir / "sweep" / f"N{N}_d64.txt"
        if not f.exists():
            continue
        c = lines(f, "CONFIG")[0]
        t = {x["version"]: float(x["median_ms"]) for x in lines(f, "TIME")}
        cells = [f"{t[v]:.3f}" if v in t else "skip" for v in VERSIONS]
        best = t.get("v6", min(t.get(v, 1e30) for v in ("v2", "v3", "v4", "v5")))
        ratio = f"{t['v0'] / best:.1f}x" if "v0" in t else "—"
        md.append(f"| {N} | {float(c['gflop']):.1f} | " + " | ".join(cells) + f" | {ratio} |")
    f = bdir / "sweep" / "N4096_d128.txt"
    if f.exists():
        t = {x["version"]: float(x["median_ms"]) for x in lines(f, "TIME")}
        md += ["", "d = 128 (B=2, H=8, N=4096), median ms: " + ", ".join(f"{v} {t[v]:.3f}" for v in VERSIONS if v in t)]
    md.append("")

    # ncu.
    freqs = []
    for v in VERSIONS:
        f = bdir / "ncu" / f"{v}.txt"
        if f.exists():
            for m in ncu_metrics(f).values():
                if "SM Frequency" in m:
                    x = m["SM Frequency"]
                    freqs.append(x / 1000 if x > 100 else x)  # MHz or GHz, as printed
    fr = f"{min(freqs):.2f}-{max(freqs):.2f} GHz" if freqs else "not reported"
    md += [f"## 6. Nsight Compute (B=1, H=8, N=2048, d=64; first launch of each kernel; SM clock during profiling {fr})", "",
           "| version | kernel | time (us) | DRAM MB | DRAM GB/s | DRAM % peak | L2 MB | SM % | memory % | "
           "achieved occ. % | FMA per shared load | stall wait | stall short sb | stall long sb | stall MIO | stall barrier |",
           "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    nan = float("nan")
    for v in VERSIONS:
        f = bdir / "ncu" / f"{v}.txt"
        if not f.exists():
            continue
        for kname, m in ncu_metrics(f).items():
            dur = m.get("Duration", nan)
            dram = m.get("dram__bytes_read.sum", 0) + m.get("dram__bytes_write.sum", 0)
            fma = m.get("smsp__inst_executed_pipe_fma.sum", 0)
            lds = m.get("smsp__inst_executed_op_shared_ld.sum", 0)
            st = lambda k: m.get(f"smsp__average_warps_issue_stalled_{k}_per_issue_active.ratio", nan)
            md.append(f"| {v} | {kname} | {dur:.0f} | {dram:.1f} | {dram / dur * 1e3:.0f} | "
                      f"{m.get('DRAM Throughput', nan):.1f} | {m.get('lts__t_bytes.sum', nan):.0f} | "
                      f"{m.get('Compute (SM) Throughput', nan):.1f} | {m.get('Memory Throughput', nan):.1f} | "
                      f"{m.get('Achieved Occupancy', nan):.1f} | " + (f"{fma / lds:.1f}" if lds else "—") + " | "
                      f"{st('wait'):.2f} | {st('short_scoreboard'):.2f} | {st('long_scoreboard'):.2f} | "
                      f"{st('mio_throttle'):.2f} | {st('barrier'):.2f} |")
    md.append("")
    return md


def mgpu_section(mdir):
    md = ["## 7. Multi-GPU (heads split across GPUs; optional stretch)", ""]
    for f in sorted(mdir.glob("mgpu_*.txt")):
        cfg = lines(f, "CONFIG")[0]
        md += [f"### B={cfg['B']} H={cfg['H']} N={cfg['N']} d={cfg['d']}", "",
               "| version | GPUs | kernel ms (max over GPUs) | e2e ms (copies included) | kernel efficiency T1/(p Tp) | "
               "e2e efficiency | copy share of e2e | check |",
               "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
        res = {(r["version"], r["gpus"]): r["check"] for r in lines(f, "MGPU_RESULT")}
        rows = lines(f, "MGPU")
        base = {}
        for r in rows:
            v, g = r["version"], int(r["gpus"])
            k, e = float(r["kernel_ms_median"]), float(r["e2e_ms_median"])
            if g == 1:
                base[v] = (k, e)
            k1, e1 = base.get(v, (k, e))
            md.append(f"| {v} | {g} | {k:.3f} | {e:.3f} | {k1 / (g * k):.0%} | {e1 / (g * e):.0%} | "
                      f"{max(0.0, (e - k) / e):.0%} | {res.get((v, r['gpus']), 'not checked')} |")
        md.append("")
    return md


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    cdir, bdir = Path(sys.argv[1]), Path(sys.argv[2])
    mdir = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    md = [f"# Results summary", "", f"Sources: `{cdir}`, `{bdir}`" + (f", `{mdir}`" if mdir else "") + ".", ""]
    md += check_section(cdir)
    md += bench_section(bdir)
    if mdir:
        md += mgpu_section(mdir)
    out = Path("results/summary.md")
    out.write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
