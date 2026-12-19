#!/usr/bin/env python3
import subprocess, sys, tempfile, os

LLVM = "/opt/rocm/llvm/bin"

def dump_fatbin(obj, pats):
    with tempfile.TemporaryDirectory() as td:
        fb = os.path.join(td, "fb.bin")
        elf = os.path.join(td, "gfx906.elf")
        subprocess.check_call([f"{LLVM}/llvm-objcopy", "--dump-section", f".hip_fatbin={fb}", obj],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        listed = subprocess.check_output([f"{LLVM}/clang-offload-bundler", "--type=o", f"--input={fb}", "--list"], text=True)
        tgt = [l.strip() for l in listed.splitlines() if "gfx906" in l][0]
        subprocess.check_call([f"{LLVM}/clang-offload-bundler", "--type=o", f"--targets={tgt}", f"--input={fb}", f"--output={elf}", "--unbundle"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        notes = subprocess.check_output([f"{LLVM}/llvm-readelf", "--notes", elf], text=True, errors="replace")
        kernels = []
        cur = {}
        for raw in notes.splitlines():
            l = raw.strip()
            if l.startswith("- .args:"):
                if cur.get("name"): kernels.append(cur)
                cur = {"name":"", "vgpr":0, "sgpr":0, "spill":0, "lds":0, "mf":0}
            elif l.startswith(".name:"): cur["name"] = l.split(":",1)[1].strip()
            elif l.startswith(".vgpr_count:"): cur["vgpr"] = int(l.split(":",1)[1].strip())
            elif l.startswith(".sgpr_count:"): cur["sgpr"] = int(l.split(":",1)[1].strip())
            elif l.startswith(".private_segment_fixed_size:"): cur["spill"] = int(l.split(":",1)[1].strip())
            elif l.startswith(".group_segment_fixed_size:"): cur["lds"] = int(l.split(":",1)[1].strip())
            elif l.startswith(".max_flat_workgroup_size:"): cur["mf"] = int(l.split(":",1)[1].strip())
        if cur.get("name"): kernels.append(cur)

        dis = subprocess.check_output([f"{LLVM}/llvm-objdump", "-d", "--mcpu=gfx906", elf], text=True, errors="ignore")
        fn_cur = None
        counts = {}
        for line in dis.splitlines():
            if line.endswith(">:"):
                fn = line.split("<", 1)[1].rsplit(">:", 1)[0]
                fn_cur = fn if any(p in fn for p in pats) else None
                if fn_cur: counts[fn_cur] = {"dot4":0, "buf_spill":0, "ds_rd":0, "ds_wr":0, "gload":0, "fma":0, "total":0}
            elif fn_cur and "\t" in line:
                counts[fn_cur]["total"] += 1
                if "v_dot4_i32_i8" in line: counts[fn_cur]["dot4"] += 1
                if ("buffer_load" in line or "buffer_store" in line) and "offen" in line: counts[fn_cur]["buf_spill"] += 1
                if "ds_read" in line: counts[fn_cur]["ds_rd"] += 1
                if "ds_write" in line: counts[fn_cur]["ds_wr"] += 1
                if "global_load" in line: counts[fn_cur]["gload"] += 1
                if "v_fma_f32" in line or "v_fmac_f32" in line or "v_mac_f32" in line: counts[fn_cur]["fma"] += 1

        for k in kernels:
            nm = k["name"]
            if not any(p in nm for p in pats): continue
            dem = subprocess.check_output(["c++filt", nm], text=True).strip()
            c = counts.get(nm, {})
            print(dem)
            print(f"  vgpr={k['vgpr']} sgpr={k['sgpr']} spill={k['spill']}B lds={k['lds']}B max_flat={k['mf']} | "
                  f"tot={c.get('total',0)} dot4={c.get('dot4',0)} fma={c.get('fma',0)} ds_rd={c.get('ds_rd',0)} ds_wr={c.get('ds_wr',0)} gload={c.get('gload',0)} buf_spill={c.get('buf_spill',0)}")

dump_fatbin(sys.argv[1], sys.argv[2:])
