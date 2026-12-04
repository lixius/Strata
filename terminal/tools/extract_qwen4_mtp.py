#!/usr/bin/env python3
"""
Extract Qwen4-35B-A3B's embedded MTP block (blk.40.*) from Shard 1 GGUF directly into a
Strata MtpDrafter runtime directory (experts.bin + experts.txt + dense.bin + dense.txt).
"""
import argparse, pathlib, sys
import numpy as np

def q8_0(x: np.ndarray) -> bytes:
    b = x.reshape(-1, 32).astype(np.float32)
    amax = np.abs(b).max(axis=1)
    d = amax / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    v = b * inv[:, None]
    q = (np.sign(v) * np.floor(np.abs(v) + 0.5)).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()

def f32_to_bf16(x: np.ndarray) -> bytes:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    # round-to-nearest-even
    rounding = ((u >> 16) & 1) + 0x7fff
    return ((u + rounding) >> 16).astype("<u2").tobytes()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--tools-dir", required=True, help="Strata terminal/tools directory")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    sys.path.insert(0, a.tools_dir)
    import gguf_reader as G
    from _paths import gguf_lib
    gguf = gguf_lib()

    src = pathlib.Path(a.gguf)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    g = G.GGUFFile(src)
    mm = np.memmap(src, dtype=np.uint8, mode="r")
    T = {t.name: t for t in g.tensors}

    md = g.metadata
    arch = md["general.architecture"]
    n_trunk = int(md[f"{arch}.block_count"]) - int(md[f"{arch}.nextn_predict_layers"])
    H = int(md[f"{arch}.embedding_length"])
    FF = int(md[f"{arch}.expert_feed_forward_length"])
    NE = int(md[f"{arch}.expert_count"])
    HC = int(md[f"{arch}.hyper_connection.count"])
    HC_LR = int(md[f"{arch}.hyper_connection.low_rank"])
    pfx = f"blk.{n_trunk}."
    print(f"Extracting embedded MTP block {pfx}* (H={H}, FF={FF}, NE={NE}, HC={HC}, HC_LR={HC_LR})")

    def raw_of(name):
        t = T[name]
        n = t.expected_bytes()
        return mm[g.data_start + t.offset : g.data_start + t.offset + n]

    def dequant_f32(name):
        t = T[name]
        raw = raw_of(name)
        if t.type_name == "F32":
            return raw.view(np.float32).copy()
        if t.type_name == "F16":
            return raw.view(np.float16).astype(np.float32)
        if t.type_name == "BF16":
            return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        return gguf.quants.dequantize(raw, gguf.GGMLQuantizationType[t.type_name]).astype(np.float32).reshape(-1)

    # 1. Native experts.bin + experts.txt ([gate | up | down] per expert)
    t_g = T[pfx + "ffn_gate_exps.weight"]
    t_u = T[pfx + "ffn_up_exps.weight"]
    t_d = T[pfx + "ffn_down_exps.weight"]
    assert t_g.type_id == t_u.type_id
    bg = raw_of(t_g.name).reshape(NE, -1)
    bu = raw_of(t_u.name).reshape(NE, -1)
    bd = raw_of(t_d.name).reshape(NE, -1)
    blob_bytes = bg.shape[1] + bu.shape[1] + bd.shape[1]
    with open(out / "experts.bin", "wb") as f:
        for e in range(NE):
            f.write(bg[e].tobytes())
            f.write(bu[e].tobytes())
            f.write(bd[e].tobytes())
    (out / "experts.txt").write_text(
        f"format native\n"
        f"gu_type {t_g.type_id}\n"
        f"d_type {t_d.type_id}\n"
        f"n_expert {NE}\n"
        f"n_embd {H}\n"
        f"n_ff {FF}\n"
        f"blob_bytes {blob_bytes}\n",
        encoding="utf-8",
    )
    print(f"  experts.bin: {NE} x {blob_bytes} B = {NE*blob_bytes/1048576:.1f} MiB ({t_g.type_name}/{t_d.type_name})")

    # 2. dense.bin + dense.txt
    entries = []  # (short_name, kind, rows, cols, raw_bytes)

    def add_f32(dst_name, src_name):
        arr = dequant_f32(src_name)
        entries.append((dst_name, "f32", 1, arr.size, arr.astype("<f4").tobytes()))

    def add_bf16(dst_name, src_name, rows, cols):
        arr = dequant_f32(src_name).reshape(rows, cols)
        entries.append((dst_name, "bf16", rows, cols, f32_to_bf16(arr)))

    def add_q8(dst_name, src_name, rows, cols):
        t = T[src_name]
        if t.type_name == "Q8_0":
            raw = raw_of(src_name).tobytes()
        else:
            arr = dequant_f32(src_name).reshape(rows, cols)
            raw = q8_0(arr)
        entries.append((dst_name, "q8_0", rows, cols, raw))

    # Norms (GGUF already has Gemma +1 folded in!)
    add_f32("pre_fc_norm_embedding.weight", pfx + "nextn.enorm.weight")
    add_f32("pre_fc_norm_hidden.weight", pfx + "nextn.hnorm.weight")
    add_f32("hyper_connection_mixer.hc_norm.weight", pfx + "nextn.hc_head_norm.weight")
    add_f32("attn_hyper_connection.hc_norm.weight", pfx + "hc_attn_norm.weight")
    add_f32("mlp_hyper_connection.hc_norm.weight", pfx + "hc_ffn_norm.weight")
    add_f32("self_attn.q_norm.weight", pfx + "attn_q_norm.weight")
    add_f32("self_attn.k_norm.weight", pfx + "attn_k_norm.weight")

    # Split eh_proj [ne0=2*H, ne1=H] -> row-major (H, 2*H) -> fc_embedding[:, :H] + fc_hidden[:, H:]
    eh = dequant_f32(pfx + "nextn.eh_proj.weight").reshape(H, 2 * H)
    entries.append(("fc_embedding.weight", "q8_0", H, H, q8_0(np.ascontiguousarray(eh[:, :H]))))
    entries.append(("fc_hidden.weight", "q8_0", H, H, q8_0(np.ascontiguousarray(eh[:, H:]))))

    # Head HC mixer
    add_bf16("hyper_connection_mixer.input_mix_weight_down.weight", pfx + "nextn.hc_head_down.weight", HC_LR, HC * H)
    add_bf16("hyper_connection_mixer.input_mix_weight_up.weight", pfx + "nextn.hc_head_up.weight", HC * H, HC_LR)

    # Attn & MLP HC (split down_inject [ne0=HC*H, ne1=HC_LR+HC] -> row-major (HC_LR+HC, HC*H))
    for g_k, d_k in (("hc_attn", "attn_hyper_connection"), ("hc_ffn", "mlp_hyper_connection")):
        di = dequant_f32(pfx + f"{g_k}_down_inject.weight").reshape(HC_LR + HC, HC * H)
        entries.append((f"{d_k}.input_mix_weight_down.weight", "bf16", HC_LR, HC * H, f32_to_bf16(di[:HC_LR])))
        entries.append((f"{d_k}.block_inject_weight.weight", "bf16", HC, HC * H, f32_to_bf16(di[HC_LR:])))
        add_bf16(f"{d_k}.input_mix_weight_up.weight", pfx + f"{g_k}_up.weight", HC * H, HC_LR)

    # Attention Q/K/V/O (q8_0)
    for g_s, d_s in (("attn_q", "self_attn.q_proj"), ("attn_k", "self_attn.k_proj"),
                     ("attn_v", "self_attn.v_proj"), ("attn_output", "self_attn.o_proj")):
        t = T[pfx + g_s + ".weight"]
        add_q8(d_s + ".weight", t.name, int(t.shape[1]), int(t.shape[0]))

    # Shared expert & routers
    for g_s, d_s in (("ffn_gate_shexp", "mlp.shared_expert.gate_proj"),
                     ("ffn_up_shexp", "mlp.shared_expert.up_proj"),
                     ("ffn_down_shexp", "mlp.shared_expert.down_proj")):
        t = T[pfx + g_s + ".weight"]
        add_q8(d_s + ".weight", t.name, int(t.shape[1]), int(t.shape[0]))
    add_bf16("mlp.gate.weight", pfx + "ffn_gate_inp.weight", NE, H)
    add_bf16("mlp.shared_expert_gate.weight", pfx + "ffn_gate_inp_shexp.weight", 1, H)

    lines, off = [], 0
    with open(out / "dense.bin", "wb") as f:
        for short, kind, rows, cols, raw in entries:
            pad = (-off) % 256
            f.write(b"\0" * pad)
            off += pad
            f.write(raw)
            lines.append(f"{short} {kind} {rows} {cols} {off} {len(raw)}")
            off += len(raw)
    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  dense.bin: {off/1048576:.1f} MiB, {len(lines)} tensors -> {out}")

if __name__ == "__main__":
    main()
