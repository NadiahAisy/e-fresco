"""Tabel T6 (validasi perangkat S6) dari rd_s6_analisis.json. SPEC 9.28 dan 9.30."""
import hashlib, json, os, statistics as st

SRC, SHA16 = "rd_s6_analisis.json", "fc73445467a20e60"
raw = open(SRC, "rb").read()
h = hashlib.sha256(raw).hexdigest()[:16]
if h != SHA16:
    raise SystemExit(f"hash {SRC} berubah: {h} != {SHA16}")
d = json.loads(raw)

def ms(v):   # mean ± SD
    return f"{st.mean(v):.3f} ± {st.stdev(v):.3f}"
def rg(v, f="{:.2f}"):   # mean [min–max]
    return f"{f.format(st.mean(v))} [{f.format(min(v))}–{f.format(max(v))}]"

LAB = {
 "en": ["Indicator", "Runs", "Final accuracy (mean ± SD)", "Macro-F1 (mean ± SD)",
        "Worst-resident accuracy (mean ± SD)", "Jain index, mean [min–max]",
        "Max waiting age, rounds [min–max] (Ā)", "select() median on RPi 5, ms (max)",
        "Heartbeat bytes per round (mean)", "Measured net energy, phone, J",
        "Measured net energy, laptop, J", "Energy, RPi 4 (time × 0.925 W, assumed), J",
        "Server-side model energy, J", "Overshoot vs. budget, model (mean)",
        "Feasibility K1 / K2 / K4"],
 "id": ["Indikator", "Jumlah run", "Akurasi akhir (rerata ± SD)", "Macro-F1 (rerata ± SD)",
        "Akurasi residen terburuk (rerata ± SD)", "Indeks Jain, rerata [min–maks]",
        "Umur tunggu maks, ronde [min–maks] (Ā)", "Median select() di RPi 5, ms (maks)",
        "Byte heartbeat per ronde (rerata)", "Energi bersih terukur, ponsel, J",
        "Energi bersih terukur, laptop, J", "Energi RPi 4 (waktu × 0,925 W, asumsi), J",
        "Energi model sisi server, J", "Overshoot terhadap anggaran, model (rerata)",
        "Kelayakan K1 / K2 / K4"],
}

kol = {}
for k in (1, 2):
    R = [r for r in d["runs"] if r["k"] == k]
    M = [r["metrics"] for r in R]
    ep = lambda dev: [r["energi_per_perangkat"][dev]["e_net_j"] for r in R]
    um = [r["umur_tunggu_maks"] for r in R]
    kol[k] = [
        str(len(R)),
        ms([m["acc_final"] for m in M]),
        ms([m["macro_f1_final"] for m in M]),
        ms([m["worst_resident"] for m in M]),
        rg([m["jain"] for m in M], "{:.3f}"),
        f"{min(um)}–{max(um)} ({R[0]['a_bar']:.2f})",
        f"{max(r['select_ms_median'] for r in R):.2f}",
        f"{st.mean(r['hb_bytes_per_ronde'] for r in R):.0f}",
        rg(ep("wearable")),
        rg(ep("caregiver_pc"), "{:.1f}"),
        rg(ep("room_hub")),
        rg([m["energy_total"] for m in M]),
        f"{st.mean(r['overshoot_server'] for r in R):+.1%}",
        None,   # diisi dari ringkasan kriteria di bawah
    ]

# kriteria K1/K2/K4 sebagaimana tercatat di JSON (tidak dihitung ulang di sini)
for k in (1, 2):
    c = d["kriteria"][str(k)]
    ok = lambda b: "pass" if b else "FAIL"
    kol[k][-1] = (f"{ok(c['K1_semua_selesai_144'])} / {ok(c['K2_lolos_lt_10ms'])} / "
                  f"{ok(c['K4_lolos_ge_4'])} ({c['K4_seed_capai_target']}/{c['jumlah_run']})")

os.makedirs("naskah_gambar/en", exist_ok=True); os.makedirs("naskah_gambar/id", exist_ok=True)
for bhs, lab in LAB.items():
    head = [lab[0], "K = 1", "K = 2"]
    rows = [[lab[i + 1], kol[1][i], kol[2][i]] for i in range(len(lab) - 1)]
    base = f"naskah_gambar/{bhs}/T6_device"
    with open(base + ".csv", "w", encoding="utf-8", newline="") as f:
        for r in [head] + rows:
            f.write(",".join('"' + c.replace('"', '""') + '"' for c in r) + "\n")
    with open(base + ".md", "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(head) + " |\n|" + "---|" * 3 + "\n")
        for r in rows:
            f.write("| " + " | ".join(r) + " |\n")
print(open("naskah_gambar/en/T6_device.md", encoding="utf-8").read())
print("sumber", SRC, SHA16)