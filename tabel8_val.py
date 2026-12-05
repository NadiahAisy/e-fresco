"""tabel8_val.py - hanya membaca waktu_tunggu.json dan mencetak baris Tabel 8 (R2.3). Tidak menulis berkas."""
import hashlib
import json

SRC = "waktu_tunggu.json"
SHA_EXPECTED = "379da792d9f524a9"
NAMA = [("utama", "fresco", "E-FRESCO"),
        ("utama", "fresco_tanpa_Z", "E-FRESCO without waiting queue"),
        ("utama", "fresco_Z_frek", "E-FRESCO with frequency queue"),
        ("utama", "random_selection", "Random"),
        ("utama", "energy_only_cs", "Energy-only"),
        ("utama", "latency_only_cs", "Latency-only"),
        ("utama", "fixed_weight_cs", "Fixed-weight"),
        ("utama", "adaptive_weight", "Adaptive-weight"),
        ("utama", "rpow_d10", "Power-of-Choice"),
        ("utama", "oort", "Oort"),
        ("utama", "yang_aou", "Age-based (Yang)"),
        ("utama_r22", "oldest_energy", "Oldest-eligible control"),
        ("utama_r22", "wics", "WICS"),
        ("utama_r22", "eacs_fl", "EACS-FL"),
        ("utama", "no_selection", "All clients (reference)")]


def main():
    raw = open(SRC, encoding="utf-8").read()
    sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    if sha != SHA_EXPECTED:
        raise SystemExit(f"BERHENTI: sha {SRC} = {sha}, bukan {SHA_EXPECTED}")
    J = json.loads(raw)
    print(f"a_bar = {J['a_bar']:.3f}")

    def f(d, k, pct=False):
        x = d.get(k)
        if not x:
            return "-"
        s = 100 if pct else 1
        return f"{s * x['median']:.1f} [{s * x['ci95'][0]:.1f}, {s * x['ci95'][1]:.1f}]"

    print("\nTABEL 8: metode | tunggu eligible maks | p90 W_sel | %clientronde>a_bar | %client>a_bar | jam-dinding maks")
    for blok, m, nama in NAMA:
        if m not in J["blok"][blok]:
            print(f"{nama}: tidak ada di blok {blok}")
            continue
        r = J["blok"][blok][m]["ringkas"]
        print(f"{nama} | {f(r, 'max_eligible_wait')} | {f(r, 'w_sel_p90')} | "
              f"{f(r, 'frac_clientround_over', True)} | {f(r, 'frac_client_over', True)} | {f(r, 'max_wall_wait')}")

    print("\nPER KELAS (p90 W_sel / % client-ronde > a_bar):")
    for blok, m, nama in NAMA:
        if m not in J["blok"][blok]:
            continue
        pk = J["blok"][blok][m]["per_kelas"]
        print(f"{nama} | " + " | ".join(
            f"{c}: {f(pk[c], 'w_sel_p90')} / {f(pk[c], 'frac_clientround_over', True)}" for c in pk))

    print("\nKONDISI KETAT (tunggu eligible maks / %clientronde>a_bar):")
    for blok in ["c2_E0.6", "d3_wearable0.7"]:
        for m, d in J["blok"][blok].items():
            r = d["ringkas"]
            print(f"{blok} {m} | {f(r, 'max_eligible_wait')} | {f(r, 'frac_clientround_over', True)}")


if __name__ == "__main__":
    main()
