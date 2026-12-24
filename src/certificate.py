"""Virtual project certificate generator.

    python -m src.certificate --name "Bhramyajit Bandyopadhyay" \
        --out certificate.html

Issues a self-contained HTML certificate for completing/building the
Market Risk Suite, stamped with the suite's verified headline numbers
(read from results/results.json when present). This is a project
showcase certificate issued by the project itself — it is NOT an
accredited qualification and says so on its face."""
import argparse, hashlib, json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).parent.parent

def headline_numbers():
    p = ROOT / "results/results.json"
    if p.exists():
        r = json.loads(p.read_text())
        m = r["var_es"]["methods"]
        return {
            "garch_var99": m["garch_fhs"]["var99_pct"],
            "gaussian_exceptions": r["var_es"]["backtests_99_rolling250"][1]["exceptions"],
            "dv01": r["fixed_income"]["bonds"]["10Y_7.21_2036"]["dv01_per100"] * 10_000,
            "iv_error": r["options"]["max_iv_roundtrip_error"],
        }
    return {"garch_var99": 3.38, "gaussian_exceptions": 49,
            "dv01": 6968, "iv_error": 3.4e-11}

def certificate_html(name, issued=None):
    n = headline_numbers()
    issued = issued or date.today().isoformat()
    cert_id = hashlib.sha256(f"{name}|{issued}|market-risk-suite-india"
                             .encode()).hexdigest()[:16].upper()
    return f"""<!DOCTYPE html><html><head><meta charset='utf-8'>
<title>Certificate — Market Risk Suite India</title><style>
body{{margin:0;background:#0b1622;font-family:Georgia,serif;color:#e8eef4}}
.cert{{max-width:900px;margin:3rem auto;padding:3.5rem;border:2px solid #f5c451;
border-radius:18px;background:linear-gradient(160deg,#10202f,#0b1622);text-align:center}}
.kicker{{letter-spacing:.35em;color:#2dd4bf;font-family:system-ui,sans-serif;font-size:.8rem}}
h1{{font-size:2.6rem;margin:.6rem 0}}.name{{font-size:2.2rem;color:#f5c451;margin:1.2rem 0}}
p{{line-height:1.65;color:#c6d6e4}}.stats{{display:flex;gap:1rem;justify-content:center;flex-wrap:wrap;margin:1.6rem 0}}
.stat{{border:1px solid #1e3a52;border-radius:12px;padding:.9rem 1.1rem;min-width:150px}}
.stat b{{display:block;font-size:1.5rem;color:#2dd4bf}}
.small{{font-size:.82rem;color:#8aa5ba;font-family:system-ui,sans-serif}}
.seal{{width:92px;height:92px;border:2px solid #f5c451;border-radius:50%;margin:1.4rem auto;
display:flex;align-items:center;justify-content:center;color:#f5c451;
font-family:system-ui,sans-serif;font-size:.68rem;letter-spacing:.12em;padding:.6rem}}
</style></head><body><div class='cert'>
<p class='kicker'>MARKET RISK SUITE — INDIA</p>
<h1>Certificate of Project Completion</h1>
<p>This certifies that</p><div class='name'>{name}</div>
<p>designed, built and validated a three-engine market-risk suite —
Value at Risk / Expected Shortfall backtested on 2,916 days of real NSE data,
India G-Sec fixed-income risk on observed yields, and an options Greeks /
implied-volatility engine — with stress testing, extreme-value tails,
regime analysis and faithful replicas of three reference project specs.</p>
<div class='stats'>
<div class='stat'><b>{n['garch_var99']:.2f}%</b>GARCH-FHS VaR 99%</div>
<div class='stat'><b>{n['gaussian_exceptions']} vs 26.7</b>Gaussian exceptions, rejected</div>
<div class='stat'><b>&#8377;{n['dv01']:,.0f}</b>10Y DV01 / &#8377;1 crore</div>
<div class='stat'><b>{n['iv_error']:.1e}</b>IV solver round-trip error</div>
</div>
<div class='seal'>BACKTESTED<br>NOT JUST<br>FORMULAS</div>
<p class='small'>Issued {issued} · Certificate ID {cert_id} ·
Verify at github.com/risootooo/market-risk-suite-india<br>
Virtual project showcase certificate issued by the project itself.
Not an accredited qualification, degree, or professional certification.</p>
</div></body></html>""", cert_id

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="certificate.html")
    a = ap.parse_args(argv)
    html, cert_id = certificate_html(a.name)
    Path(a.out).write_text(html)
    print(json.dumps({"certificate": a.out, "id": cert_id, "name": a.name}))
    return cert_id

if __name__ == "__main__":
    main()
