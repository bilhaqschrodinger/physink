from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
from urllib.parse import urlparse

import tldextract

_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=None)

# Domain resmi populer (Indonesia & Global) untuk deteksi typosquatting & impersonation.
# Format: registrable_domain -> (nama_merek, alias_kata_kunci_merek)
OFFICIAL_BRANDS: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    # Perbankan & Keuangan Indonesia
    "bca.co.id": ("BCA", ("bca", "klikbca", "mybca")),
    "klikbca.com": ("BCA", ("klikbca",)),
    "bri.co.id": ("BRI", ("bri", "brimo", "bankbri")),
    "bankmandiri.co.id": ("Bank Mandiri", ("mandiri", "livin", "bankmandiri")),
    "bni.co.id": ("BNI", ("bni", "wondr", "bankbni")),
    "btn.co.id": ("BTN", ("btn", "bankbtn")),
    "bankbsi.co.id": ("BSI", ("bankbsi", "bsimobile")),
    "cimbniaga.co.id": ("CIMB Niaga", ("cimbniaga", "octomobile")),
    "bi.go.id": ("Bank Indonesia", ("bankindonesia",)),
    "ojk.go.id": ("OJK", ("ojk",)),
    # E-Wallet & Fintech Indonesia
    "dana.id": ("DANA", ("dana", "danakaget")),
    "ovo.id": ("OVO", ("ovo",)),
    "gopay.co.id": ("GoPay", ("gopay",)),
    "linkaja.id": ("LinkAja", ("linkaja",)),
    "shopeepay.co.id": ("ShopeePay", ("shopeepay",)),
    # E-Commerce & Layanan Digital Indonesia
    "tokopedia.com": ("Tokopedia", ("tokopedia",)),
    "shopee.co.id": ("Shopee", ("shopee",)),
    "lazada.co.id": ("Lazada", ("lazada",)),
    "blibli.com": ("Blibli", ("blibli",)),
    "bukalapak.com": ("Bukalapak", ("bukalapak",)),
    "traveloka.com": ("Traveloka", ("traveloka",)),
    "tiket.com": ("tiket.com", ("tiket",)),
    "gojek.com": ("Gojek", ("gojek",)),
    "grab.com": ("Grab", ("grab",)),
    "telkomsel.com": ("Telkomsel", ("telkomsel", "mytelkomsel")),
    "pln.co.id": ("PLN", ("plnmobile",)),
    "kai.id": ("KAI", ("keretaapi",)),
    "jne.co.id": ("JNE", ("jne",)),
    "posindonesia.co.id": ("Pos Indonesia", ("posindonesia",)),
    # Pemerintahan Indonesia
    "pajak.go.id": ("DJP Pajak", ("djponline", "pajak")),
    "bpjs-kesehatan.go.id": ("BPJS Kesehatan", ("bpjs",)),
    "kemkes.go.id": ("Kemenkes", ("kemkes", "satusehat")),
    "go.id": ("Pemerintah RI", ()),
    # Global populer
    "google.com": ("Google", ("google", "gmail")),
    "facebook.com": ("Facebook", ("facebook",)),
    "instagram.com": ("Instagram", ("instagram",)),
    "whatsapp.com": ("WhatsApp", ("whatsapp",)),
    "apple.com": ("Apple", ("apple", "icloud")),
    "microsoft.com": ("Microsoft", ("microsoft", "office365", "outlook")),
    "paypal.com": ("PayPal", ("paypal",)),
    "amazon.com": ("Amazon", ("amazon",)),
    "netflix.com": ("Netflix", ("netflix",)),
    "github.com": ("GitHub", ("github",)),
    "linkedin.com": ("LinkedIn", ("linkedin",)),
    "tiktok.com": ("TikTok", ("tiktok",)),
    "binance.com": ("Binance", ("binance",)),
}

_LEET_TABLE = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t", "8": "b"})


@dataclass(frozen=True)
class BrandCheckResult:
    status: str  # "official" | "typosquatting" | "impersonation" | "none"
    brand_name: Optional[str] = None
    official_domain: Optional[str] = None
    detail: str = ""


def _deleet(text: str) -> str:
    s = text.lower().translate(_LEET_TABLE)
    return s.replace("rn", "m").replace("vv", "w")


def _levenshtein(a: str, b: str, max_dist: int = 2) -> int:
    if abs(len(a) - len(b)) > max_dist:
        return max_dist + 1
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        row_min = i
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            val = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            curr.append(val)
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev = curr
    return prev[-1]


def check_brand_impersonation(normalized_url: str) -> BrandCheckResult:
    """Deteksi apakah URL adalah domain resmi, typosquatting, atau meniru merek populer."""
    if not normalized_url:
        return BrandCheckResult(status="none")

    parsed = urlparse(normalized_url)
    host = (parsed.hostname or "").strip(".").lower()
    if not host:
        return BrandCheckResult(status="none")

    ext = _EXTRACTOR(host)
    reg_domain = f"{ext.domain}.{ext.suffix}" if (ext.domain and ext.suffix) else host
    domain_core = (ext.domain or host).lower()

    # 1. Exact official registrable domain
    if reg_domain in OFFICIAL_BRANDS:
        brand_name, _ = OFFICIAL_BRANDS[reg_domain]
        return BrandCheckResult(
            status="official",
            brand_name=brand_name,
            official_domain=reg_domain,
            detail=f"Domain utama cocok dengan situs resmi {brand_name} ({reg_domain}).",
        )

    # 2. Combo-squatting / brand token inside fake host or subdomain (exact non-homoglyph match)
    host_tokens = [
        tok
        for tok in host.replace(".", "-").split("-")
        if tok and tok not in {"www", "com", "co", "id", "go", "ac", "org", "net"}
    ]
    deleet_core = _deleet(domain_core)

    for off_dom, (brand_name, aliases) in OFFICIAL_BRANDS.items():
        if not aliases:
            continue
        for alias in aliases:
            if len(alias) < 3:
                continue
            if alias in host_tokens:
                return BrandCheckResult(
                    status="impersonation",
                    brand_name=brand_name,
                    official_domain=off_dom,
                    detail=(
                        f"Host '{host}' mencantumkan nama '{brand_name}', tetapi domain utamanya "
                        f"'{reg_domain}' bukan domain resmi '{off_dom}'."
                    ),
                )
            if len(alias) >= 5 and alias in domain_core and reg_domain != off_dom:
                return BrandCheckResult(
                    status="impersonation",
                    brand_name=brand_name,
                    official_domain=off_dom,
                    detail=(
                        f"Domain '{reg_domain}' mengandung merek '{brand_name}' namun bukan situs resmi '{off_dom}'."
                    ),
                )

    # 3. Typosquatting / homoglyph check against official core names (len >= 5 to avoid short-acronym collisions)
    if len(domain_core) >= 4:
        for off_dom, (brand_name, _) in OFFICIAL_BRANDS.items():
            off_ext = _EXTRACTOR(off_dom)
            off_core = (off_ext.domain or "").lower()
            if len(off_core) < 5:
                continue
            max_d = 2 if len(off_core) >= 7 else 1
            dist_raw = _levenshtein(domain_core, off_core, max_dist=max_d)
            dist_deleet = _levenshtein(deleet_core, off_core, max_dist=max_d)
            best_dist = min(dist_raw, dist_deleet)
            if 0 <= best_dist <= max_d and reg_domain != off_dom:
                note = (
                    "meniru huruf/angka (homoglyph)"
                    if dist_deleet == 0 and dist_raw > 0
                    else f"selisih {best_dist} karakter"
                )
                return BrandCheckResult(
                    status="typosquatting",
                    brand_name=brand_name,
                    official_domain=off_dom,
                    detail=(
                        f"Domain '{reg_domain}' sangat mirip dengan situs resmi {brand_name} "
                        f"('{off_dom}', {note})."
                    ),
                )

    return BrandCheckResult(status="none")
