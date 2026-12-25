from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from typing import Dict, List
from urllib.parse import urlparse

import tldextract

FEATURE_ORDER: List[str] = [
    # 10 fitur leksikal dasar (urutan dipertahankan)
    "panjang_url",
    "jumlah_titik",
    "jumlah_tanda_hubung",
    "jumlah_garis_miring",
    "alamat_ip",
    "panjang_domain",
    "jumlah_subdomain",
    "panjang_path",
    "jumlah_tanda_tanya",
    "kata_kunci_sensitif",
    # 18 fitur leksikal lanjutan (offline, deterministik, integer)
    "panjang_host",
    "panjang_tld",
    "tld_berisiko",
    "tld_tepercaya",
    "jumlah_angka_url",
    "jumlah_angka_host",
    "rasio_angka_url_x100",
    "jumlah_karakter_khusus",
    "ada_simbol_at",
    "panjang_query",
    "jumlah_parameter_query",
    "jumlah_segmen_path",
    "entropi_url_x100",
    "entropi_host_x100",
    "panjang_token_maks",
    "ada_ekstensi_berisiko",
    "jumlah_strip_host",
    "rasio_vokal_host_x100",
]

SENSITIVE_KEYWORDS: List[str] = [
    "login", "verify", "update", "secure", "account", "bank",
    "dana", "kaget", "klaim", "hadiah", "bonus", "promo",
    "otp", "password", "confirm", "signin", "wallet", "auth",
    "billing", "suspend", "unlock", "alert", "rekening",
]

SHORTENER_DOMAINS = {
    "bit.ly", "tinyurl.com", "t.co", "s.id", "cutt.ly",
    "goo.gl", "ow.ly", "is.gd", "buff.ly", "rb.gy",
    "shorturl.at", "lnkd.in",
}

RISKY_TLDS = {
    "xyz", "top", "tk", "ml", "ga", "cf", "gq", "pw", "cc",
    "club", "buzz", "icu", "site", "online", "live", "info",
    "click", "link", "work", "vip", "my.id", "biz.id", "ru",
    "cn", "su", "rest", "cfd", "sbs",
}

TRUSTED_TLDS = {
    "gov", "edu", "mil", "go.id", "ac.id", "sch.id", "or.id",
    "co.id", "desa.id", "mil.id", "gov.uk", "ac.uk", "edu.au",
    "gov.au", "gov.sg", "edu.sg",
}

RISKY_EXTENSIONS = (
    ".php", ".exe", ".zip", ".rar", ".apk", ".scr", ".cgi", ".bin", ".js",
)

SPECIAL_CHARS = set("@_=&%;~+$")
VOWELS = set("aeiou")

_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=None)
_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize_url(url: str) -> str:
    if not isinstance(url, str):
        return ""
    cleaned = url.strip().lower()
    if not cleaned:
        return ""
    if not _SCHEME_RE.match(cleaned):
        cleaned = f"http://{cleaned}"
    return cleaned


def _is_ipv4_host(host: str) -> int:
    if not host:
        return 0
    candidate = host.strip("[]")
    try:
        addr = ipaddress.ip_address(candidate)
        return 1 if addr.version == 4 else 0
    except ValueError:
        return 0


def _shannon_entropy_x100(text: str) -> int:
    if not text:
        return 0
    n = len(text)
    counts = Counter(text)
    ent = -sum((c / n) * math.log2(c / n) for c in counts.values())
    return int(round(ent * 100))


def _extract_domain_parts(normalized_url: str) -> tuple[str, str, int]:
    parsed = urlparse(normalized_url)
    host = (parsed.hostname or "").strip(".")
    ext = _EXTRACTOR(host)
    if ext.domain and ext.suffix:
        registrable_domain = f"{ext.domain}.{ext.suffix}"
        sub_labels = [p for p in ext.subdomain.split(".") if p and p != "www"]
        subdomain_level = len(sub_labels)
    else:
        registrable_domain = host
        subdomain_level = 0
    return host, registrable_domain, subdomain_level


def is_shortener(url: str) -> bool:
    normalized = normalize_url(url)
    if not normalized:
        return False
    host, registrable_domain, _ = _extract_domain_parts(normalized)
    return host in SHORTENER_DOMAINS or registrable_domain in SHORTENER_DOMAINS


def extract_features(url: str) -> Dict[str, int]:
    normalized = normalize_url(url)
    parsed = urlparse(normalized) if normalized else urlparse("")
    host = (parsed.hostname or "").strip(".")
    ext = _EXTRACTOR(host)
    if ext.domain and ext.suffix:
        registrable_domain = f"{ext.domain}.{ext.suffix}"
        sub_labels = [p for p in ext.subdomain.split(".") if p and p != "www"]
        subdomain_level = len(sub_labels)
        suffix = ext.suffix
        domain_label = ext.domain
    else:
        registrable_domain = host
        subdomain_level = 0
        suffix = ""
        domain_label = host

    path = parsed.path or ""
    query = parsed.query or ""
    target_text = f"{host}{path}?{query}" if query else f"{host}{path}"

    keyword_hits = sum(
        1 for kw in SENSITIVE_KEYWORDS if re.search(rf"\b{re.escape(kw)}\b", target_text)
    )

    digits_url = sum(1 for ch in target_text if ch.isdigit())
    digits_host = sum(1 for ch in host if ch.isdigit())
    digit_ratio_x100 = int(round(100 * digits_url / max(len(target_text), 1))) if target_text else 0
    special_count = sum(1 for ch in target_text if ch in SPECIAL_CHARS)
    query_params = (query.count("&") + 1) if query else 0
    path_segments = len([seg for seg in path.split("/") if seg])

    tokens = _TOKEN_RE.findall(target_text)
    max_token_len = max((len(t) for t in tokens), default=0)
    risky_ext = 1 if path.endswith(RISKY_EXTENSIONS) else 0

    alpha_domain = [ch for ch in domain_label if ch.isalpha()]
    vowel_ratio_x100 = (
        int(round(100 * sum(1 for ch in alpha_domain if ch in VOWELS) / len(alpha_domain)))
        if alpha_domain
        else 0
    )

    return {
        "panjang_url": len(normalized),
        "jumlah_titik": normalized.count("."),
        "jumlah_tanda_hubung": normalized.count("-"),
        "jumlah_garis_miring": normalized.count("/"),
        "alamat_ip": _is_ipv4_host(host),
        "panjang_domain": len(registrable_domain),
        "jumlah_subdomain": subdomain_level,
        "panjang_path": len(path),
        "jumlah_tanda_tanya": normalized.count("?"),
        "kata_kunci_sensitif": keyword_hits,
        "panjang_host": len(host),
        "panjang_tld": len(suffix),
        "tld_berisiko": 1 if suffix in RISKY_TLDS else 0,
        "tld_tepercaya": 1 if suffix in TRUSTED_TLDS else 0,
        "jumlah_angka_url": digits_url,
        "jumlah_angka_host": digits_host,
        "rasio_angka_url_x100": digit_ratio_x100,
        "jumlah_karakter_khusus": special_count,
        "ada_simbol_at": 1 if "@" in normalized else 0,
        "panjang_query": len(query),
        "jumlah_parameter_query": query_params,
        "jumlah_segmen_path": path_segments,
        "entropi_url_x100": _shannon_entropy_x100(target_text),
        "entropi_host_x100": _shannon_entropy_x100(host),
        "panjang_token_maks": max_token_len,
        "ada_ekstensi_berisiko": risky_ext,
        "jumlah_strip_host": host.count("-"),
        "rasio_vokal_host_x100": vowel_ratio_x100,
    }


def extract_feature_vector(url: str) -> List[int]:
    feats = extract_features(url)
    return [feats[name] for name in FEATURE_ORDER]
