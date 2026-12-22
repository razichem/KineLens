"""Opt-in integrations. Only explicit user actions can call these."""

import json, os, re
from urllib.request import Request, urlopen, build_opener, HTTPRedirectHandler
from urllib.parse import urlencode, urlsplit


def papers(query):
    url = "https://api.crossref.org/works?" + urlencode(
        {"query.bibliographic": query, "rows": 6, "select": "title,DOI,published"}
    )
    with urlopen(
        Request(url, headers={"User-Agent": "KineLens/0.1 (research desktop)"}),
        timeout=15,
    ) as r:
        data = json.load(r)
    results = []
    for p in data["message"]["items"]:
        if p.get("DOI") and p.get("title"):
            results.append(
                str(p.get("published", {}).get("date-parts", [["?"]])[0][0])
                + "   "
                + str(p["title"][0])
                + "\nhttps://doi.org/"
                + p["DOI"]
            )
    return "\n\n".join(results) or "No records"


def extract(path):
    from pypdf import PdfReader
    from os.path import getsize

    if getsize(path) > 15_000_000:
        raise ValueError("15 MB limit")
    doc = PdfReader(path)
    text = "\n".join((p.extract_text() or "")[:8000] for p in doc.pages[:12])
    dois = sorted(set(re.findall(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+", text, re.I)))
    hits = [
        s[:250]
        for s in text.splitlines()
        if re.search(
            r"activation energy|rate constant|kine[tT]ic|intermediate|half.life|انرژی فعال|سینتیک",
            s,
            re.I,
        )
    ]
    return (
        "DOI candidates\n"
        + "\n".join(dois[:30])
        + "\n\nKeyword matches\n"
        + "\n".join(hits[:20])
        + "\n\nText excerpt\n"
        + text[:3500]
    )


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def ask(prompt):
    url = os.getenv("KINELENS_URL", "")
    target = urlsplit(url)
    if (
        not target.hostname
        or target.username
        or not (
            target.scheme == "https"
            or (
                target.scheme == "http"
                and target.hostname in ("localhost", "127.0.0.1", "::1")
            )
        )
    ):
        raise ValueError("Configure KINELENS_URL (HTTPS or localhost)")
    model = os.environ["KINELENS_MODEL"]
    data = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "Discuss kinetics critically. Never invent results or sources. Distinguish hypotheses from calculations.",
            },
            {"role": "user", "content": prompt},
        ],
    }
    headers = {"Content-Type": "application/json"}
    if os.getenv("KINELENS_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["KINELENS_KEY"]
    with build_opener(NoRedirect()).open(
        Request(url, json.dumps(data).encode(), headers), timeout=35
    ) as r:
        return json.load(r)["choices"][0]["message"]["content"]


def advice(text, result, fa):
    if re.search("آزمایش|next|experiment", text, re.I):
        d = result["design"]
        if d:
            return (
                "اندازه‌گیری پیشنهادی با هزینه‌های فعلی"
                if fa
                else "Candidate under current costs"
            ) + f"  {d[0]}  ·  t = {d[1]:.5g} s"
        return (
            "گزینه متمایزکننده‌ای پیدا نشد"
            if fa
            else "No useful separation in this window."
        )
    m = result["best"]["model"]
    if "ambiguous" in result["flags"]:
        return (
            "چند مسیر سازگارند. اندازه‌گیری محصول یا حدواسط را بررسی کن."
            if fa
            else "Several schemes remain plausible. Measure a product or intermediate."
        )
    hypotheses = [
        (
            "تشکیل مستقیم محصول را با نمونه‌برداری سریع بررسی کن.",
            "Test direct conversion using early product observations.",
        ),
        (
            "تجمع گذرای I را با یک سیگنال مستقل بررسی کن.",
            "Check for transient I using an independent signal.",
        ),
        (
            "تولید هم‌زمان C را با یک روش مستقل بررسی کن.",
            "Check for coproduct C using a second assay.",
        ),
    ]
    return hypotheses[m][int(not fa)]
