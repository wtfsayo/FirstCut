"""Resolve first-party collections without importing local footage or shot lists."""

import json
import re
import subprocess as sp
import tempfile
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw

from .art import BLUE, INK, PAPER, SANS, text
from .research import AGENT, contains, terms

DVIDS = "https://www.dvidshub.net"
DISCLAIMER = "The appearance of U.S. Department of War (DoW) visual information does not imply or constitute DoW endorsement."
SMITHSONIAN = "https://api.si.edu/openaccess/api/v1.0/search"
GOV = "https://www.gov.za"


def _page(url, row):
    row.setdefault("searches", []).append(url)
    with urlopen(Request(url, headers={"User-Agent": AGENT}), timeout=12) as response:
        data = response.read(2_000_001)
        if not data or len(data) > 2_000_000:
            raise ValueError("Empty or oversized publisher record")
        return data


def event_films(event, row):
    year, _, series = event.partition(" ")
    if series != "Warrior Games":
        return []
    try:
        channel = ET.fromstring(_page(DVIDS + "/rss/podcast/181", row)).find("channel")
    except (OSError, ValueError, ET.ParseError) as exc:
        row["errors"].append(f"DVIDS: {exc}")
        return []
    if channel is None or channel.findtext("title") != series:
        row["errors"].append("DVIDS: unexpected feed")
        return []
    # The RSS copyright is not a reuse grant. Only admit filenames whose individual
    # DVIDS records say both PUBLIC DOMAIN and B-Roll. The index has no media URLs.
    rights = json.loads(Path(__file__).with_name("dvids-rights.json").read_text())
    results = []
    for entry in channel.findall("item"):
        title = " ".join(entry.findtext("title", "").split())
        enclosure = entry.find("enclosure")
        if enclosure is None or not contains(title, event):
            continue
        url = enclosure.get("url", "")
        match = re.fullmatch(r"https://www\.dvidshub\.net/podcast/download/\d+/(DOD_\d+)\.m4v", url)
        if not match or match[1] not in rights:
            continue
        size = enclosure.get("length", "")
        clock = entry.findtext("{*}duration", "")
        if (
            not size.isdecimal()
            or not 0 < int(size) <= 130_000_000
            or not re.fullmatch(r"\d\d:\d\d:\d\d", clock)
        ):
            continue
        h, m, s = map(int, clock.split(":"))
        video, author = rights[match[1]]
        results.append(
            {
                "provider": "DVIDS",
                "title": title,
                "description": entry.findtext("description", ""),
                "author": author + ", via DVIDS",
                "source": f"{DVIDS}/video/{video}",
                "license": "US public domain",
                "license_url": DVIDS + "/about/copyright",
                "url": url,
                "year": year,
                "duration": h * 3600 + m * 60 + s,
                "bytes": int(size),
            }
        )
    return results


def museum_images(web, queries, dialogue, row):
    if not queries:
        return {}
    results = {}
    query = "online_media_type:Images AND (" + " OR ".join(f'"{q}"' for q in queries) + ")"
    # DEMO_KEY is api.data.gov's public, rate-limited unauthenticated tier.
    data = web.fetch(SMITHSONIAN, {"q": query, "rows": 75, "api_key": "DEMO_KEY"}, row)
    for record in data.get("response", {}).get("rows", []):
        content = record.get("content", {})
        meta = content.get("descriptiveNonRepeating", {})
        title = re.sub(r"<[^>]+>", "", record.get("title", ""))
        if not meta.get("data_source") or not re.fullmatch(r"[\w.-]+", record.get("id", "")):
            continue
        names = content.get("freetext", {}).get("name", [])
        topics = set(terms(" ".join(content.get("indexedStructured", {}).get("topic", []))).split())
        credits = [
            n["content"].split(",")[0]
            for n in names
            if n.get("label", "").lower() in {"artist", "photographer", "maker"}
        ]
        for subject, kind in queries.items():
            if kind == "named":
                sitter = any(n.get("label") == "Sitter" and contains(n["content"], subject) for n in names)
                if not sitter or terms(title) != subject or not any(len(t) >= 4 for t in topics & dialogue):
                    continue
            elif (
                not terms(title).endswith(subject)
                or len(title.split()) > 8
                or terms(title).startswith(("boy ", "girl ", "male ", "female ", "study "))
            ):
                continue
            for image in meta.get("online_media", {}).get("media", []):
                url = image.get("content", "")
                if image.get("type") != "Images" or image.get("usage", {}).get("access") != "CC0":
                    continue
                if not re.fullmatch(r"https://ids\.si\.edu/ids/deliveryService\?id=[\w.-]+", url):
                    continue
                dates = content.get("freetext", {}).get("date", [])
                date = next((d["content"] for d in dates if re.fullmatch(r"\d{4}", d.get("content", ""))), "")
                asset = {
                    "provider": "Smithsonian Open Access",
                    "title": title,
                    "author": ", ".join([*credits, meta["data_source"], "Smithsonian Institution"]),
                    "source": "https://collections.si.edu/search/detail/" + record["id"],
                    "license": "CC0",
                    "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                    "url": url + "&max=1920",
                    "duration": 0,
                    "year": date,
                    "width": image.get("width"),
                    "height": image.get("height"),
                    "description": title,
                }
                if kind == "named":
                    asset["article"] = ", ".join(sorted(topics))
                results.setdefault(subject, []).append(asset)
                break
    return results


def _section_card(folder, section, heading, body, number, year):
    clip = {}
    for key, size in (("file", (1600, 900)), ("vertical", (900, 1600))):
        w, h = size
        page = Image.new("RGB", size, PAPER)
        pen = ImageDraw.Draw(page)
        x, width = round(w * 0.09), round(w * 0.82)
        top = round(h * 0.23)
        pen.line((x, top, x + width, top), fill=BLUE, width=5)
        text(
            pen,
            f"SOUTH AFRICA   /   ACT {number} OF {year}   /   SECTION {section}",
            (x, top + 10, width, h * 0.08),
            34,
            BLUE,
            SANS,
            True,
        )
        text(pen, heading, (x, h * 0.33, width, h * 0.16), 65, INK, SANS, True)
        text(pen, body, (x, h * 0.51, width, h * 0.22), 44, INK, left=True)
        target = folder / f"za-{year}-{number}-{section}-{key}.jpg"
        page.save(target, quality=95)
        clip[key] = str(target.relative_to(folder.parent))
    return clip


def legislation(folder, dialogue, row):
    if not contains(dialogue, "south african law") and not contains(dialogue, "south africa"):
        return {}
    # Resolve a spoken Act through the publisher's title page, not a saved PDF.
    match = re.search(r"\b(?:[A-Z][a-z]+ (?:of |and |the )?){2,7}Act\b", dialogue)
    if not match:
        return {}
    name = match[0]
    slug = "-".join(w for w in terms(name).split() if w not in {"of", "and", "the"})
    url = GOV + "/documents/" + slug
    try:
        html = _page(url, row).decode()
        title = re.search(
            r"<title>" + re.escape(name) + r" (\d+) of (\d{4}) \| South African Government</title>", html
        )
        pdf = re.search(r'href="(/sites/default/files/gcis_document/[\w./-]+\.pdf)"', html)
        if not title or not pdf or not contains(dialogue, title[2]):
            return {}
        number, year = title.groups()
        source = GOV + pdf[1]
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            sp.run(
                [
                    "aria2c",
                    "--no-conf",
                    "-c",
                    "--quiet=true",
                    "--max-tries=1",
                    "-d",
                    tmp,
                    "-o",
                    "act.pdf",
                    source,
                ],
                check=True,
                timeout=25,
            )
            content = sp.check_output(
                ["pdftotext", "-layout", Path(tmp) / "act.pdf", "-"], timeout=12
            ).decode()
    except (OSError, ValueError, sp.SubprocessError) as exc:
        row["errors"].append(f"South African Government: {exc}")
        return {}
    content = unicodedata.normalize("NFKC", content)
    if not contains(content[:2500], f"{name} {year}") or not contains(
        content[:2500], f"No {number} of {year}"
    ):
        return {}
    documents = {}
    lines = [
        re.sub(r"(?<=[a-zA-Z,;—.])\s+(?:[1-9]0|[0-9]?5)\s*$", "", line).strip()
        for line in content.splitlines()
    ]
    # The contents page repeats the same section numbers as the body. Require
    # the numbered paragraph to follow its own published heading.
    headings = {}
    for line in lines:
        if entry := re.fullmatch(r"(\d{1,3})\.\s+([A-Z][a-zA-Z ,–-]{4,95})", line):
            headings.setdefault(entry[1], entry[2])
    for i, line in enumerate(lines):
        section = re.match(r"^(\d{1,3})\. (.+)", line)
        if not section or i < 2 or lines[i - 1] or headings.get(section[1]) != lines[i - 2]:
            continue
        heading = lines[i - 2]
        clauses = re.split(r", | and | or ", heading)
        cues = {
            terms(c) for c in clauses if 1 <= len(c.split()) <= 2 and len(c) >= 5 and contains(dialogue, c)
        }
        for clause in clauses:
            _, sep, subject = clause.partition(" of ")
            if sep and len(subject.split()) == 2 and contains(dialogue, subject):
                cues.add(terms(subject))
        if not cues:
            continue
        paragraph = " ".join([section[2], *lines[i + 1 : i + 4]]).partition("  ")[0].strip()
        body, period, _ = paragraph.partition(". ")
        if ";" in body[:190]:
            body = body.partition(";")[0] + "; …"
        elif len(body) > 190:
            body = body[:190].rsplit(" ", 1)[0].rstrip(",;:") + "…"
        elif period:
            body += "."
        elif not body.endswith("."):
            body += "…"
        clip = _section_card(folder, section[1], heading, body, number, year)
        clip["asset"] = {
            "provider": "South African Government",
            "title": f"{name}, {year}, Section {section[1]}",
            "source": source,
            "author": "Republic of South Africa",
            "license": "Official legislative text, Copyright Act 98 of 1978, section 12(8)(a)",
            "license_url": "https://www.saflii.org/za/legis/consol_act/ca1978133/",
            "excerpt": body,
        }
        for cue in cues:
            documents.setdefault(cue, []).append((clip, heading))
    return documents
