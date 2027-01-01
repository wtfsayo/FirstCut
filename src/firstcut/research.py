"""Find credited media for subjects in retained speech. Never upload the recording."""

import html
import json
import re
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

AGENT = "FirstCut/0.1 (local talking-head editor; Wikimedia Commons media search)"
LICENSES = {
    "CC0": "publicdomain/zero/1.0",
    "CC BY 2.0": "licenses/by/2.0",
    "CC BY 3.0": "licenses/by/3.0",
    "CC BY 4.0": "licenses/by/4.0",
    "CC BY-SA 4.0": "licenses/by-sa/4.0",
}
COMMONS = "https://commons.wikimedia.org/w/api.php"
IMAGES = {
    "prop": "imageinfo",
    "iiprop": "url|size|mime|sha1|extmetadata",
    "iiextmetadatalanguage": "en",
    "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist|Attribution|Restrictions|ImageDescription|DateTimeOriginal|License|UsageTerms|Copyrighted",
}


def terms(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold().replace("+", " and ")))


def contains(text, subject):
    return f" {terms(subject)} " in f" {terms(text)} "


def license_link(name, url, share_alike):
    if name not in LICENSES or (name == "CC BY-SA 4.0" and not share_alike):
        return None
    path = "creativecommons.org/" + LICENSES[name]
    if re.fullmatch(r"https?://" + re.escape(path) + r"(?:/deed\.[a-zA-Z_-]+)?/?", url):
        return "https://" + path + "/"
    return None


def commons_asset(page, share_alike):
    if not page.get("imageinfo"):
        return None
    info = page["imageinfo"][0]
    meta = info.get("extmetadata", {})

    def field(name):
        return " ".join(html.unescape(re.sub("<[^>]+>", " ", meta.get(name, {}).get("value", ""))).split())

    name = field("LicenseShortName")
    link = license_link(name, field("LicenseUrl"), share_alike)
    if (
        name == "Public domain"
        and field("License") == "pd"
        and field("Copyrighted") == "False"
        and field("UsageTerms") == name
        and not field("LicenseUrl")
    ):
        link = "https://creativecommons.org/publicdomain/mark/1.0/"
    author = field("Attribution") or field("Artist")
    if not link or not author or len(author) > 400 or field("Restrictions"):
        return None
    url = info["url"].partition("?")[0]
    if not url.startswith("https://upload.wikimedia.org/wikipedia/commons/") or not re.fullmatch(
        "[a-f0-9]{40}", info["sha1"]
    ):
        return None
    duration = info.get("duration", 0)
    if info["mime"] in ("video/webm", "video/ogg", "video/mp4"):
        if not 5 <= duration <= 90 or info["size"] > 48000000:
            return None
    elif info["mime"] != "image/jpeg" or duration or info["size"] > 15000000:
        return None
    year = re.search(r"\b(?:18|19|20)\d{2}\b", field("DateTimeOriginal"))
    return {
        "provider": "Commons",
        "title": page["title"].removeprefix("File:"),
        "author": author,
        "source": info["descriptionurl"],
        "license": name,
        "license_url": link,
        "sha1": info["sha1"],
        "url": url,
        "year": year[0] if year else "",
        "duration": duration,
        "width": info["width"],
        "height": info["height"],
        "description": field("ImageDescription")[:600],
    }


def flickr_asset(photo, share_alike):
    name = "CC0" if photo["license"] == "cc0" else f"CC {photo['license'].upper()} {photo['license_version']}"
    link = license_link(name, photo["license_url"], share_alike)
    if (
        not link
        or photo.get("mature") is not False
        or not photo.get("creator")
        or not photo.get("title")
        or photo["source"] != "flickr"
        or not photo["foreign_landing_url"].startswith("https://www.flickr.com/photos/")
        or not re.fullmatch(
            r"https://live\.staticflickr\.com/\d+/\d+_[a-z0-9]+(?:_[a-z])?\.jpg", photo["url"]
        )
    ):
        return None
    return {
        "provider": "Openverse / Flickr",
        "title": photo["title"],
        "author": photo["creator"],
        "source": photo["foreign_landing_url"],
        "license": name,
        "license_url": link,
        "url": photo["url"],
        "width": photo["width"],
        "height": photo["height"],
        "duration": 0,
        "year": "",
        "description": " ".join(tag["name"] for tag in photo.get("tags", []) if tag.get("accuracy") is None),
    }


class Research:
    def __init__(self, share_alike):
        self.share_alike = share_alike
        self.limited = set()
        self.last = {}

    def fetch(self, url, params, row):
        request = Request(url + "?" + urlencode(params), headers={"User-Agent": AGENT})
        row.setdefault("searches", []).append(request.full_url)
        if url in self.limited:
            row["errors"].append(f"{request.host}: rate limited, search skipped")
            return {}
        sleep(max(0, self.last.get(url, 0) + 1.5 - monotonic()))
        self.last[url] = monotonic()
        try:
            with urlopen(request, timeout=12) as response:
                result = json.load(response)
            if "error" in result:
                raise ValueError(result["error"]["info"])
            return result
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if isinstance(exc, HTTPError) and exc.code == 429:
                self.limited.add(url)
            row["errors"].append(f"{request.host}: {exc}")
            return {}

    def pages(self, url, params, row):
        data = self.fetch(url, {"action": "query", "format": "json", "formatversion": 2, **params}, row)
        return data.get("query", {}).get("pages", [])

    def leads(self, names, dialogue, row):
        if not names:
            return {}
        pages = self.pages(
            "https://en.wikipedia.org/w/api.php",
            {
                "titles": "|".join(names[:50]),
                "prop": "pageimages|description|pageprops",
                "ppprop": "disambiguation",
                "pilicense": "free",
                "pilimit": 50,
                "piprop": "name",
            },
            row,
        )
        files = {}
        for page in pages:
            name = page["title"]
            photo = page.get("pageimage", "").replace("_", " ")
            description = page.get("description", "")
            if not contains(photo, name) or not description or "disambiguation" in page.get("pageprops", {}):
                continue
            # A shared name alone is not evidence for a particular person or place.
            context = set(terms(description).split()) - set(terms(name).split())
            if not any(len(word) >= 4 and word.isalpha() and word in dialogue for word in context):
                continue
            files["File:" + photo] = name, description
        leads = {}
        if files:
            for page in self.pages(COMMONS, {**IMAGES, "titles": "|".join(files)}, row):
                if page["title"] not in files:
                    continue
                name, description = files[page["title"]]
                if asset := commons_asset(page, self.share_alike):
                    asset["article"] = description
                    leads[name.casefold()] = asset
        return leads

    def event_images(self, name, row):
        pages = self.pages(
            "https://en.wikipedia.org/w/api.php",
            {"titles": name.replace(" and ", "+"), "prop": "images", "imlimit": 50, "redirects": 1},
            row,
        )
        titles = [
            image["title"]
            for page in pages
            for image in page.get("images", [])
            if contains(image["title"], name) and image["title"].lower().endswith((".jpg", ".jpeg", ".webm"))
        ]
        if titles:
            files = self.pages(COMMONS, {**IMAGES, "titles": "|".join(titles[:15])}, row)
            yield [asset for page in files if (asset := commons_asset(page, self.share_alike))]
        yield self.collection(name.replace(" and ", "+"), row)

    def collection(self, event, row):
        pages = self.pages(
            COMMONS,
            {
                **IMAGES,
                "generator": "categorymembers",
                "gcmtitle": "Category:" + event,
                "gcmtype": "file",
                "gcmlimit": 50,
            },
            row,
        )
        return [a for p in pages if (a := commons_asset(p, self.share_alike))]

    def find(self, query, row):
        pages = self.pages(
            COMMONS,
            {
                **IMAGES,
                "generator": "search",
                "gsrnamespace": 6,
                "gsrlimit": 30,
                "gsrsearch": f"intitle:{query}" if row["kind"] == "illustration" else query,
            },
            row,
        )
        yield [a for p in pages if (a := commons_asset(p, self.share_alike))]
        data = self.fetch(
            "https://api.openverse.org/v1/images/",
            {
                "q": query.replace('"', ""),
                "source": "flickr",
                "page_size": 20,
                "license": "by,cc0,by-sa" if self.share_alike else "by,cc0",
            },
            row,
        )
        yield [a for p in data.get("results", []) if (a := flickr_asset(p, self.share_alike))]
