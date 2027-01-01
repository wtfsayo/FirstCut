import itertools
import json
import subprocess
from importlib.resources import files
from pathlib import Path
from unittest.mock import patch

from firstcut.publishers import event_films, museum_images
from firstcut.research import Research, license_link

folder = Path(__file__).resolve().parent

families = [
    ("CC BY-NC 4.0", "licenses/by-nc/4.0"),
    ("CC0", "publicdomain/zero/1.0"),
    ("CC BY 2.0", "licenses/by/2.0"),
    ("CC BY 3.0", "licenses/by/3.0"),
    ("CC BY 4.0", "licenses/by/4.0"),
    ("CC BY-SA 4.0", "licenses/by-sa/4.0"),
    ("CC BY-ND 4.0", "licenses/by-nd/4.0"),
]
answers = subprocess.check_output([folder / ".lake/build/bin/rights"], text=True).splitlines()
cases = itertools.product(families, (False, True), (False, True))
for ((name, path), matches, opt_in), answer in zip(cases, answers[:28], strict=True):
    canonical = "https://creativecommons.org/" + path + "/"
    urls = (
        [canonical, canonical[:-1], canonical.replace("https:", "http:") + "deed.en"]
        if matches
        else [
            "",
            canonical + "extra",
            canonical.replace(".org/", ".org.example/"),
            "https://creativecommons.org/licenses/by-nc/3.0/",
        ]
    )
    for url in urls:
        assert license_link(name, url, opt_in) == (canonical if answer == "true" else None), (
            name,
            url,
            opt_in,
        )
rights = json.loads(files("firstcut").joinpath("dvids-rights.json").read_text())
for (film, verified, image, cc0), answer in zip(
    itertools.product((False, True), repeat=4), answers[28:], strict=True
):
    if film:
        file = next(iter(rights)) if verified else "DOD_0"
        feed = f"""<rss><channel><title>Warrior Games</title>
          <item><title>2013 Warrior Games</title><duration>00:02:00</duration>
          <enclosure length="40000000" url="https://www.dvidshub.net/podcast/download/1/{file}.m4v"/>
          </item></channel></rss>"""
        with patch("firstcut.publishers._page", return_value=feed):
            admitted = event_films("2013 Warrior Games", {"errors": []})
    else:
        media = {
            "type": "Images" if image else "Audio",
            "usage": {"access": "CC0" if cc0 else "restricted"},
            "content": "https://ids.si.edu/ids/deliveryService?id=ACM-1",
        }
        meta = {
            "data_source": "Museum",
            "metadata_usage": {"access": "CC0"},
            "online_media": {"media": [media]},
        }
        record = {"id": "acm-1", "title": "Bongo drum", "content": {"descriptiveNonRepeating": meta}}
        with patch.object(Research, "fetch", return_value={"response": {"rows": [record]}}):
            admitted = museum_images(Research(False), {"bongo drum": "object"}, set(), {"errors": []})
    assert bool(admitted) == (answer == "true"), (film, verified, image, cc0)
print(f"{len(answers)} license decisions match Lean, including media-level rights and opt-in.")
