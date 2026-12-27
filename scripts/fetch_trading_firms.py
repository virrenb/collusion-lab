"""Download how well trading firms filled small investors' stock orders, month by month.

Run from the project folder: python scripts/fetch_trading_firms.py

SEC Rule 605 makes these firms publish a detailed report every month. Reports
have had one standard format since August 2026. A month is published by the end
of the next month, so the newest month is often still missing for some firms.

The firms are "wholesalers": they compete for the orders that retail brokers
send on. Each name was checked in two places:
- the code stands for that firm in FINRA's list of Rule 605 reporters
  (https://www.finra.org/filing-reporting/regulation-nms/sec-rule-605-reports)
- brokers' Rule 606 reports for April to June 2026 name it as a firm they send
  stock orders to (Robinhood, or National Financial for UBS). GTS isn't in
  those, but describes this business itself at https://gtsx.com/wmm/

Two large wholesalers are missing, because their websites don't allow programs:
- Citadel Securities (CDRG): citadelsecurities.com refuses the request
- Jane Street (JNST): robots.txt on janestreet.com disallows the folder
Zips you download yourself from their Rule 605 pages can be put in the same
folder, and build_finance_database.py will use them.

Files go to data/raw_finance/ and are downloaded once. Firms sometimes replace a
report. Delete a file to download it again.
"""

import re
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin

RAW = Path(__file__).resolve().parents[1] / "data" / "raw_finance"
FIRST_MONTH = "202608"
PAGES = {  # where each firm lists its reports
    "NITE": "https://www.virtu.com/about/transparency/rule-605-and-606-reporting/",
    "ETMM": "https://public.s3.com/rule605/etmm/",
    "GTSM": "https://public.s3.com/rule605/gtsm/",
    "HRTF": "https://public.s3.com/rule605/hrtf/",
    "SOHW": "https://public.s3.com/rule605/soho/",
    "UBSS": "https://public.s3.com/rule605/ubss/",
}


def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "research-download/1.0"})
    with urllib.request.urlopen(request, timeout=300) as reply:
        return reply.read()


def find_reports(code, page, address):
    """Return {file name: link} for the detailed reports of one firm on its page."""
    links = re.findall(rf'href="([^"]*/)?({code}(\d{{6}})\.zip)"', page)
    return {name: urljoin(address, folder + name) for folder, name, month in links if month >= FIRST_MONTH}


def list_reports(code):
    """Return (links, problem) for one firm."""
    try:
        found = find_reports(code, get(PAGES[code]).decode("utf-8", "replace"), PAGES[code])
    except (urllib.error.URLError, TimeoutError) as error:
        return {}, f"{code}: could not read the list of reports: {error}"
    return found, None if found else f"{code}: no reports listed at {PAGES[code]}"


def check_zip(path):
    """Return what is wrong with a downloaded file, or None."""
    try:
        with zipfile.ZipFile(path) as archive:
            names = [name for name in archive.namelist() if name.endswith(".txt")]
            if len(names) != 1:  # some also hold a summary as .csv and .pdf
                return f"has {len(names)} text files in it instead of 1"
            if archive.testzip():
                return "is damaged"
            with archive.open(names[0]) as file:
                fields = file.readline().count(b"|") + 1
                return None if fields == 55 and file.readline() else f"has {fields} fields or no rows"
    except zipfile.BadZipFile:
        return "is not a zip file"


def fetch(job):
    """Download one file unless it is there already. Return what happened."""
    name, link = job
    path = RAW / name
    if path.exists():
        problem = check_zip(path)
        return f"{name} {problem}: delete it and try again" if problem else "kept"
    unfinished = path.with_suffix(".tmp")
    try:
        unfinished.write_bytes(get(link))
    except (urllib.error.URLError, TimeoutError) as error:
        return f"{name} failed: {error}"
    if problem := check_zip(unfinished):
        unfinished.unlink()
        return f"{name} {problem}"
    unfinished.replace(path)
    return "downloaded"


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(3) as pool:  # only a few at a time, to be polite
        lists = list(pool.map(list_reports, PAGES))
        jobs = sorted(job for found, _ in lists for job in found.items())
        outcomes = list(pool.map(fetch, jobs))
    for code, (found, _) in zip(PAGES, lists):
        print(code, " ".join(sorted(name[len(code) : -len(".zip")] for name in found)))
    for outcome in ("downloaded", "kept"):
        print(outcome, outcomes.count(outcome))
    failed = [problem for _, problem in lists if problem]
    failed += [outcome for outcome in outcomes if outcome not in ("downloaded", "kept")]
    if failed:
        raise SystemExit("\n".join(failed))


if __name__ == "__main__":
    main()
