"""Run the 5 phase-0 search strings against public scholarly APIs and save raw hits.

Libraries: OpenAlex (title+abstract search), arXiv (all-fields), Semantic Scholar,
Crossref (bibliographic).  WoS/Scopus need institutional access and Google Scholar
blocks scripted access; their status is recorded in the markdown log.
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "searches", "search_raw.json")
UA = {"User-Agent": "Mozilla/5.0 (research search log; mailto:research@example.com)"}

QUERIES = [
    "wall-clock federated learning benchmark",
    "time-to-accuracy federated learning",
    "rounds vs wall-clock federated",
    "deadline-aware client selection federated learning",
    "client selection gradient compression wall-clock federated",
]


def get(url, timeout=40):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def openalex(q):
    url = ("https://api.openalex.org/works?filter=title_and_abstract.search:"
           + urllib.parse.quote(q) + "&per_page=5&select=title,publication_year,doi,"
           "primary_location&mailto=research@example.com")
    d = json.loads(get(url))
    hits = []
    for w in d["results"]:
        src = (w.get("primary_location") or {}).get("source") or {}
        hits.append({"title": w["title"], "year": w["publication_year"],
                     "doi": w.get("doi"), "venue": src.get("display_name")})
    return {"count": d["meta"]["count"], "top": hits}


def arxiv(q):
    terms = [t for t in q.replace('"', "").split() if t not in ("vs", "vs.")]
    sq = "+AND+".join("all:" + urllib.parse.quote(t) for t in terms)
    url = f"http://export.arxiv.org/api/query?search_query={sq}&start=0&max_results=5&sortBy=relevance"
    raw = get(url).decode("utf-8", "ignore")
    root = ET.fromstring(raw)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    total = root.find("{http://a9.com/-/spec/opensearch/1.1/}totalResults")
    hits = []
    for e in root.findall("a:entry", ns):
        hits.append({"title": " ".join(e.find("a:title", ns).text.split()),
                     "year": e.find("a:published", ns).text[:4],
                     "id": e.find("a:id", ns).text})
    return {"count": int(total.text) if total is not None else None, "top": hits}


def s2(q):
    url = ("https://api.semanticscholar.org/graph/v1/paper/search?query="
           + urllib.parse.quote(q) + "&limit=5&fields=title,year,venue,externalIds")
    d = json.loads(get(url))
    hits = [{"title": w.get("title"), "year": w.get("year"), "venue": w.get("venue"),
             "doi": (w.get("externalIds") or {}).get("DOI")} for w in d.get("data", [])]
    return {"count": d.get("total"), "top": hits}


def crossref(q):
    url = ("https://api.crossref.org/works?query.bibliographic="
           + urllib.parse.quote(q) + "&rows=5&select=title,DOI,issued,container-title")
    d = json.loads(get(url))
    items = d["message"]["items"]
    hits = []
    for w in items:
        t = (w.get("title") or [""])[0]
        y = (w.get("issued", {}).get("date-parts") or [[None]])[0][0]
        hits.append({"title": t, "year": y, "doi": w.get("DOI"),
                     "venue": (w.get("container-title") or [None])[0]})
    return {"count": d["message"].get("total-results"), "top": hits}


def main():
    out = {}
    for q in QUERIES:
        rec = {}
        for name, fn in [("openalex", openalex), ("arxiv", arxiv), ("s2", s2),
                         ("crossref", crossref)]:
            for attempt in range(3):
                try:
                    rec[name] = fn(q)
                    break
                except Exception as e:  # rate limits: back off and retry
                    rec[name] = {"error": str(e)[:200]}
                    time.sleep(4 * (attempt + 1))
            time.sleep(1.5)
        out[q] = rec
        print("=== ", q)
        for k, v in rec.items():
            print(" ", k, "count=", v.get("count", v.get("error")))
        sys.stdout.flush()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
