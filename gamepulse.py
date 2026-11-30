import json
import os
import re
import sqlite3
import time
from datetime import datetime, timezone
from difflib import SequenceMatcher
from typing import List

import feedparser
import gspread
import requests
from google import genai
from google.genai import errors as genai_errors
from google.oauth2.service_account import Credentials
from pydantic import BaseModel

SOURCES = [
    {"name": "PlayStation Blog", "url": "https://blog.playstation.com/feed/", "tier": "official", "weight": 30},
    {"name": "Xbox Wire", "url": "https://news.xbox.com/en-us/feed/", "tier": "official", "weight": 30},
    {"name": "RockstarINTEL", "url": "https://rockstarintel.com/feed/", "tier": "credible", "weight": 26},
    {"name": "VGC", "url": "https://www.videogameschronicle.com/feed/", "tier": "credible", "weight": 25},
    {"name": "IGN", "url": "https://feeds.feedburner.com/ign/game-articles", "tier": "credible", "weight": 24},
    {"name": "Eurogamer", "url": "https://www.eurogamer.net/feed", "tier": "credible", "weight": 24},
    {"name": "Push Square", "url": "https://www.pushsquare.com/feeds/latest", "tier": "credible", "weight": 24},
    {"name": "PC Gamer", "url": "https://www.pcgamer.com/rss/", "tier": "credible", "weight": 23},
    {"name": "The Verge Gaming", "url": "https://www.theverge.com/rss/games/index.xml", "tier": "credible", "weight": 23},
    {"name": "Insider Gaming", "url": "https://insider-gaming.com/feed/", "tier": "rumor_hub", "weight": 22},
    {"name": "VideoCardz", "url": "https://videocardz.com/rss-feed", "tier": "rumor_hub", "weight": 20},
    {"name": "Wccftech", "url": "https://wccftech.com/feed/", "tier": "rumor_hub", "weight": 19},
    {"name": "Google News Gaming", "url": "https://news.google.com/rss/search?q=PS5+OR+%22GTA+6%22+OR+%22PC+gaming%22+leak&hl=en-US&gl=US&ceid=US:en", "tier": "aggregator", "weight": 18},
]

MODEL_CASCADE = [
    {"provider": "gemini", "model": "gemini-4-hydrogen"},
    {"provider": "gemini", "model": "gemini-3.8-flash"},
    {"provider": "groq", "model": "openai/gpt-oss-120b"},
    {"provider": "gemini", "model": "gemini-3.6-flash"},
    {"provider": "groq", "model": "qwen/qwen3.8-27b"},
    {"provider": "gemini", "model": "gemini-3.5-flash-lite"},
    {"provider": "groq", "model": "openai/gpt-oss-20b"},
]

DB_PATH = "gamepulse.db"
TOP_N = 2
RUMOR_KEYWORDS = ("rumor", "rumour", "leak", "leaked", "reportedly", "allegedly", "insider", "unconfirmed")
HIGH_INTEREST_KEYWORDS = (
    "gta", "ps5", "playstation", "sony", "pc", "nvidia", "rtx",
    "amd", "steam", "exclusive", "release date", "update", "patch",
)


class StoryScriptItem(BaseModel):
    index: int
    verification_label: str
    hindi_short_script: str


class BatchScriptsResponse(BaseModel):
    items: List[StoryScriptItem]


def init_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS seen_stories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            normalized_title TEXT UNIQUE,
            original_title TEXT,
            url TEXT,
            source TEXT,
            status TEXT,
            score INTEGER,
            hindi_script TEXT,
            first_seen_utc TEXT
        )
        """
    )
    conn.commit()
    return conn


def normalize_title(title: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", "", title.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def is_similar(a: str, b: str, threshold: float = 0.72) -> bool:
    return SequenceMatcher(None, a, b).ratio() >= threshold


def classify_status(title: str, tier: str) -> str:
    lower = title.lower()
    if tier == "official":
        return "Official Announcement"
    if any(k in lower for k in RUMOR_KEYWORDS):
        return "Rumor / Leak"
    if tier == "rumor_hub":
        return "Unconfirmed / Insider Report"
    return "Credible Reporting"


def fetch_and_rank(conn: sqlite3.Connection) -> list[dict]:
    cur = conn.cursor()
    cur.execute("SELECT normalized_title FROM seen_stories")
    historical_titles = [row[0] for row in cur.fetchall()]

    clusters: list[dict] = []

    for src in SOURCES:
        try:
            feed = feedparser.parse(src["url"])
        except Exception as exc:
            print(f"Skipping {src['name']}: {exc}")
            continue

        for entry in feed.entries[:10]:
            title = entry.get("title", "").strip()
            link = entry.get("link", "").strip()
            summary = re.sub(r"<[^>]+>", "", entry.get("summary", ""))[:220].strip()
            if not title or not link:
                continue

            norm = normalize_title(title)
            if any(is_similar(norm, old, 0.78) for old in historical_titles):
                continue

            matched_cluster = None
            for c in clusters:
                if is_similar(norm, c["norm"], 0.70):
                    matched_cluster = c
                    break

            status = classify_status(title, src["tier"])
            keyword_bonus = sum(4 for kw in HIGH_INTEREST_KEYWORDS if kw in norm)

            if matched_cluster:
                if src["name"] not in matched_cluster["sources"]:
                    matched_cluster["sources"].append(src["name"])
                    matched_cluster["score"] += 12
                if status == "Official Announcement":
                    matched_cluster["status"] = "Official Announcement"
            else:
                clusters.append(
                    {
                        "norm": norm,
                        "title": title,
                        "url": link,
                        "summary": summary,
                        "sources": [src["name"]],
                        "status": status,
                        "score": src["weight"] + keyword_bonus,
                    }
                )

    clusters.sort(key=lambda x: x["score"], reverse=True)
    return clusters[:TOP_N]


def generate_hindi_scripts(stories: list[dict]) -> tuple[dict[int, StoryScriptItem], str]:
    if not stories:
        return {}, "None"

    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()

    if not gemini_key and not groq_key:
        raise RuntimeError("Neither GEMINI_API_KEY nor GROQ_API_KEY is configured.")

    compact_stories = [
        {
            "index": idx,
            "title": s["title"],
            "initial_status": s["status"],
            "sources": s["sources"],
            "summary": s["summary"],
        }
        for idx, s in enumerate(stories)
    ]

    prompt = (
        "You are writing fast-paced, casual Hindi (Hinglish—written in natural Roman Hindi so it's "
        "easy to read off a teleprompter) YouTube Shorts scripts (40–55 seconds each, ~90–115 words) "
        "for an Indian gaming creator who plays on PS5 and a GTX 1650 laptop.\n\n"
        "For EACH story in the JSON list below:\n"
        "1. Verify whether it is 'Official Announcement', 'Credible Reporting', or 'Rumor / Leak'.\n"
        "2. Write a punchy Hindi YouTube Short script with:\n"
        "   - 3-second scroll-stopping hook in casual Hindi\n"
        "   - Clear breakdown of what happened (explicitly saying 'abhi sirf leak/rumor hai' if unconfirmed)\n"
        "   - Quick gamer opinion + comment-bait question at the end.\n\n"
        f"Stories:\n{json.dumps(compact_stories, indent=2)}"
    )

    failures: list[str] = []

    for entry in MODEL_CASCADE:
        provider = entry["provider"]
        model_name = entry["model"]
        if provider == "gemini" and not gemini_key:
            continue
        if provider == "groq" and not groq_key:
            continue

        for attempt in range(2):
            try:
                if provider == "gemini":
                    client = genai.Client(api_key=gemini_key)
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config={
                            "response_mime_type": "application/json",
                            "response_schema": BatchScriptsResponse,
                        },
                    )
                    parsed = BatchScriptsResponse.model_validate_json(resp.text)
                else:
                    schema_hint = (
                        '\nReturn ONLY valid JSON: {"items": [{"index": 0, '
                        '"verification_label": "...", "hindi_short_script": "..."}]}'
                    )
                    r = requests.post(
                        "https://api.groq.com/openai/v1/chat/completions",
                        headers={
                            "Authorization": f"Bearer {groq_key}",
                            "Content-Type": "application/json",
                        },
                        json={
                            "model": model_name,
                            "messages": [{"role": "user", "content": prompt + schema_hint}],
                            "response_format": {"type": "json_object"},
                            "temperature": 0.7,
                        },
                        timeout=60,
                    )
                    r.raise_for_status()
                    parsed = BatchScriptsResponse.model_validate_json(
                        r.json()["choices"][0]["message"]["content"]
                    )

                label = f"{provider}/{model_name}"
                print(f"Generated {len(parsed.items)} Hindi Short scripts via {label}")
                return {item.index: item for item in parsed.items}, label
            except genai_errors.ServerError as exc:
                msg = f"{provider}/{model_name} (attempt {attempt + 1}) overloaded: {exc}"
                print(msg)
                failures.append(msg)
                time.sleep(3)
            except Exception as exc:
                msg = f"{provider}/{model_name} (attempt {attempt + 1}) failed: {exc}"
                print(msg)
                failures.append(msg)
                break

    raise RuntimeError("All configured models failed:\n" + "\n".join(failures))


def export_to_google_sheets(
    stories: list[dict], scripts_map: dict[int, StoryScriptItem], model_used: str
) -> None:
    raw_sa = os.environ["GOOGLE_SERVICE_ACCOUNT_JSON"].strip()
    sa_json = json.loads(raw_sa)
    if "private_key" in sa_json and isinstance(sa_json["private_key"], str):
        sa_json["private_key"] = sa_json["private_key"].replace("\\n", "\n")

    sheet_id = os.environ["GOOGLE_SHEET_ID"].strip()

    scopes = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive",
    ]
    creds = Credentials.from_service_account_info(sa_json, scopes=scopes)
    gc = gspread.authorize(creds)
    sh = gc.open_by_key(sheet_id)

    ws = None
    for sheet in sh.worksheets():
        if sheet.title.strip().lower() == "top stories":
            ws = sheet
            break
    if ws is None:
        ws = sh.add_worksheet(title="Top Stories", rows=500, cols=9)

    existing_values = ws.get_all_values()
    rows_to_append = []

    if not existing_values:
        rows_to_append.append(
            [
                "Run Date",
                "Rank",
                "Credibility / Status",
                "Score",
                "Sources",
                "Headline",
                "Source URL",
                "Hindi YT Short Script",
                "Model Used",
            ]
        )

    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    for rank, story in enumerate(stories, start=1):
        ai_item = scripts_map.get(rank - 1)
        status = ai_item.verification_label if ai_item else story["status"]
        script = ai_item.hindi_short_script if ai_item else "Script generation skipped"
        rows_to_append.append(
            [
                run_date,
                rank,
                status,
                story["score"],
                ", ".join(story["sources"]),
                story["title"],
                story["url"],
                script,
                model_used,
            ]
        )

    ws.append_rows(rows_to_append, value_input_option="USER_ENTERED")
    print(f"Appended {len(stories)} stories with Hindi Short scripts to Google Sheets.")


def save_to_sqlite(conn: sqlite3.Connection, stories: list[dict], scripts_map: dict[int, StoryScriptItem]) -> None:
    now_iso = datetime.now(timezone.utc).isoformat()
    cur = conn.cursor()
    for idx, story in enumerate(stories):
        ai_item = scripts_map.get(idx)
        status = ai_item.verification_label if ai_item else story["status"]
        script = ai_item.hindi_short_script if ai_item else ""
        cur.execute(
            """
            INSERT OR IGNORE INTO seen_stories
            (normalized_title, original_title, url, source, status, score, hindi_script, first_seen_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                story["norm"],
                story["title"],
                story["url"],
                ", ".join(story["sources"]),
                status,
                story["score"],
                script,
                now_iso,
            ),
        )
    conn.commit()


def write_summary(stories: list[dict], model_used: str) -> None:
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    picked = "\n".join(
        f"{i + 1}. **[{s['status']}]** {s['title']} (*{', '.join(s['sources'])}*)"
        for i, s in enumerate(stories)
    )
    md = (
        f"## GamePulse Run Complete\n"
        f"- **Stories Added to Google Sheets:** {len(stories)}\n"
        f"- **Model Used:** `{model_used}`\n\n"
        f"### Selected Top {len(stories)} Stories\n{picked}\n"
    )
    with open(summary_path, "a", encoding="utf-8") as f:
        f.write(md + "\n")


def main() -> None:
    conn = init_db()
    stories = fetch_and_rank(conn)
    if not stories:
        print("No new stories found since last run.")
        return

    scripts_map, model_used = generate_hindi_scripts(stories)
    export_to_google_sheets(stories, scripts_map, model_used)
    save_to_sqlite(conn, stories, scripts_map)
    write_summary(stories, model_used)


if __name__ == "__main__":
    main()
